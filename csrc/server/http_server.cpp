// HTTP/SSE front end for the C++-native OpenAI server.
// Design: 93a51be3^: §4.5, §4.8.

#include "csrc/server/http_server.h"
#include "csrc/server/harmony_stream.h"
#include "csrc/plugin_host/plugin_host.h"
#include "tnd/plugin/admission.h"
#include "tnd/plugin/events.h"

#include <cstdio>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "csrc/server/tnd_httplib.h"
#include "csrc/server/deadline_header.h"
#include "csrc/server/client_socket.h"
#include <nlohmann/json.hpp>

#include "csrc/distributed/node_router_fds.h"
#include "csrc/server/chat_template.h"
#include "csrc/server/grammar_compiler.h"
#include "csrc/server/dsv4_chat.h"
#include "csrc/server/http_empty_body.h"
#include "csrc/server/identity_stage.h"
#include "csrc/server/openai_schema.h"
#include "csrc/server/prom_render.h"
#include "csrc/server/serve_loop.h"
#include "csrc/serve_auto/stop_deadlines.h"
#include "csrc/server/sink.h"
#include "csrc/tokenize/tokenizer.h"

// The gateway router hook. COMPILE-TIME GUARDED, deliberately, on both the
// include and the call sites:
//   * GatewayRouter's definitions live ONLY in tnd_gateway_election, which is
//     linked into tnd_server when TND_ENABLE_DISCOVERY=ON. This same .cpp is
//     also compiled into tnd_server_http_testing, which never links that
//     library — an unguarded call would be an undefined symbol there.
//   * gateway_router.h is itself host-only/CPU-includable (no NuRaft, no
//     CUDA, no Linux-only headers), but TND_HAS_DISCOVERY is the honest gate:
//     it is defined exactly when the gateway library exists.
// The MEMBER stays unconditional in http_server.h (ODR across these TUs); only
// the hook body is compiled out. Without the define the hook is absent and the
// request path is byte-identical to the pre-gateway server.
#ifdef TND_HAS_DISCOVERY
#include "csrc/distributed/gateway_router.h"
#endif

namespace tnd {
namespace server {

using nlohmann::json;

// The drain's shared state. `open` counts in-flight inference requests. The
// mutex and the condition variable serve one waiter (wait_drained) and are
// touched by a request only when it ends while a drain is on.
struct DrainGate {
  std::atomic<int> open{0};
  std::atomic<bool> draining{false};
  std::mutex mu;
  std::condition_variable cv;
};

namespace {
// One in-flight inference request. Made at the top of the handler and kept in
// the Response's resource releaser, which cpp-httplib runs in ~Response: after
// write_response returned, so after the last byte of a stream or of a buffered
// answer went to the socket, and on every error path too.
struct FlightToken {
  explicit FlightToken(std::shared_ptr<DrainGate> g) : gate(std::move(g)) {
    gate->open.fetch_add(1, std::memory_order_seq_cst);
  }
  ~FlightToken() {
    if (gate->open.fetch_sub(1, std::memory_order_seq_cst) == 1 &&
        gate->draining.load(std::memory_order_seq_cst)) {
      // Take the mutex so the wake cannot fall between the waiter's check of
      // the count and its sleep.
      std::lock_guard<std::mutex> lk(gate->mu);
      gate->cv.notify_all();
    }
  }
  FlightToken(const FlightToken &) = delete;
  FlightToken &operator=(const FlightToken &) = delete;
  std::shared_ptr<DrainGate> gate;
};

// Counts this request as in flight until its Response is destroyed. A stream
// passes the returned token to set_chunked_content_provider as its releaser,
// because that call replaces the releaser set here.
std::shared_ptr<FlightToken> track_flight(const std::shared_ptr<DrainGate> &gate,
                                          httplib::Response &res) {
  auto flight = std::make_shared<FlightToken>(gate);
  res.content_provider_resource_releaser_ = [flight](bool) {};
  return flight;
}

// How often a stream with no delta to send checks that its client is still
// connected.
constexpr int kClientCheckMs = 200;

// Thrown when the client closed its connection while the stream waited for a
// delta. The provider's catch hands the request to the driver with
// request_abort, the same route as a failed write.
struct ClientGone : std::runtime_error {
  ClientGone() : std::runtime_error("the client closed the connection") {}
};

// The one client-liveness wait, used by the streaming and the non-streaming
// path. `step(kClientCheckMs)` waits for the request's next event and returns
// -1 when nothing came; each such wait ends with one call of `alive`, a
// non-blocking peek at the socket. Returns step's first result >= 0, or throws
// ClientGone.
template <class Step, class Alive>
int wait_or_client_gone(Step step, Alive alive) {
  for (;;) {
    const int got = step(std::chrono::milliseconds(kClientCheckMs));
    if (got >= 0)
      return got;
    if (!alive())
      throw ClientGone();
  }
}

// SseSink::next, but a request still queued or in prefill (no delta for a long
// time) is abandoned when its client goes away, not at its first token.
// Before this, a client (the node router, a benchmark) that gave up on a queued
// request left it to run to its first token and keep its KV blocks.
bool next_or_client_gone(SseSink &sink, httplib::DataSink &data_sink, std::string &delta,
                         bool &done, std::string &finish_reason) {
  return wait_or_client_gone(
             [&](std::chrono::milliseconds wait) {
               return sink.next_for(delta, done, finish_reason, wait);
             },
             [&] { return data_sink.is_writable(); }) > 0;
}

// ClientSocketServer, t_client_sock, client_connected and kClientCheckMs live in
// csrc/server/client_socket.h: the node router needs the same peek.

// CollectingSink::wait_text for the non-streaming path, with the same check.
// Before this the handler blocked until the request finished: a client that
// timed out left its request queued, and later served for nobody (run
// 200 of 634 requests at 256 sessions).
std::string text_or_client_gone(CollectingSink &sink) {
  wait_or_client_gone(
      [&](std::chrono::milliseconds wait) { return sink.wait_done_for(wait) ? 0 : -1; },
      [] { return client_connected(); });
  return sink.wait_text();
}

// kDeadlineHeader and parse_deadline_ms live in csrc/server/deadline_header.h so
// the router parses the header with THIS contract, not a second copy of it.

// The deadline of this request: stamped from the handler's own start. The
// metrics stamp is 0 when recording is off, so it cannot be reused blindly.
AdmissionDeadline deadline_of(uint64_t budget_ms, uint64_t handler_entry_ns) {
  AdmissionDeadline d;
  if (budget_ms != 0) {
    d.budget_ms = budget_ms;
    d.start_ns = handler_entry_ns != 0 ? handler_entry_ns : now_ns();
  }
  return d;
}

// HTTP 503 for a request the queue could not take: its stated deadline cannot
// be met or has passed, or the waiting set is at the queue cap.
// Retry-After is r.retry_after_ms in whole seconds, rounded up.
void answer_queue_refusal(httplib::Response &res, const char *code, const std::string &message,
                          const QueueRefusal &r) {
  json j = error_json(message, "service_unavailable");
  j["error"]["code"] = code;
  j["error"]["deadline_ms"] = r.deadline_ms;
  j["error"]["waited_ms"] = r.waited_ms;
  j["error"]["requests_ahead"] = r.requests_ahead;
  j["error"]["retry_after_ms"] = r.retry_after_ms;
  if (r.queue_cap != 0) {
    j["error"]["queue_cap"] = r.queue_cap;
    j["error"]["kv_blocks_waiting"] = r.blocks_waiting;
    j["error"]["kv_blocks_needed"] = r.blocks_needed;
    j["error"]["kv_blocks_held"] = r.blocks_held;
  }
  res.status = 503;
  res.set_header("Retry-After", std::to_string((r.retry_after_ms + 999) / 1000));
  res.set_content(j.dump(), "application/json");
}

// A request refused because the rank is asleep, falling asleep or waking
//: the queue's 503 with Retry-After, code "engine_sleeping".
void answer_sleeping(httplib::Response &res, const SleepControl &sc) {
  QueueRefusal r;
  r.retry_after_ms = sc.retry_after_ms();
  answer_queue_refusal(res, "engine_sleeping",
                       std::string("the engine is ") + sleep_state_name(sc.state()) +
                           "; POST /wake_up wakes it",
                       r);
}

// The deadline passed while the request still waited (ServeLoop::expire_deadlines).
void answer_queue_timeout(httplib::Response &res, const QueueRefusal &r) {
  answer_queue_refusal(
      res, "queue_timeout",
      "the request waited " + std::to_string(r.waited_ms) + " ms in the queue, past its " +
          std::to_string(r.deadline_ms) + " ms deadline (" + kDeadlineHeader + "); " +
          std::to_string(r.requests_ahead) + " requests were ahead of it",
      r);
}

// Refused at submit (ServeLoop::submit): the waiting set is at the queue cap
// (r.queue_cap != 0, with or without a deadline), or the predicted wait
// exceeds the request's deadline.
void answer_queue_full(httplib::Response &res, const QueueRefusal &r) {
  if (r.queue_cap != 0) {
    answer_queue_refusal(
        res, "queue_full",
        std::to_string(r.requests_ahead) + " requests are waiting and the queue holds at most " +
            std::to_string(r.queue_cap) + ": their prompts and max_tokens need " +
            std::to_string(r.blocks_waiting) + " of the KV pool's " + std::to_string(r.blocks_held) +
            " blocks and this request needs " + std::to_string(r.blocks_needed) +
            "; the request was not queued",
        r);
    return;
  }
  answer_queue_refusal(
      res, "queue_full",
      std::to_string(r.requests_ahead) + " requests are ahead and the predicted wait is " +
          std::to_string(r.retry_after_ms) + " ms, past this request's " +
          std::to_string(r.deadline_ms) + " ms deadline (" + kDeadlineHeader +
          "); the request was not queued",
      r);
}

// The grammar did not compile before the stated deadline
// (GrammarCompilerService::compile). The same 503 shape as a queue refusal.
// requests_ahead is 0: the request never reached the queue.
// retry_after_ms is the time the request has already waited. UNMEASURED: no
// compile time has been measured on a production vocabulary, so the only
// number this server holds is that the compile outlasted that wait. A compile
// that was running when the deadline passed finishes into XGrammar's cache.
void answer_grammar_timeout(httplib::Response &res, const std::string &message,
                            const AdmissionDeadline &deadline) {
  QueueRefusal r;
  r.deadline_ms = deadline.budget_ms;
  const uint64_t now = now_ns();
  r.waited_ms = now > deadline.start_ns ? (now - deadline.start_ns) / 1000000ull : 0;
  r.retry_after_ms = std::max<uint64_t>(r.waited_ms, deadline.budget_ms);
  answer_queue_refusal(res, "grammar_compile_timeout", message, r);
}

// The prompt plus max_tokens does not fit this engine (ServeLoop::length_refusal):
// HTTP 400, invalid_request_error, the reason as the message, as vLLM answers a
// request past its maximum context length.
void answer_too_long(httplib::Response &res, const std::string &why) {
  json j = error_json("this request does not fit this engine: " +
                          (why.empty() ? std::string("the prompt plus max_tokens is too long")
                                       : why) +
                          "; shorten the prompt or lower max_tokens",
                      "invalid_request_error");
  j["error"]["code"] = "prompt_too_long";
  res.status = 400;
  res.set_content(j.dump(), "application/json");
}

// A stream's status line goes out before its first chunk, so a stream that
// stated a deadline holds its headers until its first event. True when that
// event was the deadline passing: the 503 is written and the handler returns.
// A stream with no deadline never comes here and sends its headers at once.
bool stream_refused_before_first_event(SseSink &sink, httplib::Response &res) {
  wait_or_client_gone([&](std::chrono::milliseconds wait) { return sink.peek_for(wait); },
                      [] { return client_connected(); });
  QueueRefusal r;
  if (!sink.refusal(r))
    return false;
  answer_queue_timeout(res, r);
  return true;
}

// ---- The route table and the identity stage (R-3, R-16) ----------
//
// Every route is declared here once, with its method and class, and every route
// is registered through this table (prepare_and_bind), so the identity stage of
// ADMISSION runs on all of them: the admin and metrics routes included.
enum RouteIndex : size_t {
  kRouteHealth = 0,
  kRouteWindowStats,
  kRouteResetPrefixCache,
  kRouteMetrics,
  kRouteModels,
  kRouteChat,
  kRouteCompletions,
  kRouteSleep,
  kRouteWakeUp,
  kRouteIsSleeping,
  kRouteCount
};
constexpr HttpServer::RouteDecl kRoutes[kRouteCount] = {
    {"/health", TND_HTTP_GET, TND_ROUTE_HEALTH},
    {"/tnd/window_stats", TND_HTTP_GET, TND_ROUTE_ADMIN},
    {"/tnd/reset_prefix_cache", TND_HTTP_POST, TND_ROUTE_ADMIN},
    {"/metrics", TND_HTTP_GET, TND_ROUTE_METRICS},
    {"/v1/models", TND_HTTP_GET, TND_ROUTE_MODELS},
    {"/v1/chat/completions", TND_HTTP_POST, TND_ROUTE_INFERENCE},
    {"/v1/completions", TND_HTTP_POST, TND_ROUTE_INFERENCE},
    // Sleep and wake change what the rank serves, so they are admin
    // routes: the identity stage runs first, then the loopback rule.
    {"/sleep", TND_HTTP_POST, TND_ROUTE_ADMIN},
    {"/wake_up", TND_HTTP_POST, TND_ROUTE_ADMIN},
    {"/is_sleeping", TND_HTTP_GET, TND_ROUTE_ADMIN},
};

// The identity call itself lives in csrc/server/identity_stage.h, shared with
// the node router (csrc/distributed/node_router.cpp), so both front ends ask
// the provider and answer its refusal the same way. This overload takes a row
// of this server's table.
bool identity_admits(const tnd_admission_v1 *prov, void *pctx, const HttpServer::RouteDecl &r,
                     const httplib::Request &req, httplib::Response &res,
                     tnd_request_ctx *rctx, const std::string *model,
                     uint32_t *verdict_out, uint32_t *max_tokens_cap = nullptr) {
  return identity_stage_admits(prov, pctx, IdentityRoute{r.path, r.method, r.route_class}, req,
                               res, rctx, model, verdict_out, max_tokens_cap);
}

// The TND_FINISH_* value for the reason string the driver gave the sink
// (ServeLoop::finish_request, finish_pending). admission.h has four values, so
// every reason that is neither a model stop nor the token limit maps to
// TND_FINISH_ERROR: "error" (the forward ran out of memory), "cancelled" (the
// loop shut down), "queue_timeout" and "prompt_too_long".
uint32_t finish_value(const std::string &sink_reason) {
  if (sink_reason == "stop") return TND_FINISH_STOP;
  if (sink_reason == "length") return TND_FINISH_LENGTH;
  return TND_FINISH_ERROR;
}

// Sends `release` to the identity provider exactly once, when the last owner
// drops it: the handler for a non-streamed request, the chunked-content
// provider for a streamed one, so an abort and an error release too. Only
// inference routes make one, and only when the stage's first call returned a
// verdict other than REJECT. `req_id` is the id that first call saw in the
// context, so a provider can drop in `release` what it kept in `admit`.
//
// The usage it carries
//   - A request `submit` never accepted (a body that does not parse, a second
//     call that sheds, a tokenizer throw, the queue refusal, a stopped loop)
//     ran nothing: TND_FINISH_ERROR and zero tokens.
//   - A request `submit` accepted (accepted() below) reads its numbers from its
//     sink, after the driver's on_finish. The driver's last three calls on a
//     sink are on_prompt_cache, on_usage and on_finish, each under the sink's
//     mutex, and it never calls the sink again. So once wait_done_for returns
//     true, final_state() is the request's final count, and it is the count the
//     response's `usage` object carries, which is read from the same sink.
//   - If the sink has not finished when the last owner drops this, nobody is
//     left to read the response. The host aborts the request and waits for the
//     driver's terminal, which comes at the driver's next step. The wait is on
//     an HTTP worker, never on the driver.
// The call runs on the HTTP worker thread that drops the last owner.
struct IdentityRelease {
  const tnd_admission_v1 *prov;
  void *pctx;
  uint64_t req_id;
  tnd_usage usage{};
  IdentityRelease(const tnd_admission_v1 *p, void *c, uint64_t id) : prov(p), pctx(c), req_id(id) {
    usage.struct_size = sizeof(usage);
    usage.finish_reason = TND_FINISH_ERROR;
  }
  bool armed = true; // false once the second call rejects: the last call decides
  // Set by accepted(): the loop that runs the request and the sink it writes.
  ServeLoop *loop = nullptr;
  std::shared_ptr<SseSink> sse;
  std::shared_ptr<CollectingSink> collect;
  // How the HTTP layer saw the request end, when it did not end by itself.
  std::atomic<bool> client_gone{false}; // the client left: TND_FINISH_ABORT
  std::atomic<bool> host_failed{false}; // a throw after submit accepted: TND_FINISH_ERROR

  // `submit` accepted the request. `prompt_tokens` is the count the response's
  // usage reports.
  void accepted(ServeLoop *l, std::shared_ptr<SseSink> s, std::shared_ptr<CollectingSink> c,
                int prompt_tokens) {
    loop = l;
    sse = std::move(s);
    collect = std::move(c);
    usage.prompt_tokens = static_cast<uint32_t>(prompt_tokens);
  }
  bool sink_done(std::chrono::milliseconds wait) {
    return sse ? sse->wait_done_for(wait) : collect->wait_done_for(wait);
  }
  void fill_from_sink() noexcept {
    try {
      if (!sink_done(std::chrono::milliseconds(0))) {
        if (!host_failed.load()) client_gone.store(true);
        loop->request_abort(req_id); // a no-op when a handler path already asked
        while (!sink_done(std::chrono::milliseconds(kClientCheckMs))) {
        }
      }
      const SinkFinal f = sse ? sse->final_state() : collect->final_state();
      usage.completion_tokens = static_cast<uint32_t>(f.completion_tokens);
      usage.cached_prompt_tokens = f.cached_tokens > 0 ? static_cast<uint32_t>(f.cached_tokens) : 0;
      usage.finish_reason = host_failed.load()   ? TND_FINISH_ERROR
                            : client_gone.load() ? TND_FINISH_ABORT
                                                 : finish_value(f.finish_reason);
    } catch (...) {
      usage.finish_reason = TND_FINISH_ERROR; // the usage read itself failed
    }
  }
  // The request's place in the USAGE share of the EVENTS no-loss queue
  //. Set by the route table when an EVENTS provider subscribes to
  // USAGE; `prov` may then be null (no identity provider). `tenant_id` is the
  // tenant the stage wrote into the context that submit took.
  bool usage_place = false;
  uint64_t tenant_id = 0;
  // The end of the request, on the HTTP worker that drops the last owner. First
  // ADMISSION.release from the usage slot, as before. Then the USAGE place: a
  // request that entered the waiting queue (`loop` is set) writes its one usage
  // record from the same slot; any other request gives the place back with no
  // record. Neither call can fail or wait, and the driver thread runs neither.
  ~IdentityRelease() {
    const bool rel = armed && prov != nullptr && prov->release != nullptr;
    if (!rel && !usage_place) return;
    if (loop != nullptr) fill_from_sink();
    if (rel) {
      tnd_ph_count_call(TND_KIND_ADMISSION); // plan P14: one count per provider call
      prov->release(pctx, req_id, &usage);
    }
    if (!usage_place) return;
    if (loop != nullptr)
      tnd_ph_usage_write(req_id, tenant_id, &usage);
    else
      tnd_ph_usage_give_back();
  }
};

// What the route table hands an inference handler. With no identity provider
// `rctx` is all zero and `release` is null. With one, the table has set
// `rctx.struct_size` and `rctx.req_id`, made the first `admit` call with this
// context, and created `release` with the same id.
//
// `req_id` is the host's own copy of the reserved id. A provider gets `rctx`
// to write, so the host never reads the id back from it: host_fields() puts
// `struct_size` and `req_id` back after every `admit` call. `release` and
// `submit` then name the request by the reserved id whatever the provider wrote.
struct IdentityCall {
  tnd_request_ctx rctx{};
  uint64_t req_id = 0; // from ServeLoop::reserve_req_id(); the provider never sees this copy
  std::shared_ptr<IdentityRelease> release;
  uint32_t max_tokens_cap = 0; // the lowest TND_DEGRADE_MAX_TOKENS cap of both calls; 0 = none
  void host_fields() {
    rctx.struct_size = sizeof(rctx);
    rctx.req_id = req_id;
  }
};
using InferenceHandler =
    std::function<void(const httplib::Request &, httplib::Response &, IdentityCall &)>;

// A thinking reply split into reasoning and answer: DeepSeek-V4's own view
// (it also removes V4's BOS and EOS), else the Jinja `<think>` view.
ThinkReplyView thinking_view(const std::string &text, bool final, bool dsv4, ThinkStart start) {
  if (!dsv4)
    return think_reply_view(text, final, start);
  Dsv4ReplyView d = dsv4_reply_view(text, final);
  return {std::move(d.reasoning), std::move(d.content)};
}
} // namespace

#ifdef TND_TESTING
namespace {
// Atomic because the provider lambda reads it on a cpp-httplib worker thread
// while the test that installed it clears it from the main thread.
std::atomic<FailHook> g_fail_hook{nullptr};
} // namespace
void set_fail_hook(FailHook h) {
  g_fail_hook.store(h, std::memory_order_release);
}
#define TND_MAYBE_FAIL(stage)                                                  \
  do {                                                                         \
    FailHook h = g_fail_hook.load(std::memory_order_acquire);                  \
    if (h)                                                                     \
      h(stage);                                                                \
  } while (0)
#else
#define TND_MAYBE_FAIL(stage)                                                  \
  do {                                                                         \
  } while (0)
#endif

HttpServer::HttpServer(ServeLoop &loop, ChatTemplate &tmpl,
                       tnd::tokenize::Tokenizer &tok, std::string model_id,
                       std::string host, int port, EngineMetricsPage *metrics,
                       ServerSamplingParams sampling_defaults)
    : loop_(loop), tmpl_(tmpl), tok_(tok), model_id_(std::move(model_id)),
      host_(std::move(host)), port_(port),
      srv_(std::make_unique<ClientSocketServer>()), metrics_(metrics),
      sampling_defaults_(sampling_defaults), gate_(std::make_shared<DrainGate>()),
      sleep_(std::make_unique<SleepControl>()) {
  // Sleep reuses the graceful drain: the loop's refusal and the DrainGate's
  // count of open responses. wait_quiet adds the driver's park, so no step is
  // on the GPU when the owner frees memory.
  sleep_->set_loop_hooks(
      [this] {
        std::lock_guard<std::mutex> lk(drain_mu_);
        if (shutdown_drain_.load(std::memory_order_acquire) || !loop_.begin_drain())
          return false;
        gate_->draining.store(true, std::memory_order_seq_cst);
        return true;
      },
      [this](std::chrono::milliseconds cap) {
        const auto until = std::chrono::steady_clock::now() + cap;
        if (!wait_drained(cap))
          return false;
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
            until - std::chrono::steady_clock::now());
        return loop_.wait_parked(left.count() > 0 ? left : std::chrono::milliseconds(0));
      },
      [this] {
        // One critical section with begin_drain: a SIGTERM that lands between the
        // check and the reopen would otherwise find the rank closed, and the reopen
        // would then open a stopping rank.
        std::lock_guard<std::mutex> lk(drain_mu_);
        if (shutdown_drain_.load(std::memory_order_acquire))
          return; // SIGTERM came while asleep: the rank stays closed and stops
        if (reopen_window_for_test_)
          reopen_window_for_test_(); // test seam: a SIGTERM aimed at this window
        gate_->draining.store(false, std::memory_order_seq_cst);
        loop_.end_drain();
      },
      [this] { loop_.reset_prefix_cache(); });
  register_lifecycle(sleep_.get(), model_id_);
  harmony_ = tok_.is_harmony();
  // Read once at start, never per request (plugin_host.h).
  identity_ = static_cast<const tnd_admission_v1 *>(
      tnd_ph_admission(TND_ADMIT_STAGE_IDENTITY, &identity_ctx_));
  if (harmony_)
    std::fprintf(stderr, "[TND-ENGAGE][core] harmony chat responses INIT: final -> content, "
                         "analysis -> reasoning_content\n");
  // The Jinja `<think>` split reads the tags from text decoded with special
  // tokens skipped (Qwen3, QwQ and DeepSeek-R1 do not mark them special). A
  // tokenizer that marks them special would leave the split nothing to find,
  // so it is off there.
  for (const std::string &sp : tok_.special_token_texts())
    if (sp == "<think>" || sp == "</think>")
      think_tags_special_ = true;
  if (tmpl_.think_split() && !harmony_)
    std::fprintf(stderr, "[TND-ENGAGE][core] chat reasoning split %s: <think>...</think> -> "
                         "reasoning_content, the rest -> content\n",
                 think_tags_special_ ? "OFF (the tokenizer marks <think> or </think> special)"
                                     : "INIT");
  // Tool calls: the format comes from what the checkpoint declares, never from
  // its name. One start-up line says what was chosen and why.
  const bool dsv4 = tmpl_.format() == ChatTemplate::Format::kDeepseekV4;
  tool_format_ = detect_tool_format(harmony_, tmpl_.source(), dsv4);
  if (tool_format_ == ToolFormat::kHermes) {
    special_texts_ = tok_.special_token_texts();
    tool_tags_special_ = std::find(special_texts_.begin(), special_texts_.end(),
                                   std::string(kHermesToolCallOpen)) != special_texts_.end();
    tool_decode_specials_ = tool_tags_special_;
  } else if (tool_format_ == ToolFormat::kDeepseekV4) {
    special_texts_ = tok_.special_token_texts();
    tool_decode_specials_ = true;
  }
  const char *why =
      tool_format_ == ToolFormat::kHarmony
          ? "the tokenizer is a Harmony tokenizer"
          : tool_format_ == ToolFormat::kHermes
                ? "the chat template shows <tool_call> tags around a JSON name/arguments body"
          : tool_format_ == ToolFormat::kDeepseekV4
                ? "the chat renderer is DeepSeek-V4's, which writes the DSML tool prompt"
                : "the chat template shows no <tool_call> JSON body and the tokenizer is not "
                  "Harmony; a request with tools is answered 400";
  // What a tool request removes from its content: every special-token text
  // but the tool markup (V4 adds its BOS and EOS, which the decode keeps
  // whether or not they are marked special). Only needed when such a request
  // decodes with special tokens kept. Both hold-backs below are the length of
  // a marker minus one byte, read from the tag and from this checkpoint's
  // tokenizer.
  size_t special_hold = 0;
  if (tool_decode_specials_) {
    auto strip = std::make_shared<std::vector<std::string>>();
    auto add = [&](const std::string &sp) {
      if (sp.empty() || std::find(strip->begin(), strip->end(), sp) != strip->end()) return;
      strip->push_back(sp);
      special_hold = std::max(special_hold, sp.size() - 1);
    };
    for (const std::string& sp : special_texts_) {
      if (tool_format_ == ToolFormat::kHermes &&
          (sp == kHermesToolCallOpen || sp == kHermesToolCallClose))
        continue;
      if (tool_format_ == ToolFormat::kDeepseekV4 && dsv4_is_tool_markup(sp)) continue;
      add(sp);
    }
    if (tool_format_ == ToolFormat::kDeepseekV4) {
      add(dsv4_format_tokens()[0]);  // <｜begin▁of▁sentence｜>
      add(dsv4_format_tokens()[1]);  // <｜end▁of▁sentence｜>
    }
    tool_stream_strip_ = std::move(strip);
  }
  std::fprintf(stderr,
               "[tnd] tool calls: format=%s (%s); tool tags are special tokens: %s; streamed: %s; "
               "stream content hold-back: %zu bytes before a call (strlen(\"%s\") - 1), %zu bytes "
               "for a special-token text (the longest one - 1)\n",
               tool_format_name(tool_format_), why, tool_tags_special_ ? "yes" : "no",
               tool_format_ == ToolFormat::kNone ? "no" : "yes",
               tool_format_ == ToolFormat::kHermes ? hermes_content_holdback_bytes() : size_t{0},
               kHermesToolCallOpen, special_hold);
}

HttpServer::~HttpServer() { unregister_lifecycle(sleep_.get()); }

void HttpServer::set_sleep_hooks(std::function<std::string(int)> release,
                                 std::function<std::string(int)> restore) {
  sleep_->set_memory_hooks(std::move(release), std::move(restore));
}

void HttpServer::set_sleep_remote(bool allow) {
  sleep_remote_.store(allow, std::memory_order_release);
}

void HttpServer::set_reopen_window_hook_for_test(std::function<void()> hook) {
  reopen_window_for_test_ = std::move(hook);
}

void HttpServer::set_sleep_unavailable(std::string reason) {
  sleep_->set_unavailable(std::move(reason));
}

const HttpServer::RouteDecl *HttpServer::route_table(size_t *n) {
  if (n) *n = kRouteCount;
  return kRoutes;
}

std::string HttpServer::next_id(const char *prefix) {
  return std::string(prefix) + std::to_string(id_counter_.fetch_add(1) + 1);
}

bool HttpServer::resolve_grammar(const GrammarSpec &spec, const ServerSamplingParams &sp,
                                 const AdmissionDeadline &deadline,
                                 std::shared_ptr<tnd::GrammarState> *out, std::string *why) {
  // a layout or model where the mask would not reach the rows that
  // sample (speculative decoding, tensor parallelism, ...). Never mis-sample.
  const std::string &refusal = loop_.grammar_refusal();
  if (!refusal.empty()) {
    *why = refusal;
    return false;
  }
  // The min_tokens floor only clears the finish flag of a stop token sampled
  // below it (ServeLoop). The stop token still ends the grammar, and an ended
  // grammar masks nothing, so the tokens up to the floor would be sampled with
  // no constraint. Refused until the floor masks the stop ids at the logits.
  if (sp.min_tokens > 0) {
    *why = "structured output (response_format, structured_outputs) cannot be combined with "
           "min_tokens > 0 on this server: the grammar may end the output before the floor, "
           "and the tokens after that would not be constrained";
    return false;
  }
  if (grammar_compiler_ == nullptr) {
    *why = "structured output (response_format, structured_outputs) is not available: this "
           "server built no grammar compiler at start-up";
    return false;
  }
  // The grammar fills a mask row of the engine's width; a different width
  // would make the fill raise on the driver thread.
  if (grammar_compiler_->vocab_size() != loop_.mask_vocab_size()) {
    *why = "structured output (response_format, structured_outputs) is not available: the "
           "grammar compiler and the engine disagree on the vocabulary size";
    return false;
  }
  try {
    // On this HTTP worker thread, never on the driver. A stated admission
    // deadline is the compile's budget; with none there is no budget.
    *out = grammar_compiler_->compile(spec, deadline.stated() ? deadline.at_ns() : 0);
  } catch (const GrammarCompileTimeout &) {
    throw; // the handler answers 503: not the client's error
  } catch (const std::exception &e) {
    *why = e.what();
    return false;
  }
  return true;
}

void HttpServer::record_pre_submit_failure(TerminalSlot slot) {
  // A lock-free atomic add into an already-mapped page: no allocation, no
  // syscall, cannot throw. Recorded BEFORE any response work, because
  // res.set_content allocates and may itself fail under exhaustion — at which
  // point the metric is already safely counted.
  if (metrics_ != nullptr)
    metrics_->record_terminal(slot);
  // A queue-full refusal never reaches the driver, so finish_pending never
  // counts it: count it here, so tnd_stats_requests_total{outcome="failed"}
  // sees load shedding (_server, step
  // 7). Relaxed atomic adds, no allocation.
  if (slot == TerminalSlot::kFailedQueueFull)
    loop_.window_stats().record_failure();
}

#ifdef TND_HAS_DISCOVERY
namespace {
// The gateway hook glue (Part B step 4). Translates the live httplib request
// into a transport-neutral RequestView, asks the router, and copies the
// ResponseView back. Returns true when the router produced the response, in
// which case the caller MUST return immediately: GatewayRouter::route() is the
// SOLE admission path and has already applied the plan's precedence rules
// (quorum-lost 503 / route to a rank-0 upstream / 307 redirect / proxy /
// leader-unreachable 503 / no-leader 503).
//
// should_handle() is only a cheap pre-filter (POST && am_serving_gateway());
// route() re-checks leadership itself, so an engine that lost the gateway role
// between the two calls still gets the correct case. Compiled out entirely
// without TND_HAS_DISCOVERY — the member stays nullptr and no call is emitted.
bool gateway_hook(tnd::distributed::GatewayRouter *router,
                  const httplib::Request &req, httplib::Response &res) {
  if (router == nullptr)
    return false;
  tnd::distributed::RequestView view;
  view.method = req.method;
  view.path = req.path;
  view.body = req.body;
  // httplib::Headers is a case-insensitive multimap; HeaderMap is a
  // case-insensitive map, so a duplicated header collapses to one entry instead
  // of becoming two wire headers.
  for (const auto &h : req.headers)
    view.headers[h.first] = h.second;
  if (!router->should_handle(view))
    return false;
  tnd::distributed::ResponseView out;
  router->route(view, out);
  res.status = out.status; // route() guarantees != 0
  const auto ct = out.headers.find("Content-Type");
  res.set_content(out.body,
                  ct != out.headers.end() ? ct->second : "application/json");
  // set_content already emitted Content-Type; everything else is copied
  // verbatim (X-TND-Fencing-Token, X-TND-Leader-Term, Retry-After,
  // X-TND-Fence).
  for (const auto &h : out.headers)
    if (h.first != "Content-Type")
      res.set_header(h.first.c_str(), h.second.c_str());
  return true;
}
} // namespace
#endif

int HttpServer::prepare_and_bind() {
  if (prepared_)
    return bound_port_;
  prepared_ = true;
  // Size the HTTP worker pool well above the engine's max_num_seqs. Each
  // streaming (SSE) connection pins one worker thread for its entire decode
  // lifetime (the chunked content provider blocks on sink->next), so the
  // default cpp-httplib pool of max(8, ncpu-1) threads caps the number of
  // concurrently *admitted* streams at ~ncpu. Connections beyond that queue
  // at accept and only start once an earlier stream finishes — which inflates
  // TTFT to seconds and trips client read timeouts even though the engine
  // batches the admitted requests correctly. Override the task queue with a
  // generous fixed pool so every concurrent stream gets a worker immediately.
  // Tunable via TND_SERVER_HTTP_THREADS (default 256).
  //
  // NOTE for metrics: the accept-queue wait in front of this pool is exactly
  // the interval TTFT/E2E exclude. It is load-dependent and the pool size does
  // not bound it — see the handler-entry contract below.
  const size_t http_threads = static_cast<size_t>(http_worker_threads());
  // Size the EVENTS queues from the running config. With no EVENTS
  // provider the call returns at its first branch and usage_events_ stays false.
  //   - HTTP and admin threads: this pool.
  //   - Row cap: the scheduler's max_num_seqs.
  //   - Waiting-queue cap: this pool again. The serve loop's own queue cap
  // (ServeLoop::queue_cap) is not used here: it follows the KV
  //     pool and can grow after start-up, while this size is set once. Each
  //     request in the engine holds one worker of this pool until its response
  //     ends, so no more than http_threads can hold a place at once. A request
  //     the queue cap refuses gives its place back (loop is never set).
  //   - Per-step admission cap: the row cap. The driver takes every queued
  //     request into the engine in one step, but a step places at most
  //     max_num_seqs of them in rows, and only a placed request can finish.
  //   - Fault sources: ServeLoop::kFaultSources, the one driver thread. When the
  //     driver sees a fatal failure it records it in its fault hand-off, and the
  //     serve loop's watchdog thread writes the FAULT record (FaultWatch,
  //     csrc/plugin_host/events.h). FAULT share = 2 x 1.
  // Each is derived, not measured (UNMEASURED); the host prints the result.
  {
    const uint32_t rows = static_cast<uint32_t>(std::max(1, loop_.max_num_seqs()));
    const uint32_t threads = static_cast<uint32_t>(http_threads);
    tnd_ph_events_size(threads, rows, /*waiting_queue_cap=*/threads, /*admit_cap_per_step=*/rows,
                       /*fault_sources=*/ServeLoop::kFaultSources);
    usage_events_ = tnd_ph_events_on(TND_EV_USAGE) != 0;
  }
  srv_->new_task_queue = [http_threads] {
    return new httplib::ThreadPool(http_threads);
  };

  // Each in-flight request holds one client socket. The process also holds the model's files,
  // the GPU driver's descriptors and Python's own; at a 1,024 soft limit that leaves little for
  // sockets. Raise the soft limit to the hard one; children of tnd-serve inherit a raised limit
  // already, and this covers a copy started any other way.
  {
    const auto files = tnd::distributed::raise_open_files_to_hard();
    std::string warning;
    const std::string line = tnd::distributed::open_files_line(
        files, static_cast<int64_t>(http_threads), 1, /*headroom: listen + stdio=*/4, &warning);
    std::fprintf(stderr, "[tnd] %s\n", line.c_str());
    if (!warning.empty())
      std::fprintf(stderr, "[tnd] %s\n", warning.c_str());
  }

  // Socket timeouts. cpp-httplib's server defaults are 5 s for read, write
  // and keep-alive (CPPHTTPLIB_SERVER_{READ,WRITE}_TIMEOUT_SECOND,
  // CPPHTTPLIB_KEEPALIVE_TIMEOUT_SECOND), sized for a web page, not for a
  // stream whose first token can take seconds under load. On 2026-09-14
  // (DeepSeek-V4, 64-128 concurrent streams, TTFT p50 1.4-7.6 s) 3-6 % of the
  // client's requests died with a read error before their first token. Give
  // the streams a generous I/O window and keep idle connections around
  // longer than one scheduling wave. Tunable: TND_SERVER_IO_TIMEOUT_S
  // (default 300) and TND_SERVER_KEEPALIVE_S (default 60).
  auto env_seconds = [](const char *name, long dflt) {
    if (const char *v = std::getenv(name)) {
      char *end = nullptr;
      long n = std::strtol(v, &end, 10);
      if (end != v && n > 0)
        return n;
    }
    return dflt;
  };
  const long io_s = env_seconds("TND_SERVER_IO_TIMEOUT_S", 300);
  const long ka_s = env_seconds("TND_SERVER_KEEPALIVE_S", 60);
  srv_->set_read_timeout(io_s, 0);
  srv_->set_write_timeout(io_s, 0);
  srv_->set_keep_alive_timeout(ka_s);

  // A POST with no Content-Length (e.g. a bare `curl -X POST .../tnd/reset_prefix_cache`)
  // has an empty body; without this httplib waits for the client to close first.
  default_missing_length_to_empty_body(*srv_);

  // One line at start, and only with an identity provider: what this host does
  // with each verdict and what `release` carries (admission.h).
  if (identity_ != nullptr)
    std::fprintf(stderr,
                 "[tnd] admission identity provider: release carries finish_reason, prompt, "
                 "cached and completion tokens read from the request's sink after it finished; "
                 "DEGRADE lowers max_tokens only (priority and slo_class are not acted on); "
                 "HOLD is answered 503 with Retry-After from retry_after_ms, else from "
                 "hold_until_ns\n");

  // Every route goes through the table (kRoutes), so the identity stage runs on
  // each one before its handler. With no identity provider (the builtin) the
  // wrapper is one branch and the handler runs exactly as before.
  size_t registered = 0;
  auto add_route = [this, &registered](RouteIndex i, httplib::Server::Handler h) {
    const RouteDecl &r = kRoutes[i];
    httplib::Server::Handler w = [this, &r, h = std::move(h)](const httplib::Request &req,
                                                               httplib::Response &res) {
      if (identity_ != nullptr) [[unlikely]] {
        // Not an inference route: the context carries req_id 0 and the stage
        // gets no release (admission.h).
        tnd_request_ctx first{};
        first.struct_size = sizeof(first);
        if (!identity_admits(identity_, identity_ctx_, r, req, res, &first, nullptr, nullptr))
          return;
      }
      h(req, res);
    };
    if (r.method == TND_HTTP_GET)
      srv_->Get(r.path, std::move(w));
    else
      srv_->Post(r.path, std::move(w));
    ++registered;
  };
  // An inference route. With an identity provider the request gets its id here,
  // before the first `admit` call and before the body is parsed. The id comes
  // from the serve loop's own counter (ServeLoop::reserve_req_id), and the
  // handler hands it to submit in the context, so `admit`, the engine and
  // `release` all name the request by one number. A first call that returns
  // REJECT, or a status other than TND_OK, ends the request with no release.
  // Any other verdict creates the release, so a SHED or HOLD here, a body that
  // does not parse and a refused submit each end in exactly one release.
  auto add_inference_route = [this, &registered](RouteIndex i, InferenceHandler h) {
    const RouteDecl &r = kRoutes[i];
    srv_->Post(r.path, [this, &r, h = std::move(h)](const httplib::Request &req,
                                                     httplib::Response &res) {
      IdentityCall idc;
      if (identity_ != nullptr || usage_events_) [[unlikely]] {
        // The USAGE place comes first, before any stage's `admit`, so a request
        // refused for a full share owes no release (ABI events.h, "Usage").
        bool place = false;
        if (usage_events_) {
          const int got = tnd_ph_usage_reserve();
          if (got < 0) {
            // The place frees at the provider's next pump, and the engine does
            // not know when that is. 1 is the smallest wait the header can
            // state that is not "now"; UNMEASURED.
            res.status = 503;
            res.set_header("Retry-After", "1");
            res.set_content(error_json("the usage event queue is full; the request was not admitted",
                                       "service_unavailable").dump(),
                            "application/json");
            return;
          }
          place = got > 0;
        }
        idc.req_id = loop_.reserve_req_id();
        idc.host_fields();
        uint32_t v = TND_ADMIT_ADMIT;
        bool go = true;
        if (identity_ != nullptr) {
          v = TND_ADMIT_REJECT;
          go = identity_admits(identity_, identity_ctx_, r, req, res, &idc.rctx, nullptr, &v,
                               &idc.max_tokens_cap);
          idc.host_fields(); // the provider may have written the id: the host's copy wins
        }
        if (v != TND_ADMIT_REJECT) {
          idc.release = std::make_shared<IdentityRelease>(identity_, identity_ctx_, idc.req_id);
          idc.release->usage_place = place;
        } else if (place) {
          tnd_ph_usage_give_back(); // rejected before the waiting queue: no record
        }
        if (!go) return;
      }
      h(req, res, idc);
    });
    ++registered;
  };

  // GET /health -> {"status":"ok","model":model_id}, then the router and
  // admission state. While the rank drains (begin_drain) it answers 503 with
  // "status":"draining": the rank still finishes what it has and takes nothing
  // new.
  add_route(kRouteHealth,
            [this](const httplib::Request &, httplib::Response &res) {
              if (sleep_->refusing()) {
                // Asleep, falling asleep or waking: not ready.
                json j = {{"status", sleep_state_name(sleep_->state())}, {"model", model_id_}};
                res.status = 503;
                res.set_header("Retry-After",
                               std::to_string((sleep_->retry_after_ms() + 999) / 1000));
                res.set_content(j.dump(), "application/json");
                return;
              }
              const bool draining = gate_->draining.load(std::memory_order_acquire);
              // Compatibility keys first, followed by router and admission state.
              const auto router = loop_.router_snapshot();
              const auto engine = loop_.engine_metrics_snapshot();
              nlohmann::ordered_json j = {{"status", draining ? "draining" : "ok"},
                                          {"model", model_id_}};
              j["seats"] = router.seats;
              j["host_seats"] = router.host_seats;
              j["kv_free_blocks"] = router.kv_free_blocks;
              j["host_free_blocks"] = router.host_free_blocks;
              j["waiting"] = router.waiting;
              j["conversations"] = router.conversations;
              j["kv_admission"] = {
                  {"lpm", engine.lpm}, {"fit_cap", engine.fit_cap},
                  {"stay_set", engine.stay_set}, {"stay_rounds", engine.stay_rounds},
                  {"host_tier_slots", engine.host_num_slots},
                  // F4.3: the router's host-hit prices. 0 = unmeasured, and an
                  // unmeasured price never moves a returning session.
                  {"restore_us_per_block", loop_.host_restore_cost()},
                  {"prefill_us_per_token", loop_.prefill_us_per_token()},
                  {"block_tokens", loop_.block_tokens()}};
              if (engine.layout)
                j["kv_admission"]["layout"] = std::string(*engine.layout);
              else
                j["kv_admission"]["layout"] = nullptr;
              if (draining)
                res.status = 503;
              res.set_content(j.dump(), "application/json");
            });

  // Sleep and wake, on vLLM's routes (_server).
  // vLLM: POST /sleep?level=1|2 (default 1), POST /wake_up[?tags=...],
  // GET /is_sleeping -> {"is_sleeping": bool}. vLLM answers 200 with an empty
  // body; TND answers 200 with a JSON body, so a vLLM client that reads only
  // the status ports unchanged. Each call blocks its HTTP worker until done.
  auto sleep_answer = [](httplib::Response &res, const SleepResult &r) {
    json j = {{"status", r.status}, {"seconds", r.seconds}};
    if (r.level != 0)
      j["level"] = r.level;
    if (!r.error.empty())
      j["error"] = {{"message", r.error}, {"type", r.http_status == 400 ? "invalid_request_error"
                                                                         : "sleep_error"}};
    res.status = r.http_status;
    res.set_content(j.dump(), "application/json");
  };
  // Loopback peers only, unless the operator opted in (--sleep-remote; owner
  // decision 2026-11-27, plan §6). The peer is the socket's address, not a
  // header. A same-host reverse proxy is a loopback peer, so a request that
  // carries a proxy header is refused too (#1090 finding on #1076): the first of
  // Forwarded (RFC 7239), X-Forwarded-For, X-Real-IP that is present. Presence
  // only; the value is never parsed or trusted. httplib matches header names
  // case-insensitively. Returns true when the request was refused with 403.
  auto sleep_relay_header = [](const httplib::Request &req) -> std::string {
    for (const char *h : {"Forwarded", "X-Forwarded-For", "X-Real-IP"})
      if (req.has_header(h))
        return h;
    return {};
  };
  auto sleep_peer_refused = [this, sleep_relay_header](const httplib::Request &req,
                                                       httplib::Response &res) {
    const bool allow_remote = sleep_remote_.load(std::memory_order_acquire);
    const std::string why = sleep_peer_refusal(
        req.remote_addr, allow_remote, allow_remote ? std::string() : sleep_relay_header(req));
    if (why.empty())
      return false;
    res.status = 403;
    res.set_content(json{{"error", {{"message", why}, {"type", "forbidden"}}}}.dump(),
                    "application/json");
    return true;
  };
  add_route(kRouteSleep, [this, sleep_answer, sleep_peer_refused](const httplib::Request &req,
                                                                httplib::Response &res) {
    if (sleep_peer_refused(req, res))
      return;
    int level = 1;
    if (req.has_param("level")) {
      const std::string v = req.get_param_value("level");
      level = (v == "1") ? 1 : (v == "2") ? 2 : 0;
    }
    // The graceful drain's cap (stop_deadlines.h): sleep waits for open
    // responses exactly as long as a SIGTERM drain does, then refuses.
    sleep_answer(res, sleep_->sleep(level, std::chrono::milliseconds(tnd::stop::kDrainGraceCapMs)));
  });
  add_route(kRouteWakeUp, [this, sleep_answer, sleep_peer_refused](const httplib::Request &req,
                                                                  httplib::Response &res) {
    if (sleep_peer_refused(req, res))
      return;
    SleepResult r = sleep_->wake();
    sleep_answer(res, r);
    if (req.has_param("tags")) {
      // vLLM wakes weights and KV separately by tag. TND wakes both on the
      // first call; a second call answers already_awake.
      json j = json::parse(res.body);
      j["tags"] = "ignored: TND wakes weights and KV cache together";
      res.set_content(j.dump(), "application/json");
    }
  });
  add_route(kRouteIsSleeping, [this, sleep_peer_refused](const httplib::Request &req,
                                                       httplib::Response &res) {
    if (sleep_peer_refused(req, res))
      return;
    // vLLM's meaning: true only when fully asleep (owner decision 2026-11-27).
    // `state` says draining or waking; inference is refused in those too.
    const SleepState st = sleep_->state();
    json j = {{"is_sleeping", st == SleepState::kSleeping}, {"state", sleep_state_name(st)}};
    if (sleep_->level() != 0)
      j["level"] = sleep_->level();
    res.set_content(j.dump(), "application/json");
  });

  // GET /tnd/window_stats -> cumulative token counters since process start, for the autotune
  // window (step 1). A reader takes two snapshots and
  // subtracts: TPM = (d input_tokens + d output_tokens) / minutes, because input_tokens
  // already holds cached plus fresh prompt tokens. `distinct_first_blocks` is an estimate of
  // live sessions (undercounts when sessions share an opening); see window_stats.h.
  add_route(kRouteWindowStats,
            [this](const httplib::Request &, httplib::Response &res) {
              const WindowSnapshot s = loop_.window_stats().snapshot();
              json bins = json::array();
              for (size_t i = 0; i < kCtxBins; ++i)
                bins.push_back({{"le", ctx_bin_upper(i)}, {"count", s.ctx_bins[i]}});
              json j = {{"requests_ok", s.requests_ok},
                        {"requests_failed", s.requests_failed},
                        {"input_tokens", s.input_tokens},
                        {"cached_tokens", s.cached_tokens},
                        {"output_tokens", s.output_tokens},
                        {"ctx_p50_le", ctx_quantile_upper(s, 0.50)},
                        {"ctx_p99_le", ctx_quantile_upper(s, 0.99)},
                        {"ctx_bins", bins},
                        {"epoch_id", s.epoch_id},
                        {"epoch_requests", s.epoch_requests},
                        {"distinct_first_blocks", s.distinct_first_blocks}};
              res.set_content(j.dump(), "application/json");
            });

  // POST /tnd/reset_prefix_cache -> drop every cached prefix no request holds, so an A/B cell
  // starts from an empty cache on a warm server (vLLM: /reset_prefix_cache, SGLang: /flush_cache).
  // Requests in flight keep their blocks. Returns the KV eviction policy in force.
  add_route(kRouteResetPrefixCache,
             [this](const httplib::Request &, httplib::Response &res) {
               // The admin event is written first: a provider that fails closed
               // on a full queue stops the reset (events.h).
               if (!tnd_ph_event_post(TND_EV_ADMIN_CACHE_RESET, 0, 0, nullptr, 0)) {
                 res.status = 503;
                 res.set_content(error_json("event queue full; cache not reset",
                                            "service_unavailable").dump(),
                                 "application/json");
                 return;
               }
               loop_.reset_prefix_cache();
               json j = {{"status", "ok"},
                         {"kv_eviction", loop_.kv_eviction_policy()},
                         {"half_life_steps", loop_.kv_eviction_half_life()},
                         {"depth_term", loop_.kv_eviction_depth()}};
               res.set_content(j.dump(), "application/json");
             });

  // GET /metrics -> the token counters as Prometheus text ( D6, option A). The sidecar's
  // page has no token fields, so TPM can only come from here. snapshot() loads atomics: a scrape
  // never waits on, or makes wait, the ServeLoop driver thread.
  //
  // The request metrics follow under vLLM's names (_server)
  // EngineMetricsPage::snapshot() is relaxed loads of the page this process records into. A process
  // that does not record (a tensor-parallel rank above 0, or recording switched off) adds one comment
  // line and no family.
  //
  // A process that records into a private page (another copy owns the shared file) does not publish
  // its gauges per step: nothing but this route reads that page. The scrape reads the six gauge values
  // from the engine here, on the HTTP worker (ServeLoop::live_gauges: mu_, then the engine's own
  // lock), and lays them over the snapshot. The owner of the shared file is served from its page, as
  // before (plan section 8.8).
  add_route(kRouteMetrics, [this](const httplib::Request &, httplib::Response &res) {
    // The serve loop's own counters (prom_render.h LoopCounters): one read for both renderers.
    const auto render_loop_counters = [this]() {
      const LoopCounters c = loop_.loop_counters();
      return render_vllm_tokens_prometheus(c, model_id_) + render_spec_decode_prometheus(c, model_id_);
    };
    EngineMetricsSnapshot snap = metrics_ != nullptr ? metrics_->snapshot() : EngineMetricsSnapshot{};
    if (snap.recording && !metrics_->sidecar_reads())
      loop_.live_gauges().overlay(snap);
    res.set_content(render_window_prometheus(loop_.window_stats().snapshot(), model_id_) +
                        render_engine_prometheus(loop_.engine_prom_snapshot(), model_id_) +
                        loop_.oom_prometheus() + render_request_prometheus(snap, model_id_) +
                        render_failure_prometheus(snap, model_id_) + render_loop_counters(),
                    kPromContentType);
  });

  // GET /v1/models
  add_route(
      kRouteModels, [this](const httplib::Request &, httplib::Response &res) {
        res.set_content(models_json(model_id_).dump(), "application/json");
      });

  // POST /v1/chat/completions
  add_inference_route(kRouteChat, [this](const httplib::Request &req,
                                           httplib::Response &res,
                                           IdentityCall &idc) {
#ifdef TND_HAS_DISCOVERY
    // FIRST statement: gateway admission. When this engine is the serving
    // gateway the router owns the request (and the response) outright — it
    // routes/redirects/proxies it and nothing below runs.
    if (gateway_hook(gateway_router_, req, res))
      return;
#endif
    // Handler entry: the FIRST statement, before JSON parsing, chat
    // template, tokenization and submit. This is the TTFT/E2E anchor, and it
    // is deliberately NOT socket-accept time — everything before cpp-httplib
    // invokes this callback is excluded and must never be described as
    // network arrival.
    const auto flight = track_flight(gate_, res); // in flight until ~Response
    const uint64_t handler_entry_ns =
        (metrics_ != nullptr && metrics_->recording()) ? now_ns() : 0;

    // Identity. The table made the first call, before the body is
    // parsed, with the context that already holds this request's id. The
    // second call below sees the model. `release` goes to the stage once this
    // request ends, with the same id, unless the second call rejects.
    const std::shared_ptr<IdentityRelease> id_release = idc.release;
    tnd_request_ctx &rctx = idc.rctx;

    // PHASE 1 — decode. The callback owns the terminal.
    ChatCompletionRequest cr;
    AdmissionDeadline deadline; // none unless the client stated one
    try {
      TND_MAYBE_FAIL(FailStage::kDecode);
      cr = ChatCompletionRequest::from_json(req.body, sampling_defaults_);
      // A tool request this server cannot serve is a 400, here, before any
      // template or tokenizer work. No-op for a request without active tools.
      check_tool_request(cr, tool_format_);
      // A response_format the reply format cannot hold (Harmony, DeepSeek-V4
      // thinking) is a 400 too, before any compile (review of PR #1090).
      check_structured_output_request(cr, tool_format_);
      // A forced tool choice: the reply is constrained to a JSON
      // schema built from `tools`. The schema takes the place of a client's
      // response_format, as in vLLM, and goes through phase 1b like one.
      if (tool_choice_forced(cr)) {
        // ignore_eos keeps a row sampling after the stop token. The stop token
        // ends the grammar and an ended grammar masks nothing
        // (GrammarState::fill_next_token_bitmask), so the tail would be free
        // text after the JSON and the reply would not parse as a tool call.
        // Refused here; vLLM serves it and returns that tail (it ignores
        // tokens after termination, backend_xgrammar.py).
        if (cr.sampling.ignore_eos)
          throw std::invalid_argument(
              "`tool_choice` \"required\" and a named function cannot be combined with "
              "`ignore_eos: true` on this server: the tokens after the end of the tool call "
              "would not be constrained, and the reply would not be a valid tool call");
        cr.grammar = forced_tool_grammar(cr);
      }
      deadline = deadline_of(parse_deadline_ms(req), handler_entry_ns);
    } catch (const std::exception &e) {
      // 400 for every decode failure, exactly as before. The metric
      // mirrors the status the client actually receives.
      record_pre_submit_failure(TerminalSlot::kFailed400);
      res.status = 400;
      res.set_content(error_json(e.what(), "invalid_request_error").dump(),
                      "application/json");
      return;
    }

    if (id_release && identity_ != nullptr) [[unlikely]] {
      // Only the second call's context writes count (admission.h): it starts
      // from the context the host set, with the id the host reserved.
      rctx = tnd_request_ctx{};
      idc.host_fields();
      uint32_t v = TND_ADMIT_ADMIT;
      const bool go = identity_admits(identity_, identity_ctx_, kRoutes[kRouteChat], req, res,
                                      &rctx, &cr.model, &v, &idc.max_tokens_cap);
      idc.host_fields(); // submit takes the reserved id, not one the provider wrote
      if (!go) {
        if (v == TND_ADMIT_REJECT) id_release->armed = false;
        return;
      }
    }

    // PHASE 1b — structured output. Skipped for a request
    // with no response_format / structured_outputs. A refusal or a grammar
    // XGrammar rejects is a 400; a compile that missed the stated deadline is
    // a 503. Either is the callback's terminal; nothing was enqueued.
    std::shared_ptr<tnd::GrammarState> grammar;
    if (cr.grammar.active()) {
      std::string why;
      try {
        if (!resolve_grammar(cr.grammar, cr.sampling, deadline, &grammar, &why)) {
          // The grammar path's own reason, with what asked for the grammar.
          if (tool_choice_forced(cr))
            why = "`tool_choice` \"required\" and a named function are served with a grammar "
                  "built from `tools`, and this request cannot have one: " + why;
          record_pre_submit_failure(TerminalSlot::kFailed400);
          res.status = 400;
          res.set_content(error_json(why, "invalid_request_error").dump(),
                          "application/json");
          return;
        }
      } catch (const GrammarCompileTimeout &e) {
        record_pre_submit_failure(TerminalSlot::kFailedTimeout);
        answer_grammar_timeout(res, e.what(), deadline);
        return;
      }
    }

    // PHASE 2 — pre-acceptance. Still the callback's terminal. These steps
    // were previously unguarded, so a throw escaped to cpp-httplib, which
    // answers 500 with an EXCEPTION_WHAT header. That wire behaviour is
    // preserved by rethrowing after counting: the client sees byte-identical
    // output and the terminal is no longer uncounted.
    SubmitResult sr;
    std::shared_ptr<SseSink> sse_sink;
    std::shared_ptr<CollectingSink> collect_sink;
    int prompt_tokens = 0;
    int max_new_tokens = 0; // after the DEGRADE cap: what the driver checks
    std::string id, model;
    // A thinking reply: DeepSeek-V4 in thinking mode ("reasoning</think>answer",
    // dsv4_reply_view) or a Jinja template with a `<think>` block
    // (think_reply_view, from think_start). thinking_view picks the view.
    bool think_split = false;
    const bool dsv4_view = tmpl_.format() == ChatTemplate::Format::kDeepseekV4;
    ThinkStart think_start = ThinkStart::kOpened;
    try {
      const bool tools_active = cr.tools_active();
      const bool forced = tool_choice_forced(cr);
      RenderedChat rendered;
      try {
        // Tools reach the renderer only when they are active: `tool_choice`
        // "none" renders none (ChatTemplate::render).
        rendered = tmpl_.render(cr);
      } catch (const ChatRequestError &e) {
        // A message kind the renderer does not render or a control of the
        // wrong type: refuse it, never drop it.
        record_pre_submit_failure(TerminalSlot::kFailed400);
        res.status = 400;
        res.set_content(error_json(e.what(), "invalid_request_error").dump(),
                        "application/json");
        return;
      }
      // Harmony keeps its channel view; a Jinja split needs its tags in text.
      // A grammar (response_format, structured_outputs, a forced tool choice)
      // constrains the reply from its first token, so it holds no `<think>`
      // block: the Jinja split is off and the JSON stays in `content`, as
      // before the split existed. (DeepSeek-V4 thinking refuses a grammar in
      // check_structured_output_request.)
      think_split = rendered.reply_thinking && !harmony_ &&
                    (dsv4_view || (!think_tags_special_ && !cr.grammar.active()));
      think_start = rendered.think_start;
      TND_MAYBE_FAIL(FailStage::kTokenize);
      std::vector<int32_t> tokens = tok_.encode(rendered.prompt);
      ServerSamplingParams sp = cr.to_sampling_params();
      // harmony_view below needs the channel markers in the decoded text; it
      // removes them itself, so a chat reply never carries them. The V4
      // thinking split needs `</think>` whether or not the checkpoint marks it
      // special; dsv4_reply_view removes BOS/EOS itself. The Jinja split reads
      // tags that are not special, so it keeps the client's setting.
      if (harmony_ || (think_split && dsv4_view))
        sp.skip_special_tokens = false;
      if (idc.max_tokens_cap != 0 && sp.max_new_tokens > 0 &&
          static_cast<uint32_t>(sp.max_new_tokens) > idc.max_tokens_cap) [[unlikely]]
        sp.max_new_tokens = static_cast<int>(idc.max_tokens_cap); // DEGRADE (admission.h)
      // Prompt plus max_tokens past what this engine can hold is a 400 here,
      // before submit, so a stream gets it before its first byte. Without this
      // the driver refused it later with "prompt_too_long" and the client got
      // 200. ServeLoop::length_refusal is the driver's own check.
      max_new_tokens = sp.max_new_tokens;
      if (const std::string why = loop_.length_refusal(static_cast<int64_t>(tokens.size()),
                                                       sp.max_new_tokens);
          !why.empty()) {
        record_pre_submit_failure(TerminalSlot::kFailed400);
        answer_too_long(res, why);
        return;
      }
      // Hermes tags that are special tokens would be stripped before the
      // parser saw them (vLLM Hermes2ProToolParser.adjust_request).
      // A V4 tool request keeps them too: the DSML markup may be special.
      // A forced reply is bare JSON with no tags, so it keeps the client's setting.
      if (tools_active && tool_decode_specials_ && !forced)
        sp.skip_special_tokens = false;
      prompt_tokens = static_cast<int>(tokens.size());
      id = next_id("chatcmpl-");
      model = model_id_;
      // Request priority: the engine seeds tnd_request_ctx.priority
      // from the body (clamped to >= 0 by parse_priority); a quota stage may
      // overwrite it. The default 0 passes no context, as before.
      tnd_request_ctx prio_ctx{};
      prio_ctx.priority = cr.priority;
      const tnd_request_ctx *ctx = cr.priority != 0 ? &prio_ctx : nullptr;
      if (id_release) {
        // An identity provider is loaded: the request keeps the context that stage
        // filled (tenant, policy, cache key, the reserved id). Its priority is the
        // body's, as without a provider: a priority an identity stage wrote is not
        // acted on in v1.0 (the start-up line in prepare_and_bind says so).
        rctx.priority = cr.priority;
        ctx = &rctx;
      }
      if (cr.stream) {
        sse_sink = std::make_shared<SseSink>();
        sr = loop_.submit(std::move(tokens), sp, cr.stop, sse_sink,
                          handler_entry_ns, deadline, std::move(grammar), ctx);
      } else {
        collect_sink = std::make_shared<CollectingSink>();
        sr = loop_.submit(std::move(tokens), sp, cr.stop, collect_sink,
                          handler_entry_ns, deadline, std::move(grammar), ctx);
      }
    } catch (const std::exception &) {
      record_pre_submit_failure(TerminalSlot::kFailed500);
      throw; // cpp-httplib produces its usual 500 — unchanged wire
    }

    if (sr.refused) {
      // Nothing was enqueued and the driver will never see this request: the
      // callback owns the terminal, as for the shutdown refusal below.
      record_pre_submit_failure(TerminalSlot::kFailedQueueFull);
      if (sse_sink)
        sse_sink->on_finish(0, "queue_full");
      if (collect_sink)
        collect_sink->on_finish(0, "queue_full");
      answer_queue_full(res, sr.refusal);
      return;
    }
    if (!sr.accepted) {
      // The loop is stopping or stopped: nothing was enqueued, no
      // ReqState exists, and the driver will never see this request, so
      // the callback owns the terminal and finishes the sink itself.
      record_pre_submit_failure(TerminalSlot::kFailedEngineUnavailable);
      res.status = 503;
      if (sse_sink)
        sse_sink->on_finish(0, "engine_unavailable");
      if (collect_sink)
        collect_sink->on_finish(0, "engine_unavailable");
      if (sleep_->refusing()) {
        answer_sleeping(res, *sleep_);
        return;
      }
      res.set_content(
          error_json("engine unavailable", "service_unavailable").dump(),
          "application/json");
      return;
    }

    // PHASE 3 — post-acceptance. The DRIVER owns the terminal from here on;
    // recording anything below would double-count.
    const uint64_t rid = sr.id;
    // From here `release` reads its usage from the sink, once the driver has
    // finished the request (IdentityRelease).
    if (id_release) [[unlikely]] {
      id_release->tenant_id = rctx.tenant_id;
      id_release->accepted(&loop_, sse_sink, collect_sink, prompt_tokens);
    }
    ServeLoop *loop = &loop_;
    try {
      TND_MAYBE_FAIL(FailStage::kPostAccept);
      if (cr.stream) {
        auto sink = sse_sink;
        if (deadline.stated() && stream_refused_before_first_event(*sink, res))
          return;
        // Harmony: the turn so far and how much of each channel was sent.
        struct HarmonyStream { std::string text; size_t sent_reasoning = 0, sent_content = 0; };
        auto hs = (harmony_ || think_split) ? std::make_shared<HarmonyStream>() : nullptr;
        // A streamed request with active tools: the reply goes
        // through the tool parser on this HTTP worker. Null for every other
        // request, which then runs the code below as before.
        struct ToolSse {
          ToolStream stream;
          bool role_sent = false;
          // A forced tool choice: the reply is JSON under a
          // grammar and this reads it; `stream` is then not fed.
          std::unique_ptr<ForcedToolStream> forced;
          bool named = false;
        };
        std::shared_ptr<ToolSse> ts;
        if (cr.tools_active()) {
          ts.reset(new ToolSse{ToolStream(tool_format_, cr.parallel_tool_calls,
                                          tool_decode_specials_ ? tool_stream_strip_ : nullptr),
                               false, nullptr, false});
          if (tool_choice_forced(cr)) {
            ts->forced.reset(new ForcedToolStream(cr.tool_choice, cr.tool_choice_name,
                                                  cr.parallel_tool_calls));
            ts->named = cr.tool_choice == ToolChoice::kNamed;
          }
        }
        res.set_chunked_content_provider(
            "text/event-stream",
            [sink, id, model, rid, loop, prompt_tokens, id_release, hs, ts, think_split,
             dsv4_view, think_start, include_usage = cr.include_usage](
                size_t /*offset*/, httplib::DataSink &data_sink) -> bool {
              // PHASE 3b — runs later, on a worker thread, after the
              // callback returned. No try above reaches here, and
              // every frame allocates. Unhandled, the stream would
              // close without request_abort and the driver would
              // record success{stop} for a stream the client never
              // got — inconsistent with the write-failure path below.
              try {
                TND_MAYBE_FAIL(FailStage::kProviderBody);
                if (ts && !ts->role_sent) {
                  // vLLM's first chunk: delta {"role": "assistant", "content": ""}.
                  ts->role_sent = true;
                  ChatCompletionChunk first = ChatCompletionChunk::delta(id, model, "", 0);
                  first.role = "assistant";
                  const std::string frame = "data: " + first.to_json().dump() + "\n\n";
                  if (!data_sink.write(frame.data(), frame.size())) {
                    loop->request_abort(rid);
                    return false;
                  }
                  return true;
                }
                std::string delta;
                bool done = false;
                std::string finish_reason;
                if (next_or_client_gone(*sink, data_sink, delta, done, finish_reason)) {
                  ChatCompletionChunk chunk =
                      ChatCompletionChunk::delta(id, model, delta, 0);
                  if (ts) {
                    // Content and calls come from the tool parser. It holds
                    // back text that may be the start of a tool marker.
                    // A forced tool choice is bare JSON under a grammar: it has
                    // no reasoning block and no tool markup, so it skips both views below.
                    ToolStreamDelta d;
                    if (ts->forced) {
                      d = ts->forced->push(delta, /*final=*/false);
                    } else {
                      // A thinking reply: the reasoning is split off first
                      // (thinking_view), and only the answer after
                      // `</think>` reaches the parser; hs->sent_content counts
                      // the answer bytes fed to it.
                      std::string fresh = std::move(delta);
                      if (think_split) {
                        hs->text += fresh;
                        ThinkReplyView v =
                            thinking_view(hs->text, /*final=*/false, dsv4_view, think_start);
                        chunk.reasoning =
                            v.reasoning.substr(std::min(hs->sent_reasoning, v.reasoning.size()));
                        hs->sent_reasoning = v.reasoning.size();
                        fresh = v.content.substr(std::min(hs->sent_content, v.content.size()));
                        hs->sent_content = std::max(hs->sent_content, v.content.size());
                      }
                      d = ts->stream.push(fresh, /*final=*/false);
                    }
                    chunk.content = std::move(d.content);
                    chunk.tool_calls = std::move(d.tool_calls);
                    if (hs && !think_split && !ts->forced) {
                      const HarmonyView v = harmony_view(ts->stream.text());
                      chunk.reasoning =
                          v.reasoning.substr(std::min(hs->sent_reasoning, v.reasoning.size()));
                      hs->sent_reasoning = v.reasoning.size();
                    }
                    if (chunk.content.empty() && chunk.reasoning.empty() &&
                        chunk.tool_calls.is_null())
                      return true;  // held back, or a marker only: nothing to send yet
                  } else if (hs) {
                    hs->text += delta;
                    HarmonyView v;
                    if (think_split) {
                      ThinkReplyView d =
                          thinking_view(hs->text, /*final=*/false, dsv4_view, think_start);
                      v.reasoning = std::move(d.reasoning);
                      v.content = std::move(d.content);
                    } else {
                      v = harmony_view(hs->text);
                    }
                    chunk.content = v.content.substr(std::min(hs->sent_content, v.content.size()));
                    chunk.reasoning =
                        v.reasoning.substr(std::min(hs->sent_reasoning, v.reasoning.size()));
                    hs->sent_content = v.content.size();
                    hs->sent_reasoning = v.reasoning.size();
                    if (chunk.content.empty() && chunk.reasoning.empty())
                      return true;  // a header or marker only: nothing to send yet
                  }
                  std::string frame =
                      "data: " + chunk.to_json().dump() + "\n\n";
                  if (!data_sink.write(frame.data(), frame.size())) {
                    // Client is gone. Hand it to the driver,
                    // which records exactly one cancelled.
                    if (id_release) id_release->client_gone.store(true);
                    loop->request_abort(rid);
                    return false;
                  }
                  return true;
                }
                // Stream finished. A thinking reply cut before `</think>`
                // still holds back a tail that looked like the marker's
                // start; it is reasoning now, so send it before the final
                // chunk.
                // With tools, an answer tail goes to the tool parser's last push.
                std::string answer_tail;
                if (hs && think_split) {
                  ThinkReplyView d =
                      thinking_view(hs->text, /*final=*/true, dsv4_view, think_start);
                  ChatCompletionChunk tail = ChatCompletionChunk::delta(id, model, "", 0);
                  tail.content = d.content.substr(std::min(hs->sent_content, d.content.size()));
                  tail.reasoning =
                      d.reasoning.substr(std::min(hs->sent_reasoning, d.reasoning.size()));
                  hs->sent_content = std::max(hs->sent_content, d.content.size());
                  hs->sent_reasoning = d.reasoning.size();
                  if (ts) {
                    answer_tail = tail.content;
                    tail.content.clear();
                  }
                  if (!tail.content.empty() || !tail.reasoning.empty()) {
                    std::string f = "data: " + tail.to_json().dump() + "\n\n";
                    data_sink.write(f.data(), f.size());
                  }
                }
                // Stream finished: final chunk + [DONE], then close.
                ChatCompletionChunk last =
                    ChatCompletionChunk::final_(id, model, finish_reason, 0);
                if (ts) {
                  // The end of the reply releases held text and a call cut
                  // by max_tokens; both ride in the final chunk's delta.
                  ToolStreamDelta d = ts->forced ? ts->forced->push("", /*final=*/true)
                                                 : ts->stream.push(answer_tail, /*final=*/true);
                  last.content = std::move(d.content);
                  last.tool_calls = std::move(d.tool_calls);
                  // vLLM resolve_finish_reason: "tool_calls" only when the
                  // engine stopped on its own; "length" stays "length". A
                  // forced named function reports the engine's reason.
                  const bool calls_sent =
                      ts->forced ? ts->forced->calls_sent() : ts->stream.calls_sent();
                  if (calls_sent && finish_reason == "stop" && !ts->named)
                    last.finish_reason = "tool_calls";
                }
                std::string fin = "data: " + last.to_json().dump() + "\n\n";
                data_sink.write(fin.data(), fin.size());
                if (include_usage) {
                  // Sent AFTER the final chunk and BEFORE [DONE],
                  // with an empty choices array, per the OpenAI
                  // stream_options contract. completion_tokens is
                  // the driver's generated-token counter, not the
                  // delta count.
                  std::string u =
                      "data: " +
                      usage_chunk_json(
                          id, model, "chat.completion.chunk", prompt_tokens,
                          static_cast<int>(sink->completion_tokens()),
                          static_cast<int>(sink->cached_tokens()))
                          .dump() +
                      "\n\n";
                  data_sink.write(u.data(), u.size());
                }
                const char kDone[] = "data: [DONE]\n\n";
                data_sink.write(kDone, sizeof(kDone) - 1);
                // The stream is complete. Return true: false tells
                // cpp-httplib the response failed, and it then closes the
                // connection without "Connection: close". A keep-alive client
                // reuses that connection and its next request fails.
                data_sink.done();
                return true;
              } catch (const ClientGone &) {
                // The client left while the request waited for its next token.
                if (id_release) id_release->client_gone.store(true);
                loop->request_abort(rid);
                return false;
              } catch (const std::exception &) {
                // Same route as a write failure, and no counter: if
                // the engine already finished, the latch makes this
                // abort a no-op and the success stands.
                if (id_release) id_release->host_failed.store(true);
                loop->request_abort(rid);
                return false;
              }
            },
            [flight](bool) {});
        return;
      }

      // Non-streaming: collect, wait for finish, return one JSON body.
      std::string text = text_or_client_gone(*collect_sink);
      // Was collect_sink->deltas.size(), which under-counts every token
      // whose bytes the detokenizer held back. Now the driver's count.
      const int completion_tokens =
          static_cast<int>(collect_sink->completion_tokens);
      if (collect_sink->refused) {
        answer_queue_timeout(res, collect_sink->refusal);
        return;
      }
      if (collect_sink->finish_reason == "prompt_too_long") {
        // The driver refused it at admission. The pre-submit check above makes
        // this unreachable from HTTP; it stays so a refusal is never a 200.
        answer_too_long(res, loop_.length_refusal(prompt_tokens, max_new_tokens));
        return;
      }
      if (collect_sink->finish_reason == "error") {
        // The forward ran out of GPU memory twice for this request
        // (ServeLoop::recover_forward_oom_); the server is still serving.
        res.status = 503;
        res.set_content(error_json("the model forward ran out of GPU memory; the request "
                                   "was not completed, retry it", "server_error").dump(),
                        "application/json");
        return;
      }
      if (tool_choice_forced(cr)) {
        // It is read from the raw reply: a forced reply has no `</think>` block to split.
        // A forced tool choice: the reply is JSON under a grammar.
        // vLLM's response for it: content "" (not null), the calls built from
        // the JSON, and "tool_calls" as the reason only for "required"; a
        // named function keeps the engine's reason (resolve_finish_reason).
        // check_tool_request refused Harmony, so there is no channel view.
        ToolParseResult tool_result = parse_forced_tool_calls(cr.tool_choice, cr.tool_choice_name, text);
        const std::string &engine_reason = collect_sink->finish_reason;
        if (tool_result.calls.empty()) {
          // vLLM drops an empty tool_calls key: an ordinary message.
          json out = full_chat_response(id, model, "", engine_reason, prompt_tokens,
                                        completion_tokens,
                                        static_cast<int>(collect_sink->cached_tokens), "");
          res.set_content(out.dump(), "application/json");
          return;
        }
        const bool required = cr.tool_choice == ToolChoice::kRequired;
        nlohmann::ordered_json out = full_chat_tool_response(
            id, model, "", tool_calls_json(tool_result.calls, cr.parallel_tool_calls),
            required && engine_reason == "stop" ? "tool_calls" : engine_reason, prompt_tokens,
            completion_tokens, static_cast<int>(collect_sink->cached_tokens), "");
        out["choices"][0]["message"]["content"] = "";
        res.set_content(out.dump(), "application/json");
        return;
      }
      std::string reasoning;
      // A thinking reply: the reasoning ends at `</think>`; the tool parser
      // below reads only the answer after it.
      if (think_split) {
        ThinkReplyView v = thinking_view(text, /*final=*/true, dsv4_view, think_start);
        text = std::move(v.content);
        reasoning = std::move(v.reasoning);
      }
      // Tool calls. Parsed before the Harmony view below replaces
      // `text` with the final channel.
      ToolParseResult tool_result;
      const bool parse_tools = cr.tools_active();
      if (parse_tools)
        tool_result = parse_tool_calls(tool_format_, text);
      if (harmony_) {
        HarmonyView v = harmony_view(text);
        text = std::move(v.content);
        reasoning = std::move(v.reasoning);
      } else if (parse_tools) {
        text = std::move(tool_result.content);
        if (tool_decode_specials_ && tool_stream_strip_)
          strip_special_texts(text, *tool_stream_strip_, {});
      }
      if (!tool_result.calls.empty()) {
        // vLLM resolve_finish_reason: "tool_calls" only when the engine stopped
        // on its own; a reply cut by max_tokens keeps "length".
        const std::string finish =
            collect_sink->finish_reason == "stop" ? "tool_calls" : collect_sink->finish_reason;
        const nlohmann::ordered_json out = full_chat_tool_response(
            id, model, text, tool_calls_json(tool_result.calls, cr.parallel_tool_calls), finish,
            prompt_tokens, completion_tokens, static_cast<int>(collect_sink->cached_tokens),
            reasoning);
        res.set_content(out.dump(), "application/json");
        return;
      }
      json out =
          full_chat_response(id, model, text, collect_sink->finish_reason,
                             prompt_tokens, completion_tokens,
                             static_cast<int>(collect_sink->cached_tokens), reasoning);
      res.set_content(out.dump(), "application/json");
    } catch (const ClientGone &) {
      // The client left while its request waited or ran. The driver records
      // one cancelled terminal and frees the request's blocks; nobody reads a
      // response, so none is written.
      if (id_release) id_release->client_gone.store(true);
      loop_.request_abort(rid);
      res.status = 499;
    } catch (const std::exception &) {
      // No counter: the request is in states_ and the driver WILL record
      // exactly one terminal for it.
      if (id_release) id_release->host_failed.store(true);
      loop_.request_abort(rid);
      throw;
    }
  });

  // POST /v1/completions
  add_inference_route(kRouteCompletions, [this](const httplib::Request &req,
                                           httplib::Response &res,
                                           IdentityCall &idc) {
#ifdef TND_HAS_DISCOVERY
    // FIRST statement: gateway admission — see the chat endpoint above.
    if (gateway_hook(gateway_router_, req, res))
      return;
#endif
    const auto flight = track_flight(gate_, res); // in flight until ~Response
    const uint64_t handler_entry_ns =
        (metrics_ != nullptr && metrics_->recording()) ? now_ns() : 0;

    // Identity. The table made the first call, before the body is
    // parsed, with the context that already holds this request's id. The
    // second call below sees the model. `release` goes to the stage once this
    // request ends, with the same id, unless the second call rejects.
    const std::shared_ptr<IdentityRelease> id_release = idc.release;
    tnd_request_ctx &rctx = idc.rctx;

    // PHASE 1 — decode.
    CompletionRequest cr;
    AdmissionDeadline deadline; // none unless the client stated one
    try {
      TND_MAYBE_FAIL(FailStage::kDecode);
      cr = CompletionRequest::from_json(req.body, sampling_defaults_);
      deadline = deadline_of(parse_deadline_ms(req), handler_entry_ns);
    } catch (const std::exception &e) {
      record_pre_submit_failure(TerminalSlot::kFailed400);
      res.status = 400;
      res.set_content(error_json(e.what(), "invalid_request_error").dump(),
                      "application/json");
      return;
    }

    if (id_release && identity_ != nullptr) [[unlikely]] {
      // Only the second call's context writes count (admission.h): it starts
      // from the context the host set, with the id the host reserved.
      rctx = tnd_request_ctx{};
      idc.host_fields();
      uint32_t v = TND_ADMIT_ADMIT;
      const bool go = identity_admits(identity_, identity_ctx_, kRoutes[kRouteCompletions], req, res,
                                      &rctx, &cr.model, &v, &idc.max_tokens_cap);
      idc.host_fields(); // submit takes the reserved id, not one the provider wrote
      if (!go) {
        if (v == TND_ADMIT_REJECT) id_release->armed = false;
        return;
      }
    }

    // PHASE 1b — structured output. Skipped for a request
    // with no response_format / structured_outputs. A refusal or a grammar
    // XGrammar rejects is a 400; a compile that missed the stated deadline is
    // a 503. Either is the callback's terminal; nothing was enqueued.
    std::shared_ptr<tnd::GrammarState> grammar;
    if (cr.grammar.active()) {
      std::string why;
      try {
        if (!resolve_grammar(cr.grammar, cr.sampling, deadline, &grammar, &why)) {
          record_pre_submit_failure(TerminalSlot::kFailed400);
          res.status = 400;
          res.set_content(error_json(why, "invalid_request_error").dump(),
                          "application/json");
          return;
        }
      } catch (const GrammarCompileTimeout &e) {
        record_pre_submit_failure(TerminalSlot::kFailedTimeout);
        answer_grammar_timeout(res, e.what(), deadline);
        return;
      }
    }

    // PHASE 2 — pre-acceptance. No chat template on this endpoint: the
    // prompt is taken raw, so kTemplate is deliberately not injected here.
    SubmitResult sr;
    std::shared_ptr<SseSink> sse_sink;
    std::shared_ptr<CollectingSink> collect_sink;
    int prompt_tokens = 0;
    int max_new_tokens = 0; // after the DEGRADE cap: what the driver checks
    std::string id, model;
    try {
      TND_MAYBE_FAIL(FailStage::kTokenize);
      std::vector<int32_t> tokens =
          cr.has_prompt_token_ids ? std::move(cr.prompt_token_ids) : tok_.encode_prompt(cr.prompt);
      // An empty prompt is never scheduled, so the request would wait forever
      // and hold its client (and, at the queue head, other requests). A token
      // id past the vocabulary would index past the embedding table.
      std::string bad;
      if (tokens.empty())
        bad = "'prompt' cannot be empty";
      const int vocab = loop_.mask_vocab_size();
      for (const int32_t t : tokens)
        if (vocab > 0 && t >= vocab) {
          bad = "'prompt' token id " + std::to_string(t) + " is outside the vocabulary (" +
                std::to_string(vocab) + " ids)";
          break;
        }
      if (!bad.empty()) {
        record_pre_submit_failure(TerminalSlot::kFailed400);
        res.status = 400;
        res.set_content(error_json(bad, "invalid_request_error").dump(), "application/json");
        return;
      }
      ServerSamplingParams sp = cr.to_sampling_params();
      if (idc.max_tokens_cap != 0 && sp.max_new_tokens > 0 &&
          static_cast<uint32_t>(sp.max_new_tokens) > idc.max_tokens_cap) [[unlikely]]
        sp.max_new_tokens = static_cast<int>(idc.max_tokens_cap); // DEGRADE (admission.h)
      // Prompt plus max_tokens past what this engine can hold is a 400 here,
      // before submit, so a stream gets it before its first byte. Without this
      // the driver refused it later with "prompt_too_long" and the client got
      // 200. ServeLoop::length_refusal is the driver's own check.
      max_new_tokens = sp.max_new_tokens;
      if (const std::string why = loop_.length_refusal(static_cast<int64_t>(tokens.size()),
                                                       sp.max_new_tokens);
          !why.empty()) {
        record_pre_submit_failure(TerminalSlot::kFailed400);
        answer_too_long(res, why);
        return;
      }
      prompt_tokens = static_cast<int>(tokens.size());
      id = next_id("cmpl-");
      model = model_id_;
      // Request priority: the engine seeds tnd_request_ctx.priority
      // from the body (clamped to >= 0 by parse_priority); a quota stage may
      // overwrite it. The default 0 passes no context, as before.
      tnd_request_ctx prio_ctx{};
      prio_ctx.priority = cr.priority;
      const tnd_request_ctx *ctx = cr.priority != 0 ? &prio_ctx : nullptr;
      if (id_release) {
        // An identity provider is loaded: the request keeps the context that stage
        // filled (tenant, policy, cache key, the reserved id). Its priority is the
        // body's, as without a provider: a priority an identity stage wrote is not
        // acted on in v1.0 (the start-up line in prepare_and_bind says so).
        rctx.priority = cr.priority;
        ctx = &rctx;
      }
      if (cr.stream) {
        sse_sink = std::make_shared<SseSink>();
        sr = loop_.submit(std::move(tokens), sp, cr.stop, sse_sink,
                          handler_entry_ns, deadline, std::move(grammar), ctx);
      } else {
        collect_sink = std::make_shared<CollectingSink>();
        sr = loop_.submit(std::move(tokens), sp, cr.stop, collect_sink,
                          handler_entry_ns, deadline, std::move(grammar), ctx);
      }
    } catch (const std::exception &) {
      record_pre_submit_failure(TerminalSlot::kFailed500);
      throw;
    }

    if (sr.refused) { // see the chat endpoint above
      record_pre_submit_failure(TerminalSlot::kFailedQueueFull);
      if (sse_sink)
        sse_sink->on_finish(0, "queue_full");
      if (collect_sink)
        collect_sink->on_finish(0, "queue_full");
      answer_queue_full(res, sr.refusal);
      return;
    }
    if (!sr.accepted) {
      record_pre_submit_failure(TerminalSlot::kFailedEngineUnavailable);
      res.status = 503;
      if (sse_sink)
        sse_sink->on_finish(0, "engine_unavailable");
      if (collect_sink)
        collect_sink->on_finish(0, "engine_unavailable");
      if (sleep_->refusing()) {
        answer_sleeping(res, *sleep_);
        return;
      }
      res.set_content(
          error_json("engine unavailable", "service_unavailable").dump(),
          "application/json");
      return;
    }

    // PHASE 3 — the driver owns the terminal.
    const uint64_t rid = sr.id;
    // From here `release` reads its usage from the sink, once the driver has
    // finished the request (IdentityRelease).
    if (id_release) [[unlikely]] {
      id_release->tenant_id = rctx.tenant_id;
      id_release->accepted(&loop_, sse_sink, collect_sink, prompt_tokens);
    }
    ServeLoop *loop = &loop_;
    try {
      TND_MAYBE_FAIL(FailStage::kPostAccept);
      if (cr.stream) {
        auto sink = sse_sink;
        if (deadline.stated() && stream_refused_before_first_event(*sink, res))
          return;
        res.set_chunked_content_provider(
            "text/event-stream",
            [sink, id, model, rid, loop, prompt_tokens, id_release,
             include_usage = cr.include_usage](
                size_t /*offset*/, httplib::DataSink &data_sink) -> bool {
              try { // PHASE 3b
                TND_MAYBE_FAIL(FailStage::kProviderBody);
                std::string delta;
                bool done = false;
                std::string finish_reason;
                if (next_or_client_gone(*sink, data_sink, delta, done, finish_reason)) {
                  std::string frame =
                      "data: " +
                      ChatCompletionChunk::delta(id, model, delta, 0)
                          .to_json()
                          .dump() +
                      "\n\n";
                  if (!data_sink.write(frame.data(), frame.size())) {
                    if (id_release) id_release->client_gone.store(true);
                    loop->request_abort(rid);
                    return false;
                  }
                  return true;
                }
                std::string fin =
                    "data: " +
                    ChatCompletionChunk::final_(id, model, finish_reason, 0)
                        .to_json()
                        .dump() +
                    "\n\n";
                data_sink.write(fin.data(), fin.size());
                if (include_usage) {
                  // Sent AFTER the final chunk and BEFORE [DONE],
                  // with an empty choices array, per the OpenAI
                  // stream_options contract. completion_tokens is
                  // the driver's generated-token counter, not the
                  // delta count.
                  std::string u =
                      "data: " +
                      usage_chunk_json(
                          id, model, "text_completion", prompt_tokens,
                          static_cast<int>(sink->completion_tokens()),
                          static_cast<int>(sink->cached_tokens()))
                          .dump() +
                      "\n\n";
                  data_sink.write(u.data(), u.size());
                }
                const char kDone[] = "data: [DONE]\n\n";
                data_sink.write(kDone, sizeof(kDone) - 1);
                // The stream is complete. Return true: false tells
                // cpp-httplib the response failed, and it then closes the
                // connection without "Connection: close". A keep-alive client
                // reuses that connection and its next request fails.
                data_sink.done();
                return true;
              } catch (const ClientGone &) {
                if (id_release) id_release->client_gone.store(true);
                loop->request_abort(rid);
                return false;
              } catch (const std::exception &) {
                if (id_release) id_release->host_failed.store(true);
                loop->request_abort(rid);
                return false;
              }
            },
            [flight](bool) {});
        return;
      }

      std::string text = text_or_client_gone(*collect_sink);
      // Was collect_sink->deltas.size(), which under-counts every token
      // whose bytes the detokenizer held back. Now the driver's count.
      const int completion_tokens =
          static_cast<int>(collect_sink->completion_tokens);
      if (collect_sink->refused) {
        answer_queue_timeout(res, collect_sink->refusal);
        return;
      }
      if (collect_sink->finish_reason == "prompt_too_long") {
        // The driver refused it at admission. The pre-submit check above makes
        // this unreachable from HTTP; it stays so a refusal is never a 200.
        answer_too_long(res, loop_.length_refusal(prompt_tokens, max_new_tokens));
        return;
      }
      if (collect_sink->finish_reason == "error") {
        // The forward ran out of GPU memory twice for this request
        // (ServeLoop::recover_forward_oom_); the server is still serving.
        res.status = 503;
        res.set_content(error_json("the model forward ran out of GPU memory; the request "
                                   "was not completed, retry it", "server_error").dump(),
                        "application/json");
        return;
      }
      json out =
          full_completion_response(id, model, text, collect_sink->finish_reason,
                                   prompt_tokens, completion_tokens,
                                   static_cast<int>(collect_sink->cached_tokens));
      res.set_content(out.dump(), "application/json");
    } catch (const ClientGone &) {
      if (id_release) id_release->client_gone.store(true);
      loop_.request_abort(rid); // see the chat endpoint above
      res.status = 499;
    } catch (const std::exception &) {
      if (id_release) id_release->host_failed.store(true);
      loop_.request_abort(rid);
      throw;
    }
  });

  if (registered != kRouteCount) // a table row with no handler
    throw std::logic_error("http_server: " + std::to_string(registered) + " routes registered, " +
                           std::to_string(static_cast<size_t>(kRouteCount)) + " in the table");
  bound_port_ = tnd::http::bind_server(*srv_, host_, port_, &bind_error_);
  return bound_port_;
}

void HttpServer::listen_after_bind() { srv_->listen_after_bind(); }

void HttpServer::listen() {
  // prepare_and_bind() returning IS the synchronisation a test needs — no
  // sleep. A second call returns the port Server::serve already bound.
  if (prepare_and_bind() < 0)
    throw std::runtime_error(bind_error_);
  listen_after_bind();
}

bool HttpServer::begin_drain() {
  std::lock_guard<std::mutex> lk(drain_mu_);
  shutdown_drain_.store(true, std::memory_order_seq_cst);
  if (!loop_.begin_drain())
    return false;
  gate_->draining.store(true, std::memory_order_seq_cst);
  return true;
}

bool HttpServer::wait_drained(std::chrono::milliseconds cap) {
  std::unique_lock<std::mutex> lk(gate_->mu);
  return gate_->cv.wait_for(lk, cap, [this] {
    return gate_->open.load(std::memory_order_seq_cst) == 0;
  });
}

int HttpServer::in_flight() const {
  return gate_->open.load(std::memory_order_acquire);
}

void HttpServer::stop() {
  // httplib::Server::stop() shuts the listen socket and flips the run flag, so
  // a thread blocked in listen()'s accept loop returns promptly. It is itself
  // idempotent (flag + socket close), so this is safe to call repeatedly and
  // from a thread other than the one blocked in listen().
  if (srv_) {
    srv_->stop();
  }
}

} // namespace server
} // namespace tnd
