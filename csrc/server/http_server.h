#ifndef TND_SERVER_HTTP_SERVER_H
#define TND_SERVER_HTTP_SERVER_H

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "csrc/server/engine_metrics_page.h"
#include "csrc/server/openai_schema.h"
#include "csrc/server/tool_calls.h"
#include "csrc/server/sleep_control.h"

// Forward-declare httplib so the public header does not pull the (large,
// header-only) cpp-httplib into every consumer (e.g. the pybind module).
namespace httplib {
class Server;
}

// The ADMISSION call table (include/tnd/plugin/admission.h).
struct tnd_admission_v1;

// Gateway routing seam (Part B step 4). FORWARD DECLARATION ONLY, and the
// pointer member below is UNCONDITIONAL — never behind #ifdef
// TND_HAS_DISCOVERY. HttpServer's layout is shared by tnd_server (which defines
// TND_HAS_DISCOVERY when the discovery block is built), _tnd_server, and
// tnd_server_http_testing (a separate TEST-ONLY compilation of http_server.cpp
// with different definitions). A conditional data member would give those
// translation units different sizeof(HttpServer)/member offsets for the same
// class and break them the moment they meet — the classic ODR/ABI mismatch. The
// hook site compiles the CALL out instead (http_server.cpp guards the call, and
// the pointer is simply never set in a build without the gateway library).
namespace tnd {
namespace distributed {
class GatewayRouter;
}
} // namespace tnd

namespace tnd {
class GrammarState;
namespace tokenize {
class Tokenizer;
}
namespace server {

class ServeLoop;
class ChatTemplate;
class GrammarCompilerService;
struct AdmissionDeadline;
// The count of in-flight inference requests and the drain flag (http_server.cpp).
struct DrainGate;

#ifdef TND_TESTING
// Test-only fault injection. The failure paths that matter here are all
// exception paths inside the two POST callbacks, and none of them can be
// provoked by a request body: a null message content becomes an empty string
// before the template ever sees it, and the tokenizer does not throw on
// well-formed input. The hook names the stage so a test can pick exactly one.
enum class FailStage {
  kDecode,       // both endpoints, phase 1, immediately before from_json
  kTemplate,     // chat endpoint only — /v1/completions applies no template
  kTokenize,     // both endpoints, before tokenization
  kPostAccept,   // both endpoints, phase 3, right after an accepted submit
  kProviderBody, // streaming only, first statement inside the provider lambda
};
using FailHook = void (*)(FailStage);
void set_fail_hook(FailHook h);
#endif

// HTTP/SSE front end for the C++-native OpenAI server. Owns no engine state:
// it parses requests, applies the chat template, encodes via the tokenizer,
// submits to the ServeLoop, and fans results back out (SSE for stream, full
// JSON otherwise). All engine mutation happens on the ServeLoop driver thread;
// HTTP worker threads only submit + drain sinks.
class HttpServer {
public:
  // metrics is non-owning and may be null. HTTP workers record ONE thing: the
  // terminal for a request that failed before submit and therefore never
  // reached the driver. Everything after acceptance belongs to the driver.
  // sampling_defaults supplies the value for every sampling field a request
  // body omits — the checkpoint's own generation_config.json, read at startup.
  // Default-constructed, it is the protocol default and nothing changes.
  HttpServer(ServeLoop &loop, ChatTemplate &tmpl, tnd::tokenize::Tokenizer &tok,
             std::string model_id, std::string host, int port,
             EngineMetricsPage *metrics = nullptr,
             ServerSamplingParams sampling_defaults = {});
  ~HttpServer();
  HttpServer(const HttpServer &) = delete;
  HttpServer &operator=(const HttpServer &) = delete;

  // Registers routes and blocks in the accept loop until stop() is called.
  // Throws std::runtime_error(bind_error()) when the port does not bind.
  void listen();
  void stop();

  // Bind without serving, so a test can learn the port before traffic starts.
  // Routes are registered exactly once however often this is called; a second
  // call is a no-op returning the already-bound port. Returns -1 on failure,
  // and bind_error() then says why. port_ == 0 binds an ephemeral port. The
  // socket takes SO_REUSEADDR only (tnd::http::bind_server), so a port another
  // process listens on fails here instead of sharing its connections.
  int prepare_and_bind();
  // "cannot bind <host>:<port>: <reason>" after a failed prepare_and_bind();
  // empty otherwise.
  const std::string &bind_error() const { return bind_error_; }
  // Serve on the socket prepare_and_bind() opened. Blocks until stop().
  void listen_after_bind();
  int bound_port() const { return bound_port_; }

  // Drain. begin_drain() puts the
  // loop into its drain and, when the loop agreed, makes /health answer 503.
  // The listener stays open and every accepted request is served to its last
  // byte. Returns the loop's answer: false under the EP convoy or when the
  // loop is not accepting, and then nothing changed.
  bool begin_drain();
  // Blocks until no inference request is in flight, or until `cap` has passed.
  // In flight: from the handler's start until cpp-httplib has written the
  // response and destroyed it, so a stream's final chunk and [DONE] are out.
  // True when the count reached zero. Call after begin_drain().
  bool wait_drained(std::chrono::milliseconds cap);
  // Inference requests in flight now (POST /v1/chat/completions, /v1/completions).
  int in_flight() const;

  // Sleep and wake. The
  // routes POST /sleep, POST /wake_up and GET /is_sleeping follow vLLM's. The
  // memory work is the owner's: `release(level)` frees GPU memory, `restore`
  // puts it back; each returns "" on success, else the reason. Unset, /sleep
  // answers 501 with the reason given to set_sleep_unavailable.
  void set_sleep_hooks(std::function<std::string(int)> release,
                       std::function<std::string(int)> restore);
  void set_sleep_unavailable(std::string reason);
  // The three sleep routes answer loopback peers only (403 otherwise) unless
  // `allow` is true: the operator's opt-in, `tnd.serve --sleep-remote`
  // (default off). A peer-address check like a bind address, not auth.
  void set_sleep_remote(bool allow);
  SleepControl &sleep_control() { return *sleep_; }
  // Test seam: runs inside the wake's reopen, after its SIGTERM check and before
  // the reopen, with drain_mu_ held. Set before traffic; never set in serving.
  void set_reopen_window_hook_for_test(std::function<void()> hook);

  // Install the gateway router (Part B step 4). Non-owning: Server owns the
  // router and MUST clear this to nullptr before destroying it (Server::stop()
  // does). nullptr — the default, and the only value in any build without
  // TND_ENABLE_DISCOVERY — makes the per-request hook a no-op, so the request
  // path is byte-identical to the pre-gateway server.
  void set_gateway_router(tnd::distributed::GatewayRouter *r) {
    gateway_router_ = r;
  }

  // The route table (R-16): every route this server registers, with its
  // method (TND_HTTP_*) and route class (TND_ROUTE_*). The identity stage of
  // ADMISSION runs on every row; quota and capacity only on inference rows.
  struct RouteDecl {
    const char *path;
    uint32_t method;
    uint32_t route_class;
  };
  static const RouteDecl *route_table(size_t *n);

  // The identity-stage provider. The constructor reads it from the plugin host
  // (tnd_ph_admission); null is the builtin, which admits every request with
  // one branch per request. Tests may install one before prepare_and_bind().
  void set_identity_provider(const tnd_admission_v1 *p, void *ctx) {
    identity_ = p;
    identity_ctx_ = ctx;
  }
  // Install the structured-output compiler. Non-owning: the owner
  // outlives this server's accept loop. nullptr (the default) answers every
  // request that carries a grammar with 400; a request with none is unchanged.
  void set_grammar_compiler(GrammarCompilerService *c) { grammar_compiler_ = c; }
  // `<think>` or `</think>` is a special token: the Jinja reasoning split is off.
  bool think_tags_special() const { return think_tags_special_; }

private:
  // Structured output, on the HTTP worker thread: refuse what this server
  // cannot mask (ServeLoop::grammar_refusal), else compile spec. True with
  // *out set; false with *why holding the text of the 400 (a refusal,
  // min_tokens > 0, or a grammar XGrammar rejects). Throws
  // GrammarCompileTimeout when the compile missed the request's stated
  // deadline: the handler answers 503. Called only for an active spec.
  bool resolve_grammar(const GrammarSpec &spec, const ServerSamplingParams &sp,
                       const AdmissionDeadline &deadline,
                       std::shared_ptr<tnd::GrammarState> *out, std::string *why);
  std::string next_id(const char *prefix);
  // Record a pre-submit terminal. Only ever called for a request that has no
  // id and never entered states_, so it cannot double-count with the driver.
  void record_pre_submit_failure(TerminalSlot slot);

  ServeLoop &loop_;
  ChatTemplate &tmpl_;
  tnd::tokenize::Tokenizer &tok_;
  std::string model_id_;
  std::string host_;
  int port_;
  std::unique_ptr<httplib::Server> srv_;
  std::atomic<uint64_t> id_counter_{0};
  EngineMetricsPage *metrics_ = nullptr;
  ServerSamplingParams sampling_defaults_;
  // gpt-oss: replies are Harmony messages; the chat routes return the `final` channel as
  // `content` and `analysis` as `reasoning_content` (harmony_view). Set once, at construction,
  // from the vocabulary: `<|channel|>` is one token only in a Harmony tokenizer.
  bool harmony_ = false;
  // `<think>` or `</think>` is a special token of this tokenizer: the Jinja
  // reasoning split (think_reply_view) is then off, as a decode that skips
  // special tokens drops the tags it reads.
  bool think_tags_special_ = false;
  // The model's tool format, chosen once at construction from the
  // chat template's source and the tokenizer (detect_tool_format). kNone: a
  // request with active tools is answered 400.
  ToolFormat tool_format_ = ToolFormat::kNone;
  // Hermes only: true when `<tool_call>` is a special token of this tokenizer.
  // A tool request then decodes with special tokens kept, and every other
  // special token's text (special_texts_) is removed from the content.
  bool tool_tags_special_ = false;
  // A request with active tools decodes with special tokens kept: Hermes when
  // tool_tags_special_; DeepSeek-V4 always (the DSML markup reaches the parser
  // whether or not the checkpoint marks it special).
  bool tool_decode_specials_ = false;
  std::vector<std::string> special_texts_;
  // special_texts_ without the tool markup (Hermes: the two tags; V4: every
  // text holding "｜DSML｜"), plus V4's BOS and EOS: what a tool request strips
  // from its content (StreamTextFilter, strip_special_texts). Null unless
  // tool_decode_specials_.
  std::shared_ptr<const std::vector<std::string>> tool_stream_strip_;
  bool prepared_ = false;
  // Shared with every in-flight request's token, so a token that outlives this
  // object (a worker still unwinding) lowers a live count.
  std::shared_ptr<DrainGate> gate_;
  // Sleep state machine (sleep_control.h); one per server, registered as the
  // engine's lifecycle table target while this server lives.
  std::unique_ptr<SleepControl> sleep_;
  // Set by begin_drain (SIGTERM): a wake never reopens a rank that is stopping.
  std::atomic<bool> shutdown_drain_{false};
  // Orders begin_drain (SIGTERM) against sleep's begin_quiesce and reopen: each
  // reads or writes shutdown_drain_ and the drain gate in one critical section.
  // Taken only by those three calls, never on a step.
  std::mutex drain_mu_;
  // --sleep-remote: let non-loopback peers use the sleep routes (default off).
  std::atomic<bool> sleep_remote_{false};
  std::function<void()> reopen_window_for_test_; // set_reopen_window_hook_for_test
  int bound_port_ = -1;
  std::string bind_error_;
  // Gateway routing seam (Part B step 4). UNCONDITIONAL — see the
  // forward-declaration comment above: this member exists in EVERY build, so
  // all translation units share one layout. Non-owning; nullptr unless Server
  // installed a router (discovery builds only).
  tnd::distributed::GatewayRouter *gateway_router_ = nullptr;
  const tnd_admission_v1 *identity_ = nullptr;
  void *identity_ctx_ = nullptr;
  // True when an EVENTS provider subscribes to USAGE: each inference request then
  // takes one place in the USAGE share at admission (prepare_and_bind sets it).
  bool usage_events_ = false;
  // Structured output. UNCONDITIONAL member, as above. Non-owning.
  GrammarCompilerService *grammar_compiler_ = nullptr;
};

} // namespace server
} // namespace tnd

#endif // TND_SERVER_HTTP_SERVER_H
