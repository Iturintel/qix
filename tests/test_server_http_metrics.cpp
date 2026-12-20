// HTTP-layer terminal accounting: the pre-submit failures the callback owns, the
// 503 refusal, and the post-acceptance paths where the callback must record
// NOTHING because the driver already will.
//
// GPU-free and never skipped: a real ServeLoop with a stub forward callback, a
// real HttpServer bound to an ephemeral port, and the in-repo tokenizer fixture.
// The failure paths are reached through the TND_TESTING fault hook, because none
// of them can be provoked by a request body — a null message content becomes an
// empty string before the template sees it, and the tokenizer does not throw on
// well-formed input.
#include <cerrno>
#include <cstring>
#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <algorithm>
#include <map>
#include <mutex>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "csrc/server/tnd_httplib.h"
#include <nlohmann/json.hpp>

#include "csrc/server/chat_template.h"
#include "csrc/server/engine_metrics_page.h"
#include "csrc/plugin_host/events.h"
#include "csrc/plugin_host/plugin_host.h"
#include "csrc/server/forward_bridge.h"
#include "csrc/server/http_server.h"
#include "csrc/server/serve_loop.h"
#include "tnd/plugin/admission.h"
#include "csrc/tokenize/tokenizer.h"
#include "fd_fill.h"
#include "raw_http.h"
#include "csrc/serve_auto/stop_deadlines.h"

using namespace tnd::server;

namespace {

std::string g_dir;
std::string g_path;
gid_t stub_gid() { return ::getgid(); }
gid_t stub_gid_missing() { return static_cast<gid_t>(-1); }
unsigned long long stub_ticks() { return 987654321ull; }

// One-shot fault injection: fires for the selected stage exactly once, so a
// bad_alloc arm proves the process survives and later requests still work.
std::atomic<int> g_stage{-1};
std::atomic<int> g_remaining{0};

void fail_hook(FailStage s) {
  if (static_cast<int>(s) != g_stage.load())
    return;
  if (g_remaining.fetch_sub(1) <= 0)
    return;
  switch (s) {
  case FailStage::kDecode:
    throw std::bad_alloc();  // the only route to the phase-1 non-json catch
  case FailStage::kTemplate:
  case FailStage::kTokenize:
  case FailStage::kPostAccept:
  case FailStage::kProviderBody:
    throw std::runtime_error("injected failure");
  }
}

void arm(FailStage s, int times = 1) {
  g_stage.store(static_cast<int>(s));
  g_remaining.store(times);
}
void disarm() {
  g_stage.store(-1);
  g_remaining.store(0);
}

// Emits one token per row and finishes after a few, so requests complete fast.
struct StubForward {
  int finish_after = 2;
  // Slows each step so a stream stays open long enough for a client to hang up
  // mid-response, without needing a token count that would hit the KV ceiling.
  std::atomic<int> step_delay_ms{0};
  // While set, every forward raises ForwardOutOfMemory, as a real forward does
  // when CUDA has no memory left. The driver retries a step that cannot shrink
  // once, then ends the request with reason "error" (recover_forward_oom_).
  std::atomic<bool> oom{false};
  // While set, every forward raises a plain error: the driver's fatal path
  // (step_once), which stops the loop and reports a fault.
  std::atomic<bool> fatal{false};
  std::map<uint64_t, int> produced;
  std::mutex mu;

  // Every step's shared sampling settings (the `step` argument), in order. The
  // resolved sampling params only become observable here, so this is what
  // proves the HTTP layer handed the checkpoint defaults down rather than
  // storing them and forgetting them.
  std::vector<ServerSamplingParams> cohorts;

  // Every row's seed the driver handed down, per step. The `step` scalar cannot
  // show whether distinct per-request seeds survived (its seed is always -1),
  // so the array is recorded separately.
  std::vector<std::vector<int64_t>> row_seed_steps;

  int32_t operator()(const tnd::BatchAssembler::AssembledBatch& b,
                     const ServerSamplingParams& cohort,
                     const std::vector<std::vector<int32_t>>*,
                     const RowSampling* rs, uint64_t* rid,
                     int32_t* tok, bool* fin, int32_t*, int32_t*, int32_t*) {
    if (oom.load()) throw ForwardOutOfMemory("CUDA out of memory. Tried to allocate 512.00 MiB");
    if (fatal.load()) throw std::runtime_error("injected forward failure");
    const int delay = step_delay_ms.load();
    if (delay > 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(delay));
    std::lock_guard<std::mutex> lk(mu);
    cohorts.push_back(cohort);
    const int n = b.num_reqs;
    row_seed_steps.emplace_back(
        rs ? std::vector<int64_t>(rs->seeds, rs->seeds + n)
                  : std::vector<int64_t>());
    for (int i = 0; i < n; ++i) {
      rid[i] = b.req_ids[i];
      tok[i] = 100 + i;
      const int c = ++produced[b.req_ids[i]];
      fin[i] = (c >= finish_after);
    }
    return n;
  }
};

class HttpMetricsTest : public ::testing::Test {
protected:
  void SetUp() override {
    char tmpl[] = "/tmp/tnd_ehm_XXXXXX";
    const char* d = ::mkdtemp(tmpl);
    ASSERT_NE(d, nullptr);
    g_dir = d;
    g_path = g_dir + "/engine-metrics.v1";
    ::unsetenv("TND_ENGINE_METRICS_ENABLED");
    disarm();
    set_fail_hook(&fail_hook);

    PageInit init;
    init.path = g_path.c_str();
    init.resolve_gid = &stub_gid;
    init.read_start_ticks = &stub_ticks;
    page_.reset(new EngineMetricsPage("test-model", init));
    ASSERT_TRUE(page_->active());
    page_->publish_capacity(256, 256);
    page_->set_workload_ready(true);

    // Deterministic, offline tokenizer: the in-repo fixture, never a download.
    tok_ = tnd::tokenize::Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR);
    ASSERT_NE(tok_, nullptr);
    tmpl_.reset(new ChatTemplate(tok_->chat_template(), "", ""));

    ServeConfig cfg;
    cfg.num_blocks = 256;
    cfg.block_size = 16;
    cfg.max_num_seqs = 8;
    cfg.max_num_tokens = 4096;
    loop_.reset(new ServeLoop(cfg, std::ref(fwd_),
                             [this](const std::vector<int32_t>& ids) {
                               return std::string(ids.size(), 'x');
                             },
                             page_.get()));
  }

  void TearDown() override {
    disarm();
    // Shut the server down and join its threads BEFORE clearing the hook: a
    // provider lambda may still be running on a worker and reading it.
    if (server_) {
      server_->stop();
      if (serve_thread_.joinable()) serve_thread_.join();
    }
    set_fail_hook(nullptr);
    if (loop_) loop_->stop();
    server_.reset();
    loop_.reset();
    page_.reset();
    ::unlink(g_path.c_str());
    ::rmdir(g_dir.c_str());
  }

  // Start the loop and serve on an ephemeral port. prepare_and_bind() returning
  // is the synchronisation — no sleep.
  void start_server(bool open_acceptance = true,
                    ServerSamplingParams sampling_defaults = {},
                    const tnd_admission_v1 *identity = nullptr, void *identity_ctx = nullptr,
                    const std::string &host = "127.0.0.1") {
    if (open_acceptance) loop_->start();
    server_.reset(new HttpServer(*loop_, *tmpl_, *tok_, "test-model",
                                 host, 0, page_.get(),
                                 sampling_defaults));
    if (identity != nullptr) server_->set_identity_provider(identity, identity_ctx);
    port_ = server_->prepare_and_bind();
    ASSERT_GT(port_, 0);
    serve_thread_ = std::thread([this] { server_->listen_after_bind(); });
  }

  httplib::Client client() const {
    httplib::Client c("127.0.0.1", port_);
    c.set_read_timeout(10, 0);
    c.set_write_timeout(10, 0);
    return c;
  }

  uint64_t counter(TerminalSlot slot) const {
    return word_at(320 + 8 * static_cast<size_t>(slot));
  }
  uint64_t total_terminals() const {
    uint64_t sum = 0;
    for (size_t i = 0; i < kNumTerminalSlots; ++i) sum += word_at(320 + 8 * i);
    return sum;
  }
  uint64_t word_at(size_t off) const {
    FILE* f = ::fopen(g_path.c_str(), "rb");
    if (f == nullptr) return 0;
    unsigned char buf[1024] = {0};
    const size_t n = ::fread(buf, 1, sizeof(buf), f);
    ::fclose(f);
    if (n < 1024) return 0;
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | buf[off + static_cast<size_t>(i)];
    return v;
  }

  static std::string chat_body(bool stream, int max_tokens = 4) {
    return std::string("{\"model\":\"m\",\"messages\":[{\"role\":\"user\","
                       "\"content\":\"hi\"}],\"max_tokens\":") +
           std::to_string(max_tokens) + ",\"stream\":" +
           (stream ? "true" : "false") + "}";
  }
  static std::string completion_body(bool stream) {
    return std::string("{\"model\":\"m\",\"prompt\":\"hi\",\"max_tokens\":4,"
                       "\"stream\":") +
           (stream ? "true" : "false") + "}";
  }

  StubForward fwd_;
  std::unique_ptr<EngineMetricsPage> page_;
  std::unique_ptr<tnd::tokenize::Tokenizer> tok_;
  std::unique_ptr<ChatTemplate> tmpl_;
  std::unique_ptr<ServeLoop> loop_;
  std::unique_ptr<HttpServer> server_;
  std::thread serve_thread_;
  int port_ = 0;
};


// ---- The route table and the identity stage ----------------------

// A test identity provider: records every call and answers with `verdict`.
struct IdentityProbe {
  uint32_t verdict = TND_ADMIT_ADMIT;
  // The second call of an inference route (the one with a model) answers with
  // these instead, when set.
  bool model_rejects = false;
  tnd_status model_status = TND_OK;
  // When not 0, every admit call writes this into rctx->req_id before it
  // returns: a provider that breaks admission.h. The host must not use it.
  uint64_t write_req_id = 0;
  // Verdict fields the probe copies into every answer.
  uint32_t http_status = 0;
  uint64_t retry_after_ms = 0;
  uint64_t hold_in_ns = 0;     // not 0: hold_until_ns = now (CLOCK_MONOTONIC) + this
  uint32_t max_tokens_cap = 0; // not 0: TND_DEGRADE_MAX_TOKENS with this cap
  std::vector<tnd_usage> usages; // the usage of every release, in order
  // EventBus::writes() as each release found it: shows whether the usage record
  // of the same request was already written (it must not be).
  std::vector<uint64_t> bus_writes_at_release;
  std::mutex mu;
  std::vector<std::string> paths;   // one entry per admit call
  std::vector<std::string> models;  // "" when the call had no model
  std::vector<uint32_t> classes;
  std::vector<uint64_t> ids;        // rctx->req_id of every admit call
  std::vector<uint64_t> tenants;    // rctx->tenant_id as each admit call found it
  std::vector<uint64_t> released;   // req_id of every release
  int bad_ctx = 0;                  // admit calls whose context or request was not as admission.h says
  tnd_admission_v1 table{};
  IdentityProbe() {
    table.struct_size = sizeof(table);
    table.stage = TND_ADMIT_STAGE_IDENTITY;
    table.admit = [](void *c, const tnd_http_req *r, tnd_request_ctx *rctx,
                     tnd_admit_verdict *out) -> tnd_status {
      auto *p = static_cast<IdentityProbe *>(c);
      std::lock_guard<std::mutex> lk(p->mu);
      p->paths.emplace_back(r->path, r->path_len);
      p->models.emplace_back(r->model ? std::string(r->model, r->model_len) : "");
      p->classes.push_back(r->route_class);
      // admission.h: the host sets these before the first admit call.
      const bool inference = r->route_class == TND_ROUTE_INFERENCE;
      if (rctx->struct_size != sizeof(tnd_request_ctx)) ++p->bad_ctx;
      if (inference ? rctx->req_id == 0 : rctx->req_id != 0) ++p->bad_ctx;
      if (r->header_stride != sizeof(tnd_http_header)) ++p->bad_ctx;
      if (r->n_headers == 0 || tnd_http_header_at(r, 0)->name_len == 0) ++p->bad_ctx;
      p->ids.push_back(rctx->req_id);
      p->tenants.push_back(rctx->tenant_id);
      rctx->tenant_id = 42;
      if (p->write_req_id != 0) rctx->req_id = p->write_req_id;
      out->verdict = (r->model && p->model_rejects) ? TND_ADMIT_REJECT : p->verdict;
      out->http_status = p->http_status;
      out->retry_after_ms = p->retry_after_ms;
      if (p->hold_in_ns != 0)
        out->hold_until_ns =
            static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now().time_since_epoch())
                                      .count()) +
            p->hold_in_ns;
      if (p->max_tokens_cap != 0) {
        out->degrade_mask = TND_DEGRADE_MAX_TOKENS;
        out->max_tokens_cap = p->max_tokens_cap;
      }
      std::snprintf(out->reason, sizeof(out->reason), "probe says no");
      return r->model ? p->model_status : TND_OK;
    };
    table.release = [](void *c, uint64_t req_id, const tnd_usage *u) {
      auto *p = static_cast<IdentityProbe *>(c);
      std::lock_guard<std::mutex> lk(p->mu);
      p->released.push_back(req_id);
      p->usages.push_back(*u);
      p->bus_writes_at_release.push_back(tnd::plugin_host::EventBus::get().writes());
    };
  }
};

std::string route_request(const HttpServer::RouteDecl &r, const std::string &body) {
  std::string head = std::string(r.method == TND_HTTP_GET ? "GET " : "POST ") + r.path +
                     " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
  if (r.method == TND_HTTP_POST)
    head += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
            "\r\n";
  return head + "\r\n" + (r.method == TND_HTTP_POST ? body : "");
}

// /v1/models stamps `created` with the wall clock in seconds. Two servers
// started either side of a second boundary differ there and nowhere else, so
// a byte comparison of two answers drops the number.
std::string without_created(std::string body) {
  const std::string key = "\"created\":";
  const size_t at = body.find(key);
  if (at == std::string::npos) return body;
  size_t end = at + key.size();
  while (end < body.size() && body[end] >= '0' && body[end] <= '9') ++end;
  return body.erase(at + key.size(), end - at - key.size());
}

// a second server on a port the first one listens on fails its bind
// with the port and "Address already in use", and listen() throws instead of
// returning as if it had served. Before the fix both sockets took SO_REUSEPORT
// (cpp-httplib's default) and both bound, so the kernel split the connections.
TEST_F(HttpMetricsTest, ASecondServerOnAPortInUseFailsToBindAndSaysWhy) {
  start_server();
  HttpServer second(*loop_, *tmpl_, *tok_, "test-model", "127.0.0.1", port_, page_.get(),
                    ServerSamplingParams{});
  ASSERT_EQ(second.prepare_and_bind(), -1) << "the port was shared: listen() would block";
  const std::string &why = second.bind_error();
  EXPECT_NE(why.find("cannot bind 127.0.0.1:" + std::to_string(port_) + ": "), std::string::npos)
      << why;
  EXPECT_NE(why.find(std::strerror(EADDRINUSE)), std::string::npos) << why;
  EXPECT_THROW(second.listen(), std::runtime_error);
  // The first server still answers every request.
  auto c = client();
  for (int i = 0; i < 8; ++i) {
    auto r = c.Get("/health");
    ASSERT_TRUE(r != nullptr);
    EXPECT_EQ(r->status, 200);
  }
}

// The ticket's gate: a provider that rejects everything is called on every
// route of the table, and every route answers 403 without running its handler.
TEST_F(HttpMetricsTest, ARejectingIdentityProviderIsCalledOnEveryRoute) {
  IdentityProbe probe;
  probe.verdict = TND_ADMIT_REJECT;
  start_server(true, {}, &probe.table, &probe);
  size_t n = 0;
  const HttpServer::RouteDecl *routes = HttpServer::route_table(&n);
  ASSERT_EQ(n, 10u); // 7 routes and the three sleep routes
  for (size_t i = 0; i < n; ++i) {
    const auto r = tnd_test::raw_http(port_, route_request(routes[i], chat_body(false)), 5000);
    ASSERT_TRUE(r.complete) << routes[i].path;
    EXPECT_EQ(r.status, 403) << routes[i].path;
    EXPECT_NE(r.body.find("probe says no"), std::string::npos) << routes[i].path << r.body;
  }
  std::lock_guard<std::mutex> lk(probe.mu);
  ASSERT_EQ(probe.paths.size(), n) << "one call per route: rejected before the body is parsed";
  for (size_t i = 0; i < n; ++i) {
    EXPECT_EQ(probe.paths[i], routes[i].path);
    EXPECT_EQ(probe.classes[i], routes[i].route_class);
    EXPECT_EQ(probe.models[i], "") << "the first call never carries a model";
  }
  EXPECT_EQ(probe.bad_ctx, 0) << "struct_size, req_id and header_stride as admission.h says";
  EXPECT_TRUE(probe.released.empty()) << "a rejecting stage gets no release";
  EXPECT_EQ(total_terminals(), 0u) << "nothing reached the engine";
}

// An admitting provider changes no byte of the answer, sees the model on the
// second call of an inference route, and gets exactly one release per
// inference request, with its id.
TEST_F(HttpMetricsTest, AnAdmittingIdentityProviderChangesNoByteAndReleasesOnce) {
  std::map<std::string, std::string> plain;
  // Plugin host plan P14: every call into a provider is counted once, by its
  // call site, through tnd_ph_count_call. The counters are per process, so the
  // test reads them before and after.
  const uint64_t calls0 = tnd_ph_calls(TND_KIND_ADMISSION);
  const uint64_t sum0 = tnd_ph_counter(TND_PH_COUNT_PROVIDER_CALLS);
  start_server();
  for (const char *p : {"/health", "/v1/models"})
    plain[p] = tnd_test::raw_http(port_, std::string("GET ") + p +
                                             " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                                  5000).body;
  TearDown();
  SetUp();
  EXPECT_EQ(tnd_ph_calls(TND_KIND_ADMISSION), calls0) << "no provider: no call is counted";
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_PROVIDER_CALLS), sum0);

  IdentityProbe probe;
  start_server(true, {}, &probe.table, &probe);
  for (const char *p : {"/health", "/v1/models"}) {
    const auto r = tnd_test::raw_http(port_, std::string("GET ") + p +
                                                 " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                                      5000);
    EXPECT_EQ(r.status, 200) << p;
    EXPECT_EQ(without_created(r.body), without_created(plain[p])) << p;
  }
  auto c = client();
  auto res = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(res);
  EXPECT_EQ(res->status, 200);
  auto s = c.Post("/v1/completions", completion_body(true), "application/json");
  ASSERT_TRUE(s);
  EXPECT_EQ(s->status, 200);
  // Wait for the two releases, then settle: a third release would arrive in
  // the settle and fail the count below. The 200 ms is a test wait, UNMEASURED.
  for (int k = 0; k < 200; ++k) {
    {
      std::lock_guard<std::mutex> lk(probe.mu);
      if (probe.released.size() >= 2) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  std::lock_guard<std::mutex> lk(probe.mu);
  EXPECT_EQ(probe.bad_ctx, 0) << "struct_size, req_id and header_stride as admission.h says";
  // health, models, chat x2, completions x2
  ASSERT_EQ(probe.paths.size(), 6u);
  EXPECT_EQ(probe.models[2], "");
  EXPECT_EQ(probe.models[3], "m") << "the second call sees the model";
  EXPECT_EQ(probe.models[5], "m");
  EXPECT_EQ(probe.ids[0], 0u) << "/health is not a request: req_id 0";
  EXPECT_EQ(probe.ids[1], 0u);
  EXPECT_NE(probe.ids[2], 0u);
  EXPECT_EQ(probe.ids[2], probe.ids[3]) << "both identity calls of one request carry one id";
  EXPECT_EQ(probe.ids[4], probe.ids[5]);
  EXPECT_NE(probe.ids[2], probe.ids[4]) << "two requests, two ids";
  EXPECT_EQ(probe.tenants[3], 0u) << "only the second call's context writes count";
  ASSERT_EQ(probe.released.size(), 2u) << "one release per inference request, streamed too";
  // The host's count equals the probe's own: 6 admit calls and 2 releases.
  EXPECT_EQ(tnd_ph_calls(TND_KIND_ADMISSION) - calls0, probe.paths.size() + probe.released.size());
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_PROVIDER_CALLS) - sum0,
            probe.paths.size() + probe.released.size());
  std::vector<uint64_t> want = {probe.ids[2], probe.ids[4]}, got = probe.released;
  std::sort(want.begin(), want.end());
  std::sort(got.begin(), got.end());
  EXPECT_EQ(got, want) << "release names the request by the id admit saw";
  // The ids the driver handed the forward callback are the engine's ids.
  std::vector<uint64_t> engine;
  {
    std::lock_guard<std::mutex> fl(fwd_.mu);
    for (const auto &kv : fwd_.produced) engine.push_back(kv.first);
  }
  EXPECT_EQ(engine, want) << "the engine runs each request under the id admit saw";
}

// The usage event is written on the HTTP side, from the place the
// request took at admission. An EVENTS provider subscribes to USAGE and no
// identity provider is loaded. A request that ran writes exactly one
// TND_EV_USAGE_RECORD carrying its tnd_usage. A request whose body does not
// parse never entered the waiting queue: it gives its place back and writes no
// record. With no place left the request is answered 503 with Retry-After
// before anything else runs.
TEST_F(HttpMetricsTest, AUsageSubscriberGetsOneRecordPerQueuedRequestFromTheHttpSide) {
  using tnd::plugin_host::EventBus;
  struct UsageCollect {
    std::mutex mu;
    std::vector<tnd_event> got;
    uint64_t dropped_usage = 0;
    tnd_events_v1 table{};
  } col;
  col.table.struct_size = sizeof(col.table);
  col.table.subscribe_mask = TND_EV_SUBSCRIBE(TND_EV_USAGE);
  col.table.no_loss_overflow = TND_EV_OVERFLOW_FAIL_CLOSED;
  col.table.drain_period_steps = 1;
  col.table.drain = [](void *c, const tnd_event *ev, size_t n, uint32_t stride, const uint64_t *d,
                       size_t nc) {
    auto *self = static_cast<UsageCollect *>(c);
    std::lock_guard<std::mutex> lk(self->mu);
    for (size_t i = 0; i < n; ++i) self->got.push_back(*tnd_event_at(ev, stride, i));
    if (nc > TND_EV_USAGE) self->dropped_usage = d[TND_EV_USAGE];
  };
  struct Detach {
    ~Detach() { EventBus::get().attach(nullptr, nullptr); }
  } detach;
  EventBus::get().attach(&col.table, &col);
  const uint64_t writes0 = EventBus::get().writes();
  start_server();
  ASSERT_GT(EventBus::get().share_capacity(TND_EV_USAGE), 0u) << "sized from the running config";

  auto c = client();
  auto ok = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(ok);
  EXPECT_EQ(ok->status, 200) << ok->body;
  auto bad = c.Post("/v1/chat/completions", "{not json", "application/json");
  ASSERT_TRUE(bad);
  EXPECT_EQ(bad->status, 400);
  // The record is written when the HTTP worker drops the request, which may be
  // just after the client has its answer. 2 s is a test wait, UNMEASURED.
  size_t delivered = 0;
  for (int k = 0; k < 200 && delivered == 0; ++k) {
    delivered += EventBus::get().pump(0);
    if (delivered == 0) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(200)); // settle: a second record would show
  delivered += EventBus::get().pump(0);
  EXPECT_EQ(delivered, 1u) << "one record for the request that ran, none for the body that did not parse";
  EXPECT_EQ(EventBus::get().writes() - writes0, 1u);
  {
    std::lock_guard<std::mutex> lk(col.mu);
    ASSERT_EQ(col.got.size(), 1u);
    const tnd_event &e = col.got[0];
    EXPECT_EQ(e.kind, static_cast<uint32_t>(TND_EV_USAGE_RECORD));
    EXPECT_EQ(e.seq, 0u);
    EXPECT_NE(e.req_id, 0u);
    tnd_usage u{};
    std::memcpy(&u, e.payload, sizeof u);
    EXPECT_EQ(u.struct_size, sizeof(tnd_usage));
    EXPECT_GT(u.prompt_tokens, 0u);
    EXPECT_NE(u.finish_reason, static_cast<uint32_t>(TND_FINISH_ERROR));
    EXPECT_EQ(col.dropped_usage, 0u);
  }
  // Every place is free again: the share holds nothing, so it can be set to 0.
  // The next request then finds no place and is refused before the engine.
  EventBus::get().set_share_capacity(TND_EV_USAGE, 0);
  ASSERT_EQ(EventBus::get().share_capacity(TND_EV_USAGE), 0u)
      << "the delivered record and the given-back place hold nothing";
  const uint64_t terminals = total_terminals();
  auto full = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(full);
  EXPECT_EQ(full->status, 503) << full->body;
  EXPECT_EQ(full->get_header_value("Retry-After"), "1");
  EXPECT_EQ(total_terminals(), terminals) << "nothing reached the engine";
  EXPECT_EQ(EventBus::get().dropped(TND_EV_USAGE), 0u) << "a refused admission loses no record";
}

// D46 step 2 of the EVENTS plan: the driver writes OPERATIONS records into its
// lossy ring, and a fatal forward reaches the FAULT share through the driver's
// fault hand-off and the watchdog thread, never from the driver thread itself.
// A provider subscribed to both sees, for one request, START, FIRST_TOKEN and
// FINISH in that order with OPERATIONS seq 0, 1, 2 and one stamp per driver
// iteration; then, after a forward that throws, exactly one FAULT_REPORT with
// FAULT seq 0, req_id 0 and no drop. The FAULT share is 2 x the one driver.
TEST_F(HttpMetricsTest, AnEventsSubscriberSeesTheDriversOperationsAndAFaultFromTheWatchdog) {
  using tnd::plugin_host::EventBus;
  struct Col {
    std::mutex mu;
    std::vector<tnd_event> got;
    std::vector<uint64_t> dropped;
    tnd_events_v1 table{};
  } col;
  col.table.struct_size = sizeof(col.table);
  col.table.subscribe_mask = TND_EV_SUBSCRIBE(TND_EV_OPERATIONS) | TND_EV_SUBSCRIBE(TND_EV_FAULT);
  col.table.no_loss_overflow = TND_EV_OVERFLOW_FAIL_CLOSED;
  col.table.drain_period_steps = 1;
  col.table.drain = [](void *c, const tnd_event *ev, size_t n, uint32_t stride, const uint64_t *d,
                       size_t nc) {
    auto *self = static_cast<Col *>(c);
    std::lock_guard<std::mutex> lk(self->mu);
    for (size_t i = 0; i < n; ++i) self->got.push_back(*tnd_event_at(ev, stride, i));
    self->dropped.assign(d, d + nc);
  };
  struct Detach {
    ~Detach() { EventBus::get().attach(nullptr, nullptr); }
  } detach;
  EventBus::get().attach(&col.table, &col);
  start_server();
  EXPECT_EQ(EventBus::get().share_capacity(TND_EV_FAULT), 2u * ServeLoop::kFaultSources);
  EXPECT_GT(EventBus::get().lossy_capacity(), 0u);

  auto count = [&col](uint32_t kind) {
    std::lock_guard<std::mutex> lk(col.mu);
    return std::count_if(col.got.begin(), col.got.end(),
                         [kind](const tnd_event &e) { return e.kind == kind; });
  };
  // 2 s for the records to reach the queues; a test wait, UNMEASURED.
  auto pump_until = [&](uint32_t kind) {
    for (int k = 0; k < 200 && count(kind) == 0; ++k) {
      EventBus::get().pump(0);
      if (count(kind) == 0) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return count(kind) > 0;
  };

  auto c = client();
  auto ok = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(ok);
  EXPECT_EQ(ok->status, 200) << ok->body;
  ASSERT_TRUE(pump_until(TND_EV_OP_FINISH));
  {
    std::lock_guard<std::mutex> lk(col.mu);
    ASSERT_EQ(col.got.size(), 3u);
    const uint32_t want[] = {TND_EV_OP_START, TND_EV_OP_FIRST_TOKEN, TND_EV_OP_FINISH};
    for (size_t i = 0; i < 3; ++i) {
      EXPECT_EQ(col.got[i].kind, want[i]) << i;
      EXPECT_EQ(col.got[i].seq, i) << "OPERATIONS seq has no gap";
      EXPECT_EQ(col.got[i].req_id, col.got[0].req_id) << "one request";
      EXPECT_NE(col.got[i].ts_ns, 0u);
    }
    EXPECT_NE(col.got[0].req_id, 0u);
    EXPECT_LE(col.got[0].ts_ns, col.got[2].ts_ns);
    col.got.clear();
  }

  fwd_.fatal.store(true);
  auto bad = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  (void)bad;  // the answer to a request the engine failed is not this test's subject
  ASSERT_TRUE(pump_until(TND_EV_FAULT_REPORT));
  std::this_thread::sleep_for(std::chrono::milliseconds(200));  // a second record would show
  EventBus::get().pump(0);
  EXPECT_EQ(count(TND_EV_FAULT_REPORT), 1) << "one fatal failure, one record";
  std::lock_guard<std::mutex> lk(col.mu);
  for (const tnd_event &e : col.got)
    if (e.kind == TND_EV_FAULT_REPORT) {
      EXPECT_EQ(e.seq, 0u);
      EXPECT_EQ(e.req_id, 0u);
    }
  ASSERT_GT(col.dropped.size(), static_cast<size_t>(TND_EV_FAULT));
  EXPECT_EQ(col.dropped[TND_EV_FAULT], 0u);
  EXPECT_EQ(col.dropped[TND_EV_OPERATIONS], 0u);
}

// The null path of the same two writers: with no EVENTS provider a request runs
// and a forward fails fatally, and no event is written, no queue is allocated
// and no EVENTS provider call is made.
TEST_F(HttpMetricsTest, WithNoEventsProviderTheDriverAndAFatalForwardWriteNoEvent) {
  using tnd::plugin_host::EventBus;
  EventBus::get().attach(nullptr, nullptr);
  const uint64_t writes0 = EventBus::get().writes();
  const uint64_t calls0 = tnd_ph_calls(TND_KIND_EVENTS);
  start_server();
  auto c = client();
  auto ok = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(ok);
  EXPECT_EQ(ok->status, 200) << ok->body;
  fwd_.fatal.store(true);
  (void)c.Post("/v1/chat/completions", chat_body(false), "application/json");
  loop_->stop();  // joins the driver; a watchdog, had one existed, is joined too
  EXPECT_EQ(EventBus::get().writes(), writes0);
  EXPECT_EQ(EventBus::get().lossy_capacity(), 0u);
  EXPECT_EQ(EventBus::get().share_capacity(TND_EV_FAULT), 0u);
  EXPECT_EQ(EventBus::get().pump(0), 0u);
  EXPECT_EQ(tnd_ph_calls(TND_KIND_EVENTS), calls0);
}

// Review of 2026-11-27: an identity provider and a USAGE subscriber
// loaded together. Four contracts, each of which no other test holds:
//   1. The USAGE share is exactly the formula on the values prepare_and_bind
//      passes: (rows + waiting) + admit x period, with waiting = HTTP threads
//      and admit = rows. 12 threads and 8 rows give a period of
//      min(3, ceil(12 / 8)) = 2 and a share of (8 + 12) + 8 x 2 = 36. Threads
//      and rows swapped would give (12 + 8) + 12 x 1 = 32.
//   2. A request the identity stage rejects on its first call gives its place
//      back at once. The share is then cut to 1 place, and three rejected
//      requests in a row all answer 403; a place that leaked would answer 503.
//   3. A request rejected on the second call (after the body parsed) gets no
//      release (the last call decides), no usage record, and gives its place
//      back: two such requests in a row both answer 403 from the one place.
//   4. An admitted request gets ADMISSION.release first and its usage record
//      second, and the record carries the same tnd_usage, id and tenant.
TEST_F(HttpMetricsTest, AnIdentityProviderAndAUsageSubscriberEndEachRequestOnce) {
  using tnd::plugin_host::EventBus;
  struct UsageCollect {
    std::mutex mu;
    std::vector<tnd_event> got;
    tnd_events_v1 table{};
  } col;
  col.table.struct_size = sizeof(col.table);
  col.table.subscribe_mask = TND_EV_SUBSCRIBE(TND_EV_USAGE);
  col.table.no_loss_overflow = TND_EV_OVERFLOW_FAIL_CLOSED;
  col.table.drain_period_steps = 3;
  col.table.drain = [](void *c, const tnd_event *ev, size_t n, uint32_t stride, const uint64_t *,
                       size_t) {
    auto *self = static_cast<UsageCollect *>(c);
    std::lock_guard<std::mutex> lk(self->mu);
    for (size_t i = 0; i < n; ++i) self->got.push_back(*tnd_event_at(ev, stride, i));
  };
  // The pool size is the server's own input (TND_SERVER_HTTP_THREADS); the test
  // sets it so the expected share is a number, and restores what was there.
  struct Restore {
    std::string old;
    bool had;
    Restore() {
      const char *e = std::getenv("TND_SERVER_HTTP_THREADS");
      had = e != nullptr;
      if (had) old = e;
      ::setenv("TND_SERVER_HTTP_THREADS", "12", 1);
    }
    ~Restore() {
      EventBus::get().attach(nullptr, nullptr);
      if (had)
        ::setenv("TND_SERVER_HTTP_THREADS", old.c_str(), 1);
      else
        ::unsetenv("TND_SERVER_HTTP_THREADS");
    }
  } restore;
  EventBus::get().attach(&col.table, &col);
  const uint64_t writes0 = EventBus::get().writes();

  IdentityProbe probe;
  probe.verdict = TND_ADMIT_REJECT;
  start_server(true, {}, &probe.table, &probe);
  ASSERT_EQ(loop_->max_num_seqs(), 8);
  EXPECT_EQ(EventBus::get().drain_period(), 2u) << "3 asked, capped at ceil(12 / 8)";
  ASSERT_EQ(EventBus::get().share_capacity(TND_EV_USAGE), (8u + 12u) + 8u * 2u)
      << "(rows + HTTP threads) + rows x period";

  auto c = client();
  // 2. Rejected on the first call: no release, no record, the place comes back.
  EventBus::get().set_share_capacity(TND_EV_USAGE, 1);
  ASSERT_EQ(EventBus::get().share_capacity(TND_EV_USAGE), 1u);
  for (int i = 0; i < 3; ++i) {
    auto no = c.Post("/v1/chat/completions", chat_body(false), "application/json");
    ASSERT_TRUE(no);
    EXPECT_EQ(no->status, 403) << "request " << i << ": a leaked place would answer 503; " << no->body;
  }
  // 3. Rejected on the second call, twice: the one place serves both.
  {
    std::lock_guard<std::mutex> lk(probe.mu);
    EXPECT_TRUE(probe.released.empty()) << "a first-call reject gets no release";
    probe.verdict = TND_ADMIT_ADMIT;
    probe.model_rejects = true;
  }
  // The handler drops the request before the answer is written, so the place is
  // back when the client reads 403: the second request needs no wait.
  for (int i = 0; i < 2; ++i) {
    auto no = c.Post("/v1/chat/completions", chat_body(false), "application/json");
    ASSERT_TRUE(no);
    EXPECT_EQ(no->status, 403) << "second-call reject " << i << ": " << no->body;
  }
  {
    std::lock_guard<std::mutex> lk(probe.mu);
    EXPECT_TRUE(probe.released.empty()) << "the last call decides: a second-call reject gets no release";
    probe.model_rejects = false;
  }
  EXPECT_EQ(EventBus::get().writes(), writes0) << "no request entered the waiting queue: no record";
  EXPECT_EQ(EventBus::get().pump(0), 0u);

  // 4. Admitted: release first, then the one usage record, with the same usage.
  auto ok = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(ok);
  EXPECT_EQ(ok->status, 200) << ok->body;
  // The release and the record are written when the HTTP worker drops the
  // request, which may be just after the client has its answer. 2 s is a test
  // wait, UNMEASURED.
  size_t delivered = 0;
  for (int k = 0; k < 200 && delivered == 0; ++k) {
    delivered += EventBus::get().pump(0);
    if (delivered == 0) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT_EQ(delivered, 1u);
  EXPECT_EQ(EventBus::get().writes() - writes0, 1u);
  {
    std::lock_guard<std::mutex> lk(probe.mu);
    std::lock_guard<std::mutex> cl(col.mu);
    ASSERT_EQ(probe.released.size(), 1u) << "exactly one release for the admitted request";
    ASSERT_EQ(col.got.size(), 1u);
    EXPECT_EQ(probe.bus_writes_at_release[0], writes0)
        << "release ran before the usage record of its request was written";
    const tnd_event &e = col.got[0];
    EXPECT_EQ(e.kind, static_cast<uint32_t>(TND_EV_USAGE_RECORD));
    EXPECT_EQ(e.req_id, probe.released[0]);
    EXPECT_EQ(e.tenant_id, 42u) << "the tenant the identity stage wrote";
    EXPECT_GT(probe.usages[0].prompt_tokens, 0u);
    EXPECT_EQ(std::memcmp(e.payload, &probe.usages[0], sizeof(tnd_usage)), 0)
        << "the record carries the tnd_usage release saw";
  }
  EXPECT_EQ(EventBus::get().dropped(TND_EV_USAGE), 0u);
  // Nothing holds a place: the share can go to 0.
  EventBus::get().set_share_capacity(TND_EV_USAGE, 0);
  EXPECT_EQ(EventBus::get().share_capacity(TND_EV_USAGE), 0u);
}

// A provider that writes rctx->req_id breaks admission.h. The host keeps its
// own copy of the reserved id: the second admit call, the engine and release
// all still carry it. Without that copy the engine would enqueue the request
// under the provider's number, which may be a live request's id.
TEST_F(HttpMetricsTest, AnIdAProviderWritesIntoTheContextIsNotUsed) {
  IdentityProbe probe;
  probe.write_req_id = 1; // the first id this loop hands out
  start_server(true, {}, &probe.table, &probe);
  auto c = client();
  for (int k = 0; k < 2; ++k) {
    auto res = c.Post("/v1/chat/completions", chat_body(false), "application/json");
    ASSERT_TRUE(res);
    EXPECT_EQ(res->status, 200) << res->body;
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(200)); // settle, UNMEASURED
  std::lock_guard<std::mutex> lk(probe.mu);
  EXPECT_EQ(probe.bad_ctx, 0);
  ASSERT_EQ(probe.ids.size(), 4u);
  EXPECT_EQ(probe.ids[0], probe.ids[1]) << "the second call gets the reserved id back";
  EXPECT_EQ(probe.ids[2], probe.ids[3]);
  EXPECT_NE(probe.ids[0], probe.ids[2]);
  std::vector<uint64_t> want = {probe.ids[0], probe.ids[2]}, got = probe.released, engine;
  std::sort(want.begin(), want.end());
  std::sort(got.begin(), got.end());
  EXPECT_EQ(got, want) << "release carries the reserved id, not the provider's";
  std::lock_guard<std::mutex> fl(fwd_.mu);
  for (const auto &kv : fwd_.produced) engine.push_back(kv.first);
  EXPECT_EQ(engine, want) << "submit takes the reserved id, not the provider's";
}

// The identity stage's last call decides (admission.h). A second call that
// returns REJECT, or a status other than TND_OK, ends the request with no
// release, although the first call admitted.
TEST_F(HttpMetricsTest, ASecondIdentityCallThatRejectsOrFailsGetsNoRelease) {
  IdentityProbe probe;
  probe.model_rejects = true;
  start_server(true, {}, &probe.table, &probe);
  auto c = client();
  auto res = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(res);
  EXPECT_EQ(res->status, 403);
  {
    std::lock_guard<std::mutex> lk(probe.mu);
    probe.model_rejects = false;
    probe.model_status = TND_E_INTERNAL;
  }
  res = c.Post("/v1/completions", completion_body(false), "application/json");
  ASSERT_TRUE(res);
  EXPECT_EQ(res->status, 500) << "a failed admit call fails closed";
  std::this_thread::sleep_for(std::chrono::milliseconds(200)); // settle, UNMEASURED
  std::lock_guard<std::mutex> lk(probe.mu);
  EXPECT_EQ(probe.bad_ctx, 0);
  ASSERT_EQ(probe.paths.size(), 4u) << "two calls per request";
  EXPECT_EQ(probe.models[1], "m");
  EXPECT_EQ(probe.models[3], "m");
  EXPECT_TRUE(probe.released.empty()) << "the last call rejected or failed: no release";
  EXPECT_EQ(total_terminals(), 0u) << "nothing reached the engine";
}

// A first call that returns SHED refuses the request with 503, before the body
// is parsed. SHED is not REJECT, so the stage gets one release, with the id
// that call saw.
TEST_F(HttpMetricsTest, AFirstIdentityCallThatShedsReleasesOnce) {
  IdentityProbe probe;
  probe.verdict = TND_ADMIT_SHED;
  start_server(true, {}, &probe.table, &probe);
  auto c = client();
  auto res = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(res);
  EXPECT_EQ(res->status, 503);
  std::this_thread::sleep_for(std::chrono::milliseconds(200)); // settle, UNMEASURED
  std::lock_guard<std::mutex> lk(probe.mu);
  EXPECT_EQ(probe.bad_ctx, 0);
  ASSERT_EQ(probe.paths.size(), 1u) << "the second call never ran";
  ASSERT_NE(probe.ids[0], 0u);
  ASSERT_EQ(probe.released.size(), 1u);
  EXPECT_EQ(probe.released[0], probe.ids[0]);
  EXPECT_EQ(total_terminals(), 0u) << "nothing reached the engine";
}

// A client that resets the connection mid-stream ends the request by abort.
// The stage admitted it, so it gets exactly one release, with the admit id.
TEST_F(HttpMetricsTest, AStreamTheClientAbortsReleasesOnce) {
  // 200 ms per step and 100 tokens: the stream outlasts the 5 s wait below, so
  // only the abort can end it (same timing as the cancellation test).
  fwd_.finish_after = 1000;
  fwd_.step_delay_ms.store(200);
  IdentityProbe probe;
  start_server(true, {}, &probe.table, &probe);
  const std::string body = chat_body(true, 100);
  const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(fd, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port_));
  addr.sin_addr.s_addr = ::inet_addr("127.0.0.1");
  ASSERT_EQ(::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)), 0);
  ASSERT_EQ(::send(fd, req.data(), req.size(), 0), static_cast<ssize_t>(req.size()));
  // Read until a frame with generated text has arrived, then leave. The first
  // recv returns at the response headers, before any token; leaving there races
  // the handler's client check against token 1 (both about 200 ms) and the
  // release then correctly carries 0 completion tokens. 5 s per recv is a test
  // wait, UNMEASURED.
  timeval tv{};
  tv.tv_sec = 5;
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  std::string got;
  auto has_text = [&got] {
    static const std::string key = "\"content\":\"";
    for (size_t at = got.find(key); at != std::string::npos; at = got.find(key, at + 1))
      if (at + key.size() < got.size() && got[at + key.size()] != '"') return true;
    return false;
  };
  char buf[4096];
  while (!has_text()) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    ASSERT_GT(n, 0) << "the stream ended or stalled before a token: " << got;
    got.append(buf, static_cast<size_t>(n));
  }
  struct linger lg;
  lg.l_onoff = 1;
  lg.l_linger = 0; // close() sends RST, so the next stream write fails
  ::setsockopt(fd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
  ::close(fd);
  for (int k = 0; k < 500; ++k) {
    {
      std::lock_guard<std::mutex> lk(probe.mu);
      if (!probe.released.empty()) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(200)); // a second release would land here
  std::lock_guard<std::mutex> lk(probe.mu);
  ASSERT_EQ(probe.ids.size(), 2u);
  ASSERT_EQ(probe.released.size(), 1u) << "an aborted stream releases exactly once";
  EXPECT_EQ(probe.released[0], probe.ids[0]);
  // The release says the client left, and carries what ran.
  EXPECT_EQ(probe.usages[0].finish_reason, TND_FINISH_ABORT);
  EXPECT_GT(probe.usages[0].prompt_tokens, 0u);
  EXPECT_GT(probe.usages[0].completion_tokens, 0u) << "the client read a token before it left";
  EXPECT_LT(probe.usages[0].completion_tokens, 100u) << "the abort ended it, not max_tokens";
}

// Wait until the probe has seen `n` releases (5 s at most, a test wait).
bool wait_releases(IdentityProbe &probe, size_t n) {
  for (int k = 0; k < 500; ++k) {
    {
      std::lock_guard<std::mutex> lk(probe.mu);
      if (probe.released.size() >= n) return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

// The usage-release gate: `release` carries the token counts the HTTP
// response reports and a finish value that matches how the request ended. A
// model stop (non-streamed), the token limit (streamed, read from the usage
// chunk) and a throw after submit accepted.
TEST_F(HttpMetricsTest, ReleaseCarriesTheResponsesUsageAndHowTheRequestEnded) {
  IdentityProbe probe;
  start_server(true, {}, &probe.table, &probe);
  auto c = client();

  // 1. The stub finishes a request at its 2nd token, under max_tokens 4: stop.
  auto res = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(res);
  ASSERT_EQ(res->status, 200) << res->body;
  const auto stop_usage = nlohmann::json::parse(res->body)["usage"];
  ASSERT_TRUE(wait_releases(probe, 1));

  // 2. The stub never finishes, so max_tokens 4 ends the stream: length.
  {
    std::lock_guard<std::mutex> fl(fwd_.mu);
    fwd_.finish_after = 1000;
  }
  auto s = c.Post("/v1/completions",
                  "{\"model\":\"m\",\"prompt\":\"hi\",\"max_tokens\":4,\"stream\":true,"
                  "\"stream_options\":{\"include_usage\":true}}",
                  "application/json");
  ASSERT_TRUE(s);
  ASSERT_EQ(s->status, 200);
  const size_t u_at = s->body.rfind("\"usage\":{");
  ASSERT_NE(u_at, std::string::npos) << s->body;
  const size_t line_at = s->body.rfind("data: ", u_at);
  const auto length_usage =
      nlohmann::json::parse(s->body.substr(line_at + 6, s->body.find("\n\n", line_at) - line_at - 6))
          ["usage"];
  EXPECT_NE(s->body.find("\"finish_reason\":\"length\""), std::string::npos) << s->body;
  ASSERT_TRUE(wait_releases(probe, 2));

  // 3. A throw in the handler after submit accepted: the client gets a 500.
  arm(FailStage::kPostAccept);
  res = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(res);
  EXPECT_EQ(res->status, 500);
  ASSERT_TRUE(wait_releases(probe, 3));
  std::this_thread::sleep_for(std::chrono::milliseconds(200)); // a 4th release would land here

  std::lock_guard<std::mutex> lk(probe.mu);
  ASSERT_EQ(probe.usages.size(), 3u);
  for (const tnd_usage &u : probe.usages) EXPECT_EQ(u.struct_size, sizeof(tnd_usage));
  EXPECT_EQ(probe.usages[0].finish_reason, TND_FINISH_STOP);
  EXPECT_EQ(probe.usages[0].prompt_tokens, stop_usage["prompt_tokens"].get<uint32_t>());
  EXPECT_EQ(probe.usages[0].completion_tokens, stop_usage["completion_tokens"].get<uint32_t>());
  EXPECT_EQ(probe.usages[0].completion_tokens, 2u);
  EXPECT_GT(probe.usages[0].prompt_tokens, 0u);
  EXPECT_EQ(probe.usages[1].finish_reason, TND_FINISH_LENGTH);
  EXPECT_EQ(probe.usages[1].prompt_tokens, length_usage["prompt_tokens"].get<uint32_t>());
  EXPECT_EQ(probe.usages[1].completion_tokens, length_usage["completion_tokens"].get<uint32_t>());
  EXPECT_EQ(probe.usages[1].completion_tokens, 4u);
  EXPECT_EQ(probe.usages[2].finish_reason, TND_FINISH_ERROR);
  EXPECT_GT(probe.usages[2].prompt_tokens, 0u) << "submit accepted it";
}

// The engine-error row of the usage-release gate: the driver itself ends the
// request. Every forward runs out of memory, so the driver retries the step
// once and then finishes the request with sink reason "error". The client gets
// a 503 and `release` says ERROR. This is the one tested path through
// `finish_value`'s last line; the throw-after-submit case above forces ERROR
// from a host flag and never reads the sink's reason.
TEST_F(HttpMetricsTest, AForwardThatRunsOutOfMemoryIsReleasedAsAnError) {
  IdentityProbe probe;
  fwd_.oom.store(true);
  start_server(true, {}, &probe.table, &probe);
  auto c = client();
  auto res = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(res);
  EXPECT_EQ(res->status, 503) << res->body;
  ASSERT_TRUE(wait_releases(probe, 1));
  fwd_.oom.store(false);
  EXPECT_EQ(counter(TerminalSlot::kFailedOom), 1u) << "the driver ended it, not the handler";
  std::lock_guard<std::mutex> lk(probe.mu);
  ASSERT_EQ(probe.usages.size(), 1u);
  EXPECT_EQ(probe.released[0], probe.ids[0]);
  EXPECT_EQ(probe.usages[0].finish_reason, TND_FINISH_ERROR);
  EXPECT_EQ(probe.usages[0].completion_tokens, 0u) << "no forward returned a token";
}

// A v1.0 host has no hold path. HOLD is answered 503 with
// Retry-After derived from hold_until_ns; the provider's own status and
// retry_after_ms win when it names them. The request ran nothing, so its
// release says ERROR with zero tokens.
TEST_F(HttpMetricsTest, AHoldVerdictIsAnswered503WithRetryAfterFromHoldUntil) {
  IdentityProbe probe;
  probe.verdict = TND_ADMIT_HOLD;
  probe.hold_in_ns = 2500000000ull; // 2.5 s from each admit call
  start_server(true, {}, &probe.table, &probe);
  auto c = client();
  auto res = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(res);
  EXPECT_EQ(res->status, 503);
  EXPECT_EQ(res->get_header_value("Retry-After"), "3") << "2.5 s left, whole seconds, rounded up";
  {
    std::lock_guard<std::mutex> lk(probe.mu);
    probe.http_status = 429;
    probe.retry_after_ms = 7000;
  }
  res = c.Post("/v1/completions", completion_body(false), "application/json");
  ASSERT_TRUE(res);
  EXPECT_EQ(res->status, 429) << "the provider's status";
  EXPECT_EQ(res->get_header_value("Retry-After"), "7") << "the provider's retry_after_ms";
  ASSERT_TRUE(wait_releases(probe, 2)) << "HOLD is not REJECT: the stage gets its release";
  std::lock_guard<std::mutex> lk(probe.mu);
  EXPECT_EQ(probe.usages[0].finish_reason, TND_FINISH_ERROR);
  EXPECT_EQ(probe.usages[0].prompt_tokens, 0u);
  EXPECT_EQ(probe.usages[0].completion_tokens, 0u);
  EXPECT_EQ(total_terminals(), 0u) << "nothing reached the engine";
}

// DEGRADE with TND_DEGRADE_MAX_TOKENS lowers the request's
// max_tokens to the provider's cap. The stub never finishes, so the cap ends
// the request: 1 token and "length", in the response and in the release.
TEST_F(HttpMetricsTest, ADegradeVerdictLowersMaxTokensToTheCap) {
  fwd_.finish_after = 1000;
  IdentityProbe probe;
  probe.verdict = TND_ADMIT_DEGRADE;
  probe.max_tokens_cap = 1;
  start_server(true, {}, &probe.table, &probe);
  auto c = client();
  auto res = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(res);
  ASSERT_EQ(res->status, 200) << res->body;
  const auto j = nlohmann::json::parse(res->body);
  EXPECT_EQ(j["usage"]["completion_tokens"].get<int>(), 1) << "max_tokens 4 in the body, cap 1";
  EXPECT_EQ(j["choices"][0]["finish_reason"].get<std::string>(), "length");
  ASSERT_TRUE(wait_releases(probe, 1));
  std::lock_guard<std::mutex> lk(probe.mu);
  EXPECT_EQ(probe.usages[0].finish_reason, TND_FINISH_LENGTH);
  EXPECT_EQ(probe.usages[0].completion_tokens, 1u);
}

// A body that does not parse ends the request between the two identity calls.
// The first call is then the last one, and it admitted, so the stage gets one
// release, with the id that call saw (admission.h). It never gets req_id 0.
TEST_F(HttpMetricsTest, ABodyThatDoesNotParseReleasesOnceWithTheIdAdmitSaw) {
  IdentityProbe probe;
  start_server(true, {}, &probe.table, &probe);
  auto c = client();
  auto res = c.Post("/v1/chat/completions", "{not json", "application/json");
  ASSERT_TRUE(res);
  EXPECT_EQ(res->status, 400);
  std::this_thread::sleep_for(std::chrono::milliseconds(200)); // settle, UNMEASURED
  std::lock_guard<std::mutex> lk(probe.mu);
  EXPECT_EQ(probe.bad_ctx, 0);
  ASSERT_EQ(probe.paths.size(), 1u) << "the second call never ran";
  ASSERT_NE(probe.ids[0], 0u);
  ASSERT_EQ(probe.released.size(), 1u);
  EXPECT_EQ(probe.released[0], probe.ids[0]);
}

} // namespace

// --- The four submit sites: both endpoints x stream and non-stream ----------

TEST_F(HttpMetricsTest, HealthReportsSnapshotsWithoutMetricsPage) {
  // Neither the loop nor the HTTP server has a metrics page.
  loop_.reset();
  page_.reset();
  ServeConfig cfg;
  cfg.num_blocks = 256;
  cfg.block_size = 16;
  cfg.max_num_seqs = 8;
  cfg.max_num_tokens = 4096;
  loop_.reset(new ServeLoop(cfg, std::ref(fwd_),
                           [](const std::vector<int32_t>& ids) {
                             return std::string(ids.size(), 'x');
                           }, nullptr));
  const auto router = loop_->router_snapshot();
  const auto engine = loop_->engine_metrics_snapshot();
  start_server(false);
  auto c = client();
  const auto response = c.Get("/health");
  ASSERT_TRUE(response != nullptr);
  ASSERT_EQ(response->status, 200);
  EXPECT_EQ(response->body.find("{\"status\":\"ok\",\"model\":\"test-model\""), 0u);
  const auto body = nlohmann::json::parse(response->body);
  EXPECT_EQ(body.at("status"), "ok");
  EXPECT_EQ(body.at("model"), "test-model");
  EXPECT_EQ(body.at("seats"), router.seats);
  EXPECT_EQ(body.at("host_seats"), router.host_seats);
  EXPECT_EQ(body.at("kv_free_blocks"), router.kv_free_blocks);
  EXPECT_EQ(body.at("host_free_blocks"), router.host_free_blocks);
  EXPECT_EQ(body.at("waiting"), router.waiting);
  // F4.3: the router prices a host restore against a re-prefill; both prices and
  // the block size are published so the tie-break can arm without a flag.
  EXPECT_GE(body.at("kv_admission").at("restore_us_per_block").get<double>(), 0.0);
  EXPECT_GE(body.at("kv_admission").at("prefill_us_per_token").get<double>(), 0.0);
  EXPECT_EQ(body.at("kv_admission").at("block_tokens"), cfg.block_size);
  EXPECT_EQ(body.at("conversations"), router.conversations);
  const auto& admission = body.at("kv_admission");
  EXPECT_EQ(admission.at("lpm"), engine.lpm);
  EXPECT_EQ(admission.at("fit_cap"), engine.fit_cap);
  EXPECT_EQ(admission.at("stay_set"), engine.stay_set);
  EXPECT_EQ(admission.at("stay_rounds"), engine.stay_rounds);
  EXPECT_EQ(admission.at("host_tier_slots"), engine.host_num_slots);
  ASSERT_TRUE(admission.contains("layout"));
  if (engine.layout)
    EXPECT_EQ(admission.at("layout"), std::string(*engine.layout));
  else
    EXPECT_TRUE(admission.at("layout").is_null());
}

// POST /tnd/reset_prefix_cache answers 200 with the eviction policy in force
// (each A/B cell starts empty).
TEST_F(HttpMetricsTest, ResetPrefixCacheAnswersWithThePolicy) {
  start_server();
  auto c = client();
  auto r = c.Post("/tnd/reset_prefix_cache", "", "application/json");
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 200);
  EXPECT_NE(r->body.find("\"status\":\"ok\""), std::string::npos) << r->body;
  EXPECT_NE(r->body.find("\"kv_eviction\":\"lru\""), std::string::npos) << r->body;
}

// A POST with no body and no Content-Length (`curl -X POST host/tnd/reset_prefix_cache`)
// has an empty body (RFC 9112 §6.3) and must be answered at once. Before the fix
// cpp-httplib read it until EOF, so the client and the server each waited for the
// other (2026-11-12 B200 run: a server restart). The socket stays open while the
// test reads, as curl's does.
TEST_F(HttpMetricsTest, BodilessPostToResetPrefixCacheAnswersAtOnce) {
  start_server();
  const auto r = tnd_test::raw_http(
      port_, "POST /tnd/reset_prefix_cache HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", 3000);
  ASSERT_TRUE(r.complete) << "no full answer in " << r.elapsed_ms << " ms: " << r.head;
  EXPECT_EQ(r.status, 200);
  EXPECT_LT(r.elapsed_ms, 1000.0);
  EXPECT_NE(r.body.find("\"status\":\"ok\""), std::string::npos) << r.body;
}

// The other POST routes have the same bodiless case: an empty body is not JSON,
// so they answer 400 at once instead of hanging.
TEST_F(HttpMetricsTest, BodilessPostToTheCompletionRoutesIsAnImmediate400) {
  start_server();
  for (const char *path : {"/v1/completions", "/v1/chat/completions"}) {
    const auto r = tnd_test::raw_http(
        port_, std::string("POST ") + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", 3000);
    ASSERT_TRUE(r.complete) << path << ": no full answer in " << r.elapsed_ms << " ms";
    EXPECT_EQ(r.status, 400) << path;
    EXPECT_LT(r.elapsed_ms, 1000.0) << path;
  }
}

// A chunked POST still reads its body: the default applies only when neither
// Content-Length nor Transfer-Encoding is present.
TEST_F(HttpMetricsTest, ChunkedPostBodyIsStillRead) {
  start_server();
  const std::string body = completion_body(false);
  char size[16];
  std::snprintf(size, sizeof(size), "%zx", body.size());
  const auto r = tnd_test::raw_http(
      port_,
      std::string("POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                  "Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n") +
          size + "\r\n" + body + "\r\n0\r\n\r\n",
      5000);
  ASSERT_TRUE(r.complete) << r.head;
  EXPECT_EQ(r.status, 200) << r.body;
}

TEST_F(HttpMetricsTest, AllFourSubmitSitesProduceExactlyOneSuccessEach) {
  start_server();
  auto c = client();

  auto r1 = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(r1 != nullptr);
  EXPECT_EQ(r1->status, 200);
  auto r2 = c.Post("/v1/chat/completions", chat_body(true), "application/json");
  ASSERT_TRUE(r2 != nullptr);
  EXPECT_EQ(r2->status, 200);
  auto r3 = c.Post("/v1/completions", completion_body(false), "application/json");
  ASSERT_TRUE(r3 != nullptr);
  EXPECT_EQ(r3->status, 200);
  auto r4 = c.Post("/v1/completions", completion_body(true), "application/json");
  ASSERT_TRUE(r4 != nullptr);
  EXPECT_EQ(r4->status, 200);

  EXPECT_EQ(total_terminals(), 4u) << "one terminal per request, no more";
  EXPECT_EQ(counter(TerminalSlot::kSuccessStop) +
                counter(TerminalSlot::kSuccessLength),
            4u);
}

// a request whose prompt plus max_tokens exceeds the engine's
// per-sequence capacity (max_blocks_per_seq x block_size; 256 x 16 = 4096
// tokens here) gets HTTP 400 with an OpenAI-style error on all four submit
// sites, streamed or not, and never reaches the forward. Before the fix the
// driver refused it after submit and the client got 200 with a usage body
// (1x RTX 5060 Ti, TinyLlama-1.1B, prompt 4001 + max_tokens 16 over 2048).
TEST_F(HttpMetricsTest, APromptPastThePerSequenceCapacityIsA400OnEverySubmitSite) {
  start_server();
  auto c = client();
  // "hi" + 5000 output tokens: over by its max_tokens alone.
  std::string long_ids;
  for (int i = 0; i < 4100; ++i) long_ids += (i ? "," : "") + std::to_string(100 + i % 50);
  const std::string over_prompt =
      "{\"model\":\"m\",\"prompt\":[" + long_ids + "],\"max_tokens\":4,\"stream\":";
  const std::vector<std::pair<const char *, std::string>> cases = {
      {"/v1/chat/completions", chat_body(false, 5000)},
      {"/v1/chat/completions", chat_body(true, 5000)},
      {"/v1/completions", over_prompt + "false}"},  // 4100 prompt ids: over by the prompt
      {"/v1/completions", over_prompt + "true}"},
  };
  for (const auto &[path, body] : cases) {
    auto r = c.Post(path, body, "application/json");
    ASSERT_TRUE(r != nullptr) << path;
    EXPECT_EQ(r->status, 400) << path << " " << body.substr(0, 80) << ": " << r->body;
    const auto j = nlohmann::json::parse(r->body);
    EXPECT_EQ(j["error"]["type"], "invalid_request_error") << r->body;
    EXPECT_EQ(j["error"]["code"], "prompt_too_long") << r->body;
    EXPECT_NE(j["error"]["message"].get<std::string>().find(
                  "exceeds this engine's per-sequence capacity of 4096 tokens"),
              std::string::npos)
        << r->body;
  }
  EXPECT_EQ(counter(TerminalSlot::kFailed400), 4u);
  EXPECT_EQ(total_terminals(), 4u) << "one terminal per request, no more";
  {
    std::lock_guard<std::mutex> lk(fwd_.mu);
    EXPECT_TRUE(fwd_.cohorts.empty()) << "a refused request reached the forward";
  }

  // A request that fits is still served.
  auto ok = c.Post("/v1/chat/completions", chat_body(false, 4), "application/json");
  ASSERT_TRUE(ok != nullptr);
  EXPECT_EQ(ok->status, 200) << ok->body;
}

// GET /metrics on the server's own port carries the request metrics under vLLM's names.
// After one finished request every family is
// present, the request is counted once, and the families /metrics served before are still there.
TEST_F(HttpMetricsTest, MetricsCarriesEveryVllmNamedFamilyAfterOneRequest) {
  start_server();
  auto c = client();
  auto r = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(r != nullptr);
  ASSERT_EQ(r->status, 200);

  auto m = c.Get("/metrics");
  ASSERT_TRUE(m != nullptr);
  ASSERT_EQ(m->status, 200);
  const std::string& b = m->body;
  for (const char* type_line : {
           "# TYPE vllm:time_to_first_token_seconds histogram",
           "# TYPE vllm:request_time_per_output_token_seconds histogram",
           "# TYPE vllm:e2e_request_latency_seconds histogram",
           "# TYPE vllm:num_requests_running gauge",
           "# TYPE vllm:num_requests_waiting gauge",
           "# TYPE vllm:kv_cache_usage_perc gauge",
           "# TYPE vllm:request_success_total counter",
           "# TYPE tnd_kv_blocks_total gauge",
           "# TYPE tnd_kv_blocks_free gauge",
           "# TYPE tnd_prefix_cache_block_queries_total counter",
           "# TYPE tnd_prefix_cache_block_hits_total counter",
           "# TYPE tnd_input_tokens_total counter",  // the families served before stay
           "# TYPE tnd_forward_oom_total counter",
       })
    EXPECT_NE(b.find(std::string(type_line) + "\n"), std::string::npos) << type_line;

  // The one request: observed once in TTFT and e2e, counted once as a success. The stub emits two
  // tokens, so TPOT (defined from two tokens up) has its observation too unless both tokens carry
  // the same stamp.
  const std::string lbl = "{engine=\"0\",model_name=\"test-model\"} ";
  EXPECT_NE(b.find("vllm:time_to_first_token_seconds_count" + lbl + "1\n"), std::string::npos) << b;
  EXPECT_NE(b.find("vllm:e2e_request_latency_seconds_count" + lbl + "1\n"), std::string::npos) << b;
  const uint64_t ok = counter(TerminalSlot::kSuccessStop) + counter(TerminalSlot::kSuccessLength);
  EXPECT_EQ(ok, 1u);
  const std::string stop = "vllm:request_success_total{engine=\"0\",finished_reason=\"stop\","
                           "model_name=\"test-model\"} " +
                           std::to_string(counter(TerminalSlot::kSuccessStop)) + "\n";
  const std::string length = "vllm:request_success_total{engine=\"0\",finished_reason=\"length\","
                             "model_name=\"test-model\"} " +
                             std::to_string(counter(TerminalSlot::kSuccessLength)) + "\n";
  EXPECT_NE(b.find(stop), std::string::npos) << b;
  EXPECT_NE(b.find(length), std::string::npos) << b;
  EXPECT_NE(b.find("tnd_kv_blocks_total{model_name=\"test-model\"} 256\n"), std::string::npos) << b;
}

// Request metrics, second piece: every copy of a multi-copy server records. The fixture's server owns the
// shared file, as the first copy of a two-replica server does. A second page built on the same path
// loses the O_EXCL create, as the second copy does, and records into a page in its own memory. Each
// copy's GET /metrics carries its own finished request; the owner's file holds the owner's only.
TEST_F(HttpMetricsTest, ASecondCopyRecordsItsOwnRequestsAndTheOwnersFileIsUntouched) {
  start_server();

  PageInit init;
  init.path = g_path.c_str();
  init.resolve_gid = &stub_gid;
  init.read_start_ticks = &stub_ticks;
  EngineMetricsPage page2("test-model", init);
  ASSERT_FALSE(page2.active()) << "the first copy owns the shared file";
  ASSERT_TRUE(page2.process_private());
  ASSERT_TRUE(page2.recording());
  page2.publish_capacity(128, 128);
  page2.set_workload_ready(true);

  StubForward fwd2;
  ServeConfig cfg;
  cfg.num_blocks = 128;
  cfg.block_size = 16;
  cfg.max_num_seqs = 8;
  cfg.max_num_tokens = 4096;
  ServeLoop loop2(cfg, std::ref(fwd2),
                  [](const std::vector<int32_t>& ids) { return std::string(ids.size(), 'x'); },
                  &page2);
  loop2.start();
  HttpServer server2(loop2, *tmpl_, *tok_, "test-model", "127.0.0.1", 0, &page2,
                     ServerSamplingParams{});
  const int port2 = server2.prepare_and_bind();
  ASSERT_GT(port2, 0);
  std::thread t2([&] { server2.listen_after_bind(); });

  httplib::Client c2("127.0.0.1", port2);
  c2.set_read_timeout(10, 0);
  auto c1 = client();
  // One request on the owner, two on the second copy, so the two bodies cannot be confused.
  auto r1 = c1.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(r1 != nullptr);
  ASSERT_EQ(r1->status, 200);
  for (int i = 0; i < 2; ++i) {
    auto r2 = c2.Post("/v1/chat/completions", chat_body(false), "application/json");
    ASSERT_TRUE(r2 != nullptr);
    ASSERT_EQ(r2->status, 200);
  }

  auto m1 = c1.Get("/metrics");
  auto m2 = c2.Get("/metrics");
  ASSERT_TRUE(m1 != nullptr && m2 != nullptr);
  ASSERT_EQ(m1->status, 200);
  ASSERT_EQ(m2->status, 200);
  for (const std::string* b : {&m1->body, &m2->body}) {
    for (const char* type_line : {
             "# TYPE vllm:time_to_first_token_seconds histogram",
             "# TYPE vllm:request_time_per_output_token_seconds histogram",
             "# TYPE vllm:e2e_request_latency_seconds histogram",
             "# TYPE vllm:num_requests_running gauge",
             "# TYPE vllm:num_requests_waiting gauge",
             "# TYPE vllm:kv_cache_usage_perc gauge",
             "# TYPE vllm:request_success_total counter",
             "# TYPE tnd_kv_blocks_total gauge",
             "# TYPE tnd_kv_blocks_free gauge",
         })
      EXPECT_NE(b->find(std::string(type_line) + "\n"), std::string::npos) << type_line;
    EXPECT_EQ(b->find("not recorded"), std::string::npos);
  }
  const std::string lbl = "{engine=\"0\",model_name=\"test-model\"} ";
  EXPECT_NE(m1->body.find("vllm:e2e_request_latency_seconds_count" + lbl + "1\n"),
            std::string::npos) << m1->body;
  EXPECT_NE(m2->body.find("vllm:e2e_request_latency_seconds_count" + lbl + "2\n"),
            std::string::npos) << m2->body;
  EXPECT_NE(m1->body.find("tnd_kv_blocks_total{model_name=\"test-model\"} 256\n"),
            std::string::npos);
  EXPECT_NE(m2->body.find("tnd_kv_blocks_total{model_name=\"test-model\"} 128\n"),
            std::string::npos) << m2->body;

  // The shared file is the owner's: one success, 256 blocks, and still 1,024 bytes.
  EXPECT_EQ(counter(TerminalSlot::kSuccessStop) + counter(TerminalSlot::kSuccessLength), 1u);
  EXPECT_EQ(total_terminals(), 1u);
  EXPECT_EQ(word_at(992), 256u);
  struct stat st;
  ASSERT_EQ(::stat(g_path.c_str(), &st), 0);
  EXPECT_EQ(st.st_size, 1024);

  server2.stop();
  t2.join();
  loop2.stop();
}

// PR4 step 6: a host without the DEB (no tnd-metrics group) records into a private page. Its
// GET /metrics carries the seven vllm: families after one request, and its gauges are read from the
// engine at the scrape (plan section 8.8): the page never got a capacity pair, yet the block count is
// the pool's.
TEST_F(HttpMetricsTest, AHostWithNoMetricsGroupRecordsPrivatelyAndServesTheVllmFamilies) {
  PageInit init;
  init.path = g_path.c_str();
  init.resolve_gid = &stub_gid_missing;
  init.read_start_ticks = &stub_ticks;
  EngineMetricsPage page2("test-model", init);
  ASSERT_FALSE(page2.active());
  ASSERT_TRUE(page2.process_private());
  ASSERT_TRUE(page2.recording());
  ASSERT_STREQ(page2.why_private(), kWhyPrivateNoSharedFile);

  StubForward fwd2;
  ServeConfig cfg;
  cfg.num_blocks = 128;
  cfg.block_size = 16;
  cfg.max_num_seqs = 8;
  cfg.max_num_tokens = 4096;
  ServeLoop loop2(cfg, std::ref(fwd2),
                  [](const std::vector<int32_t>& ids) { return std::string(ids.size(), 'x'); },
                  &page2);
  loop2.start();
  HttpServer server2(loop2, *tmpl_, *tok_, "test-model", "127.0.0.1", 0, &page2,
                     ServerSamplingParams{});
  const int port2 = server2.prepare_and_bind();
  ASSERT_GT(port2, 0);
  std::thread t2([&] { server2.listen_after_bind(); });
  httplib::Client c2("127.0.0.1", port2);
  c2.set_read_timeout(10, 0);

  auto r = c2.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(r != nullptr);
  ASSERT_EQ(r->status, 200);
  auto m = c2.Get("/metrics");
  ASSERT_TRUE(m != nullptr);
  ASSERT_EQ(m->status, 200);
  const std::string& b = m->body;
  for (const char* type_line : {
           "# TYPE vllm:time_to_first_token_seconds histogram",
           "# TYPE vllm:request_time_per_output_token_seconds histogram",
           "# TYPE vllm:e2e_request_latency_seconds histogram",
           "# TYPE vllm:num_requests_running gauge",
           "# TYPE vllm:num_requests_waiting gauge",
           "# TYPE vllm:kv_cache_usage_perc gauge",
           "# TYPE vllm:request_success_total counter",
       })
    EXPECT_NE(b.find(std::string(type_line) + "\n"), std::string::npos) << type_line;
  // The seven request families plus step 9's three loop counters; no spec family (K = 0).
  size_t vllm_types = 0;
  for (size_t at = b.find("# TYPE vllm:"); at != std::string::npos; at = b.find("# TYPE vllm:", at + 1))
    ++vllm_types;
  EXPECT_EQ(vllm_types, 10u) << b;
  EXPECT_EQ(b.find("not recorded"), std::string::npos) << b;
  const std::string lbl = "{engine=\"0\",model_name=\"test-model\"} ";
  EXPECT_NE(b.find("vllm:e2e_request_latency_seconds_count" + lbl + "1\n"), std::string::npos) << b;
  EXPECT_NE(b.find("vllm:num_requests_running" + lbl + "0\n"), std::string::npos) << b;
  EXPECT_NE(b.find("tnd_kv_blocks_total{model_name=\"test-model\"} 128\n"), std::string::npos) << b;
  EXPECT_EQ(page2.snapshot().kv_total_blocks, 0u) << "the gauge came from the engine, not the page";
  server2.stop();
  t2.join();
  loop2.stop();
}

// Request metrics, multi-copy gauges. A copy that records into a private page
// does not publish its gauges per step. GET /metrics reads running, waiting and the KV block counts
// from the engine when the scrape arrives (ServeLoop::live_gauges). This test fails if that read is
// removed: the private page's own gauge words stay zero while requests are in flight, which the
// snapshot assertions below pin.
TEST_F(HttpMetricsTest, ASecondCopysScrapeReadsItsGaugesFromTheEngine) {
  PageInit init;
  init.path = g_path.c_str();
  init.resolve_gid = &stub_gid;
  init.read_start_ticks = &stub_ticks;
  EngineMetricsPage page2("test-model", init);
  ASSERT_TRUE(page2.process_private());
  ASSERT_TRUE(page2.recording());
  ASSERT_FALSE(page2.sidecar_reads());
  ASSERT_TRUE(page_->sidecar_reads()) << "the owner's file is still published per step";
  page2.publish_capacity(128, 128);
  page2.set_workload_ready(true);

  StubForward fwd2;
  fwd2.finish_after = 1000;       // the requests end on max_tokens, not on the stub
  fwd2.step_delay_ms.store(20);   // keeps them in flight while the scrape polls
  ServeConfig cfg;
  cfg.num_blocks = 128;
  cfg.block_size = 16;
  cfg.max_num_seqs = 2;          // the third request below has to wait for a row
  cfg.max_num_tokens = 4096;
  // The queue cap (queue_cap_sessions) is max(max_num_seqs, num_blocks / max_blocks_per_seq).
  // All three requests may be waiting at once, before the driver places the first, so the pool
  // is cut into kRequests sequences: 128 / 3 = 42 blocks, 672 tokens each, and a request here
  // needs fewer than 200. With the default 256 blocks per sequence the cap is 2 and the third
  // request gets a 503 where this test needs it to wait.
  constexpr int kRequests = 3;
  cfg.max_blocks_per_seq = cfg.num_blocks / kRequests;
  ServeLoop loop2(cfg, std::ref(fwd2),
                  [](const std::vector<int32_t>& ids) { return std::string(ids.size(), 'x'); },
                  &page2);
  loop2.start();
  ASSERT_GE(loop2.queue_cap(), kRequests) << "the queue cap would refuse a request this test queues";
  HttpServer server2(loop2, *tmpl_, *tok_, "test-model", "127.0.0.1", 0, &page2,
                     ServerSamplingParams{});
  const int port2 = server2.prepare_and_bind();
  ASSERT_GT(port2, 0);
  std::thread t2([&] { server2.listen_after_bind(); });

  const std::string lbl = "{engine=\"0\",model_name=\"test-model\"} ";
  auto value = [](const std::string& body, const std::string& series) -> long long {
    const size_t at = body.find("\n" + series);
    if (at == std::string::npos) return -1;
    return std::atoll(body.c_str() + at + 1 + series.size());
  };
  auto scrape = [&]() {
    httplib::Client c("127.0.0.1", port2);
    c.set_read_timeout(10, 0);
    auto m = c.Get("/metrics");
    return (m != nullptr && m->status == 200) ? m->body : std::string();
  };

  // Idle: nothing runs, every block is free.
  std::string idle = scrape();
  EXPECT_EQ(value(idle, "vllm:num_requests_running" + lbl), 0) << idle;
  EXPECT_EQ(value(idle, "tnd_kv_blocks_total{model_name=\"test-model\"} "), 128);
  EXPECT_EQ(value(idle, "tnd_kv_blocks_free{model_name=\"test-model\"} "), 128);

  // Three requests against two rows: two run and one waits.
  std::atomic<int> ok{0};
  std::vector<std::thread> reqs;
  for (int i = 0; i < kRequests; ++i)
    reqs.emplace_back([&] {
      httplib::Client c("127.0.0.1", port2);
      c.set_read_timeout(30, 0);
      auto r = c.Post("/v1/chat/completions", chat_body(false, 64), "application/json");
      if (r != nullptr && r->status == 200) ++ok;
    });
  std::string busy;
  bool saw_both = false;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
  while (!saw_both && std::chrono::steady_clock::now() < deadline) {
    busy = scrape();
    saw_both = value(busy, "vllm:num_requests_running" + lbl) == 2 &&
               value(busy, "vllm:num_requests_waiting" + lbl) >= 1;
    if (!saw_both) std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  EXPECT_TRUE(saw_both) << "a scrape during the requests must show two running and one waiting\n" << busy;
  if (saw_both) {
    EXPECT_EQ(value(busy, "tnd_kv_blocks_total{model_name=\"test-model\"} "), 128);
    const long long free_busy = value(busy, "tnd_kv_blocks_free{model_name=\"test-model\"} ");
    EXPECT_GE(free_busy, 0);
    EXPECT_LT(free_busy, 128) << "two running requests hold KV blocks";
    EXPECT_EQ(busy.find("vllm:kv_cache_usage_perc" + lbl + "0\n"), std::string::npos) << busy;
    // The driver wrote none of this into the private page: the values came from the scrape's read.
    const EngineMetricsSnapshot raw = page2.snapshot();
    EXPECT_EQ(raw.num_requests_running, 0u);
    EXPECT_EQ(raw.num_requests_waiting, 0u);
    EXPECT_EQ(raw.kv_free_blocks, 128u);
  }

  for (auto& t : reqs) t.join();
  EXPECT_EQ(ok.load(), kRequests);

  // Finished: nothing runs or waits, and the per-request observes are in the page.
  std::string done;
  long long running_done = -1;
  const auto deadline2 = std::chrono::steady_clock::now() + std::chrono::seconds(20);
  while (std::chrono::steady_clock::now() < deadline2) {
    done = scrape();
    running_done = value(done, "vllm:num_requests_running" + lbl);
    if (running_done == 0) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  EXPECT_EQ(running_done, 0) << done;
  EXPECT_EQ(value(done, "vllm:num_requests_waiting" + lbl), 0);
  EXPECT_EQ(value(done, "vllm:e2e_request_latency_seconds_count" + lbl), 3) << done;
  EXPECT_EQ(value(done, "vllm:time_to_first_token_seconds_count" + lbl), 3);
  EXPECT_EQ(value(done, "vllm:request_time_per_output_token_seconds_count" + lbl), 3);
  EXPECT_GT(value(done, "tnd_prefix_cache_block_queries_total{model_name=\"test-model\"} "), 0)
      << done;

  // The owner's file saw none of it.
  EXPECT_EQ(total_terminals(), 0u);

  server2.stop();
  t2.join();
  loop2.stop();
}

// Burst connect: cpp-httplib built with
// select() gives up on any socket numbered 1,024 or above. The rank's server then
// closed the connection before reading the request (keep_alive -> select_read),
// and a stream waiting for its first token was cancelled as a gone client
// (is_writable -> select_write). The router holds two sockets per stream, so at
// c512 on 4x B300 its sockets passed 1,024 and 6-13 of 512 streams failed.
// Descriptors 0-1,023 are held here, so every socket of this test is past 1,024.
TEST_F(HttpMetricsTest, AStreamOnASocketNumberedPast1024IsServed) {
  tnd_test::LowFdsHeld low(1024, 256);
  if (!low.ok())
    GTEST_SKIP() << "the hard open-file limit is below 1,280";
  // 300 ms per step: the stream waits through at least one 200 ms client check
  // (next_or_client_gone) before its first token, on a socket past 1,024.
  fwd_.finish_after = 2;
  fwd_.step_delay_ms.store(300);
  start_server();

  // The server alone: a plain socket with poll() as the client, no httplib.
  const std::string body = completion_body(false);
  const auto raw = tnd_test::raw_http(
      port_,
      "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
      "Content-Type: application/json\r\nContent-Length: " +
          std::to_string(body.size()) + "\r\n\r\n" + body,
      10000);
  EXPECT_TRUE(raw.complete) << "the server closed the connection without an answer";
  EXPECT_EQ(raw.status, 200) << raw.head;

  // A stream through httplib's client, built like the router's (tnd_httplib).
  auto c = client();
  httplib::Request req;
  req.method = "POST";
  req.path = "/v1/chat/completions";
  req.set_header("Content-Type", "application/json");
  req.body = chat_body(true);
  std::string got;
  req.content_receiver = [&](const char *d, size_t n, uint64_t, uint64_t) {
    got.append(d, n);
    return true;
  };
  auto r = c.send(req);
  ASSERT_TRUE(r) << "client: " << httplib::to_string(r.error());
  EXPECT_EQ(r->status, 200);
  EXPECT_NE(got.find("data: [DONE]"), std::string::npos) << got;
  EXPECT_EQ(counter(TerminalSlot::kFailedCancelled), 0u)
      << "a live stream was cancelled as if its client had gone";
  EXPECT_EQ(counter(TerminalSlot::kSuccessStop) + counter(TerminalSlot::kSuccessLength), 2u);
}

// --- Phase 1: decode failures ----------------------------------------------

TEST_F(HttpMetricsTest, MalformedJsonIsFourHundredAndOneFailed400) {
  start_server();
  auto c = client();
  auto r = c.Post("/v1/chat/completions", "{not json", "application/json");
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 400);
  EXPECT_EQ(counter(TerminalSlot::kFailed400), 1u);
  EXPECT_EQ(total_terminals(), 1u);
}

TEST_F(HttpMetricsTest, WrongTypedFieldIsFourHundredAndOneFailed400) {
  start_server();
  auto c = client();
  // j.value("stream", false) on a string raises nlohmann type_error.302.
  auto r = c.Post("/v1/chat/completions",
                  "{\"model\":\"m\",\"messages\":[],\"stream\":\"yes\"}",
                  "application/json");
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 400);
  EXPECT_EQ(counter(TerminalSlot::kFailed400), 1u);
  EXPECT_EQ(total_terminals(), 1u);
}

TEST_F(HttpMetricsTest, DecodeBadAllocIsCountedOnceAndTheProcessSurvives) {
  start_server();
  arm(FailStage::kDecode, 1);
  auto c = client();
  auto bad = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(bad != nullptr);
  // A bad_alloc during decode is caught by the same phase-1 handler, so the
  // status is the 400 this endpoint has always answered with.
  EXPECT_EQ(bad->status, 400);
  EXPECT_EQ(counter(TerminalSlot::kFailed400), 1u);
  EXPECT_EQ(counter(TerminalSlot::kFailedOom), 0u) << "oom has no producer";
  EXPECT_EQ(total_terminals(), 1u);

  // One-shot: the very next request must succeed, proving nothing was left in a
  // broken state.
  auto ok = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(ok != nullptr);
  EXPECT_EQ(ok->status, 200);
  EXPECT_EQ(total_terminals(), 2u);
}

// --- Phase 2: pre-acceptance failures --------------------------------------

TEST_F(HttpMetricsTest, TokenizerThrowKeepsItsFiveHundredAndCountsOnce) {
  start_server();
  arm(FailStage::kTokenize, 1);
  auto c = client();
  auto r = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(r != nullptr);
  // These steps were unguarded before, so the throw escaped to cpp-httplib,
  // which answers 500. Counting then rethrowing keeps that wire behaviour.
  EXPECT_EQ(r->status, 500);
  EXPECT_EQ(counter(TerminalSlot::kFailed500), 1u);
  EXPECT_EQ(total_terminals(), 1u);

  auto ok = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(ok != nullptr);
  EXPECT_EQ(ok->status, 200);
}

TEST_F(HttpMetricsTest, TokenizerThrowOnCompletionsToo) {
  start_server();
  arm(FailStage::kTokenize, 1);
  auto c = client();
  auto r = c.Post("/v1/completions", completion_body(false), "application/json");
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 500);
  EXPECT_EQ(counter(TerminalSlot::kFailed500), 1u);
  EXPECT_EQ(total_terminals(), 1u);
}

TEST_F(HttpMetricsTest, TemplateThrowIsChatOnlyAndCountsOnce) {
  start_server();
  arm(FailStage::kTemplate, 1);
  auto c = client();
  // /v1/completions takes a raw prompt and applies no template, so the same
  // armed stage must leave it untouched.
  auto comp = c.Post("/v1/completions", completion_body(false),
                     "application/json");
  ASSERT_TRUE(comp != nullptr);
  EXPECT_EQ(comp->status, 200) << "completions must not run a chat template";
  EXPECT_EQ(counter(TerminalSlot::kFailed500), 0u);
}

// --- The 503 refusal --------------------------------------------------------

TEST_F(HttpMetricsTest, RefusedSubmitIsFiveOhThreeAndOneEngineUnavailable) {
  // A never-started ServeLoop has acceptance closed, which is exactly the state
  // a POST arriving after stop() hits.
  start_server(/*open_acceptance=*/false);
  auto c = client();
  auto r = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 503);
  EXPECT_EQ(counter(TerminalSlot::kFailedEngineUnavailable), 1u);
  EXPECT_EQ(total_terminals(), 1u);

  // Streaming takes the same route, and must not hang waiting on a sink nobody
  // will ever feed.
  auto rs = c.Post("/v1/chat/completions", chat_body(true), "application/json");
  ASSERT_TRUE(rs != nullptr);
  EXPECT_EQ(rs->status, 503);
  EXPECT_EQ(counter(TerminalSlot::kFailedEngineUnavailable), 2u);
  EXPECT_EQ(total_terminals(), 2u);
}

// --- Phase 3 and 3b: the driver owns the terminal --------------------------

TEST_F(HttpMetricsTest, PostAcceptThrowYieldsExactlyOneDriverOwnedTerminal) {
  start_server();
  arm(FailStage::kPostAccept, 1);
  auto c = client();
  auto r = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 500) << "escaped throw keeps cpp-httplib's 500";

  // The callback recorded nothing; the driver recorded exactly one terminal via
  // the request_abort it was handed.
  for (int i = 0; i < 100 && total_terminals() == 0; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  EXPECT_EQ(total_terminals(), 1u) << "exactly one terminal, never two";
  EXPECT_EQ(counter(TerminalSlot::kFailed500), 0u)
      << "phase 3 must not record a counter";
  EXPECT_EQ(counter(TerminalSlot::kFailedCancelled), 1u);
}

TEST_F(HttpMetricsTest, ProviderBodyThrowClosesTheStreamAsCancelledNotSuccess) {
  fwd_.finish_after = 1000;  // keep generating so the throw lands mid-stream
  start_server();
  arm(FailStage::kProviderBody, 1);
  auto c = client();
  auto r = c.Post("/v1/chat/completions", chat_body(true), "application/json");
  // The stream closes; whether httplib reports a partial response or an error
  // is not the contract. The contract is the terminal the driver records.
  (void)r;
  for (int i = 0; i < 200 && total_terminals() == 0; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  EXPECT_EQ(total_terminals(), 1u);
  EXPECT_EQ(counter(TerminalSlot::kFailedCancelled), 1u)
      << "a failed stream must never be recorded as a success";
  EXPECT_EQ(counter(TerminalSlot::kSuccessStop), 0u);
}

TEST_F(HttpMetricsTest, SerializationFailureAfterSuccessLeavesTheSuccessStanding) {
  // The engine completes first (two tokens), and only then does the provider
  // throw. The success is already latched, so the late abort is a no-op and no
  // second terminal appears.
  fwd_.finish_after = 1;
  start_server();
  auto c = client();
  auto ok = c.Post("/v1/chat/completions", chat_body(true), "application/json");
  ASSERT_TRUE(ok != nullptr);
  for (int i = 0; i < 200 && total_terminals() == 0; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  ASSERT_EQ(total_terminals(), 1u);
  const uint64_t successes = counter(TerminalSlot::kSuccessStop) +
                             counter(TerminalSlot::kSuccessLength);
  ASSERT_EQ(successes, 1u);

  // A late abort for the retired request adds nothing.
  loop_->request_abort(1);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(total_terminals(), 1u);
  EXPECT_EQ(counter(TerminalSlot::kFailedCancelled), 0u);
}

TEST_F(HttpMetricsTest, ClientDisconnectMidStreamYieldsOneDriverOwnedCancelled) {
  // The token budget MUST NOT be reachable inside the assertion window below,
  // or a timing loss is scored as a success instead of a failure.
  //
  // 2026-11-15, a develop CI run @ 93eaeab: kFailedCancelled 0 (want 1)
  // and kSuccessLength 1 (want 0). At 30 ms/step the 100-token budget is spent
  // in ~3 s, inside the 5 s poll loop, so a slow RST let the request retire by
  // length and the test read a green "success" off a stream whose client had
  // gone. The test was unchanged since f424e668 (2026-10-11) and four prior
  // develop runs were green: a race, not a regression.
  //
  // 200 ms/step spends the same 100 tokens in 20 s against a 5 s window, a 4x
  // margin, and the KV footprint is unchanged (100 tokens, not a larger budget
  // that could hit the pool ceiling). Reaching the budget is now impossible
  // here, so the only terminal this test can observe is the cancellation. If
  // the RST never reaches the provider the poll loop ends with no terminal at
  // all and the first EXPECT fails -- a missing signal, never a false one.
  fwd_.finish_after = 1000;
  fwd_.step_delay_ms.store(200);  // 100 tokens = 20 s, window below = 5 s
  start_server();

  // A raw socket, aborted with SO_LINGER{1,0} so close() sends RST rather than
  // FIN. A graceful FIN is not enough: writes to a half-closed socket keep
  // succeeding until the peer resets, so the provider would stream to
  // completion and never see an error. Only an RST makes the next
  // data_sink.write() fail, which is the path that hands the request to the
  // driver via request_abort.
  const std::string body = chat_body(true, 100);
  const std::string req =
      "POST /v1/chat/completions HTTP/1.1\r\n"
      "Host: 127.0.0.1\r\n"
      "Content-Type: application/json\r\n"
      "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;

  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(fd, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port_));
  addr.sin_addr.s_addr = ::inet_addr("127.0.0.1");
  ASSERT_EQ(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
  ASSERT_EQ(::send(fd, req.data(), req.size(), 0),
            static_cast<ssize_t>(req.size()));

  // Wait until the stream is actually flowing, so the abort lands mid-response
  // rather than before the engine ever saw the request.
  char buf[4096];
  const ssize_t got = ::recv(fd, buf, sizeof(buf), 0);
  EXPECT_GT(got, 0);

  struct linger lg;
  lg.l_onoff = 1;
  lg.l_linger = 0;
  ::setsockopt(fd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
  ::close(fd);

  for (int i = 0; i < 500 && total_terminals() == 0; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  EXPECT_EQ(total_terminals(), 1u)
      << "no terminal in 5 s: the RST never made a provider write fail, so the "
         "driver was never handed the request";
  EXPECT_EQ(counter(TerminalSlot::kFailedCancelled), 1u);
  EXPECT_EQ(counter(TerminalSlot::kSuccessStop), 0u);
  EXPECT_EQ(counter(TerminalSlot::kSuccessLength), 0u)
      << "retired by length, which 100 tokens at 200 ms/step cannot reach in "
         "5 s: the step delay is not being applied";
}

// The node router closes its upstream connection (a FIN, not an RST) when its
// own client gives up. A request that has no token yet, because it waits behind
// a full batch, must be cancelled then: before, the provider noticed only at
// its first token, so the request ran on and kept its KV blocks (2026-11-17,
// 4x B300: requests held 1,804 s after the client had gone).
TEST_F(HttpMetricsTest, AQueuedStreamWhoseClientClosesIsCancelledBeforeItsFirstToken) {
  fwd_.finish_after = 1000;
  fwd_.step_delay_ms.store(30); // 1000 tokens: ~30 s per running stream, longer than the test
  start_server();

  const auto open_stream = [this]() {
    const std::string body = chat_body(true, 1000);
    const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                            "Content-Type: application/json\r\nContent-Length: " +
                            std::to_string(body.size()) + "\r\n\r\n" + body;
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port_));
    addr.sin_addr.s_addr = ::inet_addr("127.0.0.1");
    if (fd < 0 || ::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 ||
        ::send(fd, req.data(), req.size(), 0) != static_cast<ssize_t>(req.size()))
      return -1;
    return fd;
  };
  // True once a token frame arrives within `ms`.
  const auto got_token = [](int fd, int ms) {
    std::string got;
    char buf[4096];
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (got.find("data: ") == std::string::npos) {
      const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                            until - std::chrono::steady_clock::now()).count();
      pollfd p{fd, POLLIN, 0};
      if (left <= 0 || ::poll(&p, 1, static_cast<int>(left)) <= 0)
        return false;
      const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
      if (n <= 0)
        return false;
      got.append(buf, static_cast<size_t>(n));
    }
    return true;
  };
  const auto rst_close = [](int fd) {
    struct linger lg {1, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
    ::close(fd);
  };

  // Open long streams until one gets no token: the batch (max_num_seqs) or the
  // KV fit cap is full, and that request waits in the queue.
  std::vector<int> running;
  int queued = -1;
  for (int i = 0; i < 16 && queued < 0; ++i) {
    const int fd = open_stream();
    ASSERT_GE(fd, 0);
    if (got_token(fd, 1000))
      running.push_back(fd);
    else
      queued = fd;
  }
  ASSERT_GE(queued, 0) << "every request was admitted; nothing to test";
  EXPECT_EQ(total_terminals(), 0u);
  ::close(queued); // a plain close: FIN, as the router's Client::stop() sends
  for (int i = 0; i < 200 && counter(TerminalSlot::kFailedCancelled) == 0; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  EXPECT_EQ(counter(TerminalSlot::kFailedCancelled), 1u)
      << "the queued request was not cancelled within 2 s of its client leaving";
  EXPECT_EQ(total_terminals(), 1u) << "the running streams are untouched";
  for (const int fd : running)
    rst_close(fd);
}

// A non-streaming client has no stream to fail a write on. Before the fix its
// handler blocked in CollectingSink::wait_text() until the request finished, so
// a client that gave up left its request queued and later served for nobody
// (200 of 634 requests at 256 sessions). The handler now
// checks the socket every kClientCheckMs, as the streaming path does.
TEST_F(HttpMetricsTest, AQueuedNonStreamingRequestWhoseClientClosesIsCancelled) {
  fwd_.finish_after = 1000;
  fwd_.step_delay_ms.store(30); // 1000 tokens: ~30 s per request, longer than the test
  start_server();

  const auto open_request = [this]() {
    const std::string body = chat_body(false, 1000);
    const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                            "Content-Type: application/json\r\nContent-Length: " +
                            std::to_string(body.size()) + "\r\n\r\n" + body;
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port_));
    addr.sin_addr.s_addr = ::inet_addr("127.0.0.1");
    if (fd < 0 || ::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 ||
        ::send(fd, req.data(), req.size(), 0) != static_cast<ssize_t>(req.size()))
      return -1;
    return fd;
  };
  const auto settled = [this](int want_total) {
    for (int i = 0; i < 300; ++i) {
      if (loop_->num_running() + loop_->num_waiting() == want_total)
        return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
  };

  // Send requests until one waits in the scheduler: the batch (max_num_seqs)
  // or the KV fit cap is full.
  std::vector<int> fds;
  for (int i = 0; i < 16 && loop_->num_waiting() == 0; ++i) {
    fds.push_back(open_request());
    ASSERT_GE(fds.back(), 0);
    ASSERT_TRUE(settled(i + 1)) << "request " << i << " never reached the engine";
  }
  ASSERT_EQ(loop_->num_waiting(), 1) << "every request was admitted; nothing to test";
  const int running = loop_->num_running();
  EXPECT_EQ(total_terminals(), 0u);

  ::close(fds.back()); // the last request is the waiting one; a plain close sends FIN
  fds.pop_back();
  for (int i = 0; i < 200 && counter(TerminalSlot::kFailedCancelled) == 0; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  EXPECT_EQ(counter(TerminalSlot::kFailedCancelled), 1u)
      << "the queued request was not cancelled within 2 s of its client leaving";
  EXPECT_EQ(total_terminals(), 1u) << "the running requests are untouched";
  EXPECT_EQ(loop_->num_waiting(), 0) << "the cancelled request left the scheduler's queue";
  EXPECT_EQ(loop_->num_running(), running);
  for (const int fd : fds) {
    struct linger lg {1, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
    ::close(fd);
  }
}

// A client states how long it will wait to be admitted (X-Request-Deadline-Ms).
// When that passes and the scheduler has still never placed the request, the
// server answers 503 with Retry-After and says how long the request waited and
// how many were ahead; before, such a request waited for the client's own
// timeout (1,800 s in) with no answer.
TEST_F(HttpMetricsTest, AStatedDeadlineIsAnswered503WhenItPassesOrCannotBeMet) {
  fwd_.finish_after = 1000;
  fwd_.step_delay_ms.store(30); // 1000 tokens: ~30 s per request, longer than the test
  start_server();

  // Fill the engine with long requests that state no deadline, until one
  // waits. None of them is ever refused or timed out.
  const auto open_request = [this]() {
    const std::string body = chat_body(false, 1000);
    const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                            "Content-Type: application/json\r\nContent-Length: " +
                            std::to_string(body.size()) + "\r\n\r\n" + body;
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port_));
    addr.sin_addr.s_addr = ::inet_addr("127.0.0.1");
    if (fd < 0 || ::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 ||
        ::send(fd, req.data(), req.size(), 0) != static_cast<ssize_t>(req.size()))
      return -1;
    return fd;
  };
  std::vector<int> fds;
  for (int i = 0; i < 16 && loop_->num_waiting() == 0; ++i) {
    fds.push_back(open_request());
    ASSERT_GE(fds.back(), 0);
    bool settled = false;
    for (int k = 0; k < 300 && !settled; ++k) {
      settled = loop_->num_running() + loop_->num_waiting() == i + 1;
      if (!settled)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_TRUE(settled) << "request " << i << " never reached the engine";
  }
  ASSERT_EQ(loop_->num_waiting(), 1) << "every request was admitted; nothing to test";

  // 1. The deadline passes while the request waits: both sink kinds get a 503.
  //    The request asks for as many tokens as the fill requests, so it does
  //    not fit the pool either: a smaller one would be admitted when its
  //    deadline comes near (SchedulerCore fair admission makes it due and it
  //    goes ahead of the waiting request), and be answered 200.
  const httplib::Headers wait_300{{"X-Request-Deadline-Ms", "300"}};
  uint64_t timeouts = 0;
  for (const bool stream : {false, true}) {
    auto c = client();
    const auto t0 = std::chrono::steady_clock::now();
    auto r = c.Post("/v1/chat/completions", wait_300, chat_body(stream, 1000), "application/json");
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count();
    ASSERT_TRUE(r != nullptr) << "stream=" << stream;
    EXPECT_EQ(r->status, 503) << "stream=" << stream << ": " << r->body;
    EXPECT_GE(ms, 300) << "answered before the deadline";
    EXPECT_LT(ms, 3000) << "the deadline did not end the wait";
    EXPECT_GE(std::atoi(r->get_header_value("Retry-After").c_str()), 1) << r->body;
    const auto j = nlohmann::json::parse(r->body);
    EXPECT_EQ(j["error"]["code"], "queue_timeout") << r->body;
    EXPECT_EQ(j["error"]["type"], "service_unavailable");
    EXPECT_EQ(j["error"]["deadline_ms"], 300);
    EXPECT_GE(j["error"]["waited_ms"].get<int>(), 300);
    EXPECT_EQ(j["error"]["requests_ahead"], 1) << "the one request that waits with no deadline";
    EXPECT_NE(j["error"]["message"].get<std::string>().find("1 requests were ahead"),
              std::string::npos) << r->body;
    EXPECT_EQ(counter(TerminalSlot::kFailedTimeout), ++timeouts);
    EXPECT_EQ(loop_->num_waiting(), 1) << "the timed-out request left the scheduler's queue";
  }

  // A value that is not a positive integer is the client's error.
  {
    auto c = client();
    auto r = c.Post("/v1/chat/completions", httplib::Headers{{"X-Request-Deadline-Ms", "soon"}},
                    chat_body(false, 8), "application/json");
    ASSERT_TRUE(r != nullptr);
    EXPECT_EQ(r->status, 400) << r->body;
  }

  // 2. The queue cannot meet the deadline: refused at once, never queued. One
  //    request waits, and the admissions above measured the time per admission
  //    (each waited for a 30 ms step), so the predicted wait is far over 1 ms.
  {
    auto c = client();
    auto r = c.Post("/v1/chat/completions", httplib::Headers{{"X-Request-Deadline-Ms", "1"}},
                    chat_body(false, 8), "application/json");
    ASSERT_TRUE(r != nullptr);
    EXPECT_EQ(r->status, 503) << r->body;
    const auto j = nlohmann::json::parse(r->body);
    EXPECT_EQ(j["error"]["code"], "queue_full") << r->body;
    EXPECT_EQ(j["error"]["requests_ahead"], 1);
    const int retry_ms = j["error"]["retry_after_ms"].get<int>();
    EXPECT_GT(retry_ms, 1) << "the predicted wait, which exceeds the 1 ms deadline";
    EXPECT_EQ(std::atoi(r->get_header_value("Retry-After").c_str()), (retry_ms + 999) / 1000)
        << "Retry-After is the predicted wait in whole seconds";
    EXPECT_EQ(counter(TerminalSlot::kFailedQueueFull), 1u);
    EXPECT_EQ(counter(TerminalSlot::kFailedTimeout), timeouts) << "refused, not timed out";
    EXPECT_EQ(loop_->num_waiting(), 1);
  }
  EXPECT_EQ(total_terminals(), timeouts + 2) << "no request without a deadline was touched";
  for (const int fd : fds) {
    struct linger lg {1, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
    ::close(fd);
  }
}

// The set of requests that wait without ever having been placed has a
// ceiling, the queue cap. A flood of requests with no deadline is answered 503
// with Retry-After once the cap is reached, the waiting count never passes the
// cap, and when the queue drains a new request is accepted. Before, such a
// flood was never refused and each request held its tokens and an HTTP worker.
TEST_F(HttpMetricsTest, AFloodWithNoDeadlineIsRefused503AtTheQueueCap) {
  fwd_.finish_after = 1000;
  fwd_.step_delay_ms.store(30); // 1000 tokens: ~30 s per request, longer than the test
  start_server();
  // The fixture: max_num_seqs 8, and 256 blocks / 256 blocks per sequence = 1
  // session, so the cap is max(8, 1).
  const int64_t cap = loop_->queue_cap();
  ASSERT_EQ(cap, 8);

  const auto open_request = [this]() {
    const std::string body = chat_body(false, 1000);
    const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                            "Content-Type: application/json\r\nContent-Length: " +
                            std::to_string(body.size()) + "\r\n\r\n" + body;
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port_));
    addr.sin_addr.s_addr = ::inet_addr("127.0.0.1");
    if (fd < 0 || ::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 ||
        ::send(fd, req.data(), req.size(), 0) != static_cast<ssize_t>(req.size()))
      return -1;
    return fd;
  };
  const auto settled = [this](int want_total) {
    for (int i = 0; i < 300; ++i) {
      if (loop_->num_running() + loop_->num_waiting() == want_total)
        return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
  };

  // Long requests with no deadline, one at a time, until the waiting set is at
  // the cap. Every one of them is accepted.
  std::vector<int> fds;
  for (int i = 0; i < 64 && loop_->num_never_placed() < cap; ++i) {
    fds.push_back(open_request());
    ASSERT_GE(fds.back(), 0);
    ASSERT_TRUE(settled(i + 1)) << "request " << i << " never reached the engine";
    ASSERT_LE(loop_->num_never_placed(), cap);
  }
  ASSERT_EQ(loop_->num_never_placed(), cap) << "the flood never filled the queue";
  ASSERT_EQ(loop_->num_waiting(), cap);
  const int held = loop_->num_running() + loop_->num_waiting();
  EXPECT_EQ(total_terminals(), 0u) << "no request below the cap was refused";

  // The flood goes on: each further request is refused at once and not queued.
  // The last one states a long deadline; the cap applies to it too.
  uint64_t refused = 0;
  for (const char *deadline : {"", "", "", "600000"}) {
    auto c = client();
    httplib::Headers h;
    if (*deadline)
      h.emplace("X-Request-Deadline-Ms", deadline);
    const bool stream = refused == 1;
    auto r = c.Post("/v1/chat/completions", h, chat_body(stream, 8), "application/json");
    ASSERT_TRUE(r != nullptr);
    EXPECT_EQ(r->status, 503) << r->body;
    const auto j = nlohmann::json::parse(r->body);
    EXPECT_EQ(j["error"]["code"], "queue_full") << r->body;
    EXPECT_EQ(j["error"]["type"], "service_unavailable");
    EXPECT_EQ(j["error"]["queue_cap"], cap);
    EXPECT_EQ(j["error"]["requests_ahead"], cap);
    EXPECT_EQ(j["error"]["deadline_ms"], *deadline ? 600000 : 0);
    EXPECT_NE(j["error"]["message"].get<std::string>().find("the queue holds at most 8"),
              std::string::npos) << r->body;
    // The admissions above measured the time per admission, so Retry-After is
    // the predicted wait in whole seconds, at least 1.
    const int retry_ms = j["error"]["retry_after_ms"].get<int>();
    EXPECT_GE(retry_ms, 1);
    ASSERT_TRUE(r->has_header("Retry-After"));
    EXPECT_EQ(std::atoi(r->get_header_value("Retry-After").c_str()), (retry_ms + 999) / 1000);
    EXPECT_GE(std::atoi(r->get_header_value("Retry-After").c_str()), 1);
    EXPECT_EQ(counter(TerminalSlot::kFailedQueueFull), ++refused);
    EXPECT_EQ(loop_->num_never_placed(), cap) << "a refused request was counted as waiting";
    EXPECT_EQ(loop_->num_running() + loop_->num_waiting(), held) << "a refused request was queued";
  }
  EXPECT_EQ(total_terminals(), refused);

  // Drain: every flood client hangs up, so its request is cancelled.
  for (const int fd : fds) {
    struct linger lg {1, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
    ::close(fd);
  }
  for (int i = 0; i < 1000 && (loop_->num_never_placed() != 0 || !settled(0)); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  ASSERT_EQ(loop_->num_never_placed(), 0) << "the queue did not drain";
  ASSERT_EQ(loop_->num_running() + loop_->num_waiting(), 0);

  // With room in the queue a request with no deadline is accepted and served.
  {
    auto c = client();
    auto r = c.Post("/v1/chat/completions", chat_body(false, 2), "application/json");
    ASSERT_TRUE(r != nullptr);
    EXPECT_EQ(r->status, 200) << r->body;
    EXPECT_EQ(counter(TerminalSlot::kFailedQueueFull), refused) << "no refusal after the drain";
  }
}

// PR4 step 7: a submit refused at the queue cap adds 1 to tnd_request_failures_total{error_code="503"} and
// 1 to tnd_stats_requests_total{outcome="failed"}. Before step 7 the refusal skipped WindowStats, so
// the second counter missed load shedding. One running row (max_num_seqs 1) and a cap of 1 keep the
// setup to two held requests.
TEST_F(HttpMetricsTest, AQueueFullRefusalCountsAsFailedInBothFamilies) {
  StubForward fwd2;
  fwd2.finish_after = 1000;
  fwd2.step_delay_ms.store(30);
  ServeConfig cfg;
  cfg.num_blocks = 256;
  cfg.block_size = 16;
  cfg.max_num_seqs = 1;
  cfg.max_num_tokens = 4096;
  ServeLoop loop2(cfg, std::ref(fwd2),
                  [](const std::vector<int32_t>& ids) { return std::string(ids.size(), 'x'); },
                  page_.get());
  loop2.start();
  HttpServer server2(loop2, *tmpl_, *tok_, "test-model", "127.0.0.1", 0, page_.get(),
                     ServerSamplingParams{});
  const int port2 = server2.prepare_and_bind();
  ASSERT_GT(port2, 0);
  std::thread t2([&] { server2.listen_after_bind(); });
  const int64_t cap = loop2.queue_cap();
  ASSERT_EQ(cap, 1);

  const auto open_request = [port2]() {
    const std::string body = chat_body(false, 1000);
    const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                            "Content-Type: application/json\r\nContent-Length: " +
                            std::to_string(body.size()) + "\r\n\r\n" + body;
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port2));
    addr.sin_addr.s_addr = ::inet_addr("127.0.0.1");
    if (fd < 0 || ::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 ||
        ::send(fd, req.data(), req.size(), 0) != static_cast<ssize_t>(req.size()))
      return -1;
    return fd;
  };
  const auto settled = [&loop2](int want_total) {
    for (int i = 0; i < 300; ++i) {
      if (loop2.num_running() + loop2.num_waiting() == want_total)
        return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
  };
  std::vector<int> fds;
  for (int i = 0; i < 8 && loop2.num_never_placed() < cap; ++i) {
    fds.push_back(open_request());
    ASSERT_GE(fds.back(), 0);
    ASSERT_TRUE(settled(i + 1)) << "request " << i << " never reached the engine";
  }
  ASSERT_EQ(loop2.num_never_placed(), cap);

  httplib::Client c2("127.0.0.1", port2);
  c2.set_read_timeout(10, 0);
  const uint64_t failed_before = loop2.window_stats().snapshot().requests_failed;
  // The waiting request holds its prompt plus 1,000 tokens of the 256 blocks;
  // this one asks for 3,500 more (prompt + 3,500 is ~251 blocks), so the pool
  // cannot take both. A short request would fit and wait (ServeLoop::submit
  // counts each request's blocks). It stays inside the 4,096-token
  // per-sequence capacity (256 x 16): a request past it is a 400 before the
  // queue is asked, so 4,000 tokens no longer reach this refusal.
  auto r = c2.Post("/v1/chat/completions", chat_body(false, 3500), "application/json");
  ASSERT_TRUE(r != nullptr);
  ASSERT_EQ(r->status, 503) << r->body;
  EXPECT_EQ(loop2.window_stats().snapshot().requests_failed, failed_before + 1);

  auto m = c2.Get("/metrics");
  ASSERT_TRUE(m != nullptr);
  ASSERT_EQ(m->status, 200);
  EXPECT_NE(m->body.find("tnd_request_failures_total{error_code=\"503\",model_name=\"test-model\"} 1\n"),
            std::string::npos) << m->body;
  EXPECT_NE(m->body.find("tnd_stats_requests_total{model_name=\"test-model\",outcome=\"failed\"} " +
                         std::to_string(failed_before + 1) + "\n"),
            std::string::npos) << m->body;
  EXPECT_EQ(failed_before, 0u);

  for (const int fd : fds) {
    struct linger lg {1, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
    ::close(fd);
  }
  for (int i = 0; i < 1000 && (loop2.num_never_placed() != 0 || !settled(0)); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  server2.stop();
  t2.join();
  loop2.stop();
}

// PR4 step 9, decisions 26 and 31: vllm:prompt_tokens_total counts each request's whole prompt once,
// when it streams its first token, and vllm:generation_tokens_total every token streamed, a request
// that is later cancelled included. The tnd_ token
// counters count successful requests only, so the cancelled request is absent from them.
TEST_F(HttpMetricsTest, ACancelledRequestsTokensAreInTheVllmCountersOnly) {
  fwd_.finish_after = 1000;
  loop_->open_for_test();
  auto sink = std::make_shared<CollectingSink>();
  ServerSamplingParams sp;
  sp.max_new_tokens = 100;
  const uint64_t id = loop_->submit({1, 2, 3, 4, 5}, sp, sink).id;
  ASSERT_NE(id, 0u);
  for (int i = 0; i < 3; ++i)
    loop_->run_iteration_for_test();
  loop_->request_abort(id);
  loop_->run_until_drained_for_test(/*max_steps=*/20);
  ASSERT_TRUE(sink->done);
  ASSERT_GT(sink->completion_tokens, 0u);

  const LoopCounters c = loop_->loop_counters();
  EXPECT_EQ(c.prompt_tokens, 5u) << "the five prompt tokens, computed once";
  EXPECT_EQ(c.generation_tokens, sink->completion_tokens);
  const WindowSnapshot w = loop_->window_stats().snapshot();
  EXPECT_EQ(w.input_tokens, 0u) << "tnd_input_tokens_total counts successful requests only";
  EXPECT_EQ(w.output_tokens, 0u);
  EXPECT_EQ(w.requests_failed, 1u);

  const std::string body = render_vllm_tokens_prometheus(c, "test-model");
  EXPECT_NE(body.find("vllm:prompt_tokens_total{engine=\"0\",model_name=\"test-model\"} 5\n"),
            std::string::npos) << body;
  EXPECT_NE(render_window_prometheus(w, "test-model")
                .find("tnd_input_tokens_total{model_name=\"test-model\"} 0\n"),
            std::string::npos);

  // vLLM's population (decision 31): each request's whole prompt once, prefix-cache hits included.
  // Two 40-token requests with one prompt: the second is served from the cache and still adds 40.
  std::vector<int32_t> prompt(40);
  for (int32_t i = 0; i < 40; ++i) prompt[i] = 7 + i;
  sp.max_new_tokens = 3;
  auto first = std::make_shared<CollectingSink>();
  loop_->submit(prompt, sp, first);
  loop_->run_until_drained_for_test(/*max_steps=*/20);
  auto second = std::make_shared<CollectingSink>();
  loop_->submit(prompt, sp, second);
  loop_->run_until_drained_for_test(/*max_steps=*/20);
  ASSERT_TRUE(first->done && second->done);
  ASSERT_GT(second->cached_tokens, 0) << "the second request must be served from the prefix cache";
  const LoopCounters c2 = loop_->loop_counters();
  EXPECT_EQ(c2.prompt_tokens, 5u + 40u + 40u);
  EXPECT_EQ(c2.generation_tokens,
            sink->completion_tokens + first->completion_tokens + second->completion_tokens);
}

// The cap's derivation: the sessions the KV pool and the host tier hold at the
// session length in use, not below max_num_seqs, and recomputed when the pool grows.
TEST_F(HttpMetricsTest, TheQueueCapIsTheSessionsTheKvPoolHolds) {
  EXPECT_EQ(queue_cap_sessions(8, 256, 0, 256), 8) << "1 session; max_num_seqs is the floor";
  EXPECT_EQ(queue_cap_sessions(8, 4096, 0, 256), 16) << "16 sessions";
  EXPECT_EQ(queue_cap_sessions(64, 150272, 0, 256), 587);
  EXPECT_EQ(queue_cap_sessions(8, 4096, 0, 0), 8) << "no per-sequence cap: the floor";
  // The host tier's slots count as the pool's blocks do.
  EXPECT_EQ(queue_cap_sessions(64, 3328, 62208, 256), 256) << "13 GPU sessions + 243 host";
  EXPECT_EQ(queue_cap_sessions(8, 4096, 4096 + 255, 256), 32) << "whole sessions of the sum";
  EXPECT_EQ(loop_->queue_cap(), 8);
  ASSERT_TRUE(loop_->grow_kv_blocks(4096));
  EXPECT_EQ(loop_->num_total_blocks(), 4096);
  EXPECT_EQ(loop_->queue_cap(), 16) << "the cap follows the pool";
}

// The session length in the cap. Counting every session at max_blocks_per_seq refused
// sessions that fit: (2x B300, 512 sessions of ~205,000 tokens, 256 a
// rank) had 175,336 GPU blocks, 552,105 host slots, 128 rows and 8,192 blocks per sequence.
// Its cap was 128 and 130,251 of its 132,216 requests got a 503.
TEST_F(HttpMetricsTest, TheQueueCapCountsSessionsAtTheirRealLength) {
  const int64_t gpu = 175336, host = 552105;
  EXPECT_EQ(queue_cap_sessions(128, gpu, host, 8192), 128) << "the old rule: 88 sessions, so the floor";
  const int64_t start = queue_session_blocks(128, gpu, 8192, /*observed_blocks=*/0);
  EXPECT_EQ(start, 1369) << "the GPU pool's share per row";
  EXPECT_EQ(queue_cap_sessions(128, gpu, host, start), 531);
  const int64_t seen = queue_session_blocks(128, gpu, 8192, /*observed_blocks=*/1602);
  EXPECT_EQ(queue_cap_sessions(128, gpu, host, seen), 454) << "205,000-token conversations";
  EXPECT_EQ(queue_session_blocks(8, 256, 16, 400), 16) << "never longer than one sequence may be";
  EXPECT_EQ(queue_session_blocks(8, 4, 0, 0), 1);
  // The HTTP pool: each running and waiting request holds a worker and the control endpoints
  // keep 8. 128 + 531 + 8 = 667 is the pool serve.py asks for on that node.
  EXPECT_EQ(queue_cap_within_http(531, 128, 667, 128), 531);
  EXPECT_EQ(queue_cap_within_http(531, 128, 264, 128), 128) << "264 workers hold 128 waiting requests";
  EXPECT_EQ(queue_cap_within_http(5000, 587, 300, 64), 587) << "never below the old rule";

  // The loop follows the conversations it serves: 256 blocks, 8 rows, 256 blocks per sequence.
  ASSERT_EQ(loop_->queue_cap(), 8);
  fwd_.finish_after = 1000;
  loop_->open_for_test();
  ServerSamplingParams sp;
  sp.max_new_tokens = 100;  // more than the 64 steps between two reads of the mean length
  std::vector<int32_t> prompt;
  for (int turn = 0; turn < 2; ++turn) {
    for (int32_t i = 0; i < 40; ++i) prompt.push_back(7 + static_cast<int32_t>(prompt.size()));
    auto sink = std::make_shared<CollectingSink>();
    ASSERT_TRUE(loop_->submit(prompt, sp, sink).accepted);
    loop_->run_until_drained_for_test(/*max_steps=*/300);
    ASSERT_TRUE(sink->done);
    if (turn == 0) {
      EXPECT_EQ(loop_->queue_cap(), 8) << "no conversation came back yet";
    }
  }
  EXPECT_EQ(loop_->queue_cap(), 51) << "one conversation came back with 80 tokens, 5 blocks: 256 / 5";

  // Combined with step 5a (per-request block check): requests without max_tokens
  // (counted at max_blocks_per_seq = 256 blocks each) still wait up to the raised
  // queue_cap (51), even though their nominal blocks pass the 256-block pool on
  // the 2nd request; the 52nd unbounded request is refused with the block counts.
  ServerSamplingParams unbounded;
  unbounded.max_new_tokens = 0;
  std::vector<std::shared_ptr<CollectingSink>> queued;
  for (int i = 0; i < 51; ++i) {
    auto s = std::make_shared<CollectingSink>();
    ASSERT_TRUE(loop_->submit({1, 2, 3}, unbounded, s).accepted)
        << "unbounded request " << i << " below observed queue_cap(51) was refused";
    queued.push_back(s);
  }
  auto refused_s = std::make_shared<CollectingSink>();
  const SubmitResult over = loop_->submit({1, 2, 3}, unbounded, refused_s);
  ASSERT_TRUE(over.refused) << "52nd unbounded request passes both queue_cap(51) and held_blocks(256)";
  EXPECT_EQ(over.refusal.queue_cap, 51u);
  EXPECT_EQ(over.refusal.blocks_held, 256u);
  EXPECT_EQ(over.refusal.blocks_needed, 256u);
}

// What one waiting request counts for in the pool check: its prompt and
// max_tokens in blocks, at most the per-sequence cap.
TEST_F(HttpMetricsTest, AWaitingRequestCountsItsOwnBlocks) {
  EXPECT_EQ(queue_blocks_for(512, 128, 16, 256), 40) << "640 tokens";
  EXPECT_EQ(queue_blocks_for(1, 1, 16, 256), 1);
  EXPECT_EQ(queue_blocks_for(0, 0, 16, 256), 256) << "no max_tokens: the per-sequence cap";
  EXPECT_EQ(queue_blocks_for(100000, 100, 16, 256), 256) << "never more than the cap";
  EXPECT_EQ(queue_blocks_for(17, 0, 16, 0), 2) << "no per-sequence cap: the prompt alone";
}

// --- checkpoint sampling defaults reach the engine --------------------------
// The parser tests in test_server_schema.cpp call from_json directly, so every
// one of them still passes if HttpServer stores the wrong defaults or an
// endpoint keeps calling the one-argument overload. These go through the real
// server: bind, POST, and read the cohort the driver actually ran.

TEST_F(HttpMetricsTest, ChatServesTheCheckpointDefaultWhenTheBodyOmitsIt) {
  ServerSamplingParams d;
  d.temperature = 0.6f;
  start_server(/*open_acceptance=*/true, d);

  auto c = client();
  auto r = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 200);

  std::lock_guard<std::mutex> lk(fwd_.mu);
  ASSERT_FALSE(fwd_.cohorts.empty());
  EXPECT_FLOAT_EQ(fwd_.cohorts.front().temperature, 0.6f);
}

TEST_F(HttpMetricsTest, ChatExplicitTemperatureBeatsTheCheckpointDefault) {
  ServerSamplingParams d;
  d.temperature = 0.6f;
  start_server(/*open_acceptance=*/true, d);

  auto c = client();
  auto r = c.Post("/v1/chat/completions",
                  "{\"model\":\"m\",\"messages\":[{\"role\":\"user\","
                  "\"content\":\"hi\"}],\"max_tokens\":4,\"stream\":false,"
                  "\"temperature\":1.0}",
                  "application/json");
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 200);

  std::lock_guard<std::mutex> lk(fwd_.mu);
  ASSERT_FALSE(fwd_.cohorts.empty());
  EXPECT_FLOAT_EQ(fwd_.cohorts.front().temperature, 1.0f);
}

TEST_F(HttpMetricsTest, CompletionsServesTheCheckpointDefaultWhenOmitted) {
  ServerSamplingParams d;
  d.temperature = 0.6f;
  start_server(/*open_acceptance=*/true, d);

  auto c = client();
  auto r = c.Post("/v1/completions", completion_body(false), "application/json");
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 200);

  std::lock_guard<std::mutex> lk(fwd_.mu);
  ASSERT_FALSE(fwd_.cohorts.empty());
  EXPECT_FLOAT_EQ(fwd_.cohorts.front().temperature, 0.6f);
}

TEST_F(HttpMetricsTest, CompletionsExplicitTemperatureBeatsTheDefault) {
  ServerSamplingParams d;
  d.temperature = 0.6f;
  start_server(/*open_acceptance=*/true, d);

  auto c = client();
  auto r = c.Post("/v1/completions",
                  "{\"model\":\"m\",\"prompt\":\"hi\",\"max_tokens\":4,"
                  "\"stream\":false,\"temperature\":1.0}",
                  "application/json");
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 200);

  std::lock_guard<std::mutex> lk(fwd_.mu);
  ASSERT_FALSE(fwd_.cohorts.empty());
  EXPECT_FLOAT_EQ(fwd_.cohorts.front().temperature, 1.0f);
}

TEST_F(HttpMetricsTest, NoDefaultsGivenMeansTodaysProtocolConstants) {
  start_server();
  auto c = client();
  auto r = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 200);

  std::lock_guard<std::mutex> lk(fwd_.mu);
  ASSERT_FALSE(fwd_.cohorts.empty());
  const auto& sp = fwd_.cohorts.front();
  EXPECT_FLOAT_EQ(sp.temperature, 1.0f);
  EXPECT_FLOAT_EQ(sp.top_p, 1.0f);
  EXPECT_EQ(sp.top_k, -1);
  EXPECT_FLOAT_EQ(sp.min_p, 0.0f);
  EXPECT_FLOAT_EQ(sp.repetition_penalty, 1.0f);
}

TEST_F(HttpMetricsTest, RoutesAreRegisteredOnlyOnceAcrossRepeatedBinds) {
  start_server();
  // A second prepare_and_bind() must be a no-op returning the same port, not a
  // duplicate route registration.
  EXPECT_EQ(server_->prepare_and_bind(), port_);
  EXPECT_EQ(server_->bound_port(), port_);
  auto c = client();
  auto r = c.Get("/health");
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 200);
}

// --- Drain before a stop --------

namespace {
// Sends a streaming chat request on a raw socket and returns once the first
// response bytes arrived, so the caller acts mid-stream. `head` gets them.
int open_stream(int port, const std::string& body, std::string& head) {
  const std::string req =
      "POST /v1/chat/completions HTTP/1.1\r\n"
      "Host: 127.0.0.1\r\n"
      "Content-Type: application/json\r\n"
      "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  addr.sin_addr.s_addr = ::inet_addr("127.0.0.1");
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
      ::send(fd, req.data(), req.size(), 0) != static_cast<ssize_t>(req.size())) {
    ::close(fd);
    return -1;
  }
  char buf[4096];
  const ssize_t got = ::recv(fd, buf, sizeof(buf), 0);
  if (got <= 0) {
    ::close(fd);
    return -1;
  }
  head.assign(buf, static_cast<size_t>(got));
  return fd;
}

// Reads until the chunked body's terminating chunk, the peer closing, or the
// deadline. Appends to `text`.
void read_stream_to_end(int fd, std::string& text, int timeout_ms) {
  const auto t0 = std::chrono::steady_clock::now();
  char buf[4096];
  while (text.find("\r\n0\r\n\r\n") == std::string::npos) {
    const int left = timeout_ms - static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count());
    if (left <= 0) break;
    pollfd p{fd, POLLIN, 0};
    if (::poll(&p, 1, left) <= 0) break;
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    text.append(buf, static_cast<size_t>(n));
  }
}

size_t count_of(const std::string& text, const std::string& needle) {
  size_t n = 0;
  for (size_t at = text.find(needle); at != std::string::npos;
       at = text.find(needle, at + needle.size()))
    ++n;
  return n;
}
} // namespace

// The graceful-drain done-criterion, at the layer the signal reaches: a drain that
// begins mid-stream lets the stream finish. /health turns 503, a new request
// is refused with the closed loop's 503, the open stream gets every token, its
// final chunk and [DONE], and the wait returns before the cap.
TEST_F(HttpMetricsTest, ADrainFinishesTheOpenStreamAndRefusesNewRequests) {
  const int kTokens = 12;
  fwd_.finish_after = kTokens;
  fwd_.step_delay_ms.store(50);  // 12 tokens = 0.6 s: the drain lands mid-stream
  start_server();
  {
    auto c = client();
    auto h = c.Get("/health");
    ASSERT_TRUE(h != nullptr);
    EXPECT_EQ(h->status, 200);
  }

  std::string text;
  const int fd = open_stream(port_, chat_body(true, 64), text);
  ASSERT_GE(fd, 0);
  EXPECT_EQ(server_->in_flight(), 1);
  ASSERT_EQ(text.find("[DONE]"), std::string::npos) << "the stream ended before the drain began";

  ASSERT_TRUE(server_->begin_drain());

  auto c = client();
  auto h = c.Get("/health");
  ASSERT_TRUE(h != nullptr);
  EXPECT_EQ(h->status, 503);
  EXPECT_NE(h->body.find("\"draining\""), std::string::npos) << h->body;

  auto refused = c.Post("/v1/chat/completions", chat_body(true), "application/json");
  ASSERT_TRUE(refused != nullptr);
  EXPECT_EQ(refused->status, 503);
  EXPECT_NE(refused->body.find("engine unavailable"), std::string::npos) << refused->body;
  EXPECT_EQ(counter(TerminalSlot::kFailedEngineUnavailable), 1u);

  // The waiter is what Server.drain() runs; the cap is the derived one.
  const auto cap = std::chrono::milliseconds(tnd::stop::kDrainGraceCapMs);
  bool drained = false;
  std::chrono::steady_clock::duration waited{};
  std::thread waiter([&] {
    const auto t0 = std::chrono::steady_clock::now();
    drained = server_->wait_drained(cap);
    waited = std::chrono::steady_clock::now() - t0;
  });
  read_stream_to_end(fd, text, 8000);
  waiter.join();
  ::close(fd);

  EXPECT_TRUE(drained);
  EXPECT_LT(waited, cap);
  EXPECT_EQ(server_->in_flight(), 0);
  // One 'x' per token (the fixture's decode), then the final chunk and [DONE].
  EXPECT_EQ(count_of(text, "\"content\":\"x\""), static_cast<size_t>(kTokens)) << text;
  EXPECT_NE(text.find("\"finish_reason\":\"stop\""), std::string::npos) << text;
  EXPECT_NE(text.find("data: [DONE]"), std::string::npos) << text;
  EXPECT_NE(text.find("\r\n0\r\n\r\n"), std::string::npos) << "the chunked body was cut";
  EXPECT_EQ(counter(TerminalSlot::kSuccessStop), 1u);
  EXPECT_EQ(counter(TerminalSlot::kFailedCancelled), 0u);
  EXPECT_EQ(total_terminals(), 2u);
}

// A stream that outlives the cap is not waited for: the wait reports it, and
// the unchanged stop path aborts the request with its existing terminal.
TEST_F(HttpMetricsTest, AStreamThatOutlivesTheDrainCapIsAbortedByStop) {
  fwd_.finish_after = 1000;
  fwd_.step_delay_ms.store(200);  // 100 tokens = 20 s against a 50 ms cap
  start_server();

  std::string text;
  const int fd = open_stream(port_, chat_body(true, 100), text);
  ASSERT_GE(fd, 0);
  ASSERT_TRUE(server_->begin_drain());
  EXPECT_FALSE(server_->wait_drained(std::chrono::milliseconds(50)));
  EXPECT_EQ(server_->in_flight(), 1);
  EXPECT_EQ(total_terminals(), 0u);

  // Today's stop: HTTP first, then the loop, which aborts what is in flight.
  server_->stop();
  loop_->stop();
  read_stream_to_end(fd, text, 5000);
  ::close(fd);

  // abort_all_inflight's terminal, the one a stop gave before this change.
  EXPECT_EQ(counter(TerminalSlot::kFailedEngineUnavailable), 1u);
  EXPECT_EQ(counter(TerminalSlot::kSuccessStop), 0u);
  EXPECT_EQ(counter(TerminalSlot::kSuccessLength), 0u);
  EXPECT_EQ(total_terminals(), 1u);
  // The handler unwound: nothing is left in flight for a later wait.
  EXPECT_TRUE(server_->wait_drained(std::chrono::milliseconds(5000)));
}

// Before the loop accepts there is no drain: nothing changes and /health keeps
// answering 200. The EP convoy case is pinned on the loop itself:
// DrainConvoy.ARankUnderTheConvoyDoesNotDrainAndStillAccepts
// (tests/test_server_loop_stub.cpp).
TEST_F(HttpMetricsTest, ADrainOnALoopThatIsNotAcceptingChangesNothing) {
  start_server(/*open_acceptance=*/false);
  EXPECT_FALSE(server_->begin_drain());
  auto c = client();
  auto h = c.Get("/health");
  ASSERT_TRUE(h != nullptr);
  EXPECT_EQ(h->status, 200);
}

// Sleep and wake on vLLM's
// routes, with fake memory hooks: the state machine awake -> sleeping -> awake,
// the 503 with Retry-After while asleep, /is_sleeping and /health, and the
// no-op answers for a second sleep and a wake while awake.
TEST_F(HttpMetricsTest, SleepRefusesRequestsUntilWakeAndRunsTheMemoryHooksOnce) {
  start_server();
  auto c = client();
  {
    // No memory hooks yet: the route exists and says why it cannot sleep.
    auto r = c.Post("/sleep", "", "application/json");
    ASSERT_TRUE(r != nullptr);
    EXPECT_EQ(r->status, 501) << r->body;
  }
  std::vector<std::string> calls;
  int in_flight_at_release = -1;
  size_t steps_at_release = 0;
  std::string is_sleeping_mid_sleep;
  server_->set_sleep_hooks(
      [&](int level) {
        in_flight_at_release = server_->in_flight();
        // /is_sleeping while quiesced (not yet asleep): false, as vLLM means it.
        auto mid = client().Get("/is_sleeping");
        if (mid != nullptr)
          is_sleeping_mid_sleep = mid->body;
        std::lock_guard<std::mutex> lk(fwd_.mu);
        steps_at_release = fwd_.cohorts.size();
        calls.push_back("release" + std::to_string(level));
        return std::string();
      },
      [&](int level) {
        calls.push_back("restore" + std::to_string(level));
        return std::string();
      });

  auto ok = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(ok != nullptr);
  ASSERT_EQ(ok->status, 200);
  auto is = c.Get("/is_sleeping");
  ASSERT_TRUE(is != nullptr);
  EXPECT_EQ(nlohmann::json::parse(is->body)["is_sleeping"], false);

  auto bad = c.Post("/sleep?level=3", "", "application/json");
  ASSERT_TRUE(bad != nullptr);
  EXPECT_EQ(bad->status, 400);
  EXPECT_TRUE(calls.empty());

  auto s = c.Post("/sleep?level=2", "", "application/json");
  ASSERT_TRUE(s != nullptr);
  ASSERT_EQ(s->status, 200) << s->body;
  EXPECT_EQ(nlohmann::json::parse(s->body)["status"], "sleeping");
  EXPECT_EQ(in_flight_at_release, 0);
  EXPECT_EQ(server_->sleep_control().state(), SleepState::kSleeping);
  ASSERT_FALSE(is_sleeping_mid_sleep.empty());
  EXPECT_EQ(nlohmann::json::parse(is_sleeping_mid_sleep)["is_sleeping"], false)
      << is_sleeping_mid_sleep;
  EXPECT_EQ(nlohmann::json::parse(is_sleeping_mid_sleep)["state"], "quiesced");

  is = c.Get("/is_sleeping");
  ASSERT_TRUE(is != nullptr);
  EXPECT_EQ(nlohmann::json::parse(is->body)["is_sleeping"], true);
  EXPECT_EQ(nlohmann::json::parse(is->body)["level"], 2);
  auto h = c.Get("/health");
  ASSERT_TRUE(h != nullptr);
  EXPECT_EQ(h->status, 503);
  EXPECT_NE(h->body.find("\"sleeping\""), std::string::npos) << h->body;

  for (bool stream : {false, true}) {
    auto refused = c.Post("/v1/chat/completions", chat_body(stream), "application/json");
    ASSERT_TRUE(refused != nullptr);
    EXPECT_EQ(refused->status, 503);
    EXPECT_EQ(refused->get_header_value("Retry-After"), "1");
    EXPECT_NE(refused->body.find("engine_sleeping"), std::string::npos) << refused->body;
  }
  {
    std::lock_guard<std::mutex> lk(fwd_.mu);
    EXPECT_EQ(fwd_.cohorts.size(), steps_at_release) << "a step ran while asleep";
  }

  auto again = c.Post("/sleep", "", "application/json");
  ASSERT_TRUE(again != nullptr);
  EXPECT_EQ(again->status, 200);
  EXPECT_EQ(nlohmann::json::parse(again->body)["status"], "already_sleeping");

  auto w = c.Post("/wake_up?tags=weights", "", "application/json");
  ASSERT_TRUE(w != nullptr);
  ASSERT_EQ(w->status, 200) << w->body;
  EXPECT_EQ(nlohmann::json::parse(w->body)["status"], "awake");
  auto w2 = c.Post("/wake_up", "", "application/json");
  ASSERT_TRUE(w2 != nullptr);
  EXPECT_EQ(nlohmann::json::parse(w2->body)["status"], "already_awake");
  EXPECT_EQ(calls, (std::vector<std::string>{"release2", "restore2"}));

  h = c.Get("/health");
  ASSERT_TRUE(h != nullptr);
  EXPECT_EQ(h->status, 200);
  ok = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(ok != nullptr);
  EXPECT_EQ(ok->status, 200) << ok->body;
}

// The state machine alone, through the engine's version-0 lifecycle table: a
// rank that cannot quiet down stays awake (409 -> TND_E_DENIED), a failed
// release is undone, and quiesce / release_gpu_memory / restore walk
// awake -> quiesced -> sleeping (level 1) -> awake.
TEST(SleepControl, LifecycleTableWalksTheStatesAndUndoesAFailedRelease) {
  SleepControl sc;
  bool quiet = false, open = true;
  std::vector<std::string> calls;
  std::string release_error;
  sc.set_loop_hooks([&] { open = false; return true; },
                    [&](std::chrono::milliseconds) { return quiet; },
                    [&] { open = true; }, [&] { calls.push_back("drop_prefix"); });
  sc.set_memory_hooks(
      [&](int l) { calls.push_back("release" + std::to_string(l)); return release_error; },
      [&](int l) { calls.push_back("restore" + std::to_string(l)); return std::string(); });
  register_lifecycle(&sc, "m");
  const tnd_lifecycle_v0 *life = engine_lifecycle_v0();
  ASSERT_EQ(life->struct_size, sizeof(tnd_lifecycle_v0));
  ASSERT_EQ(life->version, TND_LIFECYCLE_VERSION);

  EXPECT_EQ(life->quiesce("m", 0), TND_E_DENIED);  // requests still open
  EXPECT_EQ(sc.state(), SleepState::kAwake);
  EXPECT_TRUE(open);
  EXPECT_EQ(life->quiesce("other-model", 0), TND_E_INVALID);

  quiet = true;
  release_error = "cuda said no";
  SleepResult r = sc.sleep(1, std::chrono::milliseconds(0));
  EXPECT_EQ(r.http_status, 500);
  EXPECT_EQ(sc.state(), SleepState::kAwake);
  EXPECT_TRUE(open);
  EXPECT_EQ(calls, (std::vector<std::string>{"drop_prefix", "release1", "restore1"}));

  calls.clear();
  release_error.clear();
  EXPECT_EQ(life->release_gpu_memory(nullptr), TND_E_DENIED);  // not quiesced
  EXPECT_EQ(life->quiesce(nullptr, 0), TND_OK);
  EXPECT_EQ(sc.state(), SleepState::kQuiesced);
  EXPECT_FALSE(open);
  EXPECT_EQ(life->release_gpu_memory("m"), TND_OK);
  EXPECT_EQ(sc.state(), SleepState::kSleeping);
  EXPECT_EQ(sc.level(), 1);
  EXPECT_EQ(life->restore(nullptr), TND_OK);
  EXPECT_EQ(sc.state(), SleepState::kAwake);
  EXPECT_TRUE(open);
  EXPECT_EQ(calls, (std::vector<std::string>{"drop_prefix", "release1", "restore1"}));

  unregister_lifecycle(&sc);
  // Nothing registered: TND_E_UNSUPPORTED for every call, whatever the model
  // argument (sleep_control.h); a model id is not checked against nothing.
  EXPECT_EQ(life->quiesce(nullptr, 0), TND_E_UNSUPPORTED);
  EXPECT_EQ(life->quiesce("m", 0), TND_E_UNSUPPORTED);
  EXPECT_EQ(life->release_gpu_memory("other-model"), TND_E_UNSUPPORTED);
  EXPECT_EQ(life->restore("m"), TND_E_UNSUPPORTED);
  EXPECT_EQ(sc.state(), SleepState::kAwake);
}

// A SIGTERM drain that lands before the wake: the wake restores memory but does
// not reopen the rank, and /health keeps answering 503 (draining).
TEST_F(HttpMetricsTest, AWakeAfterASigtermDrainLeavesTheRankClosed) {
  start_server();
  auto c = client();
  server_->set_sleep_hooks([](int) { return std::string(); }, [](int) { return std::string(); });
  auto s = c.Post("/sleep", "", "application/json");
  ASSERT_TRUE(s != nullptr);
  ASSERT_EQ(s->status, 200) << s->body;
  EXPECT_TRUE(server_->begin_drain());
  auto w = c.Post("/wake_up", "", "application/json");
  ASSERT_TRUE(w != nullptr);
  EXPECT_EQ(w->status, 200) << w->body;
  auto h = c.Get("/health");
  ASSERT_TRUE(h != nullptr);
  EXPECT_EQ(h->status, 503) << h->body;
  EXPECT_NE(h->body.find("draining"), std::string::npos) << h->body;
  auto refused = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(refused != nullptr);
  EXPECT_EQ(refused->status, 503) << refused->body;
}

// The race itself: SIGTERM lands inside the wake's reopen, after its "is a
// SIGTERM drain under way?" check and before the reopen. The test seam
// (set_reopen_window_hook_for_test) starts begin_drain on another thread at
// exactly that point. HttpServer::drain_mu_ makes begin_drain wait for the
// reopen, so it closes the rank after it; without the lock, begin_drain would
// close the rank first and the reopen would open a stopping rank. A missed
// race can only make this test pass when the bug is present (begin_drain
// slower than 200 ms), never fail when it is absent.
TEST_F(HttpMetricsTest, ASigtermInsideTheWakesReopenWindowLeavesTheRankClosed) {
  start_server();
  auto c = client();
  server_->set_sleep_hooks([](int) { return std::string(); }, [](int) { return std::string(); });
  auto s = c.Post("/sleep", "", "application/json");
  ASSERT_TRUE(s != nullptr);
  ASSERT_EQ(s->status, 200) << s->body;

  std::thread sigterm;
  std::atomic<bool> drain_done{false};
  bool drain_finished_inside_window = true;
  int window_runs = 0;
  server_->set_reopen_window_hook_for_test([&] {
    ++window_runs;
    sigterm = std::thread([&] {
      server_->begin_drain();
      drain_done.store(true, std::memory_order_release);
    });
    // Give begin_drain time to finish if nothing holds it back.
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
    while (!drain_done.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < until)
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    drain_finished_inside_window = drain_done.load(std::memory_order_acquire);
  });
  auto w = c.Post("/wake_up", "", "application/json");
  ASSERT_TRUE(w != nullptr);
  EXPECT_EQ(w->status, 200) << w->body;
  ASSERT_EQ(window_runs, 1);
  ASSERT_TRUE(sigterm.joinable());
  sigterm.join();
  EXPECT_FALSE(drain_finished_inside_window)
      << "begin_drain ran inside the reopen window: drain_mu_ does not cover it";
  auto h = c.Get("/health");
  ASSERT_TRUE(h != nullptr);
  EXPECT_EQ(h->status, 503) << h->body;
  EXPECT_NE(h->body.find("draining"), std::string::npos) << h->body;
  auto refused = c.Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(refused != nullptr);
  EXPECT_EQ(refused->status, 503) << refused->body;
}

// The sleep routes' peer rule (owner decision 2026-11-27): loopback only.
TEST(SleepPeer, LoopbackAddressesPassAndOthersNeedTheOptIn) {
  for (const char *p : {"127.0.0.1", "127.255.0.9", "::1", "0:0:0:0:0:0:0:1",
                        "::ffff:127.0.0.1", "::FFFF:127.1.2.3"})
    EXPECT_TRUE(is_loopback_peer(p)) << p;
  for (const char *p : {"10.0.0.1", "192.0.2.2", "128.0.0.1", "::ffff:10.0.0.1",
                        "::ffff:128.0.0.1", "::2", "fe80::1", "::127.0.0.1", "", "localhost"})
    EXPECT_FALSE(is_loopback_peer(p)) << p;
  EXPECT_EQ(sleep_peer_refusal("127.0.0.1", false), "");
  const std::string why = sleep_peer_refusal("10.0.0.1", false);
  EXPECT_NE(why.find("10.0.0.1"), std::string::npos) << why;
  EXPECT_NE(why.find("--sleep-remote"), std::string::npos) << why;
  EXPECT_EQ(sleep_peer_refusal("10.0.0.1", true), "");
  // A relayed request (#1090, #1076): a same-host proxy is a loopback peer, so a
  // proxy header refuses it unless the operator opted in.
  const std::string relayed = sleep_peer_refusal("127.0.0.1", false, "X-Forwarded-For");
  EXPECT_NE(relayed.find("X-Forwarded-For"), std::string::npos) << relayed;
  EXPECT_NE(relayed.find("--sleep-remote"), std::string::npos) << relayed;
  EXPECT_EQ(sleep_peer_refusal("127.0.0.1", true, "X-Forwarded-For"), "");
}

// Over a real loopback socket (#1090, #1076): a same-host proxy is a loopback
// peer, so a request that carries a proxy header (Forwarded, X-Forwarded-For,
// X-Real-IP) gets 403 on the three sleep routes; a plain loopback request gets
// 200. --sleep-remote (set_sleep_remote) allows both.
TEST_F(HttpMetricsTest, SleepRoutesRefuseRelayedLoopbackRequestsUnlessRemoteIsAllowed) {
  start_server();
  auto c = client();
  auto plain = c.Get("/is_sleeping");
  ASSERT_TRUE(plain != nullptr);
  EXPECT_EQ(plain->status, 200) << plain->body;
  for (const char *h : {"X-Forwarded-For", "x-forwarded-for", "Forwarded", "X-Real-IP"}) {
    const httplib::Headers hdr = {{h, "203.0.113.7"}};
    auto g = c.Get("/is_sleeping", hdr);
    ASSERT_TRUE(g != nullptr) << h;
    EXPECT_EQ(g->status, 403) << h << " " << g->body;
    EXPECT_NE(g->body.find("--sleep-remote"), std::string::npos) << g->body;
    for (const char *path : {"/sleep", "/wake_up"}) {
      auto f = c.Post(path, hdr, "", "application/json");
      ASSERT_TRUE(f != nullptr) << path;
      EXPECT_EQ(f->status, 403) << h << " " << path << " " << f->body;
    }
  }
  // Other routes do not look at the headers.
  auto h = c.Get("/health", httplib::Headers{{"X-Forwarded-For", "203.0.113.7"}});
  ASSERT_TRUE(h != nullptr);
  EXPECT_EQ(h->status, 200) << h->body;

  server_->set_sleep_remote(true);
  auto ok_plain = c.Get("/is_sleeping");
  ASSERT_TRUE(ok_plain != nullptr);
  EXPECT_EQ(ok_plain->status, 200) << ok_plain->body;
  auto ok_relayed = c.Get("/is_sleeping", httplib::Headers{{"X-Forwarded-For", "203.0.113.7"}});
  ASSERT_TRUE(ok_relayed != nullptr);
  EXPECT_EQ(ok_relayed->status, 200) << ok_relayed->body;
  auto past = c.Post("/sleep", httplib::Headers{{"X-Forwarded-For", "203.0.113.7"}}, "",
                     "application/json");
  ASSERT_TRUE(past != nullptr);
  EXPECT_EQ(past->status, 501) << past->body;  // no memory hooks: past the peer rule
}

namespace {
// A non-loopback IPv4 address of this host, or "" when it has none.
std::string first_non_loopback_ipv4() {
  ifaddrs *list = nullptr;
  if (getifaddrs(&list) != 0)
    return {};
  std::string out;
  for (ifaddrs *i = list; i != nullptr && out.empty(); i = i->ifa_next) {
    if (i->ifa_addr == nullptr || i->ifa_addr->sa_family != AF_INET ||
        (i->ifa_flags & IFF_LOOPBACK) || !(i->ifa_flags & IFF_UP))
      continue;
    char buf[INET_ADDRSTRLEN] = {0};
    const auto *sin = reinterpret_cast<const sockaddr_in *>(i->ifa_addr);
    if (inet_ntop(AF_INET, &sin->sin_addr, buf, sizeof(buf)) != nullptr &&
        (ntohl(sin->sin_addr.s_addr) >> 24) != 127u)
      out = buf;
  }
  freeifaddrs(list);
  return out;
}
} // namespace

// Over a real socket: a loopback client may use the sleep routes; a client
// whose address is not loopback gets 403 with the reason, until the operator
// opts in (set_sleep_remote, `tnd.serve --sleep-remote`).
TEST_F(HttpMetricsTest, SleepRoutesAnswerLoopbackOnlyUnlessRemoteIsAllowed) {
  const std::string ip = first_non_loopback_ipv4();
  if (ip.empty())
    GTEST_SKIP() << "this host has no non-loopback IPv4 address; SleepPeer covers the rule";
  start_server(true, {}, nullptr, nullptr, "0.0.0.0");
  auto local = client();
  auto r = local.Get("/is_sleeping");
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 200) << r->body;

  httplib::Client remote(ip, port_);
  remote.set_read_timeout(10, 0);
  for (const char *path : {"/sleep", "/wake_up"}) {
    auto f = remote.Post(path, "", "application/json");
    ASSERT_TRUE(f != nullptr) << path;
    EXPECT_EQ(f->status, 403) << path << " " << f->body;
    EXPECT_NE(f->body.find("--sleep-remote"), std::string::npos) << f->body;
  }
  auto f = remote.Get("/is_sleeping");
  ASSERT_TRUE(f != nullptr);
  EXPECT_EQ(f->status, 403) << f->body;
  // The inference routes are not affected by the rule.
  auto h = remote.Get("/health");
  ASSERT_TRUE(h != nullptr);
  EXPECT_EQ(h->status, 200) << h->body;

  server_->set_sleep_remote(true);
  auto ok = remote.Get("/is_sleeping");
  ASSERT_TRUE(ok != nullptr);
  EXPECT_EQ(ok->status, 200) << ok->body;
  auto unavailable = remote.Post("/sleep", "", "application/json");
  ASSERT_TRUE(unavailable != nullptr);
  EXPECT_EQ(unavailable->status, 501) << unavailable->body;  // no memory hooks: past the peer rule
}

// A finished stream leaves its connection open for the next request.
//
// The stream providers end with data_sink.done(). If a provider then returns
// false, cpp-httplib takes the response as failed and closes the socket, without
// a "Connection: close" header. The client got a whole response and keeps the
// connection for its next request, which then fails. On 1x H100 with
// `vllm bench serve` (aiohttp keep-alive), 23 of 2,560 requests failed with
// ServerDisconnectedError this way, and 0 of 2,560 with force_close.
//
// The test sends a streaming request on one socket, reads the response to its
// last chunk, then sends a second request on the same socket and expects an
// answer.
namespace {
int connect_loopback(int port) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

bool send_all(int fd, const std::string &s) {
  size_t sent = 0;
  while (sent < s.size()) {
    const ssize_t n = ::send(fd, s.data() + sent, s.size() - sent, 0);
    if (n <= 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

// Reads into `buf` until it holds `marker` or the peer closes or 10 s pass.
bool read_until(int fd, std::string &buf, const std::string &marker) {
  const auto t0 = std::chrono::steady_clock::now();
  while (buf.find(marker) == std::string::npos) {
    const auto spent = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - t0).count();
    if (spent >= 10000) return false;
    pollfd p{fd, POLLIN, 0};
    if (::poll(&p, 1, static_cast<int>(10000 - spent)) <= 0) return false;
    char tmp[4096];
    const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0) return false;  // the server closed the connection
    buf.append(tmp, static_cast<size_t>(n));
  }
  return true;
}

std::string post(const char *path, const std::string &body) {
  return std::string("POST ") + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n"
         "Content-Type: application/json\r\nContent-Length: " +
         std::to_string(body.size()) + "\r\n\r\n" + body;
}
}  // namespace

TEST_F(HttpMetricsTest, AFinishedStreamKeepsTheConnectionOpen) {
  start_server();
  const std::pair<const char *, std::string> streams[] = {
      {"/v1/chat/completions", chat_body(true)},
      {"/v1/completions", completion_body(true)},
  };
  for (const auto &s : streams) {
    const int fd = connect_loopback(port_);
    ASSERT_GE(fd, 0);
    ASSERT_TRUE(send_all(fd, post(s.first, s.second)));
    std::string first;
    ASSERT_TRUE(read_until(fd, first, "data: [DONE]\n\n\r\n0\r\n\r\n"))
        << s.first << ": the stream did not end\n" << first;
    EXPECT_EQ(first.find("Connection: close"), std::string::npos) << s.first;

    // The client may reuse the connection: a second request gets an answer.
    ASSERT_TRUE(send_all(fd, post("/v1/completions", completion_body(false))));
    std::string second;
    EXPECT_TRUE(read_until(fd, second, "\r\n\r\n"))
        << s.first << ": the server closed the connection after a finished stream";
    EXPECT_EQ(second.rfind("HTTP/1.1 200", 0), 0u) << s.first << "\n" << second;
    ::close(fd);
  }
}
