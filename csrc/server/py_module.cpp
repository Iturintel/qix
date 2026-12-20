// pybind entrypoint for the C++-native OpenAI server. python/tnd/serve.py
// imports this module, constructs Server with a forward+sample callback, and
// calls serve(). The Server owns the Tokenizer, ChatTemplate, ServeLoop, and
// HttpServer so their lifetimes outlive every request.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

// RankContext + the host-only placement seam (Part A step 3). Both are
// vendor-free: rank_context.h pulls only rank_mesh.h and the standard library,
// native_placement.h adds <mutex>. The CUDA/hwloc work is reached only through
// NativePlacement's function pointers, resolved from the native backend's
// pybind module at import time.
#include "csrc/distributed/native_placement.h"
#include "csrc/distributed/rank_context.h"
#include "csrc/server/chat_template.h"
#include "csrc/server/log_tags.h"
#include "csrc/server/forward_bridge.h"
#include "csrc/server/forward_bridge_py.h"
#include "csrc/server/grammar_compiler.h"
#include "csrc/server/http_server.h"
#include "csrc/serve_auto/stop_deadlines.h"
#include "csrc/server/serve_loop.h"
#include "csrc/tokenize/tokenizer.h"

// Discovery + gateway election (Part B step 8, item 5). Included ONLY when the
// gateway library is part of this build: the types live in tnd_gateway_election
// (TND_ENABLE_DISCOVERY=ON, Linux). Server's gateway members below are guarded
// by the same macro — safe here because this is the pybind module's single
// translation unit, not a shared header (contrast http_server.h, whose member
// is deliberately unconditional for ODR reasons).
#ifdef TND_HAS_DISCOVERY
#include "csrc/distributed/discovery_beacon.h"
#include "csrc/distributed/gateway_election.h"
#include "csrc/distributed/gateway_router.h"
#include "csrc/distributed/voter_roster.h"
#endif

namespace py = pybind11;

namespace tnd {
namespace server {

// Facade that wires the full server stack together and owns every component.
class Server {
public:
  Server(const std::string &model_dir, const std::string &model_id,
         py::object forward_cb, const std::string &host, int port,
         int num_blocks, int block_size, int max_num_seqs, int max_num_tokens,
         int max_blocks_per_seq, int vocab_size, bool enable_caching,
         int num_spec_tokens = 0, float default_temperature = 1.0f,
         float default_top_p = 1.0f, int default_top_k = -1,
         float default_min_p = 0.0f, float default_repetition_penalty = 1.0f,
         int kv_capacity_blocks = 0, bool max_blocks_per_seq_explicit = false,
         int logits_vocab_size = 0,
         bool async_spec = false, int spec_trash_block = -1)
      : tok_(tnd::tokenize::Tokenizer::from_pretrained(model_dir)) {
    // Chat renderer, chosen once from the checkpoint's own files
    // (select_chat_format): its Jinja template; else DeepSeek-V4's format when
    // tokenizer.json holds V4's format tokens (V4-Flash ships no template, only
    // a Python encoder); else the newline join. bos/eos strings are not exposed
    // by the C++ tokenizer (only ids); pass "" so minja templates that
    // reference bos_token/eos_token degrade gracefully.
    std::string why;
    const tnd::tokenize::Tokenizer *tok_view = tok_.get();
    const ChatTemplate::Format fmt = select_chat_format(
        tok_->chat_template(),
        [tok_view](const std::string &t) { return tok_view->has_added_token(t); },
        &why);
    if (fmt == ChatTemplate::Format::kDeepseekV4) {
      tmpl_ = std::make_unique<ChatTemplate>(ChatTemplate::deepseek_v4());
    } else {
      tmpl_ = std::make_unique<ChatTemplate>(tok_->chat_template(),
                                             /*bos_token=*/"",
                                             /*eos_token=*/"");
    }
    std::fprintf(stderr, "[TND-ENGAGE][core] chat renderer INIT: %s (%s)\n",
                 ChatTemplate::format_name(fmt), why.c_str());

    // Decode callbacks for the incremental detokenizer (driver thread,
    // GIL-free). Each request picks one by sp.skip_special_tokens (default
    // true, vLLM's default). The Harmony (gpt-oss) chat handler sets it false:
    // it splits the reply on `<|channel|>` / `<|message|>` / `<|end|>` in this
    // text (http_server.cpp, harmony_view); stripping them left every chat
    // reply with empty content (2026-11-20, 2x H100). /v1/completions strips,
    // so a gpt-oss reply no longer carries the markers that the gpt-oss chat
    // template refuses in an assistant turn.
    tnd::tokenize::Tokenizer *tok_ptr = tok_.get();
    DecodeFn decode = [tok_ptr](const std::vector<int32_t> &ids) {
      return tok_ptr->decode(ids, /*skip_special_tokens=*/true);
    };
    DecodeFn decode_keep_special = [tok_ptr](const std::vector<int32_t> &ids) {
      return tok_ptr->decode(ids, /*skip_special_tokens=*/false);
    };

    ServeConfig cfg;
    cfg.num_blocks = num_blocks;
    cfg.block_size = block_size;
    cfg.max_num_seqs = max_num_seqs;
    cfg.max_num_tokens = max_num_tokens;
    cfg.max_blocks_per_seq = max_blocks_per_seq;
    cfg.vocab_size = vocab_size;
    cfg.enable_caching = enable_caching;
    cfg.num_spec_tokens = num_spec_tokens;
    cfg.kv_capacity_blocks = kv_capacity_blocks;
    cfg.max_blocks_per_seq_explicit = max_blocks_per_seq_explicit;
    // The LM head's output width, for the structured-output check
    // (ServeLoop::grammar_refusal). 0 = the caller did not say.
    cfg.logits_width = logits_vocab_size;
    // The async loop under speculation, decided by python/tnd/serve.py
    // (async_spec_choice: on by default under MTP when no refusal applies).
    cfg.async_spec = async_spec;
    cfg.spec_trash_block = spec_trash_block;

    // /health, /v1/models, and the response "model" field report model_id
    // (the friendly repo id); model_dir stays the tokenizer/snapshot path.
    const std::string &reported_id = model_id.empty() ? model_dir : model_id;

    // The metrics page is created before loop_ and http_ and destroyed after
    // both (declaration order below), so the non-owning references they hold
    // can never outlive it. The serving model id is the only source of the
    // model label — a request body can never create a label value. Page
    // creation failing is fail-open: metrics_page_ stays inactive and serving
    // continues.
    metrics_page_ = std::make_unique<EngineMetricsPage>(reported_id);

    // Async serve loop: Python decides (python/tnd/serve.py make_forward_cb
    // attaches `launch` and `collect` when it chooses the async loop; on by
    // default on one GPU). TND_ASYNC_SCHED=0 (exactly "0") keeps the
    // synchronous loop regardless. Taken before forward_cb is moved into the
    // synchronous bridge.
    py::object launch_cb, collect_cb, early_setter, mark_cb = py::none();
    const char *async_env = std::getenv("TND_ASYNC_SCHED");
    const bool async_off = async_env != nullptr && async_env[0] == '0' && async_env[1] == '\0';
    if (!async_off && py::hasattr(forward_cb, "launch") && py::hasattr(forward_cb, "collect")) {
      launch_cb = forward_cb.attr("launch");
      collect_cb = forward_cb.attr("collect");
      // the launcher may collect the in-flight step from inside a prompt
      // step's launch (ServeLoop::collect_early); it says whether it will
      if (py::hasattr(forward_cb, "set_early_collect"))
        early_setter = forward_cb.attr("set_early_collect");
      // MTP on the async loop: the EOS cut's rollback mark for the rows that
      // survive the fold (AsyncForwardFns::mark_cut)
      if (py::hasattr(forward_cb, "mark_cut"))
        mark_cb = forward_cb.attr("mark_cut");
    } else if (async_env != nullptr && async_env[0] == '1' && async_env[1] == '\0') {
      std::fprintf(stderr, TND_TAG_SERVE_LOOP "[tnd] TND_ASYNC_SCHED=1 but the forward callback "
                           "has no launch/collect (TP or speculative); "
                           "staying synchronous\n");
    }

    loop_ = std::make_unique<ServeLoop>(
        cfg,
        make_python_forward_bridge(std::move(forward_cb), max_blocks_per_seq,
                                   vocab_size),
        std::move(decode), metrics_page_.get());
    loop_->set_keep_special_decode(std::move(decode_keep_special));
    // Streaming decode (step H3): each request
    // gets its own Rust decode stream, so a character split across byte-level
    // tokens is emitted once, whole. The window decode above cut it into
    // U+FFFD. Without the patched shim the window decode stays.
    if (tok_ptr->supports_decode_stream()) {
      loop_->set_decode_stream_factory([tok_ptr](bool skip_special) {
        DecodeStreamFns fns;
        std::shared_ptr<tnd::tokenize::DecodeStream> s(
            tok_ptr->new_decode_stream(skip_special));
        if (!s)
          return fns;
        fns.step = [tok_ptr, s](int32_t id, std::string *out) {
          return tok_ptr->decode_stream_step(*s, id, out);
        };
        fns.flush = [tok_ptr, s](std::string *out) {
          return tok_ptr->decode_stream_flush(*s, out);
        };
        return fns;
      });
    }
    std::fprintf(stderr, "[TND-ENGAGE][core] detokenizer: %s\n",
                 tok_ptr->supports_decode_stream()
                     ? "stream (Rust decode stream)"
                     : "window (no decode stream in this build)");
    if (launch_cb && collect_cb) {
      const bool async_set = loop_->set_async_forward(make_python_async_bridge(
          std::move(launch_cb), std::move(collect_cb), max_blocks_per_seq,
          vocab_size, std::move(mark_cb)));
      if (async_set && early_setter) {
        // Called by Python on the driver thread, inside a launch, with the GIL
        // held: the collect's own GIL acquire nests.
        ServeLoop *lp = loop_.get();
        py::object on = early_setter(py::cpp_function([lp]() { return lp->collect_early(); }));
        if (on.cast<bool>()) {
          loop_->enable_early_collect();
          std::fprintf(stderr, TND_TAG_SERVE_LOOP "[tnd] async serve loop: a prompt step collects the step "
                               "in flight from inside its launch (early collect)\n");
        }
      }
    }

    // Five loose scalars cross the boundary, not a struct: the pybind signature
    // then states the contract, and an omitted argument is exactly today's
    // protocol default. The struct is assembled here, on the far side.
    ServerSamplingParams sampling_defaults;
    sampling_defaults.temperature = default_temperature;
    sampling_defaults.top_p = default_top_p;
    sampling_defaults.top_k = default_top_k;
    sampling_defaults.min_p = default_min_p;
    sampling_defaults.repetition_penalty = default_repetition_penalty;

    http_ = std::make_unique<HttpServer>(*loop_, *tmpl_, *tok_, reported_id,
                                         host, port, metrics_page_.get(),
                                         sampling_defaults);

    // Structured output. One XGrammar compiler for the process,
    // built here from the same tokenizer.json the tokenizer read. Every value
    // is derived: the vocabulary and its type from tokenizer.json, the mask
    // width from vocab_size (= len(tokenizer)), the stop ids from the
    // tokenizer's stop set. A failure leaves the server up; a request that
    // carries a grammar is then answered 400.
    if (!loop_->grammar_refusal().empty()) {
      std::fprintf(stderr, TND_TAG_SERVE_REQUEST "[tnd] structured output OFF: %s\n",
                   loop_->grammar_refusal().c_str());
    } else {
      try {
        grammar_compiler_ = GrammarCompilerService::from_tokenizer_json(
            model_dir + "/tokenizer.json", vocab_size, tok_->stop_token_ids());
        http_->set_grammar_compiler(grammar_compiler_.get());
        std::fprintf(stderr,
                     TND_TAG_SERVE_REQUEST "[tnd] structured output ON (response_format, structured_outputs): %s; "
                     "logits width %d; one compile at a time on the HTTP worker, 1 compile "
                     "thread and an uncapped grammar cache (both UNMEASURED); compile budget = "
                     "the request's X-Request-Deadline-Ms, none without it (UNMEASURED)\n",
                     grammar_compiler_->describe().c_str(), logits_vocab_size);
      } catch (const std::exception &e) {
        std::fprintf(stderr, TND_TAG_SERVE_REQUEST "[tnd] structured output OFF: %s\n", e.what());
      }
    }

    // The loop closes acceptance and drains itself on an unrecoverable forward
    // failure, but the listening socket is ours, so it needs us to release it —
    // otherwise the process stays alive with a dead engine behind a bound port.
    // Installed before serve() calls loop_->start(). It only ever runs on the
    // driver thread, and ~Server()/stop() joins that thread before any member
    // is destroyed, so the captured `this` is always live when it fires.
    loop_->set_fatal_handler([this] {
      if (http_)
        http_->stop();
    });

#ifdef TND_HAS_DISCOVERY
    // The beacon advertises THIS engine's rank-0 HTTP endpoint: the ctor's
    // host/port, captured now.
    gateway_self_host_ = host;
    gateway_self_port_ = port;
#endif
  }

  // Defensive teardown: ensure the HTTP accept loop and driver thread are
  // stopped/joined before the owned components are destroyed, even if Python
  // never called stop() explicitly. stop() is idempotent.
  //
  // GIL discipline: the ServeLoop's forward bridge captures Python objects
  // (the forward_cb py::object plus cached py::dict / py::array views). Those
  // are released here under an explicit gil_scoped_acquire, BEFORE loop_ is
  // destroyed, so the Python refcount decrements happen with the GIL held and
  // exactly once. Destroying loop_ at C++ member-teardown without the GIL was
  // the source of the shutdown-only "double free or corruption (out)" — the
  // captured Python objects were decref'd off-GIL, corrupting the Python heap
  // at the very end of the destructor chain (it could raise SIGABRT, which a
  // systemd unit would record as a failed stop).
  ~Server() {
    stop();
    if (loop_) {
      py::gil_scoped_acquire gil;
      loop_->release_callbacks();
    }
  }

  // Start the driver thread, then block in the HTTP accept loop. GIL released
  // for the lifetime of the call so the driver's forward bridge can re-acquire.
  void serve() {
    // --- Rank bootstrap (Part A step 3) ---------------------------------
    // TND_DISTRIBUTED_MANIFEST unset is the CPU-only default: no manifest, no
    // native call, no binding — the whole block below collapses to a null
    // context and an inactive placement, i.e. exactly the pre-RDMA server.
    std::shared_ptr<tnd::distributed::RankContext> rank_ctx;
    const char *manifest_env = std::getenv("TND_DISTRIBUTED_MANIFEST");
    if (manifest_env != nullptr && *manifest_env != '\0') {
      // Parse the mesh + validate launcher env BEFORE anything is published.
      // Throws std::runtime_error on any mismatch: a throw here never reaches
      // readiness publication or loop_->start(), so the server fails closed.
      rank_ctx = tnd::distributed::build_rank_context(manifest_env);
      // FAIL CLOSED. The operator asked for distributed placement; if the
      // native backend is not loaded, get_native_placement() is inactive and
      // driver_main() would bind NO CUDA device while tp_group.h /
      // ep_dispatcher.cpp validate whatever device happens to be current —
      // the wrong-device path. Refuse loudly instead of silently skipping.
      if (!tnd::distributed::get_native_placement().active()) {
        throw std::runtime_error(
            "TND_DISTRIBUTED_MANIFEST is set but the native placement backend "
            "is not active (tnd_distributed_native not loaded). Refusing to "
            "bind no device — this is a fail-closed guard, not a silent skip.");
      }
    }
    // Installed before start() so driver_main() binds the DRIVER thread (the
    // engine thread), not this calling thread.
    loop_->set_rank_context(rank_ctx, tnd::distributed::get_native_placement());
    // C1: refuse an explicit per-sequence cap above the KV pool
    // before readiness is published, so a refused server never reads as ready.
    loop_->check_seq_capacity();

    // --- Guarded readiness (Part A step 3, blocker 8) --------------------
    // ONE synchronisation primitive. Server::stop() takes no mutex, so this
    // atomic is the rendezvous: serve() claims the flag with a CAS, and a
    // concurrent stop() that already ran makes the CAS FAIL — in which case we
    // RETURN before loop_->start()/http_->listen(). Starting a server whose
    // stop path has already been consumed would leave the driver thread
    // joinable at member destruction (std::terminate) and a bound socket
    // nothing will close.
    //
    // The CAS consumes `false`, so stop()'s later release-store of `true` is
    // idempotent, and httplib's stop() still does its job: once listen() is
    // running, http_->stop() shuts the listening socket down and listen()
    // returns.
    bool expected = false;
    if (!stop_requested_.compare_exchange_strong(expected, true,
                                                 std::memory_order_acq_rel,
                                                 std::memory_order_acquire)) {
      return; // stop() won the race — publish nothing, start nothing
    }

    // Bind before readiness is published and before the driver starts, so a
    // port another process listens on fails the start with "cannot bind
    // <host>:<port>: Address already in use", the error reaches Python as a
    // RuntimeError, and the process exits non-zero. The socket takes
    // SO_REUSEADDR only (tnd_httplib.h). A client that connects now
    // waits in the listen backlog; no request is read until listen() below.
    if (http_->prepare_and_bind() < 0)
      throw std::runtime_error(http_->bind_error());

    // Past model load, CUDA-graph capture and calibration by the time serve()
    // is called, so this is the post-CUDA readiness point. Publish the KV
    // capacity pair FIRST, then release-store readiness: a reader that sees
    // ready=1 must already see a nonzero total_blocks, or it rejects the page
    // and drops the nine GPU families with it. Both steps run even when
    // recording is disabled.
    if (metrics_page_) {
      metrics_page_->publish_capacity(
          static_cast<uint64_t>(loop_->num_total_blocks()),
          static_cast<uint64_t>(loop_->num_free_blocks()));
      metrics_page_->set_workload_ready(true);
    }
    loop_->start();

    // The drain cap and where it comes from, once (stop_deadlines.h).
    if (loop_->drain_supported()) {
      std::fprintf(stderr,
                   TND_TAG_SERVE_LOOP "[tnd] shutdown drain: on SIGTERM this rank finishes in-flight requests for "
                   "up to %.1f s = min(supervisor %.1f s, router %.1f s) - teardown margin "
                   "%.1f s (margin UNMEASURED)\n",
                   tnd::stop::kDrainGraceCapMs / 1000.0,
                   tnd::stop::kSupervisorStopWaitMs / 1000.0,
                   tnd::stop::kRouterStopDeadlineMs / 1000.0,
                   tnd::stop::kTeardownMarginMs / 1000.0);
    } else {
      std::fprintf(stderr, TND_TAG_SERVE_LOOP "[tnd] shutdown drain: off under the EP convoy (ranks leave "
                           "together); SIGTERM aborts in-flight requests\n");
    }

#ifdef TND_HAS_DISCOVERY
    // --- Discovery + gateway election (Part B step 8, item 5) ------------
    // AFTER loop_->start() (the driver owns the engine) and BEFORE
    // http_->listen() (no request may be accepted before the gateway role is
    // established). No TND_GATEWAY_CONFIG (or no gateway library in the build)
    // leaves gateway_router_ null on HttpServer and the request path is
    // byte-identical to the pre-gateway server.
    start_gateway_discovery(rank_ctx);
#endif

    http_->listen(); // blocks until http_->stop() makes listen() return
  }

  // Drain before a stop (SIGTERM).
  // The rank answers /health with 503, refuses new inference requests, and
  // keeps the listener and the driver running until every in-flight response
  // has written its last byte or the cap passes. The caller then calls stop(),
  // which aborts what is left. The cap is tnd::stop::kDrainGraceCapMs, derived
  // from the supervisor's and the router's stop deadlines.
  // Returns (began, drained, waited_s, left): began is false under the EP
  // convoy or when the server is not serving, and then nothing was changed.
  // The metrics page stays ready until stop(): requests still finish here.
  std::tuple<bool, bool, double, int> drain() {
    if (!http_ || !loop_ || !http_->begin_drain())
      return {false, false, 0.0, http_ ? http_->in_flight() : 0};
    const auto t0 = std::chrono::steady_clock::now();
    const bool drained =
        http_->wait_drained(std::chrono::milliseconds(tnd::stop::kDrainGraceCapMs));
    const double waited_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return {true, drained, waited_s, http_->in_flight()};
  }

  // Sleep and wake. Python
  // holds the memory policy: `release(level)` frees GPU memory, `restore(level)`
  // puts it back, each raising on failure. C++ calls them from the HTTP worker
  // that serves POST /sleep or /wake_up, with the GIL taken there, after the
  // drain and the driver's park: no step runs while they do.
  void set_sleep_handler(py::object release, py::object restore) {
    if (!http_)
      return;
    // Held in a shared_ptr whose deleter takes the GIL: the std::function copy
    // may be destroyed on any thread.
    auto hold = [](py::object o) {
      return std::shared_ptr<py::object>(new py::object(std::move(o)), [](py::object *p) {
        py::gil_scoped_acquire g;
        delete p;
      });
    };
    auto call = [](std::shared_ptr<py::object> fn) {
      return [fn](int level) -> std::string {
        py::gil_scoped_acquire g;
        try {
          (*fn)(level);
          return {};
        } catch (py::error_already_set &e) {
          std::string why = e.what();
          return why.empty() ? std::string("python raised") : why;
        } catch (const std::exception &e) {
          return e.what();
        }
      };
    };
    http_->set_sleep_hooks(call(hold(std::move(release))), call(hold(std::move(restore))));
  }

  void set_sleep_remote(bool allow) {
    if (http_)
      http_->set_sleep_remote(allow);
  }

  // --reasoning-parser: how a Jinja chat reply's `<think>` block is split into
  // reasoning_content and content (ChatTemplate::set_reasoning_split). "auto"
  // reads the template; "think" always splits ("qwen3" and "deepseek_r1" are
  // vLLM's names for the same split); "none" never does. Called before serve().
  // Returns the start-up sentence; an unknown name raises ValueError.
  std::string set_reasoning_parser(const std::string &name) {
    ReasoningSplit mode;
    if (name == "auto")
      mode = ReasoningSplit::kAuto;
    else if (name == "think" || name == "qwen3" || name == "deepseek_r1")
      mode = ReasoningSplit::kThink;
    else if (name == "none")
      mode = ReasoningSplit::kNone;
    else
      throw py::value_error("--reasoning-parser must be auto, think, qwen3, deepseek_r1 or none, "
                            "not '" + name + "'");
    std::string why = tmpl_->set_reasoning_split(mode);
    if (tmpl_->think_split() && http_ && http_->think_tags_special())
      why += "; OFF here: the tokenizer marks <think> or </think> special";
    // HttpServer's constructor logged the auto choice; this line replaces it.
    std::fprintf(stderr, "[TND-ENGAGE][core] chat reasoning split (--reasoning-parser %s, "
                         "replaces the INIT line): %s\n",
                 name.c_str(), why.c_str());
    return why;
  }

  void set_sleep_unavailable(const std::string &reason) {
    if (http_)
      http_->set_sleep_unavailable(reason);
  }

  // Clean shutdown. Order matters: stop accepting/processing HTTP first so no
  // new requests are admitted and the blocked listen() returns, THEN drain and
  // join the driver (which aborts in-flight requests and releases their sinks
  // so any parked SSE worker threads can finish their responses). Idempotent
  // and safe to call from a thread other than the one blocked in serve().
  void stop() {
    // Claim the flag BEFORE anything is torn down: a concurrent serve() that
    // has not yet passed its CAS sees `true` and returns without starting a
    // torn-down server. Release so that serve()'s acquire-CAS observes the
    // teardown that follows.
    stop_requested_.store(true, std::memory_order_release);

#ifdef TND_HAS_DISCOVERY
    // Self-fence + stop advertising first (the election's stop() clears the
    // serving flag and sends a goodbye), then detach the router so no HTTP
    // worker can enter it while its owner is being torn down.
    if (gateway_election_)
      gateway_election_->stop();
    if (gateway_beacon_)
      gateway_beacon_->stop();
    if (http_)
      http_->set_gateway_router(nullptr);
#endif

    // Readiness drops first: the sidecar must stop sampling before teardown.
    if (metrics_page_)
      metrics_page_->set_workload_ready(false);
    if (http_)
      http_->stop();
    if (loop_)
      loop_->stop();
  }

  // Did serving end because the engine failed? Distinguishes an engine death
  // from a requested shutdown, which look identical from Python (both simply
  // make serve() return).
  bool failed() const { return loop_ && loop_->fatal(); }

  // tnd._paged_core.GraphPlanner.handle() (a capsule), or None to detach.
  void set_graph_planner(py::object handle) {
    tnd::graphs::GraphPlanner* p = nullptr;
    if (!handle.is_none()) {
      p = static_cast<tnd::graphs::GraphPlanner*>(
          PyCapsule_GetPointer(handle.ptr(), "tnd.GraphPlanner"));
      if (p == nullptr) throw py::error_already_set();
    }
    loop_->set_graph_planner(p);
  }

  // DeepSeek-V4 MTP, before serve(): see ServeLoop::set_pad_decode_rows.
  void set_pad_decode_rows(bool on) { loop_->set_pad_decode_rows(on); }

  // Convoy wire v7: see ServeLoop::set_lockstep_route.
  bool set_lockstep_route(int32_t static_max_tokens) {
    return loop_->set_lockstep_route(static_max_tokens);
  }

  // Liveness: see ServeLoop::set_convoy_busy_seed_ms.
  bool set_convoy_busy_seed_ms(int64_t ms) { return loop_->set_convoy_busy_seed_ms(ms); }

  // KV growth: see ServeLoop::grow_kv_blocks.
  bool grow_kv_blocks(int32_t new_num_blocks) { return loop_->grow_kv_blocks(new_num_blocks); }
  void set_prefill_memory_cap(int32_t rows) { loop_->set_prefill_memory_cap(rows); }
  void set_prompt_memory_ladder(std::vector<std::pair<int32_t, int64_t>> rungs,
                                int32_t floor_rows) {
    loop_->set_prompt_memory_ladder(std::move(rungs), floor_rows);
  }
  void set_prompt_memory_room(int64_t headroom, int64_t block_bytes, int64_t grow_room,
                              int64_t grow_chunk, int64_t reserve) {
    loop_->set_prompt_memory_room(headroom, block_bytes, grow_room, grow_chunk, reserve);
  }
  std::pair<int32_t, int32_t> prompt_memory_decision() const {
    return loop_->prompt_memory_decision();
  }
  // Prompt rows per step capped by context depth: see ServeLoop::learn_prefill_depth_cap.
  void learn_prefill_depth_cap(int32_t ctx_from, int32_t rows) {
    loop_->learn_prefill_depth_cap(ctx_from, rows);
  }
  std::vector<std::pair<int32_t, int32_t>> prefill_depth_caps() const {
    std::vector<std::pair<int32_t, int32_t>> out;
    for (const auto &c : loop_->prefill_depth_caps()) out.emplace_back(c.ctx_from, c.rows);
    return out;
  }
  bool oom_depth_cap() const { return loop_->oom_depth_cap(); }
  void set_host_restore_cost(double us) { loop_->set_host_restore_cost(us); }
  void set_host_spill_cost(double us) { loop_->set_host_spill_cost(us); }
  bool set_host_restore_callbacks(py::object poll_cb, py::object enqueue_cb) {
    return loop_->set_host_restore_fns(
        make_python_host_restore_bridge(std::move(poll_cb), std::move(enqueue_cb)));
  }
  bool host_restore_ahead() const { return loop_->host_restore_ahead(); }
  void set_request_slots(bool enable) { loop_->set_request_slots(enable); }
  void set_slot_owner_table(bool enable) { loop_->set_slot_owner_table(enable); }
  int32_t set_window_ring(int32_t window_tokens, int32_t max_step_tokens,
                          int32_t window_layers) {
    return loop_->set_window_ring(window_tokens, max_step_tokens, window_layers);
  }
  void set_state_checkpoints(int32_t num_planes) { loop_->set_state_checkpoints(num_planes); }
  int32_t checkpoint_block(int32_t req_idx, int32_t num_tokens, bool turn_end) {
    return loop_->checkpoint_block(req_idx, num_tokens, turn_end);
  }
  int32_t restore_checkpoint(int32_t req_idx, int32_t num_tokens) {
    return loop_->restore_checkpoint(req_idx, num_tokens);
  }
  bool release_checkpoint(int32_t req_idx, int32_t num_tokens) {
    return loop_->release_checkpoint(req_idx, num_tokens);
  }
  void undo_failed_rows(py::array_t<uint64_t, py::array::c_style | py::array::forcecast> ids,
                        py::array_t<int32_t, py::array::c_style | py::array::forcecast> num_tokens,
                        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> requeue) {
    if (ids.size() != num_tokens.size() || ids.size() != requeue.size())
      throw std::invalid_argument(
          "undo_failed_rows: ids, num_tokens, requeue differ in length");
    loop_->undo_failed_rows(ids.data(), num_tokens.data(), requeue.data(),
                            static_cast<int32_t>(ids.size()));
  }
  void enable_ngram_proposer(int32_t min_ngram = 1, int32_t max_ngram = 4,
                             int32_t max_spec_tokens = 4,
                             int32_t slot_table_entries = 16384,
                             bool shared_pool_enabled = false,
                             int32_t shared_pool_entries = 65536,
                             bool governor_enabled = true) {
    loop_->enable_ngram_proposer(min_ngram, max_ngram, max_spec_tokens,
                                 slot_table_entries, shared_pool_enabled,
                                 shared_pool_entries, governor_enabled);
  }
  void disable_ngram_proposer() { loop_->disable_ngram_proposer(); }
  bool ngram_proposer_enabled() const { return loop_->ngram_proposer_enabled(); }
  py::dict spec_proposer_stats() const {
    const auto s = loop_->spec_proposer_stats();
    py::dict d;
    d["max_num_seqs"] = s.max_num_seqs;
    d["min_ngram"] = s.min_ngram;
    d["max_ngram"] = s.max_ngram;
    d["max_spec_tokens"] = s.max_spec_tokens;
    d["slot_table_entries"] = s.slot_table_entries;
    d["shared_pool_enabled"] = s.shared_pool_enabled;
    d["proposals"] = s.proposals;
    d["slot_hits"] = s.slot_hits;
    d["shared_hits"] = s.shared_hits;
    d["misses"] = s.misses;
    d["hash_collisions_rejected"] = s.hash_collisions_rejected;
    d["total_draft_tokens"] = s.total_draft_tokens;
    d["tokens_ingested"] = s.tokens_ingested;
    return d;
  }
  py::dict spec_governor_stats() const {
    const auto s = loop_->spec_governor_stats();
    py::dict d;
    d["k_max"] = s.k_max;
    d["last_k"] = s.last_k;
    d["disabled"] = s.disabled;
    d["time_model_ready"] = s.time_model_ready;
    d["time_a"] = s.time_a;
    d["time_b"] = s.time_b;
    d["time_samples"] = s.time_samples;
    d["total_verify_rows"] = s.total_verify_rows;
    d["disabled_steps"] = s.disabled_steps;
    d["reprobe_count"] = s.reprobe_count;
    d["alpha"] = s.alpha;
    return d;
  }

private:
#ifdef TND_HAS_DISCOVERY
  // Discovery + embedded-election bootstrap (Part B steps 1-4). Called from
  // serve() between loop_->start() and http_->listen(); no-op when
  // TND_GATEWAY_CONFIG is unset. Defined out-of-line below.
  void start_gateway_discovery(
      const std::shared_ptr<tnd::distributed::RankContext> &rank_ctx);
#endif
  std::unique_ptr<tnd::tokenize::Tokenizer> tok_;
  std::unique_ptr<ChatTemplate> tmpl_;
  // Declared before loop_ and http_ so it is destroyed after both: they hold
  // non-owning references to it.
  std::unique_ptr<EngineMetricsPage> metrics_page_;
  // Structured output. Declared before http_, which holds a
  // non-owning pointer to it; null when start-up could not build one.
  std::unique_ptr<GrammarCompilerService> grammar_compiler_;
  std::unique_ptr<ServeLoop> loop_;
  std::unique_ptr<HttpServer> http_;
  // Guarded-readiness rendezvous between serve() and stop(). Set by stop()
  // (release) BEFORE it tears anything down, and claimed by serve() through a
  // compare_exchange; a serve() that loses the CAS returns without starting a
  // server whose stop path has already run. Server::stop() takes no mutex, so
  // this atomic is the only synchronisation between the two.
  std::atomic<bool> stop_requested_{false};
#ifdef TND_HAS_DISCOVERY
  // Gateway state (Part B). DECLARATION ORDER IS THE DESTRUCTION CONTRACT:
  // members are destroyed in reverse, so the router — which holds references to
  // the election and the config — dies first, then the election, then the
  // beacon the election advises through, then the config.
  std::string gateway_self_host_;
  int gateway_self_port_ = 0;
  std::unique_ptr<tnd::distributed::GatewayConfig> gateway_cfg_;
  std::unique_ptr<tnd::distributed::DiscoveryBeaconService> gateway_beacon_;
  std::unique_ptr<tnd::distributed::GatewayElection> gateway_election_;
  std::unique_ptr<tnd::distributed::GatewayRouter> gateway_router_;
#endif
};

#ifdef TND_HAS_DISCOVERY
// Gateway bootstrap. The internal order is load-bearing:
//   1. parse + strictly validate the operator config (throws on any
//      inconsistency — nothing starts half-way);
//   2. resolve THIS engine's id: the config's this_engine_id, else the rank
//      mesh's node id;
//   3. start the ADVISORY beacon — it can never grant membership or a vote and
//      carries no GPU address/rkey;
//   4. start the election (voter: embeds Raft; non-voter: observes only, no
//      Raft server at all);
//   5. create the router and install it on HttpServer — from here on it is the
//      SOLE admission path for every POST.
void Server::start_gateway_discovery(
    const std::shared_ptr<tnd::distributed::RankContext> &rank_ctx) {
  const char *cfg_env = std::getenv("TND_GATEWAY_CONFIG");
  if (cfg_env == nullptr || *cfg_env == '\0')
    return; // no gateway config: discovery stays off

  namespace dist = tnd::distributed;
  gateway_cfg_ = std::make_unique<dist::GatewayConfig>(
      dist::parse_gateway_config(cfg_env));

  const std::string my_engine_id =
      !gateway_cfg_->this_engine_id.empty()
          ? gateway_cfg_->this_engine_id
          : (rank_ctx ? rank_ctx->node_id : std::string());
  // nullptr => non-voter: joins discovery/routing only, starts no Raft.
  const dist::VoterEntry *my_voter =
      dist::find_my_voter_entry(*gateway_cfg_, my_engine_id);

  // Advertise a REACHABLE endpoint. Prefer the mesh's node_ip, which peers can
  // route to, over the bind host (frequently 0.0.0.0).
  std::string advert_host = gateway_self_host_;
  if (rank_ctx != nullptr && !rank_ctx->node_ip.empty())
    advert_host = rank_ctx->node_ip;
  const std::string http_endpoint =
      "http://" + advert_host + ":" + std::to_string(gateway_self_port_);
  const std::string epoch_id = rank_ctx ? rank_ctx->epoch_id : std::string();

  gateway_beacon_ = std::make_unique<dist::DiscoveryBeaconService>();
  gateway_beacon_->start(
      gateway_cfg_->discovery.bind_addr, gateway_cfg_->discovery.port,
      gateway_cfg_->discovery.subnet_broadcast_addr,
      gateway_cfg_->discovery.subnet_cidr, gateway_cfg_->cluster_id,
      my_engine_id, http_endpoint, epoch_id,
      my_voter != nullptr ? my_voter->raft_endpoint : std::string(),
      my_voter != nullptr ? my_voter->raft_server_id : -1);

  gateway_election_ = std::make_unique<dist::GatewayElection>();
  gateway_election_->start(*gateway_cfg_, my_voter, epoch_id, *gateway_beacon_);

  gateway_router_ =
      std::make_unique<dist::GatewayRouter>(*gateway_election_, *gateway_cfg_);
  http_->set_gateway_router(gateway_router_.get());
}
#endif

} // namespace server
} // namespace tnd

PYBIND11_MODULE(_tnd_server, m) {
  m.doc() = "TND C++-native OpenAI server";

  // The compile log's hooks (python/tnd/compile_log.py): every JIT compile it
  // sees, and every DeepGEMM 2.x call, is bracketed, so a rank's convoy
  // heartbeat reports the time it spent compiling, and a compile in flight
  // counts as progress (tnd::convoy_progress).
  // Cheap, GIL-free, any thread.
  m.def("compile_begin", &tnd::convoy_compile_begin,
        "A JIT compile started on this process (the compile log calls it).");
  m.def("compile_end", &tnd::convoy_compile_end,
        "A JIT compile ended on this process (the compile log calls it).");
  m.def(
      "served_step",
      [] {
        const int64_t s = tnd::convoy_last_step();
        return s >= 0 ? s : tnd::server::served_step_count();
      },
      "The step a compile happens in: the EP convoy's last completed step, else "
      "the serve loop's count of launched steps.");

  py::class_<tnd::server::Server> server_cls(m, "Server");
  // Capability: this build's batches carry ckpt_save_plane and
  // ckpt_restore_plane once set_state_checkpoints is on (H6b, H6c). The Python
  // entry (serve.py, declare_state_checkpoint_entry) turns checkpoints on only
  // when it is set; a build without it would hand the model batches it refuses.
  server_cls.attr("state_checkpoint_batch_fields") = py::bool_(true);
  server_cls
      .def(py::init<const std::string &, const std::string &, py::object,
                    const std::string &, int, int, int, int, int, int, int,
                    bool, int, float, float, int, float, float, int, bool, int, bool, int>(),
           py::arg("model_dir"), py::arg("model_id") = "",
           py::arg("forward_cb"), py::arg("host") = "127.0.0.1",
           py::arg("port") = 8000, py::arg("num_blocks") = 256,
           py::arg("block_size") = 16, py::arg("max_num_seqs") = 64,
           py::arg("max_num_tokens") = 8192,
           py::arg("max_blocks_per_seq") = 256, py::arg("vocab_size") = 0,
           py::arg("enable_caching") = true, py::arg("num_spec_tokens") = 0,
           // Serve these when a request body does not name the field. The
           // defaults below are the OpenAI protocol constants, so omitting all
           // five is today's behaviour.
           py::arg("default_temperature") = 1.0f,
           py::arg("default_top_p") = 1.0f, py::arg("default_top_k") = -1,
           py::arg("default_min_p") = 0.0f,
           py::arg("default_repetition_penalty") = 1.0f,
           // C1: the KV pool's reserved capacity in blocks (0: num_blocks)
           // and whether max_blocks_per_seq came from the operator.
           py::arg("kv_capacity_blocks") = 0,
           py::arg("max_blocks_per_seq_explicit") = false,
           // The model's logits width (LM head output dimension), for the
           // structured-output check. 0 = not stated: a request that carries
           // response_format is then answered 400.
           py::arg("logits_vocab_size") = 0,
           // python/tnd/serve.py (async_spec_choice) decides and passes it
           // only when granted (the default under MTP); omitted, the async
           // loop stays refused under speculation.
           py::arg("async_spec") = false, py::arg("spec_trash_block") = -1)
      // serve() blocks in the accept loop; release the GIL so the driver
      // thread's forward bridge can re-acquire it and Python threads run.
      .def("serve", &tnd::server::Server::serve,
           py::call_guard<py::gil_scoped_release>())
      .def("drain", &tnd::server::Server::drain,
           py::call_guard<py::gil_scoped_release>(),
           "Finish in-flight requests before stop(): /health answers 503, new "
           "requests are refused, and the call returns when every open response "
           "is written or the grace cap passed. Returns (began, drained, "
           "waited_s, left). GIL released.")
      .def("set_sleep_handler", &tnd::server::Server::set_sleep_handler, py::arg("release"),
           py::arg("restore"),
           "Register the GPU memory work behind POST /sleep and /wake_up: "
           "release(level) and restore(level), each raising on failure.")
      .def("set_sleep_remote", &tnd::server::Server::set_sleep_remote, py::arg("allow"),
           "Let non-loopback peers use /sleep, /wake_up and /is_sleeping "
           "(tnd.serve --sleep-remote). Default: loopback peers only; others get 403.")
      .def("set_reasoning_parser", &tnd::server::Server::set_reasoning_parser, py::arg("name"),
           "--reasoning-parser: auto, think (qwen3, deepseek_r1) or none. Returns the "
           "start-up sentence.")
      .def("set_sleep_unavailable", &tnd::server::Server::set_sleep_unavailable,
           py::arg("reason"), "POST /sleep answers 501 with this reason.")
      .def("stop", &tnd::server::Server::stop,
           py::call_guard<py::gil_scoped_release>())
      .def("set_graph_planner", &tnd::server::Server::set_graph_planner,
           py::arg("handle"),
           "Attach the model runner's CUDA-graph planner before serve(): every "
           "batch then carries its plan (batch['graph_plan'], batch['row_plans']).")
      .def("set_pad_decode_rows", &tnd::server::Server::set_pad_decode_rows,
           py::arg("on"),
           "DeepSeek-V4 MTP, before serve(): every decode row gets two positions; "
           "a 1-token row is padded with a dead one (slot -1, position 0).")
      .def("set_lockstep_route", &tnd::server::Server::set_lockstep_route,
           py::arg("static_max_tokens"),
           "EP convoy, before serve(): rank 0 prices each step's DeepSeek-V4 "
           "lockstep route (per-kind or ragged) from its timed steps and every "
           "rank reads the answer (convoy wire v7). static_max_tokens: the token "
           "rule before prices exist. True on rank 0, False elsewhere.")
      .def("set_convoy_busy_seed_ms", &tnd::server::Server::set_convoy_busy_seed_ms,
           py::arg("ms"),
           "EP convoy, before serve(): this rank's measured served-step warm, in "
           "ms. Rank 0 waits for a busy rank whose heartbeats arrive up to 2x the "
           "longer of the largest seed and the slowest step. "
           "False without a convoy.")
      .def("grow_kv_blocks", &tnd::server::Server::grow_kv_blocks,
           py::arg("new_num_blocks"), py::call_guard<py::gil_scoped_release>(),
           "Grow the engine's KV pool to new_num_blocks blocks. The model runner "
           "calls it between steps, after it mapped the arenas behind the new "
           "ids. False, with no change, when the pool is not smaller.")
      .def("set_host_restore_cost", &tnd::server::Server::set_host_restore_cost,
           py::arg("us_per_block"), py::call_guard<py::gil_scoped_release>(),
           "The host tier's measured restore time per block, microseconds "
           "(BlockManager::set_host_restore_cost).")
      .def("set_host_spill_cost", &tnd::server::Server::set_host_spill_cost,
           py::arg("us_per_block"), py::call_guard<py::gil_scoped_release>(),
           "The host time a spilled block adds on the step path, microseconds "
           "(BlockManager::set_host_spill_cost; the spill gate logs it and does not "
           "price it).")
      .def("set_host_restore_callbacks", &tnd::server::Server::set_host_restore_callbacks,
           py::arg("poll_completed"), py::arg("enqueue_restores"),
           "Attach non-blocking callbacks for detached async host-tier restore-ahead "
           "(poll_completed() -> list[int], enqueue_restores(jobs)). Returns whether "
           "restore-ahead is now active.")
      .def("host_restore_ahead", &tnd::server::Server::host_restore_ahead,
           "True when detached async host-tier restore-ahead is active on the serve loop.")
      .def("set_prefill_memory_cap", &tnd::server::Server::set_prefill_memory_cap,
           py::arg("rows"), py::call_guard<py::gil_scoped_release>(),
           "Cap the prefill rows of one step at what free memory carries "
           "(0 = off).")
      .def("set_prompt_memory_ladder", &tnd::server::Server::set_prompt_memory_ladder,
           py::arg("rungs"), py::arg("floor_rows"), py::call_guard<py::gil_scoped_release>(),
           "The prompt rows per step and the device bytes each needs free, [(rows, bytes)], "
           "and the rung the KV growth must leave room for. Empty: off.")
      .def("set_prompt_memory_room", &tnd::server::Server::set_prompt_memory_room,
           py::arg("headroom"), py::arg("block_bytes"), py::arg("grow_room"),
           py::arg("grow_chunk"), py::arg("reserve") = 0,
           py::call_guard<py::gil_scoped_release>(),
           "Device bytes free beyond the mapped KV pool, bytes per block, blocks the pool "
           "may still map, the least blocks one growth maps, and the bytes a growth leaves "
           "above the floor rung for what serving allocates later (0: none).")
      .def("prompt_memory_decision", &tnd::server::Server::prompt_memory_decision,
           py::call_guard<py::gil_scoped_release>(),
           "(rows, want_blocks) of the last step formed: its prompt-row bound and the "
           "KV growth to map before the next step. (0, 0) when off.")
      .def("learn_prefill_depth_cap", &tnd::server::Server::learn_prefill_depth_cap,
           py::arg("ctx_from"), py::arg("rows"), py::call_guard<py::gil_scoped_release>(),
           "A prefill chunk that starts at ctx_from tokens or deeper carries at most "
           "`rows` prompt rows per step, and so does a step that carries one "
           "(SchedulerCore::learn_prefill_depth_cap). Only tightens.")
      .def("prefill_depth_caps", &tnd::server::Server::prefill_depth_caps,
           "The depth-cap table as [(ctx_from, rows)], ascending ctx_from.")
      .def("oom_depth_cap", &tnd::server::Server::oom_depth_cap,
           "TND_OOM_DEPTH_CAP as read when the server was built (default on).")
      .def("set_request_slots", &tnd::server::Server::set_request_slots,
           py::arg("enable"),
           "Hand every admitted request a slot below max_num_seqs "
           "(batch['req_slots']) before serve(), for a model that keeps state "
           "per request.")
      .def("set_slot_owner_table", &tnd::server::Server::set_slot_owner_table,
           py::arg("enable"),
           "Every batch carries batch['slot_owner'] (int32[max_num_seqs]): the "
           "key KV block of each request slot, -1 for none. Needs request "
           "slots; call before serve().")
      .def("set_window_ring", &tnd::server::Server::set_window_ring,
           py::arg("window_tokens"), py::arg("max_step_tokens") = 1,
           py::arg("window_layers") = 0,
           "Give every request a ring of R KV blocks for the window layers "
           "(BlockManager::enable_window_ring) before serve(); every batch then "
           "carries window_block_table / window_seq_lens / window_slot_mapping. "
           "With prefix caching on, window_layers (the model's count of window "
           "layers) sizes the hit back-off that refills the ring. Returns R.")
      .def("set_state_checkpoints", &tnd::server::Server::set_state_checkpoints,
           py::arg("num_planes"), py::call_guard<py::gil_scoped_release>(),
           "Turn on state checkpoint planes of a hybrid model "
           "(BlockManager::enable_state_checkpoints) before serve(); 0 keeps them "
           "off. Every batch then names its saves and restores "
           "(ckpt_save_plane, ckpt_restore_plane) and the model copies them.")
      .def("checkpoint_block", &tnd::server::Server::checkpoint_block,
           py::arg("req_idx"), py::arg("num_tokens"), py::arg("turn_end") = false,
           py::call_guard<py::gil_scoped_release>(),
           "Plane id the checkpoint of req_idx at num_tokens uses, or -1. Callable "
           "from forward_cb: the step holds no engine lock while the forward runs.")
      .def("restore_checkpoint", &tnd::server::Server::restore_checkpoint,
           py::arg("req_idx"), py::arg("num_tokens"),
           py::call_guard<py::gil_scoped_release>(),
           "Plane id to copy the state from, held for the request, or -1.")
      .def("release_checkpoint", &tnd::server::Server::release_checkpoint,
           py::arg("req_idx"), py::arg("num_tokens"),
           py::call_guard<py::gil_scoped_release>(),
           "Give back the hold restore_checkpoint took. True when a hold was released.")
      .def("undo_failed_rows", &tnd::server::Server::undo_failed_rows,
           py::arg("req_ids"), py::arg("num_tokens"), py::arg("requeue"),
           py::call_guard<py::gil_scoped_release>(),
           "Rewind rows of the step being forwarded (EngineCore::undo_failed_rows), "
           "from forward_cb before that step's forward: requeue=2 (a state restore "
           "missed) puts the request back to recompute from token 0 and removes "
           "only these rows from the step; requeue=1 is the out-of-memory retry "
           "and keeps a good restore plane. The rows are recorded and the driver "
           "applies them once the forward returns (before the fold) or, async, once "
           "step k-1 is folded and before step k+1 is scheduled. The caller drops "
           "the rows from the step's output.")
      .def("enable_ngram_proposer", &tnd::server::Server::enable_ngram_proposer,
           py::arg("min_ngram") = 1, py::arg("max_ngram") = 4,
           py::arg("max_spec_tokens") = 4, py::arg("slot_table_entries") = 16384,
           py::arg("shared_pool_enabled") = false,
           py::arg("shared_pool_entries") = 65536,
           py::arg("governor_enabled") = true,
           py::call_guard<py::gil_scoped_release>(),
           "Attach the zero-GIL C++ n-gram suffix proposer and online adaptive-K "
           "governor before serve().")
      .def("disable_ngram_proposer", &tnd::server::Server::disable_ngram_proposer,
           py::call_guard<py::gil_scoped_release>(),
           "Detach the C++ n-gram speculative proposer.")
      .def("ngram_proposer_enabled", &tnd::server::Server::ngram_proposer_enabled,
           py::call_guard<py::gil_scoped_release>(),
           "True when the C++ n-gram speculative proposer is active.")
      .def("spec_proposer_stats", &tnd::server::Server::spec_proposer_stats,
           "C++ n-gram speculative proposer counters and configuration.")
      .def("spec_governor_stats", &tnd::server::Server::spec_governor_stats,
           "Online adaptive-K speculative governor acceptance and step-time model stats.")
      .def("failed", &tnd::server::Server::failed,
           "True when serving stopped because the engine died, not because a "
           "stop was requested. The caller exits non-zero on true.");
}
