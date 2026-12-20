#ifndef TND_SERVER_SERVE_LOOP_H
#define TND_SERVER_SERVE_LOOP_H

// Single-driver continuous-batching ServeLoop for the TND C++ OpenAI server.
//
//
// One ServeLoop owns one EngineCore and runs the continuous-batching step loop
// on a single driver thread. HTTP worker threads are producers only: submit()
// enqueues a request and assigns it a monotonically increasing req_id; the
// driver pops the queue, admits to the engine, runs step_initial_raw /
// step_raw, fans the sampled tokens out through per-request RequestSinks via an
// IncrementalDetokenizer, and retires finished requests. All EngineCore
// mutation is on the driver thread; the only cross-thread state is the admit
// queue, the cancel set, and the idle condvar (all mutex-guarded).
//
// Per-row sampling: requests with different sampling settings share a step.
// Each step hands the forward one RowSampling (forward_bridge.h) holding every
// row's own temperature, top_p, top_k, min_p, ignore_eos and seed, plus a
// `uniform` flag that is true when every row shares the sampling settings. A
// uniform step is sampled exactly as before (one SamplingParams, CUDA graph
// included); a mixed step is sampled per row. There is no cohort gate: no
// request waits for another request's settings to drain.
//
// GPU-free: EngineCore is host-only and the forward + decode crossings are
// injected std::function callbacks, so the whole loop compiles and runs
// host-only. No pybind, no torch, no httplib in this translation unit.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "csrc/core/batch_assembler.h"
#include "csrc/core/engine_core.h"
#include "csrc/core/scheduler_core.h"
#include "csrc/distributed/convoy_coordinator.h"
// RankContext + the NativePlacement seam. Both are host-only and vendor-free
// (csrc/distributed/rank_context.h includes only rank_mesh.h + the standard
// library; native_placement.h adds <mutex>), so they compile into the CUDA-free
// tnd_server_engine / tnd_paged_core targets unchanged. The CUDA/hwloc work
// lives behind NativePlacement's function pointers, never in this TU.
#include "csrc/distributed/native_placement.h"
#include "csrc/server/detokenizer.h"
#include "csrc/server/engine_metrics_page.h"
#include "csrc/server/prom_render.h"
#include "csrc/server/autotune.h"
#include "csrc/server/request_ctx.h"
#include "csrc/server/nb_log.h"
#include "csrc/server/window_stats.h"
#include "csrc/server/forward_bridge.h"
#include "csrc/server/openai_schema.h"
#include "csrc/server/sink.h"

namespace tnd {
namespace plugin_host {
class EventBus;   // csrc/plugin_host/events.h
class FaultWatch; // csrc/plugin_host/events.h
} // namespace plugin_host
namespace server {

// Steps this process's serve loop launched (any ServeLoop). The compile log
// (python/tnd/compile_log.py, through _tnd_server.served_step) names the step
// a compile happened in: the convoy's step under EP (tnd::convoy_last_step),
// this count otherwise. One relaxed increment per launched step.
int64_t served_step_count();

struct ServeConfig {
  int num_blocks = 256, block_size = 16, max_num_seqs = 64,
      max_num_tokens = 8192, max_blocks_per_seq = 256, vocab_size = 0;
  bool enable_caching = true; // D-032: prefix caching ON by default (was false;
                              // cascade + spec-decode verify prefill need it)
  int num_spec_tokens = 0;    // #7 spec-decode: K draft tokens per decode step.
                              // 0 = plain decode (default). >0 makes the C++
  // scheduler reserve K+1 positions per verify step.
  // The model's logits width (the LM head's output dimension), which can be
  // larger than vocab_size (= len(tokenizer)): Qwen2.5 has 151,936 logits and
  // 151,665 tokens. 0 = not stated. Read only by grammar_refusal(): the mask
  // kernels take their row stride from the logits width, the host mask from
  // vocab_size, so a grammar is served only when both give the same word count.
  int logits_width = 0;
  // C1: the most blocks the KV pool can ever hold. With KV growth the
  // engine starts with num_blocks mapped and grows up to this; 0 means num_blocks.
  int kv_capacity_blocks = 0;
  // C1: max_blocks_per_seq came from the operator (--max-blocks-per-seq), not from
  // auto-config. Only an explicit cap is checked against the pool at start().
  bool max_blocks_per_seq_explicit = false;
  // The async loop under speculation. python/tnd/serve.py (async_spec_choice) decides and sets it
  // whenever none of its refusals applies, the default under MTP since
  // 2026-11-26 (a model that accepts on the device, K = 1, no EP convoy,
  // TND_ASYNC_SPEC not 0). The field stays false here:
  // Python passes it only when granted, so a caller that does not decide
  // (a test, an older binding) gets the refusal in set_async_forward.
  bool async_spec = false;
  // The model's trash block id (V4ForCausalLM._trash_block), for the async
  // verify rows' block-table column. Read only when async_spec is set.
  int spec_trash_block = -1;
  // Lossless non-greedy speculative verification (csrc/sampling/spec_verify.cu).
  // When true (or when enable_ngram_proposer() is active), admit_one lifts the
  // temperature != 0 refusal in ServerSamplingParams::no_draft_reason so T > 0
  // requests draft and verify via exact one-hot rejection sampling. Default false
  // preserves greedy-only admission for raw-argmax MTP models.
  bool spec_non_greedy_verify = false;
  // Detached async host-tier restore-ahead (TND_KV_HOST_RESTORE_AHEAD, default
  // true when host tier and restore callbacks are active; false restores
  // legacy synchronous in-step restores bit-for-bit).
  bool host_restore_ahead = true;
  int32_t max_restoring_reqs = 0;    // 0 = scheduler default
  int32_t max_restoring_blocks = 0;  // 0 = scheduler default
};

// An admission deadline the client stated (HTTP header X-Request-Deadline-Ms):
// the request must be placed in a step within budget_ms of start_ns, the
// handler's now_ns() stamp. budget_ms == 0 means none was stated, and then
// nothing about the request changes. There is no server default.
struct AdmissionDeadline {
  uint64_t start_ns = 0;
  uint64_t budget_ms = 0;
  bool stated() const { return budget_ms != 0; }
  uint64_t at_ns() const { return start_ns + budget_ms * 1000000ull; }
};

// Outcome of a submit. id is 0 and accepted is false when the loop refused the
// request because acceptance had already closed; nothing was enqueued and no
// ReqState exists, so the caller owns that request's one terminal.
//
// refused is true when the loop is accepting but the queue is full: the
// waiting set is at the queue cap, or this request stated a deadline the queue
// cannot meet (see ServeLoop::submit). `refusal` then holds the numbers for
// the 503. accepted is false in that case too.
struct SubmitResult {
  uint64_t id = 0;
  bool accepted = false;
  bool refused = false;
  QueueRefusal refusal;
};

// The KV admission default for names left unset (TND_LPM_SCHEDULING,
// TND_KV_FIT_CAP, TND_KV_FIT_CAP_LINGER): true when prefix caching is on and
// this engine owns its KV pool and its waiting queue alone, i.e. no EP convoy
// attaches (tnd::convoy_env_present) and TND_TP_WORLD_SIZE is unset or <= 1.
// Then the ServeLoop runs LPM admission, the fit cap and a
// kKvAdmissionAutoLingerSteps linger. python/tnd/serve.py
// (resolve_kv_admission_auto) applies the same rule and publishes the result.
constexpr long kKvAdmissionAutoLingerSteps = 1;
bool kv_admission_auto_on(bool enable_caching);

// The queue cap: the most requests that may wait without ever having been
// placed.
//   max(max_num_seqs, (num_total_blocks + host_block_slots) / blocks_per_session)
// The second term is the number of sessions the GPU KV pool plus the host tier
// hold at blocks_per_session (queue_session_blocks) each. host_block_slots is
// TND_KV_HOST_SLOTS (0 with no host tier), counted whether the tier is on or
// armed on demand, as Python counts it. max_num_seqs is the floor: one more
// full batch may always wait behind the running one. Counting requests and not
// prompt tokens is UNMEASURED.
int64_t queue_cap_sessions(int max_num_seqs, int64_t num_total_blocks, int64_t host_block_slots,
                           int64_t blocks_per_session);

// The KV blocks one session is counted at in the queue cap:
//   - observed_blocks > 0: the mean length of the conversations that came back
//     (KvDemand), in blocks;
//   - else the GPU pool's share per running row, num_total_blocks / max_num_seqs.
// At least 1, at most max_blocks_per_seq (when that is positive). Counting every
// session at max_blocks_per_seq refused sessions that fit
// (2x B300, 2026-12-11), 8,192 blocks against ~1,600 real ones, a cap of 128 for
// 256 sessions a rank, 130,251 of 132,216 requests answered 503. The share per
// row as the length before any conversation returns is UNMEASURED.
int64_t queue_session_blocks(int max_num_seqs, int64_t num_total_blocks, int max_blocks_per_seq,
                             int64_t observed_blocks);

// The HTTP worker pool's size: TND_SERVER_HTTP_THREADS, else 256. The HTTP
// server builds its pool with it and the queue cap is bounded by it.
int64_t http_worker_threads();

// Workers the queue cap leaves free for /health, /metrics and the other
// control endpoints: python/tnd/serve.py _HTTP_CONTROL_HEADROOM.
constexpr int64_t kHttpControlWorkers = 8;

// `cap` bounded by the HTTP pool. Every running or waiting request holds one
// worker, so a cap above http_threads - max_num_seqs - kHttpControlWorkers would
// let waiting requests take the workers /health needs; the router then marks the
// server down. Never below `cap_at_longest`, the cap with
// every session at max_blocks_per_seq: a request that rule admitted is admitted.
int64_t queue_cap_within_http(int64_t cap, int64_t cap_at_longest, int64_t http_threads,
                              int max_num_seqs);

// The KV blocks a waiting request counts for in submit's pool check:
// ceil((prompt_tokens + max_new_tokens) / block_size), at most
// max_blocks_per_seq (a request past it is refused later, at placement).
// max_new_tokens <= 0 (no limit stated) counts max_blocks_per_seq.
int64_t queue_blocks_for(int64_t prompt_tokens, int64_t max_new_tokens, int block_size,
                         int max_blocks_per_seq);

// Depth-cap arithmetic used by ServeLoop::recover_forward_oom_:
// depth_cap_fit: the measured fit fraction when it lies in [0.5, 0.9], else 0.5.
double depth_cap_fit(double measured);
// depth_cap_bucket: `start` rounded down to a power of two; 0 stays 0.
int32_t depth_cap_bucket(int32_t start);
// depth_cap_rows: prompt_rows x depth_cap_fit(measured_fit), rounded down to a
// multiple of block_size, not below floor_rows.
int32_t depth_cap_rows(int64_t prompt_rows, double measured_fit, int32_t block_size,
                       int32_t floor_rows);

class ServeLoop {
public:
  // metrics is non-owning and may be null (no metrics page). It outlives the
  // loop: Server declares it before loop_.
  ServeLoop(ServeConfig cfg, ForwardSampleFn forward, DecodeFn decode,
            EngineMetricsPage *metrics = nullptr);
  ~ServeLoop();

  // Producer side (thread-safe): enqueue a request, return its assigned id.
  // A request that states a deadline is refused here, and nothing is enqueued,
  // when the predicted wait exceeds the time left to that deadline:
  //   predicted wait = never_placed_ x admit_interval_ns_
  // (the requests ahead times the measured mean time per admission). That rule
  // refuses no request before the loop has measured one admission.
  // Any request, deadline or not, is refused when the waiting requests fill
  // the KV pool: never_placed_ has reached queue_cap() and the blocks they
  // need (never_placed_blocks_) plus this request's (queue_blocks_for) pass
  // the pool (GPU blocks + host tier slots). Short requests can wait many
  // more than queue_cap(); full-length ones exactly queue_cap(). A request
  // that fits is never refused for the queue's length.
  // stop_strings are threaded into the per-request IncrementalDetokenizer
  // (§4.6). The 3-arg overload (no stop strings) keeps the Phase-2 test valid.
  // handler_entry_ns is the caller's now_ns() stamp taken as the first
  // statement of its HTTP callback, and is 0 when metrics recording is off.
  //
  // ctx is the request context (include/tnd/plugin/request.h), copied here; null
  // is the zero context. Its cache_key reaches the scheduler as extra_key_lo
  // (bytes 0-7) and extra_key_hi (bytes 8-15), little-endian, so two requests
  // with different keys never share a cached prefix.
  // The request's id: when ctx->req_id is not 0 the request keeps that id, and
  // it MUST come from reserve_req_id() of this loop. Otherwise submit takes the
  // next id itself. Either way SubmitResult.id is the id and the stored context
  // carries it.
  SubmitResult submit(std::vector<int32_t> prompt_tokens,
                      ServerSamplingParams sp,
                      std::vector<std::string> stop_strings,
                      std::shared_ptr<RequestSink> sink,
                      uint64_t handler_entry_ns = 0,
                      AdmissionDeadline deadline = {},
                      std::shared_ptr<tnd::GrammarState> grammar = nullptr,
                      const tnd_request_ctx *ctx = nullptr);
  // grammar (structured output): the request's compiled grammar, or
  // null. The caller compiled it off the driver thread and checked
  // grammar_refusal() first; submit itself does not check.

  // Empty when this server can apply a token mask to the rows that sample.
  // Otherwise the reason it cannot, fixed at construction: speculative
  // decoding, tensor parallelism, the EP convoy, or a logits width whose mask
  // stride differs from the host mask's. The HTTP layer answers a request that
  // carries a grammar with 400 and this text.
  const std::string &grammar_refusal() const { return grammar_refusal_; }
  // Bits per row of the token mask the engine assembles (ServeConfig::vocab_size).
  int mask_vocab_size() const { return cfg_.vocab_size; }
  // Empty when a request of `prompt_tokens` tokens and `max_new_tokens` output
  // tokens fits this engine. Otherwise the reason it never can: prompt plus
  // output past the per-sequence capacity (max_blocks_per_seq x block_size),
  // or past the KV pool's ceiling (the blocks mapped now plus what KV growth
  // may still map, EngineCore::kv_pool_ceiling_blocks;), or, under
  // atomic prefill, past what one step holds. admit_pending refuses such a
  // request with "prompt_too_long"; the HTTP handlers call this before submit
  // and answer 400 with the text. The pool ceiling only falls once
  // growth stops, so the later check refuses whatever the earlier one did.
  // Thread-safe.
  std::string length_refusal(int64_t prompt_tokens, int max_new_tokens) const;

  SubmitResult submit(std::vector<int32_t> prompt_tokens,
                      ServerSamplingParams sp,
                      std::shared_ptr<RequestSink> sink,
                      uint64_t handler_entry_ns = 0,
                      AdmissionDeadline deadline = {},
                      const tnd_request_ctx *ctx = nullptr) {
    return submit(std::move(prompt_tokens), std::move(sp), {}, std::move(sink),
                  handler_entry_ns, deadline, nullptr, ctx);
  }
  // Takes the next request id now, before the request is submitted, and returns
  // it (never 0). The HTTP server calls it when an ADMISSION provider is loaded:
  // the provider's first `admit` must see the id the request keeps for life
  // (include/tnd/plugin/admission.h), and that call runs before the body is
  // parsed. Hand the id to submit in ctx->req_id. An id that is reserved and
  // never submitted is skipped; ids are unique, not dense. HTTP worker thread;
  // takes mu_ once. The driver step never calls it.
  uint64_t reserve_req_id();
  // The row cap of one step, as configured. Read once at server start to size the
  // EVENTS queues (http_server.cpp); the driver step never calls it.
  int max_num_seqs() const { return cfg_.max_num_seqs; }
  // The fault sources this process reports on (ABI events.h, "Faults"): its one
  // driver thread. The driver records a failure in the one slot of its fault
  // hand-off and the watchdog writes the FAULT record. Sizes the FAULT share
  // (2 x this) at server start; a share is allocated only for a subscriber.
  static constexpr uint32_t kFaultSources = 1;
  void request_abort(
      uint64_t req_id); // sets a cancel flag; driver calls engine.abort
  void start();         // launch the driver thread
  void stop();          // signal + join the driver thread (idempotent)

  // Drain: refuse new requests and keep serving the ones already accepted.
  // submit() then answers as it does for a closed loop; the driver, its wait
  // and every step run exactly as before. One-way: stop() ends it. Returns
  // false, and changes nothing, under the EP convoy (ranks leave together, so
  // one rank cannot keep stepping) and when acceptance is not open. The caller
  // (HttpServer::begin_drain) waits for the open responses, not this loop.
  bool begin_drain();
  bool draining() const { return draining_.load(std::memory_order_acquire); }
  // Sleep: the reverse of
  // begin_drain. Takes requests again; false when acceptance is closed (stop).
  bool end_drain();
  // Sleep: true once the driver sits in its idle park with nothing queued,
  // running, in flight on the GPU or waiting to collect, or when the driver is
  // not running; false when `cap` passed first. Call after begin_drain and the
  // HTTP side's wait: then nothing can leave the park but a cancellation, which
  // finds no request and parks again.
  bool wait_parked(std::chrono::milliseconds cap);
  // False under the EP convoy. For the owner's start-up line.
  bool drain_supported() const { return convoy_ == nullptr; }

  // Unrecoverable-driver-failure hook. The loop can close acceptance and drain
  // by itself, but it does not own the HTTP accept loop — without this the
  // socket would stay bound after the driver died and every new connection
  // would get a refusal (or, before acceptance closed, hang forever). The owner
  // (Server) installs a callback that stops the HTTP server, which unblocks
  // listen() and lets the normal shutdown path run. Called at most once, on the
  // driver thread. MUST be installed before start().
  void set_fatal_handler(std::function<void()> fn) {
    on_fatal_ = std::move(fn);
  }
  // Decode that keeps special tokens, for a request whose
  // sp.skip_special_tokens is false. The constructor's DecodeFn serves every
  // other request. Unset: every request uses the constructor's DecodeFn.
  // MUST be installed before start().
  void set_keep_special_decode(DecodeFn fn) { decode_keep_special_ = std::move(fn); }
  // Per-request streaming decode (detokenizer.h, DecodeStreamFns). When set
  // and it returns a stream, the request's detokenizer runs in stream mode;
  // otherwise it uses the window DecodeFn above. MUST be installed before
  // start().
  void set_decode_stream_factory(DecodeStreamFactory fn) {
    decode_stream_factory_ = std::move(fn);
  }
  // True once the driver has stopped because of such a failure (as opposed to a
  // requested stop). The process must exit non-zero in that case so a service
  // manager restarts it rather than recording a clean stop.
  bool fatal() const { return fatal_.load(std::memory_order_acquire); }

  // Attach the CUDA-graph planner (graph_planner.h): every batch the engine
  // assembles carries its plan. Call before start(); the caller keeps it alive.
  // Under the EP convoy rank 0's coordinator answers each decode-only round
  // from this planner's table (convoy wire v5), and every rank maps the answer
  // to its own recordings (convoy_edge).
  // Convoy steps that got no plan because this rank records none of rank 0's
  // one-forward answer (convoy_edge). Read after the driver stops.
  int64_t convoy_plan_misses() const { return convoy_plan_misses_; }
  // Wire v6: the group's prompt-row cap this rank's next schedule takes (0 =
  // none) and how many times it changed.
  int32_t convoy_group_prompt_cap() const { return convoy_group_prompt_cap_; }
  int64_t convoy_group_prompt_changes() const { return convoy_group_prompt_changes_; }
  // Rows of the batch past max_num_seqs the convoy's pad rows may take
  // (EngineCore::reserve_convoy_pad_rows); 0 off the convoy and in a convoy
  // world of 1. The scheduler still runs max_num_seqs requests.
  int32_t convoy_pad_rows() const { return convoy_pad_rows_; }
  // Rows one batch holds (EngineCore::batch_rows): the size of every per-row
  // output array here, and the bound is_pad_req_id is called with.
  int32_t batch_rows() const { return batch_rows_; }
  // Convoy wire v7:
  // rank 0 prices each convoy step's lockstep route from its own timed steps
  // (tnd::LockstepRoutePrice) and every rank reads the answer on the convoy
  // response. `static_max_tokens` is the token rule before prices exist (the
  // model's lockstep_ragged_max_step_tokens). Call before start(). Returns true
  // on rank 0 of a convoy (the price is attached and this loop times its steps),
  // false on another rank or without a convoy.
  bool set_lockstep_route(int32_t static_max_tokens) {
    if (convoy_ == nullptr || !convoy_->enable_lockstep_route(static_max_tokens))
      return false;
    route_timing_.store(true, std::memory_order_release);
    return true;
  }
  // The served-step warm's measured wall time, in ms: this rank's heartbeat sends it, and rank 0's
  // coordinator fails a round whose missing ranks all go without progress for
  // max(the start-up budget, 2x the longer of the largest such seed and the
  // slowest step) (tnd::convoy_stall_bound_ms). Returns false without a convoy.
  bool set_convoy_busy_seed_ms(int64_t ms) {
    if (convoy_ == nullptr)
      return false;
    convoy_->set_busy_seed_ms(ms);
    return true;
  }
  // Rank 0's price after start (nullptr: none). For tests and the exit line.
  const tnd::LockstepRoutePrice* lockstep_price() const {
    return convoy_ != nullptr ? convoy_->lockstep_price() : nullptr;
  }
  // EngineCore::set_pad_decode_rows. Before start(). The convoy report reads
  // the same flag (convoy_edge, ep_row_shape.h).
  void set_pad_decode_rows(bool on) {
    engine_.set_pad_decode_rows(on);
    pad_decode_rows_ = on;
  }
  void set_graph_planner(tnd::graphs::GraphPlanner* p) {
    engine_.set_graph_planner(p);
    planner_ = p;
    if (convoy_ != nullptr)
      convoy_->set_graph_planner(p);
  }

  // Install the per-process rank context + the native placement seam, BEFORE
  // start(). Default (never called) is the CPU-only path: a null context and an
  // inactive placement, so driver_main() binds nothing and behaviour is
  // byte-identical to pre-RDMA.
  //
  // The placement is a POD pair of function pointers (a snapshot of the
  // process-wide slot that Server read), and the context is shared with the
  // Python worker so one mesh parse serves the whole process. The DRIVER thread
  // is the thread that must be bound: it runs the engine and is the thread
  // tp_group.h / ep_dispatcher.cpp observe via cudaGetDevice. Binding therefore
  // happens at the top of driver_main(), not on the Python calling thread.
  void set_rank_context(std::shared_ptr<tnd::distributed::RankContext> ctx,
                        tnd::distributed::NativePlacement placement) {
    rank_ctx_ = std::move(ctx);
    placement_ = placement;
  }

  // Drop the injected forward_/decode_ callbacks. These std::functions capture
  // Python objects (py::object/py::dict/py::array inside the forward bridge);
  // destroying them decrements Python refcounts, which MUST happen with the GIL
  // held. The pybind owner (Server) calls this under py::gil_scoped_acquire on
  // shutdown so the captured Python objects are released exactly once, under
  // the GIL — instead of at arbitrary ~ServeLoop member-teardown time when no
  // GIL is held, which corrupts the Python heap ("double free or corruption").
  // The driver thread MUST already be joined (call stop() first). Idempotent.
  void release_callbacks();
  int num_running() const;
  int num_waiting() const;
  // The gauge values now, for a scrape of a process that records into a private
  // page (GET /metrics). Any thread: mu_ for the admit queue, then the engine's
  // own lock inside each engine accessor. No write.
  LiveGauges live_gauges() const;
  // Capacity forwarders. engine_ is private, and Server needs the pair to
  // publish it into the metrics page before readiness (§1.5 step 13a).
  int32_t num_total_blocks() const;
  int32_t num_free_blocks() const;
  struct RouterSnapshot {
    int64_t seats, host_seats, kv_free_blocks, host_free_blocks, waiting, conversations;
  };
  // Host tier slots are KV blocks, not conversations: free_blocks * block_tokens
  // tokens hold floor(that / conversation_tokens) conversations. Pure so the
  // multi-block case is testable without a host tier.
  static int64_t host_seats_from_blocks(int64_t free_blocks, int64_t block_tokens,
                                        int64_t conversation_tokens);
  // Individual relaxed observations; fields may come from adjacent steps.
  RouterSnapshot router_snapshot() const {
    return {router_snapshot_.seats.load(std::memory_order_relaxed),
            router_snapshot_.host_seats.load(std::memory_order_relaxed),
            router_snapshot_.kv_free_blocks.load(std::memory_order_relaxed),
            router_snapshot_.host_free_blocks.load(std::memory_order_relaxed),
            router_snapshot_.waiting.load(std::memory_order_relaxed),
            router_snapshot_.conversations.load(std::memory_order_relaxed)};
  }
  EngineCore::MetricsSnapshot engine_metrics_snapshot() const {
    return engine_.metrics_snapshot();
  }
  // F4.3's host-hit prices and the block size, for /health (0 = unmeasured).
  double host_restore_cost() const { return engine_.host_restore_cost(); }
  double prefill_us_per_token() const { return engine_.prefill_us_per_token(); }
  int32_t block_tokens() const { return cfg_.block_size; }
  // The /metrics engine counters (F6): one observation, no rendering here.
  EnginePromSnapshot engine_prom_snapshot() const {
    const EngineCore::KvCounters k = engine_.kv_counters();
    EnginePromSnapshot e;
    e.kv_host_spilled = k.host.spilled;
    e.kv_host_restored = k.host.restored;
    e.kv_host_hits = k.host.host_hits;
    e.kv_host_evictions = k.host.host_evictions;
    e.kv_host_dropped = k.host.dropped_no_slot;
    e.kv_host_plane_spilled = k.host.plane_spilled;
    e.kv_host_plane_spill_present = k.host.plane_spill_present;
    e.kv_host_plane_dropped_gate = k.host.plane_dropped_gate;
    e.kv_host_plane_dropped_bound = k.host.plane_dropped_bound;
    // plane_dropped counts all three reasons (BlockManager::host_spill_plane).
    e.kv_host_plane_dropped_no_slot =
        k.host.plane_dropped - k.host.plane_dropped_gate - k.host.plane_dropped_bound;
    e.kv_host_plane_live_kept = k.host.plane_live_kept;
    e.kv_host_plane_interior_copied = k.host.plane_interior_copied;
    e.kv_host_plane_interior_skipped = k.host.plane_interior_skipped;
    e.kv_host_plane_slots_retired = k.host.plane_slots_retired;
    e.kv_host_plane_evictions = k.host.plane_host_evictions;
    e.kv_host_plane_evictions_reuse_first = k.host.plane_host_evictions_reuse_first;
    e.kv_host_plane_restored = k.host.plane_restored;
    e.kv_host_plane_restore_failed = k.host.plane_restore_failed;
    e.kv_host_plane_unsaved_skipped = k.host.plane_unsaved_skipped;
    e.preemptions = preemptions();
    e.kv_fit_cap_refusals = static_cast<uint64_t>(k.fit_cap_refusals);
    e.kv_stay_drops = static_cast<uint64_t>(k.stay_drops);
    e.lpm_reorders = static_cast<uint64_t>(k.lpm_reorders);
    e.kv_seats = router_snapshot().seats;
    e.kv_evictions = k.evictions;
    return e;
  }
  // The /metrics counters the page has no word for (prom_render.h LoopCounters).
  // Relaxed loads; allocates only the per-position vector, on the scrape thread.
  LoopCounters loop_counters() const;
  // KV growth. The
  // model runner calls these from inside the forward callback, which runs
  // outside every engine call, so the engine lock is free on this thread.
  // A pool that grew holds more sessions, so the queue cap is recomputed.
  bool grow_kv_blocks(int32_t new_num_blocks);
  // The queue cap in force (queue_cap_sessions) and the count it bounds.
  int64_t queue_cap() const { return queue_cap_.load(std::memory_order_relaxed); }
  int64_t num_never_placed() const { return never_placed_.load(std::memory_order_relaxed); }
  // Drop every cached prefix that no request holds (EngineCore::reset_prefix_cache,
  // under the engine lock). For A/B runs: each cell starts from an empty cache.
  // With the host tier on, the tier's counters so far are logged first, so a
  // benchmark that resets before each cell reads per-cell copies from the log.
  void reset_prefix_cache() {
    note_host_tier_counters("before a prefix-cache reset");
    engine_.reset_prefix_cache();
  }
  // One line of the host tier's cumulative counters and the spill gate's
  // state (nothing with the tier off).
  void note_host_tier_counters(const char *when);
  // Host tier: the runner's measured restore time per block
  // (python/tnd/kv_host_tier.py, KVHostTier.restore_cost_us). Called from
  // the forward callback like grow_kv_blocks; takes the engine lock.
  void set_host_restore_cost(double us_per_block) { engine_.set_host_restore_cost(us_per_block); }
  // Host tier: the host time a spilled block adds on the step path, measured
  // by the runner (KVHostTier.spill_cost_us); the spill gate logs it and does
  // not price it. Same calling rules.
  void set_host_spill_cost(double us_per_block) { engine_.set_host_spill_cost(us_per_block); }
  // Detached async host-tier restore-ahead callbacks (non-blocking poll before
  // schedule and non-blocking enqueue after forward launch). Call before
  // start(). Returns true when restore-ahead is active on this loop.
  bool set_host_restore_fns(HostRestoreFns fns);
  bool host_restore_ahead() const { return engine_.host_restore_ahead(); }
  int32_t num_restoring() const { return engine_.num_restoring(); }
  // The KV eviction the engine runs: TND_KV_EVICTION* as read at construction.
  std::string kv_eviction_policy() const { return engine_.eviction_policy(); }
  double kv_eviction_half_life() const { return engine_.eviction_half_life(); }
  bool kv_eviction_depth() const { return engine_.eviction_depth(); }
  // Admission knobs (TND_KV_FIT_CAP*, TND_LPM_AGE_STEPS, TND_LPM_HOLD) as read
  // at construction.
  bool kv_fit_cap() const { return engine_.fit_cap(); }
  bool lpm_scheduling() const { return engine_.lpm_scheduling_enabled(); }
  int32_t kv_fit_cap_linger_steps() const { return engine_.fit_cap_linger_steps(); }
  int32_t lpm_age_steps() const { return engine_.lpm_age_steps(); }
  bool lpm_hold() const { return engine_.lpm_hold(); }
  // Stay set (TND_KV_STAY_SET, TND_KV_STAY_ROUNDS).
  bool kv_stay_set() const { return engine_.kv_stay_set(); }
  void set_prefill_memory_cap(int32_t rows) { engine_.set_prefill_memory_cap(rows); }
  // The prompt budget per step from the memory the KV pool leaves
  // (EngineCore::set_prompt_memory_ladder). Called like set_prefill_memory_cap.
  void set_prompt_memory_ladder(std::vector<std::pair<int32_t, int64_t>> rungs,
                                int32_t floor_rows) {
    engine_.set_prompt_memory_ladder(std::move(rungs), floor_rows);
  }
  void set_prompt_memory_room(int64_t headroom, int64_t block_bytes, int64_t grow_room,
                              int64_t grow_chunk, int64_t reserve = 0) {
    engine_.set_prompt_memory_room(headroom, block_bytes, grow_room, grow_chunk, reserve);
  }
  std::pair<int32_t, int32_t> prompt_memory_decision() const {
    return engine_.prompt_memory_decision();
  }
  // Request slots for a model that keeps state per request
  // (EngineCore::set_request_slots). Call before start().
  void set_request_slots(bool enable) { engine_.set_request_slots(enable); }
  // Slot owner table in every batch (EngineCore::set_slot_owner_table).
  // Call before start().
  void set_slot_owner_table(bool enable) { engine_.set_slot_owner_table(enable); }
  // Window ring for a model whose window layers keep only their last window
  // of KV (EngineCore::set_window_ring). Call before start(). Returns R.
  int32_t set_window_ring(int32_t window_tokens, int32_t max_step_tokens,
                          int32_t window_layers) {
    return engine_.set_window_ring(window_tokens, max_step_tokens, window_layers);
  }
  // State checkpoint planes of a hybrid model (EngineCore::set_state_checkpoints,
  //). set_state_checkpoints: call before start; 0 keeps them off.
  // The other three are called by the model from forward_cb. step_once and
  // step_once_async hold no lock while forward_ runs (engine_mu_ is taken and
  // released inside each engine_ step call, and mu_ is taken only after the
  // forward returns), so the EngineCore wrappers' engine_mu_ is free there:
  // no self-deadlock, and a call serialises against admission only for its own
  // duration. They add nothing to the step path.
  void set_state_checkpoints(int32_t num_planes) { engine_.set_state_checkpoints(num_planes); }
  int32_t checkpoint_block(int32_t req_idx, int32_t num_tokens, bool turn_end) {
    return engine_.checkpoint_block(req_idx, num_tokens, turn_end);
  }
  int32_t restore_checkpoint(int32_t req_idx, int32_t num_tokens) {
    return engine_.restore_checkpoint(req_idx, num_tokens);
  }
  bool release_checkpoint(int32_t req_idx, int32_t num_tokens) {
    return engine_.release_checkpoint(req_idx, num_tokens);
  }
  bool state_checkpoints_enabled() const { return engine_.state_checkpoints_enabled(); }
  // Model-agnostic C++ n-gram speculative proposer + online adaptive-K
  // governor (Track C PR 1). Off by default; call before start().
  // Clamps max_spec_tokens against cfg_.num_spec_tokens when positive so upper
  // governor alpha positions are never left permanently unobserved.
  void enable_ngram_proposer(int32_t min_ngram = 1, int32_t max_ngram = 4,
                             int32_t max_spec_tokens = 4,
                             int32_t slot_table_entries = 16384,
                             bool shared_pool_enabled = false,
                             int32_t shared_pool_entries = 65536,
                             bool governor_enabled = true) {
    int32_t eff_k =
        max_spec_tokens > 0 ? max_spec_tokens : cfg_.num_spec_tokens;
    if (cfg_.num_spec_tokens > 0)
      eff_k = std::min(eff_k, cfg_.num_spec_tokens);
    engine_.enable_ngram_proposer(min_ngram, max_ngram, eff_k,
                                  slot_table_entries, shared_pool_enabled,
                                  shared_pool_entries, governor_enabled);
    cpp_spec_proposer_.store(true, std::memory_order_release);
  }
  void disable_ngram_proposer() {
    engine_.disable_ngram_proposer();
    cpp_spec_proposer_.store(false, std::memory_order_release);
  }
  bool ngram_proposer_enabled() const { return engine_.ngram_proposer_enabled(); }
  // Enable or query lossless non-greedy speculative verification admission
  // (lifting T != 0 refusal in ServerSamplingParams::no_draft_reason). Automatically
  // active whenever the C++ n-gram proposer is enabled.
  void set_spec_non_greedy_verify(bool enable) {
    spec_non_greedy_verify_.store(enable, std::memory_order_release);
  }
  bool spec_non_greedy_verify_enabled() const {
    return spec_non_greedy_verify_.load(std::memory_order_acquire) ||
           cpp_spec_proposer_.load(std::memory_order_acquire);
  }
  NgramSuffixProposer::Stats spec_proposer_stats() const {
    return engine_.spec_proposer_stats();
  }
  SpecBudgetGovernor::Stats spec_governor_stats() const {
    return engine_.spec_governor_stats();
  }
  // A model runner that found a state restore it cannot satisfy rewinds the rows
  // (EngineCore::undo_failed_rows), from forward_cb, BEFORE the forward of the
  // step that holds them; the runner drops those rows from the step's output.
  // The call only records the rows (any thread, undo_mu_). The driver applies
  // them in apply_pending_undos_: after the forward returns and before the fold
  // (synchronous), or after step k-1 is collected and folded and before step
  // k+1 is scheduled (async). A direct engine call here would run while step k-1
  // is still unfolded in the async loop, the order recover_forward_oom_ avoids by
  // collecting first. Throws std::invalid_argument for n < 0 or a null array.
  void undo_failed_rows(const uint64_t *req_ids, const int32_t *num_tokens,
                        const uint8_t *requeue, int32_t n);
  // The per-request token counters. Thread-safe.
  WindowStats &window_stats() { return window_stats_; }
  const WindowStats &window_stats() const { return window_stats_; }
  // TEST-ONLY: run the step loop synchronously (no thread) until idle or
  // max_steps.
  void run_until_drained_for_test(int max_steps);
  // TEST-ONLY: one driver iteration, the same calls driver_main makes on its
  // thread (admit, cancel, expire, step, publish gauges, autotune tick), minus
  // the idle park. The step-2 gate (scripts/plugin_abi/step_gate.sh) counts the
  // instructions of this call. Returns what step_once scheduled.
  int32_t run_iteration_for_test();
  // TEST-ONLY: true when nothing is scheduled, running, waiting or in flight.
  bool idle_for_test() const;
  // TEST-ONLY: the next convoy assemble with T_group > 0 pads to `tokens`
  // instead of the agreed T_group, once. A target below the batch's real tokens
  // under pad mode trips the assembler's width check (a report that left the
  // dead positions out), so a test reaches the failed-assemble path through
  // the real tripwire. Never called in production (0 = off). A plain int read
  // by the driver: set it before the driver thread starts, or from the thread
  // that drives the loop (run_iteration_for_test).
  void force_next_convoy_pad_target_for_test(int32_t tokens) {
    convoy_pad_target_for_test_ = tokens;
  }
  // Step-time samples sent to the scheduler's prefill budget model (L2), and
  // whether the ITL target is in force.
  int64_t prefill_step_samples() const {
    return prefill_samples_sent_.load(std::memory_order_relaxed);
  }
  // The prefill tokens of those samples, summed (async loop).
  int64_t prefill_step_sample_tokens() const {
    return prefill_sample_tokens_sent_.load(std::memory_order_relaxed);
  }
  // The same two for the synchronous loop.
  int64_t sync_prefill_step_samples() const {
    return sync_prefill_samples_.load(std::memory_order_relaxed);
  }
  int64_t sync_prefill_step_sample_tokens() const {
    return sync_prefill_sample_tokens_.load(std::memory_order_relaxed);
  }
  // Steps that gave the model no sample, both loops: under pad mode on the
  // convoy, a rank with no prompt row and convoy pads that cannot tell a
  // peer's prompt round from a pairs-only round (sample_prompt_tokens_).
  int64_t prefill_step_samples_skipped() const {
    return prefill_samples_skipped_.load(std::memory_order_relaxed);
  }
  double prefill_itl_target_ms() const { return engine_.prefill_itl_target_ms(); }
  // Requests preempted since the loop was built (note_preemptions()).
  uint64_t preemptions() const {
    return preempted_total_.load(std::memory_order_relaxed);
  }
  // Forward out-of-memory recovery:
  // steps whose forward raised ForwardOutOfMemory, rows put back in the waiting
  // queue (a request's first out-of-memory), rows failed with error_code="oom"
  // (its second). The server keeps serving through all of them.
  uint64_t forward_oom_events() const { return oom_events_.load(std::memory_order_relaxed); }
  uint64_t forward_oom_requeued_rows() const {
    return oom_requeued_rows_.load(std::memory_order_relaxed);
  }
  uint64_t forward_oom_failed_rows() const {
    return oom_failed_rows_.load(std::memory_order_relaxed);
  }
  // The three counters as Prometheus text, appended to GET /metrics.
  std::string oom_prometheus() const;
  // The prompt-row cap in force after an out-of-memory (0 = none).
  int32_t oom_prefill_cap() const { return engine_.oom_prefill_cap(); }
  // Prompt rows per step capped by context depth:
  // learned after
  // an out-of-memory, or seeded by tnd.serve at load. Before start() or
  // between steps (the engine lock serializes it with schedule()).
  void learn_prefill_depth_cap(int32_t ctx_from, int32_t rows) {
    engine_.learn_prefill_depth_cap(ctx_from, rows);
  }
  int32_t prefill_rows_cap_at(int32_t start_ctx) const {
    return engine_.prefill_rows_cap_at(start_ctx);
  }
  std::vector<SchedulerCore::PrefillDepthCap> prefill_depth_caps() const {
    return engine_.prefill_depth_caps();
  }
  // TND_OOM_DEPTH_CAP as read at construction (default on).
  bool oom_depth_cap() const { return oom_depth_cap_; }
  // TEST-ONLY: open acceptance without launching the driver thread. start()
  // does this in production; the synchronous test path above submits before it
  // runs, so it needs acceptance opened first.
  void open_for_test();
  // C1: throws std::invalid_argument when an explicit per-sequence
  // cap (max_blocks_per_seq x block_size) is larger than the whole KV pool, so
  // no sequence that long could ever be served. A derived cap is never checked.
  // start() calls it first; Server::serve calls it before readiness.
  void check_seq_capacity() const;
  // TEST-ONLY: outputs the scheduler fold received for no live request. A
  // convoy pad row that reached the fold would count here.
  int64_t stale_frames_dropped_for_test() const {
    return engine_.stale_frames_dropped();
  }
  // TEST-ONLY: rows the scheduler held back behind a verify frame because the
  // request was below its EOS floor (SchedulerCore::num_eos_floor_waits).
  int64_t eos_floor_waits_for_test() const { return engine_.eos_floor_waits(); }
  // Stats, driver thread: EOS-cut rows the async loop marked for rollback (the
  // request kept running on the row's spec slot) and dropped (it had finished,
  // been aborted or lost the slot), mark_surviving_cuts_. No log line prints
  // them: the loop has no speculation stats line (that is serve.py SpecStats).
  int64_t spec_cut_marks() const { return spec_cut_marked_; }
  int64_t spec_cut_drops() const { return spec_cut_dropped_; }
  // TEST-ONLY: requests finished while a row of theirs was still in flight and
  // not yet drained (SchedulerCore::num_finishing).
  int32_t num_finishing_for_test() const { return engine_.num_finishing(); }
  // TEST-ONLY: blocks the KV stay set pins for finished conversations
  // (SchedulerCore::stay_set_stats().pinned_blocks).
  int64_t stay_pinned_blocks_for_test() const {
    return engine_.stay_set_stats().pinned_blocks;
  }

  // Async serve loop (TND_ASYNC_SCHED=1): launch step k+1 before collecting
  // step k, so the GPU does not wait for the host between steps. Call before
  // start() / the first step. Refused, with a log line and no change, under
  // speculative decoding (the scheduler's overlap mode asserts on it), unless
  // ServeConfig::async_spec admits it (see spec_async_refusal). Under
  // the EP convoy each rank rendezvouses on step k's shape before launching
  // it, so every rank still runs every step at the group's T_group.
  // Returns whether async mode is now on.
  bool set_async_forward(AsyncForwardFns fns);
  bool async_active() const { return async_on_; }
  // Requests admitted on a speculating server, and those of them admitted with K = 0
  // (admit_one). Both 0 on a server that does not speculate.
  uint64_t spec_admitted() const { return spec_admitted_; }
  uint64_t spec_no_draft() const { return spec_no_draft_; }

  // EARLY COLLECT. Without it a step with
  // prompt rows is launched only after the step in flight is collected
  // ("collected behind", step_once_async), so the GPU idles from the end of
  // that step until the host has launched the prompt step's first kernels, and
  // the prompt step starts with no host lead. With it the prompt step is
  // launched at once and its launcher calls collect_early() from inside the
  // launch, after it has queued some of the step's work: the step in flight is
  // collected, fanned out and folded there, while the GPU still runs it. Only
  // when the step in flight carries prompt rows itself: a decode step in flight
  // is still collected behind (its GPU work ends before the collect point).
  // enable_early_collect() is called once, by a launcher that promises to call
  // collect_early() in every launch (at the latest just before its forward).
  void enable_early_collect() { early_collect_ = true; }
  bool early_collect_enabled() const { return early_collect_; }
  // From inside the async launch callback, on the driver thread: collects the
  // in-flight step when this launch is a prompt step launched without
  // collecting it first. Returns whether it collected; false outside such a
  // launch, or the second time. A failed collect is a fatal forward failure,
  // as on the ordinary path, and the step ends after the launch returns.
  bool collect_early();

private:
  // Pending submission, popped by the driver and turned into an engine request.
  struct Pending {
    uint64_t req_id;
    std::vector<int32_t> tokens;
    ServerSamplingParams sp;
    std::vector<std::string> stop_strings;
    std::shared_ptr<RequestSink> sink;
    uint64_t handler_entry_ns = 0;
    AdmissionDeadline deadline;
    uint64_t submit_ns = 0; // now_ns() at submit
    // KV blocks this request adds to never_placed_blocks_ (queue_blocks_for).
    int64_t queue_blocks = 0;
    std::shared_ptr<tnd::GrammarState> grammar; // null: no structured output
    // The request context, or null for the zero context (no plugin). Frozen after
    // submit. Held behind a pointer: a 96-byte member made Pending 256 bytes
    // (from 160), so std::deque stored 2 per 512-byte node instead of 3 and
    // admit_queue_ allocated a node 1.5x as often; the step-2 replay measured
    // +50.6 driver instructions per iteration. Allocated only when a context is given.
    std::unique_ptr<tnd_request_ctx> ctx;
  };
  std::string grammar_refusal_; // see grammar_refusal()

  // Per-active-request driver-thread state.
  struct ReqState {
    std::unique_ptr<IncrementalDetokenizer> detok;
    std::shared_ptr<RequestSink> sink;
    ServerSamplingParams sp;
    // Tokens GENERATED, incremented once per sampled token regardless of
    // whether the detokenizer emitted a delta for it. The delta count
    // under-counts (held-back UTF-8 prefixes coalesce), so this is the only
    // sound source for usage.completion_tokens — and, because it is counted
    // unconditionally, also the right divisor for request-mean TPOT.
    uint64_t gen_tokens = 0;
    // Metrics timing anchors, all from now_ns() (CLOCK_MONOTONIC). Written and
    // read on the driver thread only.
    uint64_t handler_entry_ns = 0;
    uint64_t first_token_ns = 0;
    uint64_t last_token_ns = 0;
    // Exactly-once latch. Set by finish_request() before it touches metrics or
    // the sink, so a late cancel or stale engine output is a no-op.
    bool terminal_recorded = false;
    // EVENTS: FIRST_TOKEN was written for this request (ev_first_tokens_,
    // ev_finish_). Sits in the padding after terminal_recorded, so the struct
    // keeps its size.
    bool ev_first_token_sent = false;
    // Prompt tokens the prefix cache served: num_computed_tokens the first
    // time a schedule result carries this request as new. Latched once, so a
    // resume after preemption (computed reset to 0, then fast-forwarded
    // again) does not overwrite it. -1 until the scheduler places it.
    int64_t cached_tokens = -1;
    // Prompt length and the opening-block key, set at admission, for WindowStats.
    uint64_t prompt_tokens = 0;
    uint64_t first_block_key = 0;
    // The deadline the client stated, if any (expire_deadlines).
    AdmissionDeadline deadline;
    uint64_t submit_ns = 0; // now_ns() at submit (record_admission_)
    // Pending::queue_blocks, taken out of never_placed_blocks_ when the
    // request is placed or finishes unplaced.
    int64_t queue_blocks = 0;
  };

  // Drain the admit queue into the engine (driver thread only).
  void admit_pending();
  // Drain the cancel set into engine.abort_request (driver thread only).
  void drain_cancellations();
  // Finish every request whose stated deadline passed while the scheduler
  // still had never placed it: abort it in the engine (its blocks are freed),
  // hand its sink a QueueRefusal, record kFailedTimeout and finish the sink
  // with "queue_timeout". A request already placed runs on. Reads no clock
  // while no request states a deadline. Driver thread only.
  void expire_deadlines();
  // QueueRefusal::retry_after_ms for a request that waited waited_ms: the
  // larger of the predicted wait of a request joining the queue now and
  // waited_ms.
  uint64_t retry_after_ms_(uint64_t waited_ms) const;
  // The scheduler placed `st` for the first time at `now`: it leaves
  // never_placed_, and one admission interval enters the ring.
  void record_admission_(const ReqState &st, uint64_t now);
  // Idle->busy coalescing window: briefly wait for a concurrent arrival burst
  // to settle so the whole cohort prefills in ONE batch (driver thread only).
  void coalesce_admit_window();
  // Driver thread only. Coalescing windows in a row that ended with the queue no larger than it
  // started (one request at a time); while > 0 a lone arrival skips the window, except every
  // kCoalesceReprobeEvery-th one, which waits so a burst that starts later is batched again.
  uint64_t coalesce_idle_streak_ = 0;
  uint64_t coalesce_skip_count_ = 0;
  static constexpr uint64_t kCoalesceReprobeEvery = 8;
  // Run exactly one engine step: fold prev outputs, schedule+assemble, forward,
  // fan-out deltas, retire finished. Returns the schedule's num_scheduled.
  int32_t step_once();
  // The async step: begin + launch step k, then collect, fan out and fold step
  // k-1. Returns step k's num_scheduled.
  int32_t step_once_async();
  // Latch ReqState::cached_tokens for every request `s` places for the first
  // time (driver thread only).
  void note_prompt_cache(const ScheduleResult &s);
  // Count the requests this schedule preempted (KV blocks ran out). A
  // preempted request prefills its whole context again, so a run that
  // preempts shows extra prompt steps that no client asked for.
  void note_preemptions(const ScheduleResult &s);
  // Once each: the returning conversations need more KV than the pool holds,
  // or window planes (not blocks) cut conversations' hits. Polled every
  // kKvPressureEvery steps from note_preemptions.
  void note_kv_pressure();
  // EP convoy step edge, shared by the synchronous and the async step: count
  // the schedule's row shape, rendezvous on it, log it when
  // TND_EP_CONVOY_LOG_STEPS is set, and work out the padded token target
  // (T_group, or more under the test-only force-pad probe). Returns the
  // group's agreement; cs.T_group == 0 means every rank scheduled nothing.
  // Reports `leaving` once running_ is false; a group stop received while this
  // rank is still running stops it too (stop_for_group_), not as a failure.
  tnd::ConvoyState convoy_edge(const ScheduleResult &sched, int32_t &pad_target);
  // A peer is leaving (convoy wire v3 group stop): close acceptance, leave the
  // loop and wake the owner exactly as a fatal stop does, but fatal_ stays
  // false -- this is the group shutting down, not this rank failing.
  void stop_for_group_();
  // A convoy rendezvous threw (a peer died, a protocol violation): the same
  // loud stop as fail_forward, with the convoy's own message. Without it the
  // throw escapes driver_main and the process dies in std::terminate.
  // `what` heads the FATAL line; the rendezvous callers keep the default.
  // `fault_reported`: the caller already called report_fault_ for this failure.
  void fail_convoy(const std::exception &e,
                   const char *what = "the EP convoy rendezvous failed",
                   bool fault_reported = false);
  // A convoy assemble (assemble_padded_raw, assemble_ahead_padded_raw) threw
  // after a rendezvous that SUCCEEDED: the assembler's tripwires (a pad target
  // below the batch's real tokens under pad mode, decode-shaped pads beside a
  // pair or a prompt row, more tokens than max_num_tokens, more rows than the
  // batch holds). Every peer is launching the step, and the step's exchanges
  // wait for this rank.
  //   Before the idle step: one FATAL line with the assembler's error,
  //   report_fault_, acceptance closed. fatal_, running_ and on_fatal_ wait:
  //   the idle step still needs the driver thread and the forward.
  //   The idle step (run_idle_step_after_failure_): this rank runs the step as
  //   an idle rank would and waits for it (sync: the forward returns; async:
  //   the launch, then the collect of that slot, no fold). That makes this
  //   rank's exchanges of the step, so the peers can finish it.
  //   After: fail_convoy. The rank stops loudly and sends no further report,
  //   so each peer's next rendezvous fails once this rank's convoy link closes
  //   (ServeLoop::stop, before the process's EP teardown).
  // When the idle step cannot run either (T_group past this rank's
  // max_num_tokens, or a decode round wider than its max_num_seqs: a config
  // that differs between ranks), the peers wait in the step's exchanges until
  // their transport gives up; nothing in the serve loop ends that wait (on the
  // sync loop a peer's forward never returns). On the sync loop the idle
  // forward itself blocks while a peer cannot exchange; the FATAL line and the
  // fault report are out by then. Before 2026-12-03 the throw escaped
  // driver_main and the rank died in std::terminate.
  void assemble_failed_(const std::exception &e, const tnd::ConvoyState &cs,
                        int32_t pad_target);
  // What run_idle_step_after_failure_ did.
  enum class IdleStep {
    kRan,      // run and waited for: its exchanges were made
    kDrained,  // ran out of GPU memory with the lockstep kept (exchanges drained)
    kNotRun,   // the assemble, the forward, the launch or the collect threw
  };
  // Assemble an all-pad batch at the agreed `pad_target` in the round's shape
  // (an idle rank's batch) and run it: the forward (sync loop), or the launch
  // on the free slot and that slot's collect, with no fold (async loop).
  // Failure path only; every throw is logged and caught.
  IdleStep run_idle_step_after_failure_(const tnd::ConvoyState &cs, int32_t pad_target);
  // The pad target of the next convoy assemble: `agreed`, or once the target
  // force_next_convoy_pad_target_for_test set.
  int32_t convoy_assemble_target_(int32_t agreed) {
    if (convoy_pad_target_for_test_ <= 0)
      return agreed;
    const int32_t t = convoy_pad_target_for_test_;
    convoy_pad_target_for_test_ = 0;
    return t;
  }
  // Stamp the group agreement on batch_ for the runner (python/tnd/_ep_runner.py).
  void stamp_ep_lockstep(const tnd::ConvoyState &cs, int32_t pad_target);
  // Fill the per-row sampling arrays for batch_ (see step_once). Throws when a
  // real row has no ReqState.
  void fill_rows(RowSampling &rows);
  // Detokenize, emit and retire stop strings for the n collected rows of an
  // async slot. Mirrors the synchronous fan-out minus its debug profilers.
  // collect_ns is the collect's own clock read (t_collect).
  void fan_out_async(int32_t slot, int32_t n, uint64_t collect_ns);
  // Stream `cnt` tokens of one collected row to its request (fan_out_async),
  // stopping early at a stop string.
  void stream_async_row(uint64_t rid, ReqState &st, const int32_t *toks,
                        int32_t cnt, uint64_t fanout_ns);
  // The tokens of collected row i that fan_out_async streams: one, or on the
  // ragged form the row's accepted count cut to the request's length limit
  // (written back, so the fold reads the cut count). Sets *toks.
  int32_t async_row_tokens(int32_t slot, int32_t i, const ReqState &st,
                           const int32_t **toks);
  // Copy the collected rows of `slot` the fold sees into the fold scratch;
  // returns how many (collect_inflight_async).
  int32_t compact_async_fold(int32_t slot, int32_t n);
  // Size the async slots' buffers and the fold scratch (set_async_forward); the
  // ragged ones only when async_ragged_.
  void size_async_buffers();
  // Under the EP convoy with pad mode on (DeepSeek-V4 MTP): every decode row is
  // a pair and prefill-class, so the convoy's pad rows are prompt-shaped on
  // every round with a real row, and batch_.num_prefills counts them.
  bool convoy_pads_pairs_() const { return convoy_ != nullptr && pad_decode_rows_; }
  // The prompt rows of the step just assembled from `s`, for the async loop's
  // collect order and AsyncSlot::decode: batch_.num_prefills (the convoy's
  // prompt-shaped pad rows included), or under convoy_pads_pairs_() this
  // rank's real prompt rows (rows of `s` labelled prefill).
  int32_t step_prompt_rows_(const ScheduleResult &s) const;
  // The prompt tokens of the step-time sample (L2) of the step just assembled
  // from `s`. Without convoy_pads_pairs_(): 0 on a convoy round where no rank
  // prefills (`group_no_prompt`), else the padded width (the tokens past the
  // decode region, prefill_query_tokens, convoy pads included), as before.
  // Under convoy_pads_pairs_(): the padded width when this rank holds a prompt
  // row or the round's agreement proves a peer does (group_has_single, or
  // group_multi_rows > group_context_rows); 0 when this rank holds no prompt
  // row and no convoy pad; otherwise -1, no sample: the rank cannot tell a
  // peer's prompt round from a pairs-only round of a wider peer.
  int32_t sample_prompt_tokens_(const ScheduleResult &s, bool group_no_prompt) const;
  // The metrics fan-out stamp of one collected row (first and last token time):
  // fan_out_async's fanout_ns, 0 = none.
  void stamp_fanout(ReqState &st, uint64_t fanout_ns);
  // Call the forward's collect for `slot` (the speculative one under
  // async_ragged_); returns the row count.
  int32_t call_async_collect(int32_t slot);
  // Collect the in-flight step (slot inflight_slot_), fan it out and fold it.
  // False when the forward crossing failed (fail_forward already ran).
  bool collect_inflight_async();
  // After the fold of async slot `slot`: of the verify rows its collect
  // reported as cut below the device's count (AsyncSlot::cut), mark for
  // rollback, in one async_.mark_cut call, those whose request is still
  // RUNNING on the spec slot the row used; drop the rest (finished, aborted,
  // preempted). Runs only on a step that has a cut row. False when the mark
  // call failed (fail_forward already ran).
  bool mark_surviving_cuts_(int32_t slot);
  // After a collect that finished a request, wait for a closed-loop client's
  // next request while the decode step in flight still has GPU time left, then
  // admit it, so it joins the next step instead of the one after.
  void hold_for_resubmission();
  // Close acceptance and stop the loop after a failed forward crossing.
  void fail_forward(const std::exception &e);
  // Why set_async_forward must refuse the async loop under speculation, or
  // nullptr when ServeConfig::async_spec admits it (K = 1, a trash block id;
  // the EP convoy too since the last E3b piece of
  // Python admitting it only for a model with the MTP convoy step). Only asked
  // when num_spec_tokens > 0.
  const char *spec_async_refusal() const;
  // At shutdown: one stderr line with the window-plane counters (planes on only).
  void log_window_plane_stats();
  // The forward of step `s` raised ForwardOutOfMemory and nothing of it was
  // folded. Collect a step still in flight, undo `s` in the engine
  // (EngineCore::undo_failed_rows): a request's first out-of-memory puts it
  // back in the waiting queue, its second fails it with error_code="oom".
  // A step whose prompt rows can shrink teaches the engine a depth cap
  // (EngineCore::learn_prefill_depth_cap): chunks that start at the step's
  // deepest prefill start, rounded down to a power of two, carry at most its
  // prompt rows x e.fit_fraction (0.5 when unmeasured), a block multiple, not
  // below oom_cap_floor_(). With TND_OOM_DEPTH_CAP=0, or a step that cannot
  // shrink, the prompt rows of the next kOomCapSteps steps are capped at half
  // of `s`'s instead. The caps learned in one run of failures are dropped
  // again if a request of that run is then failed (see oom_chain_caps_).
  // Prints one [TND-OOM] line. False when the collect failed (fail_forward ran).
  bool recover_forward_oom_(const ScheduleResult &s, const ForwardOutOfMemory &e);
  // Apply the rows undo_failed_rows recorded to the engine. Driver thread only.
  // One relaxed-load check when nothing is pending.
  void apply_pending_undos_();
  // Process the engine's finish snapshots (length / EOS retirements).
  void process_finished();
  // Shutdown helper (driver thread already joined): abort every in-flight and
  // still-queued request in the engine and wake their sinks with "cancelled" so
  // blocked HTTP content-provider threads return and httplib can close them.
  void abort_all_inflight();
  // The threaded driver entry point.
  void driver_main();

  // The single terminal path for every accepted request. Driver thread only.
  // Tests-and-sets st.terminal_recorded, then records exactly one counter (plus
  // TTFT/TPOT/E2E for a success slot), drains the detokenizer so withheld
  // trailing bytes still reach the client, and finishes the sink with
  // sink_reason.
  // sink_reason is deliberately independent of the metric slot: the wire keeps
  // the string it already sent while the metric carries the truthful outcome.
  // A second call for the same request does nothing.
  void finish_request(uint64_t rid, ReqState &st, TerminalSlot slot,
                      const char *sink_reason);
  // Terminal for a request that never became a ReqState: still queued in
  // admit_queue_. No latch is needed, because nothing
  // else can reach it, and no latency exists to record.
  void finish_pending(Pending &p, TerminalSlot slot, const char *sink_reason);
  // Publish the gauges once per driver iteration (§2.7), into the shared file
  // only. A private page gets nothing here: see live_gauges().
  void publish_gauges();

  ServeConfig cfg_;
  struct AtomicRouterSnapshot {
    std::atomic<int64_t> seats{0}, host_seats{0}, kv_free_blocks{0}, host_free_blocks{0},
        waiting{0}, conversations{0};
  } router_snapshot_;
  // Captured at first publish after host-tier setup, in sessions.
  int64_t startup_sessions_ = -1;
  // TND_ATOMIC_PREFILL=1 (see the env read in the ctor): prefill rows are
  // scheduled whole, and admission rejects a request whose worst-case row
  // (prompt + max_new_tokens, next to a full decode cohort) can never fit one
  // step's token budget — deferring it forever would head-of-line block the
  // waiting queue instead.
  bool atomic_prefill_ = false;
  // TND_PREFILL_ITL_TARGET_MS is in force, or auto-config derives the target
  // (unset variable, no EP convoy; see the ctor):
  // step_once() times every synchronous forward and feeds the scheduler's
  // step-time model. The async loop feeds it at collect; under the EP convoy the
  // sample is depth-free (a rank does not know the group's deepest prompt).
  // Written before the driver thread starts.
  bool observe_prefill_steps_ = false;
  // The step-time model's log line (note_prefill_time_model_): observations
  // since the loop was built, the next count at which a line is due, and
  // whether the line for the depth fit's engagement was printed.
  int64_t prefill_time_obs_ = 0;
  int64_t prefill_time_log_at_ = 0;
  bool prefill_time_engaged_logged_ = false;
  // Whether the line for auto-config's derived ITL target was printed.
  bool prefill_itl_auto_logged_ = false;
  // EP convoy prompt cap, the A/B override only (TND_EP_CONVOY_PREFILL_CAP=N;
  // convoy_prefill_cap_choice): the chunk_fn wrapper reads the per-row cap from
  // this atomic on every schedule. Null when no cap is set (the default).
  std::shared_ptr<std::atomic<int32_t>> convoy_prompt_cap_;
  // Called after each step-time observation: prints the fitted coefficients
  // and the count of capped steps once when the depth fit engages, then
  // every 4,096 observations. Driver thread only.
  void note_prefill_time_model_();
  ForwardSampleFn forward_;
  DecodeFn decode_;
  DecodeFn decode_keep_special_;  // see set_keep_special_decode()
  DecodeStreamFactory decode_stream_factory_;  // see set_decode_stream_factory()

  EngineCore engine_;

  // Reused per-step batch (single pinned-buffer set — pointers valid only until
  // the next step_*_raw call; the forward must consume them before then).
  BatchAssembler::AssembledBatch batch_{};
  std::vector<FinishedRequestInfo> finished_info_;

  // Caller-owned per-step output buffers, sized max_num_seqs.
  // Per-row seeds in batch-row order, handed to the forward crossing. Sized
  // once to max_num_seqs so .data() is stable across steps, which keeps the
  // bridge's cached numpy view on its fast path.
  std::vector<int64_t> row_seeds_;

  // Async serve loop state (all driver-thread only).
  bool async_on_ = false;
  AsyncForwardFns async_;
  // Detached async host-tier restore-ahead state (driver-thread only).
  HostRestoreFns host_restore_;
  bool host_restore_ahead_want_ = true;
  void poll_completed_restores_();
  void dispatch_pending_restores_();
  // One per in-flight step: its outputs, and what the scheduler said about its
  // rows (ScheduleResult is overwritten by the next schedule()).
  struct AsyncSlot {
    std::vector<uint64_t> out_req_ids;
    std::vector<int32_t> out_tokens;
    std::unique_ptr<bool[]> out_finished;
    std::unordered_set<uint64_t> no_emit; // intermediate prefill chunks
    bool decode = false; // no prompt rows
    bool queued = false; // launched behind another step still in flight
    // Speculative outputs (async_ragged_ only, phase A5): accepted count per
    // row, the rows' tokens, each row's offset into them. The fan-out cuts a
    // count to the request's length limit in place; the fold reads it. Sized
    // by size_async_buffers: acc one entry per row a collect may return, off
    // one more, ids (K + 1) per row.
    std::vector<int32_t> acc;
    std::vector<int32_t> ids;
    std::vector<int32_t> off;
    // The launched batch's request ids and spec_k per row (async_ragged_
    // only, as many entries as acc; spec_rows of them filled at launch), so the
    // collect can tell a verify row for the /metrics spec counters.
    std::vector<uint64_t> spec_row_ids;
    std::vector<int32_t> spec_row_k;
    int32_t spec_rows = 0;
    // The verify rows the collect's EOS cut lowered below the device's count
    // (AsyncForwardFns SpecCutOut: row, spec slot; cut_n of them), and the
    // scratch mark_surviving_cuts_ fills (live slot, rows kept). async_ragged_
    // only, one entry per batch row.
    std::vector<int32_t> cut_rows;
    std::vector<int32_t> cut_slots;
    std::vector<int32_t> cut_live;
    std::vector<uint64_t> cut_ids;
    int32_t cut_n = 0;
    // L2 step-time sample (observe_prefill_steps_), filled at launch: what the
    // step's time is a function of, and when its launch call began.
    int32_t obs_prefill_tokens = 0;
    int32_t obs_decode_rows = 0;
    int32_t obs_decode_tokens = 0;
    double obs_depth_work = -1.0; // prefill_depth_work; -1 = not known
    uint64_t launch_ns = 0;
    // Convoy wire v7: the step's round and lockstep route, for rank 0's price.
    tnd::LockstepShape route_shape;
    uint8_t route = tnd::kLockstepRouteNone;
  };
  AsyncSlot aslots_[2];
  // Whether the fold sees collected row `rid` of slot `p`: not a convoy pad row,
  // not an intermediate prompt chunk (compact_async_fold).
  bool async_row_folded(const AsyncSlot &p, uint64_t rid) const;
  bool inflight_ = false;    // a launched step has not been collected yet
  bool early_collect_ = false; // the launcher calls collect_early() (see above)
  bool early_ok_ = false;      // this launch may collect the in-flight step early
  bool early_failed_ = false;  // that early collect failed: the step stops
  int64_t spec_cut_marked_ = 0;  // mark_surviving_cuts_: rows marked
  int64_t spec_cut_dropped_ = 0; // and rows dropped (no live owner)
  int32_t inflight_slot_ = 0;
  int32_t next_slot_ = 0;
  // hold_for_resubmission() inputs, all now_ns() based. The last collect's
  // return = the GPU start of a decode step queued behind it; a period is
  // collect to collect of a queued decode step (the last two are kept); the
  // launch time is schedule start to launch return of the last decode step.
  std::atomic<uint64_t> preempted_total_{0}; // note_preemptions()
  // vllm:prompt_tokens_total and vllm:generation_tokens_total (plan-2026-11-25
  // decisions 26 and 31): each request's whole prompt once, on the step that
  // streams its first token, and every token streamed, whatever the request's
  // end. Driver writes, relaxed adds, at most one each per step;
  // loop_counters() reads them.
  std::atomic<uint64_t> prompt_tokens_{0};
  std::atomic<uint64_t> generation_tokens_{0};
  void count_vllm_tokens_(const ReqState &st, uint64_t gen_before, uint64_t &step_gen,
                          uint64_t &step_prompt);
  void add_vllm_tokens_(uint64_t step_gen, uint64_t step_prompt);
  // Speculative decoding counters for /metrics (fold_spec_accepts_). Written by
  // the driver only, with relaxed adds; read by loop_counters() on a scrape.
  // spec_accepted_per_pos_ has num_spec_tokens entries, allocated in the
  // constructor, never per step.
  std::atomic<uint64_t> spec_drafts_{0};
  std::atomic<uint64_t> spec_draft_tokens_{0};
  std::atomic<uint64_t> spec_accepted_tokens_{0};
  std::unique_ptr<std::atomic<uint64_t>[]> spec_accepted_per_pos_;
  std::atomic<bool> cpp_spec_proposer_{false};
  std::atomic<bool> spec_non_greedy_verify_{false};
  // Adds one step's verify rows to the counters above. out_ids/acc are the
  // forward's outputs; row_ids/row_k the launched batch's request ids and
  // spec_k, in batch-row order (n_rows of them).
  void fold_spec_accepts_(int32_t n, const uint64_t *out_ids, const int32_t *acc,
                          int32_t n_rows, const uint64_t *row_ids, const int32_t *row_k);

  // Forward out-of-memory recovery (recover_forward_oom_).
  std::atomic<uint64_t> oom_events_{0};
  std::atomic<uint64_t> oom_requeued_rows_{0};
  std::atomic<uint64_t> oom_failed_rows_{0};
  std::unordered_set<uint64_t> oom_retried_;  // requests already requeued once
  int32_t oom_cap_steps_left_ = 0;            // steps until the prompt-row cap lifts
  // TND_OOM_DEPTH_CAP (default on): an out-of-memory learns a depth cap rather
  // than the 256-step cap.
  bool oom_depth_cap_ = true;
  // A depth cap is learned from a failure, so a request that fits at NO size
  // would teach caps all the way down to one block and leave them behind. The
  // caps learned in one run of failures stay provisional: `oom_chain_caps_`
  // is the table as it was before the run. kOomCapSteps steps with no further
  // out-of-memory keep what was learned; a request failed for out-of-memory
  // before that puts the table back.
  std::vector<SchedulerCore::PrefillDepthCap> oom_chain_caps_;
  bool oom_chain_open_ = false;
  int32_t oom_chain_quiet_left_ = 0;
  void oom_chain_step_() {
    if (oom_chain_open_ && --oom_chain_quiet_left_ <= 0) {
      oom_chain_open_ = false;
      oom_chain_caps_.clear();
    }
  }
  // The fewest prompt rows a step is cut to after an out-of-memory: one KV block.
  int32_t oom_cap_floor_() const { return std::max(1, cfg_.block_size); }
  uint64_t kv_pressure_steps_ = 0;  // note_kv_pressure()
  // On a server that speculates: requests admitted, and those admitted with K = 0
  // because a verify row cannot answer them exactly (admit_one).
  uint64_t spec_admitted_ = 0;
  uint64_t spec_no_draft_ = 0;
  uint64_t gate_logged_evicted_ = 0;  // evicted blocks at the last spill-gate line
  bool kv_planes_warned_ = false;
  std::atomic<int64_t> prefill_samples_sent_{0}; // L2 samples, async loop
  std::atomic<int64_t> prefill_sample_tokens_sent_{0}; // their prefill tokens, summed
  std::atomic<int64_t> sync_prefill_samples_{0};       // L2 samples, sync loop
  std::atomic<int64_t> sync_prefill_sample_tokens_{0}; // their prefill tokens, summed
  // Steps that gave no sample (sample_prompt_tokens_ < 0), both loops.
  std::atomic<int64_t> prefill_samples_skipped_{0};
  uint64_t async_collect_ns_ = 0;
  uint64_t async_period_ns_ = 0;
  uint64_t async_period_prev_ns_ = 0; // the one before it
  uint64_t async_launch_ns_ = 0;
  bool async_retired_ = false; // the last collect finished a request
  // Fold scratch: the collected rows minus intermediate-chunk rows.
  std::vector<uint64_t> fold_ids_;
  std::vector<int32_t> fold_toks_;
  std::unique_ptr<bool[]> fold_fins_;
  // The async loop drafts (num_spec_tokens > 0) and the forward has a
  // speculative collect: every step is collected and folded in the ragged form.
  // The fold reads
  // the slot's tokens through fold_off_ (each kept row's offset) and
  // fold_acc_ (its count).
  bool async_ragged_ = false;
  std::vector<int32_t> fold_acc_;
  std::vector<int32_t> fold_off_;
  std::vector<uint64_t> out_req_ids_;
  std::vector<int32_t> out_tokens_;
  std::unique_ptr<bool[]>
      out_finished_; // [batch_rows_]; vector<bool> has no .data()
  std::vector<int32_t> out_indices_;
  // Spec-decode ragged output buffers (sized to batch_rows_, reused across
  // steps)
  std::vector<int32_t> accepted_counts_; // [batch_rows_]
  std::vector<int32_t> new_token_ids_;   // [batch_rows_ * (K+1)] — worst case
  std::vector<int32_t> new_token_offsets_; // [batch_rows_ + 1]
  // Rows one batch holds: max_num_seqs + the convoy's pad rows
  // (EngineCore::batch_rows). Every per-row array above is this long.
  int32_t batch_rows_ = 0;
  int32_t n_prev_ = 0; // outputs pending fold-in on the next step
  bool first_step_done_ = false;

  // Per-row sampling settings in batch-row order, handed to the forward
  // crossing beside row_seeds_. Sized once to batch_rows_ so .data() is stable
  // across steps (the bridge's cached numpy views stay on their fast path).
  std::vector<float> row_temperature_;
  std::vector<float> row_top_p_;
  std::vector<int32_t> row_top_k_;
  std::vector<float> row_min_p_;
  std::vector<uint8_t> row_ignore_eos_;
  // The step's shared settings when every row agrees; row 0's otherwise.
  ServerSamplingParams step_sp_;

  // True iff a and b agree on every setting the sampler applies to a whole
  // batch: temperature, top_p, top_k, min_p, the three penalties, logprobs.
  // seed, ignore_eos, max_new_tokens, min_tokens and stop strings are per row.
  static bool same_batch_sampling(const ServerSamplingParams &a,
                                  const ServerSamplingParams &b);
  // Admit one pending submission to the engine + register its driver state.
  // Driver-thread only.
  void admit_one(Pending &p);

  // Per-request driver state.
  std::unordered_map<uint64_t, ReqState> states_;
  // (deadline, request id) of every admitted request that stated a deadline,
  // earliest first. An entry outlives its request; expire_deadlines drops it
  // when its time comes. Driver thread only.
  std::priority_queue<std::pair<uint64_t, uint64_t>,
                      std::vector<std::pair<uint64_t, uint64_t>>,
                      std::greater<std::pair<uint64_t, uint64_t>>>
      deadlines_;
  // Queue speed, measured.
  // never_placed_: requests accepted and not yet placed by the scheduler or
  // finished, in admit_queue_ or waiting. Written under mu_ at submit and on
  // the driver thread after; read by submit.
  std::atomic<int64_t> never_placed_{0};
  // The KV blocks the never-placed requests will need: the sum of their
  // queue_blocks. Moves with never_placed_, at the same sites.
  std::atomic<int64_t> never_placed_blocks_{0};
  // The fewest requests submit always lets wait: queue_cap_sessions at the
  // session length in use (queue_session_blocks), bounded by the HTTP pool
  // (queue_cap_within_http) and never below the full-length cap. Past it,
  // requests still wait while their blocks fit held_blocks_. Written by
  // refresh_queue_cap_: in the constructor, on grow_kv_blocks, and on the
  // driver thread when the conversations' mean length changes
  // (note_session_length_). Read by submit and queue_cap().
  std::atomic<int64_t> queue_cap_{0};
  // GPU KV blocks + host tier slots, the pool submit measures waiting
  // requests against. Written with queue_cap_.
  std::atomic<int64_t> held_blocks_{0};
  // The cap in the last `queue cap` log line, 0 before the first.
  std::atomic<int64_t> queue_cap_logged_{0};
  // The mean length of the conversations that came back, in blocks; 0 while
  // none has. Written by note_session_length_ on the driver thread.
  std::atomic<int64_t> observed_session_blocks_{0};
  // The host tier's block slots (TND_KV_HOST_SLOTS), 0 with no host tier. Set
  // once in the constructor, before refresh_queue_cap_.
  int64_t host_block_slots_ = 0;
  // Recompute queue_cap_ from the pool's current size and the session length in
  // use. One log line at start-up, then one each time the cap has doubled or
  // halved since the last line. `why` names the caller in that line.
  void refresh_queue_cap_(const char *why);
  // Read the returning conversations' mean length and refresh the cap when it
  // changed. Driver thread, every 64 steps (note_kv_pressure).
  void note_session_length_();
  // The last max_num_seqs admission intervals (one turnover of the running
  // set; the window length is UNMEASURED), their sum, and the time of the last
  // first placement. An interval is `now - max(last first placement, the
  // request's submit)`: the time between admissions under a backlog, the
  // request's own short wait on an idle engine. Driver thread only.
  std::vector<uint64_t> admit_ring_;
  size_t admit_ring_n_ = 0, admit_ring_pos_ = 0;
  uint64_t admit_ring_sum_ = 0;
  uint64_t last_place_ns_ = 0;
  // Mean of the ring in ns, published for submit. 0 until one is measured.
  std::atomic<uint64_t> admit_interval_ns_{0};

  // EP Phase 1 convoy. Attached in the ctor iff TND_EP_WORLD_SIZE is present; nullptr
  // selects the legacy fused step path, byte-identical to pre-convoy behavior
  // (composition rule 2 — the coordinator is never attached by a runtime
  // branch, only by env). When attached, step_once() splits fold+schedule from
  // assemble around convoy_->rendezvous(...) and pads the batch to T_group.
  std::unique_ptr<tnd::ConvoyCoordinator> convoy_;
  int64_t convoy_step_ = 0;        // next step_id — one rendezvous per edge
  // F3.5: the previous round's rendezvous return; the pair's interval is the
  // group's step time, fed to the scheduler for fair admission.
  std::chrono::steady_clock::time_point convoy_last_round_end_{};
  int32_t convoy_idle_ms_ = 5;     // group-idle re-edge interval
  bool convoy_group_idle_ = false; // last rendezvous returned T_group == 0
  // No more rendezvous on this rank: the group agreed to stop (wire v3), or a
  // rendezvous failed. driver_main's final `leaving` report is skipped then.
  bool convoy_done_ = false;
  // True once start() launched the driver thread: written before the thread is
  // created, read only by it. The test drive (run_until_drained_for_test) never
  // starts the loop, so running_ is false there by design -- without this it
  // would report `leaving` on its first edge.
  bool driving_ = false;
  // EVENTS (csrc/plugin_host/events.h). Both are set in start(), before the
  // driver thread exists, and are null with no provider subscribed to the class:
  // then the driver does no event work. ev_ops_ is the bus when a provider
  // subscribes to OPERATIONS; the driver writes those records into its lossy
  // ring. fault_watch_ is the driver's fault hand-off and its watchdog thread
  // when a provider subscribes to FAULT.
  tnd::plugin_host::EventBus *ev_ops_ = nullptr;
  std::unique_ptr<tnd::plugin_host::FaultWatch> fault_watch_;
  // The clock stamp of this driver iteration's OPERATIONS records: read once,
  // by the first record of the iteration, and cleared when the next one starts.
  uint64_t ev_stamp_ns_ = 0;
  uint64_t ev_stamp_();
  // The writers are out of line and marked cold: each call site is one test of
  // ev_ops_ (or fault_watch_), and the step's own code keeps the registers it had
  // before. Inlined, they spilled `this` out of a register in step_once (+42
  // instructions a step on the replay, 2026-11-27; plan E21).
  // The record carries the request's tenant from ev_tenant_ (0 when it has none).
  __attribute__((noinline, cold)) void ev_op_(uint32_t kind, uint64_t req_id);
  // One PREEMPT record per request the step preempted.
  __attribute__((noinline, cold)) void ev_preempt_(const ScheduleResult &s);
  // At admission: remember a non-zero tenant for the request's records.
  __attribute__((noinline, cold)) void ev_admit_(uint64_t req_id, uint64_t tenant_id);
  // After a step's fan-out: FIRST_TOKEN for each row whose first token the step
  // stamped (first_token_ns set, ev_first_token_sent not yet).
  __attribute__((noinline, cold)) void ev_first_tokens_(const uint64_t *rids, int32_t n);
  // At a terminal: a pending FIRST_TOKEN first, then FINISH; forgets the tenant.
  __attribute__((noinline, cold)) void ev_finish_(uint64_t req_id, ReqState &st);
  // Request id -> tenant, for requests with a non-zero tenant, only while a
  // provider subscribes to OPERATIONS. Driver thread only. Kept out of ReqState
  // so the per-request node keeps its size (and its malloc bin) with no
  // subscriber.
  std::unordered_map<uint64_t, uint64_t> ev_tenant_;
  // A fatal failure the driver saw: one record in the fault hand-off. No-op
  // with no FAULT subscriber.
  __attribute__((noinline, cold)) void report_fault_();
  // Test-only pad-invariance probe (T4 gate leg D): when
  // TND_EP_CONVOY_FORCE_PAD_TOKENS=N>0 is present in the env, every decode
  // step is padded N tokens past the rendezvous target (world=1: T = T_r+N),
  // letting a single rank measure the numeric effect of pad rows alone.
  // Env-gated, 0 (off) by default; a loud ctor log line fires when active.
  int32_t convoy_force_pad_tokens_ = 0;
  // force_next_convoy_pad_target_for_test; 0 = off.
  int32_t convoy_pad_target_for_test_ = 0;
  // TND_V4_CONTEXT_BATCH=1: report every context row (a multi-token row whose
  // first position is past 0) of a step as ONE multi-token forward
  // (ep_row_shape.h), matching DeepSeek-V4's batched context route.
  bool convoy_merge_context_rows_ = false;
  // set_pad_decode_rows, as the engine holds it: the convoy report counts a
  // padded row's dead position in T_r and calls the row prefill-class
  // (ep_row_shape.h). Set before start(), alike on every rank.
  bool pad_decode_rows_ = false;
  // Aligned admission. Every convoy edge reports wants_admit /
  // continues and applies the response's admit_release to the scheduler
  // before the next schedule, whatever this rank's own choice: rank 0's
  // coordinator alone runs the release rule, so its hold bound governs the
  // group and the ranks cannot disagree. With rank 0 off every response
  // releases and nothing is ever held.
  // convoy_align_hold_: this rank's own choice (convoy_align_choice, logged at
  // start). Read only to warn once when rank 0 holds while this rank chose off.
  int32_t convoy_align_hold_ = 0;
  // The hold last given to the scheduler (set_hold_admission only on change).
  bool convoy_hold_applied_ = false;
  bool convoy_align_warned_ = false;
  // Convoy wire v7: the last stamped step's round and route (stamp_ep_lockstep),
  // and whether this rank times its steps for the price (rank 0 with a price,
  // set_lockstep_route). Driver thread, except route_timing_.
  tnd::LockstepShape route_shape_;
  uint8_t route_ = tnd::kLockstepRouteNone;
  std::atomic<bool> route_timing_{false};
  // One timed step for rank 0's price; logs the first priced decision.
  void observe_lockstep_route_(const tnd::LockstepShape &s, uint8_t route, double ms);
  // The graph planner set_graph_planner attached (nullptr: none). Under the
  // convoy, convoy_edge maps rank 0's plan to this planner's recordings.
  tnd::graphs::GraphPlanner *planner_ = nullptr;
  // Convoy steps whose one-forward plan this rank could not map (no family
  // records it): those steps ran the rank's own rule. Driver thread only.
  int64_t convoy_plan_misses_ = 0;
  // Wire v6: the group's prompt-row cap last applied (0 = none), its change
  // count, and whether the binding line was logged.
  int32_t convoy_group_prompt_cap_ = 0;
  int32_t convoy_pad_rows_ = 0;  // convoy_pad_rows()
  int64_t convoy_group_prompt_changes_ = 0;
  bool convoy_group_prompt_logged_ = false;

  // Per-process placement, installed by Server via set_rank_context() before
  // start(). Null/ inactive in the CPU-only default (no
  // TND_DISTRIBUTED_MANIFEST, or no native backend registered), which is the
  // no-op path driver_main() takes when it skips binding. Written once before
  // the driver thread exists, read only on the driver thread — no
  // synchronisation needed.
  std::shared_ptr<tnd::distributed::RankContext> rank_ctx_;
  tnd::distributed::NativePlacement placement_;

  // Cross-thread admit queue + id assignment.
  mutable std::mutex mu_;
  std::condition_variable cv_;
  // Rows a model runner asked to rewind (undo_failed_rows), applied by the driver.
  struct PendingUndo {
    uint64_t id;
    int32_t ntok;
    uint8_t requeue;
  };
  std::mutex undo_mu_;
  std::vector<PendingUndo> pending_undos_;
  std::atomic<bool> has_pending_undos_{false};
  std::queue<Pending> admit_queue_;
  std::unordered_set<uint64_t> cancel_set_;
  // Chunked prefill: per-step req-ids whose row was an intermediate chunk
  // (no token emitted). Scratch — rebuilt every step from ScheduleResult.
  std::unordered_set<uint64_t> no_emit_scratch_;
  uint64_t next_req_id_ = 1;

  std::thread driver_;
  std::atomic<bool> running_{false};
  // Acceptance gate, guarded by mu_ — deliberately not an atomic, because the
  // check and the admit_queue_.push must be one critical section. Opened by
  // start(), closed by stop() BEFORE the drain, so no request can be enqueued
  // that nothing will ever drain (which would leave an SSE worker blocked until
  // TimeoutStopSec killed the unit, with no terminal to record).
  bool accepting_ = false;
  // Drain gate (begin_drain). Written under mu_ so submit()'s check and push
  // stay one critical section. Separate from accepting_ on purpose: the async
  // loop's wait wakes on !accepting_, and a drain must not change that wait.
  std::atomic<bool> draining_{false};
  // True while the driver waits in its idle park (non-convoy branch of
  // driver_main), written under mu_. park_cv_ wakes wait_parked. Touched only
  // on the iteration that parks, never on a busy step.
  bool parked_ = false;
  std::condition_variable park_cv_;
  // Set once, on the driver thread, when the forward crossing fails
  // unrecoverably. Read by fatal() from the shutdown path.
  std::atomic<bool> fatal_{false};
  // Owner-installed; see set_fatal_handler(). Written before start(), read only
  // on the driver thread, so no synchronisation is needed.
  std::function<void()> on_fatal_;
  // Idempotency latch for stop(). running_ alone is not enough: stop() is
  // called up to three times (signal-path Server::stop(), ~Server()->stop(),
  // then ~ServeLoop()->stop()), and only the FIRST should join the driver and
  // print profiles. call_once, not an atomic exchange: a losing caller must
  // BLOCK until the first stop has finished, so stop() returning always means
  // joined-and-drained. An atomic early-return would let a second caller return
  // mid-drain and ~Server() destroy members underneath it.
  std::once_flag stop_once_;
  bool callbacks_released_ = false;

  // Non-owning; null when no page could be created. Declared last so nothing
  // here owns it — Server does, and Server declares it before loop_.
  EngineMetricsPage *metrics_ = nullptr;

  // Tokens in, cached and out per finished request. Written on the driver thread in
  // finish_request()/finish_pending(); read from HTTP workers through window_stats().
  WindowStats window_stats_;

  // Window summary and simulation log. Logs only: it calls
  // no setter. Driven from the driver loop next to publish_gauges().
  AutoTune autotune_;
  // The lines autotune_tick() produces go through this ring to a separate thread, so a stderr that
  // nobody drains can never stop the driver thread. Null when TND_AUTOTUNE is off.
  std::unique_ptr<NonBlockingLog> autotune_log_;
  void autotune_tick();
};

} // namespace server
} // namespace tnd

#endif // TND_SERVER_SERVE_LOOP_H
