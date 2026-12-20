#pragma once

// TpBatchChannel — TP Phase 0 rank-0 authoritative control plane
// (the TP phase 0 dense design §"Rank-0 broadcast design",
// task T4).
//
// Torch-free, CUDA-free C++17: this TU compiles into host-only targets
// (libtnd_paged_core) and links nothing but POSIX sockets. It is NOT guarded
// by TND_ENABLE_TP — that macro covers the torch/NCCL collective carrier
// (tp_nccl / tp_torch_bindings); the batch channel is host machinery that must
// also exist in CUDA-less builds (the host unit rig drives it on any platform).
// Same split as csrc/distributed/convoy_coordinator.{h,cpp}, whose transport
// this file clones.
//
// Two ways to use the channel per step:
//   * publish()/follow() — what TP serving uses
//     (the TP serve follower-ranks design).
//     Ranks > 0 run no scheduler. Rank 0 publishes the exact forward inputs
//     of each step, and every other rank replays them. Nothing is compared.
//     A follower waits for the next step without a deadline by default
//     (TND_TP_FOLLOW_WAIT_MS), because a serving group can sit idle for hours.
//     A dead rank 0 still ends the wait: its exit resets the connection.
//   * broadcast() — the overwrite contract below. No production caller; kept
//     with its tests.
//
// Design contract of broadcast() (the plan's broadcast_batch Trn +
// batch_meta_broadcast Trm):
//   * Rank 0 is authoritative. Every rank runs the same
//     EngineCore/SchedulerCore/BatchAssembler on the same admission stream;
//     per step, non-0 ranks OVERWRITE their locally assembled values with rank
//     0's before materializing device tensors. Correctness therefore never
//     relies on cross-process scheduler determinism (absl::flat_hash_map
//     iteration order is not assumed stable).
//   * The determinism question is MEASURED, not assumed: every non-0 rank
//     compares its local frame against rank 0's and records the first
//     difference (compare_count/mismatch_count/last_mismatch). Set
//     assert_equal (TND_TP_ASSERT_EQUAL=1) to turn a drift into a loud throw
//     instead of a counter.
//   * One payload per exchange: the AssembledBatch CSR values
//     (csrc/core/batch_assembler.h:97-132 — num_reqs/num_tokens/num_decodes/
//     num_prefills/max_seq_len + the flat token_ids, positions, slot_mapping,
//     block_table, seq_lens, query_start_loc, sample_indices) plus admission
//     and finish events. A few KB at decode buckets, <= ~100 KB at an 8k
//     prefill chunk — host-side, off the device critical path.
//   * Every exchange is a rendezvous: rank 0 holds the responses until ALL
//     ranks have arrived, then releases them together. That is what makes
//     barrier(tag) a barrier — the same round machinery with an empty payload
//     — so a fast rank cannot enter the next capture bucket's warmup
//     collectives while a slow rank is still capturing (plan §"Capture
//     coordination"). Rank 0 is blocked for the round either way, so holding
//     costs nothing.
//   * Bounded timeout (default 30s, TND_TP_BATCH_TIMEOUT_MS) -> loud abort
//     (throw) NAMING the missing rank + step/tag (plan composition rule 5: no
//     silent fallback). Rank 0 detects the absence and pushes an error frame
//     to every parked rank, so the whole group aborts, not just rank 0.
//   * World=1 degenerate: same code path — rank 0 binds its listener, needs
//     zero acks, and the exchange completes immediately (~free). No runtime
//     branch on world size (plan composition rule 2).
//
// Wire protocol (single-node, native byte order — ranks are processes on one
// host; fixed 32-byte headers, variable payload only on the rank-0 leg):
//   rank r>0 -> rank 0   TpRequest {magic, version, id, rank, kind,
//                                   reserved0, reserved1}          32 B
//   rank 0 -> rank r     TpResponse{magic, version, id, kind, flags,
//                                   payload_len, error_code}       32 B
//                        followed by payload_len bytes of frame payload.
//   kind: 0 = batch broadcast or publish (id = step_id), 1 = barrier (id = tag).
//   flags: bit31 error. error_code: 0 = ok; else (error_code - 1) = the rank
//   whose absence failed the round, so the client's throw names it.
//   reserved1 carries a follower's report to publish() (the startup round uses
//   it for each rank's KV block count).
//
// Endpoint scheme (the TP port family, plan §"Rank-0 broadcast design"):
//   TND_TP_BATCH_PORT wins; else MASTER_PORT + 4; else 29504.
//   +1 is the EP NCCL bootstrap, +2 the EP convoy, +3 the TP NCCL bootstrap —
//   +4 keeps the batch channel clear of all three. MASTER_ADDR defaults to
//   127.0.0.1 (single-node torchrun).
//
// Transport shape: rank 0 serves INLINE from the calling driver thread while
// it waits for acks — no background acceptor thread, no lock, no condvar. It
// is blocked on the exchange anyway, and that is the only window in which a
// peer needs an answer; between exchanges peer connections simply sit in the
// listen backlog. Non-0 ranks open one short-lived TCP connection per
// exchange (the convoy_coordinator.h per-edge shape) and block on the
// response. Consequence, and it is the same contract the convoy states: ONE
// driver thread per rank calls this class — it is not thread-safe by design.

#include <cstdint>
#include <string>
#include <vector>

#include <netinet/in.h>  // sockaddr_in (POSIX-only, host machinery)

#include "csrc/distributed/channel_hook.h"

namespace tnd {

// One admitted request as it crosses the control plane. Mirrors the C++
// admission API (csrc/core/scheduler_core.h:286 add_request) minus the grammar
// handle: GrammarState is a process-local shared_ptr and Phase 0's rig is
// greedy decode (grammar-under-TP is Phase 1, with its own gate).
struct TpAdmission {
  uint64_t req_id = 0;
  std::vector<int32_t> prompt_tokens;
  int32_t max_output = 0;
  int32_t task = 0;  // TaskType as int (scheduler_core.h:20-26)
  int32_t num_spec_tokens = 0;
  uint64_t extra_key_lo = 0;
  uint64_t extra_key_hi = 0;
  // ponytail: opaque blob, never parsed here. Sampling params live in
  // python/tnd/sampler.py; the channel carries their bytes so rank 0 stays
  // authoritative over them without C++ inventing a second schema.
  std::vector<uint8_t> params;
};

// What a published frame asks a follower to do.
constexpr int32_t kTpControlStep = 0;    // run one forward on these inputs
constexpr int32_t kTpControlHello = 1;   // compare startup values (in params)
constexpr int32_t kTpControlBlocks = 2;  // report this rank's KV block count
constexpr int32_t kTpControlStop = 3;    // the group is stopping cleanly

// The per-step control-plane payload: the AssembledBatch CSR values
// (batch_assembler.h:97-132) plus the step's admission/finish events.
// publish() also fills the fields below `finished`: with them the frame holds
// every input the serve bridge hands the forward
// (csrc/server/forward_bridge.cpp fill_batch_dict / fill_sp_dict).
struct TpBatchFrame {
  int32_t num_reqs = 0;
  int32_t num_tokens = 0;
  int32_t num_decodes = 0;
  int32_t num_prefills = 0;
  int32_t max_seq_len = 0;

  std::vector<int32_t> token_ids;        // [num_tokens]
  std::vector<int32_t> positions;        // [num_tokens]
  std::vector<int32_t> slot_mapping;     // [num_tokens]
  std::vector<int32_t> block_table;      // [num_reqs * max_blocks_per_seq]
  std::vector<int32_t> seq_lens;         // [num_reqs]
  std::vector<int32_t> query_start_loc;  // [num_reqs + 1]
  std::vector<int32_t> sample_indices;   // [num_reqs]

  std::vector<TpAdmission> admissions;  // new requests admitted this step
  std::vector<uint64_t> finished;       // request ids that finished this step

  int32_t control = kTpControlStep;
  int32_t block_table_cols = 0;      // block_table is [num_reqs, block_table_cols]
  std::vector<uint64_t> req_ids;     // [num_reqs]
  std::vector<int32_t> req_indices;  // [num_reqs]
  // Each row's request slot (BatchAssembler::AssembledBatch::req_slot):
  // [num_reqs] when rank 0's batch carried it, else empty.
  std::vector<int32_t> req_slot;
  bool has_seeds = false;            // rank 0's batch carried per-row seeds
  std::vector<int64_t> seeds;        // [num_reqs] when has_seeds
  // Rank 0's batch carried per-row sampling settings
  // (csrc/server/forward_bridge.h RowSampling). Present together with seeds on
  // the serve path; a follower samples each row with rank 0's settings.
  bool has_row_sampling = false;
  bool sampling_uniform = true;
  std::vector<float> temperature;    // [num_reqs] when has_row_sampling
  std::vector<float> top_p;          // [num_reqs]
  std::vector<int32_t> top_k;        // [num_reqs]
  std::vector<float> min_p;          // [num_reqs]
  std::vector<uint8_t> ignore_eos;   // [num_reqs] 0/1
  // Rank 0's batch carried a [num_reqs, bitmask_words] logit bitmask. Only
  // the shape travels: serving attaches no grammar, so every word is
  // all-allowed and a follower rebuilds it locally.
  bool has_bitmask = false;
  int32_t bitmask_words = 0;
  std::vector<uint8_t> params;       // opaque: sampling params or hello values
};

// "" iff the two frames agree. Otherwise a compact first-difference string
// ("token_ids[7] local=5 rank0=9") — the drift the plan wants quantified. The
// CSR scalars and arrays compare element-wise (that is the cross-process
// scheduler-determinism question); admissions and finish events compare by
// count + req_id, since those come from the same admission stream by
// construction and a per-token diff there buys nothing.
std::string tp_frame_mismatch(const TpBatchFrame &local,
                              const TpBatchFrame &authoritative);

struct TpBatchChannelConfig {
  int32_t world_size = 1;
  int32_t rank = 0;
  int32_t timeout_ms = 30000;  // round deadline + (2x) client exchange budget
  // How long follow() waits for rank 0's frame; 0 = no deadline.
  int32_t follow_wait_ms = 0;
  bool assert_equal = false;   // throw on local-vs-broadcast drift, don't count
  std::string master_addr;     // empty -> MASTER_ADDR env -> 127.0.0.1
  int32_t port = 0;            // 0 -> TND_TP_BATCH_PORT -> MASTER_PORT+4 -> 29504
};

class TpBatchChannel {
public:
  // Rank 0 binds + listens in the ctor (loud throw on failure — startup must
  // fail fast). Other ranks are client-only; connecting is lazy (per exchange,
  // with the retry loop from ep_nccl.cpp:fetch_unique_id — rank 0 may start
  // later under any launcher).
  explicit TpBatchChannel(TpBatchChannelConfig cfg);
  ~TpBatchChannel();

  TpBatchChannel(const TpBatchChannel &) = delete;
  TpBatchChannel &operator=(const TpBatchChannel &) = delete;

  // One exchange per step. On rank 0 `local` IS the authoritative frame: it is
  // published, every peer fetches it, and it is returned unchanged. On rank
  // r>0 `local` is this rank's own assembly: it is compared against rank 0's
  // (telemetry, or a throw under assert_equal) and rank 0's frame is returned
  // — the caller overwrites with it before materializing device tensors.
  // Throws std::runtime_error naming the missing rank + step on timeout, peer
  // death, or protocol violation.
  TpBatchFrame broadcast(int64_t step_id, const TpBatchFrame &local);

  // All-ranks host barrier — brackets CUDA-graph capture. Same round, empty
  // payload. Returns only once every rank has arrived; throws (naming the
  // missing rank + tag) on timeout. `deadline_ms` = 0 uses timeout_ms. A
  // positive value bounds the whole round on every rank, the follower's
  // connect retries included: a startup meeting passes a long one, because
  // the ranks finish loading minutes apart and rank 0 may not be listening
  // yet (8xH200 GLM-5.2-FP8, 2026-09-28: 2.5-3.3 min apart).
  void barrier(int64_t tag, int32_t deadline_ms = 0);

  // Rank 0 only. Publish `frame` as round `step_id` and return once every
  // follower has fetched it. Returns each rank's follow() report, indexed by
  // rank (index 0 is 0). `deadline_ms` = 0 uses timeout_ms. Throws naming the
  // lowest missing rank, and sends that error to every waiting follower.
  std::vector<int32_t> publish(int64_t step_id, const TpBatchFrame &frame,
                               int32_t deadline_ms = 0);

  // Ranks > 0 only. Fetch round `step_id` from rank 0, waiting up to
  // follow_wait_ms (0 = no deadline). `report` reaches rank 0's publish().
  // Throws on rank 0's error frame, on a lost connection, or on the deadline.
  TpBatchFrame follow(int64_t step_id, int32_t report = 0);

  int32_t world_size() const { return cfg_.world_size; }
  int32_t rank() const { return cfg_.rank; }
  const TpBatchChannelConfig &config() const { return cfg_; }
  // The endpoint actually in use after the port family resolved
  // (TND_TP_BATCH_PORT -> MASTER_PORT+4 -> 29504).
  const std::string &master_addr() const { return resolved_addr_; }
  int32_t port() const { return resolved_port_; }

  // Determinism telemetry (non-0 ranks): how many frames were compared, how
  // many differed, and the first difference of the most recent mismatch.
  int64_t compare_count() const { return compare_count_; }
  int64_t mismatch_count() const { return mismatch_count_; }
  const std::string &last_mismatch() const { return last_mismatch_; }

private:
  // Rank 0: publish `payload` under (kind, id) and serve peers inline until
  // every rank has fetched it, or `timeout_ms` passes. Throws naming the
  // lowest missing rank. Returns each rank's report (reserved1).
  std::vector<int32_t> serve_round_(uint32_t kind, int64_t id,
                                    const std::vector<uint8_t> &payload,
                                    int32_t timeout_ms);
  // Rank r>0: fetch (kind, id) from rank 0, sending `report`. Retries the
  // connect for `connect_ms` (0 = timeout_ms), then waits up to `wait_ms` for
  // the response (0 = no deadline). Returns the payload bytes.
  std::vector<uint8_t> fetch_round_(uint32_t kind, int64_t id, int32_t report,
                                    int32_t wait_ms, int32_t connect_ms = 0);
  // Resolve the rank-0 endpoint once and cache it (per-exchange getaddrinfo is
  // needlessly slow on some platforms — macOS mDNS round-trips).
  void resolve_endpoint_();

  TpBatchChannelConfig cfg_;
  std::string resolved_addr_;
  int32_t resolved_port_ = 0;
  sockaddr_in server_sin_{};
  bool server_sin_valid_ = false;

  int64_t compare_count_ = 0;
  int64_t mismatch_count_ = 0;
  std::string last_mismatch_;

  // Rank-0 state (unused on other ranks). `parked_` holds peer connections
  // whose requested (kind, id) is not the round being served — a peer that ran
  // ahead. They are served when their round comes up, or aborted with a named
  // error frame when a round fails.
  // The CHANNEL_SECURITY call site (channel_hook.h): one provider
  // lookup in the constructor. With no provider a connection pays two
  // not-taken branches (after connect or accept, and before close) and a frame
  // pays nothing.
  distributed::ChannelHook hook_;

  int listen_fd_ = -1;
  struct Parked {
    int fd = -1;
    uint32_t kind = 0;
    int64_t id = 0;
    int32_t rank = 0;
    int32_t report = 0;
  };
  std::vector<Parked> parked_;
};

// ---------------------------------------------------------------------------
// TP-env bridge. The channel is attached iff TND_TP_WORLD_SIZE is present;
// TND_TP_RANK selects this rank (default 0) — the same knobs
// python/tnd/config.py:tp_world_size/tp_rank expose, parsed here in C++ so a
// future serve_loop branch adds zero Python.
// ---------------------------------------------------------------------------

// True iff TND_TP_WORLD_SIZE is set and non-empty.
bool tp_batch_env_present();

// Parse the config from env. Throws std::runtime_error (loud) on out-of-range
// world/rank/port.
//   TND_TP_WORLD_SIZE (required by tp_batch_env_present), TND_TP_RANK,
//   TND_TP_BATCH_PORT / MASTER_ADDR / MASTER_PORT (endpoint),
//   TND_TP_BATCH_TIMEOUT_MS (default 30000),
//   TND_TP_FOLLOW_WAIT_MS (default 0 = follow() has no deadline),
//   TND_TP_ASSERT_EQUAL (1 -> drift throws instead of counting).
TpBatchChannelConfig tp_batch_config_from_env();

} // namespace tnd
