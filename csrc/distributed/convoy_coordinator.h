#pragma once

// ConvoyCoordinator — EP Phase 1 host-side step-edge rendezvous engine
// (the EP phase 1 capacity design, §6.1–6.6, task T2).
//
// Torch-free, CUDA-free C++17: this TU compiles into host-only targets
// (libtnd_paged_core) and links nothing but pthreads + POSIX sockets. It is
// NOT guarded by TND_ENABLE_EP — that macro covers the torch/NCCL Phase 0
// dispatcher; the convoy is host machinery that must also exist in
// CUDA-less builds (the host unit rig drives it on any platform).
//
// Design contract (the plan's step_rendezvous Trn + step_rendezvous_msg Trm):
//   * One round per step edge. Every rank publishes a fixed-size report
//     {step_id, T_r, n_prefill_rows_r, n_multi_rows_r, has_single_r}; rank 0
//     computes and returns the IDENTICAL ConvoyState {step_id, T_group,
//     group_has_prefill, group_idle, group_multi_rows, group_has_single} to
//     every rank.
//   * group_multi_rows = max_r n_multi_rows_r (rows with more than one
//     scheduled token) and group_has_single = OR_r has_single_r (rows with
//     exactly one). A model that runs one forward per multi-token row plus one
//     for all 1-token rows (DeepSeek-V4) reads them to issue the same number
//     of dispatches on every rank (python/tnd/_ep_runner.py). A
//     one-forward-per-step model ignores them. Computation lives coordinator-side only, so the value is
//     group-identical by construction (no cross-rank float/reduction drift).
//   * T_group = max_r T_r, then quantized UP to the smallest configured graph
//     bucket >= max whenever a bucket covers max (bucket list injected at
//     init, mirroring python/tnd/cuda_graph.py:_DEFAULT_BUCKETS filtered to
//     <= max_batch_size with max_batch_size itself included,
//     cuda_graph.py:131-134). On decode-only rounds (ALL ranks report
//     n_prefill_rows_r == 0) this keeps the whole group on captured graphs —
//     the unanimous group-wide lift of the per-engine `use_graph on
//     num_prefills == 0` gate (scheduler_core.h:243-246). On prefill rounds
//     the same quantization closes the lockstep-M hole: a rank that reported
//     T_r == max with zero prefill rows would otherwise assemble zero pad
//     rows, pass the use_graph gate, and let the graph replay re-pad T to a
//     bucket != T_group (dispatch-M mismatch trap). When no bucket covers max
//     (max > max_num_seqs) T_group stays the raw max — M-safe there, because no
//     decode-only rank can report T_r == max (its T_r is its row count) and
//     one rank prefilling de-graphs the group for that step anyway (§6.1).
//     Every rank short of that T_group gets at least one prefill-shaped pad
//     row on top of its real rows, in rows of the batch past max_num_seqs
//     (BatchAssembler::max_rows).
//   * Liveness, not a fixed deadline.
//     Every rank keeps a heartbeat link to the coordinator; a C++
//     thread beats on it every kConvoyBeatMs whatever the driver is doing. Each
//     beat carries the rank's progress count (convoy_progress: compiles started
//     and ended, the milliseconds with a compile in flight, explicit ticks). A
//     round waits for its missing ranks while their beats arrive and the
//     progress of at least one of them moves, or a report arrives. A missing
//     rank blocked in an MoE exchange makes no progress itself; the peer it
// waits for does, so the round waits (rank 1
//     waited 21.9 s on its peers' compiles and the first liveness rule aborted
//     the group). The round fails when it did not move for the stall bound
//     (convoy_stall_bound_ms, never below the start-up budget, 30 s), or when a
//     missing rank stays busy past the busy cap (convoy_busy_cap_ms, 10 min).
//     A closed link (the process exited) fails the round at once; a silent
//     link fails it after convoy_silence_window_ms. Either way the abort is
//     loud and names the missing rank, the step and the reason (composition
//     rule 6: the group fails loudly, no silent desync); the coordinator
//     pushes an error frame to the parked ranks so EVERY rank aborts.
//     timeout_ms (default 30 s, TND_EP_CONVOY_TIMEOUT_MS) is only the start-up
//     budget: how long a rank may take to connect at all. Before 2026-11-24 it
//     ended every round 30 s after its first report, and a rank compiling a
//     Triton kernel for 51 s in its first served step aborted a 4x B300 EP4
// group.
//   * Group-idle: T_group == 0 means every rank reported 0 rows; the response
//     carries group_idle=true and the caller (serve driver) extends its
//     per-rank idle condvar group-wide with a bounded re-edge interval
//     (idle_poll_ms, TND_EP_CONVOY_IDLE_MS, default 5ms) — no busy-poll of
//     pad steps; any rank presenting T>0 at the next edge wakes the group.
//   * World=1 degenerate: same code path — the coordinator is loopback and a
//     one-report round completes immediately (~free). No runtime branch on
//     world size anywhere (Phase 0 rule 2, lifted; plan composition rule 2).
//
// Wire protocol (single-node, native byte order — ranks are processes on one
// host, plan §6.3; fixed-size frames, no per-request data ever crosses).
// Version 7 (the lockstep route), on version 6 (the prompt-row bound),
// on version 5 (the graph planner's answer; the graph planner's own design
// calls it v4, a number aligned admission took).
//   rank -> coordinator, ConvoyReport, 40 B: magic u32 @0, version u32 @4,
//   step_id i64 @8, rank i32 @16, T_r i32 @20, n_prefill_rows i32 @24,
//   shape u32 @28, max_ctx i32 @32 (this rank's deepest context this step:
//   the largest num_computed + num_scheduled of its rows), prompt_rows i32 @36
//   (v6: this rank's memory bound on prompt rows, 0 = none).
//   coordinator -> rank, ConvoyResponse, 56 B: magic u32 @0, version u32 @4,
//   step_id i64 @8, T_group i32 @16, flags u32 @20, error_code u32 @24,
//   group_multi_rows i32 @28, plan_version u32 @32, route u8 @36,
//   npieces u8 @37, piece_rows u16[6] @38, group_context_rows u16 @50 (v7:
//   the largest n_context_rows of the round), group_prompt_rows i32 @52 (v6:
//   the smallest prompt_rows > 0 of the round, 0 = none). Sizes are unchanged
//   since v5.
//   shape: bits 0-13 n_multi_rows, bits 14-27 n_context_rows (v7; both clamp
//   at 16,383), bit28 wants_admit, bit29 continues, bit30 leaving, bit31
//   has_single. Mixed versions are refused.
//   flags: bit0 group_has_prefill, bit1 group_idle, bit2 group_has_single,
//   bit3 group_stop, bit4 admit_release, bits 5-6 lockstep route (v7:
//   kLockstepRoute*, csrc/distributed/lockstep_route.h), bit31 error.
//   The lockstep route is rank 0's LockstepRoutePrice's answer for the round
//   (enable_lockstep_route); 0 when none is attached or the round is closed,
//   which tells each rank to keep its own token rule.
//   error_code: 0 = ok; else (error_code - 1) = the rank whose absence or
//   death failed the round, so the client's throw names it.
//   The plan fields (plan_version, route, npieces, piece_rows) are rank 0's
//   graph planner's answer for T_group rows in the decode family that holds
//   the group's deepest context (GraphPlanner::convoy_answer). They are set
//   only on decode-only rounds (no rank prefills, no multi-token row) with a
//   planner attached on rank 0 (set_graph_planner); every other round sends
//   plan_version 0 and one piece of T_group rows, which tells each rank to
//   keep its own one-bucket rule. Each rank maps the piece rows to its own
//   recordings (GraphPlanner::convoy_plan).
//   Added per round: 8 B per report, 24 B per response; on rank 0 one
//   seqlock read of the published table (a few words), on decode-only rounds
//   with a planner only.
//   Error responses (flags bit31) reuse three fields: T_group = the reason
//   (ConvoyWait, 0 = unspecified), group_multi_rows = the bound in ms (the
//   stall bound, the busy cap or the silence window, by the reason),
//   group_prompt_rows = how long the rank was waited for, in ms.
//
//   Heartbeat link (v7 too): a second,
//   long-lived connection per rank. Its first frame and every later one is a
//   ConvoyBeat, 40 B like a report so the acceptor's one inline read takes it:
//   magic "TNHB" u32 @0, version u32 @4, step i64 @8 (the last step this
//   rank's rendezvous completed, -1 before the first), rank i32 @16, busy_ms
//   i32 @20 (since that rendezvous returned; before the first, since the link
//   opened), compile_ms i32 @24 (of busy_ms, the time with a compile in
//   flight), progress u32 @28 (the low 32 bits of this rank's progress count,
//   convoy_progress; rank 0 reads only whether it changed), seed_ms i32 @32
//   (this rank's measured start-up warm, 0 = none), beat_gap_ms i32 @36 (the
//   longest gap between two beats this rank sent: its own stalls). Before
//   2026-11-24 the word @28 was `compiling` (compiles in flight); v7 is not on
//   develop, so the change stays inside v7. The
//   coordinator answers each beat with a 16 B ack: magic u32, version u32,
//   the newest step it completed i64. A beat every kConvoyBeatMs from every
//   rank: 20 frames a second per rank, none on the round sockets.
//
// Endpoint scheme (reuses the Phase 0 oob bootstrap channel family,
// csrc/distributed/ep_nccl.cpp:bootstrap_port):
//   TND_EP_CONVOY_PORT wins; else MASTER_PORT + 2; else 29502.
//   +0 is any c10d TCPStore bound by torchrun, +1 is the Phase 0
//   TND_EP_BOOTSTRAP_PORT ncclUniqueId channel — +2 keeps the convoy clear of
//   both. MASTER_ADDR defaults to 127.0.0.1 (single-node torchrun).
//
// Transport shape: per edge each rank opens ONE short-lived TCP connection to
// the coordinator, sends its report, and blocks on the response.
// Rank 0 runs the acceptor (a background thread started in the ctor).
// Per-edge connect (vs persistent sockets) keeps the round state machine
// trivial. Liveness rides the heartbeat link instead, one persistent
// connection per rank: a dead rank = an EOF on its link or on a parked fd
// (immediate), a hung one = a link with no beat (the silence window), a busy
// one = beats that keep arriving (waited for while some missing rank makes
// progress, up to the busy cap).
// One connection per rank is in flight at any moment (rendezvous is
// synchronous), so rounds skew by at most one edge group-wide.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <netinet/in.h>  // sockaddr_in (POSIX-only, host machinery)

#include "csrc/core/graph_planner.h"
#include "csrc/distributed/channel_hook.h"
#include "csrc/distributed/lockstep_route.h"

namespace tnd {

// One value per step, IDENTICAL on all ranks post-rendezvous (plan Dat table).
// M = T_group * top_k is deduced downstream, never stored here.
struct ConvoyState {
  int64_t step_id = 0;
  int32_t T_group = 0;          // rows every rank must run this step (pad to)
  bool group_has_prefill = false;  // any rank reported prefill rows
  // T_group == 0: every rank reported 0 rows, and (wire v4) no rank reported
  // a held turn (wants_admit). A held turn keeps the group awake.
  bool group_idle = false;
  int32_t group_multi_rows = 0;    // max_r multi-token rows (see header)
  bool group_has_single = false;   // any rank reported a 1-token row
  // Wire v3: a rank reported `leaving` at this step (its driver is stopping).
  // Every rank gets it on the same step, with T_group == 0, and stops: the
  // group shuts down together instead of one rank leaving its peers parked on
  // a round that can only end at the 30 s deadline.
  bool group_stop = false;
  // Wire v4 (aligned admission): the ranks may admit waiting
  // requests at their NEXT schedule. Always true when the hold is off
  // (ConvoyConfig::align_hold_max <= 0 on rank 0). See convoy_align_release.
  bool admit_release = true;
  // Wire v5: rank 0's graph planner's decode plan for T_group rows
  // (plan.version 0: no plan, each rank keeps its own one-bucket rule).
  graphs::ConvoyPieces plan;
  // Wire v6 (the prompt-row bound): the smallest prompt-row
  // bound any rank reported (its memory: the per-step prompt budget, the
  // memory cap, the out-of-memory cap); 0 = no rank has one. Every rank pads
  // to the group's widest rank, so every rank's NEXT schedule takes it as a
  // cap (SchedulerCore::set_group_prompt_cap).
  int32_t group_prompt_rows = 0;
  // Wire v7 (the lockstep route): the largest context-forward
  // count any rank reported (EpRowShape::n_context_rows), and rank 0's route for
  // this round (kLockstepRouteNone / PerKind / Ragged, lockstep_route.h).
  int32_t group_context_rows = 0;
  uint8_t lockstep_route = kLockstepRouteNone;
};

// The decode graph buckets T_group rounds to when TND_EP_CONVOY_BUCKETS is
// unset: 1, 2, 4, 8, 12, then every 8 rows from 16 to 128 (SGLang's capture
// list at --cuda-graph-max-bs 128). Until 2026-11-25 the list was the powers of
// two, and one rank one row over a power of two doubled every rank's step: on
// 4x B300 EP4 (DeepSeek-V4-Flash, lg4 c128) one rank held 33 rows for a whole
// wave and every rank ran 64 rows, 12.43 ms per step against 11.10 ms.
// python/tnd/cuda_graph.py _CONVOY_BUCKETS
// is the same list; tests/test_convoy_buckets.cpp pins it.
inline const std::vector<int32_t> kConvoyGraphBuckets = {
    1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128};

// The busy cap (ConvoyConfig::busy_cap_ms): 10 minutes. The longest served step
// measured with compiles in it is 52.8 s (2026-11-22, `win3`); a step that runs
// 10 minutes with progress all along is a livelock, not work.
constexpr int32_t kConvoyBusyCapMs = 600000;

struct ConvoyConfig {
  int32_t world_size = 1;
  int32_t rank = 0;
  // Ascending CUDA-graph capture buckets for decode-only quantization. A
  // config built by hand (tests) keeps the powers of two below;
  // convoy_config_from_env fills it from TND_EP_CONVOY_BUCKETS, else
  // kConvoyGraphBuckets.
  std::vector<int32_t> graph_buckets = {1, 2, 4, 8, 16, 32, 64, 128};
  // The start-up budget: how long a rank may take to connect at all (its
  // heartbeat link or a round), before any liveness is known. A rank whose
  // beats arrive is judged by its progress instead (convoy_wait_verdict).
  int32_t timeout_ms = 30000;
  int32_t idle_poll_ms = 5;     // serve-side group-idle re-edge interval
  std::string master_addr;      // empty -> MASTER_ADDR env -> 127.0.0.1
  int32_t port = 0;             // 0 -> TND_EP_CONVOY_PORT -> MASTER_PORT+2 -> 29502
  // Aligned admission: hold a new turn for at most this many
  // rounds so the ranks read new turns on the same step. 0 = off (every rank
  // admits as soon as a request waits). Only rank 0's value acts: its
  // coordinator runs convoy_align_release for the whole group. A config built
  // by hand (tests) keeps 0; convoy_config_from_env fills it from
  // convoy_align_choice (auto-config, or the TND_EP_CONVOY_ALIGN_PREFILL
  // override).
  int32_t align_hold_max = 0;
  // The start-up line that states the choice above and why ("auto-config:
  // aligned admission = ..."). Empty for a config built by hand.
  std::string align_log;
  // Liveness: the busy cap, the
  // longest a rank may stay in one step while it, or a peer the round waits
  // for, makes progress. 10 minutes (kConvoyBusyCapMs); tests shorten it.
  // convoy_busy_cap_ms never lets it fall below the stall bound.
  int32_t busy_cap_ms = kConvoyBusyCapMs;
  // The progress count this rank's beats carry. Empty: the process's
  // (convoy_progress). Tests give each in-process rank its own.
  std::function<uint64_t()> progress;
  // Wire v5: the most pieces a convoy plan may have (1..6). 1 allows one
  // replay per step. A cover of several pieces needs every rank to run every
  // piece, and the generic decode runner still falls back on its own to one
  // replay or one eager forward (a sampling cohort, in-flight tokens, cascade
  // attention), which would make a different number of MoE exchanges than its
  // peers. So no environment variable raises it: it stays 1 until every runner
  // runs a split on every rank (tests set it directly).
  int32_t plan_max_pieces = 1;
};

// ---------------------------------------------------------------------------
// Liveness
// ---------------------------------------------------------------------------

// The beat period. It equals the coordinator's sweep tick: the coordinator
// checks its rounds once per tick, so a finer beat would buy nothing.
constexpr int32_t kConvoyBeatMs = 50;
// The margin over a measured value: the stall bound is twice the longest unit
// of work this group was measured doing, the silence window twice the longest
// gap a link was measured going without a beat.
constexpr int32_t kConvoyLivenessMargin = 2;

// The coordinator's answer about one rank a round still waits for.
enum class ConvoyWait : uint8_t {
  kWait = 0,          // alive: keep waiting
  kNoLink = 1,        // never connected, and the start-up budget is spent
  kClosed = 2,        // its heartbeat link closed: the process exited
  kSilent = 3,        // its link is open, but no beat for the silence window
  kDesync = 4,        // its beat names this round's step or a later one
  kBusyPastBound = 5, // alive and progressing, but busy past the busy cap
  kStalled = 6,       // alive, but the round did not move for the stall bound:
                      // no report, no progress by a rank it waits for
};
const char *convoy_wait_name(ConvoyWait w);

// What the coordinator knows about one missing rank when it sweeps a round.
struct ConvoyWaitFacts {
  int64_t round_step = 0;      // the step the round waits to complete
  int64_t round_age_ms = 0;    // since the round's first report
  bool link_known = false;     // the rank ever connected its heartbeat link
  bool link_closed = false;    // ... and that link closed
  int64_t silent_ms = 0;       // since its last beat arrived
  int64_t silence_window_ms = 0;
  int64_t rank_step = -1;      // the last step its rendezvous completed
  int64_t busy_ms = 0;         // since that rendezvous returned
  int64_t compile_ms = 0;      // of busy_ms, the time with a compile in flight
  int64_t idle_ms = 0;         // since its own progress count last moved
  // Since the round last moved: the newest report, or the newest progress of
  // ANY rank the round still waits for (this one included). Every rank
  // exchanges with every peer at each MoE layer, so a rank blocked on a
  // compiling or working peer makes no progress of its own while the group
  // does, and it needs a moment after that peer reports to report itself.
  int64_t group_idle_ms = 0;
  int64_t bound_ms = 0;        // the stall bound, convoy_stall_bound_ms
  int64_t cap_ms = 0;          // the busy cap, convoy_busy_cap_ms
  int64_t startup_budget_ms = 0;  // ConvoyConfig::timeout_ms
};

// The rule, in order: a closed link fails; no link waits out the start-up
// budget; a silent link fails; a beat naming this round's step or a later one
// fails (desync: the rank cannot have completed a round that waits for it);
// a round that did not move (no report, no progress by a rank it waits for)
// for longer than the stall bound fails (kStalled); busy time past the busy cap fails (kBusyPastBound); else
// wait. Before its first rendezvous a rank's busy time is the round's age.
// Pure, for tests.
ConvoyWait convoy_wait_verdict(const ConvoyWaitFacts &f);

// The stall bound: the longest the ranks a round waits for may all go without
// progress. max(the start-up budget, kConvoyLivenessMargin x max(the start-up
// warm seed, the slowest step)); with no seed (0) the start-up budget stands
// in for it. Never below the start-up budget: 30 s by default, the fixed round
// deadline before liveness.
int64_t convoy_stall_bound_ms(int64_t seed_ms, int64_t slowest_step_ms,
                              int64_t startup_budget_ms);
// The busy cap: max(ConvoyConfig::busy_cap_ms, the stall bound).
int64_t convoy_busy_cap_ms(int64_t cap_ms, int64_t stall_bound_ms);
// kConvoyLivenessMargin x max(the beat period, the longest stall measured on
// the link: between two beats as they arrived, as the rank sent them, and
// between two passes of the coordinator's loop). A CPU quota's throttle of
// either process shows in that history, so it widens the window.
int64_t convoy_silence_window_ms(int64_t beat_ms, int64_t largest_gap_ms);

// A parked rank's view of the coordinator while it waits for a round's answer
// (wait_answer_). The driver thread wakes once per beat period and asks how
// long the coordinator has left a beat unanswered. The beat thread sends the
// beats and reads the acks.
//
// The answer counts one beat: the first beat sent after the newest ack. It
// counts only time this rank was seen running:
//   - from the driver's previous wake, never from before it (the wait's start
//     is its first wake);
//   - at most one beat period per wake. A wake that comes late means this
//     process was stopped (a SIGSTOP, a host stall, a CPU-quota throttle), and
//     the beat thread could not read an ack that waited in the socket;
//   - and only while later beats kept going out. A stall of the beat thread
//     alone is not the coordinator's silence.
// So a stop of this whole process never reads as a stopped coordinator,
// whichever thread wakes first after it. A coordinator that stops answering is
// still seen: the count passes a window W at most W + 2 beat periods after its
// last ack (one period to send the first unanswered beat, one between the
// driver's wakes), plus the threads' scheduling delay. That is at most 2 x W,
// since W >= 2 beat periods.
struct ConvoyAckWatch {
  int64_t last_wake_ns = 0;  // the driver's previous wake (the wait's start at first)
  int64_t since_ns = 0;      // when the beat being counted went out (0: none)
  int64_t counted_ns = 0;    // the time counted against it so far
};
// One wake of the waiting driver at `now_ns`. `unacked_since_ns`: when the
// first beat after the newest ack went out (0: every beat sent is answered);
// `last_sent_ns`: when the newest beat went out; `beat_ns`: the beat period.
// Updates `w`; returns the unanswered time in ms. Pure, for tests.
int64_t convoy_unanswered_ms(ConvoyAckWatch &w, int64_t now_ns,
                             int64_t unacked_since_ns, int64_t last_sent_ns,
                             int64_t beat_ns);

// Process-wide compile clock. The compile log (python/tnd/compile_log.py,
// through _tnd_server.compile_begin / compile_end) brackets every JIT compile
// it can see, and every DeepGEMM 2.x call (DeepGEMM compiles inside its calls);
// each rank's beat reports the compile time inside its current step, and a
// compile in flight counts as progress. Thread-safe.
void convoy_compile_begin();
void convoy_compile_end();
// Process-wide progress count: one per tick (convoy_progress_tick; each
// compile begin and end ticks), plus one per millisecond with a compile in
// flight. It only grows. Thread-safe, lock-free for the tick.
void convoy_progress_tick();
uint64_t convoy_progress();
// Nanoseconds with at least one compile in flight since the process started,
// the one in flight now included; `in_flight` gets the count in flight.
int64_t convoy_compile_ns(int32_t *in_flight = nullptr);
// The step this process's last rendezvous completed (-1: none yet). The
// compile log names it in its line.
int64_t convoy_last_step();

// Rank 0's view of liveness, for tests and the exit line.
struct ConvoyLivenessStats {
  int64_t rounds_waited = 0;     // rounds that waited on a live rank past 2x the slowest step
  int64_t longest_wait_ms = 0;   // the longest such wait
  int32_t longest_wait_rank = -1;
  int64_t longest_wait_step = -1;
  int64_t seed_ms = 0;           // the largest warm seed any rank reported
  int64_t slowest_step_ms = 0;   // the longest gap between two completed rounds
  int64_t bound_ms = 0;          // the stall bound those give
  int64_t cap_ms = 0;            // the busy cap
  int32_t links_open = 0;
};

// The aligned-admission release rule. Rank 0 calls it once per
// completed round; the result goes to every rank as admit_release.
//   hold_max      ConvoyConfig::align_hold_max (<= 0: off, always release)
//   world         ranks in the group
//   n_wants       ranks that reported waiting requests after their schedule
//   any_continues some rank is mid-prompt and reads again next step
//   t_max         max_r T_r this round (0: no rank has a row)
//   hold_age      rounds the oldest held turn has waited; updated in place
// Returns true when the ranks may admit at their next schedule.
bool convoy_align_release(int32_t hold_max, int32_t world, int32_t n_wants,
                          bool any_continues, int32_t t_max,
                          int32_t &hold_age);

// The hold bound auto-config gives an EP convoy on one host: the only value
// ever measured. 4x B200, DeepSeek-V4-Flash, 120 agent sessions, EP4: N=8 vs
// off gave mean ITL -9.4 %, TPM per GPU +10.1 %, TTFT p50 +0.04 s, ITL p99
// 504 -> 524 ms (one run each, shortened prompts).
constexpr int32_t kConvoyAlignHoldMeasured = 8;

// Aligned admission as auto-config decides it. Every input is the same on
// every rank of one group (the launcher hands them the same world size,
// master address and TP world), so every rank reaches the same choice.
struct ConvoyAlignChoice {
  int32_t hold_max = 0;       // rounds (0 = off); what the convoy runs
  int32_t auto_hold_max = 0;  // what the rule alone chose
  bool overridden = false;    // TND_EP_CONVOY_ALIGN_PREFILL was set
  std::string reason;         // why the rule chose auto_hold_max
  std::string log_line;       // "auto-config: aligned admission = ..."
};

// world          EP ranks in the group (TND_EP_WORLD_SIZE)
// master_addr    the convoy's coordinator host (MASTER_ADDR; empty = loopback)
// tp_world       TND_TP_WORLD_SIZE (> 1: the EP+TP hybrid)
// override_env   TND_EP_CONVOY_ALIGN_PREFILL (nullptr or "" = not set);
//                "0" = off, "N" = hold at most N rounds. Anything else throws.
// The rule: on with kConvoyAlignHoldMeasured for a pure-EP group of 2 or more
// ranks on one host (the measured run is EP4; other world sizes are
// UNMEASURED and take the EP4 value). Off for one rank (no peer to read
// with), for the EP+TP hybrid and for a group across hosts (both UNMEASURED).
ConvoyAlignChoice convoy_align_choice(int32_t world, const std::string &master_addr,
                                      int32_t tp_world, const char *override_env);

// The convoy's prompt cap (from the V4 long-session decode work): a bound on the prompt tokens of a convoy step, so one rank's
// prompt holds its peers' decode rows for less time at each layer's expert
// exchange.
//
// THE DEFAULT IS NO CAP, for every world size.
// Measured on 4x B300, DeepSeek-V4-Flash, EP4 (node A/B 2026-11-24, one
// run per arm, every cell of the b3t kit): a cap derived from the step-time fit,
// (k - 1)(a + c*D)/b tokens per step while some rank had decode rows, against no
// cap: q_mt4 1,697 against 2,058 out tok/s (-17.6 %), lg4 c128 9,757 against
// 10,214 (-4.5 %), the other cells within 1.6 %, ITL p50 the same (11.3-12.6 ms).
// The per-row form before it (6,727 tokens a row at q_mt4 turn 1) split each
// ~15k prompt into three rows while every step still carried 16,384 tokens.
// Neither paid, so auto-config sets none.
//
// TND_EP_CONVOY_PREFILL_CAP=N is an A/B override only: each prefill row's
// chunk is capped at N tokens per step (the serve loop wraps
// SchedulerPolicy::chunk_fn). "0" or unset = no cap.
struct ConvoyPrefillCapChoice {
  int32_t fixed = 0;        // the override's cap in tokens (> 0), else 0 = no cap
  bool overridden = false;  // TND_EP_CONVOY_PREFILL_CAP was set
  std::string log_line;     // "auto-config: EP convoy prompt cap = ..."
};

// world          EP ranks in the group (TND_EP_WORLD_SIZE)
// override_env   TND_EP_CONVOY_PREFILL_CAP (nullptr or "" = not set);
//                "0" = off, "N" = N tokens per prefill row per step.
//                Anything else throws.
// The rule: no cap; the override's N when set. The log line names the
// measurement the rule rests on.
ConvoyPrefillCapChoice convoy_prefill_cap_choice(int32_t world,
                                                 const char *override_env);

class ConvoyCoordinator {
public:
  // Rank 0 binds + listens in the ctor (loud throw on failure — startup must
  // fail fast, composition rule 6) and starts its acceptor thread. Other
  // ranks are client-only; connecting is lazy (per rendezvous, with a retry
  // loop mirroring ep_nccl.cpp:fetch_unique_id — rank 0 may start later under
  // any launcher).
  explicit ConvoyCoordinator(ConvoyConfig cfg);
  ~ConvoyCoordinator();  // closes the listen fd, joins the acceptor thread

  ConvoyCoordinator(const ConvoyCoordinator &) = delete;
  ConvoyCoordinator &operator=(const ConvoyCoordinator &) = delete;

  // One round per step edge. Called by the single driver thread of this rank
  // (NOT thread-safe by design — the serve model is one driver per rank).
  // step_id must increase by exactly 1 per call (first call may start at any
  // base; the serve driver starts at 0). Returns the group-identical
  // ConvoyState. Throws std::runtime_error — loud abort naming the missing
  // rank, the step and the reason (ConvoyWait) — when the coordinator fails
  // the round, when the coordinator dies or goes silent, or on a protocol
  // violation.
  // n_multi_rows_r / has_single_r describe the schedule's row shape (rows
  // with >1 / exactly 1 scheduled token); callers that do not need the
  // per-forward agreement may leave them at their defaults.
  // leaving_r: this rank's driver is stopping. The round completes as usual
  // once every rank has reported, and every rank gets group_stop. A rank that
  // dies never sends it, so the deadline still names a dead rank loudly.
  // wants_admit_r: this rank has waiting requests after its schedule.
  // continues_r: this rank scheduled a prompt chunk that does not finish its
  // prompt, so it reads again next step. Both feed convoy_align_release.
  // max_ctx_r (wire v5): this rank's deepest context this step; rank 0's
  // coordinator picks the planner family from the group's maximum.
  // prompt_rows_r (wire v6): this rank's memory bound on prompt rows
  // (SchedulerCore::prompt_rows_bound; 0 = none); the answer's
  // group_prompt_rows is the smallest over the ranks (convoy_prompt_min).
  // n_context_rows_r (wire v7): this rank's context forwards (EpRowShape); the
  // answer's group_context_rows is the largest.
  ConvoyState rendezvous(int64_t step_id, int32_t T_r, int32_t n_prefill_rows_r,
                         int32_t n_multi_rows_r = 0, bool has_single_r = false,
                         bool leaving_r = false, bool wants_admit_r = false,
                         bool continues_r = false, int32_t max_ctx_r = 0,
                         int32_t prompt_rows_r = 0, int32_t n_context_rows_r = 0);

  // Rank 0: price each open round's lockstep route from timed steps
  // (LockstepRoutePrice) and send the answer to every rank (wire v7).
  // `static_max_tokens` is the token rule before prices exist. Called once,
  // before serving; a second call is ignored. Other ranks ignore it: rank 0's
  // answer is the only one any rank reads. Returns true on rank 0.
  bool enable_lockstep_route(int32_t static_max_tokens);
  // The price on rank 0 once enabled, else nullptr.
  LockstepRoutePrice *lockstep_price() const {
    return route_price_.load(std::memory_order_acquire);
  }
  // One timed convoy step for the price (rank 0's driver thread). Returns true
  // when this sample made the price decide for the first time. No-op elsewhere.
  bool observe_lockstep(const LockstepShape &s, uint8_t route, double ms) {
    LockstepRoutePrice *p = lockstep_price();
    return p != nullptr && p->observe(s, route, ms);
  }

  // Rank 0: the graph planner whose published table answers each decode-only
  // round (nullptr: none, every round answers plan_version 0). The caller
  // keeps it alive while attached. Ignored on other ranks.
  void set_graph_planner(const graphs::GraphPlanner *p) {
    planner_.store(p, std::memory_order_release);
  }

  // This rank's measured start-up warm (the wall time of the served-step warm,
  // GenerationModelRunner._warm_serve_steps_ep), sent on every beat. Rank 0's
  // coordinator takes the largest over the ranks as the stall bound's seed.
  void set_busy_seed_ms(int64_t ms) {
    seed_ms_.store(std::max<int64_t>(ms, 0), std::memory_order_relaxed);
  }
  // Rank 0's liveness counters (zeros elsewhere). Thread-safe.
  ConvoyLivenessStats liveness_stats() const;
  // One line for the exit log: rank 0's counters and bounds; elsewhere this
  // rank's link (beats sent, the longest ack gap).
  std::string liveness_summary() const;
  // True once this rank's heartbeat link is connected (tests).
  bool beat_link_up() const { return link_state_.load(std::memory_order_acquire) == 1; }

  int32_t world_size() const { return cfg_.world_size; }
  int32_t rank() const { return cfg_.rank; }
  const ConvoyConfig &config() const { return cfg_; }

private:
  void server_main_();  // rank 0 only: accept -> read report -> park -> rounds
  void beat_main_();    // every rank: the heartbeat link's thread
  // Block until the round socket `fd` is readable, while the coordinator is
  // alive. Throws (naming `step_id`) when this rank's link closed, left a beat
  // unanswered for its silence window (convoy_unanswered_ms), or never came up
  // within the start-up budget measured from `t0`.
  void wait_answer_(int fd, int64_t step_id,
                    std::chrono::steady_clock::time_point t0);
  // Resolve the coordinator endpoint once (first AF_INET getaddrinfo result)
  // and cache it — per-edge getaddrinfo is needlessly slow on some platforms
  // (macOS mDNS round-trips) and the endpoint never changes. Throws loudly on
  // resolution failure.
  void resolve_endpoint_();

  ConvoyConfig cfg_;
  // Client-side resolved coordinator endpoint.
  std::string resolved_addr_;
  int32_t resolved_port_ = 0;
  sockaddr_in server_sin_{};
  bool server_sin_valid_ = false;
  int64_t expected_step_ = -1;  // -1: first rendezvous sets the base

  // The CHANNEL_SECURITY call site (channel_hook.h): one provider
  // lookup in the constructor, before the acceptor thread starts. With no
  // provider a connection pays two not-taken branches (after connect or
  // accept, and before close) and a frame pays nothing.
  distributed::ChannelHook hook_;
  // The heartbeat link's own channel, TND_CH_EP_HEARTBEAT (D46 step 2b): the
  // beat thread dials with it, and rank 0's acceptor hands it the links whose
  // tag names it. It shares `hook_`'s listener (channel_hook.h,
  // connected_tagged / accepted_tagged). With no provider it is one more
  // pointer test per link connect and close, and nothing per beat.
  distributed::ChannelHook beat_hook_;

  // Rank-0 server state (unused on other ranks).
  int listen_fd_ = -1;
  std::thread server_thread_;
  // Teardown signal for the acceptor (closing a polled fd does not reliably
  // wake poll() — e.g. macOS — so the loop exits on this flag at its 50ms
  // sweep tick instead).
  std::atomic<bool> server_stop_{false};
  std::atomic<const graphs::GraphPlanner *> planner_{nullptr};
  // Wire v7: rank 0's lockstep route price. Owned here, published once through
  // the atomic; the acceptor thread reads it each round. Members outlive the
  // dtor body, which joins the acceptor first.
  std::unique_ptr<LockstepRoutePrice> route_owner_;
  std::atomic<LockstepRoutePrice *> route_price_{nullptr};

  // Heartbeat link, client side (every rank). The driver thread writes the
  // step state after each rendezvous; the beat thread reads it.
  std::thread beat_thread_;
  std::atomic<bool> beat_stop_{false};
  std::atomic<int64_t> last_step_{-1};
  std::atomic<int64_t> last_return_ns_{0};     // steady clock, when it returned
  std::atomic<int64_t> compile_ns_at_return_{0};
  std::atomic<int64_t> seed_ms_{0};
  std::atomic<int> link_state_{0};             // 0 not yet, 1 up, 2 closed
  std::atomic<int64_t> last_ack_ns_{0};
  std::atomic<int64_t> last_sent_ns_{0};
  // When the first beat sent after the newest ack went out (0: every beat sent
  // is answered). Only the beat thread writes it; wait_answer_ reads it.
  std::atomic<int64_t> unacked_since_ns_{0};
  std::atomic<int64_t> ack_gap_max_ns_{0};
  std::atomic<int64_t> beats_sent_{0};

  // Rank 0's liveness counters (written by the acceptor thread).
  std::atomic<int64_t> st_rounds_waited_{0};
  std::atomic<int64_t> st_longest_wait_ms_{0};
  std::atomic<int32_t> st_longest_wait_rank_{-1};
  std::atomic<int64_t> st_longest_wait_step_{-1};
  std::atomic<int64_t> st_seed_ms_{0};
  std::atomic<int64_t> st_slowest_step_ms_{0};
  std::atomic<int32_t> st_links_open_{0};
};

// The round as the lockstep route sees it, from the coordinator's fold of the
// reports (pure, for tests).
inline LockstepShape convoy_lockstep_shape(int32_t T_group, int32_t multi_max,
                                           int32_t context_max, bool any_single,
                                           bool any_prefill) {
  LockstepShape s;
  s.tokens = T_group;
  s.multi_rows = multi_max;
  s.context_rows = context_max;
  s.has_single = any_single;
  s.has_prefill = any_prefill;
  return s;
}

// Wire v6: fold one rank's prompt_rows into the round's minimum. A bound of 0
// (none) leaves it as it is; the first positive bound starts it. Pure.
int32_t convoy_prompt_min(int32_t acc, int32_t rows);

// The plan rank 0 sends for one completed round (wire v5): the planner's
// answer on a decode-only round (!any_prefill, multi_max == 0, T_group > 0)
// with a planner; otherwise plan_version 0 and one piece of T_group rows.
// Pure, so tests can call it without sockets.
graphs::ConvoyPieces convoy_round_plan(const graphs::GraphPlanner *planner,
                                       int32_t T_group, bool any_prefill,
                                       int32_t multi_max, int32_t group_max_ctx,
                                       int32_t max_pieces);

// ---------------------------------------------------------------------------
// EP-env bridge (the serve driver's zero-Python gate). The convoy is attached
// iff TND_EP_WORLD_SIZE is present; TND_EP_RANK selects this rank (default 0)
// — the same knobs python/tnd/config.py:78/:87 expose, parsed here in C++ so
// the serve path adds zero Python.
// ---------------------------------------------------------------------------

// True iff TND_EP_WORLD_SIZE is set, non-empty and not "1". A world of 1 attaches the
// convoy only with TND_EP_WORLD1=1 (tests and one-process rigs).
bool convoy_env_present();

// Parse the full ConvoyConfig from env. Throws std::runtime_error (loud) on
// out-of-range world/rank/port or an unparseable bucket list.
//   TND_EP_WORLD_SIZE (required by convoy_env_present), TND_EP_RANK,
//   TND_EP_CONVOY_PORT / MASTER_ADDR / MASTER_PORT (endpoint),
//   TND_EP_CONVOY_TIMEOUT_MS (default 30000),
//   TND_EP_CONVOY_IDLE_MS (default 5),
//   aligned admission from convoy_align_choice (world, MASTER_ADDR,
//   TND_TP_WORLD_SIZE); TND_EP_CONVOY_ALIGN_PREFILL overrides it for A/B runs
//   (0 = off; N = max rounds a new turn is held so the ranks read together),
//   TND_EP_CONVOY_BUCKETS (comma list; default kConvoyGraphBuckets, the
//   ladder python/tnd/cuda_graph.py _CONVOY_BUCKETS captures under the convoy;
//   tnd-serve sets it to the buckets every rank captured).
// max_num_seqs caps the injected bucket list (decode T_group can never exceed
// the per-rank request cap, plan §6.5) exactly like CUDAGraphRunner.__init__:
// buckets above the cap are dropped and max_num_seqs itself is appended if
// absent, so quantization can never inflate a decode-only batch past the
// assembler's max_num_seqs-sized buffers. The cap is convoy_bucket_cap: with
// num_spec_tokens K > 0 a decode row holds K + 1 tokens, so the cap is
// min((K + 1) x max_num_seqs, max_num_tokens) (DeepSeek-V4 MTP pairs, K = 1,
// E4 of); without speculation it is max_num_seqs
// as before. Configuration only: nothing on the wire changes.
int32_t convoy_bucket_cap(int32_t max_num_seqs, int32_t max_num_tokens,
                          int32_t num_spec_tokens);
ConvoyConfig convoy_config_from_env(int32_t max_num_seqs, int32_t max_num_tokens = 0,
                                    int32_t num_spec_tokens = 0);

} // namespace tnd
