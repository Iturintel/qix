#pragma once

// GraphPlanner: one CUDA-graph planner for every model
// (moved from Python to C++ so every model shares one plan).
//
// A model declares FAMILIES (one kind of forward at one context limit) and the
// RECORDINGS it captured in each (a row count per slot). The planner keeps a
// cost model per family, fitted from timed steps, and publishes a PLAN TABLE:
// for every unit count u = ceil(rows / quantum) of every family, one 16-byte
// PlanEntry -- run eagerly, or replay a cover of recordings.
//
// Three threads touch it:
//   * driver (BatchAssembler::assemble): plan_step() reads the published table
//     under a seqlock, claims a sample-ring slot, consumes an explore flag. No
//     lock, no allocation, no syscall.
//   * runner (Python): begin()/end() record two CUDA events per timed step part;
//     the capture protocol (take_work/room/recording_ready/recording_dropped)
//     only when StepPlan::pending says work waits.
//   * planner (std::thread, start()): polls the events, folds clean samples
//     into the fits, rebuilds the changed families, publishes a new table only
//     when a plan changes, decides when to record a new size.
//
// Host-only: CUDA events go through the driver API resolved at run time
// (graph_planner.cpp, cuda_driver_events), so libtnd_paged_core links no CUDA
// and every test runs on any host with a fake EventSource.

#include <atomic>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace tnd {
namespace graphs {

// 64: V4 with MTP registers up to 9 verify families on top of the 14 decode and
// chunk families of the 2026-11-10 2xB200 run (plan §11.3 question 7). A family
// id still fits a uint8 below kNone.
constexpr int kMaxFamilies = 64;
constexpr int kMaxSlots = 64;     // recordings per family; a slot id fits a uint8
constexpr int kMaxPieces = 8;     // recordings in one cover
constexpr int kRing = 64;         // timed step parts in flight
constexpr uint8_t kNone = 0xFF;

enum class Kind : uint8_t { Decode = 0, Chunk = 1, Prompt = 2, Verify = 3 };

// Route codes, in PlanEntry::route (0/1 only), PlanEntry::alt, StepPlan and RowPlan.
constexpr uint8_t kEager = 0;     // one eager forward
constexpr uint8_t kCover = 1;     // replay the entry's cover, rec[0..npieces)
constexpr uint8_t kRecUp = 2;     // one padded replay of rec_up

// What the model declares at load. Fixed after add_family.
struct FamilySpec {
  Kind kind = Kind::Decode;
  int32_t ctx_limit = INT32_MAX;  // serves contexts <= ctx_limit
  int32_t quantum = 1;            // q, rows per unit
  int32_t max_rows = 1;           // the largest step part, rows
  bool split_ok = true;           // a part may be cut into several replays
  bool pad_ok = true;             // a replay may carry dummy rows
  bool adapt = true;              // may record new sizes while serving
  int32_t min_start = 0;          // chunk: lowest start position
  int32_t start_align = 1;        // chunk: start multiple
};

struct PlanEntry {                // 16 B: four per cache line
  uint8_t route;                  // kEager or kCover: the cheaper at n = u * q
  uint8_t npieces;                // slots in rec[]; 0 = no recording holds n
  uint8_t rec_up;                 // smallest recording holding n (one padded replay); kNone
  uint8_t alt;                    // the no-lock-in option: kEager, kCover or kRecUp
  uint8_t rec[kMaxPieces];        // the cover, largest rows first
  float cover_ms;                 // sum of D over rec[]; graph ms = cover_ms + n * rho
};
static_assert(sizeof(PlanEntry) == 16, "PlanEntry is 16 bytes");

// Attached to every step (BatchAssembler buffer set). Python reads it with one
// struct.unpack_from (tnd/graph_family.py mirrors this layout).
struct alignas(64) StepPlan {
  uint32_t version;               // table version used; 0 = no planner attached
  uint8_t decode_fam;             // kNone: no decode rows, or no family holds max_seq_len
  uint8_t decode_route;           // after the no-lock-in flip: kEager, kCover, kRecUp
  uint8_t flags;                  // bit0 decode clean, bit1 decode explored, bit2 prefill
                                  // explored, bit3 verify explored
  uint8_t prefill_route;          // 0: one eager forward of the multi-token rows; 1: row plans
  int16_t decode_ring;            // sample-ring slots; -1 = untimed
  int16_t prefill_ring;
  uint16_t n_row_plans;
  uint8_t pending;                // capture requests waiting for the runner
  uint8_t prefill_fam;            // the chunk family of the timed multi-token part; kNone
  PlanEntry decode;               // the plan for decode_n rows
  float decode_pred_ms;
  float prefill_pred_ms;
  int32_t decode_n;               // the rows the decode entry was looked up for
  // THE VERIFY PART: the step's rows
  // that carry drafts, run in one forward of their own. The entry is kept
  // without `alt` (spent in plan_step) and `cover_ms` (in verify_pred_ms).
  float verify_pred_ms;
  int16_t verify_ring;            // sample-ring slot; -1 = untimed
  uint16_t verify_n;              // the verify rows the entry was looked up for
  uint8_t verify_fam;             // kNone: no verify rows, or no family holds max_seq_len
  uint8_t verify_route;           // kEager, kCover, kRecUp
  uint8_t verify_npieces;         // slots in verify_rec[]
  uint8_t verify_rec_up;          // kNone
  uint8_t verify_rec[kMaxPieces];
};
static_assert(sizeof(StepPlan) == 64, "StepPlan is 64 bytes");
static_assert(offsetof(StepPlan, verify_pred_ms) == 44 && offsetof(StepPlan, verify_ring) == 48 &&
                  offsetof(StepPlan, verify_n) == 50 && offsetof(StepPlan, verify_fam) == 52 &&
                  offsetof(StepPlan, verify_rec) == 56,
              "StepPlan layout: tnd/graph_family.py _STEP mirrors these offsets");

// A StepPlan that plans nothing: version 0, every family kNone, every ring -1.
inline void clear(StepPlan& sp) {
  std::memset(&sp, 0, sizeof sp);
  sp.decode_fam = sp.prefill_fam = sp.verify_fam = kNone;
  sp.decode_ring = sp.prefill_ring = sp.verify_ring = -1;
  std::memset(sp.decode.rec, kNone, sizeof sp.decode.rec);
  sp.decode.rec_up = sp.verify_rec_up = kNone;
  std::memset(sp.verify_rec, kNone, sizeof sp.verify_rec);
}

// One per multi-token row (length > 1) after the draft rows (`plan_step`'s
// `num_draft_rows`), in batch row order.
struct RowPlan {                  // 32 B
  int32_t start;                  // first position of the row
  int32_t len;                    // rows (tokens) of the row
  int16_t row;                    // batch row
  uint8_t fam;                    // chunk family; kNone
  uint8_t kind;                   // 0 eager (no plan: a prompt, or no family), 1 chunk cover
  uint8_t route;                  // what to execute: kEager, kCover, kRecUp
  uint8_t pad_[3];
  PlanEntry e;
};
static_assert(sizeof(RowPlan) == 32, "RowPlan is 32 bytes");

// The decode plan of one EP convoy step (it rides in convoy wire v5,
// csrc/distributed/convoy_coordinator.h).
// Rank 0's coordinator fills it from rank 0's published table
// (GraphPlanner::convoy_answer); every rank turns it into its own StepPlan
// (GraphPlanner::convoy_plan). The pieces are ROW COUNTS, not slots: slot ids
// are local to each rank's planner, and a replay's MoE exchange depends on its
// rows only.
constexpr int kConvoyPieces = 6;
struct ConvoyPieces {
  uint8_t route = kEager;          // kEager (one eager forward), kCover or kRecUp
  uint8_t npieces = 0;             // rows[] used; 0 with kEager
  uint16_t rows[kConvoyPieces] = {};
  uint32_t version = 0;            // rank 0's table version; 0 = no plan: every rank keeps its own rule
};

// CUDA events, or a fake one in tests.
class EventSource {
 public:
  virtual ~EventSource() = default;
  virtual void* create() = 0;                         // nullptr on failure
  virtual void record(void* ev, uint64_t stream) = 0;
  virtual int query(void* ev) = 0;                    // 1 done, 0 pending, -1 error
  virtual float elapsed_ms(void* e0, void* e1) = 0;   // < 0 on error
  virtual void bind_thread() {}                       // first call on the planner thread
};

// Driver-API events of the CUDA context current on the calling thread, or
// nullptr when libcuda is not loaded in this process or no context is current.
std::unique_ptr<EventSource> cuda_driver_events();

// ---------------------------------------------------------------------------
// Pure arithmetic, exposed for the tests (test_graph_planner.cpp).
// ---------------------------------------------------------------------------
namespace detail {

constexpr float kInf = 3.0e38f;

// D of a size not recorded: linear between the nearest known sizes, along the
// two nearest past either end (tnd.graph_fit.interp_cost, G2).
float interp(const std::map<int32_t, float>& known, int32_t x);

struct BuildInput {
  int32_t quantum = 1;
  int32_t units = 1;               // R: entries for u = 1..R
  bool split_ok = true;
  bool pad_ok = true;
  std::vector<int32_t> rows;       // per slot; 0 = not live
  std::vector<float> D;            // per slot
  float rho = 0.f;                 // real-row cost above a pad row, ms/row
  std::vector<float> eager;        // [u], ms of one eager forward of u * q rows; kInf = unknown
};

// out[u] for u = 0..R (out[0] unused). The PLAN law: a cover holds u units with
// at most kMaxPieces pieces at the least sum of D (ties: fewer pieces), and the
// route is the cheaper of eager and that cover at n = u * q.
void build_entries(const BuildInput& in, std::vector<PlanEntry>& out);

// Least squares over D_0..D_63 (one per slot) and rho on running
// normal-equation sums: a graph sample is "count of each slot in the cover, n".
struct CostFit {
  static constexpr int K = kMaxSlots + 1;   // the last column is rho
  double A[K][K] = {};
  double y[K] = {};
  int64_t n = 0;
  float D[kMaxSlots] = {};
  bool has_D[kMaxSlots] = {};
  float rho = 0.f;

  void add(const uint8_t* slots, int npieces, int32_t real_rows, double ms);
  // Solve over the slots marked live; a singular system keeps the previous
  // solution. Returns true when it solved.
  bool solve(const bool* live);
  // A dropped slot: its last D is folded into the right-hand side.
  void drop(int slot);
};

// Choose a size to record (§10.8). counts[u]: arrivals per unit since the last
// change. Returns {units, saving_ms}; units 0 when nothing saves.
struct AddChoice { int32_t units = 0; double saving = 0.0; bool case_b = false; };
AddChoice choose_add(const BuildInput& in, const std::map<int32_t, float>& known,
                     const std::vector<uint32_t>& counts,
                     const std::vector<uint8_t>& blocked);
// Exact saving of adding `units` (the full DP with and without it).
double add_saving_exact(const BuildInput& in, const std::map<int32_t, float>& known,
                        const std::vector<uint32_t>& counts, int32_t units);
// The same with the new size's D given (load time: a prior when nothing is priced).
double add_saving_with(const BuildInput& in, const std::vector<uint32_t>& counts,
                       int32_t units, double D);

}  // namespace detail

class GraphPlanner {
 public:
  struct Work {
    enum Type : uint8_t { NeedRoom = 0, Capture = 1, DropThenCapture = 2, Refused = 3 };
    Type type = NeedRoom;
    uint32_t id = 0;
    uint8_t fam = kNone, slot = kNone;
    int32_t rows = 0;
    int64_t need_bytes = 0;
    uint8_t warm = 0;              // 1: the family holds a recording, kernels are warm
    uint32_t after_version = 0;    // DropThenCapture: free the drops once a batch carries it
    std::vector<std::pair<uint8_t, uint8_t>> drops;   // (fam, slot)
    // Refused at load: why the want stays open (kWhy*), and for the worth rule
    // (set_kv_bytes) the share of a pass's prefill time the size would save and
    // the share of the KV pool its bytes would take.
    uint8_t why = 0;
    float save_frac = 0.f, byte_frac = 0.f;
  };
  // Work::why of a load-time refusal
  static constexpr uint8_t kWhyRoom = 0;        // needs more than the room
  static constexpr uint8_t kWhySavesNothing = 1;  // replay not cheaper than eager or the cover
  static constexpr uint8_t kWhyBytes = 2;       // saves a smaller share than its bytes take
  static constexpr uint8_t kWhyUnreached = 3;   // no request can reach the family yet (defer)
  struct Costs {
    std::vector<std::pair<int32_t, float>> D;   // (rows, D) per live slot
    float F = 0.f, p = 0.f, rho = 0.f;          // line over D: D_b = F + b p
    float E0 = -1.f, Fe = -1.f, a = -1.f;       // -1: unknown
    int64_t n_graph = 0, n_floor = 0, n_line = 0;
    double cap_ms = 0.0;
  };
  struct RouteStat {
    uint8_t fam, route; bool clean;
    uint64_t n; double pred, meas, abs_err;
  };
  // A clean planned sample dearer than its alternative (the no-lock-in input),
  // fired or not: what the rule saw, for the route log.
  struct Dearer {
    uint8_t fam, route, alt;
    bool fired, priced;
    int32_t n;
    float ms, pred, alt_ms, margin;
    uint32_t version;
  };
  struct Report {
    uint64_t samples = 0, clean = 0, stale = 0, rebuilds = 0, publishes = 0;
    uint64_t ring_full = 0, explores = 0, requests = 0, captures = 0, drops = 0, refused = 0;
    uint64_t outliers = 0;          // clean samples outside the band around their price
    double rebuild_us = 0.0, capture_ms = 0.0, warm_ms = 0.0;
    std::vector<RouteStat> routes;
    std::vector<Dearer> dearer;     // the last 64, oldest first
  };

  GraphPlanner();
  ~GraphPlanner();
  GraphPlanner(const GraphPlanner&) = delete;
  GraphPlanner& operator=(const GraphPlanner&) = delete;

  // ---- load time ----
  int add_family(const FamilySpec& spec);                       // family id
  int add_recording(int fam, int32_t rows, double capture_ms, double warm_ms,
                    int64_t bytes);                              // slot id
  // One load-time sample: `slots` = the replayed cover (empty = an eager forward).
  void seed(int fam, const std::vector<int>& slots, int32_t real_rows, double ms);
  // LOAD-TIME CAPTURES. A size `fam`
  // should record; `need_bytes` what its capture is expected to take (0 =
  // unknown: the family's mean so far). Before or after start().
  void want(int fam, int32_t rows, int64_t need_bytes);
  // The next load-time capture of `fam` within `room_bytes`: one Refused work per
  // open want whose need is above the room (not blocked: `decide` may ask for it
  // again while serving), then at most one Capture work, the open want that saves
  // the most. The runner captures it and calls recording_ready(id, ok, ...).
  // Empty, or refusals only: nothing left. One request in flight per family.
  std::vector<Work> load_next(int fam, int64_t room_bytes);
  // THE WORTH RULE. `kv_bytes` >= 0: the
  // bytes the KV pool holds if no more graphs record (0: a pool that does not
  // grow into freed memory, so a byte is worth nothing to it). load_next then
  // weighs the open wants smallest first and hands out a size only when
  //     S / W0  >  need / kv_bytes
  // S: ms its replay saves over one arrival at every unit count of the family
  // (eager, or the cheapest cover of the sizes recorded so far, as the base);
  // W0: ms of that pass on the base; need: the bytes its capture adds. A size
  // that fails stays an open want (Deferred) that `decide` may record while
  // serving. -1 (the default), or a family with no eager price: every want that
  // fits, the most saving first.
  void set_kv_bytes(int64_t kv_bytes);
  // Every open want of `fam` stays open for serving: no request can reach the
  // family yet. One Refused work per want (why kWhyUnreached).
  std::vector<Work> defer(int fam);
  void set_event_source(std::unique_ptr<EventSource> src);
  void set_adapt(bool on) { adapt_.store(on, std::memory_order_relaxed); }
  // The runner replays the decode half beside an eager prefill half (overlap
  // path): decode samples of mixed steps are not clean, and a prefill plan
  // pays for the decode replayed beside it.
  void set_overlap(bool on) { overlap_.store(on, std::memory_order_relaxed); }
  // The runner is about to capture (true) or has captured (false). While held
  // the planner thread makes no CUDA call: a cuEventQuery from another thread
  // during a global-mode capture invalidates that capture. Returns once no
  // query is in flight.
  void hold_events(bool on);
  // Sizes the tables, publishes version 1, starts the planner thread.
  void start(bool threaded = true);
  void stop();
  // One planner iteration: drain the ring, fit, rebuild, publish, decide.
  void tick();

  // ---- driver: once per step, no lock ----
  // Rows [0, num_decodes) are 1-token decode rows. The next `num_draft_rows`
  // rows are decode rows that carry drafts (a speculative verify row: one
  // confirmed token plus its drafts). The runner runs those in a forward of
  // their own (or, when the step goes ragged, inside the one ragged forward,
  // which reads no row plan), whichever way the step's prompt rows go, so they are no part
  // of the chunk decision: no row plan, and no share of the step's eager
  // price. Every later row of more than one token is a multi-token row.
  // The draft rows get the step's VERIFY PART instead: the entry of the
  // narrowest Verify family that holds max_seq_len, for num_draft_rows units.
  void plan_step(int32_t num_decodes, int32_t num_reqs, int32_t max_seq_len,
                 const int32_t* query_start_loc, const int32_t* positions,
                 StepPlan& sp, RowPlan* rows, int32_t max_row_plans,
                 int32_t num_draft_rows = 0);

  // ---- EP convoy (§10.11), lock-free like plan_step ----
  // Rank 0's coordinator thread, once per decode-only round: the plan for
  // `rows` (T_group) in the decode family that holds `group_max_ctx` (the
  // deepest context of any rank: the slowest lane sets the group's step time).
  // The batch every rank runs is already padded to `rows`, so a graph answer
  // must hold exactly `rows`: the cover when its pieces sum to `rows` and it
  // has at most `max_pieces` pieces, else rec_up when it holds exactly `rows`,
  // else one eager forward. version 0 (no plan) when the planner is not
  // started, no decode family holds the context, or `rows` is past the family.
  ConvoyPieces convoy_answer(int32_t group_max_ctx, int32_t rows, int max_pieces) const;
  // Every rank, after the rendezvous: `sp` from rank 0's answer. The family is
  // this rank's own: the narrowest decode family that holds `max_ctx` and has a
  // recording of every piece size. Untimed (no ring slot), no explore, no
  // capture work. Returns 0 on success. When no such family exists and the
  // answer is one forward of `rows` (eager, or one piece of exactly `rows`),
  // it also returns 0, with no plan in `sp` (version 0, decode_fam kNone): the
  // rank runs its own one-bucket rule, which makes the same MoE exchange. For
  // a split cover it returns the first piece size no family records (> 0), or
  // -1 when no decode family holds `max_ctx`; `sp` then carries no plan.
  int32_t convoy_plan(int32_t max_ctx, int32_t rows, const ConvoyPieces& in,
                      StepPlan& sp) const;

  // ---- runner: around each timed part ----
  void begin(int ring, uint64_t stream);
  // `route` >= 0: the route the runner actually took, when it differs.
  void end(int ring, uint64_t stream, bool clean, int route);
  void discard(int ring);

  // ---- capture protocol (only when StepPlan::pending > 0) ----
  std::vector<Work> take_work();
  Work room(uint32_t id, int64_t room_bytes);
  // !ok with bytes < 0: the capture ran out of memory. The size is refused for
  // room (asked for again when the family changes), not marked failed.
  void recording_ready(uint32_t id, bool ok, double capture_ms, double warm_ms,
                       int64_t bytes, double pad_ms, double real_ms);
  void recording_dropped(int fam, int slot);

  // ---- introspection (logs, tests) ----
  PlanEntry plan(int fam, int32_t rows) const;
  uint8_t family_for(Kind kind, int32_t ctx) const;
  Costs costs(int fam) const;
  Report report() const;
  uint32_t version() const;
  int n_families() const { return static_cast<int>(fams_.size()); }
  int32_t slot_rows(int fam, int slot) const;
  bool started() const { return started_.load(std::memory_order_acquire); }

 private:
  friend struct GraphPlannerPeer;   // tests/test_graph_planner.cpp
  struct Table {
    std::atomic<uint32_t> seq{0};
    std::atomic<uint32_t> version{0};
    std::unique_ptr<std::atomic<uint64_t>[]> w;
    size_t nw = 0;
  };

  struct Fam {
    struct Rec {
      int32_t rows = 0;               // 0 = slot free
      float capture_ms = 0.f, warm_ms = 0.f;
      int64_t bytes = 0;
      uint32_t used = 0;              // replays since the family's last change
      uint32_t live_from = 0;         // the first table version that may name it
      bool dropping = false;          // out of the tables, graph not freed yet
      bool reserved = false;          // a capture request holds the slot
    };
    FamilySpec spec;
    int32_t R = 1;
    Rec rec[kMaxSlots];
    detail::CostFit fit;
    std::map<int32_t, float> known;   // rows -> D of every size ever priced
    std::vector<std::pair<int32_t, float>> eager_seed;
    double floor_sum = 0.0;
    int64_t floor_n = 0;
    double L00 = 0, L01 = 0, L11 = 0, l0 = 0, l1 = 0;
    int64_t line_n = 0;
    float E0 = NAN, Fe = NAN, a = NAN;
    float D[kMaxSlots] = {};
    std::vector<PlanEntry> plan, published;
    std::vector<uint32_t> count;
    std::vector<uint8_t> blocked;
    // [u]: a load-time capture of this size raised; copied into `blocked` at
    // start() and at every change, so no decision asks for it again
    std::vector<uint8_t> failed;
    struct Want {
      // Deferred: the worth rule or defer() left it for serving (decide weighs it as NoRoom)
      enum State : uint8_t { Open = 0, InFlight = 1, Recorded = 2, NoRoom = 3, Failed = 4, Deferred = 5 };
      int32_t rows = 0;
      int64_t bytes = 0;
      State state = Open;
    };
    std::vector<Want> wants;
    double waste = 0.0, next_check = 0.0;
    // Noise: the running mean |measured - predicted| of the clean samples of
    // priced routes, [0] eager, [1] graph. A no-lock-in explore needs a sample
    // dearer than the alternative by 3x this, so options within noise of each
    // other do not flip back and forth.
    double resid[2] = {0.0, 0.0};
    uint32_t resid_n[2] = {0, 0};
    uint32_t outlier_run = 0;         // clean samples in a row outside the band
    uint32_t dearer_run = 0;          // clean planned samples in a row dearer than their alt
    float pub_cost[4] = {NAN, NAN, NAN, NAN};   // rho, E0, Fe, a of the published table
    uint32_t pending_req = 0;
    bool dirty = true;
    double cap_sum = 0.0, bytes_sum = 0.0;
    int cap_n = 0, bytes_n = 0;
  };
  struct Sample {
    std::atomic<uint8_t> state{0};  // 0 free -> 1 claimed -> 2 marked -> 0
    uint8_t fam = 0, route = 0, flags = 0;   // flags: bit0 clean, bit1 explored
    int32_t n = 0;
    uint32_t version = 0;
    uint32_t ticket = 0;
    PlanEntry e{};
    void* ev[2] = {nullptr, nullptr};
  };

  const Table* begin_read(uint32_t* seq) const;
  bool end_read(const Table* t, uint32_t seq) const;
  static PlanEntry read_entry(const Table* t, uint32_t index);
  int claim(uint8_t fam, int32_t n, uint8_t route, const PlanEntry& e, uint8_t flags,
            uint32_t version);
  // `first_row`: the first row that can be a multi-token row (plan_step)
  // the verify part's side effects, after the seqlock read (plan_step)
  void verify_part(uint8_t vf, int32_t nv, const PlanEntry& e, const float* costs,
                   StepPlan& sp);
  void plan_rows(const Table* t, int32_t first_row, int32_t num_reqs,
                 const int32_t* qsl, const int32_t* pos, RowPlan* rows, int32_t cap,
                 int* nrow) const;

  // planner-thread work (mu_ held)
  void process(Sample& s, float ms);
  void rebuild(int f);
  bool moved_since_publish(const Fam& F) const;
  void publish();
  void decide(int f);
  float eager_ms(const Fam& F, int32_t n) const;
  float dhat(const Fam& F, int32_t rows) const;
  double cap_ms(const Fam& F) const;
  void solve_eager(Fam& F);
  void fold_eager_seeds(Fam& F);
  bool any_live(const Fam& F) const;
  double prior_D(int f, int32_t rows) const;
  void make_input(const Fam& F, detail::BuildInput& in) const;
  void run();

  std::vector<std::unique_ptr<Fam>> fams_;
  uint8_t by_kind_[4][kMaxFamilies + 1];
  std::vector<uint32_t> first_;      // entry index of each family's u = 0
  uint32_t n_entries_ = 0;

  std::unique_ptr<Table> tables_[4];
  std::atomic<Table*> cur_{nullptr};
  int cur_idx_ = 0;
  uint32_t version_ = 0;

  std::atomic<uint8_t> explore_[kMaxFamilies];   // 0, or the option to test + 1
  Sample ring_[kRing];
  std::atomic<uint32_t> ring_head_{0};
  std::atomic<uint8_t> pending_{0};
  std::atomic<bool> started_{false};
  std::atomic<bool> adapt_{true};
  std::atomic<bool> overlap_{false};
  int64_t kv_bytes_ = -1;            // mu_: set_kv_bytes; -1 = the worth rule is off
  std::atomic<uint64_t> ring_full_{0};
  bool events_on_ = false;
  std::unique_ptr<EventSource> events_;
  bool events_held_ = false;         // mu_: hold_events(true), a capture in progress

  mutable std::mutex mu_;            // everything below; never taken by the driver
  struct Req { Work w; bool taken = false; };
  std::map<uint32_t, Req> reqs_;
  uint32_t next_req_ = 1;
  Report stats_;
  std::map<uint32_t, RouteStat> routes_;   // key: fam << 8 | route << 1 | clean
  std::vector<Dearer> dearer_;             // ring of the last 64 (dearer_n_ written)
  uint64_t dearer_n_ = 0;

  std::atomic<bool> stop_{false};
  std::mutex cv_mu_;
  std::condition_variable cv_;
  std::thread thread_;
};

}  // namespace graphs
}  // namespace tnd
