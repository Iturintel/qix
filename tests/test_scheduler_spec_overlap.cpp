// Overlap mode with drafting requests: the scheduler accounting of phase A2 of
// the async MTP reserve-for-accept work.
//
// The async serve loop schedules and commits step k, then folds step k-1
// (serve_loop.cpp step_once_async). A verify row of step k is therefore
// scheduled before the scheduler knows how many tokens step k-1 kept. These
// tests drive SchedulerCore in that order, with set_spec_overlap_ok(true), and
// check the plan's rules with numbers:
//   - one placeholder per frame (law 5);
//   - one in-flight entry per row the fold will see (emits_token == 1), popped
//     by that row's own fold;
//   - behind a verify frame the row starts at c + 1 and reserves 2 + 2K
//     positions; behind a plain frame it starts at c and reserves 1 + K;
//   - a verify row moves num_computed_tokens and registers blocks only at its
//     fold, by the tokens it kept;
//   - a row that would owe more than one token, or reserve past the sequence
//     capacity, or that the token budget cut below 1 + K behind a frame, waits
//     for the fold;
//   - a broken in-flight list stops the process instead of corrupting counts
//     (A2 scheduler-accounting review, F1).
// The T-numbers are the plan's test names (§7 A2).
#include <algorithm>
#include <deque>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "csrc/core/block_manager.h"
#include "csrc/core/scheduler_core.h"
#include <gtest/gtest.h>

namespace tnd {
namespace {

constexpr int32_t kBlock = 128; // DeepSeek-V4's block size
constexpr int32_t kK = 1;       // drafts per verify row
constexpr int32_t kHog = 250;   // a BlockManager request index the scheduler never uses

// One scheduled row, copied out of the ScheduleResult.
struct Row {
  uint64_t id = 0;
  int32_t idx = 0;
  int32_t start = 0; // result.num_computed_tokens
  int32_t len = 0;
  int32_t spec_k = 0;
  bool prefill = false;
  bool emits = false;
  int32_t c_at_schedule = 0; // the request's num_computed_tokens at schedule
};

// The tokens the fold reports for a verify row (1 .. 1 + K). Every other row
// reports exactly 1.
using AcceptFn = std::function<int32_t(const Row &, const RequestState &)>;

int32_t accept_all(const Row &r, const RequestState &) { return 1 + r.spec_k; }
int32_t reject_all(const Row &, const RequestState &) { return 1; }

// A request whose law-5 count this file checks: still the row's owner, not
// retired, and drafting (a K = 0 request keeps no in-flight list).
bool tracked_and_live(const RequestState &st, const Row &r) {
  return st.req_id == r.id && st.status != RequestState::FINISHED &&
         st.num_spec_tokens > 0;
}

// accepted_counts, CSR offsets, tokens and finish flags for one fold.
struct RaggedFold {
  std::vector<uint64_t> ids;
  std::vector<int32_t> counts;
  std::vector<uint8_t> fin;
  std::vector<int32_t> offsets, toks;
  std::unique_ptr<bool[]> finished;

  ModelOutput output() {
    offsets.assign(ids.size() + 1, 0);
    for (size_t j = 0; j < ids.size(); ++j)
      offsets[j + 1] = offsets[j] + counts[j];
    toks.assign(offsets.back(), 7);
    finished = std::make_unique<bool[]>(ids.size() + 1);
    for (size_t j = 0; j < ids.size(); ++j)
      finished[j] = fin[j] != 0;
    ModelOutput out{static_cast<int32_t>(ids.size()), ids.data(), nullptr,
                    toks.data(), finished.get()};
    out.accepted_counts = counts.data();
    out.new_token_ids_offset = offsets.data();
    return out;
  }
};

struct Rig {
  BlockManager mgr;
  SchedulerCore sched;
  std::vector<Row> pending; // the step launched and not folded yet
  int64_t preemptions = 0;  // rows preempted over the rig's life
  std::vector<int32_t> reaches; // every row's reservation end, in order
  std::map<uint64_t, bool> finish_at_next_fold;
  int32_t chunk_cap = 0;        // > 0: chunk_fn caps every row at this many tokens
  uint64_t preferred_victim = 0; // with_policy: the only request preempt_fn names

  Rig(int32_t num_blocks, int32_t max_tokens, bool caching,
      int32_t max_blocks_per_seq = 64)
      : mgr(num_blocks, kBlock, 256, caching),
        sched(mgr, max_tokens, /*max_num_seqs=*/16, kBlock, caching,
              max_blocks_per_seq) {
    sched.set_overlap_mode(true);
    sched.set_spec_overlap_ok(true);
  }

  // Installs chunk_fn (the chunk_cap above). With `victims`, also a
  // preempt_fn that names only preferred_victim, and a priority_fn that ranks
  // request `first` ahead of every other request.
  void with_policy(bool victims = false, uint64_t first = 0) {
    SchedulerPolicy p;
    p.chunk_fn = [this](const RequestView &, int32_t budget) {
      return chunk_cap > 0 ? chunk_cap : budget;
    };
    if (victims) {
      p.preempt_fn = [this](const std::vector<RequestView> &views) -> uint64_t {
        for (const RequestView &v : views)
          if (v.req_id == preferred_victim)
            return v.req_id;
        return 0; // nobody: the row waits
      };
      p.priority_fn = [first](const RequestView &v) {
        return v.req_id == first ? -1.0 : static_cast<double>(v.req_id);
      };
    }
    sched.set_policy(std::move(p));
  }

  void add(uint64_t id, int32_t prompt, int32_t max_out, int32_t k = kK,
           int32_t eos_floor = 0) {
    std::vector<int32_t> t(prompt);
    for (int32_t i = 0; i < prompt; ++i)
      t[i] = 1 + i;
    sched.add_request(id, t.data(), prompt, max_out, TaskType::GENERATE,
                      nullptr, k, 0, 0, eos_floor);
  }

  const RequestState &req(uint64_t id) const { return sched.get_request(id); }

  int32_t blocks_of(int32_t idx) const {
    int32_t n = 0;
    mgr.get_request_blocks(idx, &n);
    return n;
  }

  // schedule() + mark + commit, as EngineCore::step_begin_raw.
  std::vector<Row> schedule_and_commit() {
    const ScheduleResult &s = sched.schedule();
    preemptions += s.num_preempted;
    std::vector<Row> rows;
    for (int32_t i = 0; i < s.num_scheduled; ++i) {
      Row r;
      r.id = s.req_ids[i];
      r.idx = s.req_indices[i];
      r.start = s.num_computed_tokens[i];
      r.len = s.num_scheduled_tokens[i];
      r.spec_k = s.spec_k[i];
      r.prefill = s.is_prefill[i];
      r.emits = s.emits_token[i] != 0;
      r.c_at_schedule = sched.get_request_by_index(r.idx).num_computed_tokens;
      rows.push_back(r);
    }
    check_reservations(rows);
    sched.mark_scheduled_ahead();
    sched.commit_scheduled();
    return rows;
  }

  int32_t reported(const Row &r, const AcceptFn &accept) const {
    const RequestState &st = sched.get_request_by_index(r.idx);
    return (r.spec_k > 0 && st.req_id == r.id) ? accept(r, st) : 1;
  }

  bool take_finish(uint64_t id) {
    auto it = finish_at_next_fold.find(id);
    if (it == finish_at_next_fold.end())
      return false;
    const bool fin = it->second;
    finish_at_next_fold.erase(it);
    return fin;
  }

  // Fold `rows` in the ragged form, the way the async collect folds a step
  // with K > 0: only rows with emits_token == 1 (the collect drops the rest).
  void fold(const std::vector<Row> &rows, const AcceptFn &accept) {
    RaggedFold f;
    for (const Row &r : rows) {
      if (!r.emits)
        continue;
      f.ids.push_back(r.id);
      f.counts.push_back(reported(r, accept));
      f.fin.push_back(take_finish(r.id));
    }
    sched.update_from_output(f.output());
    sched.drain_finished();
  }

  // One async step: schedule and commit step k, then fold step k-1.
  std::vector<Row> step(const AcceptFn &accept = accept_all) {
    std::vector<Row> rows = schedule_and_commit();
    fold(pending, accept);
    pending = rows;
    check_law5();
    return rows;
  }

  // Fold the step in flight without scheduling another.
  void drain(const AcceptFn &accept = accept_all) {
    fold(pending, accept);
    pending.clear();
    check_law5();
  }

  // A synchronous step: schedule, commit and fold the same step.
  void sync_step() {
    fold(schedule_and_commit(), accept_all);
    check_law5();
  }

  // Law 5: for every request this scheduler tracks, placeholders equal the
  // in-flight entries that are frames.
  void check_law5() const {
    for (const Row &r : pending) {
      const RequestState &st = sched.get_request_by_index(r.idx);
      if (!tracked_and_live(st, r))
        continue;
      EXPECT_EQ(st.num_output_placeholders, st.in_flight.num_frames())
          << "req " << r.id;
    }
  }

  // Law 2: every row's reservation is in the request's block list. Behind a
  // verify frame (start == c + 1) the reservation ends at c + 2 + 2K.
  void check_reservations(const std::vector<Row> &rows) {
    for (const Row &r : rows) {
      const int32_t c = r.c_at_schedule;
      const bool behind_verify = r.spec_k > 0 && r.start == c + 1;
      const int32_t reach = behind_verify ? c + 2 + 2 * r.spec_k : r.start + r.len;
      EXPECT_GE(blocks_of(r.idx) * kBlock, reach)
          << "req " << r.id << " row at " << r.start << " reserves less than it can write";
      reaches.push_back(reach);
    }
  }

  // Take every free block, so the next allocation fails.
  void hog_free_blocks() {
    const int32_t n = mgr.num_free_blocks();
    if (n == 0)
      return;
    std::vector<int32_t> out(n + 64);
    auto a = mgr.allocate_slots(kHog, blocks_of(kHog) * kBlock, n * kBlock,
                                nullptr, nullptr, 0, out.data());
    ASSERT_TRUE(a.success);
    ASSERT_EQ(mgr.num_free_blocks(), 0);
  }
  void release_hog() { mgr.free_request(kHog); }

  // Runs async steps until `done` holds, at most 200.
  template <typename Done> void step_until(Done done, const AcceptFn &accept) {
    for (int guard = 0; !done(); ++guard) {
      ASSERT_LT(guard, 200) << "the walk never reached its state";
      step(accept);
    }
  }
};

const Row *row_of(const std::vector<Row> &rows, uint64_t id) {
  for (const Row &r : rows)
    if (r.id == id)
      return &r;
  return nullptr;
}

// The only row of a step.
const Row &only(const std::vector<Row> &rows) {
  EXPECT_EQ(rows.size(), 1u);
  return rows.at(0);
}

// A row's start, length and drafts. A row with drafts is never a prefill row.
void expect_row(const Row &r, int32_t start, int32_t len, int32_t spec_k) {
  EXPECT_EQ(r.start, start) << "req " << r.id;
  EXPECT_EQ(r.len, len) << "req " << r.id;
  EXPECT_EQ(r.spec_k, spec_k) << "req " << r.id;
  if (spec_k > 0)
    EXPECT_FALSE(r.prefill) << "req " << r.id;
}

// A request's num_computed_tokens, num_output_tokens and placeholders.
void expect_counts(const RequestState &st, int32_t c, int32_t o, int32_t ph) {
  EXPECT_EQ(st.num_computed_tokens, c) << "req " << st.req_id;
  EXPECT_EQ(st.num_output_tokens, o) << "req " << st.req_id;
  EXPECT_EQ(st.num_output_placeholders, ph) << "req " << st.req_id;
}

enum class Newest { kPlainFrame, kVerifyFrame, kNotAFrame };

// The in-flight list: its size and the kind of its newest entry.
void expect_in_flight(const RequestState &st, int32_t size, Newest kind) {
  ASSERT_EQ(st.in_flight.size(), size) << "req " << st.req_id;
  const InFlightRow n = st.in_flight.newest();
  EXPECT_EQ(n.frame, kind != Newest::kNotAFrame) << "req " << st.req_id;
  EXPECT_EQ(n.verify, kind == Newest::kVerifyFrame) << "req " << st.req_id;
  EXPECT_EQ(n.advanced, kind != Newest::kVerifyFrame) << "req " << st.req_id;
}

// A request's registered blocks, and the longest prefix-cache hit its own
// hashes find.
void expect_cached(const Rig &rig, const RequestState &st, int32_t registered) {
  EXPECT_EQ(st.num_cached_blocks, registered);
  EXPECT_EQ(rig.mgr.find_longest_cache_hit(
                st.block_hash_lo.data(), st.block_hash_hi.data(),
                static_cast<int32_t>(st.block_hash_lo.size())),
            registered);
}

// A request that finished or was aborted with a frame in flight: parked as
// FINISHING with its placeholders, its blocks not yet free.
void expect_parked(const Rig &rig, uint64_t id, int32_t finishing, int32_t free_below) {
  EXPECT_EQ(rig.sched.num_finishing(), finishing);
  EXPECT_EQ(rig.req(id).status, RequestState::FINISHING);
  EXPECT_LT(rig.mgr.num_free_blocks(), free_below);
}

// ---- T19: row start, span and label for both frame kinds ------------------

// First decode row after a single-chunk prompt (plan §3.4, walked case 2).
// Prompt 100 in one row; its commit sets c = 100 and pushes an advanced plain
// frame; owed = 0, owed_after = 1. The next row is a verify row at c = 100
// (exact), 2 tokens, spec_k = 1, is_prefill = 0, reserving 100, 101.
TEST(SpecOverlapT19, FirstRowAfterASingleChunkPrompt) {
  Rig rig(64, 512, false);
  rig.add(1, 100, 200);
  expect_row(only(rig.step()), 0, 100, 0);
  expect_counts(rig.req(1), 100, 0, 1);
  expect_in_flight(rig.req(1), 1, Newest::kPlainFrame);

  // Step 2, then the prompt row's fold: c unchanged (its commit advanced
  // it), o = 1, the verify frame is the only entry.
  const Row r2 = only(rig.step());
  expect_row(r2, 100, 2, 1);
  EXPECT_EQ(rig.blocks_of(r2.idx), 1); // count 102 -> 1 block of 128
  expect_counts(rig.req(1), 100, 1, 1);
  expect_in_flight(rig.req(1), 1, Newest::kVerifyFrame);

  // Step 3, behind the verify frame: start c + 1 = 101, span 4 (count 104).
  // Step 2's fold, fully accepted: c = 102, o = 3, owed 1.
  expect_row(only(rig.step()), 101, 2, 1);
  EXPECT_EQ(rig.reaches.back(), 104);
  expect_counts(rig.req(1), 102, 3, 1);
}

// Steady state behind a verify frame (plan §3.4, walked case 1): prompt 100,
// o = 50, c = 149; frame F (verify) runs at 149, 150. The next row is a verify
// row built at c + 1 = 150, reserving 149 .. 152 (count 153). F rejects: c =
// 150, o = 51. F accepts: c = 151, o = 52.
TEST(SpecOverlapT19, SteadyStateBehindAVerifyFrameAcceptAndReject) {
  for (const int32_t last_gain : {1, 2}) {
    SCOPED_TRACE(last_gain == 1 ? "F rejects" : "F accepts");
    Rig rig(64, 512, false);
    rig.add(1, 100, 400);
    // First verify keeps 1 token, every later one 2: c at schedule time runs
    // 100, 100, 101, 103, ..., so it reaches 149 with o = 50.
    int32_t verify_folds = 0;
    rig.step_until(
        [&] {
          return rig.req(1).num_computed_tokens == 149 &&
                 rig.req(1).num_output_tokens == 50;
        },
        [&](const Row &, const RequestState &) { return ++verify_folds == 1 ? 1 : 2; });
    expect_in_flight(rig.req(1), 1, Newest::kVerifyFrame);
    // F was built at the lower bound 147 + 1 = 148; the previous fold kept 2,
    // so F runs at 149, 150 after the device shift.
    EXPECT_EQ(only(rig.pending).start, 148);
    // The step scheduled now: built at 150, reserving to count 153.
    const Row r = only(rig.step(
        [&](const Row &, const RequestState &) { return last_gain; }));
    expect_row(r, 150, 2, 1);
    EXPECT_EQ(rig.reaches.back(), 153);
    EXPECT_EQ(rig.blocks_of(r.idx), 2);
    expect_counts(rig.req(1), 149 + last_gain, 50 + last_gain, 1);
  }
}

// A 300-token prompt cut 256 + 44 (plan §3.4, walked case 4). The
// intermediate chunk pushes no entry; after the completing chunk's fold the
// list holds only the verify frame, placeholders are 1 and owed is 1; step 3
// is a verify row at 300 with span 2, step 4 a verify row at 301 with span 4;
// the depth guard never skips the request.
TEST(SpecOverlapT19, ChunkedPrompt256Plus44) {
  Rig rig(64, /*max_tokens=*/256, false);
  rig.add(1, 300, 200);
  const Row r1 = only(rig.step());
  expect_row(r1, 0, 256, 0);
  EXPECT_FALSE(r1.emits);
  expect_counts(rig.req(1), 256, 0, 0);
  EXPECT_EQ(rig.req(1).in_flight.size(), 0);

  // [256, 300); step 1 is not folded (no-emit).
  expect_row(only(rig.step()), 256, 44, 0);
  expect_counts(rig.req(1), 300, 0, 1);
  expect_in_flight(rig.req(1), 1, Newest::kPlainFrame);

  // Step 3: owed_after = 0 + 1 = 1. Verify row at c = 300, span 2. Then step
  // 2's fold pops E2: o = 1, owed = 1.
  expect_row(only(rig.step()), 300, 2, 1);
  EXPECT_EQ(rig.reaches.back(), 302);
  expect_counts(rig.req(1), 300, 1, 1);
  expect_in_flight(rig.req(1), 1, Newest::kVerifyFrame);

  // Step 4: behind the verify frame, start 301, span 4 (count 304). Step 3's
  // fold keeps 2: c = 302, o = 3.
  const Row r4 = only(rig.step(accept_all));
  expect_row(r4, 301, 2, 1);
  EXPECT_EQ(rig.reaches.back(), 304);
  EXPECT_EQ(rig.blocks_of(r4.idx), 3);
  expect_counts(rig.req(1), 302, 3, 1);
  EXPECT_EQ(rig.sched.num_in_flight_skipped(), 0);
}

// First decode row after a full prefix-cache hit (plan §3.4, walked case 3),
// on a block-multiple prompt (256: the hit rewinds to 128, row [128, 256)) and
// on a one-block-plus-one-token prompt (129: row [128, 129)). Either prompt row
// holds one placeholder and pushes an advanced plain frame, so the next row is
// a verify row at c = prompt, as after a single-chunk prompt.
TEST(SpecOverlapT19, FirstRowAfterAFullPrefixHit) {
  for (const int32_t prompt : {256, 129}) {
    SCOPED_TRACE("prompt " + std::to_string(prompt));
    Rig rig(64, 512, /*caching=*/true);
    rig.add(1, 256, 400); // registers blocks 0 and 1 at its commit
    rig.step();
    rig.add(2, prompt, 400);
    // The step's rows are kept in a named vector: row_of returns a pointer into it. Reading
    // through a pointer into the temporary `rig.step()` returned was a use after free (start
    // and len read 0 on macOS, 2026-11-28).
    const std::vector<Row> first = rig.step();
    const Row *r2 = row_of(first, 2);
    ASSERT_NE(r2, nullptr);
    EXPECT_EQ(r2->start, 128);
    EXPECT_EQ(r2->len, prompt - 128);
    expect_counts(rig.req(2), prompt, 0, 1);
    expect_in_flight(rig.req(2), 1, Newest::kPlainFrame);
    const std::vector<Row> next = rig.step();
    r2 = row_of(next, 2);
    ASSERT_NE(r2, nullptr);
    expect_row(*r2, prompt, 2, 1);
  }
}

// ---- T7 / T19: a resume replay, owed_after > 1, and a preemption ----------

// Brings request 1 (prompt 250, chunks of 100) to c = `at` (a block boundary)
// on the sync path, then lets it be preempted there: its next row needs a new
// block and the hog holds the rest of the pool. o = at - 249 then. It is
// re-admitted in Phase 2 of the same schedule with the blocks it just freed:
// chunk [0, 100), which emits nothing.
void preempt_at(Rig &rig, int32_t at) {
  rig.add(1, 250, 2000);
  for (int guard = 0; rig.req(1).num_computed_tokens < at; ++guard) {
    ASSERT_LT(guard, 400);
    rig.sync_step();
  }
  expect_counts(rig.req(1), at, at - 249, 0);
  ASSERT_EQ(rig.req(1).preempt_grace, 0);
  rig.hog_free_blocks();
  const Row r = only(rig.step());
  expect_row(r, 0, 100, 0);
  EXPECT_FALSE(r.emits);
  rig.release_hog();
}

// The walk below at c = 384: o = 135, the replay reaches 385.
void preempt_at_384(Rig &rig) { preempt_at(rig, 384); }

// Resume replay that passes the prompt short of prompt + o (plan §3.4, the
// resume walk, with this test's numbers: prompt 250, o = 135, chunks of 100,
// resume target 385). [0,100), [100,200) and [200,300) are short of the target:
// they emit nothing, push nothing and are not folded, although [200,300)
// passes the prompt end. [300,385) reaches the target and pushes F. Its fold
// appends the one real token (o = 136), and the row behind F is a verify row
// at 385 (owed_after = (250 + 135 - 385) + 1 = 1).
//
// Before the resume fix (docs/scheduler/STATUS.md, 2026-11-13) [200,300)
// emitted, pushed an entry R that was not a frame, and its fold appended a
// token (o = 136 at F's commit). owed_after was then 2: the row behind F waited
// for F's fold, and the next schedule ran a 2-token replay row at 385. This
// test pinned that walk; it now pins the fixed one.
TEST(SpecOverlapT7, ResumeReplayShortOfTheTargetPushesNothingThenVerifies) {
  Rig rig(16, /*max_tokens=*/100, false);
  preempt_at_384(rig);
  EXPECT_EQ(rig.req(1).resume_target, 385);
  const Row a = only(rig.step()); // [100, 200)
  expect_row(a, 100, 100, 0);
  EXPECT_FALSE(a.emits);
  EXPECT_EQ(rig.req(1).in_flight.size(), 0);

  const Row r = only(rig.step()); // [200, 300): past the prompt, short of 385
  expect_row(r, 200, 100, 0);
  EXPECT_FALSE(r.emits);
  expect_counts(rig.req(1), 300, 135, 0);
  EXPECT_EQ(rig.req(1).in_flight.size(), 0);

  // [300, 385): F, the target row; [200, 300) is not folded.
  const Row f = only(rig.step());
  expect_row(f, 300, 85, 0);
  EXPECT_TRUE(f.emits);
  expect_counts(rig.req(1), 385, 135, 1);
  expect_in_flight(rig.req(1), 1, Newest::kPlainFrame);

  // Behind F: owed_after = 1, a verify row at 385 (exact). F's fold appends
  // the one real token: o = 136, c stays 385.
  const int64_t waits0 = rig.sched.num_owed_after_waits();
  expect_row(only(rig.step()), 385, 2, 1);
  EXPECT_EQ(rig.sched.num_owed_after_waits(), waits0);
  expect_counts(rig.req(1), 385, 136, 1);
  expect_in_flight(rig.req(1), 1, Newest::kVerifyFrame);
  EXPECT_EQ(static_cast<int32_t>(rig.req(1).token_ids.size()), 386);
}

// The same walk, preempted again while [200, 300) is in flight. That chunk
// emits nothing, so it holds no placeholder and no entry; the request is
// eligible (grace spent) and is preempted and re-admitted at [0, 100). The
// chunk is never folded. The second target equals the first (nothing was
// appended), and the second resume appends exactly one token, at 385.
//
// Before the resume fix the chunk pushed an entry R; its fold popped R after
// the preemption (c = 0, so the mid-prompt gate dropped its token).
TEST(SpecOverlapT7, PreemptedWhileAReplayChunkIsInFlight) {
  Rig rig(16, /*max_tokens=*/100, false);
  preempt_at_384(rig);
  rig.step(); // [100, 200)
  const Row r = only(rig.step()); // [200, 300), in flight
  EXPECT_FALSE(r.emits);
  EXPECT_EQ(rig.req(1).in_flight.size(), 0);
  rig.hog_free_blocks();
  // [300, 385) needs a fourth block: none free, so request 1 is preempted and
  // re-admitted at [0, 100) in the same schedule.
  const Row again = only(rig.step());
  expect_row(again, 0, 100, 0);
  EXPECT_FALSE(again.emits);
  rig.release_hog();
  EXPECT_EQ(rig.req(1).in_flight.size(), 0);
  EXPECT_EQ(rig.req(1).num_output_placeholders, 0);
  EXPECT_EQ(rig.req(1).resume_target, 385);
  EXPECT_EQ(rig.req(1).num_output_tokens, 135);

  for (const int32_t start : {100, 200}) {
    const Row c = only(rig.step());
    expect_row(c, start, 100, 0);
    EXPECT_FALSE(c.emits);
  }
  expect_row(only(rig.step()), 300, 85, 0);
  expect_counts(rig.req(1), 385, 135, 1);
  expect_row(only(rig.step()), 385, 2, 1);
  expect_counts(rig.req(1), 385, 136, 1);
}

// The plain async loop (K = 0, so the request keeps no in-flight list), a
// replay chunk cut to one token short of the target. A one-token row is not a
// prefill row, so mark_scheduled_ahead decides its placeholder. It emits
// nothing, the async collect never folds it, so it must take none; before the
// resume fix an untracked request's one-token row took one regardless of
// emits_token, and with emits_token = 0 nothing would ever give it back.
TEST(SpecOverlapT7, PlainAsyncOneTokenReplayChunkTakesNoPlaceholder) {
  Rig rig(16, /*max_tokens=*/100, false);
  rig.with_policy();
  rig.add(1, 250, 2000, /*k=*/0);
  for (int guard = 0; rig.req(1).num_computed_tokens < 384; ++guard) {
    ASSERT_LT(guard, 400);
    rig.sync_step();
  }
  // K = 0 on the sync path: c = prompt + o - 1 after each fold.
  expect_counts(rig.req(1), 384, 135, 0);
  rig.hog_free_blocks();
  const Row readmit = only(rig.step());
  rig.release_hog();
  expect_row(readmit, 0, 100, 0);
  EXPECT_EQ(rig.req(1).resume_target, 385);
  rig.step(); // [100, 200)
  rig.step(); // [200, 300)
  rig.chunk_cap = 84;
  const Row cut = only(rig.step()); // [300, 384)
  expect_row(cut, 300, 84, 0);
  EXPECT_FALSE(cut.emits);
  rig.chunk_cap = 0;
  // [384, 385): one token, reaches the target, emits, one placeholder.
  const Row last = only(rig.step());
  expect_row(last, 384, 1, 0);
  EXPECT_TRUE(last.emits);
  expect_counts(rig.req(1), 385, 135, 1);
  // Its fold appends the one real token; the next row is a 1-token decode.
  rig.drain();
  expect_counts(rig.req(1), 385, 136, 0);
  expect_row(only(rig.step()), 385, 1, 0);
}

// The same, with the one-token chunk short of the target: [300, 383), then
// [383, 384) one token below the target, then [384, 385).
TEST(SpecOverlapT7, PlainAsyncOneTokenChunkBelowTheTargetTakesNoPlaceholder) {
  Rig rig(16, /*max_tokens=*/100, false);
  rig.with_policy();
  rig.add(1, 250, 2000, /*k=*/0);
  for (int guard = 0; rig.req(1).num_computed_tokens < 384; ++guard) {
    ASSERT_LT(guard, 400);
    rig.sync_step();
  }
  rig.hog_free_blocks();
  only(rig.step()); // preempted, re-admitted at [0, 100)
  rig.release_hog();
  rig.step(); // [100, 200)
  rig.step(); // [200, 300)
  rig.chunk_cap = 83;
  expect_row(only(rig.step()), 300, 83, 0);
  rig.chunk_cap = 1;
  const Row one = only(rig.step()); // [383, 384)
  expect_row(one, 383, 1, 0);
  EXPECT_FALSE(one.prefill);
  EXPECT_FALSE(one.emits);
  expect_counts(rig.req(1), 384, 135, 0);
  const Row last = only(rig.step()); // [384, 385)
  expect_row(last, 384, 1, 0);
  EXPECT_TRUE(last.emits);
  expect_counts(rig.req(1), 385, 135, 1);
  rig.chunk_cap = 0;
  rig.drain();
  expect_counts(rig.req(1), 385, 136, 0);
}

// T7: 8 requests, verify rows that alternate accept and reject, 1,000 steps.
// Every request is scheduled on every step (each has one frame in flight when
// the schedule runs), the depth guard never fires, and law 5 holds after every
// call (Rig::check_law5).
TEST(SpecOverlapT7, AlternatingAcceptAndRejectFor1000Steps) {
  Rig rig(512, 2048, false);
  for (uint64_t id = 1; id <= 8; ++id)
    rig.add(id, 50 + 37 * static_cast<int32_t>(id), 100000);
  int step = 0;
  AcceptFn alt = [&](const Row &r, const RequestState &) {
    return 1 + static_cast<int32_t>((step + r.id) % 2);
  };
  for (step = 0; step < 1000; ++step) {
    const size_t rows = rig.step(alt).size();
    ASSERT_TRUE(step < 2 || rows == 8u) << "step " << step << ": " << rows << " rows";
  }
  EXPECT_EQ(rig.sched.num_in_flight_skipped(), 0);
  EXPECT_EQ(rig.sched.num_owed_after_waits(), 0);
  for (uint64_t id = 1; id <= 8; ++id) {
    const RequestState &st = rig.req(id);
    // Between verify folds every request owes exactly one token.
    EXPECT_EQ(st.num_prompt_tokens + st.num_output_tokens - st.num_computed_tokens, 1);
    EXPECT_GT(st.num_output_tokens, 1400);
  }
  EXPECT_EQ(rig.mgr.debug_validate_block_refs(), "");
}

// ---- T3: registration never covers a rejected draft -----------------------

// A verify row at P = 254 (P mod 128 = 126) rejects its draft at 255. The fold
// appends the corrected token at 255, so the token list has 256 tokens and the
// hash list covers block 1 in full. c = 255, so block 1 (positions 128 .. 255,
// 255 holding the rejected draft's KV) is not registered. The next schedule
// commits a row while the row at 255 is still in flight: a count guessed at
// commit, c + 1 + K = 257, would register block 1 then. Nothing is registered
// until that row folds.
TEST(SpecOverlapT3, RejectionAtBlockBoundaryRegistersNothingRejected) {
  Rig rig(64, 512, /*caching=*/true);
  rig.add(1, 200, 400);
  // Keep 2 everywhere except the verify row that starts at 254.
  rig.step_until([&] { return rig.req(1).num_computed_tokens >= 255; },
                 [](const Row &, const RequestState &st) {
                   return st.num_computed_tokens == 254 ? 1 : 2;
                 });
  const RequestState &st = rig.req(1);
  ASSERT_EQ(st.num_computed_tokens, 255);
  ASSERT_EQ(static_cast<int32_t>(st.token_ids.size()), 256);
  ASSERT_EQ(st.block_hash_lo.size(), 2u); // block 1 is hashable...
  expect_cached(rig, st, 1);              // ...and not registered
  // The negative half of the plan's gate. Today's overlap commit rule moves
  // num_computed by the scheduled 1 + K at commit and then registers every
  // hashed block it covers: min(num_computed / 128, hashed blocks). From this
  // state that is 2, block 1 included, KV of the rejected draft and all. The
  // old rule is gone from the code, so this checks the arithmetic it would
  // apply, not a run of it.
  const int32_t guessed_c = st.num_computed_tokens + 1 + kK;
  EXPECT_EQ(std::min(guessed_c / kBlock, static_cast<int32_t>(st.block_hash_lo.size())), 2);
  const std::vector<Row> next = rig.schedule_and_commit();
  expect_cached(rig, rig.req(1), 1);
  rig.fold(rig.pending, accept_all); // the row at 255 confirms 255 and 256
  rig.pending = next;
  EXPECT_EQ(rig.req(1).num_computed_tokens, 257);
  expect_cached(rig, rig.req(1), 2);
}

// §4.1: one request through three steps across the 256 boundary, K = 1.
// schedule N at c = 251: host row 252, list 2 blocks (count 255). Fold N-1
// keeps 2: c = 253. Schedule N+1: host row 254, list 3 blocks (count 257).
// Fold N keeps 1 (draft at 254 rejected): c = 254, no new block registered.
// Schedule N+2: host row 255, still 3 blocks (count 258). Fold N+1 keeps 2:
// c = 256, block 1 registered.
TEST(SpecOverlapT19, RejectThenAcceptAcrossABlockBoundary) {
  Rig rig(64, 512, /*caching=*/true);
  rig.add(1, 199, 400);
  rig.step_until([&] { return rig.req(1).num_computed_tokens == 251; }, accept_all);
  expect_in_flight(rig.req(1), 1, Newest::kVerifyFrame);
  EXPECT_EQ(rig.req(1).num_cached_blocks, 1);
  struct Expect {
    AcceptFn fold_prev;
    int32_t start, reach, blocks, c_after, cached_after;
  };
  const Expect walk[] = {{accept_all, 252, 255, 2, 253, 1},
                         {reject_all, 254, 257, 3, 254, 1},
                         {accept_all, 255, 258, 3, 256, 2}};
  for (const Expect &e : walk) {
    const Row r = only(rig.step(e.fold_prev));
    const int32_t got[] = {r.start, rig.reaches.back(), rig.blocks_of(r.idx),
                           rig.req(1).num_computed_tokens,
                           rig.req(1).num_cached_blocks};
    const int32_t want[] = {e.start, e.reach, e.blocks, e.c_after, e.cached_after};
    EXPECT_TRUE(std::equal(std::begin(got), std::end(got), std::begin(want)))
        << "start " << got[0] << ", reach " << got[1] << ", blocks " << got[2]
        << ", c " << got[3] << ", registered " << got[4] << "; expected start "
        << e.start;
  }
}

// ---- T8, T18: finish and abort with a frame in flight ---------------------

// The blocks of a scheduler with no live request: all free, no stray refs.
void expect_all_blocks_free(const Rig &rig, int32_t total) {
  EXPECT_EQ(rig.sched.num_finishing(), 0);
  EXPECT_EQ(rig.mgr.num_free_blocks(), total);
  EXPECT_EQ(rig.mgr.debug_validate_block_refs(), "");
}

// T8: a request finishes at the fold of frame N while verify frame N+1 is in
// flight; N+1 rejects its draft. The drain releases N+1's one placeholder, the
// request retires, and every block is back on the free list.
TEST(SpecOverlapT8, FinishWithARejectedFrameInFlightFreesEverything) {
  Rig rig(64, 512, false);
  rig.add(1, 100, 400);
  for (int i = 0; i < 5; ++i)
    rig.step();
  ASSERT_EQ(rig.req(1).num_output_placeholders, 1);
  rig.finish_at_next_fold[1] = true;
  rig.step(); // schedules N+1, folds N with finished = true
  expect_parked(rig, 1, 1, 64);
  EXPECT_EQ(rig.req(1).num_output_placeholders, 1);
  rig.drain(reject_all);
  expect_all_blocks_free(rig, 64);
}

// T8 with two verify frames in flight (a driver that schedules twice before it
// folds), aborted: the first drained fold releases one placeholder whatever
// its accepted count, so with an accept (count 2) the request still waits for
// the second frame and keeps its blocks. A drain that released the accepted
// count would retire it at the first fold, while the second frame still writes
// its blocks.
TEST(SpecOverlapT8, AbortWithTwoVerifyFramesDrainsOneFrameAtATime) {
  for (const bool accept_first : {true, false}) {
    SCOPED_TRACE(accept_first ? "first drained frame accepts" : "first drained frame rejects");
    Rig rig(64, 512, false);
    rig.add(1, 100, 400);
    for (int i = 0; i < 5; ++i)
      rig.step();
    const std::vector<Row> second = rig.schedule_and_commit();
    ASSERT_EQ(rig.req(1).in_flight.size(), 2);
    ASSERT_EQ(rig.req(1).in_flight.num_frames(), 2);
    ASSERT_EQ(rig.req(1).num_output_placeholders, 2);
    rig.sched.abort_request(1);
    const int32_t held = rig.mgr.num_free_blocks();
    rig.fold(rig.pending, accept_first ? accept_all : reject_all);
    rig.pending = second;
    expect_parked(rig, 1, 1, 64);
    EXPECT_EQ(rig.req(1).num_output_placeholders, 1);
    EXPECT_EQ(rig.mgr.num_free_blocks(), held) << "blocks freed with a frame in flight";
    rig.drain(accept_first ? reject_all : accept_all);
    expect_all_blocks_free(rig, 64);
  }
}

// T18: a request that finishes, and one that is aborted, with a frame in
// flight go to FINISHING and keep their blocks until the drain.
TEST(SpecOverlapT18, AbortWithAFrameInFlightKeepsBlocksUntilTheLastFold) {
  Rig rig(64, 512, false);
  rig.add(1, 100, 400);
  rig.add(2, 120, 400);
  for (int i = 0; i < 4; ++i)
    rig.step();
  const int32_t held = rig.mgr.num_free_blocks();
  rig.sched.abort_request(1);
  EXPECT_EQ(rig.req(1).status, RequestState::FINISHING);
  EXPECT_EQ(rig.mgr.num_free_blocks(), held);
  rig.finish_at_next_fold[2] = true;
  // Nothing for 1; 1 retires at this fold; 2 finishes here and parks.
  EXPECT_EQ(row_of(rig.step(), 1), nullptr);
  expect_parked(rig, 2, 1, 64);
  rig.drain();
  expect_all_blocks_free(rig, 64);
}

// T18, during a resume replay: the request is aborted while [200, 300) (short
// of the target 385: no placeholder, no entry, never folded) and F ([300, 385),
// one placeholder) are both in flight. The collect of [200, 300)'s step folds
// nothing for the request, which must not retire: F still writes its blocks.
// F's fold retires it and every block returns to the free list. (Before the
// resume fix [200, 300) pushed an entry R, and its fold popped R.)
TEST(SpecOverlapT18, AbortDuringAResumeReplayWaitsForTheLastFrame) {
  Rig rig(16, /*max_tokens=*/100, false);
  preempt_at_384(rig);
  rig.step();                                     // [100, 200)
  rig.step();                                     // [200, 300)
  const std::vector<Row> f = rig.schedule_and_commit(); // [300, 385): F
  ASSERT_EQ(rig.req(1).in_flight.size(), 1);
  ASSERT_EQ(rig.req(1).num_output_placeholders, 1);
  rig.sched.abort_request(1);
  EXPECT_EQ(rig.req(1).status, RequestState::FINISHING);
  const int32_t held = rig.mgr.num_free_blocks();
  rig.fold(rig.pending, accept_all); // [200, 300)'s step: nothing to fold
  rig.pending = f;
  EXPECT_EQ(rig.sched.num_finishing(), 1) << "retired while F is in flight";
  EXPECT_EQ(rig.mgr.num_free_blocks(), held);
  rig.drain(); // F's fold
  expect_all_blocks_free(rig, 16);
}

// ---- T17: a request with a frame in flight is never a preemption victim ---

// Behind a verify frame the row reserves 2 + 2K positions, more than the 1 + K
// it writes when the frame rejects. Request 1 reaches c = 253 with a verify
// frame in flight: its next reservation ends at count 257 and needs a third
// block, while 1 + K positions (count 255) fit its two blocks. With the pool
// full, the larger reservation fails. The request is the only preemption
// candidate and has a frame in flight, so it is not preempted (not even by
// itself), the row waits, and nothing changes until the frame folds. A row
// sized 1 + K would have been scheduled here.
TEST(SpecOverlapT17, ALargerReservationThatFailsWaitsAndPreemptsNobody) {
  Rig rig(64, 512, false);
  rig.add(1, 199, 400);
  rig.step_until([&] { return rig.req(1).num_computed_tokens == 253; }, accept_all);
  expect_in_flight(rig.req(1), 1, Newest::kVerifyFrame);
  const int32_t idx = only(rig.pending).idx;
  ASSERT_EQ(rig.blocks_of(idx), 2);
  rig.hog_free_blocks();
  for (int i = 0; i < 2; ++i) {
    EXPECT_EQ(rig.schedule_and_commit().size(), 0u) << "a row short of its reservation ran";
    EXPECT_EQ(rig.req(1).status, RequestState::RUNNING);
    EXPECT_EQ(rig.blocks_of(idx), 2);
    expect_counts(rig.req(1), 253, 55, 1);
  }
  EXPECT_EQ(rig.preemptions, 0);
  rig.release_hog();
  rig.drain(accept_all); // the frame keeps 2: c = 255, o = 57
  expect_counts(rig.req(1), 255, 57, 0);
  // No frame in flight: the sync rule, a verify row at 255 to count 257.
  expect_row(only(rig.step()), 255, 2, 1);
  EXPECT_EQ(rig.blocks_of(idx), 3);
}

// ---- T11: the capacity cap -------------------------------------------------

// Prompt 1,000, max_output 24, capacity 1,024 (8 blocks of 128). With 22
// outputs folded, c = 1,021 and a verify frame runs at 1,021, 1,022. The
// at-max guard passes (23 < 24). The span is 4 and c + 4 = 1,025 > 1,024, so
// the row is not scheduled ahead. After the frame folds (keeps 1: c = 1,022,
// o = 23) there is no frame: the sync rule, a verify row at 1,022 to count
// 1,024.
TEST(SpecOverlapT11, ReservationPastTheCapacityWaitsForTheFold) {
  Rig rig(64, 2048, false, /*max_blocks_per_seq=*/8);
  rig.add(1, 1000, 24);
  int32_t verify_folds = 0;
  rig.step_until([&] { return rig.req(1).num_output_tokens == 22; },
                 [&](const Row &, const RequestState &) {
                   return ++verify_folds == 1 ? 1 : 2;
                 });
  ASSERT_EQ(rig.req(1).num_computed_tokens, 1021);
  expect_in_flight(rig.req(1), 1, Newest::kVerifyFrame);
  EXPECT_EQ(rig.step(reject_all).size(), 0u)
      << "a reservation to count 1,025 passed the capacity";
  expect_row(only(rig.step()), 1022, 2, 1);
  EXPECT_LE(rig.reaches.back(), 1024);
}

// Random accepts for one step of rows that may draft.
AcceptFn random_accept(std::mt19937 &rng) {
  return [&rng](const Row &r, const RequestState &) {
    return 1 + static_cast<int32_t>(rng() % (r.spec_k + 1));
  };
}

// Random traffic near the capacity: no reservation reaches past it, and no
// request holds more than max_blocks_per_seq blocks.
TEST(SpecOverlapT11, NoReservationPassesTheCapacityInARandomRun) {
  Rig rig(256, 4096, false, /*max_blocks_per_seq=*/8);
  std::mt19937 rng(11);
  uint64_t next_id = 1;
  for (int step = 0; step < 1000; ++step) {
    if (rig.sched.num_running() + rig.sched.num_waiting() < 6) {
      const int32_t prompt = 900 + static_cast<int32_t>(rng() % 110);
      rig.add(next_id++, prompt, 1024 - prompt);
    }
    for (const Row &r : rig.step(random_accept(rng)))
      ASSERT_LE(rig.blocks_of(r.idx), 8) << "step " << step;
  }
  EXPECT_LE(*std::max_element(rig.reaches.begin(), rig.reaches.end()), 1024);
  EXPECT_GT(next_id, 20u);
}

// ---- T20: a pool-full step builds no row short of its reservation ---------

// Small pool, many drafting requests, random accepts: preemption and failed
// reservations happen, and every scheduled row's block list covers its whole
// reservation (Rig::check_reservations runs at every schedule).
TEST(SpecOverlapT20, PoolFullStepsNeverBuildAShortRow) {
  Rig rig(24, 1024, false);
  std::mt19937 rng(20);
  uint64_t next_id = 1;
  int64_t rows = 0;
  for (int step = 0; step < 1000; ++step) {
    if (rig.sched.num_running() + rig.sched.num_waiting() < 10)
      rig.add(next_id++, 60 + static_cast<int32_t>(rng() % 300),
              20 + static_cast<int32_t>(rng() % 200));
    rows += static_cast<int64_t>(rig.step(random_accept(rng)).size());
    ASSERT_EQ(rig.mgr.debug_validate_block_refs(), "") << "step " << step;
  }
  EXPECT_GT(rows, 1000);
  EXPECT_GT(next_id, 15u);
  EXPECT_GT(rig.preemptions, 0) << "the pool never ran full";
}

// ---- F1: a broken in-flight list stops instead of corrupting counts -------

// InFlightRows holds at most kCapacity (3) entries, first in first out, also
// across the wrap of its ring. A push on a full list and a pop on an empty one
// return false and change nothing: no entry is dropped or invented.
TEST(SpecOverlapF1, InFlightRowsRefusesInsteadOfDroppingOrInventing) {
  InFlightRows list;
  InFlightRow out;
  EXPECT_FALSE(list.pop_oldest(out));
  EXPECT_TRUE(list.empty());
  const InFlightRow r{false, false, true}, f{true, false, true}, v{true, true, false};
  ASSERT_TRUE(list.push(r)); // the ring's head moves past slot 0
  ASSERT_TRUE(list.pop_oldest(out));
  for (const InFlightRow &e : {r, f, v})
    ASSERT_TRUE(list.push(e));
  // Full: the push is refused and the three entries stay.
  EXPECT_FALSE(list.push(f));
  EXPECT_EQ(list.size(), 3);
  EXPECT_EQ(list.num_frames(), 2);
  for (const InFlightRow &want : {r, f, v}) {
    ASSERT_TRUE(list.pop_oldest(out));
    EXPECT_TRUE(out.frame == want.frame && out.verify == want.verify &&
                out.advanced == want.advanced);
  }
  EXPECT_FALSE(list.pop_oldest(out));
}

// The steps a driver launched and has not folded yet, oldest first.
using Unfolded = std::deque<std::vector<Row>>;

// For every drafting request with a row in `steps`: at most kCapacity
// in-flight entries, and law 5.
void check_lists(const Rig &rig, const Unfolded &steps) {
  for (const std::vector<Row> &rows : steps)
    for (const Row &r : rows) {
      const RequestState &st = rig.sched.get_request_by_index(r.idx);
      if (!tracked_and_live(st, r))
        continue;
      EXPECT_LE(st.in_flight.size(), InFlightRows::kCapacity) << "req " << r.id;
      EXPECT_EQ(st.num_output_placeholders, st.in_flight.num_frames()) << "req " << r.id;
    }
}

// A driver that schedules several times before it folds, during a resume
// replay. Request 1 is preempted at c = 512 (prompt 250, o = 263, so the
// replay runs to the target 513 in chunks of 100). Every chunk short of 513
// emits nothing and pushes nothing, so the request is scheduled at every call
// with an empty list; the chunk that reaches 513 pushes the first frame.
//
// Before the resume fix (docs/scheduler/STATUS.md, 2026-11-13) [200, 300),
// [300, 400) and [400, 500) each pushed an entry R, the list filled at three
// and the fourth schedule left request 1 out (this test was "AFullListWaitsIn
// Phase1"). With R gone, no walk found here fills the list; the full() refusal
// is still covered by InFlightRowsRefusesInsteadOfDroppingOrInventing.
TEST(SpecOverlapF1, ReplayChunksPushNothingWithStepsUnfolded) {
  Rig rig(16, /*max_tokens=*/100, false);
  preempt_at(rig, 512);
  EXPECT_EQ(rig.req(1).resume_target, 513);
  Unfolded steps{rig.pending};
  rig.pending.clear();
  for (const int32_t start : {100, 200, 300, 400}) {
    steps.push_back(rig.schedule_and_commit());
    const Row &r = only(steps.back());
    expect_row(r, start, 100, 0);
    EXPECT_FALSE(r.emits);
    EXPECT_EQ(rig.req(1).in_flight.size(), 0);
  }
  EXPECT_EQ(rig.req(1).num_output_placeholders, 0);
  steps.push_back(rig.schedule_and_commit());
  const Row &f = only(steps.back());
  expect_row(f, 500, 13, 0);
  EXPECT_TRUE(f.emits);
  expect_in_flight(rig.req(1), 1, Newest::kPlainFrame);
  check_lists(rig, steps);
  while (!steps.empty()) {
    rig.fold(steps.front(), accept_all);
    steps.pop_front();
  }
  expect_counts(rig.req(1), 513, 264, 0);
}

// Request 2 (plain, ranked first, so it stays ahead of request 1 in the
// running list) prefills a 3,000-token prompt in chunks of 100 while request 1
// replays. Then the cap is lifted and the pool is full: request 2's whole
// remaining prompt finds no blocks and preempts request 1 (preempt_fn names
// it; it holds no placeholder, so it is eligible) while three of its replay
// chunks are unfolded. Those chunks emit nothing and left no entry, so
// request 1's list is empty and Phase 2 is not held back by it.
//
// Before the resume fix the three chunks held three entries R, the list was
// full, and Phase 2 stopped instead of re-admitting request 1 until the three
// folds (this test was "AFullListWaitsInPhase2").
TEST(SpecOverlapF1, APreemptionWithReplayChunksUnfoldedLeavesNoEntries) {
  Rig rig(48, /*max_tokens=*/4096, false);
  rig.with_policy(/*victims=*/true, /*first=*/2);
  rig.chunk_cap = 100;
  rig.add(1, 250, 2000);
  for (int guard = 0; rig.req(1).num_computed_tokens < 512; ++guard) {
    ASSERT_LT(guard, 400);
    rig.sync_step();
  }
  rig.add(2, 3000, 10, /*k=*/0);
  rig.preferred_victim = 1;
  rig.hog_free_blocks();
  const std::vector<Row> readmit = rig.step(); // 1 preempted; 2 then 1 admitted
  rig.release_hog();
  ASSERT_EQ(readmit.size(), 2u);
  EXPECT_EQ(readmit[0].id, 2u);
  expect_row(*row_of(readmit, 1), 0, 100, 0);
  Unfolded steps{rig.pending};
  rig.pending.clear();
  for (const int32_t start : {100, 200, 300, 400}) {
    steps.push_back(rig.schedule_and_commit());
    const Row *r = row_of(steps.back(), 1);
    expect_row(*r, start, 100, 0);
    EXPECT_FALSE(r->emits);
  }
  ASSERT_EQ(rig.req(1).in_flight.size(), 0);
  ASSERT_EQ(rig.req(1).preempt_grace, 0);

  const int64_t preempted = rig.preemptions;
  rig.hog_free_blocks();
  rig.chunk_cap = 0;
  const std::vector<Row> rows = rig.schedule_and_commit();
  EXPECT_EQ(rig.preemptions, preempted + 1);
  // Re-admitted in the same schedule with the blocks it freed: its whole
  // prompt, short of the target 513, so it emits nothing.
  const Row *again = row_of(rows, 1);
  ASSERT_NE(again, nullptr) << "Phase 2 did not re-admit request 1";
  expect_row(*again, 0, 250, 0);
  EXPECT_FALSE(again->emits);
  EXPECT_EQ(rig.req(1).in_flight.size(), 0);
  EXPECT_EQ(rig.req(1).resume_target, 513);
  rig.release_hog();
  steps.push_back(rows);
  while (!steps.empty()) {
    rig.fold(steps.front(), accept_all);
    steps.pop_front();
  }
  EXPECT_EQ(rig.req(1).num_output_tokens, 263) << "a replay or prompt row appended";
}

// A legacy (not ragged) fold of `rows`: one token per row that emits.
void fold_legacy(Rig &rig, const std::vector<Row> &rows) {
  std::vector<uint64_t> ids;
  for (const Row &r : rows)
    if (r.emits)
      ids.push_back(r.id);
  std::vector<int32_t> toks(ids.size(), 7);
  std::unique_ptr<bool[]> fin(new bool[ids.size() + 1]());
  rig.sched.update_from_output(ModelOutput{static_cast<int32_t>(ids.size()), ids.data(),
                                           nullptr, toks.data(), fin.get()});
}

// A fold of a row the scheduler never recorded (here: the prompt row folded a
// second time) has no in-flight entry to pop. Nothing tells which rule that
// row followed, so the scheduler stops, in Release as in Debug.
TEST(SpecOverlapF1DeathTest, AFoldWithNoInFlightEntryStops) {
  Rig rig(64, 512, false);
  rig.add(1, 100, 400);
  const std::vector<Row> prompt = rig.step();
  rig.drain();
  ASSERT_EQ(rig.req(1).in_flight.size(), 0);
  EXPECT_DEATH(rig.fold(prompt, accept_all), "no in-flight entry");
}

// A verify row folded in the legacy form, which carries one token and no
// count. The device already applied the row's real accept result, so no host
// fold of it can be right: the scheduler stops, in Release as in Debug.
TEST(SpecOverlapF1DeathTest, AVerifyRowFoldedWithoutACountStops) {
  Rig rig(64, 512, false);
  rig.add(1, 100, 400);
  rig.step();
  rig.step(); // verify row at 100 in flight; the prompt row folded: o = 1
  expect_in_flight(rig.req(1), 1, Newest::kVerifyFrame);
  expect_counts(rig.req(1), 100, 1, 1);
  EXPECT_DEATH(fold_legacy(rig, rig.pending), "verify row folded without accepted_counts");
}

// Neither switch may change while a drafting request exists (Debug assert in
// the setter): its rows in flight would be folded by another rule. Setting a
// switch to the value it has is allowed, and so is a change once the last
// drafting request is gone.
#ifndef NDEBUG
TEST(SpecOverlapF1DeathTest, ASwitchChangedWithADraftingRequestAsserts) {
  Rig rig(64, 512, false);
  rig.add(1, 100, 400);
  rig.step();
  rig.sched.set_spec_overlap_ok(true);
  rig.sched.set_overlap_mode(true);
  EXPECT_DEATH(rig.sched.set_spec_overlap_ok(false), "set_spec_overlap_ok changed");
  EXPECT_DEATH(rig.sched.set_overlap_mode(false), "set_overlap_mode changed");
}
#endif

TEST(SpecOverlapF1, ASwitchMayChangeWithNoDraftingRequest) {
  BlockManager mgr(64, kBlock, 256, false);
  SchedulerCore sched(mgr, 512, 16, kBlock, false, 64);
  sched.set_overlap_mode(true);
  sched.set_spec_overlap_ok(true);
  std::vector<int32_t> t(100, 5);
  sched.add_request(1, t.data(), 100, 50, TaskType::GENERATE, nullptr, /*spec=*/0);
  sched.set_spec_overlap_ok(false);
  sched.set_overlap_mode(false);
  EXPECT_FALSE(sched.spec_overlap_ok());
  EXPECT_FALSE(sched.overlap_mode());
}

// Without set_spec_overlap_ok, overlap mode with a drafting request is still
// refused (Debug assert in schedule()).
#ifndef NDEBUG
TEST(SpecOverlapF1DeathTest, DraftsInOverlapModeWithoutTheSetterAssert) {
  BlockManager mgr(64, kBlock, 256, false);
  SchedulerCore sched(mgr, 512, 16, kBlock, false, 64);
  sched.set_overlap_mode(true);
  std::vector<int32_t> t(100, 5);
  sched.add_request(1, t.data(), 100, 50, TaskType::GENERATE, nullptr, kK);
  EXPECT_DEATH(sched.schedule(), "unless set_spec_overlap_ok");
}
#endif

// ---- F2: behind a frame, a row cut below 1 + K tokens waits ---------------

// Walked case 1 (c = 149, o = 50, a verify frame F at 149, 150 in flight),
// with a chunk cap of 1 on the next schedule: the verify row behind F is cut
// to one token. It waits. F's fold then moves c and o together (c = 149 +
// gain, o = 50 + gain), so the request still owes one token. A one-token row
// scheduled instead would be a plain row at 150 that the commit advances to
// 151; F's fold would then advance c by its gain again.
TEST(SpecOverlapF2, ARowCutBehindAVerifyFrameWaits) {
  for (const int32_t gain : {1, 2}) {
    SCOPED_TRACE(gain == 1 ? "F rejects" : "F accepts");
    Rig rig(64, 512, false);
    rig.with_policy();
    rig.add(1, 100, 400);
    int32_t verify_folds = 0;
    rig.step_until(
        [&] {
          return rig.req(1).num_computed_tokens == 149 &&
                 rig.req(1).num_output_tokens == 50;
        },
        [&](const Row &, const RequestState &) { return ++verify_folds == 1 ? 1 : 2; });
    expect_in_flight(rig.req(1), 1, Newest::kVerifyFrame);
    rig.chunk_cap = 1;
    EXPECT_EQ(rig.step([&](const Row &, const RequestState &) { return gain; }).size(), 0u)
        << "a row cut below 1 + K ran behind a verify frame";
    expect_counts(rig.req(1), 149 + gain, 50 + gain, 0);
    EXPECT_EQ(rig.req(1).in_flight.size(), 0);
    rig.chunk_cap = 0;
    expect_row(only(rig.step()), 149 + gain, 2, 1);
  }
}

// The same cut behind a plain frame: the first decode row after a one-chunk
// prompt (P in flight, owed_after = 1). It waits too (min_row = 1 + K behind
// either kind of frame). After P's fold the sync rule gives a verify row at
// 100. (Behind a plain frame a one-token row would not double-count: this
// pins the rule, it does not guard a count.)
TEST(SpecOverlapF2, ARowCutBehindAPlainFrameWaits) {
  Rig rig(64, 512, false);
  rig.with_policy();
  rig.add(1, 100, 400);
  expect_row(only(rig.step()), 0, 100, 0);
  expect_in_flight(rig.req(1), 1, Newest::kPlainFrame);
  rig.chunk_cap = 1;
  EXPECT_EQ(rig.step().size(), 0u);
  expect_counts(rig.req(1), 100, 1, 0);
  rig.chunk_cap = 0;
  expect_row(only(rig.step()), 100, 2, 1);
}

// A third schedule before any fold (o = 0): the prompt row P and the verify
// row V behind it are in flight. Behind V the request has no confirmed token
// to feed (owed_after = 0), so the row waits; the depth-2 guard does not fire
// while o = 0. num_owed_after_waits() counts only rows that would owe more
// than one token, so this wait is not counted (review F5).
TEST(SpecOverlapF5, OwedAfterZeroWaitsAndIsNotCounted) {
  Rig rig(64, 512, false);
  rig.add(1, 100, 400);
  expect_row(only(rig.schedule_and_commit()), 0, 100, 0);
  expect_row(only(rig.schedule_and_commit()), 100, 2, 1);
  EXPECT_EQ(rig.schedule_and_commit().size(), 0u);
  EXPECT_EQ(rig.req(1).in_flight.size(), 2);
  EXPECT_EQ(rig.sched.num_owed_after_waits(), 0);
}

// ---- F3: a one-token intermediate prompt chunk takes no placeholder -------

// Prompt 100 cut to [0, 50), then to one token [50, 51): a one-token row below
// the prompt end. It is not a prefill row (is_prefill = 0) and samples nothing
// (emits_token = 0), so the async collect never folds it: it takes no
// placeholder and pushes no entry. The completing chunk [51, 100) is the
// request's first frame, and the next row is a verify row at 100.
TEST(SpecOverlapF3, AOneTokenIntermediateChunkTakesNoPlaceholder) {
  Rig rig(64, 512, false);
  rig.with_policy();
  rig.add(1, 100, 400);
  rig.chunk_cap = 50;
  expect_row(only(rig.step()), 0, 50, 0);
  rig.chunk_cap = 1;
  const Row one = only(rig.step());
  expect_row(one, 50, 1, 0);
  EXPECT_FALSE(one.prefill);
  EXPECT_FALSE(one.emits);
  expect_counts(rig.req(1), 51, 0, 0);
  EXPECT_EQ(rig.req(1).in_flight.size(), 0);
  rig.chunk_cap = 0;
  expect_row(only(rig.step()), 51, 49, 0);
  expect_counts(rig.req(1), 100, 0, 1);
  expect_in_flight(rig.req(1), 1, Newest::kPlainFrame);
  expect_row(only(rig.step()), 100, 2, 1);
  expect_counts(rig.req(1), 100, 1, 1);
  expect_in_flight(rig.req(1), 1, Newest::kVerifyFrame);
}

// ---- Drivers other than the async loop's one-step lag ----------------------

// A driver that keeps two steps unfolded (vLLM's batch queue of 2): schedule
// step k, then fold step k - 2. Over 300 steps with random accepts and new
// arrivals, no list holds more than three entries and law 5 holds after every
// call.
TEST(SpecOverlapDriver, ScheduleTwiceBeforeFold) {
  Rig rig(128, 1024, false);
  std::mt19937 rng(5);
  Unfolded steps;
  uint64_t next_id = 1;
  int64_t rows = 0;
  int32_t deepest = 0;
  for (int step = 0; step < 300; ++step) {
    if (rig.sched.num_running() + rig.sched.num_waiting() < 6)
      rig.add(next_id++, 50 + static_cast<int32_t>(rng() % 200),
              20 + static_cast<int32_t>(rng() % 100));
    steps.push_back(rig.schedule_and_commit());
    rows += static_cast<int64_t>(steps.back().size());
    for (const Row &r : steps.back())
      deepest = std::max(deepest, rig.sched.get_request_by_index(r.idx).in_flight.size());
    check_lists(rig, steps);
    if (steps.size() > 2) {
      rig.fold(steps.front(), random_accept(rng));
      steps.pop_front();
      check_lists(rig, steps);
    }
    ASSERT_EQ(rig.mgr.debug_validate_block_refs(), "") << "step " << step;
  }
  EXPECT_EQ(deepest, 2) << "the driver never had two rows of one request in flight";
  EXPECT_GT(rows, 900);
  EXPECT_GT(next_id, 10u);
}

// K = 0 and K = 1 requests in one scheduler, with aborts, length finishes and
// finish flags. Each step's K = 1 rows fold in the ragged form and its K = 0
// rows in the legacy form, as two update_from_output calls.
struct MixedTraffic {
  Rig rig{160, 2048, false};
  std::mt19937 rng{77};
  std::map<uint64_t, int32_t> k_of;
  std::vector<uint64_t> live; // added, not yet reported finished or aborted
  uint64_t next_id = 1;
  int aborts = 0, flagged = 0;

  void top_up() {
    while (live.size() < 8) {
      const int32_t k = static_cast<int32_t>(rng() % 2);
      k_of[next_id] = k;
      rig.add(next_id, 30 + static_cast<int32_t>(rng() % 300),
              3 + static_cast<int32_t>(rng() % 60), k);
      live.push_back(next_id++);
    }
  }

  void forget(uint64_t id) { live.erase(std::remove(live.begin(), live.end(), id), live.end()); }

  void fold_ragged(const std::vector<Row> &rows) {
    RaggedFold f;
    const AcceptFn accept = random_accept(rng);
    for (const Row &r : rows) {
      f.ids.push_back(r.id);
      f.counts.push_back(rig.reported(r, accept));
      f.fin.push_back(rig.take_finish(r.id));
    }
    rig.sched.update_from_output(f.output());
  }

  void fold_legacy_rows(const std::vector<Row> &rows) {
    std::vector<uint64_t> ids;
    std::unique_ptr<bool[]> fin(new bool[rows.size() + 1]());
    for (const Row &r : rows) {
      fin[ids.size()] = rig.take_finish(r.id);
      ids.push_back(r.id);
    }
    std::vector<int32_t> toks(ids.size(), 7);
    rig.sched.update_from_output(ModelOutput{static_cast<int32_t>(ids.size()), ids.data(),
                                             nullptr, toks.data(), fin.get()});
  }

  // One step's fold; about one plain row in 33 also gets a finish flag.
  void fold_step(const std::vector<Row> &rows) {
    std::vector<Row> drafting, plain;
    for (const Row &r : rows)
      if (r.emits)
        (k_of[r.id] > 0 ? drafting : plain).push_back(r);
    for (const Row &r : plain) {
      const bool flag = rng() % 33 == 0;
      rig.finish_at_next_fold[r.id] = flag;
      flagged += flag;
    }
    fold_ragged(drafting);
    fold_legacy_rows(plain);
  }

  void abort_sometimes() {
    if (rng() % 30 != 0 || live.empty())
      return;
    const uint64_t victim = live[rng() % live.size()];
    rig.sched.abort_request(victim);
    forget(victim);
    ++aborts;
  }

  // Law 5 for each drafting request in the step in flight, at most two
  // placeholders for each plain one.
  void check_counts() const {
    for (const Row &r : rig.pending) {
      const RequestState &st = rig.sched.get_request_by_index(r.idx);
      if (st.req_id != r.id || st.status == RequestState::FINISHED)
        continue;
      const int32_t frames = st.num_spec_tokens > 0 ? st.in_flight.num_frames() : -1;
      EXPECT_TRUE(frames < 0 ? st.num_output_placeholders <= 2
                             : st.num_output_placeholders == frames)
          << "req " << r.id << ": " << st.num_output_placeholders << " placeholders";
    }
  }

  void step() {
    top_up();
    const std::vector<Row> rows = rig.schedule_and_commit();
    fold_step(rig.pending);
    rig.pending = rows;
    for (const FinishedRequestInfo &done : rig.sched.drain_finished())
      forget(done.req_id);
    abort_sometimes();
    check_counts();
  }

  // Fold the last step and abort every live request.
  void wind_down() {
    fold_step(rig.pending);
    rig.pending.clear();
    for (uint64_t id : std::vector<uint64_t>(live))
      rig.sched.abort_request(id);
  }
};

// Over 2,000 async steps of MixedTraffic: law 5 and valid block refs after every
// step; after the last fold and an abort of every live request, nothing is
// running or finishing and every block is free.
TEST(SpecOverlapDriver, MixedKWithAbortsAndFinishesFor2000Steps) {
  MixedTraffic t;
  for (int step = 0; step < 2000; ++step) {
    t.step();
    ASSERT_EQ(t.rig.mgr.debug_validate_block_refs(), "") << "step " << step;
  }
  t.wind_down();
  EXPECT_EQ(t.rig.sched.num_finishing() + t.rig.sched.num_running(), 0);
  expect_all_blocks_free(t.rig, 160);
  EXPECT_GT(t.aborts, 30);
  EXPECT_GT(t.flagged, 10);
  EXPECT_GT(t.next_id, 300u) << "too few length finishes";
}

// ---- Window planes take the larger reservation -----------------------------

// With window planes on (BlockManager::enable_window_planes), sync_window_planes
// holds the blocks a row writes. Behind a verify frame that is the whole 2 + 2K
// reservation. At c = 253 the reservation ends at count 257, so block 2
// (positions 256 .. 383) must hold a plane, although a frame that rejects
// leaves the row inside block 1.
TEST(SpecOverlapWindowPlanes, PlanesCoverTheLargerReservation) {
  Rig rig(64, 512, false);
  rig.mgr.enable_window_planes(64, kBlock);
  rig.add(1, 199, 400);
  rig.step_until([&] { return rig.req(1).num_computed_tokens == 253; }, accept_all);
  const Row r = only(rig.step(reject_all));
  EXPECT_EQ(r.start, 254);
  EXPECT_EQ(rig.reaches.back(), 257);
  int32_t n = 0;
  const int32_t *blocks = rig.mgr.get_request_blocks(r.idx, &n);
  ASSERT_EQ(n, 3);
  EXPECT_GE(rig.mgr.plane_of(blocks[2]), 0) << "block 2 is reserved but holds no plane";
  EXPECT_EQ(rig.mgr.window_plane_stats().coverage_misses, 0u);
}

// ---- T21: the EOS floor (plan §6, §7 A6) ------------------------------------
//
// A request with eos_floor F > 0 is not scheduled behind a VERIFY frame while
// o + 1 < F: that frame may emit [EOS, d], keep both on the device, and have
// the host cut it to [EOS] while the serve loop's min_tokens floor keeps the
// request running. Behind a plain frame, or with no frame, it is scheduled.
// Request 1 has floor 10, request 2 floor 0 (the control), both K = 1, in one
// rig, folded with every draft accepted and with every draft rejected.

namespace {
// What one schedule of request `id` saw before it ran.
struct FloorObs {
  bool scheduled = false;
  bool behind_verify = false; // the newest in-flight entry was a verify frame
  bool exact = false;         // the row starts at num_computed (no device shift)
  int32_t o = 0;              // num_output_tokens at schedule time
};

std::vector<FloorObs> floor_walk(Rig &rig, uint64_t id, int32_t max_out,
                                 const AcceptFn &accept) {
  std::vector<FloorObs> obs;
  for (int guard = 0; guard < 400; ++guard) {
    const RequestState &st = rig.req(id);
    // stop before the at-max guard (o + 1 >= max) can hold the row back too
    if (st.num_output_tokens + 2 >= max_out)
      break;
    FloorObs ob;
    ob.o = st.num_output_tokens;
    ob.behind_verify = !st.in_flight.empty() && st.in_flight.newest().frame &&
                       !st.in_flight.newest().advanced;
    const std::vector<Row> rows = rig.step(accept);
    if (const Row *r = row_of(rows, id)) {
      ob.scheduled = true;
      ob.exact = r->start == r->c_at_schedule;
    }
    obs.push_back(ob);
  }
  return obs;
}
} // namespace

TEST(SpecOverlapT21, BelowItsFloorARequestWaitsBehindAVerifyFrameOnly) {
  constexpr int32_t kFloor = 10, kMax = 40;
  for (const bool accept : {true, false}) {
    SCOPED_TRACE(accept ? "every draft accepted" : "every draft rejected");
    const AcceptFn fold = accept ? AcceptFn(accept_all) : AcceptFn(reject_all);
    Rig rig(64, 512, false);
    rig.add(1, 20, kMax, kK, kFloor);
    rig.add(2, 24, kMax, kK, 0);
    rig.step(fold); // both prompts
    const int64_t waits_before = rig.sched.num_eos_floor_waits();
    const std::vector<FloorObs> obs = floor_walk(rig, 1, kMax, fold);
    int32_t skipped = 0, below_floor_rows = 0, plain_frame_rows = 0;
    for (size_t s = 0; s < obs.size(); ++s) {
      const FloorObs &ob = obs[s];
      SCOPED_TRACE("step " + std::to_string(s) + ", o " + std::to_string(ob.o));
      const bool below = ob.o + 1 < kFloor;
      if (ob.behind_verify) {
        EXPECT_EQ(ob.scheduled, !below) << "behind a verify frame";
        skipped += ob.scheduled ? 0 : 1;
      } else {
        EXPECT_TRUE(ob.scheduled) << "no verify frame in flight: never held back";
        // with no frame the row starts at c; behind the prompt's plain frame
        // it starts at c too (both exact: no device shift)
        if (ob.scheduled)
          EXPECT_TRUE(ob.exact);
        plain_frame_rows += (below && ob.scheduled) ? 1 : 0;
      }
      below_floor_rows += (below && ob.scheduled) ? 1 : 0;
    }
    EXPECT_GT(skipped, 0) << "the floor never held the request back";
    EXPECT_GT(plain_frame_rows, 0) << "no row below the floor ran without a verify frame";
    EXPECT_EQ(rig.sched.num_eos_floor_waits() - waits_before, skipped);
    // Below the floor the request alternates: a row, then a step held back.
    EXPECT_GT(below_floor_rows, 2);
    // Past the floor it is scheduled on every step, as the control is.
    for (size_t s = 0; s < obs.size(); ++s)
      if (obs[s].o + 1 >= kFloor)
        EXPECT_TRUE(obs[s].scheduled) << "step " << s << " past the floor";
  }
}

// The control: floor 0, and a floor already passed, are scheduled every step,
// behind a verify frame as well (the shift from the carry applies).
TEST(SpecOverlapT21, FloorZeroIsScheduledEveryStep) {
  // id 2: floor 0; id 3: floor 1, where o + 1 < 1 never holds
  for (const uint64_t id : {uint64_t{2}, uint64_t{3}}) {
    Rig r(64, 512, false);
    r.add(id, 24, 40, kK, id == 3 ? 1 : 0);
    r.step();
    const std::vector<FloorObs> obs = floor_walk(r, id, 40, accept_all);
    int32_t behind_verify = 0;
    for (const FloorObs &ob : obs) {
      EXPECT_TRUE(ob.scheduled) << "req " << id << " at o " << ob.o;
      behind_verify += ob.behind_verify ? 1 : 0;
    }
    EXPECT_GT(behind_verify, 5);
    EXPECT_EQ(r.sched.num_eos_floor_waits(), 0);
  }
}

// The counter counts a row held by the floor alone, once (A6 review,
// m4). Capacity 128 (one block), prompt 120, max 8, floor 10, every draft
// rejected: behind a verify frame at c = 125 (o = 6) the row would also pass
// the capacity (125 + 4 > 128), so it waits for two reasons and is not counted.
TEST(SpecOverlapT21, TheCounterCountsRowsHeldByTheFloorAlone) {
  Rig rig(64, 512, false, /*max_blocks_per_seq=*/1);
  rig.add(1, 120, 8, kK, 10);
  rig.step(reject_all);
  int64_t floor_alone = 0, both = 0;
  for (int guard = 0; guard < 40; ++guard) {
    const RequestState &st = rig.req(1);
    if (st.num_output_tokens + 1 >= 8)
      break; // the at-max guard would hold the row too
    const bool behind_verify = !st.in_flight.empty() && st.in_flight.newest().frame &&
                               !st.in_flight.newest().advanced;
    const int32_t c = st.num_computed_tokens;
    const std::vector<Row> rows = rig.step(reject_all);
    if (behind_verify && row_of(rows, 1) == nullptr)
      (c + 4 > 128 ? both : floor_alone) += 1;
  }
  EXPECT_GT(floor_alone, 0);
  EXPECT_GT(both, 0) << "no row held by the floor and the capacity together";
  EXPECT_EQ(rig.sched.num_eos_floor_waits(), floor_alone);
}

// The floor reaches the scheduler through add_request; a negative value is 0.
TEST(SpecOverlapT21, TheFloorIsStoredAtAdmission) {
  Rig rig(64, 512, false);
  rig.add(1, 20, 40, kK, 16);
  rig.add(2, 20, 40, kK, -5);
  rig.add(3, 20, 40, kK);
  EXPECT_EQ(rig.req(1).eos_floor, 16);
  EXPECT_EQ(rig.req(2).eos_floor, 0);
  EXPECT_EQ(rig.req(3).eos_floor, 0);
}

// The floor changes nothing outside the tracked schedule: on the synchronous
// path (overlap off) a floor request runs every step, and its rows are those
// of a request without a floor.
TEST(SpecOverlapT21, TheSynchronousPathIgnoresTheFloor) {
  std::vector<std::vector<int32_t>> starts(2);
  for (int f = 0; f < 2; ++f) {
    BlockManager mgr(64, kBlock, 256, false);
    SchedulerCore s(mgr, 512, 16, kBlock, false, 64);
    std::vector<int32_t> t(20, 3);
    s.add_request(1, t.data(), 20, 30, TaskType::GENERATE, nullptr, kK, 0, 0,
                  f == 0 ? 0 : 25);
    for (int step = 0; step < 12; ++step) {
      const ScheduleResult &r = s.schedule();
      ASSERT_EQ(r.num_scheduled, 1);
      starts[f].push_back(r.num_computed_tokens[0]);
      const uint64_t id = 1;
      const int32_t cnt = r.spec_k[0] > 0 ? 2 : 1;
      std::vector<int32_t> toks(cnt, 7), off{0, cnt};
      bool fin = false;
      ModelOutput out{1, &id, nullptr, toks.data(), &fin};
      out.accepted_counts = &cnt;
      out.new_token_ids_offset = off.data();
      s.update_from_output(out);
    }
    EXPECT_EQ(s.num_eos_floor_waits(), 0);
  }
  EXPECT_EQ(starts[0], starts[1]);
}

// ---- A forward out of memory under tracked frames (undo_failed_rows) ------
//
// The serve loop's recover_forward_oom_ folds step k-1, then undoes step k,
// whose forward raised. A verify row's commit did not move num_computed
// (commit_tracked_row_); only its fold would have. So the undo must leave
// num_computed where the fold of k-1 put it. Before the fix it subtracted the
// row's 1 + K tokens, and the retried row was a short replay at c - 1 - K.
// undo_failed_rows for request 1's row `k` of the failed step, retried.
void undo_retry(Rig &rig, const Row &k) {
  const uint64_t id = 1;
  const int32_t nt = k.len;
  const uint8_t requeue = 1;
  rig.sched.undo_failed_rows(&id, &nt, &requeue, 1);
}

// After the undo: the status and num_computed, and no frame of the failed
// step left (no in-flight entry, no placeholder).
void expect_undone(const RequestState &st, RequestState::Status status, int32_t c) {
  EXPECT_EQ(st.status, status);
  EXPECT_EQ(st.num_computed_tokens, c)
      << "the undo took back what the commit did not advance, or kept what it did";
  EXPECT_EQ(st.in_flight.size() + st.num_output_placeholders, 0);
}

// Brings request 1 (prompt 100, every draft kept) to a verify row `k` that
// is committed with a verify frame in flight before it, then folds that frame
// (the serve loop collects step k-1 before it undoes step k).
void fail_a_verify_row(Rig &rig, Row &k) {
  rig.add(1, 100, 400);
  for (int i = 0; i < 6; ++i)
    rig.step(accept_all);
  ASSERT_EQ(rig.req(1).in_flight.size(), 1);
  k = only(rig.schedule_and_commit()); // step k: its launch fails
  ASSERT_GT(k.spec_k, 0) << "step k is a verify row";
  rig.fold(rig.pending, accept_all);
  rig.pending.clear();
}

TEST(SpecOverlapForwardOom, AFailedVerifyRowKeepsNumComputed) {
  Rig rig(64, 512, false);
  Row k;
  fail_a_verify_row(rig, k);
  const int32_t c_ok = 100 + rig.req(1).num_output_tokens - 1;
  ASSERT_EQ(rig.req(1).num_computed_tokens, c_ok);
  undo_retry(rig, k);
  expect_undone(rig.req(1), RequestState::RUNNING, c_ok);
  // a verify row again, not a replay at c_ok - 1 - K
  expect_row(only(rig.schedule_and_commit()), c_ok, 1 + kK, kK);
}

// Control: a plain row of a request that tracks frames, whose commit did move
// num_computed, is still taken back. The row is the first resume-replay chunk
// [0, 100) of a request with output tokens (o = 135), so it stays RUNNING and
// only the subtraction brings num_computed back to 0.
TEST(SpecOverlapForwardOom, AFailedPlainTrackedRowIsStillTakenBack) {
  Rig rig(16, /*max_tokens=*/100, false);
  preempt_at_384(rig); // pending: the replay chunk [0, 100), committed
  const Row k = only(rig.pending);
  ASSERT_EQ(k.spec_k, 0);
  ASSERT_EQ(rig.req(1).num_computed_tokens, 100);
  rig.pending.clear();
  undo_retry(rig, k);
  expect_undone(rig.req(1), RequestState::RUNNING, 0);
  expect_row(only(rig.schedule_and_commit()), 0, 100, 0);
}

// Control: the prompt row (plain, no output yet) goes back to the waiting
// queue with num_computed 0 and its spec slot released.
TEST(SpecOverlapForwardOom, AFailedPromptRowRequeues) {
  Rig rig(64, 512, false);
  rig.add(1, 100, 400);
  const Row k = only(rig.schedule_and_commit());
  ASSERT_EQ(k.spec_k, 0);
  undo_retry(rig, k);
  expect_undone(rig.req(1), RequestState::WAITING, 0);
  EXPECT_EQ(rig.req(1).spec_slot, -1);
}

} // namespace
} // namespace tnd
