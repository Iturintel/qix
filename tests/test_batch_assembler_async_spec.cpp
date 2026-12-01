// The block-table guarantee of phase A3 of
// the async MTP reserve-for-accept work (test T9),
// on the CPU.
//
// On the async serve loop with drafting requests (SchedulerCore overlap mode
// plus set_spec_overlap_ok), a verify row scheduled behind a verify frame is
// built at the lower bound c + 1. On the device it moves by the drafts that
// frame kept (phase A4), up to position c + 1 + 2K. These tests drive
// SchedulerCore and BatchAssembler in the serve loop's order (schedule,
// assemble, mark, commit, then fold the previous step) and check:
//   - a verify row of such a step has the trash block in the block-table column
//     at index = its block-list length, and nothing else changes in its row;
//   - a list of max_blocks_per_seq blocks gets no trash write, and the next
//     row's column 0 is not touched;
//   - the step's max_seq_len is the largest row upper end: c + 2 + 2K behind a
//     verify frame;
//   - row_shift_from_carry is 1 exactly for a verify row behind a verify frame;
//   - every per-row value of such a row is built from the scheduled start
//     c + 1, while RequestState still holds c (A2's "Left for A3");
//   - sync rows and plain async rows are what they were before A3: unused
//     block-table columns keep whatever the buffer held, no
//     row_shift_from_carry array, max_seq_len = max(seq_lens), and every array
//     equal with and without a trash block id set;
//   - the test hook set_short_reservation_for_test leaves the trash column as
//     the only block-table entry for the block the row can overrun into (T4).
#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "csrc/core/batch_assembler.h"
#include "csrc/core/block_manager.h"
#include "csrc/core/scheduler_core.h"
#include <gtest/gtest.h>

namespace tnd {
namespace {

constexpr int32_t kBlock = 128;       // DeepSeek-V4's block size
constexpr int32_t kSeqs = 4;          // max_num_seqs of every rig
constexpr int32_t kTrash = 9000;      // a trash block id no request owns
constexpr int32_t kSentinel = 0x5A5A; // what the block-table buffer held before

enum class Mode { kSync, kPlainAsync, kAsyncSpec };

// One emitting row of a step, kept until its fold.
struct FoldRow {
  uint64_t id;
  int32_t spec_k;
};

// A copy of one assembled step: every array the assembler writes, so a step
// can be compared after the buffer is reused.
struct Snapshot {
  int32_t num_reqs = 0, num_tokens = 0, num_decodes = 0, num_spec_rows = 0;
  int32_t max_seq_len = 0;
  bool has_shift = false;
  std::vector<int32_t> block_table, slot_mapping, seq_lens, qsl, token_ids,
      positions, sample_indices, spec_k, spec_slots, req_indices;
  std::vector<uint8_t> in_flight, shift;
  std::vector<uint64_t> req_ids;
};

Snapshot snap(const BatchAssembler::AssembledBatch &b, int32_t mbps) {
  Snapshot s;
  s.num_reqs = b.num_reqs;
  s.num_tokens = b.num_tokens;
  s.num_decodes = b.num_decodes;
  s.num_spec_rows = b.num_spec_rows;
  s.max_seq_len = b.max_seq_len;
  s.has_shift = b.row_shift_from_carry != nullptr;
  if (b.num_reqs == 0) // a step with no rows: nothing was assembled
    return s;
  auto take = [](auto *p, int32_t n) {
    using T = std::remove_cv_t<std::remove_pointer_t<decltype(p)>>;
    return std::vector<T>(p, p + n);
  };
  s.block_table = take(b.block_table, b.num_reqs * mbps);
  s.slot_mapping = take(b.slot_mapping, b.num_tokens);
  s.seq_lens = take(b.seq_lens, b.num_reqs);
  s.qsl = take(b.query_start_loc, b.num_reqs + 1);
  s.token_ids = take(b.token_ids, b.num_tokens);
  s.positions = take(b.positions, b.num_tokens);
  s.sample_indices = take(b.sample_indices, b.num_reqs);
  s.spec_k = take(b.spec_k, b.num_reqs);
  s.spec_slots = take(b.spec_slots, b.num_reqs);
  s.req_indices = take(b.req_indices, b.num_reqs);
  s.in_flight = take(b.row_token_in_flight, b.num_reqs);
  if (s.has_shift)
    s.shift = take(b.row_shift_from_carry, b.num_reqs);
  s.req_ids = take(b.req_ids, b.num_reqs);
  return s;
}

void expect_same(const Snapshot &a, const Snapshot &b) {
  EXPECT_EQ(a.num_reqs, b.num_reqs);
  EXPECT_EQ(a.num_tokens, b.num_tokens);
  EXPECT_EQ(a.num_decodes, b.num_decodes);
  EXPECT_EQ(a.num_spec_rows, b.num_spec_rows);
  EXPECT_EQ(a.max_seq_len, b.max_seq_len);
  EXPECT_EQ(a.has_shift, b.has_shift);
  EXPECT_EQ(a.block_table, b.block_table);
  EXPECT_EQ(a.slot_mapping, b.slot_mapping);
  EXPECT_EQ(a.seq_lens, b.seq_lens);
  EXPECT_EQ(a.qsl, b.qsl);
  EXPECT_EQ(a.token_ids, b.token_ids);
  EXPECT_EQ(a.positions, b.positions);
  EXPECT_EQ(a.sample_indices, b.sample_indices);
  EXPECT_EQ(a.spec_k, b.spec_k);
  EXPECT_EQ(a.spec_slots, b.spec_slots);
  EXPECT_EQ(a.req_indices, b.req_indices);
  EXPECT_EQ(a.in_flight, b.in_flight);
  EXPECT_EQ(a.shift, b.shift);
  EXPECT_EQ(a.req_ids, b.req_ids);
}

// A scheduler, a block manager and an assembler driven like the serve loop:
// the synchronous step (schedule, assemble, fold) or the async step (schedule,
// assemble, mark, commit, then fold the step before). Folds come in the
// ragged form with every draft accepted, as the sync loop folds a K > 0 step.
// Before each assemble the whole block-table buffer is filled with kSentinel,
// so a column the assembler did not write still reads kSentinel.
struct AsmRig {
  Mode mode;
  int32_t mbps;
  BlockManager mgr;
  SchedulerCore sched;
  BatchAssembler assembler;
  int32_t *bt = nullptr; // the (single) block-table buffer
  std::vector<FoldRow> pending;
  // The request's num_computed_tokens and token count at the last assemble,
  // by batch row.
  std::vector<int32_t> c_at_assemble, tokens_at_assemble;

  AsmRig(Mode m, int32_t trash = kTrash, int32_t max_blocks_per_seq = 8,
         int32_t max_tokens = 512, int32_t blocks = 256)
      : mode(m), mbps(max_blocks_per_seq), mgr(blocks, kBlock, 256, false),
        sched(mgr, max_tokens, kSeqs, kBlock, false, max_blocks_per_seq),
        assembler(kSeqs, max_blocks_per_seq, max_tokens, kBlock) {
    if (m != Mode::kSync)
      sched.set_overlap_mode(true);
    if (m == Mode::kAsyncSpec)
      sched.set_spec_overlap_ok(true);
    if (trash >= 0)
      assembler.set_trash_block(trash);
    // An empty step, only to learn where the block-table buffer lives.
    ScheduleResult empty;
    empty.resize(kSeqs, kSeqs * max_blocks_per_seq);
    bt = assembler.assemble(empty, mgr, sched).block_table;
  }

  void add(uint64_t id, int32_t prompt, int32_t max_out, int32_t k) {
    std::vector<int32_t> t(prompt);
    for (int32_t i = 0; i < prompt; ++i)
      t[i] = 1 + i;
    sched.add_request(id, t.data(), prompt, max_out, TaskType::GENERATE, nullptr, k);
  }

  void fold(const std::vector<FoldRow> &rows) {
    std::vector<uint64_t> ids;
    std::vector<int32_t> counts, offsets{0}, toks;
    for (const FoldRow &r : rows) {
      ids.push_back(r.id);
      counts.push_back(1 + r.spec_k);
      offsets.push_back(offsets.back() + 1 + r.spec_k);
    }
    toks.assign(offsets.back(), 7);
    std::unique_ptr<bool[]> fin(new bool[ids.size() + 1]());
    ModelOutput out{static_cast<int32_t>(ids.size()), ids.data(), nullptr,
                    toks.data(), fin.get()};
    // The plain async loop folds one token per row, without counts.
    if (mode != Mode::kPlainAsync) {
      out.accepted_counts = counts.data();
      out.new_token_ids_offset = offsets.data();
    }
    sched.update_from_output(out);
    sched.drain_finished();
  }

  // One step; returns the assembled batch (valid until the next step).
  BatchAssembler::AssembledBatch step() {
    const ScheduleResult &s = sched.schedule();
    std::vector<FoldRow> rows;
    for (int32_t i = 0; i < s.num_scheduled; ++i)
      if (s.emits_token[i])
        rows.push_back(FoldRow{s.req_ids[i], s.spec_k[i]});
    std::fill_n(bt, kSeqs * mbps, kSentinel);
    BatchAssembler::AssembledBatch b{};
    if (s.num_scheduled > 0)
      b = assembler.assemble(s, mgr, sched);
    EXPECT_TRUE(s.num_scheduled == 0 || b.block_table == bt)
        << "the rig expects one block-table buffer";
    // Taken before the fold, which can free a finished request's blocks.
    c_at_assemble.clear();
    tokens_at_assemble.clear();
    row_lists.clear();
    for (int32_t r = 0; r < b.num_reqs; ++r) {
      const RequestState &st = sched.get_request_by_index(b.req_indices[r]);
      c_at_assemble.push_back(st.num_computed_tokens);
      tokens_at_assemble.push_back(static_cast<int32_t>(st.token_ids.size()));
      int32_t n = 0;
      const int32_t *blocks = mgr.get_request_blocks(b.req_indices[r], &n);
      row_lists.emplace_back(blocks, blocks + n);
    }
    if (mode == Mode::kSync) {
      fold(rows);
      return b;
    }
    sched.mark_scheduled_ahead();
    sched.commit_scheduled();
    fold(pending);
    pending = rows;
    return b;
  }

  // The block list of batch row r of the last step, at its assemble.
  std::vector<std::vector<int32_t>> row_lists;
  int32_t list_len(int32_t r) const { return static_cast<int32_t>(row_lists.at(r).size()); }
  int32_t block(int32_t r, int32_t j) const { return row_lists.at(r).at(j); }
};

// The batch row of request `id`.
int32_t row_of(const BatchAssembler::AssembledBatch &b, uint64_t id) {
  for (int32_t r = 0; r < b.num_reqs; ++r)
    if (b.req_ids[r] == id)
      return r;
  ADD_FAILURE() << "request " << id << " is not in the batch";
  return 0;
}

// Row `r` of the block table: the request's list in columns [0, n), then
// `trash` in column n when trash >= 0, then kSentinel up to the row's end.
void expect_bt_row(const AsmRig &rig, int32_t r, int32_t trash) {
  const int32_t n = rig.list_len(r);
  const int32_t *row = rig.bt + r * rig.mbps;
  for (int32_t j = 0; j < n; ++j)
    EXPECT_EQ(row[j], rig.block(r, j)) << "row " << r << " column " << j;
  for (int32_t j = n; j < rig.mbps; ++j) {
    const int32_t want = (j == n && trash >= 0) ? trash : kSentinel;
    EXPECT_EQ(row[j], want) << "row " << r << " column " << j << " (list length " << n << ")";
  }
}

int32_t max_seq_lens(const BatchAssembler::AssembledBatch &b) {
  int32_t m = 0;
  for (int32_t r = 0; r < b.num_reqs; ++r)
    m = std::max(m, b.seq_lens[r]);
  return m;
}

// ---- T9: the async verify row --------------------------------------------

// Prompt 100 in one row, then a verify row behind the prompt's plain frame
// (start 100, exact), then one behind that verify frame (start c + 1 = 101,
// upper end c + 2 + 2K = 104). Both verify rows get the trash id at column =
// list length (1); only the second is flagged and raises max_seq_len past its
// seq_len (103 -> 104). The prompt row's columns past its list are untouched.
TEST(AssemblerAsyncSpecT9, VerifyRowsGetTheTrashColumnTheFlagAndTheUpperEnd) {
  AsmRig rig(Mode::kAsyncSpec);
  rig.add(1, 100, 50, 1);

  BatchAssembler::AssembledBatch b = rig.step(); // prompt [0, 100)
  ASSERT_EQ(b.num_reqs, 1);
  ASSERT_NE(b.row_shift_from_carry, nullptr);
  EXPECT_EQ(b.row_shift_from_carry[0], 0);
  expect_bt_row(rig, 0, /*trash=*/-1);
  EXPECT_EQ(b.max_seq_len, 100);

  b = rig.step(); // verify behind a plain frame: [100, 102)
  ASSERT_EQ(b.spec_k[0], 1);
  EXPECT_EQ(b.seq_lens[0], 102);
  EXPECT_EQ(b.row_shift_from_carry[0], 0);
  expect_bt_row(rig, 0, kTrash);
  EXPECT_EQ(b.max_seq_len, 102);

  b = rig.step(); // verify behind a verify frame: built at [101, 103)
  ASSERT_EQ(b.spec_k[0], 1);
  EXPECT_EQ(rig.c_at_assemble[0], 100);
  EXPECT_EQ(b.seq_lens[0], 103);
  EXPECT_EQ(b.row_shift_from_carry[0], 1);
  expect_bt_row(rig, 0, kTrash);
  EXPECT_EQ(b.max_seq_len, 104) << "c + 2 + 2K behind a verify frame";
}

TEST(DraftReserveEstimate, VerifyFrameAndPlainDecode) {
  AsmRig spec(Mode::kAsyncSpec);
  spec.add(1, 100, 50, 1);
  spec.step();
  EXPECT_EQ(spec.sched.draft_reserve_estimate_tokens(), 0);
  spec.step();
  EXPECT_EQ(spec.sched.draft_reserve_estimate_tokens(), 0);
  spec.step();
  EXPECT_EQ(spec.sched.draft_reserve_estimate_tokens(), 2);
  spec.sched.abort_request(1);
  spec.sched.schedule();
  EXPECT_EQ(spec.sched.draft_reserve_estimate_tokens(), 0);

  AsmRig plain(Mode::kPlainAsync);
  plain.add(1, 100, 50, 0);
  for (int i = 0; i < 4; ++i) {
    plain.step();
    EXPECT_EQ(plain.sched.draft_reserve_estimate_tokens(), 0);
  }
}

TEST(DraftReserveEstimate, AllocationRetryCountsOnlyTheEmittedRow) {
  AsmRig rig(Mode::kAsyncSpec, kTrash, 8, 512, 2);
  SchedulerPolicy policy;
  policy.chunk_fn = [](const RequestView &r, int32_t budget) {
    return r.req_id == 2 ? std::min(32, budget) : budget;
  };
  rig.sched.set_policy(std::move(policy));
  rig.add(1, 125, 50, 1);
  rig.add(2, 200, 50, 0);
  rig.step();
  rig.step();
  const auto b = rig.step();
  ASSERT_EQ(b.num_reqs, 1);
  EXPECT_EQ(b.req_ids[0], 1u);
  EXPECT_EQ(rig.sched.get_request(2).status, RequestState::WAITING);
  EXPECT_EQ(rig.sched.draft_reserve_estimate_tokens(), 2);
}

TEST(DraftReserveEstimate, DeferredDecodeContributesNothing) {
  // Phase decoupling is disabled under overlap, so its deferred row is plain.
  AsmRig rig(Mode::kSync);
  rig.add(1, 100, 50, 0);
  rig.step();
  rig.sched.set_phase_decouple(true, 0);
  rig.add(2, 100, 50, 0);
  const auto b = rig.step();
  ASSERT_EQ(b.num_reqs, 1);
  EXPECT_EQ(b.req_ids[0], 2u);
  EXPECT_EQ(rig.sched.draft_reserve_estimate_tokens(), 0);
}

// The upper end crosses a block boundary: prompt 125, so behind the verify
// frame c = 125, the row is built at 126, 127 and can reach position 128 on the
// device. The reservation holds block 1 (law 2), so the trash id sits in
// column 2, past it; max_seq_len is 129.
TEST(AssemblerAsyncSpecT9, AnUpperEndInTheNextBlockIsInTheListAndTrashFollows) {
  AsmRig rig(Mode::kAsyncSpec);
  rig.add(1, 125, 50, 1);
  rig.step();
  rig.step();
  const BatchAssembler::AssembledBatch b = rig.step();
  EXPECT_EQ(rig.c_at_assemble[0], 125);
  EXPECT_EQ(b.row_shift_from_carry[0], 1);
  EXPECT_EQ(rig.list_len(0), 2);
  expect_bt_row(rig, 0, kTrash);
  EXPECT_EQ(b.max_seq_len, 129);
}

// max_seq_len is the largest row upper end, over every row. At step 3 request
// 1 is behind its verify frame (seq_len 103, upper end 104) and request 2
// arrives with its prompt row (seq_len = prompt, upper end the same; a prompt
// row gets no trash column and flag 0). Prompt 50: only request 1's upper end
// makes 104, one past every seq_len. Prompt 300: the prompt row is the largest.
TEST(AssemblerAsyncSpecT9, MaxSeqLenIsTheLargestUpperEndOfTheStep) {
  for (const int32_t other_prompt : {50, 300}) {
    SCOPED_TRACE("request 2 prompt " + std::to_string(other_prompt));
    AsmRig rig(Mode::kAsyncSpec);
    rig.add(1, 100, 50, 1);
    rig.step();
    rig.step();
    rig.add(2, other_prompt, 50, 1);
    const BatchAssembler::AssembledBatch b = rig.step();
    ASSERT_EQ(b.num_reqs, 2);
    const int32_t r1 = row_of(b, 1), r2 = row_of(b, 2);
    EXPECT_EQ(b.row_shift_from_carry[r1], 1);
    EXPECT_EQ(b.row_shift_from_carry[r2], 0);
    EXPECT_EQ(b.seq_lens[r1], 103);
    EXPECT_EQ(b.seq_lens[r2], other_prompt);
    EXPECT_EQ(max_seq_lens(b), std::max(103, other_prompt));
    EXPECT_EQ(b.max_seq_len, std::max(104, other_prompt));
    expect_bt_row(rig, r2, /*trash=*/-1);
    expect_bt_row(rig, r1, kTrash);
  }
}

// The full-row edge (plan §4.3 item 2). max_blocks_per_seq 4: a prompt of 400
// holds 4 blocks, so its verify rows have no unused column and get no trash
// write; the next buffer row's column 0 keeps what it held. A prompt of 300
// holds 3 blocks: the trash id goes into the last column of the row.
TEST(AssemblerAsyncSpecT9, AFullListGetsNoTrashWriteAndTheNextRowIsUntouched) {
  for (const int32_t prompt : {400, 300}) {
    SCOPED_TRACE("prompt " + std::to_string(prompt));
    AsmRig rig(Mode::kAsyncSpec, kTrash, /*max_blocks_per_seq=*/4);
    rig.add(1, prompt, 50, 1);
    rig.step();
    for (int step = 2; step <= 3; ++step) {
      const BatchAssembler::AssembledBatch b = rig.step();
      ASSERT_EQ(b.num_reqs, 1);
      ASSERT_EQ(b.spec_k[0], 1);
      EXPECT_EQ(b.row_shift_from_carry[0], step == 3 ? 1 : 0);
      const int32_t n = rig.list_len(0);
      EXPECT_EQ(n, prompt == 400 ? 4 : 3);
      expect_bt_row(rig, 0, n < 4 ? kTrash : -1);
      EXPECT_EQ(rig.bt[1 * rig.mbps + 0], kSentinel)
          << "the next row's column 0 was written";
    }
  }
}

// ---- A2's "Left for A3": result start c + 1, RequestState c -----------------

// Prompt 126: behind the verify frame c = 126, the row is built at 127, 128,
// across a block boundary. Every per-row value comes from the scheduled start
// 127: seq_len, positions, the two slots (block 0 offset 127, block 1 offset
// 0), and the token copy, which finds nothing on the host at 127 (the token
// list holds 127 tokens: prompt 126 + 1 output) and writes 0 in both slots.
// A4's rule flags this 2-token row in flight (nothing to copy): its group 0
// comes from the last-token store.
TEST(AssemblerAsyncSpecLeftForA3, ARowBehindAVerifyFrameIsBuiltFromTheScheduledStart) {
  AsmRig rig(Mode::kAsyncSpec);
  rig.add(1, 126, 50, 1);
  rig.step();
  rig.step();
  const BatchAssembler::AssembledBatch b = rig.step();
  ASSERT_EQ(b.num_reqs, 1);
  EXPECT_EQ(rig.c_at_assemble[0], 126);
  EXPECT_EQ(rig.tokens_at_assemble[0], 127);
  EXPECT_EQ(b.seq_lens[0], 129);
  EXPECT_EQ(b.positions[0], 127);
  EXPECT_EQ(b.positions[1], 128);
  ASSERT_EQ(rig.list_len(0), 2);
  EXPECT_EQ(b.slot_mapping[0], rig.block(0, 0) * kBlock + 127);
  EXPECT_EQ(b.slot_mapping[1], rig.block(0, 1) * kBlock + 0);
  EXPECT_EQ(b.token_ids[0], 0);
  EXPECT_EQ(b.token_ids[1], 0);
  EXPECT_EQ(b.row_token_in_flight[0], 1);
  EXPECT_EQ(b.sample_indices[0], 1);
  EXPECT_EQ(b.query_start_loc[1], 2);
  EXPECT_EQ(b.row_shift_from_carry[0], 1);
  EXPECT_EQ(b.max_seq_len, 130);
}

// ---- T9: sync rows and plain async rows are today's ------------------------

// Two rigs fed the same requests, one with a trash block id set and one
// without, run `steps` steps; every assembled array is equal step by step, no
// step carries row_shift_from_carry, every row's unused block-table columns
// keep kSentinel, and max_seq_len is max(seq_lens).
void expect_rows_are_todays(Mode mode, int32_t k, int steps) {
  AsmRig with(mode, kTrash), without(mode, -1);
  for (AsmRig *rig : {&with, &without}) {
    rig->add(1, 100, 40, k);
    rig->add(2, 130, 40, k);
    rig->add(3, 250, 40, 0);
  }
  for (int s = 0; s < steps; ++s) {
    SCOPED_TRACE("step " + std::to_string(s));
    const BatchAssembler::AssembledBatch a = with.step();
    const Snapshot sa = snap(a, with.mbps);
    for (int32_t r = 0; r < a.num_reqs; ++r)
      expect_bt_row(with, r, /*trash=*/-1);
    EXPECT_EQ(a.row_shift_from_carry, nullptr);
    EXPECT_EQ(a.max_seq_len, max_seq_lens(a));
    const BatchAssembler::AssembledBatch b = without.step();
    expect_same(sa, snap(b, without.mbps));
  }
}

TEST(AssemblerAsyncSpecT9, SyncRowsAreTodaysWithAndWithoutDrafts) {
  expect_rows_are_todays(Mode::kSync, /*k=*/1, 30);
  expect_rows_are_todays(Mode::kSync, /*k=*/0, 30);
}

TEST(AssemblerAsyncSpecT9, PlainAsyncRowsAreTodays) {
  expect_rows_are_todays(Mode::kPlainAsync, /*k=*/0, 30);
}

// On an async verify step the trash write and the flag touch verify rows only:
// rig A runs drafting requests with a trash id, rig B the same with no id.
// Every array is equal except the block-table column at each verify row's
// list length, and each such difference is exactly the trash id in A.
TEST(AssemblerAsyncSpecT9, OnAnAsyncVerifyStepOnlyTheTrashColumnDiffers) {
  AsmRig with(Mode::kAsyncSpec, kTrash), without(Mode::kAsyncSpec, -1);
  for (AsmRig *rig : {&with, &without}) {
    rig->add(1, 100, 40, 1);
    rig->add(2, 300, 40, 1);
    rig->add(3, 60, 40, 1);
  }
  int verify_rows = 0;
  for (int s = 0; s < 30; ++s) {
    SCOPED_TRACE("step " + std::to_string(s));
    Snapshot sa = snap(with.step(), with.mbps);
    const Snapshot sb = snap(without.step(), without.mbps);
    for (int32_t r = 0; r < sa.num_reqs; ++r) {
      if (sa.spec_k[r] == 0)
        continue;
      ++verify_rows;
      const int32_t n = with.list_len(r);
      ASSERT_LT(n, with.mbps);
      EXPECT_EQ(sa.block_table[r * with.mbps + n], kTrash);
      EXPECT_EQ(sb.block_table[r * with.mbps + n], kSentinel);
      sa.block_table[r * with.mbps + n] = kSentinel;
    }
    expect_same(sa, sb);
  }
  EXPECT_GT(verify_rows, 20);
}

// ---- T4's test hook ---------------------------------------------------------

// set_short_reservation_for_test cuts a reservation behind a frame by one
// block. Prompt 125: behind the verify frame (c = 125) the row is built at 126,
// 127, and on the device it can reach position 128, in block 1. Without the
// hook block 1 is in the list (2 blocks, trash in column 2). With it the list
// holds 1 block, so column 1 -- the column a write to position 128 reads --
// is the trash block. Prompt 126: the row itself is built at 127, 128, so its
// slot for position 128 already lands in the trash block on the host.
TEST(AssemblerAsyncSpecT4Hook, ACutReservationLeavesTheTrashBlockInTheOverrunColumn) {
  for (const bool hook : {false, true}) {
    SCOPED_TRACE(hook ? "hook on" : "hook off");
    AsmRig rig(Mode::kAsyncSpec);
    rig.sched.set_short_reservation_for_test(hook);
    rig.add(1, 125, 50, 1);
    rig.step();
    rig.step();
    const BatchAssembler::AssembledBatch b = rig.step();
    EXPECT_EQ(b.row_shift_from_carry[0], 1);
    EXPECT_EQ(rig.list_len(0), hook ? 1 : 2);
    expect_bt_row(rig, 0, kTrash);
    EXPECT_EQ(rig.bt[0 * rig.mbps + (128 / kBlock)], hook ? kTrash : rig.block(0, 1));
    EXPECT_EQ(b.max_seq_len, 129) << "the hook does not move the upper end";
  }
  AsmRig rig(Mode::kAsyncSpec);
  rig.sched.set_short_reservation_for_test(true);
  rig.add(1, 126, 50, 1);
  rig.step();
  rig.step();
  const BatchAssembler::AssembledBatch b = rig.step();
  EXPECT_EQ(rig.list_len(0), 1);
  EXPECT_EQ(b.positions[1], 128);
  EXPECT_EQ(b.slot_mapping[1], kTrash * kBlock + 0);
}

// ---- A3 review m1: an untracked row in an overlap-mode ragged fold

// A request with K = 0 is not tracked: its commit advances num_computed at
// schedule time. Folded in the ragged form (accepted_counts present, as the
// async collect will fold every step from A5 on), it must not advance again.
// Before the fix it did: c moved twice and the request never ran again. Here,
// in the async order, its rows start at 0 (the prompt), then 10, 11, .., 17,
// with set_spec_overlap_ok on and off.
TEST(SchedulerOverlapRaggedFold, AnUntrackedRowAdvancesOnceAndKeepsRunning) {
  for (const bool spec_ok : {true, false}) {
    SCOPED_TRACE(spec_ok ? "set_spec_overlap_ok on" : "plain overlap mode");
    BlockManager mgr(64, kBlock, 16, false);
    SchedulerCore sched(mgr, 512, kSeqs, kBlock, false, 8);
    sched.set_overlap_mode(true);
    sched.set_spec_overlap_ok(spec_ok);
    std::vector<int32_t> prompt(10, 3);
    sched.add_request(1, prompt.data(), 10, 50, TaskType::GENERATE, nullptr, 0);
    bool pending = false;
    for (int step = 0; step < 9; ++step) {
      SCOPED_TRACE("step " + std::to_string(step));
      const ScheduleResult &s = sched.schedule();
      ASSERT_EQ(s.num_scheduled, 1) << "the request stopped running";
      EXPECT_EQ(s.num_computed_tokens[0], step == 0 ? 0 : 9 + step);
      sched.mark_scheduled_ahead();
      sched.commit_scheduled();
      if (pending) { // fold the step before, ragged form, one token
        uint64_t id = 1;
        int32_t tok = 7, count = 1, offsets[2] = {0, 1};
        bool fin = false;
        ModelOutput out{1, &id, nullptr, &tok, &fin};
        out.accepted_counts = &count;
        out.new_token_ids_offset = offsets;
        sched.update_from_output(out);
        sched.drain_finished();
      }
      pending = true;
    }
    EXPECT_EQ(sched.get_request(1).num_computed_tokens, 18);
    EXPECT_EQ(sched.get_request(1).num_output_tokens, 8);
  }
}

// ---- A4: the in-flight flag is "nothing to copy", for a row of any length --
//
// Phase A4 (plan §5, "The assembler"): row_token_in_flight = (copy_count <= 0),
// where copy_count = min(row length, host tokens - row start). A verify row
// behind a frame starts at or past the end of the host token list, so it is
// flagged and its group 0 comes from the last-token store. A row with no frame
// copies its first token from the host and is not flagged.

// The per-row facts of the last step, taken at its assemble.
struct RowFacts {
  int32_t len, start, copy;
  bool flag;
};

std::vector<RowFacts> row_facts(const AsmRig &rig, const BatchAssembler::AssembledBatch &b) {
  std::vector<RowFacts> out;
  for (int32_t r = 0; r < b.num_reqs; ++r) {
    const int32_t len = b.query_start_loc[r + 1] - b.query_start_loc[r];
    const int32_t start = b.positions[b.query_start_loc[r]];
    const int32_t copy = std::min(len, rig.tokens_at_assemble[r] - start);
    out.push_back(RowFacts{len, start, copy, b.row_token_in_flight[r] != 0});
  }
  return out;
}

// Prompt 100: the verify row behind the prompt's plain frame (start 100, the
// host list holds 100 tokens) and the one behind that verify frame (start 101,
// 101 tokens) both have nothing to copy: flagged, both slots 0. The prompt
// row copies 100 tokens: not flagged. Without A4's rule both verify rows read
// 0 (the old rule flagged one-token rows only).
TEST(AssemblerA4InFlight, VerifyRowsBehindEitherFrameKindAreFed) {
  AsmRig rig(Mode::kAsyncSpec);
  rig.add(1, 100, 50, 1);
  BatchAssembler::AssembledBatch b = rig.step(); // prompt
  EXPECT_EQ(b.row_token_in_flight[0], 0);
  EXPECT_EQ(b.token_ids[0], 1);
  for (int step = 2; step <= 3; ++step) {
    SCOPED_TRACE("step " + std::to_string(step));
    b = rig.step();
    ASSERT_EQ(b.spec_k[0], 1);
    EXPECT_EQ(b.positions[0], step == 2 ? 100 : 101);
    EXPECT_EQ(b.row_shift_from_carry[0], step == 2 ? 0 : 1);
    EXPECT_EQ(b.row_token_in_flight[0], 1);
    EXPECT_EQ(b.token_ids[0], 0);
    EXPECT_EQ(b.token_ids[1], 0);
  }
}

// Over many steps of three request mixes, every row's flag is exactly
// copy_count <= 0. On the sync loop and the plain async loop no row of two or
// more tokens has copy_count <= 0, so those loops flag exactly the rows the
// old one-token rule flagged: A4 changes no row there. On the async verify
// loop every row the rule newly flags is a verify row fed from the store
// (copy 0). A verify row that copies its group 0 from the host (copy 1) is
// checked on the sync loop: an async row with no frame (after a wait at the
// sequence capacity or a failed reservation, plan §4.5, §4.7) is built by the
// same sync formula, start c, which A2's T11 and T19 show the scheduler uses.
TEST(AssemblerA4InFlight, TheFlagIsNothingToCopyAndOnlyAsyncVerifyRowsChange) {
  struct Case {
    Mode mode;
    int32_t k;
  };
  for (const Case c : {Case{Mode::kSync, 1}, Case{Mode::kSync, 0},
                       Case{Mode::kPlainAsync, 0}, Case{Mode::kAsyncSpec, 1}}) {
    SCOPED_TRACE("mode " + std::to_string(static_cast<int>(c.mode)) + " k " +
                 std::to_string(c.k));
    AsmRig rig(c.mode, kTrash, /*max_blocks_per_seq=*/8, /*max_tokens=*/512);
    rig.add(1, 100, 40, c.k);
    rig.add(2, 130, 40, c.k);
    rig.add(3, 250, 40, c.k);
    rig.add(4, 1000, 24, c.k); // up to the sequence capacity, 8 x 128 = 1024
    int fed = 0, copied = 0, multi_unflagged_by_old_rule_now_flagged = 0;
    for (int s = 0; s < 80; ++s) {
      SCOPED_TRACE("step " + std::to_string(s));
      const BatchAssembler::AssembledBatch b = rig.step();
      const std::vector<RowFacts> rows = row_facts(rig, b);
      for (int32_t r = 0; r < b.num_reqs; ++r) {
        const RowFacts &f = rows[r];
        EXPECT_EQ(f.flag, f.copy <= 0) << "row " << r << " len " << f.len << " start "
                                       << f.start << " copy " << f.copy;
        const bool old_flag = f.len == 1 && f.copy <= 0;
        if (f.flag != old_flag)
          ++multi_unflagged_by_old_rule_now_flagged;
        if (b.spec_k[r] > 0)
          (f.copy <= 0 ? fed : copied) += 1;
        if (b.spec_k[r] > 0 && f.copy > 0)
          EXPECT_EQ(b.token_ids[b.query_start_loc[r]], 7) << "group 0 is the folded token";
      }
    }
    if (c.mode == Mode::kAsyncSpec) {
      EXPECT_GT(fed, 20);
      EXPECT_EQ(multi_unflagged_by_old_rule_now_flagged, fed);
    } else {
      EXPECT_EQ(multi_unflagged_by_old_rule_now_flagged, 0);
      EXPECT_EQ(fed, 0) << "a sync or plain async verify row with nothing to copy";
    }
    if (c.mode == Mode::kSync && c.k == 1)
      EXPECT_GT(copied, 20) << "no verify row copied its group 0 from the host";
  }
}

} // namespace
} // namespace tnd
