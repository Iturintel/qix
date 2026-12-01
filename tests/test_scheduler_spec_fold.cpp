#include <algorithm>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "csrc/core/block_manager.h"
#include "csrc/core/scheduler_core.h"
#include <gtest/gtest.h>

// The speculative fold advances every kind of row by the right amount.
//
// update_from_output on the speculative path (accepted_counts present) runs
// two loops. advance_scheduled_rows_ advances every row WITHOUT drafts
// (spec_k == 0) by its scheduled length; the per-output loop advances a row
// WITH drafts (spec_k > 0) by its accepted count. Until 2026-11-13 the first
// loop chose by "is the request still inside its prompt", so a resume replay
// row (past the prompt, no drafts) advanced by 1 and replayed its whole tail
// again on the next step, one token further each time.
//
// These tests drive the scheduler through prompt chunks, prefix-cache hits,
// verify rows (accepted, partly accepted, rejected, cut by the output limit),
// budget-cut verify rows and preempt/resume, and check every row after its
// fold against one rule: a row with drafts advances by the tokens it kept, a
// row without drafts by its length. Each kind of row must appear at least once.
namespace tnd {
namespace {

// Fold one speculative step: row j reports counts[j] tokens, the way the serve
// loop reports them (accepted_counts + CSR offsets). `indices`: each row's
// request index, as the Python driver passes it; nullptr looks rows up by id,
// as the C++ serve loop does.
void fold_spec_rows(SchedulerCore &sched, std::vector<uint64_t> &ids,
                    std::vector<int32_t> &counts,
                    const int32_t *indices = nullptr) {
  std::vector<int32_t> offsets(ids.size() + 1, 0);
  for (size_t j = 0; j < ids.size(); ++j)
    offsets[j + 1] = offsets[j] + counts[j];
  std::vector<int32_t> toks(offsets.back(), 900);
  auto fin = std::make_unique<bool[]>(ids.size());
  std::fill(fin.get(), fin.get() + ids.size(), false);
  ModelOutput out{static_cast<int32_t>(ids.size()), ids.data(), indices,
                  toks.data(), fin.get()};
  out.accepted_counts = counts.data();
  out.new_token_ids_offset = offsets.data();
  sched.update_from_output(out);
}

// One scheduled row and the request's state before and after its fold.
struct FoldedRow {
  uint64_t id = 0;
  int32_t idx = 0;
  int32_t start = 0;  // num_computed_tokens when scheduled
  int32_t len = 0;    // scheduled tokens
  int32_t drafts = 0; // spec_k
  int32_t prompt = 0;
  // The position the row must reach to append a token: the prompt end, or
  // prompt + output at the request's last preemption (set by drive_and_check
  // from the counts it saw at the preemption, not read from the scheduler).
  int32_t boundary = 0;
  int32_t out_before = 0;
  int32_t max_out = 0;
  int32_t reported = 0; // accepted_counts handed to the fold
  bool admitted = false;
  int32_t computed_after = 0;
  int32_t out_after = 0;
};

// A drafting request to add: its id, prompt, output limit and K.
struct SpecRequest {
  uint64_t id;
  std::vector<int32_t> prompt;
  int32_t max_out;
  int32_t K;
};

void add_spec_request(SchedulerCore &sched, const SpecRequest &r) {
  sched.add_request(r.id, r.prompt.data(),
                    static_cast<int32_t>(r.prompt.size()), r.max_out,
                    TaskType::GENERATE, /*grammar=*/nullptr, r.K);
}

std::vector<int32_t> tokens_from(int32_t first, int32_t n) {
  std::vector<int32_t> t(n);
  for (int32_t i = 0; i < n; ++i)
    t[i] = first + i;
  return t;
}

// What the fold may append for a row that reports `reported` tokens: the
// output limit cuts it, never below 1 (tokens_within_output_limit).
int32_t kept_tokens(const FoldedRow &r) {
  if (r.max_out <= 0)
    return r.reported;
  return std::min(r.reported, std::max(r.max_out - r.out_before, 1));
}

std::string verify_kind(const FoldedRow &r, int32_t K) {
  if (kept_tokens(r) < r.reported)
    return "verify cut by the output limit";
  if (r.reported == K + 1)
    return "verify accepted";
  return r.reported == 1 ? "verify rejected" : "verify partly accepted";
}

std::string row_without_drafts_kind(const FoldedRow &r) {
  const int32_t end = r.start + r.len;
  if (r.start >= r.prompt)
    return r.len == 1 ? "one token past the prompt, no drafts"
                      : "replay at or after the prompt end";
  if (end != r.prompt)
    return end > r.prompt ? "replay from inside the prompt" : "prompt chunk";
  if (!r.admitted || r.start == 0)
    return "final prompt chunk";
  return r.len == 1 ? "admitted one-token row" : "admitted after a cache hit";
}

// The row's kind, for coverage. K is the request's draft count.
std::string row_kind(const FoldedRow &r, int32_t K) {
  return r.drafts > 0 ? verify_kind(r, K) : row_without_drafts_kind(r);
}

// The rule under test, for one folded row.
void expect_row_advanced(const FoldedRow &r, int32_t K) {
  SCOPED_TRACE("req " + std::to_string(r.id) + " row [" +
               std::to_string(r.start) + ", +" + std::to_string(r.len) +
               ") spec_k " + std::to_string(r.drafts) + ": " + row_kind(r, K));
  // A row appends only when it reaches its boundary: the prompt end, or for a
  // resumed request prompt + output at its preemption. Until the resume fix
  // (docs/scheduler/STATUS.md, 2026-11-13) this line used the bare prompt and
  // pinned the defect: a resumed request's prompt row and every replay chunk
  // past the prompt end appended a token.
  const int32_t emits = r.start + r.len >= r.boundary ? kept_tokens(r) : 0;
  EXPECT_EQ(r.out_after - r.out_before, emits);
  EXPECT_EQ(r.computed_after - r.start, r.drafts > 0 ? kept_tokens(r) : r.len);
}

// The request's previous row `p` and its next row `r`: the next row feeds no
// confirmed token of `p` again (only drafts are re-fed) and skips nothing.
void expect_next_row_follows(const FoldedRow &p, const FoldedRow &r) {
  EXPECT_GE(r.start, p.start + p.len - p.drafts)
      << "req " << r.id << " feeds confirmed tokens again";
  EXPECT_LE(r.start, p.start + p.len) << "req " << r.id << " skips tokens";
}

// Accepted count a verify row reports on `step`: cycles 1, 2, ..., K + 1.
int32_t cycling_count(const FoldedRow &r, int32_t K, int32_t step) {
  return r.drafts > 0 ? 1 + step % (K + 1) : 1;
}

// The rows of schedule `s`, with each request's state before the fold.
std::vector<FoldedRow> scheduled_rows(const SchedulerCore &sched,
                                      const ScheduleResult &s) {
  std::vector<FoldedRow> rows;
  for (int32_t i = 0; i < s.num_scheduled; ++i) {
    const RequestState &req = sched.get_request_by_index(s.req_indices[i]);
    FoldedRow r;
    r.id = s.req_ids[i];
    r.idx = s.req_indices[i];
    r.start = s.num_computed_tokens[i];
    r.len = s.num_scheduled_tokens[i];
    r.drafts = s.spec_k[i];
    r.prompt = req.num_prompt_tokens;
    r.out_before = req.num_output_tokens;
    r.max_out = req.max_output_tokens;
    r.admitted = s.is_new_request[i];
    rows.push_back(r);
  }
  return rows;
}

// Fold `rows`, each reporting its `reported` count, and read every request's
// state after the fold back into its row.
void fold_rows(SchedulerCore &sched, std::vector<FoldedRow> &rows) {
  std::vector<uint64_t> ids;
  std::vector<int32_t> counts;
  for (const FoldedRow &r : rows) {
    ids.push_back(r.id);
    counts.push_back(r.reported);
  }
  fold_spec_rows(sched, ids, counts);
  for (FoldedRow &r : rows) {
    const RequestState &req = sched.get_request_by_index(r.idx);
    r.computed_after = req.num_computed_tokens;
    r.out_after = req.num_output_tokens;
  }
}

// What drive_and_check carries between steps: each request's last row (until
// it is preempted) and the kinds of row seen so far.
struct FoldLog {
  std::map<uint64_t, FoldedRow> last;
  std::set<std::string> kinds;
  std::map<uint64_t, int32_t> resume_at; // prompt + output at the last preemption
};

void check_folded_rows(const std::vector<FoldedRow> &rows, int32_t K,
                       FoldLog &log) {
  for (const FoldedRow &r : rows) {
    expect_row_advanced(r, K);
    log.kinds.insert(row_kind(r, K));
    auto prev = log.last.find(r.id);
    if (prev != log.last.end())
      expect_next_row_follows(prev->second, r);
    log.last[r.id] = r;
  }
}

// Drive `sched` until it schedules nothing. Every row reports
// `count(row, K, step)` tokens and is checked by check_folded_rows.
template <typename CountFn>
void drive_and_check(SchedulerCore &sched, int32_t K, CountFn count,
                     FoldLog &log) {
  log.last.clear(); // request ids repeat across schedulers
  log.resume_at.clear();
  for (int32_t step = 0; step < 400; ++step) {
    const auto &s = sched.schedule();
    for (int32_t p = 0; p < s.num_preempted; ++p) {
      const RequestState &req = sched.get_request(s.preempted_req_ids[p]);
      log.last.erase(s.preempted_req_ids[p]);
      log.resume_at[req.req_id] = req.num_prompt_tokens + req.num_output_tokens;
    }
    if (s.num_scheduled == 0)
      return;
    std::vector<FoldedRow> rows = scheduled_rows(sched, s);
    for (FoldedRow &r : rows) {
      r.reported = count(r, K, step);
      r.boundary = std::max(r.prompt, log.resume_at[r.id]);
    }
    fold_rows(sched, rows);
    check_folded_rows(rows, K, log);
  }
  FAIL() << "the scheduler still had rows after 400 steps";
}

// Two 40-token prompts with 40 outputs each on an 8-block pool: the second is
// preempted and resumed. With `budget` > 0 the prompts and the replay are
// chunked (prompt chunks, replay rows from inside the prompt); with 0 they run
// whole (final prompt chunks, a replay row from the prompt end).
void run_preemption(int32_t K, int32_t budget, FoldLog &log) {
  BlockManager mgr(8, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, /*max_batched=*/512, /*max_seqs=*/8,
                      /*block_size=*/16, /*enable_caching=*/false);
  if (budget > 0)
    sched.set_prefill_step_budget(budget);
  add_spec_request(sched, {1, tokens_from(100, 40), 40, K});
  add_spec_request(sched, {2, tokens_from(200, 40), 40, K});
  drive_and_check(sched, K, cycling_count, log);
}

// Prefix cache on: a request warms 3 blocks; a later one shares 2 of them and
// is admitted from position 32; another shares 2 blocks plus one token and is
// admitted as a 1-token row.
void run_cache_hits(int32_t K, FoldLog &log) {
  BlockManager mgr(64, 16, 256, /*enable_caching=*/true);
  SchedulerCore sched(mgr, 512, 8, 16, /*enable_caching=*/true);
  const std::vector<int32_t> warm = tokens_from(300, 48);
  std::vector<int32_t> later(warm.begin(), warm.begin() + 32);
  const std::vector<int32_t> tail = tokens_from(900, 16);
  later.insert(later.end(), tail.begin(), tail.end());
  const std::vector<int32_t> one(warm.begin(), warm.begin() + 33);
  for (const SpecRequest &r : {SpecRequest{1, warm, 4, K},
                               SpecRequest{2, later, 4, K},
                               SpecRequest{3, one, 4, K}}) {
    add_spec_request(sched, r);
    drive_and_check(sched, K, cycling_count, log);
  }
}

// Two drafting requests on a token budget that holds one verify row and one
// token: the second row is cut to its confirmed token (spec_k 0). Every
// verify row reports all its drafts accepted, so the output limit cuts one.
void run_budget_and_length_cuts(int32_t K, FoldLog &log) {
  BlockManager mgr(64, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, /*max_batched=*/K + 2, 8, 16,
                      /*enable_caching=*/false);
  add_spec_request(sched, {1, tokens_from(100, 1), 3 * K + 3, K});
  add_spec_request(sched, {2, tokens_from(200, 1), 3 * K + 3, K});
  drive_and_check(
      sched, K,
      [](const FoldedRow &r, int32_t k, int32_t) {
        return r.drafts > 0 ? k + 1 : 1;
      },
      log);
}

std::set<std::string> wanted_kinds(int32_t K) {
  std::set<std::string> want = {"prompt chunk",
                                 "final prompt chunk",
                                 "admitted after a cache hit",
                                 "admitted one-token row",
                                 "replay from inside the prompt",
                                 "replay at or after the prompt end",
                                 "one token past the prompt, no drafts",
                                 "verify accepted",
                                 "verify rejected",
                                 "verify cut by the output limit"};
  if (K > 1)
    want.insert("verify partly accepted");
  return want;
}

// Request 2's replay row in `rows`: no drafts, more than one token, starting
// at or past its prompt. Returns a row with len 0 if there is none.
FoldedRow replay_row_of_request_2(const std::vector<FoldedRow> &rows) {
  for (const FoldedRow &r : rows) {
    if (r.id == 2 && row_kind(r, /*K=*/0) == "replay at or after the prompt end")
      return r;
  }
  return FoldedRow{};
}

// Request 2's next row after its replay must verify at the replay's end with
// K drafts. `verify_at` is that position, or -1 when nothing is expected; it
// is reset once request 2's row has been checked.
void expect_verify_after_replay(const std::vector<FoldedRow> &rows, int32_t K,
                                int32_t &verify_at) {
  for (const FoldedRow &r : rows) {
    if (r.id != 2 || verify_at < 0)
      continue;
    EXPECT_EQ(std::make_tuple(r.start, r.len, r.drafts),
              std::make_tuple(verify_at, 1 + K, K))
        << "the row after the replay verifies at its end";
    verify_at = -1;
  }
}

// A drafting request preempted and resumed (8-block pool, two 40-token
// prompts with 40 outputs). It is re-admitted with its prompt alone (Phase 2
// sizes an admission as prompt - computed; with the prefix cache on, the
// prompt tail past the cached blocks), then replays all its outputs in ONE
// row from the prompt end. After that row it owes exactly one token, and its
// next row is a verify row at the replay's end carrying K drafts.
void expect_replay_then_verify(int32_t K, bool caching) {
  SCOPED_TRACE("K=" + std::to_string(K) + (caching ? " cache on" : " cache off"));
  BlockManager mgr(8, 16, 256, caching);
  SchedulerCore sched(mgr, 512, 8, 16, caching);
  add_spec_request(sched, {1, tokens_from(100, 40), 40, K});
  add_spec_request(sched, {2, tokens_from(200, 40), 40, K});
  int32_t replays = 0;
  int32_t verify_at = -1;
  for (int32_t step = 0; step < 400; ++step) {
    std::vector<FoldedRow> rows = scheduled_rows(sched, sched.schedule());
    if (rows.empty())
      break;
    expect_verify_after_replay(rows, K, verify_at);
    for (FoldedRow &r : rows)
      r.reported = cycling_count(r, K, step);
    fold_rows(sched, rows);
    const FoldedRow replay = replay_row_of_request_2(rows);
    if (replay.len == 0)
      continue;
    ++replays;
    EXPECT_EQ(replay.start, 40) << "the replay starts at the prompt end";
    EXPECT_EQ(replay.computed_after, replay.start + replay.len);
    EXPECT_EQ(replay.prompt + replay.out_after, replay.computed_after + 1)
        << "after the replay the request owes one token";
    verify_at = replay.start + replay.len;
  }
  EXPECT_EQ(replays, 1) << "request 2 replays its outputs once";
  EXPECT_EQ(verify_at, -1) << "no row followed the replay";
}

} // namespace

// Every kind of row, for K = 1 and K = 2, advances by the right amount.
TEST(SpecFoldTest, EveryRowKindAdvancesByTheTokensItKept) {
  for (const int32_t K : {1, 2}) {
    SCOPED_TRACE("K=" + std::to_string(K));
    FoldLog log;
    run_preemption(K, /*budget=*/16, log);
    run_preemption(K, /*budget=*/0, log);
    run_cache_hits(K, log);
    run_budget_and_length_cuts(K, log);
    for (const std::string &k : wanted_kinds(K))
      EXPECT_TRUE(log.kinds.count(k)) << "no row of kind: " << k;
  }
}

// Beside SpecRowsStayInRealTokensAcrossPreemptResume: the resumed request's
// replay row advances by its length and the request drafts again.
TEST(SpecChunkedPromptTest, SpecReplayRowAdvancesByItsLengthThenVerifies) {
  for (const int32_t K : {1, 2})
    for (const bool caching : {false, true})
      expect_replay_then_verify(K, caching);
}

// A request aborted between schedule() and the fold (a stop string or a
// cancel in the serve loop) whose index a request added before the fold
// takes: the fold must not advance the newcomer by the aborted row's length.
// `by_index`: the fold is handed the aborted row's request index (the Python
// driver), which by then is the newcomer's; otherwise it looks the row up by
// id (the C++ serve loop).
void expect_aborted_row_is_dropped(bool spec, bool by_index);

TEST(SpecFoldTest, AbortedRowDoesNotAdvanceTheRequestThatTookItsIndex) {
  for (const bool spec : {false, true})
    for (const bool by_index : {false, true})
      expect_aborted_row_is_dropped(spec, by_index);
}

void expect_aborted_row_is_dropped(bool spec, bool by_index) {
  {
    SCOPED_TRACE(std::string(spec ? "speculative fold" : "plain fold") +
                 (by_index ? ", by index" : ", by id"));
    const int32_t K = spec ? 1 : 0;
    BlockManager mgr(64, 16, 256, /*enable_caching=*/false);
    SchedulerCore sched(mgr, 512, 8, 16, /*enable_caching=*/false);
    add_spec_request(sched, {1, tokens_from(100, 20), 20, K});
    std::vector<uint64_t> ids = {1};
    std::vector<int32_t> one = {1};
    ASSERT_EQ(sched.schedule().num_scheduled, 1);
    fold_spec_rows(sched, ids, one);
    const auto &row = sched.schedule(); // request 1's next row
    ASSERT_EQ(row.num_scheduled, 1);
    const int32_t stale_index = row.req_indices[0];
    const int32_t *indices = by_index ? &stale_index : nullptr;
    sched.abort_request(1);
    add_spec_request(sched, {2, tokens_from(500, 40), 5, K});
    const int64_t dropped = sched.stale_frames_dropped();
    if (spec) {
      fold_spec_rows(sched, ids, one, indices);
    } else {
      int32_t tok = 7;
      bool fin = false;
      sched.update_from_output(ModelOutput{1, ids.data(), indices, &tok, &fin});
    }
    EXPECT_EQ(sched.get_request(2).num_computed_tokens, 0);
    EXPECT_EQ(sched.get_request(2).num_output_tokens, 0);
    // Dropped as a stale frame, by id on both paths. Without the id check the
    // by-index fold lands on the newcomer and is dropped only because the
    // newcomer is still inside its prompt; the counter then stays put.
    EXPECT_EQ(sched.stale_frames_dropped() - dropped, 1);
    const auto &next = sched.schedule();
    ASSERT_EQ(next.num_scheduled, 1);
    ASSERT_EQ(next.req_indices[0], stale_index)
        << "the newcomer did not take the aborted request's index";
    EXPECT_EQ(next.num_computed_tokens[0], 0) << "the newcomer starts at its first token";
    EXPECT_EQ(next.num_scheduled_tokens[0], 40);
  }
}

// ---- A resumed request appends nothing until its replay reaches its target --
//
// docs/scheduler/STATUS.md, 2026-11-13. Preemption frees a request's blocks,
// sets num_computed_tokens to 0 and keeps its output. The resume recomputes
// the KV of prompt + output (the target) before it samples the next token. A
// row short of the target samples a token the answer already has; until the
// fix it was appended (and streamed), once per row that passed the bare
// prompt. These tests drive the synchronous fold: every scheduled row is
// folded, the way the Python LLM loop and the synchronous serve loop hand the
// scheduler every row, so the fold gate itself must drop the short rows.
namespace {

constexpr int32_t kResumeBlock = 16;
constexpr int32_t kHogIndex = 250; // a BlockManager index the scheduler never uses

// One row of request `id`, with the request's counts before and after its fold.
struct ResumeRow {
  int32_t start = 0;
  int32_t len = 0;
  int32_t drafts = 0;
  bool emits = false;
  int32_t out_before = 0;
  int32_t out_after = 0;
  int32_t computed_after = 0;
  int32_t first_token = 0; // the first token the fold was handed for this row
};

struct ResumeRig {
  BlockManager mgr;
  SchedulerCore sched;
  int32_t K;
  int32_t cap = 0;     // > 0: chunk_fn caps every row at this many tokens
  int32_t stop_at = 0; // > 0: chunk_fn ends a row that starts below it at it
  int32_t next_token = 1000;
  int32_t preempted = 0; // preemptions seen over the rig's life

  explicit ResumeRig(int32_t k)
      : mgr(16, kResumeBlock, 256, /*enable_caching=*/false),
        sched(mgr, /*max_batched=*/512, /*max_seqs=*/8, kResumeBlock,
              /*enable_caching=*/false),
        K(k) {
    SchedulerPolicy p;
    p.chunk_fn = [this](const RequestView &v, int32_t budget) {
      int32_t n = cap > 0 ? std::min(cap, budget) : budget;
      if (stop_at > 0 && v.num_computed_tokens < stop_at)
        n = std::min(n, stop_at - v.num_computed_tokens);
      return n;
    };
    sched.set_policy(std::move(p));
  }

  void add(uint64_t id, int32_t prompt, int32_t max_out) {
    const std::vector<int32_t> t = tokens_from(1, prompt);
    sched.add_request(id, t.data(), prompt, max_out, TaskType::GENERATE,
                      /*grammar=*/nullptr, K);
  }

  const RequestState &req(uint64_t id) const { return sched.get_request(id); }

  // Schedule one step and fold every row it scheduled. K == 0 folds in the
  // legacy form (one token per row), K > 0 in the ragged form (a verify row
  // keeps all its drafts). Each row is handed fresh token ids, so a test can
  // tell which row a token came from. Returns request `id`'s row, if any.
  std::vector<ResumeRow> step(uint64_t id) {
    const ScheduleResult &s = sched.schedule();
    preempted += s.num_preempted;
    std::vector<ResumeRow> mine;
    StepFold f;
    for (int32_t i = 0; i < s.num_scheduled; ++i) {
      const int32_t first = f.add_row(s.req_ids[i], s.spec_k[i], next_token);
      if (s.req_ids[i] == id)
        mine.push_back(row_of(s, i, id, first));
    }
    fold(f);
    for (ResumeRow &r : mine) {
      r.out_after = req(id).num_output_tokens;
      r.computed_after = req(id).num_computed_tokens;
    }
    return mine;
  }

  // The fold of one step: per row, its id, its count (a verify row keeps all
  // its drafts, every other row 1) and fresh token ids.
  struct StepFold {
    std::vector<uint64_t> ids;
    std::vector<int32_t> counts, offsets{0}, toks, firsts;
    // Adds a row; returns its first token id.
    int32_t add_row(uint64_t id, int32_t spec_k, int32_t &next) {
      const int32_t cnt = 1 + std::max(spec_k, 0);
      ids.push_back(id);
      counts.push_back(cnt);
      offsets.push_back(offsets.back() + cnt);
      firsts.push_back(next);
      for (int32_t t = 0; t < cnt; ++t)
        toks.push_back(next++);
      return firsts.back();
    }
  };

  ResumeRow row_of(const ScheduleResult &s, int32_t i, uint64_t id,
                   int32_t first) const {
    ResumeRow r;
    r.start = s.num_computed_tokens[i];
    r.len = s.num_scheduled_tokens[i];
    r.drafts = s.spec_k[i];
    r.emits = s.emits_token[i] != 0;
    r.out_before = req(id).num_output_tokens;
    r.first_token = first;
    return r;
  }

  // K == 0: the legacy form, one token per row (the row's first). K > 0: the
  // ragged form with counts and offsets.
  void fold(StepFold &f) {
    const int32_t n = static_cast<int32_t>(f.ids.size());
    auto fin = std::make_unique<bool[]>(n + 1);
    std::fill(fin.get(), fin.get() + n + 1, false);
    const bool ragged = K > 0;
    ModelOutput out{n, f.ids.data(), nullptr,
                    ragged ? f.toks.data() : f.firsts.data(), fin.get()};
    if (ragged) {
      out.accepted_counts = f.counts.data();
      out.new_token_ids_offset = f.offsets.data();
    }
    sched.update_from_output(out);
  }

  // Take every free block, so the next allocation that needs a block fails.
  void hog() {
    const int32_t n = mgr.num_free_blocks();
    if (n == 0)
      return;
    int32_t have = 0;
    mgr.get_request_blocks(kHogIndex, &have);
    std::vector<int32_t> out(n + 64);
    ASSERT_TRUE(mgr.allocate_slots(kHogIndex, have * kResumeBlock,
                                   n * kResumeBlock, nullptr, nullptr, 0,
                                   out.data())
                    .success);
  }
  void release_hog() { mgr.free_request(kHogIndex); }

  // Steps until request `id` has at least `o` outputs.
  void run_to_output(uint64_t id, int32_t o) {
    for (int guard = 0; req(id).num_output_tokens < o; ++guard) {
      ASSERT_LT(guard, 200);
      step(id);
    }
  }

  // Hogs the pool and steps until request `id` is preempted: its next row
  // needs a block and none is free. Rows scheduled meanwhile are returned in
  // `rows` (the preempting step's re-admission row included). The hog is
  // released before returning.
  void preempt(uint64_t id, std::vector<ResumeRow> &rows) {
    const int32_t before = preempted;
    for (int guard = 0; preempted == before; ++guard) {
      ASSERT_LT(guard, 64) << "request " << id << " was never preempted";
      hog();
      for (const ResumeRow &r : step(id))
        rows.push_back(r);
      release_hog();
    }
  }
};

// Every row of a resumed request up to and including the first one that
// appends, checked against the rule: rows short of `target` emit and append
// nothing; the row that reaches it emits and appends exactly one token, the
// one the fold was handed for that row, right after the answer kept from
// before the preemption (`answer`). Returns that row.
ResumeRow expect_one_append_at_target(const RequestState &req,
                                      const std::vector<ResumeRow> &rows,
                                      int32_t target,
                                      const std::vector<int32_t> &answer) {
  const int32_t o0 = static_cast<int32_t>(answer.size()) - req.num_prompt_tokens;
  ResumeRow hit;
  bool found = false;
  for (const ResumeRow &r : rows) {
    SCOPED_TRACE("row [" + std::to_string(r.start) + ", +" + std::to_string(r.len) + ")");
    if (found) {
      ADD_FAILURE() << "a row after the one that reached the target";
      break;
    }
    if (r.start + r.len < target) {
      EXPECT_FALSE(r.emits) << "a replay row short of the target emits";
      EXPECT_EQ(r.out_after, r.out_before) << "a replay row short of the target appended";
      EXPECT_EQ(r.drafts, 0) << "a replay row short of the target carries drafts";
      continue;
    }
    found = true;
    hit = r;
    EXPECT_EQ(r.start + r.len, target) << "the row that reaches the target ends there";
    EXPECT_EQ(r.drafts, 0);
    EXPECT_TRUE(r.emits);
    EXPECT_EQ(r.out_before, o0) << "the output count changed during the replay";
    EXPECT_EQ(r.out_after, o0 + 1) << "the target row appends exactly one token";
    EXPECT_EQ(r.computed_after, target);
  }
  EXPECT_TRUE(found) << "no row reached the target";
  EXPECT_EQ(static_cast<int32_t>(req.token_ids.size()), target + 1);
  EXPECT_TRUE(std::equal(answer.begin(), answer.end(), req.token_ids.begin()))
      << "the answer from before the preemption changed";
  if (found)
    EXPECT_EQ(req.token_ids[target], hit.first_token)
        << "the appended token is not the target row's";
  return hit;
}

// The row after the target row: a 1-token row at the target with K = 0, a
// verify row at the target with K drafts with K > 0.
void expect_normal_row_after_target(const ResumeRow &r, int32_t target, int32_t K) {
  EXPECT_EQ(r.start, target);
  EXPECT_EQ(r.len, 1 + K);
  EXPECT_EQ(r.drafts, K);
  EXPECT_TRUE(r.emits);
  EXPECT_EQ(r.out_after - r.out_before, 1 + K);
}

// Prompt 40, run to `o_min` outputs, preempt. Returns the target, the rows of
// the preempting step (the re-admission row), and the answer kept.
struct Resumed {
  int32_t target = 0;
  std::vector<ResumeRow> rows;
  std::vector<int32_t> answer;
};

Resumed preempt_request_1(ResumeRig &rig, int32_t o_min) {
  Resumed out;
  rig.add(1, 40, 400);
  rig.run_to_output(1, o_min);
  rig.preempt(1, out.rows);
  const RequestState &req = rig.req(1);
  out.target = req.num_prompt_tokens + req.num_output_tokens;
  out.answer = req.token_ids;
  EXPECT_EQ(req.resume_target, out.target);
  EXPECT_EQ(static_cast<int32_t>(out.answer.size()), out.target);
  // Drop the rows the preempting step ran before the preemption (the
  // request's normal row that could not get a block is not in the result).
  std::vector<ResumeRow> after;
  for (const ResumeRow &r : out.rows)
    if (r.start < req.num_prompt_tokens)
      after.push_back(r);
  out.rows = after;
  return out;
}

// Steps request 1 until its output count passes `o`, collecting its rows.
std::vector<ResumeRow> rows_until_output_passes(ResumeRig &rig, int32_t o,
                                                std::vector<ResumeRow> rows) {
  for (int guard = 0; rig.req(1).num_output_tokens <= o; ++guard) {
    if (guard >= 64) {
      ADD_FAILURE() << "the replay never appended";
      break;
    }
    for (const ResumeRow &r : rig.step(1))
      rows.push_back(r);
  }
  return rows;
}

// Steps request 1 (prompt 40) until it has computed past its prompt end;
// no row on the way may append.
void replay_past_the_prompt(ResumeRig &rig) {
  for (int guard = 0; rig.req(1).num_computed_tokens <= 40; ++guard) {
    ASSERT_LT(guard, 32);
    for (const ResumeRow &r : rig.step(1))
      EXPECT_EQ(r.out_after, r.out_before) << "a replay chunk appended";
  }
}

} // namespace

// The replay of the output runs in one row from the prompt end. Before the
// fix the re-admission row [0, 40) appended a token (o0 + 1), and the replay
// row appended a second.
TEST(ResumeTargetTest, ReplayInOneRowAppendsOneTokenAtTheTarget) {
  for (const int32_t K : {0, 1}) {
    SCOPED_TRACE("K=" + std::to_string(K));
    ResumeRig rig(K);
    Resumed res = preempt_request_1(rig, 20);
    const int32_t o0 = res.target - 40;
    ASSERT_EQ(res.rows.size(), 1u) << "re-admitted in the preempting step";
    EXPECT_EQ(res.rows[0].start, 0);
    EXPECT_EQ(res.rows[0].len, 40);
    const std::vector<ResumeRow> rows =
        rows_until_output_passes(rig, o0, res.rows);
    ASSERT_EQ(rows.size(), 2u) << "prompt row, then one replay row";
    EXPECT_EQ(rows[1].start, 40);
    expect_one_append_at_target(rig.req(1), rows, res.target, res.answer);
    const std::vector<ResumeRow> next = rig.step(1);
    ASSERT_EQ(next.size(), 1u);
    expect_normal_row_after_target(next[0], res.target, K);
  }
}

// The resume replays in chunks of 8 tokens: five prompt chunks, then replay
// chunks from the prompt end. Before the fix every chunk that reached or
// passed the prompt end appended a token.
TEST(ResumeTargetTest, ChunkedReplayAppendsOneTokenAtTheTarget) {
  for (const int32_t K : {0, 1}) {
    SCOPED_TRACE("K=" + std::to_string(K));
    ResumeRig rig(K);
    rig.add(1, 40, 400);
    rig.run_to_output(1, 20);
    rig.cap = 8;
    std::vector<ResumeRow> pre;
    rig.preempt(1, pre);
    const RequestState &req = rig.req(1);
    const int32_t target = req.num_prompt_tokens + req.num_output_tokens;
    const std::vector<int32_t> answer = req.token_ids;
    std::vector<ResumeRow> start;
    for (const ResumeRow &r : pre)
      if (r.start < 40 && r.out_before == target - 40)
        start.push_back(r);
    const std::vector<ResumeRow> rows =
        rows_until_output_passes(rig, target - 40, start);
    int32_t past_prompt_short = 0;
    for (const ResumeRow &r : rows)
      past_prompt_short += (r.start + r.len >= 40 && r.start + r.len < target);
    EXPECT_GE(past_prompt_short, 2) << "the replay was not cut past the prompt end";
    expect_one_append_at_target(rig.req(1), rows, target, answer);
    rig.cap = 0;
    const std::vector<ResumeRow> next = rig.step(1);
    ASSERT_EQ(next.size(), 1u);
    expect_normal_row_after_target(next[0], target, K);
  }
}

// K = 1, the replay cut one token short of the target. The last replay token
// runs as a plain 1-token row (no draft slot: it starts below the target), it
// appends the one real token, and the first verify row starts at the target.
// As a verify row at target - 1 it would have reached the fold gate below the
// target and lost its tokens.
TEST(ResumeTargetTest, ReplayCutOneShortOfTheTargetThenVerifies) {
  ResumeRig rig(/*K=*/1);
  Resumed res = preempt_request_1(rig, 20);
  rig.stop_at = res.target - 1;
  const int32_t o0 = res.target - 40;
  const std::vector<ResumeRow> rows = rows_until_output_passes(rig, o0, res.rows);
  ASSERT_GE(rows.size(), 2u);
  const ResumeRow last = rows.back();
  EXPECT_EQ(last.start, res.target - 1);
  EXPECT_EQ(last.len, 1);
  expect_one_append_at_target(rig.req(1), rows, res.target, res.answer);
  rig.stop_at = 0;
  const std::vector<ResumeRow> next = rig.step(1);
  ASSERT_EQ(next.size(), 1u);
  expect_normal_row_after_target(next[0], res.target, 1);
}

// Preempted a second time in the middle of a chunked replay (past the prompt
// end, short of the target). Nothing was appended in between, so the second
// target equals the first; the second resume appends one token at it.
TEST(ResumeTargetTest, PreemptedTwiceDuringTheReplay) {
  for (const int32_t K : {0, 1}) {
    SCOPED_TRACE("K=" + std::to_string(K));
    ResumeRig rig(K);
    Resumed res = preempt_request_1(rig, 20);
    rig.cap = 8;
    replay_past_the_prompt(rig);
    ASSERT_LT(rig.req(1).num_computed_tokens, res.target);
    std::vector<ResumeRow> second;
    rig.preempt(1, second);
    EXPECT_EQ(rig.req(1).resume_target, res.target);
    EXPECT_EQ(rig.req(1).num_output_tokens, res.target - 40);
    std::vector<ResumeRow> start;
    for (const ResumeRow &r : second)
      if (r.start < 40)
        start.push_back(r);
    const std::vector<ResumeRow> rows =
        rows_until_output_passes(rig, res.target - 40, start);
    expect_one_append_at_target(rig.req(1), rows, res.target, res.answer);
    rig.cap = 0;
    const std::vector<ResumeRow> next = rig.step(1);
    ASSERT_EQ(next.size(), 1u);
    expect_normal_row_after_target(next[0], res.target, K);
  }
}

// A request never preempted keeps the bare prompt as its boundary: its
// resume_target stays 0, prompt chunks short of the prompt end append
// nothing, and the chunk that reaches it appends one token.
TEST(ResumeTargetTest, NeverPreemptedRequestUsesThePromptEnd) {
  for (const int32_t K : {0, 1}) {
    SCOPED_TRACE("K=" + std::to_string(K));
    ResumeRig rig(K);
    rig.cap = 16;
    rig.add(1, 40, 400);
    std::vector<ResumeRow> rows = rows_until_output_passes(rig, 0, {});
    EXPECT_EQ(rig.req(1).resume_target, 0);
    expect_one_append_at_target(rig.req(1), rows, 40, tokens_from(1, 40));
    EXPECT_EQ(rows.size(), 3u) << "[0,16) [16,32) [32,40)";
  }
}

} // namespace tnd
