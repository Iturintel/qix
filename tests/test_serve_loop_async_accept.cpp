// Phase A5 of the async loop under speculation on the C++ side: the async serve loop collects a drafting step's
// accept counts (AsyncForwardFns::collect_spec), streams 1 or 2 tokens per
// verify row, and folds every step in the ragged form, as the synchronous loop
// does.
//
// GPU-free. A stub "device" (`Device`) stands in for the model and for A4's
// device fix-up:
//   - request k's token at position p is tok(k, p), so the right stream for a
//     prompt of P tokens is tok(k, P), tok(k, P+1), ... cut at the first EOS or
//     at max_new_tokens, whatever the accept decisions were;
//   - a verify row that starts at s yields [tok(s+1), tok(s+2)] and keeps both
//     when accepts(k, s) holds, else the first (the EOS cut of
//     serve.finish_verify_rows applied: an EOS ends the row and finishes it);
//   - like the GPU, it keeps each request's true next position and its shift
//     carry. A row the async loop scheduled behind a verify frame
//     (row_shift_from_carry = 1) starts at the host start plus the carry. A
//     verify row whose true start is not the device's own next position counts
//     as an error: the host and the device disagree about the count.
// The same stub runs under the synchronous loop (no flag, no carry) and under
// the async loop; every request must stream the same tokens in both, and the
// closed-form stream.
//
// What the fixtures make happen, each asserted so a quiet run cannot pass:
// verify rows that keep 1 and that keep 2 tokens; a rejected draft at
// position 15 mod 16 (the block boundary of block_size 16); an EOS cut that
// lowers a row's count below the device's; a request that finishes with a row
// in flight (the FINISHING drain); an intermediate prompt chunk (emits_token 0)
// in a step with verify rows; rows behind a verify frame.
//
// K = 0 and K = 1 requests cannot share a ServeLoop (admit_one gives every
// request cfg.num_spec_tokens), so the mixed case runs on EngineCore in the
// async loop's order (EngineCoreAsyncRaggedFold below): the double advance
// review-2026-11-20-a3 m1 fixed must not come back when a K = 0 row is folded
// in the ragged form beside verify rows.
#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "csrc/core/engine_core.h"
#include "csrc/server/ragged_check.h"
#include "csrc/server/serve_loop.h"
#include "csrc/server/sink.h"

using namespace tnd::server;
using tnd::BatchAssembler;

namespace {

constexpr int32_t kEos = 99;
constexpr int32_t kBlock = 16;
constexpr int32_t kTrash = 256; // spec_cfg's num_blocks: one past the pool

// One step's outputs, as the forward hands them to the loop.
struct StepOut {
  std::vector<uint64_t> rid;
  std::vector<int32_t> tok, acc, ids, off{0};
  std::vector<uint8_t> fin;
};

struct Device {
  std::map<uint64_t, int32_t> num;        // request id -> request number k
  std::map<uint64_t, int32_t> prompt_len; // request id -> P
  std::set<int32_t> always;               // request numbers that accept every draft
  std::map<int32_t, int32_t> eos_at;      // k -> the position whose token is EOS
  std::map<uint64_t, int32_t> dev_next, carry;
  int errors = 0, one = 0, two = 0, boundary_rejects = 0, eos_lowered = 0;
  int flagged = 0, mixed_chunk_steps = 0;

  int32_t k_of(uint64_t rid) const { return num.at(rid); }
  int32_t tok(uint64_t rid, int32_t pos) const {
    const int32_t k = k_of(rid);
    auto e = eos_at.find(k);
    if (e != eos_at.end() && e->second == pos)
      return kEos;
    return 10 + (k * 31 + pos * 7) % 50;
  }
  // Accept or reject by request and start; a row whose first token is EOS
  // accepts, so the EOS cut lowers its count from 2 to 1.
  bool accepts(uint64_t rid, int32_t s) const {
    if (tok(rid, s + 1) == kEos)
      return true;
    const int32_t k = k_of(rid);
    if (always.count(k))
      return true;
    if (s % kBlock == kBlock - 1)
      return (k % 2) == 1;
    return (k + s) % 3 != 0;
  }

  void prompt_row(uint64_t rid, int32_t start, int32_t len, StepOut &o) {
    const int32_t t = tok(rid, start + len);
    dev_next[rid] = start + len;
    push(o, rid, {t}, 1, t == kEos);
  }

  void verify_row(uint64_t rid, int32_t start, bool flag, StepOut &o) {
    if (flag)
      ++flagged;
    const int32_t s = start + (flag ? carry[rid] : 0);
    if (dev_next.count(rid) == 0 || dev_next[rid] != s)
      ++errors;
    const std::vector<int32_t> e{tok(rid, s + 1), tok(rid, s + 2)};
    const bool a = accepts(rid, s);
    const int32_t g = a ? 2 : 1;
    (a ? two : one)++;
    if (!a && s % kBlock == kBlock - 1)
      ++boundary_rejects;
    carry[rid] = g - 1;
    dev_next[rid] = s + g;
    int32_t cnt = g;
    bool fin = false;
    for (int32_t j = 0; j < g; ++j) {
      if (e[j] == kEos) {
        cnt = j + 1;
        fin = true;
        break;
      }
    }
    if (cnt < g)
      ++eos_lowered;
    push(o, rid, e, cnt, fin);
  }

  static void push(StepOut &o, uint64_t rid, const std::vector<int32_t> &e,
                   int32_t cnt, bool fin) {
    o.rid.push_back(rid);
    o.tok.push_back(e[0]);
    o.acc.push_back(cnt);
    o.fin.push_back(fin ? 1 : 0);
    for (int32_t j = 0; j < cnt; ++j)
      o.ids.push_back(e[j]);
    o.off.push_back(static_cast<int32_t>(o.ids.size()));
  }

  StepOut run(const BatchAssembler::AssembledBatch &b) {
    StepOut o;
    bool chunk = false, verify = false;
    for (int32_t i = 0; i < b.num_reqs; ++i) {
      const uint64_t rid = b.req_ids[i];
      const int32_t qs = b.query_start_loc[i];
      const int32_t len = b.query_start_loc[i + 1] - qs;
      const int32_t start = b.positions[qs];
      const int32_t sk = b.spec_k != nullptr ? b.spec_k[i] : 0;
      if (sk == 0) {
        chunk |= start + len < prompt_len.at(rid);
        prompt_row(rid, start, len, o);
      } else {
        verify = true;
        const bool flag =
            b.row_shift_from_carry != nullptr && b.row_shift_from_carry[i] != 0;
        // A row with nothing in flight copies its confirmed token from the
        // host's token list, which the fold built: it must be tok(start).
        const bool in_flight =
            b.row_token_in_flight != nullptr && b.row_token_in_flight[i] != 0;
        if (!in_flight && b.token_ids[qs] != tok(rid, start))
          ++errors;
        verify_row(rid, start, flag, o);
      }
    }
    mixed_chunk_steps += (chunk && verify) ? 1 : 0;
    return o;
  }
};

// The closed-form stream of request k: tok(P), tok(P+1), ... to the first EOS
// (inclusive) or max_new tokens.
std::vector<int32_t> expected_stream(const Device &d, uint64_t rid, int32_t max_new) {
  std::vector<int32_t> s;
  const int32_t P = d.prompt_len.at(rid);
  for (int32_t p = P; static_cast<int32_t>(s.size()) < max_new; ++p) {
    s.push_back(d.tok(rid, p));
    if (s.back() == kEos)
      break;
  }
  return s;
}

std::string as_text(const std::vector<int32_t> &ids) {
  std::string t;
  for (int32_t id : ids)
    t += std::to_string(id) + ",";
  return t;
}

DecodeFn id_text() { return [](const std::vector<int32_t> &ids) { return as_text(ids); }; }

ServeConfig spec_cfg(int k) {
  ServeConfig cfg;
  cfg.num_blocks = 256;
  cfg.block_size = kBlock;
  cfg.max_num_seqs = 8;
  cfg.max_num_tokens = 32; // the 40-token prompt is chunked beside verify rows
  cfg.max_blocks_per_seq = 16;
  cfg.num_spec_tokens = k;
  cfg.async_spec = k > 0;
  cfg.spec_trash_block = k > 0 ? kTrash : -1;
  return cfg;
}

// Request k: prompt length, max_new_tokens, the offset past the prompt of its
// EOS (-1: none), and whether it accepts every draft. Request 6 accepts every
// draft and asks for an even count: 1 + 2 + 2 + ... passes 10 by one, so its
// last pair must be cut to the length limit before it streams.
struct Job {
  int32_t prompt, max_new, eos_off;
  bool always = false;
};
const std::vector<Job> kJobs = {
    {5, 12, -1}, {13, 20, 6}, {40, 9, -1}, {7, 25, 3}, {20, 16, -1}, {3, 30, 11}, {11, 10, -1, true},
};
// The second turns: request k again, its prompt followed by its whole first
// reply, so its first blocks are the first turn's, registered at the fold from
// the token list the fold built. A wrong token in that list registers another
// hash, and the prefix cache serves fewer tokens.
const std::vector<size_t> kSecondTurn = {0, 4};

struct Run {
  std::vector<std::string> text, reason;
  std::vector<bool> done;
  std::vector<std::string> want;
  std::vector<std::string> text2, want2; // second turns
  std::vector<int64_t> cached2;
  Device dev;
  int64_t drained = 0;
  int collect_calls = 0, collect_spec_calls = 0;
  int32_t ids_capacity = -1; // what the loop told collect_spec its token buffer holds
  int32_t rows_capacity = -1; // and its accepted-count buffer (SpecCutOut::rows_cap)
  LoopCounters counters;      // the loop's /metrics counters after both turns
};

ForwardSampleFn sync_forward(Device &dev) {
  return [&dev](const BatchAssembler::AssembledBatch &b, const ServerSamplingParams &,
                const std::vector<std::vector<int32_t>> *, const RowSampling *,
                uint64_t *rid, int32_t *tok, bool *fin, int32_t *acc, int32_t *ids,
                int32_t *off) -> int32_t {
    const StepOut o = dev.run(b);
    for (size_t i = 0; i < o.rid.size(); ++i) {
      rid[i] = o.rid[i];
      tok[i] = o.tok[i];
      fin[i] = o.fin[i] != 0;
      if (acc != nullptr) {
        acc[i] = o.acc[i];
        off[i] = o.off[i];
      }
    }
    if (acc != nullptr) {
      off[o.rid.size()] = o.off.back();
      std::copy(o.ids.begin(), o.ids.end(), ids);
    }
    return static_cast<int32_t>(o.rid.size());
  };
}

// launch runs the stub at once (the "GPU"); collect hands the slot's result back.
AsyncForwardFns async_forward(Run &r, std::map<int32_t, StepOut> &pending) {
  AsyncForwardFns f;
  f.launch = [&r, &pending](const BatchAssembler::AssembledBatch &b,
                            const ServerSamplingParams &, const RowSampling *, int32_t slot) {
    pending[slot] = r.dev.run(b);
  };
  f.collect = [&r, &pending](int32_t slot, uint64_t *rid, int32_t *tok, bool *fin) -> int32_t {
    ++r.collect_calls;
    const StepOut o = pending.at(slot);
    for (size_t i = 0; i < o.rid.size(); ++i) {
      rid[i] = o.rid[i];
      tok[i] = o.tok[i];
      fin[i] = o.fin[i] != 0;
    }
    return static_cast<int32_t>(o.rid.size());
  };
  f.collect_spec = [&r, &pending](int32_t slot, uint64_t *rid, int32_t *tok, bool *fin,
                                  int32_t *acc, int32_t *ids, int32_t *off,
                                  int32_t cap, SpecCutOut *cut) -> int32_t {
    ++r.collect_spec_calls;
    r.ids_capacity = cap;
    r.rows_capacity = cut != nullptr ? cut->rows_cap : -1;
    const StepOut &chk = pending.at(slot);
    check_ragged_fits(static_cast<int64_t>(chk.ids.size()), cap); // as the bridge does
    check_ragged_rows(static_cast<int64_t>(chk.rid.size()), r.rows_capacity);
    const StepOut o = pending.at(slot);
    for (size_t i = 0; i < o.rid.size(); ++i) {
      rid[i] = o.rid[i];
      tok[i] = o.tok[i];
      fin[i] = o.fin[i] != 0;
      acc[i] = o.acc[i];
      off[i] = o.off[i];
    }
    off[o.rid.size()] = o.off.back();
    std::copy(o.ids.begin(), o.ids.end(), ids);
    return static_cast<int32_t>(o.rid.size());
  };
  return f;
}

std::vector<int32_t> prompt_of(size_t k_req) {
  std::vector<int32_t> prompt(kJobs[k_req].prompt);
  for (int32_t p = 0; p < kJobs[k_req].prompt; ++p)
    prompt[p] = 1 + static_cast<int32_t>(k_req) * 100 + p; // distinct: no prefix hit
  return prompt;
}

void second_turns(ServeLoop &loop, Run &r, const std::vector<uint64_t> &ids) {
  std::vector<std::shared_ptr<CollectingSink>> sinks;
  std::vector<uint64_t> ids2;
  for (size_t k_req : kSecondTurn) {
    std::vector<int32_t> prompt = prompt_of(k_req);
    for (int32_t t : expected_stream(r.dev, ids[k_req], kJobs[k_req].max_new))
      prompt.push_back(t);
    auto sink = std::make_shared<CollectingSink>();
    ServerSamplingParams sp;
    sp.temperature = 0.0f;  // greedy: a request that drafts (D2)
    sp.max_new_tokens = 8;
    const uint64_t id = loop.submit(prompt, sp, sink).id;
    r.dev.num[id] = static_cast<int32_t>(k_req);
    r.dev.prompt_len[id] = static_cast<int32_t>(prompt.size());
    sinks.push_back(sink);
    ids2.push_back(id);
  }
  loop.run_until_drained_for_test(/*max_steps=*/200);
  for (size_t i = 0; i < sinks.size(); ++i) {
    std::string t;
    for (const auto &d : sinks[i]->deltas)
      t += d;
    r.text2.push_back(t);
    r.cached2.push_back(sinks[i]->cached_tokens);
    r.want2.push_back(as_text(expected_stream(r.dev, ids2[i], 8)));
  }
}

std::unique_ptr<Run> run_jobs(bool async, int k = 1) {
  auto r = std::make_unique<Run>();
  ServeLoop loop(spec_cfg(k), sync_forward(r->dev), id_text());
  loop.open_for_test();
  std::map<int32_t, StepOut> pending;
  if (async) {
    EXPECT_TRUE(loop.set_async_forward(async_forward(*r, pending)));
  }
  std::vector<std::shared_ptr<CollectingSink>> sinks;
  std::vector<uint64_t> ids;
  for (size_t k_req = 0; k_req < kJobs.size(); ++k_req) {
    const Job &j = kJobs[k_req];
    const std::vector<int32_t> prompt = prompt_of(k_req);
    auto sink = std::make_shared<CollectingSink>();
    ServerSamplingParams sp;
    sp.temperature = 0.0f;  // greedy: a request that drafts (D2)
    sp.max_new_tokens = j.max_new;
    const uint64_t id = loop.submit(prompt, sp, sink).id;
    r->dev.num[id] = static_cast<int32_t>(k_req);
    r->dev.prompt_len[id] = j.prompt;
    if (j.always)
      r->dev.always.insert(static_cast<int32_t>(k_req));
    if (j.eos_off >= 0)
      r->dev.eos_at[static_cast<int32_t>(k_req)] = j.prompt + j.eos_off;
    sinks.push_back(sink);
    ids.push_back(id);
  }
  loop.run_until_drained_for_test(/*max_steps=*/600);
  for (size_t i = 0; i < sinks.size(); ++i) {
    std::string t;
    for (const auto &d : sinks[i]->deltas)
      t += d;
    r->text.push_back(t);
    r->reason.push_back(sinks[i]->finish_reason);
    r->done.push_back(sinks[i]->done);
    r->want.push_back(as_text(expected_stream(r->dev, ids[i], kJobs[i].max_new)));
  }
  second_turns(loop, *r, ids);
  r->drained = loop.stale_frames_dropped_for_test();
  r->counters = loop.loop_counters();
  return r;
}

} // namespace

// Every request streams the closed-form tokens on both loops, and the same
// finish reason; the async loop and the device agree on every count.
TEST(ServeLoopAsyncAccept, EveryRequestGetsTheSyncTokens) {
  const auto sync = run_jobs(false);
  const auto async = run_jobs(true);
  ASSERT_EQ(sync->text.size(), kJobs.size());
  for (size_t i = 0; i < kJobs.size(); ++i) {
    SCOPED_TRACE("request " + std::to_string(i));
    EXPECT_TRUE(sync->done[i]);
    EXPECT_TRUE(async->done[i]);
    EXPECT_EQ(sync->text[i], sync->want[i]);
    EXPECT_EQ(async->text[i], sync->text[i]);
    EXPECT_EQ(async->reason[i], sync->reason[i]);
  }
  EXPECT_EQ(sync->dev.errors, 0);
  EXPECT_EQ(async->dev.errors, 0) << "a row started where the device had not got to";
  EXPECT_EQ(async->collect_calls, 0) << "a drafting loop must collect the ragged form";
  EXPECT_GT(async->collect_spec_calls, 0);
}

// The token list the async fold builds is the sync fold's: a second turn whose
// prompt repeats the first turn's prompt and reply gets the same prefix-cache
// hit on both loops, and the same tokens.
TEST(ServeLoopAsyncAccept, TheFoldBuildsTheSyncTokenList) {
  const auto sync = run_jobs(false);
  const auto async = run_jobs(true);
  ASSERT_EQ(sync->cached2.size(), kSecondTurn.size());
  for (size_t i = 0; i < kSecondTurn.size(); ++i) {
    SCOPED_TRACE("second turn of request " + std::to_string(kSecondTurn[i]));
    EXPECT_GT(sync->cached2[i], 0) << "no prefix hit even on the sync loop";
    EXPECT_EQ(async->cached2[i], sync->cached2[i]);
    EXPECT_EQ(sync->text2[i], sync->want2[i]);
    EXPECT_EQ(async->text2[i], sync->text2[i]);
  }
}

// The fixtures exercise what the comparison above is about; without these a
// run with every draft rejected could pass it.
TEST(ServeLoopAsyncAccept, TheRunCoversTheCasesThatMatter) {
  const auto async = run_jobs(true);
  const Device &d = async->dev;
  EXPECT_GT(d.one, 0) << "no verify row kept 1 token";
  EXPECT_GT(d.two, 0) << "no verify row kept 2 tokens";
  EXPECT_GT(d.boundary_rejects, 0) << "no rejected draft at 15 mod 16";
  EXPECT_GT(d.eos_lowered, 0) << "no EOS cut below the device's count";
  EXPECT_GT(d.flagged, 0) << "no row ran behind a verify frame";
  EXPECT_GT(d.mixed_chunk_steps, 0) << "no intermediate chunk beside verify rows";
  EXPECT_GT(async->drained, 0) << "no request finished with a row in flight";
}

// /metrics speculative counters (plan-2026-11-25 PR4 step 8) with vLLM's meaning: one draft per
// verify row, K draft tokens each, accepted = the row's count minus the bonus token. The device's
// verify rows keep 2 tokens (`two`) or 1 (`one`); an EOS cut lowers a kept pair to 1
// (`eos_lowered`), and the count the loop sees is the cut one. Exact on both loops.
TEST(ServeLoopAsyncAccept, SpecCountersEqualTheDevicesVerifyRows) {
  for (const bool async : {false, true}) {
    SCOPED_TRACE(async ? "async" : "sync");
    const auto r = run_jobs(async);
    const Device &d = r->dev;
    const uint64_t rows = static_cast<uint64_t>(d.one + d.two);
    const uint64_t accepted = static_cast<uint64_t>(d.two - d.eos_lowered);
    ASSERT_GT(rows, 0u);
    ASSERT_GT(accepted, 0u);
    EXPECT_EQ(r->counters.num_spec_tokens, 1);
    EXPECT_EQ(r->counters.spec_drafts, rows);
    EXPECT_EQ(r->counters.spec_draft_tokens, rows); // K = 1
    EXPECT_EQ(r->counters.spec_accepted_tokens, accepted);
    ASSERT_EQ(r->counters.spec_accepted_per_pos.size(), 1u);
    EXPECT_EQ(r->counters.spec_accepted_per_pos[0], accepted);
  }
  // A server that does not speculate counts nothing and renders no spec family.
  const auto plain = run_jobs(false, /*k=*/0);
  EXPECT_EQ(plain->counters.num_spec_tokens, 0);
  EXPECT_EQ(plain->counters.spec_drafts, 0u);
  EXPECT_EQ(render_spec_decode_prometheus(plain->counters, "m"), "");
}

// The plain async loop (K = 0) never calls the speculative collect, even when
// the forward offers one, and streams what the sync loop streams.
TEST(ServeLoopAsyncAccept, PlainAsyncNeverCallsTheSpeculativeCollect) {
  const auto sync = run_jobs(false, /*k=*/0);
  const auto async = run_jobs(true, /*k=*/0);
  EXPECT_EQ(async->collect_spec_calls, 0);
  EXPECT_GT(async->collect_calls, 0);
  for (size_t i = 0; i < kJobs.size(); ++i) {
    EXPECT_EQ(async->text[i], sync->text[i]) << "request " << i;
    EXPECT_EQ(sync->text[i], sync->want[i]) << "request " << i;
  }
}

// ---- K = 0 and K = 1 requests on one EngineCore, in the async loop's order --

namespace {

// Request k: prompt, max output, K. The engine's request id is k + 1.
struct EngJob {
  int32_t prompt, max_new, k;
};
const std::vector<EngJob> kEngJobs = {
    {9, 14, 1}, {12, 11, 0}, {4, 17, 1}, {15, 8, 0}, {6, 13, 1},
};

struct EngRun {
  std::map<uint64_t, std::vector<int32_t>> stream;
  std::map<uint64_t, int32_t> num_gen; // FinishedRequestInfo::num_gen
  Device dev;
};

// What the async collect folds: every row but the intermediate chunks.
struct Folded {
  std::vector<uint64_t> rid;
  std::vector<int32_t> acc, off, ids;
  std::unique_ptr<bool[]> fin;
};

Folded keep_folded(const StepOut &o, const std::set<uint64_t> &no_emit) {
  Folded f;
  f.ids = o.ids;
  f.fin.reset(new bool[o.rid.size() + 1]());
  for (size_t i = 0; i < o.rid.size(); ++i) {
    if (no_emit.count(o.rid[i]))
      continue;
    f.fin[f.rid.size()] = o.fin[i] != 0;
    f.rid.push_back(o.rid[i]);
    f.acc.push_back(o.acc[i]);
    f.off.push_back(o.off[i]);
  }
  return f;
}

// Stream a folded step, cut at each request's limit, and fold it ragged.
void fold(tnd::EngineCore &e, Folded &f, EngRun &r, std::vector<int32_t> &limit) {
  for (size_t i = 0; i < f.rid.size(); ++i) {
    std::vector<int32_t> &s = r.stream[f.rid[i]];
    const int32_t room = limit[f.rid[i] - 1] - static_cast<int32_t>(s.size());
    for (int32_t t = 0; t < f.acc[i] && t < room; ++t)
      s.push_back(f.ids[f.off[i] + t]);
  }
  std::vector<tnd::FinishedRequestInfo> fin;
  e.step_end_raw(static_cast<int32_t>(f.rid.size()), f.rid.data(), f.ids.data(),
                 f.fin.get(), nullptr, fin, f.acc.data(), f.off.data());
  for (const auto &x : fin)
    r.num_gen[x.req_id] = x.num_gen;
}

std::set<uint64_t> no_emit_of(const tnd::ScheduleResult &s) {
  std::set<uint64_t> n;
  for (int32_t k = 0; k < s.num_scheduled; ++k)
    if (!s.emits_token[k])
      n.insert(s.req_ids[k]);
  return n;
}

std::unique_ptr<EngRun> run_engine(bool async) {
  auto r = std::make_unique<EngRun>();
  tnd::EngineCore e(128, kBlock, 8, 24, 16, /*enable_caching=*/false);
  std::vector<int32_t> limit;
  if (async) {
    e.set_spec_overlap_ok(true);
    e.set_trash_block(128);
    e.set_overlap_mode(true);
    e.set_batch_double_buffer(true);
  }
  for (size_t k = 0; k < kEngJobs.size(); ++k) {
    const EngJob &j = kEngJobs[k];
    std::vector<int32_t> p(j.prompt, 3 + static_cast<int32_t>(k));
    e.add_request_raw(k + 1, p.data(), j.prompt, j.max_new, tnd::TaskType::GENERATE, nullptr,
                      j.k);
    r->dev.num[k + 1] = static_cast<int32_t>(k);
    r->dev.prompt_len[k + 1] = j.prompt;
    limit.push_back(j.max_new);
  }
  BatchAssembler::AssembledBatch b{};
  std::unique_ptr<Folded> inflight;
  for (int step = 0; step < 300; ++step) {
    const tnd::ScheduleResult *s = nullptr;
    if (async) {
      s = &e.step_begin_raw(b);
    } else if (inflight) {
      fold(e, *inflight, *r, limit);
      inflight.reset();
      std::vector<tnd::FinishedRequestInfo> none;
      s = &e.step_raw(0, nullptr, nullptr, nullptr, nullptr, b, none);
    } else {
      s = &e.step_initial_raw(b);
    }
    if (s->num_scheduled == 0) {
      if (inflight)
        fold(e, *inflight, *r, limit);
      inflight.reset();
      if (e.num_running() + e.num_waiting() == 0)
        break;
      continue;
    }
    auto next = std::make_unique<Folded>(keep_folded(r->dev.run(b), no_emit_of(*s)));
    if (async && inflight)
      fold(e, *inflight, *r, limit); // step k-1 folds after step k was scheduled
    inflight = std::move(next);
  }
  return r;
}

} // namespace

// The tokens of every request, K = 0 and K = 1 alike, equal the synchronous
// order's and the closed form; each request stops at its own limit, so no
// K = 0 row advanced twice (it would stall, review-2026-11-20-a3 m1).
TEST(EngineCoreAsyncRaggedFold, KZeroAndKOneRequestsShareTheFold) {
  const auto sync = run_engine(false);
  const auto async = run_engine(true);
  for (size_t k = 0; k < kEngJobs.size(); ++k) {
    const uint64_t rid = k + 1;
    SCOPED_TRACE("request " + std::to_string(k) + ", K = " + std::to_string(kEngJobs[k].k));
    const std::vector<int32_t> want = expected_stream(async->dev, rid, kEngJobs[k].max_new);
    EXPECT_EQ(as_text(sync->stream[rid]), as_text(want));
    EXPECT_EQ(as_text(async->stream[rid]), as_text(want));
    EXPECT_EQ(async->num_gen[rid], kEngJobs[k].max_new) << "it never finished at its limit";
  }
  EXPECT_EQ(async->dev.errors, 0);
  EXPECT_GT(async->dev.two, 0);
  EXPECT_GT(async->dev.flagged, 0);
}

// ---- review-2026-11-20-a5 m2, m3: the bridge's checks before it writes --------

// A result with counts but no offsets or no tokens would fold the slot's
// previous step; the bridge refuses it (check_ragged_keys).
TEST(RaggedCheck, CountsWithoutOffsetsOrTokensThrow) {
  EXPECT_NO_THROW(check_ragged_keys(true, true, true));
  EXPECT_NO_THROW(check_ragged_keys(false, false, false)); // one token per row
  EXPECT_THROW(check_ragged_keys(true, false, true), std::runtime_error);
  EXPECT_THROW(check_ragged_keys(true, true, false), std::runtime_error);
  EXPECT_THROW(check_ragged_keys(true, false, false), std::runtime_error);
}

// More tokens than the buffer holds is refused before the copy; an unknown
// capacity (the synchronous crossing) is not checked, as before.
TEST(RaggedCheck, AnOverrunThrowsAndAFitPasses) {
  EXPECT_NO_THROW(check_ragged_fits(16, 16));
  EXPECT_THROW(check_ragged_fits(17, 16), std::runtime_error);
  EXPECT_THROW(check_ragged_fits(-1, 16), std::runtime_error);
  EXPECT_NO_THROW(check_ragged_fits(1 << 20, -1));
}

// The loop tells the speculative collect how many tokens its slot buffer holds:
// max_num_seqs x (K + 1), and how many rows its accepted counts hold:
// max_num_seqs. Without the EP convoy both sizes are what they were before the
// convoy sizes (a whole batch, pad rows included) existed.
TEST(ServeLoopAsyncAccept, TheCollectIsToldTheTokenCapacity) {
  const auto async = run_jobs(true);
  EXPECT_EQ(async->ids_capacity, 8 * 2);
  EXPECT_EQ(async->rows_capacity, 8);
}

// A convoy batch of pairs (E3b): the async loop's per-row buffers hold a whole
// batch, n accepted counts and n + 1 offsets. A result of exactly that many rows
// is written; one row more is refused before anything is copied, loudly. An
// unknown capacity (the synchronous crossing) is not checked, as before.
TEST(RaggedCheck, RowsPastTheCapacityThrow) {
  EXPECT_NO_THROW(check_ragged_rows(9, 9)); // 9 counts, 10 offsets: exactly full
  EXPECT_THROW(check_ragged_rows(10, 9), std::runtime_error);
  EXPECT_THROW(check_ragged_rows(-1, 9), std::runtime_error);
  EXPECT_NO_THROW(check_ragged_rows(1 << 20, -1));
}

// A collect that refuses its result (what the bridge's checks do) stops the
// loop loudly: fail_forward marks it fatal and closes admission.
TEST(ServeLoopAsyncAccept, ACollectThatRefusesItsResultStopsTheLoop) {
  ::Run r; // "Run" alone names testing::Test::Run here
  std::map<int32_t, StepOut> pending;
  ServeLoop loop(spec_cfg(1), sync_forward(r.dev), id_text());
  loop.open_for_test();
  AsyncForwardFns f = async_forward(r, pending);
  f.collect_spec = [](int32_t, uint64_t *, int32_t *, bool *, int32_t *, int32_t *, int32_t *,
                      int32_t, SpecCutOut *) -> int32_t {
    check_ragged_keys(true, false, true);
    return 0;
  };
  ASSERT_TRUE(loop.set_async_forward(std::move(f)));
  ServerSamplingParams sp;
  sp.temperature = 0.0f;  // greedy: a request that drafts (D2)
  sp.max_new_tokens = 8;
  const uint64_t id = loop.submit(prompt_of(0), sp, std::make_shared<CollectingSink>()).id;
  r.dev.num[id] = 0;
  r.dev.prompt_len[id] = kJobs[0].prompt;
  loop.run_until_drained_for_test(/*max_steps=*/10);
  EXPECT_TRUE(loop.fatal());
  EXPECT_FALSE(loop.submit(prompt_of(1), sp, std::make_shared<CollectingSink>()).accepted);
}
