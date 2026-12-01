// Phase A6 of the async loop under speculation on the C++ serve loop: the end-of-request cases of a drafting
// request (K = 1) on the async loop, against the synchronous loop.
//
//   - T21: the EOS floor. A request with min_tokens 10 that honours EOS meets
//     EOS at emitted[0] of a kept pair (the host cuts the pair to [EOS] and the
//     floor keeps it running) and at emitted[1] (kept whole). The async loop
//     must stream the sync loop's tokens and counts.
//   - Abort with a verify row in flight, then a new request in the freed spec
//     slot and, later, in the freed request index.
//   - The length limit with a row in flight (the FINISHING drain) and with a
//     length cut of a kept pair, then new requests in the freed slots.
//   - The sequence capacity: a request whose prompt + max_new_tokens equals
//     max_blocks_per_seq x block_size.
// Preemption and resume are not here (the plan's T13/T14 wait for the resume
// defect's fix).
//
// GPU-free. `Gpu` is an independent model of the device, written from what
// the V4 runner keeps, NOT from the serve loop:
//   - request k's token at position p is tok(k, p) (EOS at chosen positions);
//     a verify row that truly starts at s feeds tok(s) and emits
//     [tok(s+1), tok(s+2)], keeping both when accepts(k, s) holds; the EOS cut
//     of serve.finish_verify_rows is applied (cut at and including the first
//     EOS, finished);
//   - the shift carry is kept per SPEC SLOT (V4ForCausalLM._spec_shift) and the
//     last-token store per REQUEST INDEX (the runner's store), as on the GPU. A
//     prompt row writes the store and does not touch the carry (_spec_seed
//     reseeds only the draft and the reject flag);
//   - a row flagged row_shift_from_carry starts at the host start plus its
//     slot's carry; a row flagged row_token_in_flight feeds group 0 from the
//     store, any other row from the host token list;
//   - it keeps, per request, the position its state has reached. A verify row
//     that truly starts elsewhere, or feeds a token other than tok(start),
//     counts as an error;
//   - an EOS cut that keeps fewer tokens than the device accepted queues a
//     rollback (GenerationModelRunner.mark_spec_rollback). It takes effect
//     where the real one is enqueued: right after the forward on the sync
//     loop, at the step's collect on the async loop. A rollback that lands
//     after a later row of the same request already ran leaves that request's
//     state unknown: any later row of it is an error.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "csrc/server/ragged_check.h"
#include "csrc/server/serve_loop.h"
#include "csrc/server/sink.h"

using namespace tnd::server;
using tnd::BatchAssembler;

namespace {

constexpr int32_t kEos = 99;
constexpr int32_t kBlock = 16;
constexpr int32_t kBlocksPerSeq = 16; // cfg max_blocks_per_seq: capacity 256 tokens

struct StepOut {
  int64_t seq = 0; // the device step this result belongs to
  std::vector<uint64_t> rid;
  std::vector<int32_t> tok, acc, ids, off{0};
  std::vector<uint8_t> fin;
};

struct Rollback {
  uint64_t rid;
  int32_t slot; // the spec slot the rollback marks (V4ForCausalLM.mark_spec_rollback)
  int32_t to; // the position the request's state returns to
  int64_t seq;
  int32_t row; // the cut row's index in its step's output
};

struct Gpu {
  std::map<uint64_t, int32_t> num;        // request id -> request number k
  std::map<uint64_t, int32_t> prompt_len; // request id -> P
  std::set<int32_t> always;               // request numbers that accept every draft
  std::set<int32_t> never;                // request numbers that reject every draft
  std::map<int32_t, std::set<int32_t>> eos_at; // k -> positions whose token is EOS
  std::map<int32_t, int32_t> carry;       // spec slot -> drafts its last verify row kept
  // The reject flag and draft a rollback set, per spec slot, as on the GPU
  // (_spec_reject, _spec_draft): slot -> the request whose cut set it. A prompt
  // row of the slot clears it (_spec_seed / _clear_admitted_reject); the
  // slot's next verify row consumes it. A verify row that finds a flag another
  // request set restores state it never wrote: an error (slot_errors).
  std::map<int32_t, uint64_t> reject_by;
  std::map<uint64_t, int> rollbacks_of;   // rid -> rollbacks enqueued for its rows
  std::map<int32_t, int32_t> store;       // request index -> last token written
  std::map<uint64_t, int32_t> next;       // rid -> position the device state reaches
  std::map<uint64_t, int64_t> last_seq;   // rid -> device step of its latest row
  std::map<uint64_t, int32_t> slot_of, idx_of;
  std::map<int32_t, std::set<uint64_t>> slot_owners, idx_owners;
  std::map<int64_t, std::vector<Rollback>> rollbacks;
  std::set<uint64_t> rolled_back;  // a rollback applied, next row not seen yet
  std::set<uint64_t> seen_verify;
  std::map<uint64_t, int> verify_rows, frameless_after_first;
  std::function<void(uint64_t rid, int n_verify)> on_verify; // test hook
  int64_t seq = 0;
  int errors = 0, token_errors = 0, late = 0, flagged = 0, lowered = 0;
  int kept_eos_second = 0, frameless_after_rollback = 0, first_rows_flagged = 0;
  int slot_errors = 0, rollback_handovers = 0;
  int early_hits = 0; // launches that collected the step in flight from inside
  int32_t max_pos = -1;
  // The A3.1 invariant: a block that a step not yet collected writes belongs to
  // that row's request until the collect. block -> (request, device step).
  std::map<int32_t, std::pair<uint64_t, int64_t>> live_writes;
  int block_conflicts = 0;
  const int32_t *cur_bt = nullptr; // the running row's block-table row

  int32_t k_of(uint64_t rid) const { return num.at(rid); }
  int32_t tok(uint64_t rid, int32_t pos) const {
    auto e = eos_at.find(k_of(rid));
    if (e != eos_at.end() && e->second.count(pos))
      return kEos;
    return 10 + (k_of(rid) * 31 + pos * 7) % 50;
  }
  bool accepts(uint64_t rid, int32_t s) const {
    if (tok(rid, s + 1) == kEos)
      return true; // the cut then keeps 1 of the device's 2
    if (always.count(k_of(rid)))
      return true;
    if (never.count(k_of(rid)))
      return false;
    return (k_of(rid) + s) % 3 != 0;
  }

  static void push(StepOut &o, uint64_t rid, const std::vector<int32_t> &e, int32_t cnt,
                   bool fin) {
    o.rid.push_back(rid);
    o.tok.push_back(e[0]);
    o.acc.push_back(cnt);
    o.fin.push_back(fin ? 1 : 0);
    for (int32_t j = 0; j < cnt; ++j)
      o.ids.push_back(e[j]);
    o.off.push_back(static_cast<int32_t>(o.ids.size()));
  }

  // Row `rid` writes position `pos` through its block-table row
  // (kBlocksPerSeq columns). A block another request's uncollected row writes
  // was handed over while the GPU still writes it.
  void write(uint64_t rid, int32_t pos) {
    const int32_t blk = cur_bt[pos / kBlock];
    auto it = live_writes.find(blk);
    if (it != live_writes.end() && it->second.first != rid)
      ++block_conflicts;
    live_writes[blk] = {rid, seq};
  }

  void prompt_row(uint64_t rid, int32_t slot, int32_t idx, int32_t start, int32_t len,
                  StepOut &o) {
    for (int32_t p = start; p < start + len; ++p)
      write(rid, p);
    auto f = reject_by.find(slot);
    if (f != reject_by.end()) {
      rollback_handovers += f->second != rid ? 1 : 0; // a previous owner's mark, cleared
      reject_by.erase(f);
    }
    const int32_t t = tok(rid, start + len);
    next[rid] = start + len;
    store[idx] = t;
    max_pos = std::max(max_pos, start + len - 1);
    push(o, rid, {t}, 1, t == kEos);
  }

  struct VerifyIn {
    uint64_t rid;
    int32_t slot, idx, start, host_tok;
    bool flag, in_flight;
  };

  void verify_row(const VerifyIn &v, StepOut &o) {
    const uint64_t rid = v.rid;
    if (seen_verify.insert(rid).second) {
      first_rows_flagged += v.flag ? 1 : 0;
    } else if (!v.flag) {
      ++frameless_after_first[rid];
    }
    if (rolled_back.erase(rid) && !v.flag && !v.in_flight)
      ++frameless_after_rollback;
    flagged += v.flag ? 1 : 0;
    auto f = reject_by.find(v.slot);
    if (f != reject_by.end()) {
      slot_errors += f->second != rid ? 1 : 0;
      reject_by.erase(f);
    }
    const int32_t s = v.start + (v.flag ? carry[v.slot] : 0);
    if (next.count(rid) == 0 || next[rid] != s)
      ++errors;
    const int32_t group0 = v.in_flight ? store[v.idx] : v.host_tok;
    if (group0 != tok(rid, s))
      ++token_errors;
    write(rid, s);
    write(rid, s + 1);
    const std::vector<int32_t> e{tok(rid, s + 1), tok(rid, s + 2)};
    const int32_t g = accepts(rid, s) ? 2 : 1;
    carry[v.slot] = g - 1;
    store[v.idx] = e[g - 1];
    next[rid] = s + g;
    max_pos = std::max(max_pos, s + 1);
    int32_t cnt = g;
    bool fin = false;
    for (int32_t j = 0; j < g; ++j) {
      if (e[j] == kEos) {
        cnt = j + 1;
        fin = true;
        break;
      }
    }
    if (cnt < g) {
      ++lowered;
      rollbacks[seq].push_back(
          Rollback{rid, v.slot, s + cnt, seq, static_cast<int32_t>(o.rid.size())});
    }
    if (g == 2 && e[0] != kEos && e[1] == kEos)
      ++kept_eos_second;
    push(o, rid, e, cnt, fin);
    const int n = ++verify_rows[rid];
    if (on_verify)
      on_verify(rid, n);
  }

  StepOut run(const BatchAssembler::AssembledBatch &b) {
    StepOut o;
    o.seq = ++seq;
    for (int32_t i = 0; i < b.num_reqs; ++i) {
      const uint64_t rid = b.req_ids[i];
      const int32_t qs = b.query_start_loc[i];
      const int32_t len = b.query_start_loc[i + 1] - qs;
      const int32_t slot = b.spec_slots != nullptr ? b.spec_slots[i] : -1;
      const int32_t idx = b.req_indices[i];
      last_seq[rid] = seq;
      slot_of[rid] = slot;
      idx_of[rid] = idx;
      slot_owners[slot].insert(rid);
      idx_owners[idx].insert(rid);
      cur_bt = b.block_table + static_cast<size_t>(i) * kBlocksPerSeq;
      const int32_t sk = b.spec_k != nullptr ? b.spec_k[i] : 0;
      if (sk == 0) {
        prompt_row(rid, slot, idx, b.positions[qs], len, o);
        continue;
      }
      VerifyIn v{rid, slot, idx, b.positions[qs], b.token_ids[qs],
                 b.row_shift_from_carry != nullptr && b.row_shift_from_carry[i] != 0,
                 b.row_token_in_flight != nullptr && b.row_token_in_flight[i] != 0};
      verify_row(v, o);
    }
    return o;
  }

  // The collect of device step `step_seq`: its writes are done. On the sync
  // loop its rollbacks are enqueued now (serve._step_finisher marks every cut
  // row at once). On the async loop the collect only reports them (`cut`,
  // serve._async_step_finisher) and the serve loop marks the survivors after
  // the fold (mark_cut below).
  void collected(int64_t step_seq, std::vector<Rollback> *cut = nullptr) {
    for (auto w = live_writes.begin(); w != live_writes.end();)
      w = (w->second.second == step_seq) ? live_writes.erase(w) : std::next(w);
    auto it = rollbacks.find(step_seq);
    if (it == rollbacks.end())
      return;
    if (cut != nullptr) {
      cut_reported += static_cast<int>(it->second.size());
      *cut = std::move(it->second);
    } else {
      for (const Rollback &r : it->second)
        apply(r);
    }
    rollbacks.erase(it);
  }

  void apply(const Rollback &r) {
    reject_by[r.slot] = r.rid; // mark_spec_rollback marks the slot, whoever holds it now
    ++rollbacks_of[r.rid];
    if (last_seq[r.rid] > r.seq) {
      ++late;
      next[r.rid] = -1; // the state the request's next row needs is gone
    } else {
      next[r.rid] = r.to;
      rolled_back.insert(r.rid);
    }
  }

  // AsyncForwardFns::mark_cut: the rows of a collected step's `cut` the serve
  // loop kept. A row it names that was not reported is an error.
  void mark_cut(const std::vector<Rollback> &cut, const int32_t *rows, int32_t n) {
    ++mark_calls;
    for (int32_t i = 0; i < n; ++i) {
      auto r = std::find_if(cut.begin(), cut.end(),
                            [&](const Rollback &x) { return x.row == rows[i]; });
      if (r == cut.end()) {
        ++bad_marks;
        continue;
      }
      apply(*r);
    }
  }
  int cut_reported = 0, mark_calls = 0, bad_marks = 0;
};

std::string as_text(const std::vector<int32_t> &ids) {
  std::string t;
  for (int32_t id : ids)
    t += std::to_string(id) + ",";
  return t;
}

DecodeFn id_text() { return [](const std::vector<int32_t> &ids) { return as_text(ids); }; }

// Request j of a run.
struct Job {
  int32_t prompt, max_new;
  int32_t min_tokens = 0;
  std::vector<int32_t> eos_off; // reply indices whose token is EOS
  bool always = false;
  bool ignore_eos = false;
  bool later = false; // submitted by the test's hook, not at the start
  bool never = false; // rejects every draft
};

// The closed-form reply: tok(P), tok(P+1), ...; an EOS ends it once the reply
// holds min_tokens tokens (the serve loop's floor), else max_new.
std::vector<int32_t> expected_stream(const Gpu &d, uint64_t rid, const Job &j) {
  std::vector<int32_t> s;
  for (int32_t p = d.prompt_len.at(rid); static_cast<int32_t>(s.size()) < j.max_new; ++p) {
    s.push_back(d.tok(rid, p));
    if (s.back() == kEos && !j.ignore_eos && static_cast<int32_t>(s.size()) >= j.min_tokens)
      break;
  }
  return s;
}

// num_blocks: the KV pool. The trash block is one past it.
ServeConfig cfg_of(int32_t max_num_seqs, int32_t num_blocks) {
  ServeConfig cfg;
  cfg.num_blocks = num_blocks;
  cfg.block_size = kBlock;
  cfg.max_num_seqs = max_num_seqs;
  cfg.max_num_tokens = 32;
  cfg.max_blocks_per_seq = kBlocksPerSeq;
  cfg.num_spec_tokens = 1;
  cfg.async_spec = true;
  cfg.spec_trash_block = num_blocks;
  return cfg;
}

std::vector<int32_t> prompt_of(size_t j, int32_t n) {
  std::vector<int32_t> p(n);
  for (int32_t i = 0; i < n; ++i)
    p[i] = 1 + static_cast<int32_t>(j) * 1000 + i; // distinct: no prefix hit
  return p;
}

struct Run {
  Gpu gpu;
  std::vector<uint64_t> ids;              // per job, 0 until submitted
  std::vector<std::shared_ptr<CollectingSink>> sinks;
  std::vector<std::string> text, want, reason;
  std::vector<uint64_t> usage;
  std::vector<bool> done;
  int64_t eos_floor_waits = 0, stale = 0;
  int32_t finishing_left = -1, free_blocks = -1, total_blocks = -1;
  int64_t pinned_blocks = -1; // blocks the KV stay set pins after the drain
  bool stay_set_on = false;
  int64_t l2_samples = 0, l2_prefill_tokens = 0; // the async loop's L2 samples
  // EOS-cut rows the async loop marked / dropped after the fold
  // (ServeLoop::mark_surviving_cuts_); 0 on the sync loop
  int64_t cut_marks = 0, cut_drops = 0;
  bool fatal = false;
};

struct Harness {
  std::unique_ptr<Run> r = std::make_unique<Run>();
  std::vector<Job> jobs;
  ServeLoop *loop = nullptr;

  void submit(size_t j) {
    const Job &job = jobs[j];
    auto sink = std::make_shared<CollectingSink>();
    ServerSamplingParams sp;
    sp.temperature = 0.0f;  // greedy: a request that drafts (D2)
    sp.max_new_tokens = job.max_new;
    sp.min_tokens = job.min_tokens;
    sp.ignore_eos = job.ignore_eos;
    const uint64_t id = loop->submit(prompt_of(j, job.prompt), sp, sink).id;
    r->gpu.num[id] = static_cast<int32_t>(j);
    r->gpu.prompt_len[id] = job.prompt;
    if (job.always)
      r->gpu.always.insert(static_cast<int32_t>(j));
    if (job.never)
      r->gpu.never.insert(static_cast<int32_t>(j));
    for (int32_t off : job.eos_off)
      r->gpu.eos_at[static_cast<int32_t>(j)].insert(job.prompt + off);
    r->ids[j] = id;
    r->sinks[j] = sink;
  }
};

ForwardSampleFn sync_forward(Gpu &gpu) {
  return [&gpu](const BatchAssembler::AssembledBatch &b, const ServerSamplingParams &,
                const std::vector<std::vector<int32_t>> *, const RowSampling *, uint64_t *rid,
                int32_t *tok, bool *fin, int32_t *acc, int32_t *ids, int32_t *off) -> int32_t {
    const StepOut o = gpu.run(b);
    gpu.collected(o.seq); // the sync collect: right after the forward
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

// early: the loop whose collect_early() the launcher calls from inside every
// launch, AFTER the step's rows ran (so after a new owner's seed, the order of
// a prefill-graph replay or the end-of-forward fire), or nullptr.
AsyncForwardFns async_forward(Gpu &gpu, std::map<int32_t, StepOut> &pending,
                              ServeLoop *early = nullptr) {
  AsyncForwardFns f;
  // per async slot: the cut rows its last collect reported
  auto cuts = std::make_shared<std::map<int32_t, std::vector<Rollback>>>();
  f.launch = [&gpu, &pending, early](const BatchAssembler::AssembledBatch &b,
                                     const ServerSamplingParams &, const RowSampling *,
                                     int32_t slot) {
    pending[slot] = gpu.run(b);
    if (early != nullptr && early->collect_early())
      ++gpu.early_hits;
  };
  f.collect = [](int32_t, uint64_t *, int32_t *, bool *) -> int32_t {
    ADD_FAILURE() << "a drafting loop must collect the ragged form";
    return 0;
  };
  f.collect_spec = [&gpu, &pending, cuts](int32_t slot, uint64_t *rid, int32_t *tok,
                                          bool *fin, int32_t *acc, int32_t *ids,
                                          int32_t *off, int32_t cap,
                                          SpecCutOut *cut) -> int32_t {
    const StepOut o = pending.at(slot);
    check_ragged_fits(static_cast<int64_t>(o.ids.size()), cap);
    std::vector<Rollback> &c = (*cuts)[slot];
    c.clear();
    gpu.collected(o.seq, &c); // the async collect: after the next launch
    cut->n = static_cast<int32_t>(c.size());
    for (size_t i = 0; i < c.size(); ++i) {
      cut->rows[i] = c[i].row;
      cut->slots[i] = c[i].slot;
    }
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
  f.mark_cut = [&gpu, cuts](int32_t slot, const int32_t *rows, int32_t n) {
    gpu.mark_cut((*cuts)[slot], rows, n);
  };
  return f;
}

// One run of `jobs` on the sync or the async loop. `hook(h, rid, n)` is called
// at every verify row the device runs (n: that request's verify rows so far).
using Hook = std::function<void(Harness &, uint64_t, int)>;

// early: the async loop with early collect on (ServeLoop::enable_early_collect),
// the launcher calling collect_early() as python/tnd/step_hooks.py does.
std::unique_ptr<Run> run_jobs(bool async, const std::vector<Job> &jobs,
                              int32_t max_num_seqs = 8, const Hook &hook = nullptr,
                              int32_t num_blocks = 256, bool early = false) {
  Harness h;
  h.jobs = jobs;
  h.r->ids.assign(jobs.size(), 0);
  h.r->sinks.assign(jobs.size(), nullptr);
  // The stay set keeps its default (on with prefix caching): it may pin a
  // finished conversation's cached blocks for its next turn. The drain check
  // in expect_same counts those pins as held, not as leaked.
  ServeLoop loop(cfg_of(max_num_seqs, num_blocks), sync_forward(h.r->gpu), id_text());
  h.loop = &loop;
  loop.open_for_test();
  std::map<int32_t, StepOut> pending;
  if (async) {
    EXPECT_TRUE(loop.set_async_forward(
        async_forward(h.r->gpu, pending, early ? &loop : nullptr)));
    if (early)
      loop.enable_early_collect();
  }
  if (hook)
    h.r->gpu.on_verify = [&h, &hook](uint64_t rid, int n) { hook(h, rid, n); };
  for (size_t j = 0; j < jobs.size(); ++j)
    if (!jobs[j].later)
      h.submit(j);
  loop.run_until_drained_for_test(/*max_steps=*/2000);
  Run &r = *h.r;
  for (size_t j = 0; j < jobs.size(); ++j) {
    if (!r.sinks[j]) {
      ADD_FAILURE() << "job " << j << " was never submitted";
      r.text.emplace_back(); r.want.emplace_back(); r.reason.emplace_back();
      r.usage.push_back(0); r.done.push_back(false);
      continue;
    }
    std::string t;
    for (const auto &d : r.sinks[j]->deltas)
      t += d;
    r.text.push_back(t);
    r.reason.push_back(r.sinks[j]->finish_reason);
    r.usage.push_back(r.sinks[j]->completion_tokens);
    r.done.push_back(r.sinks[j]->done);
    r.want.push_back(as_text(expected_stream(r.gpu, r.ids[j], jobs[j])));
  }
  r.gpu.on_verify = nullptr;
  r.eos_floor_waits = loop.eos_floor_waits_for_test();
  r.stale = loop.stale_frames_dropped_for_test();
  r.finishing_left = loop.num_finishing_for_test();
  r.free_blocks = loop.num_free_blocks();
  r.total_blocks = loop.num_total_blocks();
  r.pinned_blocks = loop.stay_pinned_blocks_for_test();
  r.stay_set_on = loop.kv_stay_set();
  r.l2_samples = loop.prefill_step_samples();
  r.l2_prefill_tokens = loop.prefill_step_sample_tokens();
  r.cut_marks = loop.spec_cut_marks();
  r.cut_drops = loop.spec_cut_drops();
  r.fatal = loop.fatal();
  return std::move(h.r);
}

// Both loops: every request done; each job in `compared` with the closed-form
// tokens on the sync loop and the same tokens, finish reason and usage on the
// async loop; the device never disagreed with the host.
void expect_same(const Run &sync, const Run &async, const std::vector<Job> &jobs,
                 const std::set<size_t> &compared) {
  for (size_t j = 0; j < jobs.size(); ++j) {
    SCOPED_TRACE("job " + std::to_string(j));
    EXPECT_TRUE(sync.done[j]);
    EXPECT_TRUE(async.done[j]);
    if (!compared.count(j))
      continue;
    EXPECT_EQ(sync.text[j], sync.want[j]);
    EXPECT_EQ(async.text[j], sync.text[j]);
    EXPECT_EQ(async.reason[j], sync.reason[j]);
    EXPECT_EQ(async.usage[j], sync.usage[j]);
  }
  for (const Run *r : {&sync, &async}) {
    SCOPED_TRACE(r == &sync ? "sync" : "async");
    EXPECT_EQ(r->gpu.errors, 0) << "a row started where the device state was not";
    EXPECT_EQ(r->gpu.token_errors, 0) << "a row fed a token other than the true one";
    EXPECT_EQ(r->gpu.slot_errors, 0)
        << "a verify row ran on a slot another request's rollback had marked";
    EXPECT_EQ(r->gpu.block_conflicts, 0)
        << "a block went to another request while an uncollected row wrote it";
    EXPECT_FALSE(r->fatal);
    EXPECT_EQ(r->gpu.bad_marks, 0) << "the loop marked a row its collect never reported cut";
    // every cut the async collect reported was either marked or dropped
    EXPECT_EQ(r->cut_marks + r->cut_drops, r->gpu.cut_reported);
    EXPECT_EQ(r->finishing_left, 0) << "a request never drained";
    // Every request has retired, so a block off the free list is held only
    // through a stay-set pin. The stay set is at its default (on).
    EXPECT_TRUE(r->stay_set_on);
    EXPECT_GE(r->pinned_blocks, 0);
    EXPECT_EQ(r->free_blocks + r->pinned_blocks, r->total_blocks)
        << "a block is held by a retired request other than through a pin";
  }
}

std::set<size_t> all_of(const std::vector<Job> &jobs) {
  std::set<size_t> s;
  for (size_t j = 0; j < jobs.size(); ++j)
    s.insert(j);
  return s;
}

// ---- T21: the EOS floor ------------------------------------------------------

// Job 0: EOS at reply indices 3, 5, 6, below the floor of 10: some verify row
//        meets EOS at emitted[0] of a pair the device keeps (the cut lowers
//        it and the floor keeps the request running).
// Job 1: accepts every draft: rows start at P, P+2, ...; EOS at 2 and 4 sits
//        at emitted[1] of a kept pair; EOS at 7 at emitted[0] of the row at
//        P+6.
// Job 2: a floor, no EOS at all: held back behind its verify frames anyway.
// Job 3: no floor (the control).
// Job 4: EOS at reply index 12, past the floor: it finishes there.
// Job 5: EOS at reply index 1, as the first token of the first verify row.
// Job 6: accepts every draft; EOS at 1 is cut (rows then start at P+1, P+3,
//        ...), and EOS at 8 opens the kept pair of the row at P+7, when o = 8
//        = floor - 2: the last o the floor holds (review-2026-11-21-a6 m1).
const std::vector<Job> kFloorJobs = {
    {12, 30, 10, {3, 5, 6}},
    {9, 30, 10, {2, 4, 7}, /*always=*/true},
    {15, 24, 10, {}},
    {7, 26, 0, {}},
    {10, 20, 10, {12}},
    {11, 24, 10, {1}},
    {8, 24, 10, {1, 8}, /*always=*/true},
};

TEST(ServeLoopAsyncA6T21, EosFloorGivesTheSyncTokensAndCounts) {
  const auto sync = run_jobs(false, kFloorJobs);
  const auto async = run_jobs(true, kFloorJobs);
  expect_same(*sync, *async, kFloorJobs, all_of(kFloorJobs));
  // job 4 stops at its EOS past the floor; job 0 runs on past its EOS tokens
  EXPECT_EQ(sync->usage[4], 13u);
  EXPECT_EQ(sync->usage[0], 30u);
}

// What the run above must have exercised, so a quiet run cannot pass.
TEST(ServeLoopAsyncA6T21, TheRunCoversTheFloorCases) {
  const auto sync = run_jobs(false, kFloorJobs);
  const auto async = run_jobs(true, kFloorJobs);
  const Gpu &g = async->gpu;
  EXPECT_GT(g.lowered, 0) << "no EOS at emitted[0] of a kept pair";
  EXPECT_EQ(g.rollbacks_of.at(async->ids[6]), 2) << "job 6: the cuts at o = 1 and o = 8";
  EXPECT_GT(g.kept_eos_second, 0) << "no EOS at emitted[1] of a kept pair";
  EXPECT_GT(g.frameless_after_rollback, 0)
      << "no request ran on after a rollback with a frame-less row";
  EXPECT_GT(g.flagged, 0) << "no row ran behind a verify frame";
  EXPECT_GT(async->eos_floor_waits, 0) << "the floor never held a row back";
  EXPECT_EQ(sync->eos_floor_waits, 0) << "the sync loop has no frames to wait behind";
  // A rollback that lands after a later row of its request is allowed only
  // for a request that finishes there (its later row drains unused); for one
  // that keeps running it shows as an error in expect_same.
}

// ignore_eos gives floor 0 (admit_one): such a request is never held back,
// while the same request honouring EOS is.
TEST(ServeLoopAsyncA6T21, IgnoreEosHasNoFloor) {
  const auto honours = run_jobs(true, {{14, 24, 10, {}}});
  const auto ignores = run_jobs(true, {{14, 24, 10, {}, false, /*ignore_eos=*/true}});
  EXPECT_GT(honours->eos_floor_waits, 0);
  EXPECT_EQ(ignores->eos_floor_waits, 0);
  EXPECT_EQ(honours->text[0], ignores->text[0]);
  EXPECT_EQ(honours->gpu.errors + ignores->gpu.errors, 0);
}

// ---- Abort with a verify row in flight -----------------------------------------

// Two seats (max_num_seqs 2, so two spec slots). Job 0 is aborted when the
// device runs its third verify row: on the async loop that row is still in
// flight when the cancel is drained, so the request is parked FINISHING and its
// spec slot is freed at once. Job 2, submitted at the same moment, takes that
// slot; job 3, submitted when job 2 runs its fourth verify row (after job 0
// retired), takes job 0's request index.
const std::vector<Job> kAbortJobs = {
    {10, 40, 0, {}},
    {8, 60, 0, {}},
    {6, 12, 0, {}, false, false, /*later=*/true},
    {9, 10, 0, {}, false, false, /*later=*/true},
};

Hook abort_hook() {
  return [](Harness &h, uint64_t rid, int n) {
    if (rid == h.r->ids[0] && n == 3) {
      h.loop->request_abort(rid);
      h.submit(2);
    }
    if (h.r->ids[2] != 0 && rid == h.r->ids[2] && n == 4)
      h.submit(3);
  };
}

TEST(ServeLoopAsyncA6Abort, AVerifyRowInFlightThenANewOwnerOfTheSlotAndIndex) {
  const auto sync = run_jobs(false, kAbortJobs, 2, abort_hook());
  const auto async = run_jobs(true, kAbortJobs, 2, abort_hook());
  // job 0 is cut short at a point that depends on the loop (the async loop
  // drains the cancel before it collects the aborted row); the others run to
  // their closed form on both loops
  expect_same(*sync, *async, kAbortJobs, {1, 2, 3});
  const Gpu &g = async->gpu;
  const uint64_t r0 = async->ids[0], r2 = async->ids[2], r3 = async->ids[3];
  EXPECT_EQ(g.slot_of.at(r2), g.slot_of.at(r0)) << "the new request did not take the freed slot";
  EXPECT_EQ(g.idx_of.at(r3), g.idx_of.at(r0)) << "no later request reused the freed index";
  EXPECT_EQ(g.first_rows_flagged, 0) << "a first verify row read a carry";
  EXPECT_GT(async->stale, 0) << "the aborted request's in-flight row was not drained";
  EXPECT_GT(g.flagged, 0);
  // the aborted request streamed a prefix of its closed form
  EXPECT_EQ(async->want[0].rfind(async->text[0], 0), 0u);
  EXPECT_LT(async->usage[0], 40u);
}

// ---- A dead row's rollback on a slot that has a new owner (review M1) ------------

// One seat (max_num_seqs 1, one spec slot). Job 0 accepts every draft and has
// no floor; its rows start at P, P+2, P+4. The row at P+4 emits [EOS, x] and
// keeps both: the cut finishes job 0 with a row already in flight behind it
// (async loop). That dead row, run at P+6, emits [EOS, y] and keeps both: its
// collect cuts it. Job 1 waits for the seat and takes that slot. Both cuts of
// job 0 (the finishing row's and the dead row's) are reported by the collect
// and dropped after the fold: job 0 is not running any more, so no rollback is
// marked on its slot at all, and job 1's seed finds nothing to clear. (Before
// mark_surviving_cuts_ the collect marked both, and job 1's seed cleared the
// dead row's mark because its prompt step collected the dead row's step first.)
TEST(ServeLoopAsyncA6Slot, ADeadRowsRollbackLandsBeforeTheNewOwnersSeed) {
  const std::vector<Job> jobs = {{9, 40, 0, {5, 7}, /*always=*/true}, {6, 12, 0, {}}};
  const auto sync = run_jobs(false, jobs, 1);
  const auto async = run_jobs(true, jobs, 1);
  expect_same(*sync, *async, jobs, all_of(jobs));
  EXPECT_EQ(async->usage[0], 6u);
  const Gpu &g = async->gpu;
  const uint64_t r0 = async->ids[0], r1 = async->ids[1];
  EXPECT_EQ(g.slot_of.at(r1), g.slot_of.at(r0)) << "job 1 did not take job 0's slot";
  EXPECT_EQ(g.cut_reported, 2) << "the finishing row's and the dead row's cuts";
  EXPECT_EQ(async->cut_drops, 2) << "a finished request's cut was not dropped";
  EXPECT_EQ(g.rollbacks_of.count(r0), 0u) << "a rollback was marked for a finished request";
  EXPECT_EQ(sync->gpu.rollbacks_of.at(sync->ids[0]), 1) << "the sync loop has no dead row";
  EXPECT_EQ(g.rollback_handovers, 0) << "a new owner's seed found a previous owner's mark";
  EXPECT_GT(async->stale, 0) << "no row of job 0 was in flight at its finish";
}

// The same dead row under EARLY COLLECT (ServeLoop::collect_early). Two seats.
// Job 1's long prompt is chunked over many steps, so every step around job 0's
// finish carries prompt rows, and the step that admits job 2 into job 0's
// freed slot is launched before the dead row's step is collected: the launcher
// collects it from inside the launch, after job 2's prompt row (its seed) ran.
// Before the fix the dead row's cut marked the slot there, and job 2's first
// verify row restored job 0's state (slot_errors). Now the collect only reports
// the cut, and the serve loop marks a cut row's slot only for a request that
// is still running on that slot after the fold.
TEST(ServeLoopAsyncA6Slot, UnderEarlyCollectADeadRowsCutMarksNoNewOwner) {
  const std::vector<Job> jobs = {
      {9, 40, 0, {5, 7}, /*always=*/true}, {150, 6, 0, {}}, {6, 12, 0, {}}};
  const auto sync = run_jobs(false, jobs, 2);
  const auto async = run_jobs(true, jobs, 2, nullptr, 256, /*early=*/true);
  expect_same(*sync, *async, jobs, all_of(jobs));
  EXPECT_EQ(async->usage[0], 6u);
  const Gpu &g = async->gpu;
  const uint64_t r0 = async->ids[0], r2 = async->ids[2];
  EXPECT_GT(g.early_hits, 0) << "no launch collected the step in flight early";
  EXPECT_EQ(g.slot_of.at(r2), g.slot_of.at(r0)) << "job 2 did not take job 0's slot";
  EXPECT_GT(async->stale, 0) << "no row of job 0 was in flight at its finish";
  EXPECT_EQ(g.slot_errors, 0) << "a new owner's verify row found a dead row's mark";
  EXPECT_GE(async->cut_drops, 2) << "job 0's cuts were not reported and dropped";
  EXPECT_EQ(g.rollbacks_of.count(r0), 0u);
}

// The floor cases under early collect: a request that keeps running after a cut
// is still marked, the same number of times as on the async loop without early
// collect, and its tokens are the sync loop's.
TEST(ServeLoopAsyncA6T21, EarlyCollectKeepsTheFloorsMarks) {
  std::vector<Job> jobs = kFloorJobs;
  jobs.push_back({150, 6, 0, {}}); // a chunked prompt: the steps carry prompt rows
  const auto sync = run_jobs(false, jobs);
  const auto async = run_jobs(true, jobs);
  const auto early = run_jobs(true, jobs, 8, nullptr, 256, /*early=*/true);
  expect_same(*sync, *async, jobs, all_of(jobs));
  expect_same(*sync, *early, jobs, all_of(jobs));
  EXPECT_GT(early->gpu.early_hits, 0) << "no launch collected early";
  EXPECT_GT(early->cut_marks, 0) << "no running request was marked";
  EXPECT_EQ(early->gpu.rollbacks_of.at(early->ids[6]), 2) << "job 6: the cuts at o = 1 and 8";
  EXPECT_EQ(early->cut_marks, async->cut_marks);
}

// ---- The length limit with a row in flight ---------------------------------------

// Jobs 0 and 1 accept every draft. Job 0 asks for 10: 1 + 2 + 2 + 2 + 2 = 9,
// so its last pair is cut to the length limit (the device kept 2). Job 1 asks
// for 11: its last pair reaches 11 exactly, and the row scheduled behind it
// drains as FINISHING. Jobs 2 and 3 wait for their seats (max_num_seqs 2) and
// take the freed spec slots.
const std::vector<Job> kLengthJobs = {
    {10, 10, 0, {}, true},
    {12, 11, 0, {}, true},
    {7, 14, 0, {}},
    {5, 9, 0, {}},
};

TEST(ServeLoopAsyncA6Length, AFinishWithARowInFlightAndALengthCut) {
  const auto sync = run_jobs(false, kLengthJobs, 2);
  const auto async = run_jobs(true, kLengthJobs, 2);
  expect_same(*sync, *async, kLengthJobs, all_of(kLengthJobs));
  EXPECT_EQ(async->usage[0], 10u);
  EXPECT_EQ(async->usage[1], 11u);
  const Gpu &g = async->gpu;
  EXPECT_GT(async->stale, 0) << "no request finished with a row in flight";
  EXPECT_EQ(g.first_rows_flagged, 0);
  int reused = 0;
  for (const auto &kv : g.slot_owners)
    reused += (kv.first >= 0 && kv.second.size() >= 2) ? 1 : 0;
  EXPECT_GT(reused, 0) << "no spec slot changed owner";
}

// ---- The same, swept over every moment ------------------------------------------
//
// Whether a freed block reaches another request before the collect depends on
// which step allocates next, so one abort point or one finish proves little.
// The abort is swept over the victim's verify rows 2 .. 14, beside three
// decoding requests that cross block boundaries; the finishes come from eight
// requests of different lengths on four seats. The pool is small (kTightPool)
// so that a freed block comes back off the free list (first in, first out)
// within a few allocations. In every run the block check
// (Gpu::block_conflicts, in expect_same) must stay at 0: the A3.1 invariant
// that a request with a row in flight keeps its blocks until that row folds.
constexpr int32_t kTightPool = 24;

TEST(ServeLoopAsyncA6Abort, EveryAbortPointKeepsTheBlocksUntilTheDrain) {
  const std::vector<Job> jobs = {{10, 40, 0, {}}, {8, 50, 0, {}, true},
                                 {13, 50, 0, {}}, {6, 50, 0, {}, true}};
  int aborted_in_flight = 0;
  for (int at = 2; at <= 14; ++at) {
    SCOPED_TRACE("abort at verify row " + std::to_string(at));
    const Hook hook = [at](Harness &h, uint64_t rid, int n) {
      if (rid == h.r->ids[0] && n == at)
        h.loop->request_abort(rid);
    };
    const auto sync = run_jobs(false, jobs, 4, hook, kTightPool);
    const auto async = run_jobs(true, jobs, 4, hook, kTightPool);
    expect_same(*sync, *async, jobs, {1, 2, 3});
    aborted_in_flight += async->stale > 0 ? 1 : 0;
  }
  EXPECT_EQ(aborted_in_flight, 13) << "an abort found no row in flight";
}

TEST(ServeLoopAsyncA6Length, EveryFinishKeepsTheBlocksUntilTheDrain) {
  // Jobs 4-7 are submitted as jobs 0-3 run their first verify row (placed), so at most 4
  // requests wait: the queue cap (queue_cap_sessions) is max(4 seats, 24 / 16) = 4 on this
  // tight pool and refuses a fifth waiting request. All 8 still share the 24 blocks.
  std::vector<Job> jobs;
  for (int32_t j = 0; j < 8; ++j) {
    Job job{5 + 3 * j, 9 + 5 * j, 0, {}, (j % 2) == 0};
    job.later = j >= 4;
    jobs.push_back(job);
  }
  const Hook second_wave = [](Harness &h, uint64_t rid, int n) {
    for (size_t j = 0; j < 4; ++j)
      if (n == 1 && rid == h.r->ids[j] && h.r->ids[j + 4] == 0)
        h.submit(j + 4);
  };
  const auto sync = run_jobs(false, jobs, 4, second_wave, kTightPool);
  const auto async = run_jobs(true, jobs, 4, second_wave, kTightPool);
  expect_same(*sync, *async, jobs, all_of(jobs));
  EXPECT_GT(async->stale, 2) << "too few finishes with a row in flight";
}

// ---- The sequence capacity -------------------------------------------------------

// Prompt 200 + max_new 56 = 256 = max_blocks_per_seq x block_size. Every
// draft is rejected, so each verify row keeps 1 token and c = 199 + o. Behind
// a verify frame the row reserves to count c + 4; at o = 54 (c = 253) that is
// 257 > 256, so the row waits for the frame's fold and then runs frame-less
// at 254. (With every draft accepted the cap would only hold a row whose frame
// finishes the request.) No position at or past 256 is ever written, and the
// tokens are the sync loop's.
TEST(ServeLoopAsyncA6Capacity, ARequestAtTheSequenceCapacity) {
  Job j{200, 56, 0, {}};
  j.never = true;
  const std::vector<Job> jobs = {j};
  const auto sync = run_jobs(false, jobs);
  const auto async = run_jobs(true, jobs);
  expect_same(*sync, *async, jobs, all_of(jobs));
  EXPECT_EQ(async->usage[0], 56u);
  EXPECT_LE(async->gpu.max_pos, 255) << "a write at or past the sequence capacity";
  EXPECT_GE(async->gpu.max_pos, 250);
  EXPECT_GT(async->gpu.frameless_after_first[async->ids[0]], 0)
      << "the capacity cap never held a row back";
}

// ---- The L2 step-time sample on the async loop -----------------------------------

// The prefill ITL target (L2) learns a step's time from its prefill tokens. On
// the async loop those must be the batch's tokens minus the decode region's
// tokens, as on the sync loop. A verify row's K drafts sit in the decode
// region: counted as prefill, they made every decode step look like a prompt
// step (one sample per verify row of K tokens). No request here is preempted
// and no prompt hits the prefix cache, so the samples' prefill tokens sum to
// the prompts' lengths exactly.
TEST(ServeLoopAsyncA6L2, StepSamplesCountNoDraftsAsPrefill) {
  ::setenv("TND_PREFILL_ITL_TARGET_MS", "100", 1);
  ::setenv("TND_PREFILL_CHUNK_BUCKETS", "16,32", 1);
  const auto async = run_jobs(true, kLengthJobs, 2); // reads both in the constructor
  ::unsetenv("TND_PREFILL_ITL_TARGET_MS");
  ::unsetenv("TND_PREFILL_CHUNK_BUCKETS");
  int64_t prompt_tokens = 0;
  for (const Job &j : kLengthJobs)
    prompt_tokens += j.prompt;
  EXPECT_GT(async->gpu.verify_rows.size(), 0u) << "no verify row ran";
  EXPECT_GT(async->l2_samples, 0) << "the async loop sent no L2 sample";
  EXPECT_EQ(async->l2_prefill_tokens, prompt_tokens)
      << "the L2 samples' prefill tokens are not the prompts' tokens";
}

} // namespace
