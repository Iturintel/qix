// ep_row_shape.h — the row shape one EP rank reports to the convoy each step.
//
// The convoy (csrc/distributed/convoy_coordinator.h) agrees, per step, on the
// largest number of multi-token FORWARDS any rank runs (group_multi_rows) and
// on whether any rank has 1-token rows. A model that runs one forward per
// multi-token row plus one for the 1-token rows (DeepSeek-V4,
// `V4ForCausalLM._forward_paged_lockstep`) then issues the same dispatches on
// every rank.
//
// merge_context_rows (TND_V4_CONTEXT_BATCH=1): V4 runs the CONTEXT rows of a
// step — multi-token rows whose first position is past 0 (a prefix-cache
// suffix, chunk 2+ of a chunked prefill, a preempt replay) — in one forward
// per BAND (`V4LayerStack.prefill_context_paged`). The band rule, identical
// to `tnd._ep_runner.context_bands`: sort the rows by end position (first
// position + tokens), longest first, and open a new band whenever a row ends
// before half of its band's longest end. It bounds the indexer gather of a
// batched forward to 2x the per-row gather. The Python side reads the same
// variable (`tnd._ep_runner.schedule(merge_context=...)`); both live in one
// process, and both accept exactly "1".
//
// A row's first position is its num_computed_tokens at schedule time: the
// batch assembler places the row's tokens at num_computed .. num_computed +
// num_scheduled - 1 (batch_assembler.cpp).
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <vector>

#include "csrc/core/scheduler_core.h"

namespace tnd {
namespace server {

struct EpRowShape {
  int32_t n_prefill_rows = 0;  // rows that count as prefill (counts_as_prefill)
  int32_t n_multi_rows = 0;    // multi-token FORWARDS this rank will run
  // Of those, the forwards that run CONTEXT rows: one per context row, or one
  // per band with merge_context_rows. On the per-kind route each runs eagerly
  // (V4ForCausalLM._lockstep_context_row); rank 0's lockstep route price reads
  // the group's largest (convoy wire v7, csrc/distributed/lockstep_route.h).
  int32_t n_context_rows = 0;
  bool has_single = false;     // any 1-token row
  // Under pad mode (pad_decode_rows, DeepSeek-V4 MTP): the decode-labelled
  // 1-token rows the batch assembler pads to two positions (is_padded_row).
  // 0 with pad mode off.
  int32_t n_padded_rows = 0;
  // T_r, the tokens this rank reports: sched.total_tokens plus one dead
  // position per padded row, so it equals the assembler's real_tokens.
  int32_t tokens = 0;
};

// The number of bands `ends` (context rows' end positions) splits into.
// Sorts `ends` in place.
inline int32_t count_context_bands(std::vector<int64_t> &ends) {
  std::sort(ends.begin(), ends.end(), std::greater<int64_t>());
  int32_t bands = 0;
  int64_t band_max = -1;
  for (const int64_t e : ends) {
    if (band_max < 0 || 2 * e < band_max) {
      ++bands;
      band_max = e;
    }
  }
  return bands;
}

// A row counts as prefill for the convoy when the scheduler labelled it
// prefill OR it carries draft tokens (spec_k > 0, a verify row), whatever its
// label. The group's pad shape keys on "any rank has a prefill row": decode
// pads are 1-token rows appended after the decode region, and the assembler
// places them as such. A verify row in the decode region (plan-2026-11-10
// phase R) must still make the group pad prefill-shaped, as it did while it
// was labelled prefill. A row both labelled prefill and with drafts counts
// once.
inline bool counts_as_prefill(const ScheduleResult &sched, int32_t k) {
  return sched.is_prefill[k] || sched.spec_k[k] > 0;
}

// Pad mode (BatchAssembler::set_pad_decode_rows, DeepSeek-V4 MTP): the
// assembler gives every decode-labelled row of one scheduled token a dead
// second position (batch_assembler.cpp, the per-row loop). This is the same
// condition. Such a row reaches the model as a pair, beside the verify rows.
inline bool is_padded_row(const ScheduleResult &sched, int32_t k,
                          bool pad_decode_rows) {
  return pad_decode_rows && !sched.is_prefill[k] &&
         sched.num_scheduled_tokens[k] == 1;
}

// `pad_decode_rows`: the pad flag every rank holds alike (ServeLoop::
// set_pad_decode_rows). On, a padded row is reported as the pair it becomes:
// 2 tokens in `tokens` (T_r), prefill-class like a verify row (so its round
// pads prefill-shaped, after every real row), a 2-token row in the multi-row
// and context counts like a verify row, and not `has_single`. Off, every field
// is what it was before pad mode reached the convoy, and `tokens` is
// sched.total_tokens. No field of the convoy's wire changes meaning: each rank
// applies the rule to its own rows before it reports.
inline EpRowShape ep_row_shape(const ScheduleResult &sched,
                               bool merge_context_rows,
                               bool pad_decode_rows = false) {
  EpRowShape s;
  std::vector<int64_t> context_ends;
  for (int32_t k = 0; k < sched.num_scheduled; ++k) {
    const bool padded = is_padded_row(sched, k, pad_decode_rows);
    s.n_padded_rows += padded ? 1 : 0;
    if (padded || counts_as_prefill(sched, k))
      ++s.n_prefill_rows;
    const int32_t n = sched.num_scheduled_tokens[k] + (padded ? 1 : 0);
    if (n > 1) {
      const int32_t first = sched.num_computed_tokens[k];
      if (merge_context_rows && first > 0) {
        context_ends.push_back(static_cast<int64_t>(first) + n);
      } else {
        ++s.n_multi_rows;
        if (first > 0)
          ++s.n_context_rows;
      }
    } else if (n == 1) {
      s.has_single = true;
    }
  }
  if (!context_ends.empty()) {
    const int32_t bands = count_context_bands(context_ends);
    s.n_multi_rows += bands;
    s.n_context_rows += bands;
  }
  s.tokens = sched.total_tokens + s.n_padded_rows;
  return s;
}

}  // namespace server
}  // namespace tnd
