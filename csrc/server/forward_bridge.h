#ifndef TND_SERVER_FORWARD_BRIDGE_H
#define TND_SERVER_FORWARD_BRIDGE_H
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>
#include "csrc/core/batch_assembler.h"
#include "csrc/core/host_tier.h"
#include "csrc/server/openai_schema.h"
namespace tnd { namespace server {
// One per-step forward+sample crossing. Fills caller-owned [num_reqs] output
// buffers; returns num_reqs.
//
// #7 spec-decode ragged output: when the caller passes non-null
// out_accepted_counts/out_new_token_ids/out_new_token_offsets (ServeLoop does
// iff num_spec_tokens > 0), the crossing ALSO fills the ragged accepted-token
// arrays — out_accepted_counts[i] = accepted+1 for request i, out_new_token_ids
// the flat ragged token array, out_new_token_offsets the [num_reqs+1] CSR
// offsets into it. out_tokens stays [num_reqs] (first accepted token per req)
// in both modes. All three ragged pointers stay nullptr on the M1 single-token
// path, which is then byte-identical to pre-spec-decode. No default arguments:
// they would not propagate through std::function::operator(), so every call
// site passes all ten.
//
// Per-row sampling settings. The server batches requests with DIFFERENT
// sampling settings in one step (there is no cohort gate any more), so every
// setting the sampler reads is handed over per row, in batch-row order: index i
// describes batch.req_ids[i] (the AssembledBatch reorders requests, decodes
// first). A convoy pad row carries neutral values: seed -1, temperature 0,
// top_p 1, top_k -1, min_p 0, ignore_eos 0.
//
// `uniform` is true iff every real row shares temperature, top_p, top_k, min_p,
// the three penalties and logprobs. Then `step` (the forward's second argument)
// holds exactly those shared values, and the Python side takes the scalar path
// it always took, CUDA graph included. When it is false, `step` holds row 0's
// values only and the Python side must sample each row with its own settings.
//
// THE STRUCT IS PRESENT ON EVERY NON-EMPTY STEP. nullptr means one thing only:
// there is no server-side row information at all (an empty batch). The seeds
// array keeps the contract it had: all-(-1) is published explicitly, because
// the Python side reads an absent array as "in-process engine, use the scalar".
struct RowSampling {
    const int64_t* seeds = nullptr;       // [num_reqs] -1 = unseeded
    const float* temperature = nullptr;   // [num_reqs] 0 = greedy
    const float* top_p = nullptr;         // [num_reqs] 1 = off
    const int32_t* top_k = nullptr;       // [num_reqs] <= 0 = off
    const float* min_p = nullptr;         // [num_reqs] 0 = off
    const uint8_t* ignore_eos = nullptr;  // [num_reqs] 1 = never finish on EOS
    bool uniform = true;
};

using ForwardSampleFn = std::function<int32_t(
    const tnd::BatchAssembler::AssembledBatch& batch,
    const ServerSamplingParams& step, // shared settings when rows->uniform; row 0's otherwise
    const std::vector<std::vector<int32_t>>* output_token_ids, // nullptr unless penalties active
    const RowSampling* rows, // per-row settings; nullptr = empty batch only
    uint64_t* out_req_ids,   // [num_reqs]
    int32_t*  out_tokens,    // [num_reqs]
    bool*     out_finished,  // [num_reqs]
    int32_t*  out_accepted_counts,   // [num_reqs] — accepted+1 per req (spec-decode)
    int32_t*  out_new_token_ids,     // flat ragged token array
    int32_t*  out_new_token_offsets)>; // [num_reqs+1] CSR offsets
// The async serve loop's two-call forward (TND_ASYNC_SCHED=1). `launch`
// enqueues step `slot`'s forward and sampling and returns WITHOUT waiting for
// the GPU; `collect` waits for that step and fills its outputs. The loop
// launches step k+1 before it collects step k, so the GPU never waits for the
// host between steps. slot alternates 0/1, matching the assembler's double
// buffer: step k's batch stays valid until step k is collected.
// Under the EP convoy the batch carries pad rows; their outputs are dropped
// before the fold.
//
// `collect_spec` (optional) is `collect` with the speculative outputs as well:
// the three ragged buffers of ForwardSampleFn (accepted count per row, the
// rows' tokens, each row's offset) and how many ints the token buffer holds;
// a result that would overrun it, or that has counts without offsets or
// tokens, throws (ragged_check.h). The serve loop calls it instead of
// `collect` when it drafts (num_spec_tokens > 0) and folds every step in the
// ragged form. The
// Python bridge sets both; a loop that drafts with only `collect` folds a
// verify row without its count, and the scheduler stops the process there.
//
// THE EOS CUT'S ROLLBACK MARK (`cut`, `mark_cut`). A verify row whose accepted
// draft the collect's EOS cut did not commit (serve.finish_verify_rows) leaves
// the model's state for that request one token ahead; the model is told to roll
// it back on the request's next row (GenerationModelRunner.mark_spec_rollback,
// keyed by the row's spec slot). Only a request that keeps running needs it
// (the min_tokens floor cleared its finish), and only while it still holds the
// slot that row used. A finished request's slot may already have a new owner,
// whose seed the mark must not follow (under early collect the collect runs
// inside the next launch, after that seed). So the collect does not mark: it
// reports the cut rows in `cut` (row index in the collected step, the spec slot
// that row ran on), and the serve loop, after the fold, calls `mark_cut(slot,
// rows, n)` once with the rows whose request is still running on that same
// slot (ServeLoop::mark_surviving_cuts_). `cut->n` is 0 on a step with no cut
// row; the buffers hold one entry per batch row.
//
// `rows_cap` rides here because `cut` is the one per-call argument of
// collect_spec that describes per-row buffers: how many rows the ragged
// accepted-count buffer holds (the offsets hold rows_cap + 1). The bridge
// refuses a result with more rows (ragged_check.h check_ragged_rows); -1 = not
// said, not checked. The cut buffers hold at least rows_cap entries.
struct SpecCutOut {
    int32_t* rows = nullptr;   // [batch rows] row index in the collected step
    int32_t* slots = nullptr;  // [batch rows] the spec slot that row ran on
    int32_t n = 0;             // cut rows reported
    int32_t rows_cap = -1;     // rows out_accepted_counts holds
};

struct AsyncForwardFns {
    std::function<void(const tnd::BatchAssembler::AssembledBatch& batch,
                       const ServerSamplingParams& step,
                       const RowSampling* rows, int32_t slot)> launch;
    std::function<int32_t(int32_t slot, uint64_t* out_req_ids,
                          int32_t* out_tokens, bool* out_finished)> collect;
    std::function<int32_t(int32_t slot, uint64_t* out_req_ids, int32_t* out_tokens,
                          bool* out_finished, int32_t* out_accepted_counts,
                          int32_t* out_new_token_ids,
                          int32_t* out_new_token_offsets,
                          int32_t ids_capacity, SpecCutOut* cut)> collect_spec;
    // Apply the rollback mark to `n` rows (`rows`: indices into the collected
    // step `slot`, a subset of what its collect reported in `cut`). Called at
    // most once per collect, only when a row survives (see SpecCutOut).
    std::function<void(int32_t slot, const int32_t* rows, int32_t n)> mark_cut;
    bool valid() const { return static_cast<bool>(launch) && static_cast<bool>(collect); }
};

// Non-blocking callbacks for detached async host-tier restore-ahead.
// `poll_completed` returns req_ids whose background H2D restore has finished
// (called before schedule; must never block).
// `enqueue` hands newly emitted PendingRestoreJobs to the background restore
// worker (called after forward launch; must never block).
struct HostRestoreFns {
    std::function<std::vector<int64_t>()> poll_completed;
    std::function<void(const std::vector<tnd::PendingRestoreJob>&)> enqueue;
    bool valid() const {
        return static_cast<bool>(poll_completed) && static_cast<bool>(enqueue);
    }
};

// Decode an id list to full text (production wraps tnd::tokenize::Tokenizer::decode).
using DecodeFn = std::function<std::string(const std::vector<int32_t>&)>;

// The forward crossing raised a GPU out-of-memory (Python `MemoryError`: tnd.serve
// turns `torch.OutOfMemoryError` into `ForwardOutOfMemory`, a MemoryError, after it
// freed what the failed forward held). The serve loop fails or requeues only that
// step's rows and keeps serving;
// every other exception still stops the server.
//
// fit_fraction: the share of the failed step's prompt rows that tnd.serve
// measured would have fit (its `fit_fraction` attribute, in [0.5, 0.9]); 0 when
// nothing was measured. The serve loop learns a prompt-row cap from it.
//
// lockstep_kept: under the EP convoy, the rank issued every exchange the
// failed step owed its peers (tnd.serve drained them as dummy exchanges), so
// the serve loop may undo this rank's rows alone and the group keeps serving.
// False: the peers wait in an exchange this rank never makes, and the group
// stops. drained_exchanges / drain_ms: the dummy exchanges issued and their
// wall time, for the [TND-OOM] line.
struct ForwardOutOfMemory : std::runtime_error {
  explicit ForwardOutOfMemory(const std::string& what, double fit = 0.0,
                              bool lockstep = false, int32_t drained = 0,
                              double ms = 0.0)
      : std::runtime_error(what), fit_fraction(fit), lockstep_kept(lockstep),
        drained_exchanges(drained), drain_ms(ms) {}
  double fit_fraction = 0.0;
  bool lockstep_kept = false;
  int32_t drained_exchanges = 0;
  double drain_ms = 0.0;
};
}} // namespace
#endif
