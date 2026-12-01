/* token_policy.h -- TND_KIND_TOKEN_POLICY (version 0, D39 §3.3).
 *
 * A per-row mask of the tokens a request may sample. Moves to version 1 when
 * RS-02 passes.
 *
 * `advance` and `fill_mask` run on a host worker pool, never on the driver
 * thread. Batch assembly reads one ready bit per flagged row (a row is flagged
 * by a grammar or TND_REQ_HAS_TOKEN_POLICY) and writes only flagged rows into a
 * compact mask buffer; a row whose mask is not ready is left out of that step.
 * Masks of a grammar and a policy combine by bitwise AND. A chain of providers
 * also combines by AND.
 *
 * With no provider and no grammar: one flag test per row.
 */
#ifndef TND_PLUGIN_TOKEN_POLICY_H
#define TND_PLUGIN_TOKEN_POLICY_H

#include <stddef.h>
#include <stdint.h>

#include "tnd/plugin/request.h"
#include "tnd/plugin/tnd_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tnd_token_policy_v0 {
  uint32_t struct_size;
  uint32_t reserved0;
  /* A request starts. *seq is the provider's state for it; NULL = no mask for it. */
  tnd_status (*begin)(void *ctx, const tnd_request_ctx *rctx, void **seq);
  /* Tokens were accepted (n of them); `rollback` tokens were taken back first
   * (speculative decoding). */
  tnd_status (*advance)(void *ctx, void *seq, const int32_t *accepted, size_t n,
                        uint32_t rollback);
  /* Write the allowed-token bitmask for the next position: bit t of row set =
   * token t allowed. `words` 32-bit words. Must finish by `deadline_ns`. */
  tnd_status (*fill_mask)(void *ctx, void *seq, uint32_t *row, size_t words,
                          uint64_t deadline_ns);
  void (*end)(void *ctx, void *seq);
} tnd_token_policy_v0;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_TOKEN_POLICY_H */
