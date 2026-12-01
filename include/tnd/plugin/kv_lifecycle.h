/* kv_lifecycle.h -- TND_KIND_KV_LIFECYCLE (version 0, D39 §3.3).
 *
 * KV blocks that change owner. Called on the driver thread, before the step's
 * forward is enqueued, at most once per step each and only with a non-empty
 * list: one call per step with an array, never one per block. A provider
 * enqueues its work (a batched fill kernel, say) on `cuda_stream`, the forward
 * stream, so stream order lands it before the new owner's first write. The
 * driver thread never waits on it. Outside graph capture.
 *
 * Namespaces are the engine's per-block owner ids (the BlockSec side array).
 * Moves to version 1 when RS-03 passes.
 *
 * With no provider: one branch per step.
 */
#ifndef TND_PLUGIN_KV_LIFECYCLE_H
#define TND_PLUGIN_KV_LIFECYCLE_H

#include <stddef.h>
#include <stdint.h>

#include "tnd/plugin/request.h"
#include "tnd/plugin/tnd_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tnd_kv_lifecycle_v0 {
  uint32_t struct_size;
  uint32_t reserved0;
  /* Blocks taken from the free list in this step whose namespace changed:
   * block_ids[i] moves from old_ns[i] to new_ns[i]. */
  tnd_status (*on_reassign)(void *ctx, const int32_t *block_ids, const uint32_t *old_ns,
                            const uint32_t *new_ns, size_t n, void *cuda_stream);
  /* Blocks of a TND_REQ_NO_RETAIN request whose reference count reached zero. */
  tnd_status (*on_release)(void *ctx, const tnd_request_ctx *rctx, const int32_t *block_ids,
                           size_t n, void *cuda_stream);
} tnd_kv_lifecycle_v0;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_KV_LIFECYCLE_H */
