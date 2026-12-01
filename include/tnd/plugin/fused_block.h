/* fused_block.h -- TND_KIND_FUSED_BLOCK (frozen at v1).
 *
 * D46 §3: the shape of the mega chain (python/tnd/models/deepseek_v4_mega.py),
 * a whole chain of a layer's ops run as one provider call. The kind stays even
 * if the mega chain goes open. The open builtin is TND's per-op path
 * (TND_V4_FFN=tnd): `supports` answers 0 and every layer runs op by op.
 *
 * Choice per stack: `supports` sees one layer stack's description and answers
 * with a score or a reason to skip, as `auto_skip_reason()` does today. The
 * engine decides once per stack, at load, and logs the reason.
 *
 * The stack's dimensions travel as JSON (`shape_json`): one JSON object with a
 * required top-level "schema" key that holds TND_SCHEMA_FUSED_BLOCK_SHAPE, and
 * append-only keys (json.h, rules 1-6). The engine writes it. A provider that
 * finds another id, or none, answers 0 from `supports` and says so in `why`.
 */
#ifndef TND_PLUGIN_FUSED_BLOCK_H
#define TND_PLUGIN_FUSED_BLOCK_H

#include <stddef.h>
#include <stdint.h>

#include "tnd/plugin/json.h"
#include "tnd/plugin/tensor.h"
#include "tnd/plugin/tnd_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The schema id of tnd_block_query.shape_json: the value of its "schema" key (json.h). */
#define TND_SCHEMA_FUSED_BLOCK_SHAPE "tnd.fused_block.shape.v1"

/* One layer stack the engine could hand to a provider. */
typedef struct tnd_block_query {
  uint32_t struct_size;
  int32_t cc_major;
  int32_t cc_minor;
  int32_t ep_world;   /* 1 without expert parallelism */
  int32_t tp_world;
  int32_t reserved0;
  const char *block;      /* NUL-terminated block name: "moe_ffn", ... */
  const char *arch;       /* the model's architecture, e.g. "DeepseekV4ForCausalLM" */
  const char *shape_json; /* the stack's dimensions (dim, inter, experts, top_k, ...): a JSON
                             object with "schema": TND_SCHEMA_FUSED_BLOCK_SHAPE; never NULL */
} tnd_block_query;

typedef struct tnd_fused_block_v1 {
  uint32_t struct_size;
  uint32_t reserved0;
  /* 0 = skip this stack, and why says so; >0 = a preference score. Pure. */
  int32_t (*supports)(void *ctx, const tnd_block_query *q, char *why, size_t why_len);
  /* Bind the stack's weights once, at load, outside graph capture. */
  tnd_status (*prepare)(void *ctx, const tnd_block_query *q, const tnd_tensor *weights,
                        int32_t n_weights, void **block);
  size_t (*workspace_bytes)(void *ctx, void *block, int64_t m_max);
  tnd_status (*run)(void *ctx, void *block, const tnd_tensor *in, int32_t n_in,
                    tnd_tensor *out, int32_t n_out, void *workspace, size_t workspace_bytes,
                    void *cuda_stream);
  void (*release)(void *ctx, void *block);
} tnd_fused_block_v1;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_FUSED_BLOCK_H */
