/* kernels.h -- TND_KIND_KERNELS (frozen at v1): one kind with named op points.
 *
 * D46 §3; plugin-seams-and-design.md §3.2, §3.4, §3.5. The public tier of every
 * op is an upstream library (FlashInfer, cuBLASLt, DeepGEMM) or a TND kernel
 * (D43).
 *
 * Selection happens once per op signature, at model load and graph-bucket set-up,
 * never per call: the engine asks every provider's `supports`, takes the
 * operator's preference, else the highest score, else the builtin, and caches
 * the choice at the call site. A call is then one indirect call.
 *
 * Op names are part of the ABI ("paged_decode", "linear_w8a8", "sample", ...).
 * A changed parameter struct takes a new op name ("linear_w8a8.v2") or a larger
 * struct_size. Op parameter structs start with struct_size.
 *
 * Streams and graphs: a provider enqueues only on the stream it is given, never
 * synchronizes the device, never allocates inside `run`. A provider that
 * reports TND_KCAP_GRAPH_SAFE for an op must be capturable for it.
 */
#ifndef TND_PLUGIN_KERNELS_H
#define TND_PLUGIN_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#include "tnd/plugin/tensor.h"
#include "tnd/plugin/tnd_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

/* tnd_op_query.flags */
#define TND_Q_IN_GRAPH_CAPTURE 0x1u
#define TND_Q_DETERMINISTIC    0x2u /* batch-invariant results required (C-3) */

/* caps() bits */
#define TND_KCAP_GRAPH_SAFE      0x1u
#define TND_KCAP_NEEDS_WORKSPACE 0x2u
#define TND_KCAP_REENTRANT       0x4u /* may be called concurrently on one ctx */
#define TND_KCAP_NEEDS_SELFCHECK 0x8u /* the engine checks it once against the builtin */
#define TND_KCAP_DETERMINISTIC   0x10u

/* What the engine wants to run. */
typedef struct tnd_op_query {
  uint32_t struct_size;
  uint32_t flags;      /* TND_Q_* */
  const char *op;      /* NUL-terminated op name */
  int32_t cc_major;    /* compute capability of the device */
  int32_t cc_minor;
  tnd_dtype act;
  tnd_dtype weight;
  tnd_dtype kv;
  tnd_dtype out;
  int32_t head_dim;
  int32_t block_size;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int64_t m_max;       /* the largest leading dimension this choice serves (the graph bucket) */
  const void *params;  /* the op's parameter struct, or NULL */
} tnd_op_query;

typedef struct tnd_kernels_v1 {
  uint32_t struct_size;
  uint32_t reserved0;
  /* 0 = cannot run, and why says so; >0 = a preference score. Pure, thread-safe. */
  int32_t (*supports)(void *ctx, const tnd_op_query *q, char *why, size_t why_len);
  uint32_t (*caps)(void *ctx, const tnd_op_query *q);
  size_t (*workspace_bytes)(void *ctx, const tnd_op_query *q);
  /* Run the op. `params` is the op's parameter struct. TND_E_UNSUPPORTED is
   * allowed only outside graph capture; inside capture a failure disables the
   * provider for that op and the engine recaptures with the next one. */
  tnd_status (*run)(void *ctx, const char *op, const tnd_tensor *in, int32_t n_in,
                    tnd_tensor *out, int32_t n_out, const void *params, void *workspace,
                    size_t workspace_bytes, void *cuda_stream);
} tnd_kernels_v1;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_KERNELS_H */
