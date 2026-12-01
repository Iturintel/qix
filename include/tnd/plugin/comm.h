/* comm.h -- TND_KIND_COMM (frozen at v1): collectives and the EP exchange.
 *
 * D46 §3. Builtins: NCCL for tensor parallelism and DeepEP (csrc/distributed
 * tp_nccl, ep_nccl); FlashInfer `MoeAlltoAll` for the served EP path, whose
 * process group is gloo (python/tnd/_ep_runner.py make_moe_a2a).
 *
 * A communicator is created once per group, at start, and every collective is
 * enqueued on the stream it is given. A provider never synchronizes the device.
 *
 * Appended in v1.x (C-6): a health extension -- poll, abort, reform, join.
 */
#ifndef TND_PLUGIN_COMM_H
#define TND_PLUGIN_COMM_H

#include <stddef.h>
#include <stdint.h>

#include "tnd/plugin/tensor.h"
#include "tnd/plugin/tnd_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TND_REDUCE_SUM 0u
#define TND_REDUCE_MAX 1u

/* What a communicator joins. */
typedef struct tnd_comm_desc {
  uint32_t struct_size;
  int32_t world;
  int32_t rank;
  int32_t device;
  const void *unique_id; /* the bytes rank 0's `unique_id` wrote, sent to every rank
                            by the engine over its bootstrap socket */
  uint64_t unique_id_len; /* fixed width: the ABI stores no size_t (it is 4 bytes on a
                            32-bit target, 8 on a 64-bit one) */
  const char *purpose;   /* "tp", "ep", "ep_a2a": for logs and provider choice */
} tnd_comm_desc;

/* The EP exchange of one MoE layer: tokens go to the ranks that hold their
 * experts (dispatch), and the expert outputs come back (combine). */
typedef struct tnd_ep_exchange {
  uint32_t struct_size;
  int32_t  top_k;
  int32_t  num_experts;
  int32_t  num_tokens;      /* this rank's tokens in this call */
  int32_t  max_tokens;      /* the bound every buffer is sized for */
  int32_t  reserved0;
  tnd_tensor hidden;        /* [num_tokens, hidden] */
  tnd_tensor topk_ids;      /* [num_tokens, top_k] int32 */
  tnd_tensor topk_weights;  /* [num_tokens, top_k] float */
} tnd_ep_exchange;

typedef struct tnd_comm_v1 {
  uint32_t struct_size;
  uint32_t reserved0;
  /* Rank 0 writes the group's id into buf[0..cap); *len receives its size. */
  tnd_status (*unique_id)(void *ctx, const char *purpose, void *buf, size_t cap, size_t *len);
  tnd_status (*create)(void *ctx, const tnd_comm_desc *desc, void **comm);
  void (*destroy)(void *ctx, void *comm);
  tnd_status (*all_reduce)(void *ctx, void *comm, const tnd_tensor *in, tnd_tensor *out,
                           uint32_t op, void *cuda_stream);
  tnd_status (*all_gather)(void *ctx, void *comm, const tnd_tensor *in, tnd_tensor *out,
                           void *cuda_stream);
  tnd_status (*reduce_scatter)(void *ctx, void *comm, const tnd_tensor *in, tnd_tensor *out,
                               uint32_t op, void *cuda_stream);
  /* Variable-size all-to-all. send_counts and recv_counts are per rank, in
   * elements of in/out's leading dimension; host arrays of `world` entries. */
  tnd_status (*all_to_all_v)(void *ctx, void *comm, const tnd_tensor *in,
                             const int64_t *send_counts, tnd_tensor *out,
                             const int64_t *recv_counts, void *cuda_stream);
  /* EP dispatch: writes the tokens this rank's experts receive into `recv`
   * and an opaque handle `combine` needs. */
  tnd_status (*ep_dispatch)(void *ctx, void *comm, const tnd_ep_exchange *x, tnd_tensor *recv,
                            void **handle, void *cuda_stream);
  /* EP combine: sends the expert outputs back and sums them, weighted, into `out`.
   * Releases `handle`. */
  tnd_status (*ep_combine)(void *ctx, void *comm, void *handle, const tnd_tensor *expert_out,
                           tnd_tensor *out, void *cuda_stream);
} tnd_comm_v1;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_COMM_H */
