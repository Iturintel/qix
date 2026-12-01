/* kv_tier.h -- TND_KIND_KV_TIER (version 0, D45 §2 item 8, D46 §3).
 *
 * The plug point where KV tiers below the GPU pool attach: host RAM, NVMe, an
 * object store, and the paid tier policy. Named KV_TIER, not KV_STORAGE, which
 * clashes with TND_KV_STORAGE (python/tnd/kv_spec.py:80).
 *
 * The shape is the copy lists one scheduler step already hands the runner
 * (csrc/core/host_tier.h HostTierCopies): content hash to slot, one copy list
 * per step, and the ordering rules written there:
 *   1. every spill reads its GPU block before any KV write of the step and before
 *      any restore of the step writes a GPU block;
 *   2. a restore whose slot is also in this step's spill list reads what that
 *      spill wrote;
 *   3. every restore lands before the step's forward reads KV;
 *   4. step k's copies finish, or are stream-ordered, before step k+1's;
 *   5. a block in rotate_flush gets a new owner in this step: a queued or
 *      in-flight copy of it completes before the step's KV writes;
 *   6. a restore whose slot has a queued copy runs after that copy.
 *
 * The builtin is the open CPU host tier (python/tnd/kv_host_tier.py), with its
 * served behaviour unchanged. Encryption of offloaded KV at rest attaches here
 * through `seal` and `unseal` (security round 2); KV_TRANSFER covers only
 * transfers between nodes.
 *
 * Version 0: these calls may change in a minor release. With no provider: the
 * builtin runs in the engine, no call across the ABI.
 */
#ifndef TND_PLUGIN_KV_TIER_H
#define TND_PLUGIN_KV_TIER_H

#include <stddef.h>
#include <stdint.h>

#include "tnd/plugin/tnd_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A pair of equal-length int32 arrays: from[i] is copied to to[i]. */
typedef struct tnd_kv_copy_list {
  const int32_t *from;
  const int32_t *to;
  uint32_t n;
  uint32_t reserved0;
} tnd_kv_copy_list;

/* One step's copies. Block ids and plane ids index the GPU pools; slots index
 * the tier. Blocks and planes have separate index spaces on both sides. */
typedef struct tnd_kv_tier_step {
  uint32_t struct_size;
  uint32_t reserved0;
  uint64_t step;               /* the scheduler step these copies belong to */
  tnd_kv_copy_list spill;      /* GPU block -> tier slot */
  tnd_kv_copy_list restore;    /* tier slot -> GPU block */
  tnd_kv_copy_list spill_planes;   /* GPU window plane -> tier plane slot */
  tnd_kv_copy_list restore_planes; /* tier plane slot -> GPU window plane */
  tnd_kv_copy_list rotate;     /* blocks of rotated-out conversations -> tier slots,
                                  copied between steps (rules 5 and 6) */
  const int32_t *rotate_lens;  /* blocks per rotated conversation, in list order */
  uint32_t n_rotate_lens;
  uint32_t n_rotate_flush;
  const int32_t *rotate_flush; /* rotated blocks that lose their content in this step */
  const uint8_t *spill_hashes; /* 16 bytes per spill entry: the content hash the slot holds */
  const uint64_t *retain_until_ns; /* per spill entry: keep at least until; 0 = no TTL */
} tnd_kv_tier_step;

typedef struct tnd_kv_tier_v0 {
  uint32_t struct_size;
  uint32_t reserved0;
  /* Slots the tier holds, and the bytes of one block and one plane. */
  tnd_status (*attach)(void *ctx, uint64_t block_bytes, uint64_t plane_bytes,
                       uint64_t *slots, uint64_t *plane_slots);
  /* Run one step's copies, keeping rules 1-6, on `cuda_stream`. */
  tnd_status (*copies)(void *ctx, const tnd_kv_tier_step *step, void *cuda_stream);
  /* Optional (NULL = none): seal or unseal one slot's bytes at rest. */
  tnd_status (*seal)(void *ctx, uint64_t slot, const uint8_t hash[16]);
  tnd_status (*unseal)(void *ctx, uint64_t slot, const uint8_t hash[16]);
} tnd_kv_tier_v0;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_KV_TIER_H */
