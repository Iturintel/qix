/* allocator.h -- TND_KIND_ALLOCATOR (frozen at v1), with the pool handle.
 *
 * D45 §2 item 10, D46 §3. Today's C API (csrc/alloc/tnd_alloc_c_api.h) is keyed
 * by device only. Every allocate and free here takes a pool, and a pool has a
 * budget, so two models in one process can share one allocator. Two models per
 * GPU is paid and later; the parameter freezes now so it does not wait for v2.
 *
 * The growable arena calls carry the existing tnd_vmm_arena_* contract: one
 * address range is reserved per array and physical memory is mapped into it as
 * it grows, so the base never moves and pointers baked into captured CUDA graphs
 * stay valid.
 *
 * The open builtin: cudaMallocAsync for device memory, and today's VMM arenas
 * for KV growth (kv_growth.py). One pool per engine.
 *
 * Every call is thread-safe and returns TND_E_OOM rather than aborting.
 */
#ifndef TND_PLUGIN_ALLOCATOR_H
#define TND_PLUGIN_ALLOCATOR_H

#include <stddef.h>
#include <stdint.h>

#include "tnd/plugin/tnd_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

/* tnd_pool, the opaque pool id, is defined in tnd_plugin.h because the
 * tnd_host_api workspace calls take one too. The provider returns the ids and
 * never returns 0: 0 is TND_POOL_HOST_DEFAULT, which the engine resolves to a
 * real id before any call in this table. A provider never sees 0. */

/* pool purpose, a hint */
#define TND_POOL_GENERAL 0u
#define TND_POOL_KV      1u
#define TND_POOL_WEIGHTS 2u

typedef struct tnd_pool_desc {
  uint32_t struct_size;
  uint32_t purpose;       /* TND_POOL_* */
  int32_t  device;
  uint32_t reserved0;
  const char *owner;      /* the model or engine that owns the pool, for logs */
  uint64_t budget_bytes;  /* 0 = no budget beyond the device */
} tnd_pool_desc;

typedef struct tnd_pool_usage {
  uint32_t struct_size;
  uint32_t reserved0;
  uint64_t budget_bytes;
  uint64_t reserved_bytes; /* address space reserved by arenas */
  uint64_t mapped_bytes;   /* physical memory held */
} tnd_pool_usage;

typedef struct tnd_allocator_v1 {
  uint32_t struct_size;
  uint32_t reserved0;
  tnd_status (*pool_create)(void *ctx, const tnd_pool_desc *desc, tnd_pool *out);
  void (*pool_destroy)(void *ctx, tnd_pool pool);
  tnd_status (*pool_usage)(void *ctx, tnd_pool pool, tnd_pool_usage *out);
  /* Device memory, visible on every stream of the device once returned. */
  tnd_status (*alloc)(void *ctx, tnd_pool pool, size_t bytes, void *cuda_stream, void **out);
  void (*dealloc)(void *ctx, tnd_pool pool, void *ptr, size_t bytes, void *cuda_stream);
  /* Pinned host memory (flags as cudaHostAlloc). */
  tnd_status (*host_alloc)(void *ctx, tnd_pool pool, size_t bytes, uint32_t flags, void **out);
  void (*host_free)(void *ctx, tnd_pool pool, void *ptr);
  /* Growable fixed-address arrays (tnd_vmm_arena_*). */
  tnd_status (*arena_reserve)(void *ctx, tnd_pool pool, size_t bytes, void **base,
                              size_t *granularity);
  tnd_status (*arena_commit)(void *ctx, void *base, size_t offset, size_t bytes);
  void (*arena_release)(void *ctx, void *base);
} tnd_allocator_v1;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_ALLOCATOR_H */
