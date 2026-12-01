/* tnd_plugin.h -- the TND plugin ABI, version 1: kinds, status codes, the
 * provider and plugin descriptors, and the services the engine offers a plugin.
 *
 * Source decisions: D46 §3 (kinds, what freezes), D39 §3 (security kinds),
 * D45 §2 (operations hooks).
 *
 * Rules every header in include/tnd/plugin/ follows:
 *   1. C99. No C++ types. Every header compiles alone as C and as C++.
 *   2. Every struct and every call table starts with `uint32_t struct_size`.
 *      Structs and tables are append-only: a new field or call goes at the end,
 *      and a reader touches only what fits in the struct_size it was given.
 *      A struct that crosses the ABI as an array element (tnd_http_header,
 *      tnd_event) has no struct_size of its own. The call or struct that carries
 *      the array carries the element stride instead: the bytes from one element
 *      to the next, as the host built them. A provider steps through the array by
 *      that stride, never by its own sizeof, and reads only the fields that fit
 *      in the stride. Such a struct grows the same way: by appending.
 *      One array runs the other way, from the plugin to the host:
 *      tnd_plugin_desc.providers. Its element, tnd_provider, does start with
 *      struct_size, and the stride of the array is providers[0].struct_size:
 *      the plugin's sizeof(tnd_provider). The host steps through it with
 *      tnd_provider_at, never providers[i].
 *   3. Fixed-width integer types only. Padding is written out as `reserved`
 *      fields set to zero, so the layout does not depend on the compiler.
 *      Kind ids, status codes and verdicts are `uint32_t` with #define values,
 *      not C enums, because the size of a C enum is up to the compiler.
 *   4. A plugin never throws, never calls exit, and logs only through the
 *      host's `log` call.
 *   5. A kind marked "version 0" is in the ABI but outside the compatibility
 *      promise (D43): its calls may change in a minor release. A frozen kind's
 *      existing calls never change after the v1 freeze; it grows by appending.
 *   6. A JSON string that crosses the ABI (TUNING, FUSED_BLOCK) is one JSON
 *      object with a required top-level "schema" key, and its keys are
 *      append-only. json.h states the contract and holds the check.
 *
 * The open engine registers a builtin provider for every kind, named
 * "builtin.<kind>". A plugin provider replaces the builtin only when it loads
 * and its ABI matches; otherwise the engine runs the builtin and logs why.
 */
#ifndef TND_PLUGIN_TND_PLUGIN_H
#define TND_PLUGIN_TND_PLUGIN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define TND_PLUGIN_EXPORT __declspec(dllexport)
#else
#define TND_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

/* ABI version of the descriptors in this file. A different major is refused. */
#define TND_PLUGIN_ABI_MAJOR 1u
#define TND_PLUGIN_ABI_MINOR 0u

/* ---- Status codes -------------------------------------------------------- */
typedef uint32_t tnd_status;
#define TND_OK            0u
#define TND_E_UNSUPPORTED 1u /* this provider cannot do it; the engine tries the next one */
#define TND_E_INVALID     2u /* bad argument */
#define TND_E_OOM         3u /* out of memory, host or device */
#define TND_E_CUDA        4u /* a CUDA call failed; the message carries the cudaError_t */
#define TND_E_INTERNAL    5u /* anything else; a C++ provider maps an escaped exception here */
#define TND_E_DENIED      6u /* the provider refuses (a model source that will not open a model) */

/* ---- Kinds --------------------------------------------------------------- */
/* Ids are fixed forever. A new kind takes the next id and enters at version 0.
 * The per-kind version a provider implements goes in tnd_provider.kind_abi_version.
 * TND_KIND_<X>_VERSION is the version this header set defines. */
typedef uint32_t tnd_plugin_kind;
#define TND_KIND_TUNING           1u  /* frozen v1: profiles and the autotune tick (tuning.h) */
#define TND_KIND_KERNELS          2u  /* frozen v1: one kind, named op points (kernels.h) */
#define TND_KIND_ALLOCATOR        3u  /* frozen v1: device memory, with a pool handle (allocator.h) */
#define TND_KIND_COMM             4u  /* frozen v1: collectives and the EP exchange (comm.h) */
#define TND_KIND_ROUTING          5u  /* frozen v1: placement of a request on a copy (routing.h) */
#define TND_KIND_FUSED_BLOCK      6u  /* frozen v1: a whole layer chain, the mega chain's shape (fused_block.h) */
#define TND_KIND_CONTROL          7u  /* version 0: knobs read and set at run time (control.h) */
#define TND_KIND_ADMISSION        8u  /* frozen v1: identity, quota and capacity stages (admission.h) */
#define TND_KIND_EVENTS           9u  /* frozen v1: per-request and security events (events.h) */
#define TND_KIND_MODEL_SOURCE     10u /* frozen v1: where model files come from (model_source.h) */
#define TND_KIND_TOKEN_POLICY     11u /* version 0: a per-row token mask (token_policy.h) */
#define TND_KIND_STREAM_FILTER    12u /* version 0: a filter on streamed text (stream_filter.h) */
#define TND_KIND_KV_LIFECYCLE     13u /* version 0: KV blocks that change owner (kv_lifecycle.h) */
#define TND_KIND_CHANNEL_SECURITY 14u /* version 0: the rank sockets (channel_security.h) */
#define TND_KIND_SCHEDULING       15u /* version 0: one array call per step (scheduling.h) */
#define TND_KIND_KV_TIER          16u /* version 0: lower KV tiers below the GPU pool (kv_tier.h) */
#define TND_KIND_KV_TRANSFER      17u /* reserved: version 0 in a v1.x minor, frozen at v2. No header yet */
#define TND_KIND_COUNT            18u /* one past the largest id this header set knows */

#define TND_KIND_TUNING_VERSION           1u
#define TND_KIND_KERNELS_VERSION          1u
#define TND_KIND_ALLOCATOR_VERSION        1u
#define TND_KIND_COMM_VERSION             1u
#define TND_KIND_ROUTING_VERSION          1u
#define TND_KIND_FUSED_BLOCK_VERSION      1u
#define TND_KIND_CONTROL_VERSION          0u
#define TND_KIND_ADMISSION_VERSION        1u
#define TND_KIND_EVENTS_VERSION           1u
#define TND_KIND_MODEL_SOURCE_VERSION     1u
#define TND_KIND_TOKEN_POLICY_VERSION     0u
#define TND_KIND_STREAM_FILTER_VERSION    0u
#define TND_KIND_KV_LIFECYCLE_VERSION     0u
#define TND_KIND_CHANNEL_SECURITY_VERSION 0u
#define TND_KIND_SCHEDULING_VERSION       0u
#define TND_KIND_KV_TIER_VERSION          0u

/* ---- Pools ---------------------------------------------------------------- */
/* A pool id: one budgeted share of a device's memory, owned by one model or by
 * the engine (D45 §2 item 10). The active ALLOCATOR provider issues the ids
 * (allocator.h pool_create) and never issues 0. Every allocate and free call in
 * this ABI carries one, so two models in one process can share one allocator.
 *
 * TND_POOL_HOST_DEFAULT (0) is valid only in the tnd_host_api workspace calls.
 * There it names the engine's general pool on the call's device; the engine
 * replaces it with that pool's real id before it calls the ALLOCATOR. A v1.0
 * engine has one pool per device, so a v1.0 plugin passes TND_POOL_HOST_DEFAULT.
 * An engine that runs several models hands a plugin the pool of the model it is
 * working for in a field appended later; the calls below already take it. */
typedef uint64_t tnd_pool;
#define TND_POOL_HOST_DEFAULT ((tnd_pool)0)

/* ---- Log levels ---------------------------------------------------------- */
#define TND_LOG_ERROR 0u
#define TND_LOG_WARN  1u
#define TND_LOG_INFO  2u
#define TND_LOG_DEBUG 3u

/* ---- Lifecycle calls (version 0, D45 §2 item 9) --------------------------- */
/* What a provider (or the builtin sleep/wake endpoint) asks the engine to do.
 * `model` names the model when one process serves several; NULL means the only
 * one. Version 0: the calls may change in a minor release, so they live in their
 * own table, reached through tnd_host_api.lifecycle, and the frozen host table
 * never changes shape when they do. Each call blocks its caller, never the
 * driver thread. */
#define TND_LIFECYCLE_VERSION 0u

typedef struct tnd_lifecycle_v0 {
  uint32_t struct_size;
  uint32_t version; /* TND_LIFECYCLE_VERSION */
  tnd_status (*quiesce)(const char *model, uint64_t deadline_ns);
  tnd_status (*release_gpu_memory)(const char *model);
  tnd_status (*restore)(const char *model);
} tnd_lifecycle_v0;

/* ---- Services the engine offers a plugin ---------------------------------- */
typedef struct tnd_host_api {
  uint32_t struct_size;
  uint32_t abi_major; /* TND_PLUGIN_ABI_MAJOR of the engine */
  uint32_t abi_minor;
  uint32_t reserved0;
  /* Log one line through the engine's log, tagged with the plugin's name. */
  void (*log)(uint32_t level, const char *plugin, const char *msg);
  /* A configuration value for this plugin, or NULL when unset. The string lives
   * until shutdown. */
  const char *(*config_get)(const char *plugin, const char *key);
  /* Device workspace through the active ALLOCATOR, charged to `pool`. Outside
   * CUDA graph capture only. `pool` is TND_POOL_HOST_DEFAULT (the engine's
   * general pool on `device`) or a pool id the engine gave this plugin. A pool
   * on another device, or one the engine did not give, returns TND_E_INVALID;
   * a pool whose budget is spent returns TND_E_OOM. `workspace_free` takes the
   * same `device` and `pool` the allocation was made with. */
  tnd_status (*workspace_alloc)(int32_t device, tnd_pool pool, size_t bytes, void **out);
  void (*workspace_free)(int32_t device, tnd_pool pool, void *p);
  /* CLOCK_MONOTONIC nanoseconds, the clock every *_ns field in this ABI uses. */
  uint64_t (*now_ns)(void);
  /* cudaRuntimeGetVersion and cudaDriverGetVersion of the engine; 0 without CUDA.
   * A plugin built for a newer CUDA major refuses in init. */
  int32_t cuda_runtime_version;
  int32_t cuda_driver_version;
  /* EVENTS: the provider's thread calls this to have queued events delivered to
   * its `drain` (events.h). `max_events` bounds one call; 0 means no bound: the
   * call delivers every event queued when it starts. Returns the number of
   * events delivered. Never called on the driver thread. */
  size_t (*events_pump)(void *provider_ctx, size_t max_events);
  /* Lifecycle calls, version 0; NULL when the engine offers none. */
  const tnd_lifecycle_v0 *lifecycle;
} tnd_host_api;

/* ---- One provider: one kind, one call table ------------------------------- */
/* 32 bytes in v1.0. A plugin lists its providers in one array
 * (tnd_plugin_desc.providers), and every element of that array has the same
 * struct_size: sizeof(tnd_provider) of the plugin's build. A later minor may
 * append fields, which makes that size larger. */
typedef struct tnd_provider {
  uint32_t struct_size;
  tnd_plugin_kind kind;
  uint32_t kind_abi_version; /* the version of the kind's table this provider fills */
  uint32_t reserved0;
  const char *name;          /* "vendor.thing"; "builtin.*" is reserved for the engine */
  const void *vtable;        /* points at the kind's table, e.g. tnd_admission_v1 */
} tnd_provider;

/* ---- One plugin library --------------------------------------------------- */
typedef struct tnd_plugin_desc {
  uint32_t struct_size;
  uint32_t abi_major; /* must equal TND_PLUGIN_ABI_MAJOR */
  uint32_t abi_minor;
  uint32_t n_providers;
  const char *name;
  const char *version;
  const char *vendor;
  const char *license_id; /* SPDX id */
  /* Called once, under the loader lock. `ctx` is passed back to every call of
   * every provider of this plugin. On failure write why into `why` and return a
   * status; the engine then runs the builtins and prints the reason. */
  tnd_status (*init)(const tnd_host_api *host, void **ctx, char *why, size_t why_len);
  void (*shutdown)(void *ctx);
  const tnd_provider *providers; /* n_providers elements, providers[0].struct_size
                                    bytes apart. Read them with tnd_provider_at,
                                    never providers[i] */
} tnd_plugin_desc;

/* Provider `i` of a plugin, for i in 0..n_providers-1, found by the plugin's
 * stride: the struct_size of the first element. A host built against v1.0 so
 * reads the v1.0 fields of every provider of a plugin whose tnd_provider is
 * larger. The host reads only the fields that fit in that struct_size, and
 * refuses a plugin whose providers[0].struct_size is below 32, the v1.0 size.
 * Call it only when n_providers is not 0. */
static inline const tnd_provider *tnd_provider_at(const tnd_plugin_desc *desc, uint32_t i) {
  return (const tnd_provider *)(const void *)((const char *)desc->providers +
                                              (size_t)i * desc->providers[0].struct_size);
}

/* The only symbol the loader resolves in a plugin library. */
typedef const tnd_plugin_desc *(*tnd_plugin_get_v1_fn)(void);
#define TND_PLUGIN_ENTRY_SYMBOL "tnd_plugin_get_v1"

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_TND_PLUGIN_H */
