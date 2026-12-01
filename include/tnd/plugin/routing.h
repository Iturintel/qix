/* routing.h -- TND_KIND_ROUTING (frozen at v1; was v2 in D35).
 *
 * D46 §3 and §1 position 3. The builtin is the node router over local replicas
 * (csrc/distributed/node_router.h NodeRouterPolicy: prefix hashing, sticky
 * sessions, load routing), which is open. Multi-node routing and the fleet
 * router are paid providers.
 *
 * `decide` takes the request context, so a provider can place by tenant (R-2).
 * It runs on the router's HTTP thread for every request, once.
 *
 * One request's life, the same as NodeRouterPolicy's (node_router.cpp:1594-1625):
 *   1. `decide` picks a copy and may charge it work (`charged`).
 *   2. `on_first_byte` runs once when the copy sends its first response byte;
 *      the provider takes `charged` off the copy's pending work
 *      (NodeRouterPolicy::clear_pending).
 *   3. `release` runs once when the request ends, answered or not
 *      (NodeRouterPolicy::release and note_done). A request that ends before its
 *      first byte gets `release` only, so the provider clears `charged` there too
 *      when `first_byte_seen` is 0.
 *
 * `on_first_byte` and `release` carry the request's id, `req_id`. It is the same
 * value as `tnd_request_ctx.req_id` of the context `decide` saw, so a provider
 * that keeps per-request or per-tenant state in `decide` finds it again by
 * `req_id` and drops it in `release`. The router sets `rctx->struct_size`
 * (sizeof(tnd_request_ctx) of its build) and `rctx->req_id` before `decide`.
 * The id is never 0.
 *
 * The id is the router process's own. A router in front of several engine
 * copies is a separate process from each copy, and a copy gives the request
 * another id for its ADMISSION calls and events (admission.h). The two ids are
 * not equal, so a provider must not join ROUTING state to ADMISSION state by
 * `req_id`.
 */
#ifndef TND_PLUGIN_ROUTING_H
#define TND_PLUGIN_ROUTING_H

#include <stddef.h>
#include <stdint.h>

#include "tnd/plugin/request.h"
#include "tnd/plugin/tnd_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The placement rule the operator chose for the router (--policy). A provider
 * may follow it or ignore it; the builtin follows it. */
#define TND_ROUTE_MODE_HASH    0u /* prefix-hash affinity (NodeRouterPolicy::decide) */
#define TND_ROUTE_MODE_SESSION 1u /* sticky sessions (decide_session) */
#define TND_ROUTE_MODE_LOAD    2u /* sticky sessions placed by pending work (decide_load) */

/* What the router knows about a request when it places it. */
typedef struct tnd_route_query {
  uint32_t struct_size;
  uint32_t key_len;
  const uint8_t *key;     /* the routing key: prefix signature or session id */
  int64_t prompt_chars;   /* the size of the prompt the router saw, for load routing */
  uint64_t now_ns;
  uint32_t mode;          /* TND_ROUTE_MODE_* */
  uint32_t reserved0;
} tnd_route_query;

#define TND_ROUTE_REASON_BYTES 64u

typedef struct tnd_route_decision {
  uint32_t struct_size;
  int32_t copy;           /* the chosen copy; -1 = none (the router answers 502 or 503) */
  int32_t affine;         /* the copy the key is affine to, for the log */
  int32_t reserved0;
  int64_t charged;        /* load routing: work added to the copy's pending count */
  char reason[TND_ROUTE_REASON_BYTES]; /* "hash", "session", "load-new", ... NUL-terminated */
} tnd_route_decision;

typedef struct tnd_routing_v1 {
  uint32_t struct_size;
  uint32_t reserved0;
  /* The copies behind the router, as "http://host:port" URLs, in rank order.
   * Called at start and whenever the set changes. */
  tnd_status (*update_copies)(void *ctx, const char *const *urls, size_t n);
  tnd_status (*decide)(void *ctx, const tnd_request_ctx *rctx, const tnd_route_query *q,
                       tnd_route_decision *out);
  /* The copy sent the request's first response byte. `req_id` is the id of the
   * context `decide` saw. `charged` is what `decide` charged; take it off the
   * copy's pending work. Called at most once. */
  void (*on_first_byte)(void *ctx, uint64_t req_id, int32_t copy, int64_t charged);
  /* The request ended. `req_id` is the id of the context `decide` saw.
   * `ok` is 1 when the client took the whole answer.
   * `first_byte_seen` is 0 when on_first_byte never ran, so `charged` is still
   * pending. `copy` is -1 for a request the router refused. Called exactly once
   * per `decide` that returned TND_OK. */
  void (*release)(void *ctx, uint64_t req_id, int32_t copy, int64_t charged, uint32_t ok,
                  uint32_t first_byte_seen);
  void (*mark_dead)(void *ctx, int32_t copy, const char *why);
  void (*mark_alive)(void *ctx, int32_t copy);
} tnd_routing_v1;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_ROUTING_H */
