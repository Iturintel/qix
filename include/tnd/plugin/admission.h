/* admission.h -- TND_KIND_ADMISSION (frozen at v1).
 *
 * D39 §3.3 and D45 §2a, with the second security round and R-22's model name.
 *
 * Three fixed stages, in this order, one provider each: identity (security),
 * quota (tenant), capacity (SLO and model state). A plugin may load one provider
 * per stage; its table's `stage` field names the stage it serves. The order is
 * the ABI's, not the load order. Identity runs first, so a client that fails
 * authentication never learns quota or capacity state.
 *
 * Two calls per request, both on an HTTP worker thread, never on the driver
 * thread:
 *   - `admit`, before tokenization, on the request line and headers. It may
 *     write only its stage's fields of the context (request.h). On inference
 *     routes the identity stage is called twice: first before the body is
 *     parsed, with `tnd_http_req.model` NULL, so an unauthenticated client never
 *     reaches the parser; then again once the body is parsed, with the model
 *     name, for the per-tenant allowed-model check (R-22). A provider that does
 *     not check models returns ADMIT on the second call. Only the second call's
 *     context writes count.
 *   - `admit_tokens`, after tokenization, with the prompt size. The context is
 *     const; the call returns a verdict only.
 * The identity stage runs on every route, the admin and metrics routes included
 * (`tnd_http_req.route_class`); quota and capacity run on inference routes only.
 *
 * What the host sets before the first `admit` call for a request:
 *   - `rctx->struct_size` is sizeof(tnd_request_ctx) of the host's build, so a
 *     provider knows which fields of the context it may write.
 *   - `rctx->req_id` is the id the request keeps for its whole life in this
 *     host process. Every later call this process makes for the request carries
 *     the same id: both identity calls, the other stages' `admit`,
 *     `admit_tokens`, `release` and the request's events (events.h). A provider
 *     can therefore key its per-request state by `req_id` in `admit` and drop it
 *     in `release`.
 *     The id of a request on an inference route is never 0. 0 means "no
 *     request": an event with no request (events.h) and the routes that get no
 *     `release` carry it.
 *     A provider reads `rctx->struct_size` and `rctx->req_id` and does not
 *     write them. The host keeps its own copy of both and puts them back after
 *     every `admit` call, so a value a provider writes there is discarded.
 *     The id belongs to one host process. A router in front of several engine
 *     copies is its own process and gives the request its own id for the ROUTING
 *     calls (routing.h). That id and the id a copy's ADMISSION stages see are
 *     two numbers, and nothing makes them equal. A provider must not join
 *     ROUTING state to ADMISSION state by `req_id`.
 *   - Every other field is zero.
 *
 * Verdicts: the larger value is the more restrictive, and across the stages the
 * most restrictive wins. REJECT or SHED stops the chain at once.
 *
 * `release(req_id, usage)` goes to every stage that returned a verdict other
 * than REJECT for the request, in reverse stage order (capacity, quota,
 * identity), exactly once, also after an abort or an engine error. Its `req_id`
 * is the one `admit` saw in `rctx->req_id`. A stage that rejected, or never ran,
 * gets no release. A request the host refuses before it has an id (before the
 * first `admit`) gets no `release` call.
 * The identity stage is called twice on an inference route, and its last call
 * decides. If the second call returns REJECT, the stage gets no `release`, even
 * though its first call admitted: the provider drops whatever it kept for the
 * request before it returns REJECT. If the request ends between the two calls
 * (a body that does not parse, a client that leaves), the first call is the
 * last one, so a stage that admitted there gets `release`. The stage never gets
 * two `release` calls for one request.
 * A stage whose call returned a status other than TND_OK counts as having
 * rejected and gets no `release`.
 * Only inference routes get `release`: the admin, metrics, models and health
 * routes carry req_id 0 and end with the identity verdict.
 *
 * A call that returns a status other than TND_OK is answered as REJECT with
 * HTTP 500 and one log line: a broken admission provider fails closed.
 *
 * The builtin of every stage admits every request and leaves the context zero.
 * The engine adds its own capacity verdict with no provider: the queue cap
 * (503 with Retry-After, its limit derived from the KV pool) and a model that
 * is asleep or loading.
 */
#ifndef TND_PLUGIN_ADMISSION_H
#define TND_PLUGIN_ADMISSION_H

#include <stddef.h>
#include <stdint.h>

#include "tnd/plugin/request.h"
#include "tnd/plugin/tnd_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Stages ---------------------------------------------------------------- */
#define TND_ADMIT_STAGE_IDENTITY 1u
#define TND_ADMIT_STAGE_QUOTA    2u
#define TND_ADMIT_STAGE_CAPACITY 3u

/* ---- Verdicts: a larger value is more restrictive --------------------------- */
#define TND_ADMIT_ADMIT   0u
#define TND_ADMIT_DEGRADE 1u /* run it cheaper or later; see degrade_mask */
#define TND_ADMIT_HOLD    2u /* reserved in v1: park until hold_until_ns. A v1.0
                                engine has no hold path and answers it as the
                                queue-cap refusal: 503 with Retry-After derived
                                from hold_until_ns */
#define TND_ADMIT_QUEUE   3u /* not now: 503 with Retry-After (the open queue cap) */
#define TND_ADMIT_SHED    4u /* dropped for load; a paid shed may answer 429 */
#define TND_ADMIT_REJECT  5u /* refused */

/* ---- Route classes (the route table of http_server.cpp, R-16) --------------- */
#define TND_ROUTE_INFERENCE 1u /* /v1/chat/completions, /v1/completions */
#define TND_ROUTE_MODELS    2u /* /v1/models */
#define TND_ROUTE_ADMIN     3u /* /tnd/window_stats, /tnd/reset_prefix_cache, /sleep, /wake_up, /is_sleeping */
#define TND_ROUTE_METRICS   4u /* /metrics */
#define TND_ROUTE_HEALTH    5u /* /health and readiness */

#define TND_HTTP_GET  1u
#define TND_HTTP_POST 2u

/* One request header, as received. Not NUL-terminated. 24 bytes in v1.0.
 * It crosses the ABI as an array element, so it has no struct_size: the array's
 * element stride is tnd_http_req.header_stride. A later version may append
 * fields, which makes the stride larger. */
typedef struct tnd_http_header {
  const char *name;
  const char *value;
  uint32_t name_len;
  uint32_t value_len;
} tnd_http_header;

/* What `admit` sees: the request line, the headers, the peer and the model the
 * request names. Every pointer is valid only during the call. */
typedef struct tnd_http_req {
  uint32_t struct_size;
  uint32_t method;       /* TND_HTTP_* */
  uint32_t route_class;  /* TND_ROUTE_* */
  uint32_t n_headers;
  const char *path;      /* not NUL-terminated */
  const tnd_http_header *headers; /* n_headers elements, header_stride bytes apart.
                            Read them with tnd_http_header_at, never headers[i] */
  const char *peer_addr; /* "ip:port", not NUL-terminated */
  const char *model;     /* the request's "model" field (R-22); NULL on a route
                            without one. Not NUL-terminated */
  uint32_t path_len;
  uint32_t peer_addr_len;
  uint32_t model_len;
  uint32_t header_stride; /* bytes from one element of `headers` to the next: the
                            host sets sizeof(tnd_http_header) of ITS build. A
                            provider MUST step through `headers` by this stride,
                            never by its own sizeof(tnd_http_header), and may read
                            only the header fields that fit in the stride */
} tnd_http_req;

/* Header `i` of the request, for i in 0..n_headers-1, found by the host's stride. */
static inline const tnd_http_header *tnd_http_header_at(const tnd_http_req *req, uint32_t i) {
  return (const tnd_http_header *)(const void *)((const char *)req->headers +
                                                 (size_t)i * req->header_stride);
}

/* What `admit_tokens` sees (32 bytes). */
typedef struct tnd_admit_info {
  uint32_t struct_size;
  uint32_t n_prompt_tokens;
  uint32_t max_tokens;          /* lets the capacity stage reserve KV for the whole request */
  uint32_t reserved;
  uint8_t  first_block_key[16]; /* the tenant-seeded block-0 hash: BlockHasher's
                                   value for block 0 with ctx.cache_key folded in,
                                   the key the prefix map uses. NEVER the raw
                                   first_block_key() of window_stats.cpp:13.
                                   Zero for a prompt shorter than one block */
} tnd_admit_info;

/* degrade_mask bits: which degrade fields the engine applies. */
#define TND_DEGRADE_MAX_TOKENS 0x1u /* lower max_tokens to max_tokens_cap */
#define TND_DEGRADE_PRIORITY   0x2u /* move priority later (a larger value) */
#define TND_DEGRADE_SLO_CLASS  0x4u /* lower the SLO class */

#define TND_ADMIT_REASON_BYTES  128u
#define TND_ADMIT_HEADER_BYTES  512u

/* A stage's answer. The engine zeroes it and sets struct_size before each call. */
typedef struct tnd_admit_verdict {
  uint32_t struct_size;
  uint32_t verdict;          /* TND_ADMIT_* */
  uint32_t http_status;      /* 0 = the engine's default for the verdict
                                (REJECT 403, SHED 503, QUEUE 503, HOLD 503) */
  uint32_t degrade_mask;     /* TND_DEGRADE_* */
  uint32_t max_tokens_cap;   /* with TND_DEGRADE_MAX_TOKENS */
  int32_t  degrade_priority; /* with TND_DEGRADE_PRIORITY; only a larger value applies */
  uint32_t degrade_slo_class;/* with TND_DEGRADE_SLO_CLASS; only a lower class applies */
  uint32_t headers_len;      /* bytes used in headers[] */
  uint64_t hold_until_ns;    /* with TND_ADMIT_HOLD; absolute CLOCK_MONOTONIC */
  uint64_t retry_after_ms;   /* QUEUE, SHED, HOLD: the Retry-After value; 0 = the engine's */
  char reason[TND_ADMIT_REASON_BYTES];  /* NUL-terminated, logged and sent in the error body */
  char headers[TND_ADMIT_HEADER_BYTES]; /* extra response headers, "Name: value\r\n"... */
} tnd_admit_verdict;

/* finish_reason of tnd_usage. */
#define TND_FINISH_STOP   1u /* EOS or a stop string */
#define TND_FINISH_LENGTH 2u /* max_tokens */
#define TND_FINISH_ABORT  3u /* the client left or cancelled */
#define TND_FINISH_ERROR  4u /* the engine failed the request */

/* The billing record `release` carries (40 bytes). The engine reserves one usage
 * slot per request at admission, on the HTTP thread. The driver thread fills
 * that slot when the request finishes: a plain store into memory the request
 * already owns, which cannot be full and never waits. The HTTP side reads the
 * slot, calls `release`, and then copies the same record onto the EVENTS no-loss
 * queue as a usage-class event (events.h). The driver thread never writes that
 * event (D39 §3.3, D45 §6.2). */
typedef struct tnd_usage {
  uint32_t struct_size;
  uint32_t finish_reason;        /* TND_FINISH_* */
  uint32_t prompt_tokens;
  uint32_t cached_prompt_tokens;
  uint32_t completion_tokens;
  uint32_t reserved;
  double   kv_block_seconds;     /* zero until designed (D39 §3.3) */
  uint64_t gpu_time_est_ns;      /* an estimate, not a measurement; zero until designed */
} tnd_usage;

typedef struct tnd_admission_v1 {
  uint32_t struct_size;
  uint32_t stage; /* TND_ADMIT_STAGE_*: the one slot this provider fills */
  tnd_status (*admit)(void *ctx, const tnd_http_req *req, tnd_request_ctx *rctx,
                      tnd_admit_verdict *out);
  tnd_status (*admit_tokens)(void *ctx, const tnd_request_ctx *rctx,
                             const tnd_admit_info *info, tnd_admit_verdict *out);
  void (*release)(void *ctx, uint64_t req_id, const tnd_usage *usage);
} tnd_admission_v1;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_ADMISSION_H */
