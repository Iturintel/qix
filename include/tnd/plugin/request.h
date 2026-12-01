/* request.h -- the request context every kind sees (frozen at v1).
 *
 * D39 §3.2 and the second security round (D46 §3). The engine creates
 * the context, zeroed, before the first ADMISSION call, and sets `struct_size`
 * and `req_id` in it before that call (admission.h). Each ADMISSION stage may
 * write only its own fields during `admit` (admission.h). The context freezes
 * when the `admit_tokens` chain returns; after that every kind reads it and
 * none writes it.
 *
 * A zero context is today's behaviour: no tenant, no policy, priority 0, no SLO
 * class, no deadline, and a zero cache key, which hashes byte-identically to
 * the engine without plugins (prefix_hash_map.cpp:26).
 *
 * The context stays 96 bytes. Continuation state for failure recovery travels in
 * its own versioned struct, not here.
 */
#ifndef TND_PLUGIN_REQUEST_H
#define TND_PLUGIN_REQUEST_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tnd_request_ctx {
  uint32_t struct_size;     /* engine */
  uint32_t reserved0;       /* zero; the padding before req_id, written out */
  uint64_t req_id;          /* engine */
  uint64_t tenant_id;       /* identity stage; 0 = no tenant */
  uint8_t  cache_key[16];   /* identity stage; seeds block 0 of the prefix hash;
                               zero = none. Bytes 0-7 are BlockHasher's extra_key_lo
                               and bytes 8-15 its extra_key_hi, each little-endian.
                               A non-zero key is hashed behind a domain tag, so a key
                               can never alias a later block's chained digest; a zero
                               key hashes exactly as the engine without plugins */
  uint32_t policy_id;       /* identity stage; 0 = no policy. Stable, signable */
  uint32_t flags;           /* low 16 bits identity stage, high 16 bits engine */
  uint8_t  trace_id[16];    /* identity stage; fleet-wide request id */
  uint32_t policy_version;  /* identity stage */
  uint32_t reserved1;       /* zero; the padding before sched_tag, written out */
  double   sched_tag;       /* the SCHEDULING kind; never an ADMISSION stage */
  int32_t  priority;        /* quota stage; 0 = default. LOWER RUNS FIRST
                               (scheduler_core.h:51, vLLM) */
  uint32_t slo_class;       /* quota stage; 0 = no SLO class */
  uint64_t deadline_ns;     /* quota stage; absolute CLOCK_MONOTONIC; 0 = none.
                               Maps onto X-Request-Deadline-Ms */
} tnd_request_ctx;

/* ---- flags: the low 16 bits belong to the identity stage ----------------- */
#define TND_REQ_IDENTITY_MASK      0x0000FFFFu
#define TND_REQ_HAS_TOKEN_POLICY   0x00000001u /* a TOKEN_POLICY provider masks this request */
#define TND_REQ_AUDIT              0x00000002u /* write security events for this request */
#define TND_REQ_NO_RETAIN          0x00000004u /* never register its blocks in the prefix map */
#define TND_REQ_TRUSTED_ROUTER     0x00000008u /* reserved: the caller is a router trusted to
                                                  resume another request's work. Never set
                                                  without an identity provider */

/* ---- flags: the high 16 bits belong to the engine ------------------------- */
/* The engine sets these from the request body or headers before the chain runs,
 * and no stage changes them. An engine bit only asks for behaviour any caller may
 * ask for; it never grants a privilege. A provider that forbids such a request
 * returns a reject verdict; it does not clear the bit. */
#define TND_REQ_ENGINE_MASK        0xFFFF0000u
#define TND_REQ_DETERMINISTIC      0x00010000u /* batch-invariant mode (C-3) */

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_REQUEST_H */
