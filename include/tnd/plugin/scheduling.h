/* scheduling.h -- TND_KIND_SCHEDULING (version 0, D45 §2b, D46 §7 point 3).
 *
 * One call per step on the driver thread, over the step's waiting and running
 * rows as arrays, keyed by flow (tenant_id). It returns the queue order and the
 * preemption victims. A per-request priority callback cannot see all of a
 * tenant's rows at once, which weighted fair share needs.
 *
 * Version 0: the scheduler is still moving (#1012), so these calls may change
 * in a minor release.
 *
 * The builtin runs in the engine with no call across the ABI: FCFS, the open
 * per-session fair admission and stay-set rotation (#1012, #1015), or strict
 * priority from the request field. So with no provider loaded the step makes
 * zero calls. With a provider loaded, exactly one call per step.
 * UNMEASURED: the call's cost at 256 and 1,024 rows.
 */
#ifndef TND_PLUGIN_SCHEDULING_H
#define TND_PLUGIN_SCHEDULING_H

#include <stddef.h>
#include <stdint.h>

#include "tnd/plugin/tnd_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The step's rows, as parallel arrays of n entries. Valid only during the call. */
typedef struct tnd_sched_rows {
  uint32_t struct_size;
  uint32_t n;
  uint32_t n_running;          /* rows [0, n_running) run now; the rest wait */
  uint32_t reserved0;
  const uint64_t *req_id;
  const uint64_t *flow_id;     /* tenant_id; 0 = no tenant */
  const int32_t  *priority;    /* lower runs first */
  const uint32_t *slo_class;
  const uint64_t *deadline_ns; /* 0 = none */
  const int64_t  *arrival_ns;
  const int32_t  *tokens_computed;
  const int32_t  *tokens_owed; /* prompt tokens not yet computed plus output tokens still to come */
} tnd_sched_rows;

/* The provider's answer. The engine sizes both arrays for n entries. */
typedef struct tnd_sched_out {
  uint32_t struct_size;
  uint32_t n_order;  /* entries written to order */
  uint32_t n_victims;
  uint32_t reserved0;
  uint32_t *order;   /* waiting rows, as indices into tnd_sched_rows, first to admit first */
  uint32_t *victims; /* running rows to preempt this step, as indices */
} tnd_sched_out;

typedef struct tnd_scheduling_v0 {
  uint32_t struct_size;
  uint32_t reserved0;
  tnd_status (*step)(void *ctx, const tnd_sched_rows *rows, tnd_sched_out *out);
} tnd_scheduling_v0;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_SCHEDULING_H */
