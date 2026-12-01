/* events.h -- TND_KIND_EVENTS (frozen at v1).
 *
 * D39 §3.3 "EVENTS", D45 §2 item 7 and §6.2, the second security round
 * and D46 §3 "Must change before the freeze".
 *
 * Records are fixed 96-byte tnd_event. The top 8 bits of `kind` are the class.
 *
 * ---- Classes, queues and threads ------------------------------------------
 * Each class uses exactly one queue, and each queue has a fixed set of threads
 * that may write to it. TND_EV_CLASS_QUEUE(class) names the queue.
 *
 *   class       queue    who writes it                              never
 *   OPERATIONS  lossy    the driver thread                          --
 *   SECURITY    no-loss  HTTP and admin threads                     the driver thread
 *   ADMIN       no-loss  HTTP and admin threads                     the driver thread
 *   USAGE       no-loss  the HTTP side, after ADMISSION.release     the driver thread
 *   FAULT       no-loss  the supervisor or a watchdog thread        the driver thread
 *   KV          its own lossy ring (reserved, v1.1)                 --
 *
 * The driver thread writes OPERATIONS events and nothing else. It never writes
 * to the no-loss queue, directly or through a ring, a spill or any other buffer
 * of its own.
 *
 * The lossy ring (the v1 builtin, R-13) is single-producer. Its bound per step
 * is admitted + 2 x scheduled + preempted + requests finished without being
 * placed (cancelled, expired). Its size is that bound, at the running row cap
 * and the per-step admission cap, times the drain period the host uses (below).
 * Both come from the running config, not a constant. A full ring drops the
 * event and counts it per class. The ring never grows.
 *
 * The drain period. `drain_period_steps` is the provider's own number: how many
 * steps pass between two of its pumps. It multiplies two engine allocations
 * (the lossy ring and the USAGE share), so the host never uses it unchecked.
 * tnd_events_drain_period_used() is the rule, and every host calls it:
 *
 *   - 0 has no meaning. The host refuses the provider when it loads it, and
 *     sizes no queue from it.
 *   - The largest period the host uses is the number of steps that admit one
 *     full waiting queue: ceil(waiting-queue cap / per-step admission cap), and
 *     at least 1. Both are values of the running config. A provider that asks
 *     for more is not refused, because it cannot know the node's cap before it
 *     loads. The host sizes with the cap and logs both numbers once at start.
 *     Such a provider pumps less often than the queues are sized for, so it
 *     sees what a full queue does: counted OPERATIONS drops, and 503 at
 *     admission for USAGE.
 *
 * So no allocation behind an EVENTS queue depends on a value the plugin
 * chooses without a bound from the running config. The cap is derived, not
 * measured: whether a real provider needs a longer period is UNMEASURED.
 *
 * The no-loss queue is bounded and never grows. Its capacity is the sum of four
 * shares. Each comes from a value the running engine already has, never from a
 * constant. A class counts only against its own share, so a full share of one
 * class takes no room from another:
 *
 *   SECURITY  one record per HTTP and admin thread of the running server.
 *             This bounds the refusals in progress, not the records that wait
 *             for the next pump: a record stays in the share until `drain`
 *             delivers it, and one thread can refuse many requests between two
 *             pumps. So a flood of rejected requests fills this share. It
 *             fills no other.
 *   ADMIN     one record per HTTP and admin thread of the running server, in a
 *             share of its own. Only admin actions fill it.
 *   USAGE     (the row cap + the waiting-queue cap) + the per-step admission
 *             cap x the drain period the host uses. The first term is the
 *             requests that can be in the engine. The second is the requests
 *             that can be admitted into a step, and so finish, between two
 *             pumps. The waiting-queue cap is the bound the server answers
 *             `queue_full` at.
 *   FAULT     2 x (ranks + GPUs of the running layout): each can be reported
 *             once by the supervisor and once by a watchdog before the provider
 *             pumps.
 *
 * A share is allocated only when a provider subscribes to its class. The engine
 * logs the four shares and the values they came from once at start. The
 * formulas are derived, not measured. Three things are UNMEASURED: whether a
 * provider that pumps on time ever fills a share, how fast a reject flood fills
 * the SECURITY share, and how often request churn (below) fills the USAGE share.
 *
 * When a share is full the provider's `no_loss_overflow` decides, for three of
 * the four classes. No writer of this queue is the driver thread.
 * TND_EV_OVERFLOW_BLOCK blocks the writer of a SECURITY, ADMIN or USAGE record
 * until a pump frees room; for USAGE the writer is the HTTP thread at admission
 * (below). Under this setting a flood of rejected requests parks every HTTP
 * thread on the SECURITY share until the provider pumps: a provider that sets
 * it has chosen to stop serving before it loses a security record.
 * TND_EV_OVERFLOW_FAIL_CLOSED never blocks, and what it does depends on the
 * class, because only some classes have an action left to fail:
 *
 *   class     what a full share does under TND_EV_OVERFLOW_FAIL_CLOSED
 *   ADMIN     The engine writes the record before the action takes effect. The
 *             record is refused, the action is not performed, and the HTTP call
 *             answers 503. The refused record counts as lost.
 *   SECURITY  The action is already a refusal (TND_EV_SEC_ADMIT_REJECT), so the
 *             request stays refused. The refused record counts as lost.
 *   USAGE     Admission is the action that fails. The engine takes one place in
 *             the USAGE share for the request at admission, on the HTTP thread,
 *             together with its usage slot. With no place left the request is
 *             refused with 503 and Retry-After, before any stage's `admit`
 *             runs, so no `release` is owed. No usage record is ever refused
 *             when it is written: its place is already held.
 *
 * FAULT never blocks and has no action to fail: the failure has already
 * happened. A full FAULT share refuses the record under BOTH overflow settings.
 * The refused record counts as lost, and the engine goes on. The reason is the
 * hand-off rule below: the watchdog is the only thread that empties the
 * driver's fault hand-off, and the supervisor is the thread that restarts a
 * rank. If either waited on a provider that has stopped pumping, the hand-off
 * would fill and the engine would stop taking new work with no time limit.
 *
 * "Counts as lost" always means the two things `seq` below says: the record
 * takes a `seq` of its class, and `dropped_by_class` of its class goes up by one.
 *
 * Usage. Billing does not start on the driver thread. At admission, on the HTTP
 * thread, the engine reserves two things for the request: one usage slot
 * (admission.h), and, when a provider subscribes to USAGE, one place in the
 * USAGE share of the no-loss queue. Every request that took a place ends in
 * exactly one of two ways, and the host allows no third:
 *
 *   (a) It never enters the engine's waiting queue. It gives the place back at
 *       once and writes no usage record. The cases: a stage rejected or shed
 *       it; its body did not parse; the client left before the stages
 *       finished; the engine refused it with `queue_full`.
 *   (b) It entered the waiting queue. It writes exactly one
 *       TND_EV_USAGE_RECORD into its place, however it ends: finished,
 *       cancelled or expired while waiting (it was never placed in a step, and
 *       its record carries zero tokens and its finish reason), aborted, or
 *       failed by the engine. A client that has gone does not change this: the
 *       HTTP side still writes the record.
 *
 * For (b) the driver fills the usage slot when the request ends. The HTTP side
 * calls ADMISSION.release from that slot and then copies the same tnd_usage
 * into the request's place; the copy cannot fail and cannot block. The place is
 * free again when `drain` has delivered the record. So in v1.0
 * `dropped_by_class` of USAGE stays 0 under both overflow settings, the driver
 * thread is not involved, and ADMISSION.release stays the billing call of
 * record.
 *
 * Churn. A place is held from admission until `drain` delivers the record, so
 * the share also holds the records of requests that have ended and wait for a
 * pump. The share's second term counts those as requests admitted into a step.
 * A request that is cancelled or expires while waiting ends without using a
 * step, and no value of the running config bounds how many do so between two
 * pumps. When requests end faster than the second term allows, the share fills
 * although rows and the waiting queue have room. New requests then get 503 with
 * Retry-After (or wait, under TND_EV_OVERFLOW_BLOCK) until the next pump frees
 * the delivered places. This is the intended answer: a subscribed USAGE class
 * holds admission to what its provider drains. Rule (a) and (b) together mean
 * a place is never held past the pump that delivers its record, so the 503 is
 * never permanent while the provider pumps.
 *
 * Faults. A fault event (a rank or GPU failure) is written by the supervisor or
 * by a watchdog thread, off the driver thread. When the driver thread is the
 * one that sees the failure (a forward that failed, a convoy that failed), it
 * records the fact in state the watchdog reads, and the watchdog writes the
 * event. FAULT is a class of its own, not a code of OPERATIONS: OPERATIONS uses
 * the lossy ring, and a class that used two queues would have two `seq` orders.
 *
 * A driver-side hand-off. v1 defines one driver-side queue, the lossy ring. A
 * host that gives the driver thread any other buffer toward the EVENTS queues
 * (for example the fault hand-off above) must hold four rules. Its capacity is
 * derived from the running config (a fault hand-off: one pending slot per rank
 * or GPU of the running layout) and is logged at start. It is allocated once
 * and never grows. When it is full it fails closed: the driver neither blocks,
 * nor allocates, nor overwrites; the engine stops taking new work until the
 * watchdog has emptied it, and the record that did not fit is lost. And a lost
 * record is counted where the watchdog can see it: each slot carries a `lost`
 * counter that only the driver thread writes, one plain store per record that
 * did not fit. The driver never touches the class's `seq` or
 * `dropped_by_class`: those belong to the writers of the class's queue.
 *
 * With no provider loaded, or no provider subscribed to a class, no event of
 * that class is written at all, no queue, share or hand-off for it is
 * allocated, no place is taken at admission, and the driver thread does no
 * event work.
 *
 * ---- seq -------------------------------------------------------------------
 * `seq` counts per class. Because a class uses one queue, one writer order
 * exists per class, and `seq` follows it: each record's `seq` is one more than
 * the last `seq` its class used. Only the class's queue hands out `seq`
 * numbers, under the queue's own order, to the threads the table above allows.
 * A `seq` is used, and `dropped_by_class` of the class goes up by one, for
 * every record of the class that is not delivered:
 *
 *   - a record the lossy ring dropped (OPERATIONS);
 *   - a record a full share refused: SECURITY and ADMIN under
 *     TND_EV_OVERFLOW_FAIL_CLOSED, FAULT under both overflow settings;
 *   - a failure the driver could not put in a full fault hand-off. No record
 *     was written for it, so the watchdog accounts for it: before each FAULT
 *     record it writes, and at least once per pass, it reads every slot's
 *     `lost` counter, and for each count it has not yet seen it uses one FAULT
 *     `seq` without a record and adds one to `dropped_by_class` of FAULT.
 *
 * So within a class a gap in `seq` always means a lost record, the size of the
 * gap is the number lost, and no gap means none was lost. `drain` delivers the
 * records of one class in `seq` order. It promises no order between classes.
 *
 * ---- Delivery --------------------------------------------------------------
 * The provider's own thread calls tnd_host_api.events_pump, and the engine
 * calls `drain` from inside that call, on that thread. `drain` gets the
 * records as an array with an element stride. The stride is sizeof(tnd_event) of
 * the host's build, 96 in v1.0; a later version may append fields to tnd_event,
 * which makes the stride larger. A provider MUST step through the array by the
 * stride (tnd_event_at), never by its own sizeof(tnd_event), and may read only
 * the fields that fit in the stride.
 */
#ifndef TND_PLUGIN_EVENTS_H
#define TND_PLUGIN_EVENTS_H

#include <stddef.h>
#include <stdint.h>

#include "tnd/plugin/tnd_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Classes: the top 8 bits of tnd_event.kind ---------------------------- */
#define TND_EV_CLASS_SHIFT      24u
#define TND_EV_CLASS(kind)      ((uint32_t)(kind) >> TND_EV_CLASS_SHIFT)
#define TND_EV_MAKE(cls, code)  ((((uint32_t)(cls)) << TND_EV_CLASS_SHIFT) | ((uint32_t)(code) & 0x00FFFFFFu))

#define TND_EV_SECURITY   1u /* no-loss queue; HTTP and admin threads */
#define TND_EV_ADMIN      2u /* no-loss queue; HTTP and admin threads */
#define TND_EV_OPERATIONS 3u /* lossy ring; the driver thread */
#define TND_EV_USAGE      4u /* no-loss queue; the HTTP side; payload is a tnd_usage */
#define TND_EV_KV         5u /* reserved: plain KV events (v1.1), their own lossy ring */
#define TND_EV_FAULT      6u /* no-loss queue; the supervisor or a watchdog thread */
#define TND_EV_N_CLASSES  7u /* class ids are 1..6; index 0 is unused */

/* Subscription mask bit of a class. */
#define TND_EV_SUBSCRIBE(cls) (1u << (cls))

/* ---- The one queue of each class -------------------------------------------- */
#define TND_EV_QUEUE_NONE    0u /* not a class of v1.0 (0, a reserved id, or an unknown id) */
#define TND_EV_QUEUE_LOSSY   1u /* the driver thread's single-producer ring */
#define TND_EV_QUEUE_NO_LOSS 2u /* the bounded queue; never written by the driver thread */
#define TND_EV_CLASS_QUEUE(cls)                                                        \
  ((cls) == TND_EV_OPERATIONS                                                          \
       ? TND_EV_QUEUE_LOSSY                                                            \
       : ((cls) == TND_EV_SECURITY || (cls) == TND_EV_ADMIN || (cls) == TND_EV_USAGE || \
          (cls) == TND_EV_FAULT)                                                       \
             ? TND_EV_QUEUE_NO_LOSS                                                    \
             : TND_EV_QUEUE_NONE)
/* The driver thread may write a class only when this is 1. */
#define TND_EV_CLASS_ON_DRIVER_THREAD(cls) (TND_EV_CLASS_QUEUE(cls) == TND_EV_QUEUE_LOSSY)

/* ---- Operations events (D45 §2 item 7): lossy ring, driver thread ----------- */
#define TND_EV_OP_START       TND_EV_MAKE(TND_EV_OPERATIONS, 1u) /* first placed in a step, not queued */
#define TND_EV_OP_FIRST_TOKEN TND_EV_MAKE(TND_EV_OPERATIONS, 2u)
#define TND_EV_OP_FINISH      TND_EV_MAKE(TND_EV_OPERATIONS, 3u)
#define TND_EV_OP_PREEMPT     TND_EV_MAKE(TND_EV_OPERATIONS, 4u)
/* Operations code 5 was the fault event until 2026-11-26. It is retired and
 * never reused: a fault is TND_EV_FAULT_REPORT, in its own class. */

/* ---- Usage events: no-loss queue, written on the HTTP side ------------------ */
#define TND_EV_USAGE_RECORD   TND_EV_MAKE(TND_EV_USAGE, 1u) /* payload: tnd_usage */

/* ---- Fault events: no-loss queue, the supervisor or a watchdog thread ------- */
/* A rank or GPU failure. `req_id` is 0. The payload is zero in this header set:
 * the 56-byte fault record of D39 §3.3 has no struct here yet. */
#define TND_EV_FAULT_REPORT   TND_EV_MAKE(TND_EV_FAULT, 1u)

/* ---- Security and admin events: no-loss queue, HTTP and admin threads ------- */
#define TND_EV_SEC_ADMIT_REJECT  TND_EV_MAKE(TND_EV_SECURITY, 1u) /* an admission stage rejected */
#define TND_EV_ADMIN_CACHE_RESET TND_EV_MAKE(TND_EV_ADMIN, 1u)    /* /tnd/reset_prefix_cache ran */
#define TND_EV_ADMIN_MODEL_OPEN  TND_EV_MAKE(TND_EV_ADMIN, 2u)    /* a MODEL_SOURCE opened a model */

#define TND_EV_PAYLOAD_BYTES 56u

/* One event, 96 bytes in v1.0. It crosses the ABI as an array element, so it
 * has no struct_size: `drain` carries the element stride. */
typedef struct tnd_event {
  uint32_t kind;     /* class << 24 | code */
  uint32_t reserved; /* zero */
  uint64_t seq;      /* per class, +1 per record in the order its one queue took them; a lost one uses a number */
  uint64_t req_id;   /* 0 when the event has no request */
  uint64_t tenant_id;
  uint64_t ts_ns;    /* CLOCK_MONOTONIC */
  uint8_t  payload[TND_EV_PAYLOAD_BYTES];
} tnd_event;

/* Record `i` of a `drain` batch, for i in 0..n-1, found by the host's stride. */
static inline const tnd_event *tnd_event_at(const tnd_event *events, uint32_t stride, size_t i) {
  return (const tnd_event *)(const void *)((const char *)events + i * (size_t)stride);
}

#define TND_EV_OVERFLOW_BLOCK       1u /* a full SECURITY, ADMIN or USAGE share blocks its writer. Never the
                                          driver thread, and never a FAULT writer: a full FAULT share
                                          loses the record and counts it under both settings */
#define TND_EV_OVERFLOW_FAIL_CLOSED 2u /* a full share never blocks. ADMIN: the action is not performed.
                                          USAGE: admission refuses the request. SECURITY, FAULT: the
                                          record is lost and counted. See "The no-loss queue" above */

/* The drain period the host sizes the lossy ring and the USAGE share with
 * ("The drain period" above). `asked` is the provider's `drain_period_steps`.
 * `waiting_queue_cap` and `admit_cap_per_step` are the running config's values.
 * Returns 0 when `asked` is 0: the host refuses the provider. Otherwise returns
 * `asked`, capped at the steps that admit one full waiting queue (at least 1). */
static inline uint32_t tnd_events_drain_period_used(uint32_t asked, uint32_t waiting_queue_cap,
                                                    uint32_t admit_cap_per_step) {
  uint32_t most = 1u;
  if (asked == 0u) return 0u;
  if (admit_cap_per_step != 0u && waiting_queue_cap > admit_cap_per_step)
    most = waiting_queue_cap / admit_cap_per_step + (waiting_queue_cap % admit_cap_per_step != 0u ? 1u : 0u);
  return asked < most ? asked : most;
}

typedef struct tnd_events_v1 {
  uint32_t struct_size;
  uint32_t subscribe_mask;   /* TND_EV_SUBSCRIBE(class) bits; 0 = nothing is written */
  uint32_t no_loss_overflow; /* TND_EV_OVERFLOW_* */
  uint32_t drain_period_steps; /* steps between two pumps, >= 1; 0 is refused at load. The host sizes with
                                  tnd_events_drain_period_used(), which caps it from the running config */
  /* Called from inside tnd_host_api.events_pump, on the provider's thread.
   * `ev` holds `n` records, `stride` bytes apart: the host sets `stride` to
   * sizeof(tnd_event) of ITS build. Read record i with tnd_event_at(ev, stride, i),
   * never ev[i]. `dropped_by_class[c]` is the running count of lost records of
   * class c, for c in 0..n_classes-1: dropped from the lossy ring, refused by a
   * full share (FAULT under both overflow settings), or lost in a full fault
   * hand-off. Each one also used a `seq` of its class. `n_classes` is
   * TND_EV_N_CLASSES of the host's build, 7 in v1.0; a provider reads only the
   * indices below it. The events are valid only during the call. */
  void (*drain)(void *ctx, const tnd_event *ev, size_t n, uint32_t stride,
                const uint64_t *dropped_by_class, size_t n_classes);
} tnd_events_v1;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_EVENTS_H */
