/* plugin_host.h -- the engine side of the plugin ABI.
 *
 * The host reads one plugin config file, loads the plugins it names, checks each
 * against the ABI, and keeps one provider table per process: for each of the 16
 * kinds, either a plugin's provider or the engine's builtin. A builtin is a table
 * row with no call table: tnd_ph_provider() returns NULL for it and the engine
 * runs today's code.
 *
 * With no config (no --plugin-config, TND_PLUGIN_CONFIG unset) the host opens no
 * file and calls no dlopen; every kind is builtin.
 *
 * This is an internal API with C linkage and fixed-width types, so the Python
 * side reaches it through ctypes on libtnd_paged_core.so and the executables
 * compile the same objects in. It is not part of the plugin ABI.
 */
#ifndef TND_PLUGIN_HOST_PLUGIN_HOST_H
#define TND_PLUGIN_HOST_PLUGIN_HOST_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TND_PH_API __attribute__((visibility("default")))

/* The process the host runs in. Each role resolves only the kinds it runs. */
#define TND_PH_ROLE_LAUNCHER 1u /* tnd-serve: MODEL_SOURCE */
#define TND_PH_ROLE_ROUTER   2u /* tnd-node-router: ROUTING, ADMISSION identity stage */
#define TND_PH_ROLE_RANK     3u /* python -m tnd.serve: every kind except ROUTING */
#define TND_PH_ROLE_TEST     4u /* every kind */

/* Return codes of tnd_ph_load and tnd_ph_model_open. */
#define TND_PH_OK      0 /* loaded; or, for model_open, the builtin reads the model */
#define TND_PH_OPENED  1 /* model_open: a provider opened the model; `root` is set */
#define TND_PH_FATAL   2 /* start-up must stop; `why` says why */

/* Counters, for the step gate and the tests. TND_PH_COUNT_PROVIDER_CALLS is the sum
 * over the 16 kinds of the calls counted by tnd_ph_count_call. */
#define TND_PH_COUNT_DLOPENS        0u
#define TND_PH_COUNT_CONFIG_READS   1u
#define TND_PH_COUNT_PROVIDER_CALLS 2u

/* Load the plugins for `role`. `config_path` is the --plugin-config value, or
 * NULL to use TND_PLUGIN_CONFIG; with neither, nothing is read. Call once per
 * process, before the first model read. Returns TND_PH_OK or TND_PH_FATAL. A
 * refused plugin that configures no MODEL_SOURCE is not fatal: its kinds keep
 * the builtin and the table row says why.
 *
 * The config file gets the owner and mode rule of the plugin libraries before it
 * is read: its real path and each real parent directory must be owned
 * by root or by the server's user, with no group or world write. A failure is
 * TND_PH_FATAL. */
TND_PH_API int tnd_ph_load(uint32_t role, const char *config_path, char *why, size_t why_len);

/* The config path tnd_ph_load would use: `flag` when non-empty, else
 * TND_PLUGIN_CONFIG, else NULL. */
TND_PH_API const char *tnd_ph_config_path(const char *flag);

/* The provider table as text: a header line, then one line per kind, each ending
 * in '\n'. Writes at most cap-1 bytes and a NUL; returns the length the full
 * text needs. */
TND_PH_API size_t tnd_ph_table(char *buf, size_t cap);

/* The selected provider's call table for `kind`, and its plugin ctx in *ctx; NULL
 * when the builtin runs. Never called on a per-step path: a caller reads it once
 * at start and keeps the pointer. This read is not a provider call and counts
 * nothing; the caller counts each call it makes through the pointer with
 * tnd_ph_count_call. */
TND_PH_API const void *tnd_ph_provider(uint32_t kind, void **ctx);

/* The ADMISSION provider that fills `stage` (TND_ADMIT_STAGE_*), and its plugin
 * ctx in *ctx; NULL when the builtin admits for that stage. One provider per
 * stage (admission.h): each provider's `stage` field names its slot, and the
 * load refuses two providers for one stage unless "prefer" names one. Read once
 * at start, like tnd_ph_provider. */
TND_PH_API const void *tnd_ph_admission(uint32_t stage, void **ctx);

/* Open the model through the configured MODEL_SOURCE provider. TND_PH_OK: none is
 * configured, the builtin reads `uri` as today. TND_PH_OPENED: `root` holds the
 * local directory every later read must use, as a canonical path (realpath of what
 * the provider returned). TND_PH_FATAL: the provider refused or failed, or its
 * root does not exist, is not a directory, or does not fit `root_cap` once
 * canonical; start-up stops. With an EVENTS provider subscribed to the
 * admin class, a successful open posts TND_EV_ADMIN_MODEL_OPEN; when that record
 * is refused (tnd_ph_event_post returns 0 for it) the model is closed and the call
 * returns TND_PH_FATAL. */
TND_PH_API int tnd_ph_model_open(const char *uri, const char *revision, char *root,
                                 size_t root_cap, char *why, size_t why_len);

/* Write a SECURITY, ADMIN or FAULT event (events.h) to its share of the no-loss
 * queue, from any thread but the driver thread. Returns 1 when written or when no
 * provider subscribed to its class (nothing is written then). Returns 0 when the
 * record is refused: its share is full and the provider asked to fail closed, the
 * share is 0, or the class is FAULT (a FAULT writer never waits). The caller then
 * fails the action the event records, when one is left to fail. A refused record
 * takes its `seq` and adds one to its class's drop count, so the provider sees the
 * loss. A record of OPERATIONS or USAGE is not written here and returns 0. */
TND_PH_API int tnd_ph_event_post(uint32_t kind, uint64_t req_id, uint64_t tenant_id,
                                 const void *payload, size_t n);

/* Size every EVENTS queue from the running config, once, at server start, and log
 * the sizes in one stderr line (csrc/plugin_host/events.h, EventBus::size, has the
 * formulas). With no EVENTS provider it returns at its first branch and prints
 * nothing. `fault_sources` is the ranks plus the GPUs a supervisor or watchdog of
 * this process reports on; 0 gives a FAULT share of 0, which refuses every FAULT
 * record. */
TND_PH_API void tnd_ph_events_size(uint32_t http_threads, uint32_t row_cap,
                                   uint32_t waiting_queue_cap, uint32_t admit_cap_per_step,
                                   uint32_t fault_sources);

/* 1 when a provider subscribed to event class `cls`, else 0. */
TND_PH_API int tnd_ph_events_on(uint32_t cls);

/* The USAGE place of one request (events.h, "Usage"). Reserve it on the HTTP
 * thread at admission, before any stage's `admit`. Returns 0 when no provider
 * subscribed to USAGE (nothing is taken or owed), 1 when the request now holds a
 * place, -1 when the share is full and the provider fails closed: answer 503. A
 * request that holds a place ends with exactly one of the two calls below:
 * give_back when it never entered the waiting queue, write when it did. Neither
 * can fail or wait, and neither runs on the driver thread. */
TND_PH_API int tnd_ph_usage_reserve(void);
TND_PH_API void tnd_ph_usage_give_back(void);
struct tnd_usage; /* include/tnd/plugin/admission.h */
TND_PH_API void tnd_ph_usage_write(uint64_t req_id, uint64_t tenant_id,
                                   const struct tnd_usage *usage);

/* Events written to any queue since load, dropped ones included. 0 with no
 * subscriber: the EVENTS conformance check. */
TND_PH_API uint64_t tnd_ph_events_written(void);

TND_PH_API uint64_t tnd_ph_counter(uint32_t which);

/* Count one call into the provider of `kind`. THE RULE: every place in
 * the engine that calls a function of a provider's call table calls this first,
 * once per provider call, with that provider's kind. The step gate reads the sum
 * (`provider_calls=N` must be 0 with no plugin configured), so a call site that
 * skips this makes a provider call the gate cannot see.
 *
 * Cost: one relaxed atomic add on a counter of the kind's own, no lock, no branch
 * on the table. A call site reaches it only on the branch where its kept provider
 * pointer is not NULL, so an engine with no provider of that kind never runs it:
 * the cost on the driver step path with no provider configured is zero.
 * A `kind` outside the 16 kinds counts nothing. */
TND_PH_API void tnd_ph_count_call(uint32_t kind);

/* The calls counted for one kind; 0 for a `kind` outside the 16 kinds. */
TND_PH_API uint64_t tnd_ph_calls(uint32_t kind);

/* An id unique to this copy of the host in the process; two copies (a second
 * registry) give two ids. */
TND_PH_API uint64_t tnd_ph_instance_id(void);

/* Tests only: shut every plugin down, dlclose it, and forget the table. */
TND_PH_API void tnd_ph_reset_for_test(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_HOST_PLUGIN_HOST_H */
