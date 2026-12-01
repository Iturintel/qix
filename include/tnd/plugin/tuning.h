/* tuning.h -- TND_KIND_TUNING (frozen at v1).
 *
 * The two pure functions behind auto-config: choosing a serving plan for a node
 * and a model at start (csrc/serve_auto resolve_plan), and the window tick that
 * reads a closed window's counters and proposes changes (csrc/server/autotune.h
 * AutoTune::tick). Neither runs per step.
 *
 * Inputs and outputs are JSON strings, so the settings auto-config reads and
 * writes can grow without an ABI change. The keys are the ones the engine logs
 * today (`auto-config: <key> = <value> -- <reason>`); the builtin's output is
 * the schema's reference.
 *
 * Each of the five payloads is one JSON object with a required top-level
 * "schema" key that holds its TND_SCHEMA_TUNING_* id below, and its keys are
 * append-only (json.h, rules 1-6). The engine writes the id into the three
 * inputs. A provider writes it into the two outputs, and the engine discards an
 * output that does not carry it.
 *
 * The open builtin reads the three starter profiles (D46 §2). Learned and
 * per-node profiles are a paid provider. Every value a provider returns carries
 * its reason, as every builtin value does; a value with no measurement behind it
 * says UNMEASURED.
 *
 * Appended later (version 0 first): `refine`, a host-probe call (D46 §3).
 */
#ifndef TND_PLUGIN_TUNING_H
#define TND_PLUGIN_TUNING_H

#include <stddef.h>
#include <stdint.h>

#include "tnd/plugin/json.h"
#include "tnd/plugin/tnd_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The schema id of each payload: the value of its "schema" key (json.h). */
#define TND_SCHEMA_TUNING_NODE    "tnd.tuning.node.v1"    /* resolve_plan: node_json, engine -> provider */
#define TND_SCHEMA_TUNING_MODEL   "tnd.tuning.model.v1"   /* resolve_plan: model_json, engine -> provider */
#define TND_SCHEMA_TUNING_PLAN    "tnd.tuning.plan.v1"    /* resolve_plan: plan, provider -> engine */
#define TND_SCHEMA_TUNING_WINDOW  "tnd.tuning.window.v1"  /* tick: window_json, engine -> provider */
#define TND_SCHEMA_TUNING_ACTIONS "tnd.tuning.actions.v1" /* tick: actions, provider -> engine */

typedef struct tnd_tuning_v1 {
  uint32_t struct_size;
  uint32_t reserved0;
  /* At start. `node_json`: GPU name, count, memory, compute capability, CUDA,
   * torch and FlashInfer versions. `model_json`: the facts read from config.json.
   * Writes the plan (profile, layout, group size, args, env, each decision with
   * its reason) as NUL-terminated JSON into plan[0..cap). *len receives the
   * length the full plan needs; when it is >= cap the call returns
   * TND_E_INVALID and the engine calls again with a larger buffer.
   * TND_E_UNSUPPORTED: no plan for this node and model, or an input whose
   * "schema" is not TND_SCHEMA_TUNING_NODE / _MODEL; the engine tries the
   * next provider, then the builtin. The plan carries
   * "schema": TND_SCHEMA_TUNING_PLAN; the engine treats a plan without it as
   * TND_E_UNSUPPORTED and uses none of it. */
  tnd_status (*resolve_plan)(void *ctx, const char *node_json, const char *model_json,
                             char *plan, size_t cap, size_t *len);
  /* Once per closed autotune window. The driver thread hands the closed window to
   * a host worker thread, which makes this call; it never runs on the driver
   * thread (today's builtin tick does: serve_loop.cpp autotune_tick). `window_json`: the
   * window counters, gauges and current settings. Writes proposed actions as
   * JSON into actions[0..cap), each with its reason. The engine applies only
   * what its autotune mode allows (simulate logs them, changes nothing).
   * `window_json` carries "schema": TND_SCHEMA_TUNING_WINDOW. `actions` is one
   * JSON object that carries "schema": TND_SCHEMA_TUNING_ACTIONS, with the
   * action list under a key of its own; the engine applies no action of an
   * output without that id. */
  tnd_status (*tick)(void *ctx, const char *window_json, char *actions, size_t cap,
                     size_t *len);
} tnd_tuning_v1;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_TUNING_H */
