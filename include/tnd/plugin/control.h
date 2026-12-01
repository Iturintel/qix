/* control.h -- TND_KIND_CONTROL (version 0: a surface only, D46 §3).
 *
 * Knobs read and set at run time, through a registry the engine owns (D38).
 * Version 0 through v1.x: these calls may change in a minor release. A knob's
 * value always comes from auto-config, never a constant (`control.static`); a
 * provider may set it, and the engine logs who did.
 *
 * Knobs named so far (version 0): `running_row_cap`, `decode_fill_delay_us`,
 * `gpu_power_profile` (the power cap). Appended later: `observe` with an input
 * struct, an outcome watchdog that reverts a bad change, a status string.
 */
#ifndef TND_PLUGIN_CONTROL_H
#define TND_PLUGIN_CONTROL_H

#include <stddef.h>
#include <stdint.h>

#include "tnd/plugin/tnd_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tnd_control_host_v0 {
  uint32_t struct_size;
  uint32_t reserved0;
  /* Current value of a knob; TND_E_INVALID for an unknown name. */
  tnd_status (*knob_get)(const char *name, int64_t *value);
  /* Ask the engine to set a knob. The engine applies it at a step boundary,
   * within the knob's derived bounds, and logs `reason`. */
  tnd_status (*knob_set)(const char *name, int64_t value, const char *reason);
} tnd_control_host_v0;

typedef struct tnd_control_v0 {
  uint32_t struct_size;
  uint32_t reserved0;
  /* Called once after init with the engine's knob registry. */
  tnd_status (*attach)(void *ctx, const tnd_control_host_v0 *host);
  /* Once per closed autotune window. The driver thread hands the closed window to
   * a host worker thread, which makes this call, never the driver thread. With the metrics
   * page (engine_metrics_page.h layout) as it stood at the window's end. */
  void (*on_window)(void *ctx, const void *metrics_page, size_t page_bytes);
} tnd_control_v0;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_CONTROL_H */
