/* model_source.h -- TND_KIND_MODEL_SOURCE (frozen at v1).
 *
 * D39 §3.3 "MODEL_SOURCE", D46 §3 R-8, R-22 and R-23.
 *
 * The provider decides which model files the engine may load.
 *
 *   - `open` runs once per process image that reads the model, at start,
 *     before that image's first read of the model directory: the config fetch
 *     (csrc/serve_auto/model_config.cpp), the tokenizer and chat template, the
 *     Python config, tokenizer and weights. One server PID can run up to four
 *     images (tnd-serve, then python, then up to two re-execs for library
 *     preloads), and each opens for itself; no image trusts a root handed to it
 *     by another. `open` never runs per step or per request.
 *   - `close` is not called when an image replaces itself with exec. The root
 *     `open` returns must stay readable for the life of the process.
 *   - `tnd-serve --dry-run` calls `open`, so a dry run proves the source opens.
 *     `uri` is the --model string exactly as given (a Hugging Face repo id or
 *     a local path); `revision` is separate. On TND_OK it writes the local model
 *     root, and every later read of the model comes from that root.
 *   - A status other than TND_OK fails the load. There is no fallback to the
 *     builtin reader.
 *   - When the operator configured a MODEL_SOURCE provider and it fails to load
 *     for any reason (ABI, licence, init error), start-up stops. This is the one
 *     exception to the engine's fallback rule. The builtin runs only when no
 *     MODEL_SOURCE provider is configured.
 *   - `open` carries no tenant. The per-tenant allowed-model check runs in the
 *     ADMISSION identity stage, which sees the request's model name.
 *
 * The file calls let the two v1 callers (the C++ config fetch and the Python
 * weight loader, through the Python binding) read a file through the provider.
 * v1.0 guarantees only that every read uses the root `open` returned; v1.1 routes
 * every read of the model directory through these calls.
 *
 * The builtin: the Hugging Face cache or the local path, plain files, today's
 * behaviour.
 */
#ifndef TND_PLUGIN_MODEL_SOURCE_H
#define TND_PLUGIN_MODEL_SOURCE_H

#include <stddef.h>
#include <stdint.h>

#include "tnd/plugin/tnd_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tnd_model_source_v1 {
  uint32_t struct_size;
  uint32_t reserved0;
  /* Open a model. `uri` and `revision` are NUL-terminated; `revision` may be
   * empty. Writes the NUL-terminated local root into root[0..root_cap) and an
   * opaque handle into *model. On failure writes why into why[0..why_len). */
  tnd_status (*open)(void *ctx, const char *uri, const char *revision, char *root,
                     size_t root_cap, void **model, char *why, size_t why_len);
  /* Open one file of the model, by path relative to the root. */
  tnd_status (*file_open)(void *ctx, void *model, const char *rel_path, void **file);
  tnd_status (*file_size)(void *ctx, void *file, uint64_t *bytes);
  /* Read up to n bytes at the file's position; *got receives the count (0 at the end). */
  tnd_status (*read)(void *ctx, void *file, void *buf, size_t n, size_t *got);
  /* Read up to n bytes at `offset`, without moving the position. */
  tnd_status (*read_at)(void *ctx, void *file, uint64_t offset, void *buf, size_t n,
                        size_t *got);
  void (*file_close)(void *ctx, void *file);
  void (*close)(void *ctx, void *model);
} tnd_model_source_v1;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_MODEL_SOURCE_H */
