/* stream_filter.h -- TND_KIND_STREAM_FILTER (version 0, D39 §3.3).
 *
 * A filter on the text sent to the client. It runs on the HTTP thread, behind
 * the sink, never on the driver thread (detokenization runs there). A stop
 * verdict ends the request through the engine's abort path: one lock per stop,
 * not per token. An ordered chain. Moves to version 1 when RS-07 passes.
 *
 * With no provider: the text passes through, no call.
 */
#ifndef TND_PLUGIN_STREAM_FILTER_H
#define TND_PLUGIN_STREAM_FILTER_H

#include <stddef.h>
#include <stdint.h>

#include "tnd/plugin/request.h"
#include "tnd/plugin/tnd_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TND_STREAM_PASS    0u /* send the chunk as it is */
#define TND_STREAM_REPLACE 1u /* send replace[0..replace_len) instead */
#define TND_STREAM_HOLD    2u /* send nothing yet; the provider releases it with a later chunk */
#define TND_STREAM_STOP    3u /* send nothing more and end the request */

#define TND_STREAM_REPLACE_BYTES 256u

typedef struct tnd_stream_verdict {
  uint32_t struct_size;
  uint32_t verdict;     /* TND_STREAM_* */
  uint32_t replace_len;
  uint32_t reserved0;
  char replace[TND_STREAM_REPLACE_BYTES];
} tnd_stream_verdict;

typedef struct tnd_stream_filter_v0 {
  uint32_t struct_size;
  uint32_t reserved0;
  tnd_status (*on_chunk)(void *ctx, const tnd_request_ctx *rctx, const char *text, size_t n,
                         tnd_stream_verdict *out);
} tnd_stream_filter_v0;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_STREAM_FILTER_H */
