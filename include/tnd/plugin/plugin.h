/* plugin.h -- every header of the TND plugin ABI, version 1, in one include. */
#ifndef TND_PLUGIN_PLUGIN_H
#define TND_PLUGIN_PLUGIN_H

#include "tnd/plugin/tnd_plugin.h"
#include "tnd/plugin/tensor.h"
#include "tnd/plugin/request.h"
#include "tnd/plugin/json.h"
/* frozen at v1 */
#include "tnd/plugin/tuning.h"
#include "tnd/plugin/kernels.h"
#include "tnd/plugin/allocator.h"
#include "tnd/plugin/comm.h"
#include "tnd/plugin/routing.h"
#include "tnd/plugin/fused_block.h"
#include "tnd/plugin/admission.h"
#include "tnd/plugin/events.h"
#include "tnd/plugin/model_source.h"
/* version 0 */
#include "tnd/plugin/control.h"
#include "tnd/plugin/token_policy.h"
#include "tnd/plugin/stream_filter.h"
#include "tnd/plugin/kv_lifecycle.h"
#include "tnd/plugin/channel_security.h"
#include "tnd/plugin/scheduling.h"
#include "tnd/plugin/kv_tier.h"

#endif /* TND_PLUGIN_PLUGIN_H */
