/* layout_check.h -- a compile-time check that the plugin ABI headers a plugin
 * builds against have the v1 layouts the host was built with.
 *
 * Source decision: D46 §3 (frozen v1 structs; structs grow only by appending,
 * and struct_size tells a reader how much was appended).
 *
 * Why it exists. The host checks struct_size when it loads a plugin, so a
 * plugin built against headers that disagree with the host fails at load time.
 * This header lets the plugin author find the same disagreement at compile
 * time, in their own build, before anything is loaded.
 *
 * Opt-in. No other header includes this one, so including plugin.h alone
 * compiles exactly as before. To use it, put these two lines at file scope in
 * ONE .c or .cpp file of the plugin:
 *
 *     #include "tnd/plugin/layout_check.h"
 *     TND_PLUGIN_LAYOUT_CHECK();
 *
 * Use the macro once per translation unit: under C99 each check is a typedef,
 * and C99 does not allow the same typedef twice. The plugin headers themselves
 * need C99 or later (they use `static inline`), so C89 is not supported.
 *
 * What it checks:
 *   - sizeof(void *) == 8. The ABI is defined for 64-bit hosts only.
 *   - the size of every struct and call table that tests/test_plugin_abi.cpp
 *     pins with PIN_SIZE;
 *   - offsetof(T, struct_size) == 0 for each of those that the test also lists
 *     in STARTS_WITH_SIZE.
 * It does not pin each field's offset. The test does that, field by field.
 *
 * The authority is tests/test_plugin_abi.cpp. The numbers below are copied
 * from its PIN_SIZE lines, and the test expands TND_PLUGIN_LAYOUT_CHECK() too,
 * so a number here that disagrees with the headers fails the test's build.
 * When an appending change updates a PIN_SIZE line, it updates the same
 * number here. A struct newly added to PIN_SIZE or STARTS_WITH_SIZE is added
 * here too: tests/test_plugin_abi_layout_check.py fails when the two lists
 * differ, because a struct missing here breaks no build.
 *
 * TND_PLUGIN_LAYOUT_ASSERT(name, cond) is a file-scope compile-time assertion
 * that works in every language mode the headers support:
 *   - C++:          static_assert
 *   - C11 or later: _Static_assert
 *   - C99:          a typedef of a char array whose size is -1 when cond is
 *                   false, which every C compiler rejects. It is legal under
 *                   -std=c99 -pedantic -Werror, and a typedef at file scope
 *                   raises no unused-typedef warning.
 * `name` must be a plain identifier, unique in the translation unit. Write a
 * semicolon after each use.
 */
#ifndef TND_PLUGIN_LAYOUT_CHECK_H
#define TND_PLUGIN_LAYOUT_CHECK_H

#include <stddef.h>

#include "tnd/plugin/plugin.h"

#if defined(__cplusplus)
#define TND_PLUGIN_LAYOUT_ASSERT(name, cond) \
  static_assert((cond), "tnd plugin ABI layout check failed: " #name)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define TND_PLUGIN_LAYOUT_ASSERT(name, cond) \
  _Static_assert((cond), "tnd plugin ABI layout check failed: " #name)
#else
#define TND_PLUGIN_LAYOUT_ASSERT(name, cond) \
  typedef char tnd_layout_check_##name[(cond) ? 1 : -1]
#endif

/* Copied from tests/test_plugin_abi.cpp (PIN_SIZE and STARTS_WITH_SIZE). */
#define TND_PLUGIN_LAYOUT_CHECK() \
  TND_PLUGIN_LAYOUT_ASSERT(pointer_is_64_bit, sizeof(void *) == 8u); \
  TND_PLUGIN_LAYOUT_ASSERT(lifecycle_v0_size, sizeof(tnd_lifecycle_v0) == 32u); \
  TND_PLUGIN_LAYOUT_ASSERT(lifecycle_v0_struct_size_first, offsetof(tnd_lifecycle_v0, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(host_api_size, sizeof(tnd_host_api) == 80u); \
  TND_PLUGIN_LAYOUT_ASSERT(host_api_struct_size_first, offsetof(tnd_host_api, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(provider_size, sizeof(tnd_provider) == 32u); \
  TND_PLUGIN_LAYOUT_ASSERT(provider_struct_size_first, offsetof(tnd_provider, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(plugin_desc_size, sizeof(tnd_plugin_desc) == 72u); \
  TND_PLUGIN_LAYOUT_ASSERT(plugin_desc_struct_size_first, offsetof(tnd_plugin_desc, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(request_ctx_size, sizeof(tnd_request_ctx) == 96u); \
  TND_PLUGIN_LAYOUT_ASSERT(request_ctx_struct_size_first, offsetof(tnd_request_ctx, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(device_size, sizeof(tnd_device) == 8u); \
  TND_PLUGIN_LAYOUT_ASSERT(dtype_size, sizeof(tnd_dtype) == 4u); \
  TND_PLUGIN_LAYOUT_ASSERT(tensor_size, sizeof(tnd_tensor) == 48u); \
  TND_PLUGIN_LAYOUT_ASSERT(http_header_size, sizeof(tnd_http_header) == 24u); \
  TND_PLUGIN_LAYOUT_ASSERT(http_req_size, sizeof(tnd_http_req) == 64u); \
  TND_PLUGIN_LAYOUT_ASSERT(http_req_struct_size_first, offsetof(tnd_http_req, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(admit_info_size, sizeof(tnd_admit_info) == 32u); \
  TND_PLUGIN_LAYOUT_ASSERT(admit_info_struct_size_first, offsetof(tnd_admit_info, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(admit_verdict_size, sizeof(tnd_admit_verdict) == 688u); \
  TND_PLUGIN_LAYOUT_ASSERT(admit_verdict_struct_size_first, offsetof(tnd_admit_verdict, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(usage_size, sizeof(tnd_usage) == 40u); \
  TND_PLUGIN_LAYOUT_ASSERT(usage_struct_size_first, offsetof(tnd_usage, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(admission_v1_size, sizeof(tnd_admission_v1) == 32u); \
  TND_PLUGIN_LAYOUT_ASSERT(admission_v1_struct_size_first, offsetof(tnd_admission_v1, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(event_size, sizeof(tnd_event) == 96u); \
  TND_PLUGIN_LAYOUT_ASSERT(events_v1_size, sizeof(tnd_events_v1) == 24u); \
  TND_PLUGIN_LAYOUT_ASSERT(events_v1_struct_size_first, offsetof(tnd_events_v1, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(model_source_v1_size, sizeof(tnd_model_source_v1) == 64u); \
  TND_PLUGIN_LAYOUT_ASSERT(model_source_v1_struct_size_first, offsetof(tnd_model_source_v1, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(tuning_v1_size, sizeof(tnd_tuning_v1) == 24u); \
  TND_PLUGIN_LAYOUT_ASSERT(tuning_v1_struct_size_first, offsetof(tnd_tuning_v1, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(op_query_size, sizeof(tnd_op_query) == 72u); \
  TND_PLUGIN_LAYOUT_ASSERT(op_query_struct_size_first, offsetof(tnd_op_query, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(kernels_v1_size, sizeof(tnd_kernels_v1) == 40u); \
  TND_PLUGIN_LAYOUT_ASSERT(kernels_v1_struct_size_first, offsetof(tnd_kernels_v1, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(pool_desc_size, sizeof(tnd_pool_desc) == 32u); \
  TND_PLUGIN_LAYOUT_ASSERT(pool_desc_struct_size_first, offsetof(tnd_pool_desc, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(pool_usage_size, sizeof(tnd_pool_usage) == 32u); \
  TND_PLUGIN_LAYOUT_ASSERT(pool_usage_struct_size_first, offsetof(tnd_pool_usage, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(allocator_v1_size, sizeof(tnd_allocator_v1) == 88u); \
  TND_PLUGIN_LAYOUT_ASSERT(allocator_v1_struct_size_first, offsetof(tnd_allocator_v1, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(comm_desc_size, sizeof(tnd_comm_desc) == 40u); \
  TND_PLUGIN_LAYOUT_ASSERT(comm_desc_struct_size_first, offsetof(tnd_comm_desc, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(ep_exchange_size, sizeof(tnd_ep_exchange) == 168u); \
  TND_PLUGIN_LAYOUT_ASSERT(ep_exchange_struct_size_first, offsetof(tnd_ep_exchange, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(comm_v1_size, sizeof(tnd_comm_v1) == 80u); \
  TND_PLUGIN_LAYOUT_ASSERT(comm_v1_struct_size_first, offsetof(tnd_comm_v1, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(route_query_size, sizeof(tnd_route_query) == 40u); \
  TND_PLUGIN_LAYOUT_ASSERT(route_query_struct_size_first, offsetof(tnd_route_query, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(route_decision_size, sizeof(tnd_route_decision) == 88u); \
  TND_PLUGIN_LAYOUT_ASSERT(route_decision_struct_size_first, offsetof(tnd_route_decision, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(routing_v1_size, sizeof(tnd_routing_v1) == 56u); \
  TND_PLUGIN_LAYOUT_ASSERT(routing_v1_struct_size_first, offsetof(tnd_routing_v1, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(block_query_size, sizeof(tnd_block_query) == 48u); \
  TND_PLUGIN_LAYOUT_ASSERT(block_query_struct_size_first, offsetof(tnd_block_query, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(fused_block_v1_size, sizeof(tnd_fused_block_v1) == 48u); \
  TND_PLUGIN_LAYOUT_ASSERT(fused_block_v1_struct_size_first, offsetof(tnd_fused_block_v1, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(control_host_v0_size, sizeof(tnd_control_host_v0) == 24u); \
  TND_PLUGIN_LAYOUT_ASSERT(control_host_v0_struct_size_first, offsetof(tnd_control_host_v0, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(control_v0_size, sizeof(tnd_control_v0) == 24u); \
  TND_PLUGIN_LAYOUT_ASSERT(control_v0_struct_size_first, offsetof(tnd_control_v0, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(token_policy_v0_size, sizeof(tnd_token_policy_v0) == 40u); \
  TND_PLUGIN_LAYOUT_ASSERT(token_policy_v0_struct_size_first, offsetof(tnd_token_policy_v0, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(stream_filter_v0_size, sizeof(tnd_stream_filter_v0) == 16u); \
  TND_PLUGIN_LAYOUT_ASSERT(stream_filter_v0_struct_size_first, offsetof(tnd_stream_filter_v0, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(kv_lifecycle_v0_size, sizeof(tnd_kv_lifecycle_v0) == 24u); \
  TND_PLUGIN_LAYOUT_ASSERT(kv_lifecycle_v0_struct_size_first, offsetof(tnd_kv_lifecycle_v0, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(channel_security_v0_size, sizeof(tnd_channel_security_v0) == 48u); \
  TND_PLUGIN_LAYOUT_ASSERT(channel_security_v0_struct_size_first, offsetof(tnd_channel_security_v0, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(scheduling_v0_size, sizeof(tnd_scheduling_v0) == 16u); \
  TND_PLUGIN_LAYOUT_ASSERT(scheduling_v0_struct_size_first, offsetof(tnd_scheduling_v0, struct_size) == 0u); \
  TND_PLUGIN_LAYOUT_ASSERT(kv_tier_v0_size, sizeof(tnd_kv_tier_v0) == 40u); \
  TND_PLUGIN_LAYOUT_ASSERT(kv_tier_v0_struct_size_first, offsetof(tnd_kv_tier_v0, struct_size) == 0u)


#endif /* TND_PLUGIN_LAYOUT_CHECK_H */
