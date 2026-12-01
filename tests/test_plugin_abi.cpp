// The plugin ABI v1 headers (include/tnd/plugin, with the second security
// round's request, admission and events changes, KV_TIER and MODEL_SOURCE).
//
// The layouts below are frozen at v1 (D39 §3, D46 §3). A change to any offset
// here after the freeze breaks every provider built against v1, so this test is
// the check that a header edit appended instead of reshaping.
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#include "tnd/plugin/plugin.h"
#include "tnd/plugin/layout_check.h"

extern "C" const tnd_plugin_desc *tnd_test_null_plugin_get_v1(void);

// ---- Sizes and offsets --------------------------------------------------------
// Every struct of a frozen kind, every struct of tnd_plugin.h, request.h and
// tensor.h, and every call table (the version-0 tables included) is pinned
// field by field: PIN(struct, field, offset, size). The data structs of the
// version-0 kinds are not pinned, because they may change in a minor release.
// A reordered, resized, inserted or removed field fails the build here. A field
// appended at the end fails only its PIN_SIZE line, which the appending change
// then updates on purpose.
static_assert(sizeof(void *) == 8, "the ABI is defined for 64-bit hosts");

#define PIN_SIZE(T, n) static_assert(sizeof(T) == (n), #T " changed size")
#define PIN(T, f, off, sz)                                                          static_assert(offsetof(T, f) == (off), #T "." #f " moved");                       static_assert(sizeof(((T *)0)->f) == (sz), #T "." #f " changed size")

// tnd_plugin.h
PIN_SIZE(tnd_lifecycle_v0, 32);
PIN(tnd_lifecycle_v0, struct_size, 0, 4);
PIN(tnd_lifecycle_v0, version, 4, 4);
PIN(tnd_lifecycle_v0, quiesce, 8, 8);
PIN(tnd_lifecycle_v0, release_gpu_memory, 16, 8);
PIN(tnd_lifecycle_v0, restore, 24, 8);

// tnd_plugin.h
PIN_SIZE(tnd_host_api, 80);
PIN(tnd_host_api, struct_size, 0, 4);
PIN(tnd_host_api, abi_major, 4, 4);
PIN(tnd_host_api, abi_minor, 8, 4);
PIN(tnd_host_api, reserved0, 12, 4);
PIN(tnd_host_api, log, 16, 8);
PIN(tnd_host_api, config_get, 24, 8);
PIN(tnd_host_api, workspace_alloc, 32, 8);
PIN(tnd_host_api, workspace_free, 40, 8);
PIN(tnd_host_api, now_ns, 48, 8);
PIN(tnd_host_api, cuda_runtime_version, 56, 4);
PIN(tnd_host_api, cuda_driver_version, 60, 4);
PIN(tnd_host_api, events_pump, 64, 8);
PIN(tnd_host_api, lifecycle, 72, 8);

// tnd_plugin.h
PIN_SIZE(tnd_provider, 32);
PIN(tnd_provider, struct_size, 0, 4);
PIN(tnd_provider, kind, 4, 4);
PIN(tnd_provider, kind_abi_version, 8, 4);
PIN(tnd_provider, reserved0, 12, 4);
PIN(tnd_provider, name, 16, 8);
PIN(tnd_provider, vtable, 24, 8);

// tnd_plugin.h
PIN_SIZE(tnd_plugin_desc, 72);
PIN(tnd_plugin_desc, struct_size, 0, 4);
PIN(tnd_plugin_desc, abi_major, 4, 4);
PIN(tnd_plugin_desc, abi_minor, 8, 4);
PIN(tnd_plugin_desc, n_providers, 12, 4);
PIN(tnd_plugin_desc, name, 16, 8);
PIN(tnd_plugin_desc, version, 24, 8);
PIN(tnd_plugin_desc, vendor, 32, 8);
PIN(tnd_plugin_desc, license_id, 40, 8);
PIN(tnd_plugin_desc, init, 48, 8);
PIN(tnd_plugin_desc, shutdown, 56, 8);
PIN(tnd_plugin_desc, providers, 64, 8);

// request.h
PIN_SIZE(tnd_request_ctx, 96);
PIN(tnd_request_ctx, struct_size, 0, 4);
PIN(tnd_request_ctx, reserved0, 4, 4);
PIN(tnd_request_ctx, req_id, 8, 8);
PIN(tnd_request_ctx, tenant_id, 16, 8);
PIN(tnd_request_ctx, cache_key, 24, 16);
PIN(tnd_request_ctx, policy_id, 40, 4);
PIN(tnd_request_ctx, flags, 44, 4);
PIN(tnd_request_ctx, trace_id, 48, 16);
PIN(tnd_request_ctx, policy_version, 64, 4);
PIN(tnd_request_ctx, reserved1, 68, 4);
PIN(tnd_request_ctx, sched_tag, 72, 8);
PIN(tnd_request_ctx, priority, 80, 4);
PIN(tnd_request_ctx, slo_class, 84, 4);
PIN(tnd_request_ctx, deadline_ns, 88, 8);

// tensor.h
PIN_SIZE(tnd_device, 8);
PIN(tnd_device, device_type, 0, 4);
PIN(tnd_device, device_id, 4, 4);

// tensor.h
PIN_SIZE(tnd_dtype, 4);
PIN(tnd_dtype, code, 0, 1);
PIN(tnd_dtype, bits, 1, 1);
PIN(tnd_dtype, lanes, 2, 2);

// tensor.h
PIN_SIZE(tnd_tensor, 48);
PIN(tnd_tensor, data, 0, 8);
PIN(tnd_tensor, device, 8, 8);
PIN(tnd_tensor, ndim, 16, 4);
PIN(tnd_tensor, dtype, 20, 4);
PIN(tnd_tensor, shape, 24, 8);
PIN(tnd_tensor, strides, 32, 8);
PIN(tnd_tensor, byte_offset, 40, 8);

// admission.h
PIN_SIZE(tnd_http_header, 24);
PIN(tnd_http_header, name, 0, 8);
PIN(tnd_http_header, value, 8, 8);
PIN(tnd_http_header, name_len, 16, 4);
PIN(tnd_http_header, value_len, 20, 4);

// admission.h
PIN_SIZE(tnd_http_req, 64);
PIN(tnd_http_req, struct_size, 0, 4);
PIN(tnd_http_req, method, 4, 4);
PIN(tnd_http_req, route_class, 8, 4);
PIN(tnd_http_req, n_headers, 12, 4);
PIN(tnd_http_req, path, 16, 8);
PIN(tnd_http_req, headers, 24, 8);
PIN(tnd_http_req, peer_addr, 32, 8);
PIN(tnd_http_req, model, 40, 8);
PIN(tnd_http_req, path_len, 48, 4);
PIN(tnd_http_req, peer_addr_len, 52, 4);
PIN(tnd_http_req, model_len, 56, 4);
PIN(tnd_http_req, header_stride, 60, 4);

// admission.h
PIN_SIZE(tnd_admit_info, 32);
PIN(tnd_admit_info, struct_size, 0, 4);
PIN(tnd_admit_info, n_prompt_tokens, 4, 4);
PIN(tnd_admit_info, max_tokens, 8, 4);
PIN(tnd_admit_info, reserved, 12, 4);
PIN(tnd_admit_info, first_block_key, 16, 16);

// admission.h
PIN_SIZE(tnd_admit_verdict, 688);
PIN(tnd_admit_verdict, struct_size, 0, 4);
PIN(tnd_admit_verdict, verdict, 4, 4);
PIN(tnd_admit_verdict, http_status, 8, 4);
PIN(tnd_admit_verdict, degrade_mask, 12, 4);
PIN(tnd_admit_verdict, max_tokens_cap, 16, 4);
PIN(tnd_admit_verdict, degrade_priority, 20, 4);
PIN(tnd_admit_verdict, degrade_slo_class, 24, 4);
PIN(tnd_admit_verdict, headers_len, 28, 4);
PIN(tnd_admit_verdict, hold_until_ns, 32, 8);
PIN(tnd_admit_verdict, retry_after_ms, 40, 8);
PIN(tnd_admit_verdict, reason, 48, 128);
PIN(tnd_admit_verdict, headers, 176, 512);

// admission.h
PIN_SIZE(tnd_usage, 40);
PIN(tnd_usage, struct_size, 0, 4);
PIN(tnd_usage, finish_reason, 4, 4);
PIN(tnd_usage, prompt_tokens, 8, 4);
PIN(tnd_usage, cached_prompt_tokens, 12, 4);
PIN(tnd_usage, completion_tokens, 16, 4);
PIN(tnd_usage, reserved, 20, 4);
PIN(tnd_usage, kv_block_seconds, 24, 8);
PIN(tnd_usage, gpu_time_est_ns, 32, 8);

// admission.h
PIN_SIZE(tnd_admission_v1, 32);
PIN(tnd_admission_v1, struct_size, 0, 4);
PIN(tnd_admission_v1, stage, 4, 4);
PIN(tnd_admission_v1, admit, 8, 8);
PIN(tnd_admission_v1, admit_tokens, 16, 8);
PIN(tnd_admission_v1, release, 24, 8);

// events.h
PIN_SIZE(tnd_event, 96);
PIN(tnd_event, kind, 0, 4);
PIN(tnd_event, reserved, 4, 4);
PIN(tnd_event, seq, 8, 8);
PIN(tnd_event, req_id, 16, 8);
PIN(tnd_event, tenant_id, 24, 8);
PIN(tnd_event, ts_ns, 32, 8);
PIN(tnd_event, payload, 40, 56);

// events.h
PIN_SIZE(tnd_events_v1, 24);
PIN(tnd_events_v1, struct_size, 0, 4);
PIN(tnd_events_v1, subscribe_mask, 4, 4);
PIN(tnd_events_v1, no_loss_overflow, 8, 4);
PIN(tnd_events_v1, drain_period_steps, 12, 4);
PIN(tnd_events_v1, drain, 16, 8);

// model_source.h
PIN_SIZE(tnd_model_source_v1, 64);
PIN(tnd_model_source_v1, struct_size, 0, 4);
PIN(tnd_model_source_v1, reserved0, 4, 4);
PIN(tnd_model_source_v1, open, 8, 8);
PIN(tnd_model_source_v1, file_open, 16, 8);
PIN(tnd_model_source_v1, file_size, 24, 8);
PIN(tnd_model_source_v1, read, 32, 8);
PIN(tnd_model_source_v1, read_at, 40, 8);
PIN(tnd_model_source_v1, file_close, 48, 8);
PIN(tnd_model_source_v1, close, 56, 8);

// tuning.h
PIN_SIZE(tnd_tuning_v1, 24);
PIN(tnd_tuning_v1, struct_size, 0, 4);
PIN(tnd_tuning_v1, reserved0, 4, 4);
PIN(tnd_tuning_v1, resolve_plan, 8, 8);
PIN(tnd_tuning_v1, tick, 16, 8);

// kernels.h
PIN_SIZE(tnd_op_query, 72);
PIN(tnd_op_query, struct_size, 0, 4);
PIN(tnd_op_query, flags, 4, 4);
PIN(tnd_op_query, op, 8, 8);
PIN(tnd_op_query, cc_major, 16, 4);
PIN(tnd_op_query, cc_minor, 20, 4);
PIN(tnd_op_query, act, 24, 4);
PIN(tnd_op_query, weight, 28, 4);
PIN(tnd_op_query, kv, 32, 4);
PIN(tnd_op_query, out, 36, 4);
PIN(tnd_op_query, head_dim, 40, 4);
PIN(tnd_op_query, block_size, 44, 4);
PIN(tnd_op_query, num_q_heads, 48, 4);
PIN(tnd_op_query, num_kv_heads, 52, 4);
PIN(tnd_op_query, m_max, 56, 8);
PIN(tnd_op_query, params, 64, 8);

// kernels.h
PIN_SIZE(tnd_kernels_v1, 40);
PIN(tnd_kernels_v1, struct_size, 0, 4);
PIN(tnd_kernels_v1, reserved0, 4, 4);
PIN(tnd_kernels_v1, supports, 8, 8);
PIN(tnd_kernels_v1, caps, 16, 8);
PIN(tnd_kernels_v1, workspace_bytes, 24, 8);
PIN(tnd_kernels_v1, run, 32, 8);

// allocator.h
PIN_SIZE(tnd_pool_desc, 32);
PIN(tnd_pool_desc, struct_size, 0, 4);
PIN(tnd_pool_desc, purpose, 4, 4);
PIN(tnd_pool_desc, device, 8, 4);
PIN(tnd_pool_desc, reserved0, 12, 4);
PIN(tnd_pool_desc, owner, 16, 8);
PIN(tnd_pool_desc, budget_bytes, 24, 8);

// allocator.h
PIN_SIZE(tnd_pool_usage, 32);
PIN(tnd_pool_usage, struct_size, 0, 4);
PIN(tnd_pool_usage, reserved0, 4, 4);
PIN(tnd_pool_usage, budget_bytes, 8, 8);
PIN(tnd_pool_usage, reserved_bytes, 16, 8);
PIN(tnd_pool_usage, mapped_bytes, 24, 8);

// allocator.h
PIN_SIZE(tnd_allocator_v1, 88);
PIN(tnd_allocator_v1, struct_size, 0, 4);
PIN(tnd_allocator_v1, reserved0, 4, 4);
PIN(tnd_allocator_v1, pool_create, 8, 8);
PIN(tnd_allocator_v1, pool_destroy, 16, 8);
PIN(tnd_allocator_v1, pool_usage, 24, 8);
PIN(tnd_allocator_v1, alloc, 32, 8);
PIN(tnd_allocator_v1, dealloc, 40, 8);
PIN(tnd_allocator_v1, host_alloc, 48, 8);
PIN(tnd_allocator_v1, host_free, 56, 8);
PIN(tnd_allocator_v1, arena_reserve, 64, 8);
PIN(tnd_allocator_v1, arena_commit, 72, 8);
PIN(tnd_allocator_v1, arena_release, 80, 8);

// comm.h
PIN_SIZE(tnd_comm_desc, 40);
PIN(tnd_comm_desc, struct_size, 0, 4);
PIN(tnd_comm_desc, world, 4, 4);
PIN(tnd_comm_desc, rank, 8, 4);
PIN(tnd_comm_desc, device, 12, 4);
PIN(tnd_comm_desc, unique_id, 16, 8);
PIN(tnd_comm_desc, unique_id_len, 24, 8);
PIN(tnd_comm_desc, purpose, 32, 8);

// comm.h
PIN_SIZE(tnd_ep_exchange, 168);
PIN(tnd_ep_exchange, struct_size, 0, 4);
PIN(tnd_ep_exchange, top_k, 4, 4);
PIN(tnd_ep_exchange, num_experts, 8, 4);
PIN(tnd_ep_exchange, num_tokens, 12, 4);
PIN(tnd_ep_exchange, max_tokens, 16, 4);
PIN(tnd_ep_exchange, reserved0, 20, 4);
PIN(tnd_ep_exchange, hidden, 24, 48);
PIN(tnd_ep_exchange, topk_ids, 72, 48);
PIN(tnd_ep_exchange, topk_weights, 120, 48);

// comm.h
PIN_SIZE(tnd_comm_v1, 80);
PIN(tnd_comm_v1, struct_size, 0, 4);
PIN(tnd_comm_v1, reserved0, 4, 4);
PIN(tnd_comm_v1, unique_id, 8, 8);
PIN(tnd_comm_v1, create, 16, 8);
PIN(tnd_comm_v1, destroy, 24, 8);
PIN(tnd_comm_v1, all_reduce, 32, 8);
PIN(tnd_comm_v1, all_gather, 40, 8);
PIN(tnd_comm_v1, reduce_scatter, 48, 8);
PIN(tnd_comm_v1, all_to_all_v, 56, 8);
PIN(tnd_comm_v1, ep_dispatch, 64, 8);
PIN(tnd_comm_v1, ep_combine, 72, 8);

// routing.h
PIN_SIZE(tnd_route_query, 40);
PIN(tnd_route_query, struct_size, 0, 4);
PIN(tnd_route_query, key_len, 4, 4);
PIN(tnd_route_query, key, 8, 8);
PIN(tnd_route_query, prompt_chars, 16, 8);
PIN(tnd_route_query, now_ns, 24, 8);
PIN(tnd_route_query, mode, 32, 4);
PIN(tnd_route_query, reserved0, 36, 4);

// routing.h
PIN_SIZE(tnd_route_decision, 88);
PIN(tnd_route_decision, struct_size, 0, 4);
PIN(tnd_route_decision, copy, 4, 4);
PIN(tnd_route_decision, affine, 8, 4);
PIN(tnd_route_decision, reserved0, 12, 4);
PIN(tnd_route_decision, charged, 16, 8);
PIN(tnd_route_decision, reason, 24, 64);

// routing.h
PIN_SIZE(tnd_routing_v1, 56);
PIN(tnd_routing_v1, struct_size, 0, 4);
PIN(tnd_routing_v1, reserved0, 4, 4);
PIN(tnd_routing_v1, update_copies, 8, 8);
PIN(tnd_routing_v1, decide, 16, 8);
PIN(tnd_routing_v1, on_first_byte, 24, 8);
PIN(tnd_routing_v1, release, 32, 8);
PIN(tnd_routing_v1, mark_dead, 40, 8);
PIN(tnd_routing_v1, mark_alive, 48, 8);

// fused_block.h
PIN_SIZE(tnd_block_query, 48);
PIN(tnd_block_query, struct_size, 0, 4);
PIN(tnd_block_query, cc_major, 4, 4);
PIN(tnd_block_query, cc_minor, 8, 4);
PIN(tnd_block_query, ep_world, 12, 4);
PIN(tnd_block_query, tp_world, 16, 4);
PIN(tnd_block_query, reserved0, 20, 4);
PIN(tnd_block_query, block, 24, 8);
PIN(tnd_block_query, arch, 32, 8);
PIN(tnd_block_query, shape_json, 40, 8);

// fused_block.h
PIN_SIZE(tnd_fused_block_v1, 48);
PIN(tnd_fused_block_v1, struct_size, 0, 4);
PIN(tnd_fused_block_v1, reserved0, 4, 4);
PIN(tnd_fused_block_v1, supports, 8, 8);
PIN(tnd_fused_block_v1, prepare, 16, 8);
PIN(tnd_fused_block_v1, workspace_bytes, 24, 8);
PIN(tnd_fused_block_v1, run, 32, 8);
PIN(tnd_fused_block_v1, release, 40, 8);

// control.h
PIN_SIZE(tnd_control_host_v0, 24);
PIN(tnd_control_host_v0, struct_size, 0, 4);
PIN(tnd_control_host_v0, reserved0, 4, 4);
PIN(tnd_control_host_v0, knob_get, 8, 8);
PIN(tnd_control_host_v0, knob_set, 16, 8);

// control.h
PIN_SIZE(tnd_control_v0, 24);
PIN(tnd_control_v0, struct_size, 0, 4);
PIN(tnd_control_v0, reserved0, 4, 4);
PIN(tnd_control_v0, attach, 8, 8);
PIN(tnd_control_v0, on_window, 16, 8);

// token_policy.h
PIN_SIZE(tnd_token_policy_v0, 40);
PIN(tnd_token_policy_v0, struct_size, 0, 4);
PIN(tnd_token_policy_v0, reserved0, 4, 4);
PIN(tnd_token_policy_v0, begin, 8, 8);
PIN(tnd_token_policy_v0, advance, 16, 8);
PIN(tnd_token_policy_v0, fill_mask, 24, 8);
PIN(tnd_token_policy_v0, end, 32, 8);

// stream_filter.h
PIN_SIZE(tnd_stream_filter_v0, 16);
PIN(tnd_stream_filter_v0, struct_size, 0, 4);
PIN(tnd_stream_filter_v0, reserved0, 4, 4);
PIN(tnd_stream_filter_v0, on_chunk, 8, 8);

// kv_lifecycle.h
PIN_SIZE(tnd_kv_lifecycle_v0, 24);
PIN(tnd_kv_lifecycle_v0, struct_size, 0, 4);
PIN(tnd_kv_lifecycle_v0, reserved0, 4, 4);
PIN(tnd_kv_lifecycle_v0, on_reassign, 8, 8);
PIN(tnd_kv_lifecycle_v0, on_release, 16, 8);

// channel_security.h
PIN_SIZE(tnd_channel_security_v0, 48);
PIN(tnd_channel_security_v0, struct_size, 0, 4);
PIN(tnd_channel_security_v0, reserved0, 4, 4);
PIN(tnd_channel_security_v0, on_connect, 8, 8);
PIN(tnd_channel_security_v0, on_accept, 16, 8);
PIN(tnd_channel_security_v0, seal, 24, 8);
PIN(tnd_channel_security_v0, open, 32, 8);
PIN(tnd_channel_security_v0, close, 40, 8);

// scheduling.h
PIN_SIZE(tnd_scheduling_v0, 16);
PIN(tnd_scheduling_v0, struct_size, 0, 4);
PIN(tnd_scheduling_v0, reserved0, 4, 4);
PIN(tnd_scheduling_v0, step, 8, 8);

// kv_tier.h
PIN_SIZE(tnd_kv_tier_v0, 40);
PIN(tnd_kv_tier_v0, struct_size, 0, 4);
PIN(tnd_kv_tier_v0, reserved0, 4, 4);
PIN(tnd_kv_tier_v0, attach, 8, 8);
PIN(tnd_kv_tier_v0, copies, 16, 8);
PIN(tnd_kv_tier_v0, seal, 24, 8);
PIN(tnd_kv_tier_v0, unseal, 32, 8);
#undef PIN
#undef PIN_SIZE

// include/tnd/plugin/layout_check.h copies the PIN_SIZE numbers above for
// plugin authors. Expanding it here (static_assert path) fails this build when
// a header grows and its PIN_SIZE line moves without the copy.
TND_PLUGIN_LAYOUT_CHECK();

static_assert(TND_EV_PAYLOAD_BYTES == 56, "the payload shrank from 64 to 56 for seq");
static_assert(sizeof(tnd_usage) <= TND_EV_PAYLOAD_BYTES, "a usage event carries a tnd_usage");

// The pool id (plan A28): 64 bits, and 0 is the host's default pool, which no
// ALLOCATOR provider ever issues.
static_assert(std::is_same<tnd_pool, uint64_t>::value, "tnd_pool changed type");
static_assert(TND_POOL_HOST_DEFAULT == 0, "the host's default pool is id 0");

// Event classes (plan A29). The ids are the ABI: a provider's subscribe_mask and
// its index into dropped_by_class are built from them.
static_assert(TND_EV_SECURITY == 1 && TND_EV_ADMIN == 2 && TND_EV_OPERATIONS == 3 &&
                  TND_EV_USAGE == 4 && TND_EV_KV == 5 && TND_EV_FAULT == 6,
              "an event class id changed");
static_assert(TND_EV_N_CLASSES == 7, "dropped_by_class has one slot per class id, 0..6");
static_assert(TND_EV_CLASS(TND_EV_FAULT_REPORT) == TND_EV_FAULT,
              "a fault event is in its own class, not in OPERATIONS");
static_assert(TND_EV_CLASS(TND_EV_USAGE_RECORD) == TND_EV_USAGE, "usage class");
static_assert(TND_EV_OP_START == 0x03000001u && TND_EV_OP_FIRST_TOKEN == 0x03000002u &&
                  TND_EV_OP_FINISH == 0x03000003u && TND_EV_OP_PREEMPT == 0x03000004u &&
                  TND_EV_USAGE_RECORD == 0x04000001u && TND_EV_FAULT_REPORT == 0x06000001u &&
                  TND_EV_SEC_ADMIT_REJECT == 0x01000001u &&
                  TND_EV_ADMIN_CACHE_RESET == 0x02000001u &&
                  TND_EV_ADMIN_MODEL_OPEN == 0x02000002u,
              "an event code changed");

// ---- Argument lists of every frozen call ----------------------------------------
// An offset pins where a call sits in its table, not what it takes. These pin
// the return type and the argument list of every call of every frozen table,
// and of the two descriptors in tnd_plugin.h (plan A25). A dropped, added,
// reordered or retyped argument fails the build here. The version-0 tables are
// left out: their calls may change in a minor release.
#define PIN_CALL(T, f, ...) \
  static_assert(std::is_same<decltype(((T *)0)->f), __VA_ARGS__>::value, \
                #T "." #f " changed arguments")

// tnd_host_api
PIN_CALL(tnd_host_api, log, void (*)(uint32_t, const char *, const char *));
PIN_CALL(tnd_host_api, config_get, const char * (*)(const char *, const char *));
// Both workspace calls carry a pool id (D45 §2 item 10, plan A28).
PIN_CALL(tnd_host_api, workspace_alloc, tnd_status (*)(int32_t, tnd_pool, size_t, void **));
PIN_CALL(tnd_host_api, workspace_free, void (*)(int32_t, tnd_pool, void *));
PIN_CALL(tnd_host_api, now_ns, uint64_t (*)());
PIN_CALL(tnd_host_api, events_pump, size_t (*)(void *, size_t));

// tnd_plugin_desc
PIN_CALL(tnd_plugin_desc, init, tnd_status (*)(const tnd_host_api *, void **, char *, size_t));
PIN_CALL(tnd_plugin_desc, shutdown, void (*)(void *));

// tnd_admission_v1
PIN_CALL(tnd_admission_v1, admit, tnd_status (*)(void *, const tnd_http_req *, tnd_request_ctx *, tnd_admit_verdict *));
PIN_CALL(tnd_admission_v1, admit_tokens, tnd_status (*)(void *, const tnd_request_ctx *, const tnd_admit_info *, tnd_admit_verdict *));
PIN_CALL(tnd_admission_v1, release, void (*)(void *, uint64_t, const tnd_usage *));

// tnd_events_v1
PIN_CALL(tnd_events_v1, drain, void (*)(void *, const tnd_event *, size_t, uint32_t, const uint64_t *, size_t));

// tnd_model_source_v1
PIN_CALL(tnd_model_source_v1, open, tnd_status (*)(void *, const char *, const char *, char *, size_t, void **, char *, size_t));
PIN_CALL(tnd_model_source_v1, file_open, tnd_status (*)(void *, void *, const char *, void **));
PIN_CALL(tnd_model_source_v1, file_size, tnd_status (*)(void *, void *, uint64_t *));
PIN_CALL(tnd_model_source_v1, read, tnd_status (*)(void *, void *, void *, size_t, size_t *));
PIN_CALL(tnd_model_source_v1, read_at, tnd_status (*)(void *, void *, uint64_t, void *, size_t, size_t *));
PIN_CALL(tnd_model_source_v1, file_close, void (*)(void *, void *));
PIN_CALL(tnd_model_source_v1, close, void (*)(void *, void *));

// tnd_tuning_v1
PIN_CALL(tnd_tuning_v1, resolve_plan, tnd_status (*)(void *, const char *, const char *, char *, size_t, size_t *));
PIN_CALL(tnd_tuning_v1, tick, tnd_status (*)(void *, const char *, char *, size_t, size_t *));

// tnd_kernels_v1
PIN_CALL(tnd_kernels_v1, supports, int32_t (*)(void *, const tnd_op_query *, char *, size_t));
PIN_CALL(tnd_kernels_v1, caps, uint32_t (*)(void *, const tnd_op_query *));
PIN_CALL(tnd_kernels_v1, workspace_bytes, size_t (*)(void *, const tnd_op_query *));
PIN_CALL(tnd_kernels_v1, run, tnd_status (*)(void *, const char *, const tnd_tensor *, int32_t, tnd_tensor *, int32_t, const void *, void *, size_t, void *));

// tnd_allocator_v1
PIN_CALL(tnd_allocator_v1, pool_create, tnd_status (*)(void *, const tnd_pool_desc *, tnd_pool *));
PIN_CALL(tnd_allocator_v1, pool_destroy, void (*)(void *, tnd_pool));
PIN_CALL(tnd_allocator_v1, pool_usage, tnd_status (*)(void *, tnd_pool, tnd_pool_usage *));
PIN_CALL(tnd_allocator_v1, alloc, tnd_status (*)(void *, tnd_pool, size_t, void *, void **));
PIN_CALL(tnd_allocator_v1, dealloc, void (*)(void *, tnd_pool, void *, size_t, void *));
PIN_CALL(tnd_allocator_v1, host_alloc, tnd_status (*)(void *, tnd_pool, size_t, uint32_t, void **));
PIN_CALL(tnd_allocator_v1, host_free, void (*)(void *, tnd_pool, void *));
PIN_CALL(tnd_allocator_v1, arena_reserve, tnd_status (*)(void *, tnd_pool, size_t, void **, size_t *));
PIN_CALL(tnd_allocator_v1, arena_commit, tnd_status (*)(void *, void *, size_t, size_t));
PIN_CALL(tnd_allocator_v1, arena_release, void (*)(void *, void *));

// tnd_comm_v1
PIN_CALL(tnd_comm_v1, unique_id, tnd_status (*)(void *, const char *, void *, size_t, size_t *));
PIN_CALL(tnd_comm_v1, create, tnd_status (*)(void *, const tnd_comm_desc *, void **));
PIN_CALL(tnd_comm_v1, destroy, void (*)(void *, void *));
PIN_CALL(tnd_comm_v1, all_reduce, tnd_status (*)(void *, void *, const tnd_tensor *, tnd_tensor *, uint32_t, void *));
PIN_CALL(tnd_comm_v1, all_gather, tnd_status (*)(void *, void *, const tnd_tensor *, tnd_tensor *, void *));
PIN_CALL(tnd_comm_v1, reduce_scatter, tnd_status (*)(void *, void *, const tnd_tensor *, tnd_tensor *, uint32_t, void *));
PIN_CALL(tnd_comm_v1, all_to_all_v, tnd_status (*)(void *, void *, const tnd_tensor *, const int64_t *, tnd_tensor *, const int64_t *, void *));
PIN_CALL(tnd_comm_v1, ep_dispatch, tnd_status (*)(void *, void *, const tnd_ep_exchange *, tnd_tensor *, void **, void *));
PIN_CALL(tnd_comm_v1, ep_combine, tnd_status (*)(void *, void *, void *, const tnd_tensor *, tnd_tensor *, void *));

// tnd_routing_v1
PIN_CALL(tnd_routing_v1, update_copies, tnd_status (*)(void *, const char *const *, size_t));
PIN_CALL(tnd_routing_v1, decide, tnd_status (*)(void *, const tnd_request_ctx *, const tnd_route_query *, tnd_route_decision *));
PIN_CALL(tnd_routing_v1, on_first_byte, void (*)(void *, uint64_t, int32_t, int64_t));
PIN_CALL(tnd_routing_v1, release, void (*)(void *, uint64_t, int32_t, int64_t, uint32_t, uint32_t));
PIN_CALL(tnd_routing_v1, mark_dead, void (*)(void *, int32_t, const char *));
PIN_CALL(tnd_routing_v1, mark_alive, void (*)(void *, int32_t));

// tnd_fused_block_v1
PIN_CALL(tnd_fused_block_v1, supports, int32_t (*)(void *, const tnd_block_query *, char *, size_t));
PIN_CALL(tnd_fused_block_v1, prepare, tnd_status (*)(void *, const tnd_block_query *, const tnd_tensor *, int32_t, void **));
PIN_CALL(tnd_fused_block_v1, workspace_bytes, size_t (*)(void *, void *, int64_t));
PIN_CALL(tnd_fused_block_v1, run, tnd_status (*)(void *, void *, const tnd_tensor *, int32_t, tnd_tensor *, int32_t, void *, size_t, void *));
PIN_CALL(tnd_fused_block_v1, release, void (*)(void *, void *));
#undef PIN_CALL

// ---- Field types of every frozen struct -------------------------------------------
// PIN checks a field's offset and size. Two types of one size (int32_t and
// uint32_t, a pointer and a uint64_t, const and non-const pointees) pass it, so
// each data field's type is pinned here as well (plan A25).
#define PIN_TYPE(T, f, ...) \
  static_assert(std::is_same<decltype(((T *)0)->f), __VA_ARGS__>::value, \
                #T "." #f " changed type")

// tnd_host_api
PIN_TYPE(tnd_host_api, struct_size, uint32_t);
PIN_TYPE(tnd_host_api, abi_major, uint32_t);
PIN_TYPE(tnd_host_api, abi_minor, uint32_t);
PIN_TYPE(tnd_host_api, reserved0, uint32_t);
PIN_TYPE(tnd_host_api, cuda_runtime_version, int32_t);
PIN_TYPE(tnd_host_api, cuda_driver_version, int32_t);
PIN_TYPE(tnd_host_api, lifecycle, const tnd_lifecycle_v0 *);

// tnd_provider
PIN_TYPE(tnd_provider, struct_size, uint32_t);
PIN_TYPE(tnd_provider, kind, tnd_plugin_kind);
PIN_TYPE(tnd_provider, kind_abi_version, uint32_t);
PIN_TYPE(tnd_provider, reserved0, uint32_t);
PIN_TYPE(tnd_provider, name, const char *);
PIN_TYPE(tnd_provider, vtable, const void *);

// tnd_plugin_desc
PIN_TYPE(tnd_plugin_desc, struct_size, uint32_t);
PIN_TYPE(tnd_plugin_desc, abi_major, uint32_t);
PIN_TYPE(tnd_plugin_desc, abi_minor, uint32_t);
PIN_TYPE(tnd_plugin_desc, n_providers, uint32_t);
PIN_TYPE(tnd_plugin_desc, name, const char *);
PIN_TYPE(tnd_plugin_desc, version, const char *);
PIN_TYPE(tnd_plugin_desc, vendor, const char *);
PIN_TYPE(tnd_plugin_desc, license_id, const char *);
PIN_TYPE(tnd_plugin_desc, providers, const tnd_provider *);

// tnd_request_ctx
PIN_TYPE(tnd_request_ctx, struct_size, uint32_t);
PIN_TYPE(tnd_request_ctx, reserved0, uint32_t);
PIN_TYPE(tnd_request_ctx, req_id, uint64_t);
PIN_TYPE(tnd_request_ctx, tenant_id, uint64_t);
PIN_TYPE(tnd_request_ctx, cache_key, uint8_t[16]);
PIN_TYPE(tnd_request_ctx, policy_id, uint32_t);
PIN_TYPE(tnd_request_ctx, flags, uint32_t);
PIN_TYPE(tnd_request_ctx, trace_id, uint8_t[16]);
PIN_TYPE(tnd_request_ctx, policy_version, uint32_t);
PIN_TYPE(tnd_request_ctx, reserved1, uint32_t);
PIN_TYPE(tnd_request_ctx, sched_tag, double);
PIN_TYPE(tnd_request_ctx, priority, int32_t);
PIN_TYPE(tnd_request_ctx, slo_class, uint32_t);
PIN_TYPE(tnd_request_ctx, deadline_ns, uint64_t);

// tnd_device
PIN_TYPE(tnd_device, device_type, int32_t);
PIN_TYPE(tnd_device, device_id, int32_t);

// tnd_dtype
PIN_TYPE(tnd_dtype, code, uint8_t);
PIN_TYPE(tnd_dtype, bits, uint8_t);
PIN_TYPE(tnd_dtype, lanes, uint16_t);

// tnd_tensor
PIN_TYPE(tnd_tensor, data, void *);
PIN_TYPE(tnd_tensor, device, tnd_device);
PIN_TYPE(tnd_tensor, ndim, int32_t);
PIN_TYPE(tnd_tensor, dtype, tnd_dtype);
PIN_TYPE(tnd_tensor, shape, const int64_t *);
PIN_TYPE(tnd_tensor, strides, const int64_t *);
PIN_TYPE(tnd_tensor, byte_offset, uint64_t);

// tnd_http_header
PIN_TYPE(tnd_http_header, name, const char *);
PIN_TYPE(tnd_http_header, value, const char *);
PIN_TYPE(tnd_http_header, name_len, uint32_t);
PIN_TYPE(tnd_http_header, value_len, uint32_t);

// tnd_http_req
PIN_TYPE(tnd_http_req, struct_size, uint32_t);
PIN_TYPE(tnd_http_req, method, uint32_t);
PIN_TYPE(tnd_http_req, route_class, uint32_t);
PIN_TYPE(tnd_http_req, n_headers, uint32_t);
PIN_TYPE(tnd_http_req, path, const char *);
PIN_TYPE(tnd_http_req, headers, const tnd_http_header *);
PIN_TYPE(tnd_http_req, peer_addr, const char *);
PIN_TYPE(tnd_http_req, model, const char *);
PIN_TYPE(tnd_http_req, path_len, uint32_t);
PIN_TYPE(tnd_http_req, peer_addr_len, uint32_t);
PIN_TYPE(tnd_http_req, model_len, uint32_t);
PIN_TYPE(tnd_http_req, header_stride, uint32_t);

// tnd_admit_info
PIN_TYPE(tnd_admit_info, struct_size, uint32_t);
PIN_TYPE(tnd_admit_info, n_prompt_tokens, uint32_t);
PIN_TYPE(tnd_admit_info, max_tokens, uint32_t);
PIN_TYPE(tnd_admit_info, reserved, uint32_t);
PIN_TYPE(tnd_admit_info, first_block_key, uint8_t[16]);

// tnd_admit_verdict
PIN_TYPE(tnd_admit_verdict, struct_size, uint32_t);
PIN_TYPE(tnd_admit_verdict, verdict, uint32_t);
PIN_TYPE(tnd_admit_verdict, http_status, uint32_t);
PIN_TYPE(tnd_admit_verdict, degrade_mask, uint32_t);
PIN_TYPE(tnd_admit_verdict, max_tokens_cap, uint32_t);
PIN_TYPE(tnd_admit_verdict, degrade_priority, int32_t);
PIN_TYPE(tnd_admit_verdict, degrade_slo_class, uint32_t);
PIN_TYPE(tnd_admit_verdict, headers_len, uint32_t);
PIN_TYPE(tnd_admit_verdict, hold_until_ns, uint64_t);
PIN_TYPE(tnd_admit_verdict, retry_after_ms, uint64_t);
PIN_TYPE(tnd_admit_verdict, reason, char[TND_ADMIT_REASON_BYTES]);
PIN_TYPE(tnd_admit_verdict, headers, char[TND_ADMIT_HEADER_BYTES]);

// tnd_usage
PIN_TYPE(tnd_usage, struct_size, uint32_t);
PIN_TYPE(tnd_usage, finish_reason, uint32_t);
PIN_TYPE(tnd_usage, prompt_tokens, uint32_t);
PIN_TYPE(tnd_usage, cached_prompt_tokens, uint32_t);
PIN_TYPE(tnd_usage, completion_tokens, uint32_t);
PIN_TYPE(tnd_usage, reserved, uint32_t);
PIN_TYPE(tnd_usage, kv_block_seconds, double);
PIN_TYPE(tnd_usage, gpu_time_est_ns, uint64_t);

// tnd_admission_v1
PIN_TYPE(tnd_admission_v1, struct_size, uint32_t);
PIN_TYPE(tnd_admission_v1, stage, uint32_t);

// tnd_event
PIN_TYPE(tnd_event, kind, uint32_t);
PIN_TYPE(tnd_event, reserved, uint32_t);
PIN_TYPE(tnd_event, seq, uint64_t);
PIN_TYPE(tnd_event, req_id, uint64_t);
PIN_TYPE(tnd_event, tenant_id, uint64_t);
PIN_TYPE(tnd_event, ts_ns, uint64_t);
PIN_TYPE(tnd_event, payload, uint8_t[TND_EV_PAYLOAD_BYTES]);

// tnd_events_v1
PIN_TYPE(tnd_events_v1, struct_size, uint32_t);
PIN_TYPE(tnd_events_v1, subscribe_mask, uint32_t);
PIN_TYPE(tnd_events_v1, no_loss_overflow, uint32_t);
PIN_TYPE(tnd_events_v1, drain_period_steps, uint32_t);

// tnd_model_source_v1
PIN_TYPE(tnd_model_source_v1, struct_size, uint32_t);
PIN_TYPE(tnd_model_source_v1, reserved0, uint32_t);

// tnd_tuning_v1
PIN_TYPE(tnd_tuning_v1, struct_size, uint32_t);
PIN_TYPE(tnd_tuning_v1, reserved0, uint32_t);

// tnd_op_query
PIN_TYPE(tnd_op_query, struct_size, uint32_t);
PIN_TYPE(tnd_op_query, flags, uint32_t);
PIN_TYPE(tnd_op_query, op, const char *);
PIN_TYPE(tnd_op_query, cc_major, int32_t);
PIN_TYPE(tnd_op_query, cc_minor, int32_t);
PIN_TYPE(tnd_op_query, act, tnd_dtype);
PIN_TYPE(tnd_op_query, weight, tnd_dtype);
PIN_TYPE(tnd_op_query, kv, tnd_dtype);
PIN_TYPE(tnd_op_query, out, tnd_dtype);
PIN_TYPE(tnd_op_query, head_dim, int32_t);
PIN_TYPE(tnd_op_query, block_size, int32_t);
PIN_TYPE(tnd_op_query, num_q_heads, int32_t);
PIN_TYPE(tnd_op_query, num_kv_heads, int32_t);
PIN_TYPE(tnd_op_query, m_max, int64_t);
PIN_TYPE(tnd_op_query, params, const void *);

// tnd_kernels_v1
PIN_TYPE(tnd_kernels_v1, struct_size, uint32_t);
PIN_TYPE(tnd_kernels_v1, reserved0, uint32_t);

// tnd_pool_desc
PIN_TYPE(tnd_pool_desc, struct_size, uint32_t);
PIN_TYPE(tnd_pool_desc, purpose, uint32_t);
PIN_TYPE(tnd_pool_desc, device, int32_t);
PIN_TYPE(tnd_pool_desc, reserved0, uint32_t);
PIN_TYPE(tnd_pool_desc, owner, const char *);
PIN_TYPE(tnd_pool_desc, budget_bytes, uint64_t);

// tnd_pool_usage
PIN_TYPE(tnd_pool_usage, struct_size, uint32_t);
PIN_TYPE(tnd_pool_usage, reserved0, uint32_t);
PIN_TYPE(tnd_pool_usage, budget_bytes, uint64_t);
PIN_TYPE(tnd_pool_usage, reserved_bytes, uint64_t);
PIN_TYPE(tnd_pool_usage, mapped_bytes, uint64_t);

// tnd_allocator_v1
PIN_TYPE(tnd_allocator_v1, struct_size, uint32_t);
PIN_TYPE(tnd_allocator_v1, reserved0, uint32_t);

// tnd_comm_desc
PIN_TYPE(tnd_comm_desc, struct_size, uint32_t);
PIN_TYPE(tnd_comm_desc, world, int32_t);
PIN_TYPE(tnd_comm_desc, rank, int32_t);
PIN_TYPE(tnd_comm_desc, device, int32_t);
PIN_TYPE(tnd_comm_desc, unique_id, const void *);
PIN_TYPE(tnd_comm_desc, unique_id_len, uint64_t);
PIN_TYPE(tnd_comm_desc, purpose, const char *);

// tnd_ep_exchange
PIN_TYPE(tnd_ep_exchange, struct_size, uint32_t);
PIN_TYPE(tnd_ep_exchange, top_k, int32_t);
PIN_TYPE(tnd_ep_exchange, num_experts, int32_t);
PIN_TYPE(tnd_ep_exchange, num_tokens, int32_t);
PIN_TYPE(tnd_ep_exchange, max_tokens, int32_t);
PIN_TYPE(tnd_ep_exchange, reserved0, int32_t);
PIN_TYPE(tnd_ep_exchange, hidden, tnd_tensor);
PIN_TYPE(tnd_ep_exchange, topk_ids, tnd_tensor);
PIN_TYPE(tnd_ep_exchange, topk_weights, tnd_tensor);

// tnd_comm_v1
PIN_TYPE(tnd_comm_v1, struct_size, uint32_t);
PIN_TYPE(tnd_comm_v1, reserved0, uint32_t);

// tnd_route_query
PIN_TYPE(tnd_route_query, struct_size, uint32_t);
PIN_TYPE(tnd_route_query, key_len, uint32_t);
PIN_TYPE(tnd_route_query, key, const uint8_t *);
PIN_TYPE(tnd_route_query, prompt_chars, int64_t);
PIN_TYPE(tnd_route_query, now_ns, uint64_t);
PIN_TYPE(tnd_route_query, mode, uint32_t);
PIN_TYPE(tnd_route_query, reserved0, uint32_t);

// tnd_route_decision
PIN_TYPE(tnd_route_decision, struct_size, uint32_t);
PIN_TYPE(tnd_route_decision, copy, int32_t);
PIN_TYPE(tnd_route_decision, affine, int32_t);
PIN_TYPE(tnd_route_decision, reserved0, int32_t);
PIN_TYPE(tnd_route_decision, charged, int64_t);
PIN_TYPE(tnd_route_decision, reason, char[TND_ROUTE_REASON_BYTES]);

// tnd_routing_v1
PIN_TYPE(tnd_routing_v1, struct_size, uint32_t);
PIN_TYPE(tnd_routing_v1, reserved0, uint32_t);

// tnd_block_query
PIN_TYPE(tnd_block_query, struct_size, uint32_t);
PIN_TYPE(tnd_block_query, cc_major, int32_t);
PIN_TYPE(tnd_block_query, cc_minor, int32_t);
PIN_TYPE(tnd_block_query, ep_world, int32_t);
PIN_TYPE(tnd_block_query, tp_world, int32_t);
PIN_TYPE(tnd_block_query, reserved0, int32_t);
PIN_TYPE(tnd_block_query, block, const char *);
PIN_TYPE(tnd_block_query, arch, const char *);
PIN_TYPE(tnd_block_query, shape_json, const char *);

// tnd_fused_block_v1
PIN_TYPE(tnd_fused_block_v1, struct_size, uint32_t);
PIN_TYPE(tnd_fused_block_v1, reserved0, uint32_t);
#undef PIN_TYPE

// Every struct and call table starts with struct_size (plugin-seams §3.2).
#define STARTS_WITH_SIZE(T)                                                  \
  static_assert(offsetof(T, struct_size) == 0, #T " starts with struct_size"); \
  static_assert(sizeof(((T *)0)->struct_size) == 4, #T ".struct_size is uint32_t")
STARTS_WITH_SIZE(tnd_host_api);
STARTS_WITH_SIZE(tnd_lifecycle_v0);
STARTS_WITH_SIZE(tnd_provider);
STARTS_WITH_SIZE(tnd_plugin_desc);
STARTS_WITH_SIZE(tnd_request_ctx);
STARTS_WITH_SIZE(tnd_http_req);
STARTS_WITH_SIZE(tnd_admit_info);
STARTS_WITH_SIZE(tnd_admit_verdict);
STARTS_WITH_SIZE(tnd_usage);
STARTS_WITH_SIZE(tnd_admission_v1);
STARTS_WITH_SIZE(tnd_events_v1);
STARTS_WITH_SIZE(tnd_model_source_v1);
STARTS_WITH_SIZE(tnd_tuning_v1);
STARTS_WITH_SIZE(tnd_op_query);
STARTS_WITH_SIZE(tnd_kernels_v1);
STARTS_WITH_SIZE(tnd_pool_desc);
STARTS_WITH_SIZE(tnd_pool_usage);
STARTS_WITH_SIZE(tnd_allocator_v1);
STARTS_WITH_SIZE(tnd_comm_desc);
STARTS_WITH_SIZE(tnd_ep_exchange);
STARTS_WITH_SIZE(tnd_comm_v1);
STARTS_WITH_SIZE(tnd_route_query);
STARTS_WITH_SIZE(tnd_route_decision);
STARTS_WITH_SIZE(tnd_routing_v1);
STARTS_WITH_SIZE(tnd_block_query);
STARTS_WITH_SIZE(tnd_fused_block_v1);
STARTS_WITH_SIZE(tnd_control_host_v0);
STARTS_WITH_SIZE(tnd_control_v0);
STARTS_WITH_SIZE(tnd_token_policy_v0);
STARTS_WITH_SIZE(tnd_stream_verdict);
STARTS_WITH_SIZE(tnd_stream_filter_v0);
STARTS_WITH_SIZE(tnd_kv_lifecycle_v0);
STARTS_WITH_SIZE(tnd_channel_info);
STARTS_WITH_SIZE(tnd_channel_security_v0);
STARTS_WITH_SIZE(tnd_sched_rows);
STARTS_WITH_SIZE(tnd_sched_out);
STARTS_WITH_SIZE(tnd_scheduling_v0);
STARTS_WITH_SIZE(tnd_kv_tier_step);
STARTS_WITH_SIZE(tnd_kv_tier_v0);
#undef STARTS_WITH_SIZE

// The flag halves: identity owns the low 16 bits, the engine the high.
TEST(PluginAbi, RequestFlagsSplitIdentityAndEngineHalves) {
  EXPECT_EQ(TND_REQ_IDENTITY_MASK & TND_REQ_ENGINE_MASK, 0u);
  EXPECT_EQ(TND_REQ_IDENTITY_MASK | TND_REQ_ENGINE_MASK, 0xFFFFFFFFu);
  for (uint32_t bit : {TND_REQ_HAS_TOKEN_POLICY, TND_REQ_AUDIT, TND_REQ_NO_RETAIN,
                       TND_REQ_TRUSTED_ROUTER})
    EXPECT_EQ(bit & TND_REQ_ENGINE_MASK, 0u) << "identity bit in the engine half: " << bit;
  EXPECT_EQ(TND_REQ_DETERMINISTIC & TND_REQ_IDENTITY_MASK, 0u)
      << "TND_REQ_DETERMINISTIC must sit in the engine half";
  // A zero context is today's behaviour.
  tnd_request_ctx ctx{};
  EXPECT_EQ(ctx.priority, 0);
  EXPECT_EQ(ctx.deadline_ns, 0u);
}

// The most restrictive verdict wins, so the order of the values is the ABI
// reject > shed > queue > hold > degrade > admit.
TEST(PluginAbi, AdmissionVerdictsOrderMostRestrictiveHighest) {
  const uint32_t order[] = {TND_ADMIT_ADMIT, TND_ADMIT_DEGRADE, TND_ADMIT_HOLD,
                            TND_ADMIT_QUEUE, TND_ADMIT_SHED,    TND_ADMIT_REJECT};
  for (size_t i = 1; i < sizeof(order) / sizeof(order[0]); ++i)
    EXPECT_LT(order[i - 1], order[i]);
  EXPECT_LT(TND_ADMIT_STAGE_IDENTITY, TND_ADMIT_STAGE_QUOTA);
  EXPECT_LT(TND_ADMIT_STAGE_QUOTA, TND_ADMIT_STAGE_CAPACITY);
}

// Each class uses exactly one queue, so one seq order exists per class and a gap
// means a loss. Only the lossy ring belongs to the driver thread: usage, fault,
// security and admin events are written off it (plan A29).
TEST(PluginAbi, EachEventClassUsesOneQueueAndTheDriverWritesOperationsOnly) {
  EXPECT_EQ(TND_EV_CLASS_QUEUE(TND_EV_OPERATIONS), TND_EV_QUEUE_LOSSY);
  for (uint32_t cls : {TND_EV_SECURITY, TND_EV_ADMIN, TND_EV_USAGE, TND_EV_FAULT})
    EXPECT_EQ(TND_EV_CLASS_QUEUE(cls), TND_EV_QUEUE_NO_LOSS) << "class " << cls;
  // Index 0 and the reserved KV class have no v1.0 queue; neither has an unknown id.
  for (uint32_t cls : {0u, TND_EV_KV, TND_EV_N_CLASSES, 255u})
    EXPECT_EQ(TND_EV_CLASS_QUEUE(cls), TND_EV_QUEUE_NONE) << "class " << cls;

  uint32_t on_driver = 0;
  for (uint32_t cls = 0; cls < TND_EV_N_CLASSES; ++cls)
    if (TND_EV_CLASS_ON_DRIVER_THREAD(cls)) on_driver |= TND_EV_SUBSCRIBE(cls);
  EXPECT_EQ(on_driver, TND_EV_SUBSCRIBE(TND_EV_OPERATIONS))
      << "the driver thread writes the operations class and no other";

  // Every code this header set defines sits in a class that has a queue, and the
  // two billing and fault codes are on the no-loss queue.
  for (uint32_t kind : {TND_EV_OP_START, TND_EV_OP_FIRST_TOKEN, TND_EV_OP_FINISH,
                        TND_EV_OP_PREEMPT})
    EXPECT_EQ(TND_EV_CLASS_QUEUE(TND_EV_CLASS(kind)), TND_EV_QUEUE_LOSSY);
  for (uint32_t kind : {TND_EV_USAGE_RECORD, TND_EV_FAULT_REPORT, TND_EV_SEC_ADMIT_REJECT,
                        TND_EV_ADMIN_CACHE_RESET, TND_EV_ADMIN_MODEL_OPEN}) {
    EXPECT_EQ(TND_EV_CLASS_QUEUE(TND_EV_CLASS(kind)), TND_EV_QUEUE_NO_LOSS);
    EXPECT_FALSE(TND_EV_CLASS_ON_DRIVER_THREAD(TND_EV_CLASS(kind)));
  }
  // No operations code is a fault any more: code 5 of that class is retired.
  EXPECT_NE(TND_EV_FAULT_REPORT, TND_EV_MAKE(TND_EV_OPERATIONS, 5u));
}

// The two workspace calls take (device, pool, bytes) and (device, pool, p), in
// that order (plan A28). `tnd_pool` and `size_t` are the same type on
// LP64, so the PIN_CALL lines above cannot tell (device, pool, bytes) from
// (device, bytes, pool). This test can: the C99 plugin's `init` calls a host
// that records what arrives in each position, with three different values.
namespace {
struct WorkspaceCalls {
  int allocs = 0, frees = 0;
  int32_t alloc_device = -1, free_device = -1;
  tnd_pool alloc_pool = ~tnd_pool{0}, free_pool = ~tnd_pool{0};
  size_t alloc_bytes = 0;
  void *freed = nullptr;
  char block[8] = {};
};
WorkspaceCalls g_ws;
tnd_status record_workspace_alloc(int32_t device, tnd_pool pool, size_t bytes, void **out) {
  ++g_ws.allocs;
  g_ws.alloc_device = device;
  g_ws.alloc_pool = pool;
  g_ws.alloc_bytes = bytes;
  *out = g_ws.block;
  return TND_OK;
}
void record_workspace_free(int32_t device, tnd_pool pool, void *p) {
  ++g_ws.frees;
  g_ws.free_device = device;
  g_ws.free_pool = pool;
  g_ws.freed = p;
}
}  // namespace

// The body is a function so the core-set test AC99PluginDescribesEveryKind runs
// it too: nothing at compile time can catch a swap of `pool` and `bytes`.
static void ExpectWorkspaceCallsCarryDeviceThenPoolThenBytes() {
  g_ws = WorkspaceCalls{};
  tnd_host_api host{};
  host.struct_size = sizeof host;
  host.abi_major = TND_PLUGIN_ABI_MAJOR;
  host.abi_minor = TND_PLUGIN_ABI_MINOR;
  host.workspace_alloc = record_workspace_alloc;
  host.workspace_free = record_workspace_free;

  const tnd_plugin_desc *d = tnd_test_null_plugin_get_v1();
  void *ctx = reinterpret_cast<void *>(1);
  char why[32] = "";
  ASSERT_EQ(d->init(&host, &ctx, why, sizeof why), TND_OK);

  // The plugin asks for 5 bytes of device 2 from the host's default pool (0).
  ASSERT_EQ(g_ws.allocs, 1);
  EXPECT_EQ(g_ws.alloc_device, 2);
  EXPECT_EQ(g_ws.alloc_pool, TND_POOL_HOST_DEFAULT) << "the second argument is the pool";
  EXPECT_EQ(g_ws.alloc_bytes, 5u) << "the third argument is the byte count";
  // It frees what it got, with the same device and pool.
  ASSERT_EQ(g_ws.frees, 1);
  EXPECT_EQ(g_ws.free_device, 2);
  EXPECT_EQ(g_ws.free_pool, TND_POOL_HOST_DEFAULT);
  EXPECT_EQ(g_ws.freed, static_cast<void *>(g_ws.block));

  // A host with no workspace calls (a NULL table too) is not called.
  g_ws = WorkspaceCalls{};
  EXPECT_EQ(d->init(nullptr, &ctx, why, sizeof why), TND_OK);
  EXPECT_EQ(g_ws.allocs + g_ws.frees, 0);
}

TEST(PluginAbi, WorkspaceCallsCarryDeviceThenPoolThenBytes) {
  ExpectWorkspaceCallsCarryDeviceThenPoolThenBytes();
}

// `drain_period_steps` is the provider's number, and it multiplies two engine
// allocations. The host sizes with tnd_events_drain_period_used(): 0 is refused,
// and the period is capped at the steps that admit one full waiting queue
// (plan A33).
static void ExpectTheDrainPeriodIsBoundedByTheRunningConfig(uint32_t null_plugin_period) {
  // 0 has no meaning: the host refuses the provider, whatever the config.
  EXPECT_EQ(tnd_events_drain_period_used(0u, 1024u, 8u), 0u);
  EXPECT_EQ(tnd_events_drain_period_used(0u, 0u, 0u), 0u);
  // A period at or under the cap is used as asked. The cap is ceil(1024 / 8) = 128.
  EXPECT_EQ(tnd_events_drain_period_used(1u, 1024u, 8u), 1u);
  EXPECT_EQ(tnd_events_drain_period_used(128u, 1024u, 8u), 128u);
  // A larger one is capped, so the product with a per-step bound cannot overflow
  // or ask for more than the running config allows.
  EXPECT_EQ(tnd_events_drain_period_used(129u, 1024u, 8u), 128u);
  EXPECT_EQ(tnd_events_drain_period_used(0xFFFFFFFFu, 1024u, 8u), 128u);
  EXPECT_EQ(tnd_events_drain_period_used(0xFFFFFFFFu, 1025u, 8u), 129u) << "the cap rounds up";
  EXPECT_EQ(tnd_events_drain_period_used(0xFFFFFFFFu, 0xFFFFFFFFu, 1u), 0xFFFFFFFFu);
  // The cap is at least 1: a config with no waiting queue, or no per-step
  // admission cap, still lets a provider that pumps every step load.
  EXPECT_EQ(tnd_events_drain_period_used(7u, 0u, 8u), 1u);
  EXPECT_EQ(tnd_events_drain_period_used(7u, 8u, 8u), 1u);
  EXPECT_EQ(tnd_events_drain_period_used(7u, 1024u, 0u), 1u);
  // The C99 null plugin's own table passes the rule at any config.
  EXPECT_EQ(tnd_events_drain_period_used(null_plugin_period, 0u, 0u), 1u);
}

// TUNING and FUSED_BLOCK pass JSON. Every payload carries a required top-level
// "schema" key with the id its call names (plan A30).
TEST(PluginAbi, JsonPayloadsCarryARequiredSchemaKey) {
  // The six ids are the ABI: a provider compares against these bytes.
  EXPECT_STREQ(TND_JSON_SCHEMA_KEY, "schema");
  EXPECT_STREQ(TND_SCHEMA_TUNING_NODE, "tnd.tuning.node.v1");
  EXPECT_STREQ(TND_SCHEMA_TUNING_MODEL, "tnd.tuning.model.v1");
  EXPECT_STREQ(TND_SCHEMA_TUNING_PLAN, "tnd.tuning.plan.v1");
  EXPECT_STREQ(TND_SCHEMA_TUNING_WINDOW, "tnd.tuning.window.v1");
  EXPECT_STREQ(TND_SCHEMA_TUNING_ACTIONS, "tnd.tuning.actions.v1");
  EXPECT_STREQ(TND_SCHEMA_FUSED_BLOCK_SHAPE, "tnd.fused_block.shape.v1");

  const char *plan = TND_SCHEMA_TUNING_PLAN;
  // Present: first, last, after nested values, with white space.
  EXPECT_EQ(tnd_json_schema_check(R"({"schema":"tnd.tuning.plan.v1","profile":"x"})", plan), TND_OK);
  EXPECT_EQ(tnd_json_schema_check(
                R"( { "args" : ["--a", "}"], "env": {"schema": "inner", "k": [1, {"z": "]"}]},
                      "n": -1.5e3, "ok": true, "s": "a\"b,}", "schema" : "tnd.tuning.plan.v1" } )",
                plan),
            TND_OK);
  // Append-only keys: a key this reader has never seen does not change the answer.
  EXPECT_EQ(tnd_json_schema_check(R"({"added_in_v1_7":{"x":1},"schema":"tnd.tuning.plan.v1"})", plan),
            TND_OK);
  // Another id: a schema this reader does not speak.
  EXPECT_EQ(tnd_json_schema_check(R"({"schema":"tnd.tuning.plan.v2"})", plan), TND_E_UNSUPPORTED);
  EXPECT_EQ(tnd_json_schema_check(R"({"schema":"tnd.tuning.plan.v"})", plan), TND_E_UNSUPPORTED);
  EXPECT_EQ(tnd_json_schema_check(R"({"schema":"tnd.tuning.actions.v1"})", plan), TND_E_UNSUPPORTED);
  // Required: missing, nested only, not a string, not an object, cut short.
  EXPECT_EQ(tnd_json_schema_check(R"({})", plan), TND_E_INVALID);
  EXPECT_EQ(tnd_json_schema_check(R"({"profile":"x"})", plan), TND_E_INVALID);
  EXPECT_EQ(tnd_json_schema_check(R"({"env":{"schema":"tnd.tuning.plan.v1"}})", plan), TND_E_INVALID);
  EXPECT_EQ(tnd_json_schema_check(R"({"schema":1})", plan), TND_E_INVALID);
  EXPECT_EQ(tnd_json_schema_check(R"({"schemas":"tnd.tuning.plan.v1"})", plan), TND_E_INVALID);
  EXPECT_EQ(tnd_json_schema_check(R"(["schema","tnd.tuning.plan.v1"])", plan), TND_E_INVALID);
  EXPECT_EQ(tnd_json_schema_check(R"({"a":[1,2)", plan), TND_E_INVALID);
  EXPECT_EQ(tnd_json_schema_check(R"({"a":"unterminated)", plan), TND_E_INVALID);
  EXPECT_EQ(tnd_json_schema_check(R"({"schema":"tnd.tuning.plan.v1)", plan), TND_E_INVALID);
  // Exactly once: two top-level "schema" keys are invalid in either order, and
  // when both hold the right id. A parser that keeps the last of two equal keys
  // (nlohmann, Python json) would otherwise read an id the check never saw.
  EXPECT_EQ(tnd_json_schema_check(R"({"schema":"tnd.tuning.plan.v1","schema":"evil.v9"})", plan),
            TND_E_INVALID);
  EXPECT_EQ(tnd_json_schema_check(R"({"schema":"evil.v9","schema":"tnd.tuning.plan.v1"})", plan),
            TND_E_INVALID);
  EXPECT_EQ(tnd_json_schema_check(
                R"({"schema":"tnd.tuning.plan.v1","k":{"schema":"inner"},"schema":"tnd.tuning.plan.v1"})",
                plan),
            TND_E_INVALID);
  // One spelling per key: an escaped top-level key or id is invalid, so a second
  // "schema" cannot hide as "sch\u0065ma". Escapes inside other values are fine.
  EXPECT_EQ(tnd_json_schema_check(R"({"schema":"tnd.tuning.plan.v1","sch\u0065ma":"evil.v9"})", plan),
            TND_E_INVALID);
  EXPECT_EQ(tnd_json_schema_check(R"({"schema":"tnd.tuning.plan.v\u0031"})", plan), TND_E_INVALID);
  EXPECT_EQ(tnd_json_schema_check(R"({"schema":"tnd.tuning.plan.v1","s":"a\u0062\\"})", plan), TND_OK);
  // The whole top level is read: an object that never closes, a ']' in place of
  // the closing brace, and text after the object are invalid even with the id.
  EXPECT_EQ(tnd_json_schema_check(R"({"schema":"tnd.tuning.plan.v1")", plan), TND_E_INVALID);
  EXPECT_EQ(tnd_json_schema_check(R"({"schema":"tnd.tuning.plan.v1","a":1)", plan), TND_E_INVALID);
  EXPECT_EQ(tnd_json_schema_check(R"({"schema":"tnd.tuning.plan.v1","a":1])", plan), TND_E_INVALID);
  EXPECT_EQ(tnd_json_schema_check(R"({"schema":"tnd.tuning.plan.v1"} x)", plan), TND_E_INVALID);
  EXPECT_EQ(tnd_json_schema_check(R"({"schema":"tnd.tuning.plan.v1"}{"schema":"evil.v9"})", plan),
            TND_E_INVALID);
  EXPECT_EQ(tnd_json_schema_check(R"({"schema":"tnd.tuning.plan.v1" "a":1})", plan), TND_E_INVALID);
  EXPECT_EQ(tnd_json_schema_check("{\"schema\":\"tnd.tuning.plan.v1\"} \n", plan), TND_OK);
  EXPECT_EQ(tnd_json_schema_check("", plan), TND_E_INVALID);
  EXPECT_EQ(tnd_json_schema_check(nullptr, plan), TND_E_INVALID);
  EXPECT_EQ(tnd_json_schema_check(R"({"schema":"x"})", nullptr), TND_E_INVALID);

  // The C99 plugin runs the same check on what the engine hands it.
  const tnd_plugin_desc *d = tnd_test_null_plugin_get_v1();
  const auto *tuning = static_cast<const tnd_tuning_v1 *>(tnd_provider_at(d, 0)->vtable);
  char out[64];
  size_t len = 0;
  EXPECT_EQ(tuning->resolve_plan(nullptr, R"({"gpu":"H100","schema":"tnd.tuning.node.v1"})",
                                 R"({"schema":"tnd.tuning.model.v1"})", out, sizeof out, &len),
            TND_OK);
  EXPECT_EQ(len, std::strlen(out));
  EXPECT_EQ(tnd_json_schema_check(out, TND_SCHEMA_TUNING_PLAN), TND_OK);
  // An input with no schema, or the wrong one: the provider steps aside.
  EXPECT_EQ(tuning->resolve_plan(nullptr, R"({"gpu":"H100"})",
                                 R"({"schema":"tnd.tuning.model.v1"})", out, sizeof out, &len),
            TND_E_UNSUPPORTED);
  EXPECT_EQ(tuning->resolve_plan(nullptr, R"({"schema":"tnd.tuning.node.v1"})",
                                 R"({"schema":"tnd.tuning.node.v1"})", out, sizeof out, &len),
            TND_E_UNSUPPORTED);
  // A buffer too small: TND_E_INVALID, and *len says what the plan needs.
  char tiny[4];
  EXPECT_EQ(tuning->resolve_plan(nullptr, R"({"schema":"tnd.tuning.node.v1"})",
                                 R"({"schema":"tnd.tuning.model.v1"})", tiny, sizeof tiny, &len),
            TND_E_INVALID);
  EXPECT_GE(len, sizeof tiny);

  const tnd_provider *fbp = tnd_provider_at(d, 5);
  ASSERT_EQ(fbp->kind, TND_KIND_FUSED_BLOCK);
  const auto *fused = static_cast<const tnd_fused_block_v1 *>(fbp->vtable);
  tnd_block_query q{};
  q.struct_size = sizeof q;
  char why[96];
  q.shape_json = R"({"dim":4096,"schema":"tnd.fused_block.shape.v1"})";
  EXPECT_GT(fused->supports(nullptr, &q, why, sizeof why), 0);
  q.shape_json = R"({"dim":4096})";
  EXPECT_EQ(fused->supports(nullptr, &q, why, sizeof why), 0);
  EXPECT_NE(std::string(why).find("schema"), std::string::npos) << why;
}

// A host built from a later header set may pass wider array elements. The
// accessors step by the host's stride, so a provider built against v1.0 still
// reads every element's v1.0 fields (plan A22).
TEST(PluginAbi, ArrayElementsAreReadByTheHostsStride) {
  const uint32_t header_stride = sizeof(tnd_http_header) + 16; // a host with 16 more bytes
  std::vector<unsigned char> headers(3 * header_stride, 0xEE);
  const char *names[3] = {"a", "bb", "ccc"};
  for (uint32_t i = 0; i < 3; ++i) {
    tnd_http_header h{names[i], "v", i + 1, 1};
    std::memcpy(headers.data() + i * header_stride, &h, sizeof h);
  }
  tnd_http_req req{};
  req.struct_size = sizeof req;
  req.n_headers = 3;
  req.headers = reinterpret_cast<const tnd_http_header *>(headers.data());
  req.header_stride = header_stride;
  for (uint32_t i = 0; i < 3; ++i) {
    const tnd_http_header *h = tnd_http_header_at(&req, i);
    EXPECT_EQ(h->name, names[i]);
    EXPECT_EQ(h->name_len, i + 1);
  }

  const uint32_t event_stride = sizeof(tnd_event) + 32;
  std::vector<unsigned char> events(4 * event_stride, 0xEE);
  for (uint32_t i = 0; i < 4; ++i) {
    tnd_event e{};
    e.kind = TND_EV_OP_FINISH;
    e.seq = 100 + i;
    std::memcpy(events.data() + i * event_stride, &e, sizeof e);
  }
  const auto *ev = reinterpret_cast<const tnd_event *>(events.data());
  for (uint32_t i = 0; i < 4; ++i) {
    EXPECT_EQ(tnd_event_at(ev, event_stride, i)->seq, 100u + i);
    EXPECT_EQ(tnd_event_at(ev, event_stride, i)->kind, TND_EV_OP_FINISH);
  }
  // With the host's own v1.0 stride the accessor is plain indexing.
  tnd_event plain[2] = {};
  EXPECT_EQ(tnd_event_at(plain, sizeof(tnd_event), 1), &plain[1]);
}

// The provider array runs from the plugin to the host. A plugin built from a
// later header set may list wider tnd_provider elements; the host steps by the
// first element's struct_size, so it still reads each one's v1.0 fields.
TEST(PluginAbi, ProvidersAreReadByThePluginsStride) {
  struct WideProvider { // tnd_provider as a later minor might grow it
    tnd_provider v1;
    uint64_t appended;
  };
  static_assert(offsetof(WideProvider, v1) == 0, "the v1.0 fields come first");
  WideProvider wide[3] = {};
  const char *names[3] = {"t.a", "t.b", "t.c"};
  for (uint32_t i = 0; i < 3; ++i) {
    wide[i].v1.struct_size = sizeof(WideProvider);
    wide[i].v1.kind = TND_KIND_TUNING + i;
    wide[i].v1.name = names[i];
    wide[i].appended = ~0ull; // a v1.0 host that indexed by its own sizeof would read this
  }
  tnd_plugin_desc d = {};
  d.struct_size = sizeof d;
  d.n_providers = 3;
  d.providers = &wide[0].v1;
  ASSERT_NE(sizeof(WideProvider), sizeof(tnd_provider));
  for (uint32_t i = 0; i < 3; ++i) {
    const tnd_provider *p = tnd_provider_at(&d, i);
    EXPECT_EQ(static_cast<const void *>(p), static_cast<const void *>(&wide[i]));
    EXPECT_EQ(p->kind, TND_KIND_TUNING + i);
    EXPECT_STREQ(p->name, names[i]);
  }
  // With the host's own v1.0 size the accessor is plain indexing.
  tnd_provider plain[2] = {};
  plain[0].struct_size = plain[1].struct_size = sizeof(tnd_provider);
  d.n_providers = 2;
  d.providers = plain;
  EXPECT_EQ(tnd_provider_at(&d, 1), &plain[1]);
}

// A plain-C99 plugin (tests/plugin_abi_null_plugin.c) fills one table of every
// kind, and the descriptor reads back intact across the C/C++ boundary.
TEST(PluginAbi, AC99PluginDescribesEveryKind) {
  const tnd_plugin_desc *d = tnd_test_null_plugin_get_v1();
  ASSERT_NE(d, nullptr);
  EXPECT_EQ(d->struct_size, sizeof(tnd_plugin_desc));
  EXPECT_EQ(d->abi_major, TND_PLUGIN_ABI_MAJOR);
  ASSERT_EQ(d->n_providers, 16u);
  std::set<uint32_t> kinds;
  for (uint32_t i = 0; i < d->n_providers; ++i) {
    const tnd_provider &p = *tnd_provider_at(d, i);
    EXPECT_EQ(p.struct_size, sizeof(tnd_provider));
    EXPECT_GE(p.kind, TND_KIND_TUNING);
    EXPECT_LT(p.kind, TND_KIND_COUNT);
    EXPECT_NE(p.vtable, nullptr);
    // Every table's first word is its own size.
    EXPECT_GT(*static_cast<const uint32_t *>(p.vtable), 0u);
    kinds.insert(p.kind);
  }
  EXPECT_EQ(kinds.size(), 16u) << "one provider per kind, KV_TRANSFER reserved";

  // The model source refuses: a status that fails the load.
  const tnd_provider *msp = tnd_provider_at(d, 9);
  ASSERT_EQ(msp->kind, TND_KIND_MODEL_SOURCE);
  const auto *ms = static_cast<const tnd_model_source_v1 *>(msp->vtable);
  char root[64], why[64];
  void *model = reinterpret_cast<void *>(1);
  EXPECT_EQ(ms->open(nullptr, "org/model", "", root, sizeof root, &model, why, sizeof why),
            TND_E_DENIED);
  EXPECT_EQ(model, nullptr);

  // Two frozen rules that only a call that runs can pin. This test is in the
  // core set (tests/CORE_SET.json), so they run on every merge.
  ExpectWorkspaceCallsCarryDeviceThenPoolThenBytes();
  const tnd_provider *evp = nullptr;
  for (uint32_t i = 0; i < d->n_providers; ++i)
    if (tnd_provider_at(d, i)->kind == TND_KIND_EVENTS) evp = tnd_provider_at(d, i);
  ASSERT_NE(evp, nullptr);
  ExpectTheDrainPeriodIsBoundedByTheRunningConfig(
      static_cast<const tnd_events_v1 *>(evp->vtable)->drain_period_steps);
}
