// builtins.cpp -- one builtin row per kind.
//
// A builtin has no call table. Its row names the code that runs today, so the
// provider table an operator reads says where each kind's behaviour lives. Only
// MODEL_SOURCE and CHANNEL_SECURITY (csrc/distributed/channel_hook.h)
// are wired; a plugin provider of an unwired kind is loaded and checked, and its
// row says it is not called.
#include "csrc/plugin_host/host_internal.h"

namespace tnd::plugin_host {
namespace {

constexpr KindInfo kKinds[] = {
    {TND_KIND_TUNING, "tuning", TND_KIND_TUNING_VERSION, sizeof(tnd_tuning_v1), false,
     "builtin.tuning", "serve_auto resolve_plan; the autotune window tick", false},
    {TND_KIND_KERNELS, "kernels", TND_KIND_KERNELS_VERSION, sizeof(tnd_kernels_v1), false,
     "builtin.kernels", "in-tree kernels, FlashInfer, cuBLASLt, DeepGEMM", false},
    {TND_KIND_ALLOCATOR, "allocator", TND_KIND_ALLOCATOR_VERSION, sizeof(tnd_allocator_v1), true,
     "builtin.allocator", "the torch allocator and the VMM arena", false},
    {TND_KIND_COMM, "comm", TND_KIND_COMM_VERSION, sizeof(tnd_comm_v1), true, "builtin.comm",
     "NCCL (tp_nccl, ep_nccl)", false},
    {TND_KIND_ROUTING, "routing", TND_KIND_ROUTING_VERSION, sizeof(tnd_routing_v1), true,
     "builtin.routing", "the tnd-node-router policy", false},
    {TND_KIND_FUSED_BLOCK, "fused_block", TND_KIND_FUSED_BLOCK_VERSION, sizeof(tnd_fused_block_v1),
     false, "builtin.fused_block", "the per-op path and the mega chain", false},
    {TND_KIND_CONTROL, "control", TND_KIND_CONTROL_VERSION, sizeof(tnd_control_v0), true,
     "builtin.control", "none: no knob is read or set at run time", false},
    {TND_KIND_ADMISSION, "admission", TND_KIND_ADMISSION_VERSION, sizeof(tnd_admission_v1), false,
     "builtin.admission", "admit all, then the deadline refusal", true},
    {TND_KIND_EVENTS, "events", TND_KIND_EVENTS_VERSION, sizeof(tnd_events_v1), false,
     "builtin.events", "no event is written", false},
    {TND_KIND_MODEL_SOURCE, "model_source", TND_KIND_MODEL_SOURCE_VERSION,
     sizeof(tnd_model_source_v1), true, "builtin.model_source",
     "local directory, Hugging Face cache or download", true},
    {TND_KIND_TOKEN_POLICY, "token_policy", TND_KIND_TOKEN_POLICY_VERSION,
     sizeof(tnd_token_policy_v0), false, "builtin.token_policy", "the grammar bitmask", false},
    {TND_KIND_STREAM_FILTER, "stream_filter", TND_KIND_STREAM_FILTER_VERSION,
     sizeof(tnd_stream_filter_v0), false, "builtin.stream_filter", "pass-through", false},
    {TND_KIND_KV_LIFECYCLE, "kv_lifecycle", TND_KIND_KV_LIFECYCLE_VERSION,
     sizeof(tnd_kv_lifecycle_v0), true, "builtin.kv_lifecycle", "the free-list pop", false},
    {TND_KIND_CHANNEL_SECURITY, "channel_security", TND_KIND_CHANNEL_SECURITY_VERSION,
     sizeof(tnd_channel_security_v0), true, "builtin.channel_security", "plain rank sockets",
     true},
    {TND_KIND_SCHEDULING, "scheduling", TND_KIND_SCHEDULING_VERSION, sizeof(tnd_scheduling_v0),
     true, "builtin.scheduling", "SchedulerCore::schedule", false},
    {TND_KIND_KV_TIER, "kv_tier", TND_KIND_KV_TIER_VERSION, sizeof(tnd_kv_tier_v0), true,
     "builtin.kv_tier", "the CPU host tier", false},
};
static_assert(sizeof(kKinds) / sizeof(kKinds[0]) == kLastKind - kFirstKind + 1,
              "one row per kind");

}  // namespace

const KindInfo &kind_info(uint32_t kind) { return kKinds[kind - kFirstKind]; }

uint32_t kind_from_name(const std::string &name) {
  for (const KindInfo &k : kKinds)
    if (name == k.name) return k.kind;
  return 0;
}

bool role_hosts(uint32_t role, uint32_t kind) {
  switch (role) {
    case 1u /* TND_PH_ROLE_LAUNCHER */: return kind == TND_KIND_MODEL_SOURCE;
    // The router also runs ADMISSION, for the identity stage only (the loader
    // drops its quota and capacity providers): every route the router answers
    // passes the same identity check as a rank's routes (#1090, #1045 finding).
    case 2u /* TND_PH_ROLE_ROUTER */:
      return kind == TND_KIND_ROUTING || kind == TND_KIND_ADMISSION;
    case 3u /* TND_PH_ROLE_RANK */: return kind != TND_KIND_ROUTING;
    default: return true;
  }
}

}  // namespace tnd::plugin_host
