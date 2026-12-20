#pragma once

// The data an auto-configuration decision is made from, and the plan it makes.
//
// `tnd-serve` (csrc/serve_auto/tnd_serve_main.cpp) probes the node, reads the
// checkpoint's config.json, picks the model's serving profile (a JSON file under
// csrc/serve_auto/profiles/, installed to /usr/share/tnd/serving-profiles/) and
// resolves one ServingPlan. Everything here is plain data: no CUDA context, no
// torch, no Python. This is the C++ launcher behind tnd-serve.

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace tnd::serve_auto {

// One GPU this process can see.
struct GpuInfo {
  std::string name;
  uint64_t memory_bytes = 0;
  int cc_major = 0;  // compute capability; 0.0 when unknown
  int cc_minor = 0;
  // NVLink links in the active state (NVML nvmlDeviceGetNvLinkState == 1), counted over link
  // indices 0.. until NVML stops answering. 0 is a card with no NVLink (a PCIe part). -1 is
  // unknown: NVML lacks the call, or the call failed for a reason other than "not supported".
  // Last member, so the aggregate initialisers `{name, memory, cc_major, cc_minor}` stay valid.
  int nvlink_active_links = -1;
};

// What the environment offers: the visible GPUs, the host memory, and the driver. No serving-profile
// rule reads the driver fields or `nvlink_active_links`: no measurement is tied to a driver yet.
// `tnd-serve` records them in the `auto-config: node` line so a run's log says what it ran on.
struct NodeProbe {
  std::vector<GpuInfo> gpus;
  std::optional<uint64_t> host_mem_available_bytes;
  std::optional<std::string> driver_version;  // NVML nvmlSystemGetDriverVersion, e.g. "580.95.05"
  std::optional<int> cuda_driver_version;     // NVML nvmlSystemGetCudaDriverVersion, e.g. 13000

  int gpu_count() const { return static_cast<int>(gpus.size()); }

  // `b300`, `b200`, `h200`, `h100`, `none` or `other`. The name decides first:
  // a B300 and a B200 differ in memory and measured layout while both report
  // sm_100-class capabilities on some drivers. sm_103 alone also means B300.
  // GH200 is `other` (no profile row yet). A compute-capability-9 card whose name
  // says neither H100 nor H200 is split by memory: >= 100 GiB is `h200`.
  // GPUs of two families (an H100 beside an H200) are `other`: every profile row was
  // written for one family, so a mixed node gets none of them. Before 2026-12-16 the
  // first GPU alone decided (audit AC-8).
  std::string gpu_family() const;
  // True when there is a GPU and every visible GPU's own family (the per-GPU rule above) is one
  // of `families`. An H100 beside an H200 is `other` to gpu_family() but passes this test for
  // {h100, h200}: the profile rows written for datacenter cards keep a mixed datacenter rig.
  bool every_gpu_family_in(const std::vector<std::string> &families) const;

  // The visible GPU with the least memory (the first of them on a tie); nullptr with no GPU.
  // The replicas decisions read it: a replicas plan puts a copy on every visible GPU, so every
  // copy must fit the smallest. Before 2026-12-16 the first GPU decided, so a 5090 beside an
  // 8 GB card planned replicas the 8 GB copy could not hold (audit AC-8). A single process runs
  // on the first visible GPU (cuda:0), so its fit check reads `gpus.front()` instead.
  const GpuInfo *smallest_gpu() const;
  // The smallest GPU's memory; 0 when there is no GPU or any GPU's memory is unknown.
  uint64_t min_gpu_memory_bytes() const;
  // True when two visible GPUs differ in name or memory.
  bool gpus_differ() const;

  // "4x NVIDIA B200 (sm_100, 179 GiB, NVLink 18 links), host 1500 GiB available, driver 580.95.05,
  // CUDA 13.0". The GPU part describes the first GPU. The NVLink, driver and CUDA fields appear
  // only when known: an unknown field is left out, never printed as 0 or "?". When the GPUs
  // differ, "; smallest <name> (<N> GiB)" follows the GPU part.
  std::string describe() const;
};

// An NVML CUDA driver version as "<major>.<minor>": 13000 -> "13.0", 12080 -> "12.8". NVML encodes
// it as 1000 * major + 10 * minor.
std::string cuda_version_text(int version);

// What the checkpoint's config.json says.
struct ModelFacts {
  std::string model;
  std::string model_type;  // lower-cased
  std::vector<std::string> architectures;
  // Routed experts, from `n_routed_experts`, `num_local_experts` or `num_experts`.
  std::optional<int> n_routed_experts;
  bool has_compress_ratios = false;
  // Weight bytes counted from the config alone: layers x (attention + gated MLP) + the
  // embedding (twice when untied). A MoE named by `num_local_experts` / `num_experts` counts
  // its experts instead of one MLP, at the bytes its quantization_config implies (mxfp4,
  // fp8, else 16-bit). 0 when a field the count needs is missing. It is an estimate for
  // "does this fit one GPU", not for sizing a pool.
  uint64_t approx_weight_bytes = 0;
  // The quantization_config the loader reads (python/tnd/model_loader.py:_checkpoint_quant_config):
  // the top level's when it is a non-empty object, else text_config's. `checkpoint_quant` is its
  // quant_method as written ("unknown" when it has none); empty when the checkpoint declares none.
  std::string checkpoint_quant;
  // False when `checkpoint_quant` names a weight layout the loader cannot read. The loader reads
  // none, quant_method "fp8", and compressed-tensors pack-quantized 4-bit symmetric group
  // (python/tnd/quant/compressed_tensors.py:parse_pack_quantized_config). It refuses everything
  // else, mxfp4 included, before loading a weight. True when the config is unread or declares none.
  bool checkpoint_quant_readable = true;
  bool config_read = false;  // false: config.json could not be read

  // The weights behind approx_weight_bytes, counted as weights (not bytes) in three groups,
  // because each group is held at its own precision:
  //   expert_weights  routed experts (a MoE named by num_local_experts / num_experts);
  //   linear_weights  attention and dense MLP projections (what a block-FP8 checkpoint stores fp8);
  //   wide_weights    embeddings and the router, which every checkpoint keeps 16-bit.
  // All 0 when approx_weight_bytes is 0.
  double expert_weights = 0;
  double linear_weights = 0;
  double wide_weights = 0;
  // KV bytes per token at 16 bits: 2 (K and V) x kv heads x head_dim x 2 B x the layers that
  // hold KV in the block pool (only the `full_attention` entries of `layer_types` when the
  // config lists them; gpt-oss's window layers keep theirs in a ring outside the pool; a
  // Qwen3.5/3.6 hybrid's linear layers keep a per-request state instead, below). 0 when the
  // cache is not plain per-layer K/V: MLA (`kv_lora_rank`), DeepSeek-V4 compression
  // (`compress_ratios`), a linear-attention hybrid whose `linear_*` fields are missing, or a
  // missing field.
  uint64_t kv_bytes_per_token = 0;
  // A Qwen3.5/3.6 hybrid (`layer_types` names `linear_attention`): the bytes one request slot
  // holds across every linear layer, the rule of
  // python/tnd/models/qwen3_x_moe.py:linear_state_bytes_per_request. Per linear layer: the conv
  // window (conv_dim x kernel, 2 B), the fp32 recurrent state (value heads x key dim x value dim)
  // and a 4 B position. Qwen3.6-35B-A3B: 64,880,760 B (61.9 MiB). 0 for every other model.
  uint64_t linear_state_bytes_per_request = 0;
  // The checkpoint is block FP8 in the layout python/tnd/config.py:expert_fp8_resident_for keeps
  // FP8-resident with no flag: quant_method fp8, weight_block_size [128, 128], fmt e4m3 (or
  // unset), scale_fmt unset or float32, and a routed MoE whose hidden and expert widths are
  // multiples of 128.
  bool fp8_block_128_e4m3 = false;

  // The dense geometry tensor parallelism splits (python/tnd/config.py:tp_shard_dims reads the same
  // fields). 0 when config.json lacks the field. `num_key_value_heads` falls back to the query heads
  // and `intermediate_size` to 4 x hidden, as the weight count does.
  int num_attention_heads = 0;
  int num_key_value_heads = 0;
  long long intermediate_size = 0;

  // How tnd.serve will hold the weights and the KV cache. Not read from config.json: tnd-serve
  // fills it from the environment and the tnd.serve flags (`load_options_from`).
  struct LoadOptions {
    bool expert_fp8_resident = false;  // TND_EXPERT_FP8_RESIDENT=1 (python/tnd/config.py)
    // TND_EXPERT_FP8_RESIDENT is set and non-empty. Unset, auto-config decides
    // (`experts_fp8_resident`), as python/tnd/config.py:expert_fp8_resident_env does.
    bool expert_fp8_resident_explicit = false;
    bool dense_fp8_resident = false;   // TND_DENSE_FP8_RESIDENT=1 (python/tnd/config.py)
    std::string quantization;          // tnd.serve --quantization (online; empty when unset)
    std::string kv_cache_dtype;        // tnd.serve --kv-cache-dtype (empty when unset)
  } load;
};

// One line of the startup log: what was chosen, and why.
struct Decision {
  std::string key;
  std::string value;
  std::string reason;
  // The run, date and numbers behind the reason. Logged only with TND_AUTOCONFIG_EVIDENCE=1.
  std::string evidence = {};
};

// The configuration one profile resolved for one node.
//
// `layout` is one of:
//   single    one process, one GPU.
//   ep        `groups` expert-parallel groups of `group_size` ranks, one GPU
//             per rank, behind `tnd-node-router --on-dead fail`.
//   replicas  `group_size` independent one-GPU copies behind
//             `tnd-node-router --on-dead reroute`.
//   tp        `groups` tensor-parallel groups of `group_size` ranks. Every rank of a group sees
//             the group's GPUs and binds GPU `rank` (python/tnd/serve.py: set_device(tp_rank));
//             rank 0 schedules and serves HTTP, ranks 1.. replay its steps. One group: rank 0
//             binds the operator's --host/--port and no router runs. Two or more: each group's
//             rank 0 sits behind `tnd-node-router --on-dead fail`.
struct ServingPlan {
  std::string profile;
  std::string layout = "single";
  int group_size = 1;
  int groups = 1;
  // `tnd.serve` flag (without the leading "--") -> value, e.g.
  // "gpu-memory-utilization" -> "0.95". Ordered so the argv is deterministic.
  std::map<std::string, std::string> args;
  std::map<std::string, std::string> env;
  std::vector<Decision> decisions;
  std::optional<std::string> refusal;
  std::string refusal_evidence;  // the refusing rule's evidence, as Decision::evidence

  int gpus_used() const { return layout == "single" ? 1 : group_size * groups; }
  bool needs_group_launch() const {
    return (layout == "ep" || layout == "replicas" || layout == "tp") && gpus_used() > 1;
  }
  void decide(std::string key, std::string value, std::string reason, std::string evidence = {}) {
    decisions.push_back({std::move(key), std::move(value), std::move(reason), std::move(evidence)});
  }
};

}  // namespace tnd::serve_auto
