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
  std::string gpu_family() const;

  // "4x NVIDIA B200 (sm_100, 179 GiB, NVLink 18 links), host 1500 GiB available, driver 580.95.05,
  // CUDA 13.0". The GPU part describes the first GPU. The NVLink, driver and CUDA fields appear
  // only when known: an unknown field is left out, never printed as 0 or "?".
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
    return (layout == "ep" || layout == "replicas") && gpus_used() > 1;
  }
  void decide(std::string key, std::string value, std::string reason, std::string evidence = {}) {
    decisions.push_back({std::move(key), std::move(value), std::move(reason), std::move(evidence)});
  }
};

}  // namespace tnd::serve_auto
