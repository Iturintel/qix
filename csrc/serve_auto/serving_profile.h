#pragma once

// Serving profiles: one JSON file per model architecture.
//
// A profile turns (node, model) into a ServingPlan. Adding a model means adding
// a file to csrc/serve_auto/profiles/ (installed to
// /usr/share/tnd/serving-profiles/) and a test; this code does not change.
//
// File format (every key is checked; an unknown key is a load error):
//
//   {
//     "name": "deepseek-v4-flash",
//     "description": "text",           for the reader; never logged
//     "evidence": "text",              optional, here and beside every "reason" or "refuse": the
//                                      runs, dates and numbers behind it. Logged after the reason
//                                      only with TND_AUTOCONFIG_EVIDENCE=1.
//     "match": {                       all present conditions must hold
//       "model_type_prefix": ["deepseek_v4"],      any; or ...
//       "architecture_contains": ["V4"],           ... any architecture contains one
//       "exclude_model_type": ["deepseek_v41"],    none may equal model_type
//       "exclude_architecture": ["DeepseekV41ForCausalLM"],
//       "requires_compress_ratios": true,
//       "n_routed_experts": 256
//     },
//     "refuse_without_gpu": "no GPU is visible to this process",
//     "extra_checkpoint_quant": ["mxfp4"],   quant_method values this profile's models
//                                      load beyond what tnd.serve's loader reads for every
//                                      model (none, fp8, compressed-tensors pack-quantized
//                                      4-bit). Add one in the same change that teaches the
//                                      loader to read it. Default: none.
//     "rules": [                       first rule whose "when" holds decides
//       { "when": {"gpu_family": ["h100","h200"], "every_gpu_family_in": ["h100","h200"],
//                  "gpus": 1, "gpus_min": 2,
//                  "weights_max_gpu_share": 0.6, "copy_fits_smallest_gpu": true},
//         "refuse": "text"                                 -- or --
//         "layout": "single" | "ep" | "replicas" | "tp",
//         "max_group": 4,              ep only: widest group tried
//                                      (tp: the width is `choose_tp_width`'s, at most the GPU count)
//         "reason": "evidence; {gpu_name} and {gpus} are filled in",
//         "args": {"gpu-memory-utilization": "0.95"},      tnd.serve flags
//         "env": {"NAME": "value"},
//         "decisions": [{"key": "...", "value": "...", "reason": "..."}] }
//     ],
//     "notes": [                       logged after the layout, in order
//       { "when": {"layout": ["ep"], "group_size_max": 4},  optional
//         "key": "...", "value": "...", "reason": "..." }
//     ]
//   }
//
// A model no profile matches gets the built-in default: one process, layout
// unchanged.
//
// A plan never launches a model the loader cannot read. When the checkpoint's weights are in a
// layout the loader refuses (an mxfp4 checkpoint of anything but gpt-oss, an awq one), the plan
// keeps the layout it would have chosen and carries a refusal that names the layout. The refusal
// overrides any other: no node fixes it. An mxfp4 gpt-oss is readable since 2026-11-19 (G1a
// step 7); a non-sm_90 GPU is refused by the loader for it, not here.

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "csrc/serve_auto/serve_plan.h"

namespace tnd::serve_auto {

// ModelFacts from a parsed config.json (null when it could not be read). Reads
// the top level and `text_config` (DeepSeek-V4.1 nests its text model there).
ModelFacts facts_from_config(const std::string &model, const nlohmann::json *cfg);

// The refusal text when the loader cannot read this checkpoint's weights, else nothing.
// `extra`: quant_method values the matched profile's models read beyond the loader's general
// set. An unread config.json is never refused here: the loader decides.
std::optional<std::string> checkpoint_refusal(const ModelFacts &facts,
                                              const std::vector<std::string> &extra);

// The load options tnd-serve hands the fit check: TND_EXPERT_FP8_RESIDENT and
// TND_DENSE_FP8_RESIDENT from the environment, --quantization and --kv-cache-dtype from the
// tnd.serve flags.
ModelFacts::LoadOptions load_options_from(const std::vector<std::string> &argv,
                                          const std::function<const char *(const char *)> &getenv_fn);

// Bytes one GPU holds for one whole copy of the weights, at the precision the loader keeps them
// in (an fp8 checkpoint is dequantized to bf16 unless its FP8 residency is on). 0 when unknown:
// no config, a missing field, or a checkpoint quantization this count does not model
// (compressed-tensors). The count leaves out shared experts and dense MoE layers, so it errs low:
// a refusal from it is never caused by an over-count.
uint64_t resident_weight_bytes(const ModelFacts &facts);

// Whether the loader keeps the routed experts FP8-resident, by the rule of
// python/tnd/config.py:expert_fp8_resident_for: TND_EXPERT_FP8_RESIDENT set to 0 or 1 wins;
// unset, a block-FP8 [128, 128] e4m3 checkpoint (`ModelFacts::fp8_block_128_e4m3`) is resident.
bool experts_fp8_resident(const ModelFacts &facts);

// The pre-load fit check's numbers. Each value already exists in the Python engine; these copies
// let the launcher refuse before a rank loads a weight. tests/test_serve_fit_refusal.py checks
// that the two sides still agree.
//   headroom  max(2e9 B, 0.051 x the card): python/tnd/serve.py:_estimate_pool_tokens on the
//             engine-share branch (`ENGINE_SHARE_HEADROOM_FRACTION`, two H100 80 GB starts; UNMEASURED
//             on smaller cards, where the 2e9 B floor binds below 39 GB).
//   min KV    512 blocks (python/tnd/config.py `_AUTO_BLOCKS_FLOOR`) of 16 tokens (`CacheConfig.block_size`).
// The budget is the whole card: on one auto-configured GPU the KV growth keeps no share of it
// free (python/tnd/kv_growth.py:kv_growth_keeps_util_share), the most the engine ever uses. So
// the launcher refuses only what the engine's own estimate would also leave without a pool.
constexpr uint64_t kFitHeadroomFloorBytes = 2000000000ull;
constexpr double kFitHeadroomFraction = 0.051;
constexpr uint64_t kFitMinKvBlocks = 512;
constexpr uint64_t kFitBlockTokens = 16;
//   min state 3 rows of a hybrid's linear state (python/tnd/models/qwen3_x_moe.py
//             `linear_state_store_rows`: at least two request slots, for the two-prompt start-up
//             probe, plus one trash row). The checkpoint planes are sized from the memory left
//             after the state and are not counted, so the check errs low.
constexpr uint64_t kFitMinStateRows = 3;

struct FitCheck {
  bool known = false;  // false: weights, KV size or GPU memory unknown, so nothing was checked
  bool fits = true;
  uint64_t gpu_memory = 0;  // the checked GPU's
  uint64_t weights = 0;     // resident_weight_bytes
  uint64_t headroom = 0;
  uint64_t min_kv = 0;
  uint64_t min_state = 0;  // a hybrid's linear state for kFitMinStateRows rows; 0 otherwise
  uint64_t need = 0;       // weights + headroom + min_kv + min_state
};

// Whether one whole copy of the model, the headroom and the smallest KV pool the engine starts
// with fit `gpu`. ServingProfile::resolve passes the GPU each layout lands on: a single process
// runs on the first visible GPU (cuda:0), and a replicas plan puts a copy on every GPU, so the
// smallest one decides.
FitCheck check_fit(const GpuInfo &gpu, const ModelFacts &facts);

// ---- tensor parallelism (audit AC-3, MC-1(b), MC-2) ----------------------------------------------
//
// Why `width` ranks cannot split this model, or empty when they can. The rule is the one
// python/tnd/config.py:tp_shard_dims enforces at load, so the planner never picks a width the
// loader refuses: the query heads and the dense intermediate must divide by the width, and the KV
// heads must either divide by it or divide it (then each rank holds one KV head, head
// rank * kv / width, and the group holds width / kv copies of each: KV-head replication, vLLM's
// scheme). The vocab never blocks a width: the loader pads it. Empty geometry (a config without
// the fields) blocks every width.
std::string tp_width_blocker(const ModelFacts &facts, int width);

// The fit of one tensor-parallel rank of `width` on `gpu`: weights / width (the attention, the MLP,
// the embedding and the LM head all shard; the norms, which stay whole, are under 0.1% of a
// dense model's bytes), the same headroom as one GPU, and the smallest KV pool the engine starts
// with at this rank's KV heads (kv / width, or one replicated head). `known` false as check_fit.
FitCheck check_tp_fit(const GpuInfo &gpu, const ModelFacts &facts, int width);

struct TpChoice {
  int width = 0;                   // 0: no width splits the model and fits
  FitCheck fit;                    // the chosen width's, on the smallest GPU
  std::vector<std::string> tried;  // "2 (needs 10.80 GB of 17.09 GB)", one per width tried, in order
};

// The narrowest tensor-parallel group that splits the model and fits the smallest visible GPU,
// over widths 2..gpus: powers of two first (2, 4, 8, ...), then the rest in increasing order
// (3, 5, 6, 7, ...). Narrowest, because every rank added to a group adds an all-reduce per layer
// to every step, and on PCIe cards without peer-to-peer that is the step's largest cost
// (UNMEASURED on these cards: no TP run on an RTX, L4 or A100 node exists yet). Powers of two
// first, because they divide every supported model's heads and intermediate size.
TpChoice choose_tp_width(const NodeProbe &node, const ModelFacts &facts);

// `--tensor-parallel-size auto` (audit RT-5): the widest width <= gpus that tp_width_blocker
// accepts; `gpus` when the geometry is unknown (the loader then decides); 1 when no width of 2 or
// more splits the model.
int largest_tp_width(int gpus, const ModelFacts &facts);

class ServingProfile {
 public:
  // Throws std::runtime_error naming the file and key on a malformed profile.
  static ServingProfile from_json(const nlohmann::json &j, const std::string &origin);

  const std::string &name() const { return name_; }
  bool matches(const ModelFacts &facts) const;
  ServingPlan resolve(const NodeProbe &node, const ModelFacts &facts) const;
  // The operator's `--layout` with this profile's per-process settings for it (see
  // `resolve_operator_layout`).
  ServingPlan resolve_for_layout(const NodeProbe &node, const ModelFacts &facts,
                                 const std::string &layout, int group_size, int groups) const;

 private:
  struct When {
    std::vector<std::string> gpu_family;
    // Every visible GPU is one of these families (NodeProbe::every_gpu_family_in): a mixed
    // H100 + H200 rig holds for {h100, h200} although its gpu_family() is `other`.
    std::vector<std::string> every_gpu_family_in;
    std::optional<int> gpus;
    std::optional<int> gpus_min;
    // The model's estimated weights are at most this share of one GPU's memory. False when
    // the size is unknown (a config that lacks the fields) or the GPU's memory is unknown.
    std::optional<double> weights_max_gpu_share;
    // One whole copy of the weights, the headroom and the smallest KV pool the engine starts with
    // fit the smallest visible GPU (check_fit; audit AC-5). False when any of it is unknown.
    bool copy_fits_smallest_gpu = false;
    std::vector<std::string> layout;      // notes only
    std::optional<int> group_size_max;    // notes only
  };
  struct Rule {
    When when;
    std::optional<std::string> refuse;
    std::string layout;
    int max_group = 0;
    std::string reason;
    std::string evidence;
    std::vector<std::pair<std::string, std::string>> args;
    std::vector<std::pair<std::string, std::string>> env;
    std::vector<Decision> decisions;
  };
  struct Note {
    When when;
    Decision decision;
  };

  ServingPlan resolve_layout(const NodeProbe &node, const ModelFacts &facts) const;
  // The `tp` rule's plan: one process when a GPU holds a whole copy, else the narrowest TP group
  // that fits (choose_tp_width), else a refusal that lists every layout tried.
  void resolve_tp(ServingPlan &plan, const NodeProbe &node, const ModelFacts &facts,
                  const std::string &reason, const std::string &evidence) const;
  bool has_layout_rule(const std::string &layout) const;
  static When parse_when(const nlohmann::json &j, const std::string &where, bool for_notes);
  static bool holds(const When &w, const NodeProbe &node, const ModelFacts &facts,
                    const ServingPlan *plan);

  std::string name_;
  std::vector<std::string> model_type_prefix_;
  std::vector<std::string> architecture_contains_;
  std::vector<std::string> exclude_model_type_;
  std::vector<std::string> exclude_architecture_;
  bool requires_compress_ratios_ = false;
  std::optional<int> n_routed_experts_;
  std::string refuse_without_gpu_ = "no GPU is visible to this process";
  std::vector<std::string> extra_checkpoint_quant_;
  std::vector<Rule> rules_;
  std::vector<Note> notes_;
};

// Every *.json in `dir`, sorted by file name. Throws on a malformed file or a
// duplicate profile name; an absent directory yields no profiles.
std::vector<ServingProfile> load_profiles(const std::string &dir);

// The first profile that matches, else the built-in default plan.
ServingPlan resolve_plan(const std::vector<ServingProfile> &profiles, const NodeProbe &node,
                         const ModelFacts &facts);

// The plan for an operator's `--layout` (single | ep | replicas | tp, `group_size`, `groups`).
// For replicas the copy count is `group_size * groups`: every copy is one GPU, so `--group-size 2`
// and `--group-size 1 --groups 2` are both two copies (tnd-serve refuses both above 1).
//
// The layout is the operator's. The per-process settings (a rule's `args`, `env` and
// `decisions`) come from the model's profile, from the rule written for one process of that
// layout on this node:
//   single, replicas  the first rule that holds for ONE GPU of this node's family, when it
//                     plans `single`: a replica copy is a one-GPU process on its own GPU.
//   ep, tp            the first rule that holds for this node and plans that layout.
// A `tp` width the model cannot split (tp_width_blocker) is refused: the loader would refuse it.
// A refusing rule gives no settings and does not refuse: the operator chose the layout. The
// checkpoint refusal (a weight layout the loader cannot read) still applies. No matching
// profile: no settings. Every outcome is a logged decision.
//
// Before 2026-11-24 `--layout` skipped the profile entirely, so `--layout single` on one B200, or
// `--layout replicas` on four, served without the 0.95 the one-B200 rule measured.
ServingPlan resolve_operator_layout(const std::vector<ServingProfile> &profiles,
                                    const NodeProbe &node, const ModelFacts &facts,
                                    const std::string &layout, int group_size, int groups);

// Widest group <= min(gpus, cap) whose width divides the expert count.
int ep_group_size(int gpus, std::optional<int> experts, int cap);

}  // namespace tnd::serve_auto
