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
//       { "when": {"gpu_family": ["h100","h200"], "gpus": 1, "gpus_min": 2,
//                  "weights_max_gpu_share": 0.6},
//         "refuse": "text"                                 -- or --
//         "layout": "single" | "ep" | "replicas",
//         "max_group": 4,              ep only: widest group tried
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
    std::optional<int> gpus;
    std::optional<int> gpus_min;
    // The model's estimated weights are at most this share of one GPU's memory. False when
    // the size is unknown (a config that lacks the fields) or the GPU's memory is unknown.
    std::optional<double> weights_max_gpu_share;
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

// The plan for an operator's `--layout` (single | ep | replicas, `group_size`, `groups`).
// For replicas the copy count is `group_size * groups`: every copy is one GPU, so `--group-size 2`
// and `--group-size 1 --groups 2` are both two copies (tnd-serve refuses both above 1).
//
// The layout is the operator's. The per-process settings (a rule's `args`, `env` and
// `decisions`) come from the model's profile, from the rule written for one process of that
// layout on this node:
//   single, replicas  the first rule that holds for ONE GPU of this node's family, when it
//                     plans `single`: a replica copy is a one-GPU process on its own GPU.
//   ep                the first rule that holds for this node and plans `ep`.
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
