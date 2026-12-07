#include "csrc/serve_auto/serving_profile.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>

namespace tnd::serve_auto {

namespace {

using nlohmann::json;

std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

[[noreturn]] void fail(const std::string &where, const std::string &what) {
  throw std::runtime_error("serving profile " + where + ": " + what);
}

void check_keys(const json &j, const std::string &where, const std::set<std::string> &allowed) {
  if (!j.is_object()) fail(where, "must be a JSON object");
  for (auto it = j.begin(); it != j.end(); ++it)
    if (!allowed.count(it.key())) fail(where, "unknown key \"" + it.key() + "\"");
}

std::vector<std::string> str_list(const json &j, const std::string &where) {
  if (!j.is_array()) fail(where, "must be a list of strings");
  std::vector<std::string> out;
  for (const auto &v : j) {
    if (!v.is_string()) fail(where, "must be a list of strings");
    out.push_back(v.get<std::string>());
  }
  return out;
}

std::string str(const json &j, const std::string &where) {
  if (!j.is_string()) fail(where, "must be a string");
  return j.get<std::string>();
}

int positive_int(const json &j, const std::string &where) {
  if (!j.is_number_integer() || j.get<int>() < 1) fail(where, "must be a positive integer");
  return j.get<int>();
}

// "0.95", 0.95 and 4 all become the flag's text form.
std::string scalar_text(const json &j, const std::string &where) {
  if (j.is_string()) return j.get<std::string>();
  if (j.is_number_integer()) return std::to_string(j.get<long long>());
  if (j.is_number_float()) {
    std::string s = j.dump();
    return s;
  }
  if (j.is_boolean()) return j.get<bool>() ? "true" : "false";
  fail(where, "must be a string, number or boolean");
}

Decision parse_decision(const json &j, const std::string &where) {
  check_keys(j, where, {"key", "value", "reason", "evidence", "when"});
  if (!j.contains("key") || !j.contains("value") || !j.contains("reason"))
    fail(where, "needs key, value and reason");
  Decision d{str(j["key"], where + ".key"), scalar_text(j["value"], where + ".value"),
             str(j["reason"], where + ".reason")};
  if (d.reason.empty()) fail(where, "reason must not be empty");
  if (j.contains("evidence")) d.evidence = str(j["evidence"], where + ".evidence");
  return d;
}

bool truthy(const json *j) {
  if (j == nullptr || j->is_null()) return false;
  if (j->is_boolean()) return j->get<bool>();
  if (j->is_number()) return j->get<double>() != 0.0;
  if (j->is_string() || j->is_array() || j->is_object()) return !j->empty();
  return false;
}

const json *get(const json &obj, const char *key) {
  if (!obj.is_object()) return nullptr;
  auto it = obj.find(key);
  return it == obj.end() ? nullptr : &*it;
}

std::string fill(std::string text, const NodeProbe &node) {
  auto replace = [&](const std::string &from, const std::string &to) {
    for (size_t p = text.find(from); p != std::string::npos; p = text.find(from, p + to.size()))
      text.replace(p, from.size(), to);
  };
  replace("{gpu_name}", node.gpus.empty() ? std::string("no GPU") : node.gpus.front().name);
  replace("{gpus}", std::to_string(node.gpu_count()));
  return text;
}

// The quantization_config the loader reads: the top level's when it is a non-empty object, else
// text_config's (python/tnd/model_loader.py:_checkpoint_quant_config). Null when there is none.
const json *checkpoint_quant_config(const json &cfg) {
  const json *top = get(cfg, "quantization_config");
  if (top && top->is_object() && !top->empty()) return top;
  const json *text = get(cfg, "text_config");
  if (text && text->is_object()) {
    const json *nested = get(*text, "quantization_config");
    if (nested && nested->is_object() && !nested->empty()) return nested;
  }
  return nullptr;
}

// The loader's one compressed-tensors layout: format "pack-quantized", 4-bit, symmetric, group
// strategy, a group size that is a whole number of 8-value int32 words
// (python/tnd/quant/compressed_tensors.py:parse_pack_quantized_config). The loader reads the first
// group in file order that has `weights`; a json object here is key-sorted, so any group that
// qualifies passes. The planner can admit a config the loader then refuses; it never refuses one
// the loader reads.
bool is_pack_quantized_int4(const json &q) {
  const json *format = get(q, "format");
  if (!format || !format->is_string() || format->get<std::string>() != "pack-quantized") return false;
  const json *groups = get(q, "config_groups");
  if (!groups || !groups->is_object()) return false;
  for (const auto &group : *groups) {
    const json *weights = get(group, "weights");
    if (!weights || !weights->is_object()) continue;
    const json *bits = get(*weights, "num_bits");
    const json *strategy = get(*weights, "strategy");
    const json *symmetric = get(*weights, "symmetric");
    const json *group_size = get(*weights, "group_size");
    if (!bits || !bits->is_number() || bits->get<double>() != 4.0) continue;
    if (!strategy || !strategy->is_string() || strategy->get<std::string>() != "group") continue;
    if (!symmetric || !symmetric->is_boolean() || !symmetric->get<bool>()) continue;
    if (!group_size || !group_size->is_number_integer()) continue;
    const long long size = group_size->get<long long>();
    if (size > 0 && size % 8 == 0) return true;
  }
  return false;
}

}  // namespace

ModelFacts facts_from_config(const std::string &model, const json *cfg) {
  ModelFacts f;
  f.model = model;
  if (cfg == nullptr || !cfg->is_object()) return f;
  f.config_read = true;
  const json *text_cfg = get(*cfg, "text_config");
  const json &text = (text_cfg && text_cfg->is_object()) ? *text_cfg : *cfg;
  for (const json *src : {get(*cfg, "model_type"), get(text, "model_type")}) {
    if (src && src->is_string() && !src->get<std::string>().empty()) {
      f.model_type = lower(src->get<std::string>());
      break;
    }
  }
  if (const json *a = get(*cfg, "architectures"); a && a->is_array())
    for (const auto &v : *a)
      if (v.is_string()) f.architectures.push_back(v.get<std::string>());
  // The routed-expert count goes by three names: DeepSeek / GLM `n_routed_experts`, gpt-oss and
  // Mixtral `num_local_experts`, Qwen-MoE `num_experts`. Reading only the first left gpt-oss and
  // Qwen3-MoE with no count, so an EP width could not be checked against it.
  bool fused_expert_keys = false;  // the count came from num_local_experts / num_experts
  for (const char *key : {"n_routed_experts", "num_local_experts", "num_experts"}) {
    for (const json *src : {get(text, key), get(*cfg, key)}) {
      if (src && src->is_number_integer() && src->get<long long>() > 0) {
        f.n_routed_experts = static_cast<int>(src->get<long long>());
        fused_expert_keys = std::string(key) != "n_routed_experts";
        break;
      }
    }
    if (f.n_routed_experts) break;
  }
  f.has_compress_ratios = truthy(get(*cfg, "compress_ratios")) || truthy(get(text, "compress_ratios"));

  // What the loader will make of the weights: it refuses every quantization it cannot read.
  if (const json *q = checkpoint_quant_config(*cfg)) {
    const json *m = get(*q, "quant_method");
    const std::string method = (m && m->is_string()) ? m->get<std::string>() : "";
    f.checkpoint_quant = method.empty() ? "unknown" : method;
    // mxfp4 is read for gpt-oss only (python/tnd/model_loader.py:_ARCH_CKPT_QUANT_METHODS): its
    // packed experts go into GptOssMxFp4Residency, which no other architecture has.
    const bool gpt_oss = std::find(f.architectures.begin(), f.architectures.end(),
                                   "GptOssForCausalLM") != f.architectures.end();
    f.checkpoint_quant_readable = method == "fp8" ||
                                  (method == "compressed-tensors" && is_pack_quantized_int4(*q)) ||
                                  (method == "mxfp4" && gpt_oss);
  }

  // Dense 16-bit weight bytes from the config. The count follows the grouped-attention
  // layout (k and v use the kv heads), so Qwen2.5-7B comes out at 15.2 GB, its checkpoint size.
  auto positive = [&](const char *key) -> long long {
    for (const json *src : {get(text, key), get(*cfg, key)})
      if (src && src->is_number_integer() && src->get<long long>() > 0) return src->get<long long>();
    return 0;
  };
  const long long layers = positive("num_hidden_layers"), hidden = positive("hidden_size");
  const long long vocab = positive("vocab_size"), heads = positive("num_attention_heads");
  long long inter = positive("intermediate_size"), kv_heads = positive("num_key_value_heads");
  long long head_dim = positive("head_dim");
  if (inter == 0) inter = 4 * hidden;
  if (kv_heads == 0) kv_heads = heads;
  if (head_dim == 0 && heads > 0) head_dim = hidden / heads;
  if (layers > 0 && hidden > 0 && vocab > 0 && heads > 0 && head_dim > 0) {
    const bool tied = truthy(get(text, "tie_word_embeddings")) || truthy(get(*cfg, "tie_word_embeddings"));
    const double attention = 2.0 * hidden * heads * head_dim + 2.0 * hidden * kv_heads * head_dim;
    const double embed = (tied ? 1.0 : 2.0) * vocab * hidden;
    // A MoE named by num_local_experts / num_experts (gpt-oss, Qwen3-MoE, Mixtral, Qwen2-MoE)
    // is counted with its experts: each layer holds E gated experts of width
    // moe_intermediate_size (gpt-oss and Mixtral call it intermediate_size) plus the router.
    // Bytes per expert weight follow quantization_config.quant_method: mxfp4 = 4 bits + one
    // 8-bit scale per 32 values (0.53125 B), fp8 = 1 B, else 2 B. fp8 checkpoints (Qwen3-FP8)
    // also quantize the attention projections; mxfp4 ones (gpt-oss) keep them 16-bit. Shared
    // experts and dense mlp_only_layers are not counted, so the estimate is low for those
    // models, never high. DeepSeek's n_routed_experts keeps the dense count (the V4 profile
    // does not read this estimate).
    const long long moe_inter_key = positive("moe_intermediate_size");
    const long long moe_inter = moe_inter_key > 0 ? moe_inter_key : inter;
    if (fused_expert_keys && f.n_routed_experts && moe_inter > 0) {
      std::string quant;
      for (const json *q : {get(text, "quantization_config"), get(*cfg, "quantization_config")})
        if (q && q->is_object())
          if (const json *m = get(*q, "quant_method"); m && m->is_string()) {
            quant = lower(m->get<std::string>());
            break;
          }
      const double expert_bytes = quant == "mxfp4" ? 0.53125 : quant == "fp8" ? 1.0 : 2.0;
      const double dense_bytes = quant == "fp8" ? 1.0 : 2.0;
      const double experts = static_cast<double>(*f.n_routed_experts) * 3.0 * hidden * moe_inter;
      const double router = static_cast<double>(hidden) * *f.n_routed_experts;
      const double bytes = layers * (experts * expert_bytes + attention * dense_bytes + router * 2.0) +
                           embed * 2.0;
      f.approx_weight_bytes = static_cast<uint64_t>(bytes);
    } else {
      const double mlp = 3.0 * hidden * inter;
      const double params = layers * (attention + mlp) + embed;
      f.approx_weight_bytes = static_cast<uint64_t>(params * 2.0);
    }
  }
  return f;
}

std::optional<std::string> checkpoint_refusal(const ModelFacts &facts,
                                              const std::vector<std::string> &extra) {
  if (!facts.config_read || facts.checkpoint_quant.empty() || facts.checkpoint_quant_readable)
    return std::nullopt;
  if (std::find(extra.begin(), extra.end(), facts.checkpoint_quant) != extra.end()) return std::nullopt;
  return facts.model + " declares quantization_config.quant_method='" + facts.checkpoint_quant +
         "', a weight layout tnd.serve cannot load. It reads unquantized bf16/fp16, fp8, "
         "compressed-tensors pack-quantized 4-bit (symmetric, group), and mxfp4 for GptOssForCausalLM "
         "only. No layout or kernel flag changes "
         "that. Pick an unquantized or block-FP8 checkpoint of the same model, or serve this one "
         "through an engine that implements '" + facts.checkpoint_quant + "'.";
}

int ep_group_size(int gpus, std::optional<int> experts, int cap) {
  for (int g = std::min(gpus, cap); g > 1; --g)
    if (!experts || *experts % g == 0) return g;
  return 1;
}

ServingProfile::When ServingProfile::parse_when(const json &j, const std::string &where,
                                                bool for_notes) {
  std::set<std::string> allowed = {"gpu_family", "gpus", "gpus_min", "weights_max_gpu_share"};
  if (for_notes) allowed.insert({"layout", "group_size_max"});
  check_keys(j, where, allowed);
  When w;
  if (const json *v = get(j, "gpu_family")) w.gpu_family = str_list(*v, where + ".gpu_family");
  if (const json *v = get(j, "gpus")) w.gpus = positive_int(*v, where + ".gpus");
  if (const json *v = get(j, "gpus_min")) w.gpus_min = positive_int(*v, where + ".gpus_min");
  if (const json *v = get(j, "weights_max_gpu_share")) {
    if (!v->is_number() || v->get<double>() <= 0.0 || v->get<double>() > 1.0)
      fail(where + ".weights_max_gpu_share", "must be a number above 0 and at most 1");
    w.weights_max_gpu_share = v->get<double>();
  }
  if (const json *v = get(j, "layout")) w.layout = str_list(*v, where + ".layout");
  if (const json *v = get(j, "group_size_max"))
    w.group_size_max = positive_int(*v, where + ".group_size_max");
  return w;
}

bool ServingProfile::holds(const When &w, const NodeProbe &node, const ModelFacts &facts,
                           const ServingPlan *plan) {
  const int n = node.gpu_count();
  if (!w.gpu_family.empty() &&
      std::find(w.gpu_family.begin(), w.gpu_family.end(), node.gpu_family()) == w.gpu_family.end())
    return false;
  if (w.gpus && n != *w.gpus) return false;
  if (w.gpus_min && n < *w.gpus_min) return false;
  if (w.weights_max_gpu_share) {
    const uint64_t memory = node.gpus.empty() ? 0 : node.gpus.front().memory_bytes;
    if (facts.approx_weight_bytes == 0 || memory == 0) return false;
    if (static_cast<double>(facts.approx_weight_bytes) > *w.weights_max_gpu_share * static_cast<double>(memory))
      return false;
  }
  if (!w.layout.empty() &&
      (plan == nullptr || std::find(w.layout.begin(), w.layout.end(), plan->layout) == w.layout.end()))
    return false;
  if (w.group_size_max && (plan == nullptr || plan->group_size > *w.group_size_max)) return false;
  return true;
}

ServingProfile ServingProfile::from_json(const json &j, const std::string &origin) {
  check_keys(j, origin, {"name", "description", "evidence", "match", "refuse_without_gpu",
                         "extra_checkpoint_quant", "rules", "notes"});
  if (const json *v = get(j, "evidence")) str(*v, origin + ".evidence");
  ServingProfile p;
  if (!j.contains("name")) fail(origin, "needs a name");
  p.name_ = str(j["name"], origin + ".name");
  const std::string at = origin + " (" + p.name_ + ")";

  if (!j.contains("match")) fail(at, "needs a match block");
  const json &m = j["match"];
  check_keys(m, at + ".match",
             {"model_type_prefix", "architecture_contains", "exclude_model_type",
              "exclude_architecture", "requires_compress_ratios", "n_routed_experts"});
  if (const json *v = get(m, "model_type_prefix"))
    for (auto &s : str_list(*v, at + ".match.model_type_prefix")) p.model_type_prefix_.push_back(lower(s));
  if (const json *v = get(m, "architecture_contains"))
    p.architecture_contains_ = str_list(*v, at + ".match.architecture_contains");
  if (const json *v = get(m, "exclude_model_type"))
    for (auto &s : str_list(*v, at + ".match.exclude_model_type")) p.exclude_model_type_.push_back(lower(s));
  if (const json *v = get(m, "exclude_architecture"))
    p.exclude_architecture_ = str_list(*v, at + ".match.exclude_architecture");
  if (const json *v = get(m, "requires_compress_ratios")) {
    if (!v->is_boolean()) fail(at, "match.requires_compress_ratios must be true or false");
    p.requires_compress_ratios_ = v->get<bool>();
  }
  if (const json *v = get(m, "n_routed_experts"))
    p.n_routed_experts_ = positive_int(*v, at + ".match.n_routed_experts");

  if (const json *v = get(j, "refuse_without_gpu")) p.refuse_without_gpu_ = str(*v, at + ".refuse_without_gpu");
  if (const json *v = get(j, "extra_checkpoint_quant"))
    p.extra_checkpoint_quant_ = str_list(*v, at + ".extra_checkpoint_quant");

  if (!j.contains("rules") || !j["rules"].is_array() || j["rules"].empty())
    fail(at, "needs a non-empty rules list");
  for (size_t i = 0; i < j["rules"].size(); ++i) {
    const json &r = j["rules"][i];
    const std::string where = at + ".rules[" + std::to_string(i) + "]";
    check_keys(r, where,
               {"when", "refuse", "layout", "max_group", "reason", "evidence", "args", "env", "decisions"});
    Rule rule;
    if (const json *v = get(r, "when")) rule.when = parse_when(*v, where + ".when", false);
    if (const json *v = get(r, "evidence")) rule.evidence = str(*v, where + ".evidence");
    if (const json *v = get(r, "refuse")) {
      rule.refuse = str(*v, where + ".refuse");
      if (r.contains("layout")) fail(where, "a rule either refuses or sets a layout, not both");
    } else {
      if (!r.contains("layout")) fail(where, "needs a layout or a refuse");
      rule.layout = str(r["layout"], where + ".layout");
      if (rule.layout != "single" && rule.layout != "ep" && rule.layout != "replicas")
        fail(where, "layout must be single, ep or replicas (got \"" + rule.layout + "\")");
      if (!r.contains("reason")) fail(where, "a layout needs its evidence in \"reason\"");
      rule.reason = str(r["reason"], where + ".reason");
      if (rule.reason.empty()) fail(where, "reason must not be empty");
      if (rule.layout == "ep") {
        if (!r.contains("max_group")) fail(where, "an ep layout needs max_group");
        rule.max_group = positive_int(r["max_group"], where + ".max_group");
      } else if (r.contains("max_group")) {
        fail(where, "max_group applies to the ep layout only");
      }
    }
    if (const json *v = get(r, "args")) {
      if (!v->is_object()) fail(where, "args must be an object of flag -> value");
      for (auto it = v->begin(); it != v->end(); ++it) {
        if (it.key().rfind("--", 0) == 0) fail(where, "args keys are flag names without \"--\"");
        rule.args.emplace_back(it.key(), scalar_text(it.value(), where + ".args." + it.key()));
        // `--mtp-speculative` (tnd.serve `MTP_CHOICES`). The server's own `auto` turns MTP on
        // only on a measured case (`tnd.serve.MTP_AUTO_MEASURED`: B300 as replicas, B300
        // under ep with 2 ranks per group) and falls back to off where it cannot run
        // (`tnd.serve._mtp_auto_blocker`). A profile row may still not force `on` under ep: a
        // row is a measured default, a forced `on` stops the start where MTP cannot run,
        // and the plain-against-MTP matrix under EP (E5) has
        // not run. So a profile that asks for it is wrong on load, not on a node.
        if (it.key() == "mtp-speculative") {
          const std::string &mtp = rule.args.back().second;
          if (mtp != "auto" && mtp != "on" && mtp != "off")
            fail(where, "args.mtp-speculative must be auto, on or off (got \"" + mtp + "\")");
          if (mtp == "on" && rule.layout == "ep")
            fail(where, "args.mtp-speculative on with the ep layout: a profile row may not "
                        "force MTP under expert parallelism until the plain-against-MTP "
                        "matrix there has run; leave it to the server's auto");
        }
      }
    }
    if (const json *v = get(r, "env")) {
      if (!v->is_object()) fail(where, "env must be an object of name -> value");
      for (auto it = v->begin(); it != v->end(); ++it)
        rule.env.emplace_back(it.key(), scalar_text(it.value(), where + ".env." + it.key()));
    }
    if (const json *v = get(r, "decisions")) {
      if (!v->is_array()) fail(where, "decisions must be a list");
      for (size_t k = 0; k < v->size(); ++k) {
        if ((*v)[k].contains("when")) fail(where, "a rule's decisions take no \"when\"");
        rule.decisions.push_back(parse_decision((*v)[k], where + ".decisions[" + std::to_string(k) + "]"));
      }
    }
    p.rules_.push_back(std::move(rule));
  }

  if (const json *v = get(j, "notes")) {
    if (!v->is_array()) fail(at, "notes must be a list");
    for (size_t i = 0; i < v->size(); ++i) {
      const json &n = (*v)[i];
      const std::string where = at + ".notes[" + std::to_string(i) + "]";
      Note note;
      note.decision = parse_decision(n, where);
      if (const json *w = get(n, "when")) note.when = parse_when(*w, where + ".when", true);
      p.notes_.push_back(std::move(note));
    }
  }
  return p;
}

bool ServingProfile::matches(const ModelFacts &f) const {
  if (!f.config_read) return false;
  for (const auto &mt : exclude_model_type_)
    if (f.model_type == mt) return false;
  for (const auto &a : exclude_architecture_)
    if (std::find(f.architectures.begin(), f.architectures.end(), a) != f.architectures.end())
      return false;
  if (!model_type_prefix_.empty() || !architecture_contains_.empty()) {
    bool named = false;
    for (const auto &pre : model_type_prefix_)
      if (f.model_type.rfind(pre, 0) == 0) named = true;
    for (const auto &part : architecture_contains_)
      for (const auto &a : f.architectures)
        if (a.find(part) != std::string::npos) named = true;
    if (!named) return false;
  }
  if (requires_compress_ratios_ && !f.has_compress_ratios) return false;
  if (n_routed_experts_ && f.n_routed_experts != n_routed_experts_) return false;
  return true;
}

ServingPlan ServingProfile::resolve(const NodeProbe &node, const ModelFacts &facts) const {
  ServingPlan plan = resolve_layout(node, facts);
  // The layout above stays in the plan for the log. The refusal wins over a node-side one
  // ("no GPU is visible"): a checkpoint the loader refuses fails on every node.
  if (auto why = checkpoint_refusal(facts, extra_checkpoint_quant_)) plan.refusal = std::move(*why);
  return plan;
}

ServingPlan ServingProfile::resolve_layout(const NodeProbe &node, const ModelFacts &facts) const {
  ServingPlan plan;
  plan.profile = name_;
  const int n = node.gpu_count();
  if (n == 0) {
    plan.refusal = refuse_without_gpu_;
    return plan;
  }
  const Rule *rule = nullptr;
  for (const auto &r : rules_)
    if (holds(r.when, node, facts, nullptr)) {
      rule = &r;
      break;
    }
  if (rule == nullptr) {
    plan.decide("layout", "single GPU",
                "no rule of profile " + name_ + " matches " + node.describe() + "; one process");
  } else if (rule->refuse) {
    plan.refusal = fill(*rule->refuse, node);
    plan.refusal_evidence = rule->evidence;
    return plan;
  } else {
    const std::string reason = fill(rule->reason, node);
    if (rule->layout == "single") {
      plan.decide("layout", "single GPU", reason, rule->evidence);
    } else if (rule->layout == "replicas") {
      plan.layout = "replicas";
      plan.group_size = n;
      plan.groups = 1;
      plan.decide("layout", std::to_string(n) + " replicas, one per GPU, behind tnd-node-router", reason,
                  rule->evidence);
    } else {
      const int g = ep_group_size(n, facts.n_routed_experts, rule->max_group);
      if (g == 1) {
        plan.decide("layout", "single GPU",
                    "no EP width in 2.." + std::to_string(n) + " divides " +
                        (facts.n_routed_experts ? std::to_string(*facts.n_routed_experts) : "?") +
                        " experts");
      } else {
        plan.layout = "ep";
        plan.group_size = g;
        plan.groups = n / g;
        const int idle = n - g * plan.groups;
        std::string label = std::to_string(plan.groups) + " EP group(s) of " + std::to_string(g) + " ranks";
        if (idle) label += ", " + std::to_string(idle) + " GPU(s) idle";
        plan.decide("layout", label + ", behind tnd-node-router --on-dead fail", reason, rule->evidence);
      }
    }
    for (const auto &[k, v] : rule->args) plan.args[k] = v;
    for (const auto &[k, v] : rule->env) plan.env[k] = v;
    for (const auto &d : rule->decisions)
      plan.decide(d.key, fill(d.value, node), fill(d.reason, node), d.evidence);
  }
  for (const auto &note : notes_)
    if (holds(note.when, node, facts, &plan))
      plan.decide(note.decision.key, fill(note.decision.value, node), fill(note.decision.reason, node),
                  note.decision.evidence);
  return plan;
}

namespace {

ServingPlan operator_plan(const std::string &profile, const std::string &layout, int group_size,
                          int groups) {
  ServingPlan plan;
  plan.profile = profile;
  plan.layout = layout;
  // A replicas copy is one GPU, so `--group-size 1 --groups N` and `--group-size N` both mean N
  // copies. Before 2026-12-05 the replicas branch dropped --groups: `--layout replicas --group-size 1
  // --groups 2` planned one copy, and tnd-serve exec'd a single process on a 2-GPU node.
  plan.group_size = layout == "single" ? 1 : layout == "replicas" ? group_size * groups : group_size;
  plan.groups = layout == "ep" ? groups : 1;
  plan.decide("layout", layout,
              layout == "replicas" && plan.group_size > 1
                  ? "set by --layout: " + std::to_string(plan.group_size) + " one-GPU copies"
                  : std::string("set by --layout"));
  return plan;
}

}  // namespace

ServingPlan ServingProfile::resolve_for_layout(const NodeProbe &node, const ModelFacts &facts,
                                               const std::string &layout, int group_size,
                                               int groups) const {
  ServingPlan plan = operator_plan(name_, layout, group_size, groups);
  const bool ep = layout == "ep";
  // One process's view of the node: a replica copy, like a single process, owns one GPU.
  NodeProbe view = node;
  if (!ep && view.gpus.size() > 1) view.gpus.resize(1);
  const Rule *rule = nullptr;
  for (const auto &r : rules_) {
    if (!holds(r.when, view, facts, nullptr)) continue;
    if (ep && (r.refuse || r.layout != "ep")) continue;  // the first rule written for EP
    rule = &r;
    break;
  }
  const std::string scope =
      ep ? "the profile's EP rule for " + node.describe()
         : "the profile's rule for one " + (view.gpus.empty() ? std::string("GPU") : view.gpus.front().name) +
               (layout == "replicas" ? ", applied to each of the " + std::to_string(plan.group_size) +
                                           " copies"
                                     : std::string());
  if (node.gpu_count() == 0) {
    plan.decide("per-process settings", "none", "no GPU is visible, so no rule of profile " + name_ + " applies");
  } else if (rule == nullptr) {
    plan.decide("per-process settings", "none",
                "profile " + name_ + " has no rule for one process of --layout " + layout + " on " +
                    node.describe());
  } else if (rule->refuse) {
    plan.decide("per-process settings", "none",
                "profile " + name_ + " refuses this node (" + fill(*rule->refuse, view) +
                    "); --layout keeps the operator's choice");
  } else if (!ep && rule->layout != "single") {
    plan.decide("per-process settings", "none",
                "profile " + name_ + " plans " + rule->layout + " for one GPU, so no one-GPU rule applies");
  } else {
    for (const auto &[k, v] : rule->args) plan.args[k] = v;
    for (const auto &[k, v] : rule->env) plan.env[k] = v;
    for (const auto &d : rule->decisions)
      plan.decide(d.key, fill(d.value, view), fill(d.reason, view) + " (" + scope + ")", d.evidence);
    if (rule->args.empty() && rule->env.empty() && rule->decisions.empty())
      plan.decide("per-process settings", "none", scope + " sets none");
  }
  for (const auto &note : notes_)
    if (holds(note.when, node, facts, &plan))
      plan.decide(note.decision.key, fill(note.decision.value, node), fill(note.decision.reason, node),
                  note.decision.evidence);
  if (auto why = checkpoint_refusal(facts, extra_checkpoint_quant_)) plan.refusal = std::move(*why);
  return plan;
}

ServingPlan resolve_operator_layout(const std::vector<ServingProfile> &profiles,
                                    const NodeProbe &node, const ModelFacts &facts,
                                    const std::string &layout, int group_size, int groups) {
  for (const auto &p : profiles)
    if (p.matches(facts)) return p.resolve_for_layout(node, facts, layout, group_size, groups);
  ServingPlan plan = operator_plan("operator", layout, group_size, groups);
  plan.decide("per-process settings", "none",
              facts.config_read ? "no serving profile for this model"
                                : "config.json could not be read, so no profile applies");
  if (auto why = checkpoint_refusal(facts, {})) plan.refusal = std::move(*why);
  return plan;
}

std::vector<ServingProfile> load_profiles(const std::string &dir) {
  namespace fs = std::filesystem;
  std::vector<ServingProfile> out;
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return out;
  std::vector<fs::path> files;
  for (const auto &e : fs::directory_iterator(dir, ec))
    if (e.is_regular_file() && e.path().extension() == ".json") files.push_back(e.path());
  std::sort(files.begin(), files.end());
  std::set<std::string> names;
  for (const auto &path : files) {
    std::ifstream in(path);
    json j;
    try {
      in >> j;
    } catch (const json::exception &e) {
      fail(path.string(), std::string("is not valid JSON: ") + e.what());
    }
    ServingProfile p = ServingProfile::from_json(j, path.string());
    if (!names.insert(p.name()).second) fail(path.string(), "duplicate profile name " + p.name());
    out.push_back(std::move(p));
  }
  return out;
}

ServingPlan resolve_plan(const std::vector<ServingProfile> &profiles, const NodeProbe &node,
                         const ModelFacts &facts) {
  for (const auto &p : profiles)
    if (p.matches(facts)) return p.resolve(node, facts);
  ServingPlan plan;
  plan.profile = "default";
  plan.decide("layout", "unchanged (single process)",
              facts.config_read
                  ? "no serving profile for this model; set --tensor-parallel-size or "
                    "--expert-parallel-size to use more GPUs"
                  : "config.json could not be read, so no profile applies; set the layout "
                    "flags yourself to use more GPUs");
  if (auto why = checkpoint_refusal(facts, {})) plan.refusal = std::move(*why);
  return plan;
}

}  // namespace tnd::serve_auto
