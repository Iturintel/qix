#include "csrc/serve_auto/serving_profile.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>

#include "csrc/serve_auto/launch.h"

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
  replace("{gpu_name}", node.gpus.empty() ? std::string("no GPU") : node.smallest_gpu()->name);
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

// Appended to every no-GPU refusal (audit AC-7; the operator's decision of 2026-12-16).
const char *const kCpuOnlyText =
    ". CPU-only hosts are not supported: TND serves on NVIDIA GPUs only";

std::string gb(uint64_t bytes) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.2f GB", static_cast<double>(bytes) / 1e9);
  return buf;
}

// The refusal when the model cannot fit `g`, the GPU the single process would run on: the
// numbers, the layouts tried, what would change it.
std::string fit_refusal_text(const NodeProbe &node, const GpuInfo &g, const ModelFacts &facts,
                             const FitCheck &c, const std::string &profile, bool profile_has_ep,
                             const std::string &tp_text) {
  const uint64_t kv_tok = c.min_kv / (kFitMinKvBlocks * kFitBlockTokens);
  char card[160];
  std::snprintf(card, sizeof(card), "%s (%.1f GiB, %s)", g.name.c_str(),
                static_cast<double>(g.memory_bytes) / (1ull << 30), gb(g.memory_bytes).c_str());
  const std::string q = lower(facts.checkpoint_quant);
  std::string precision = "16-bit";
  if (q == "mxfp4") precision = "mxfp4 experts, 16-bit rest";
  const bool experts_fp8 = experts_fp8_resident(facts);
  if (q == "fp8")
    precision = std::string("fp8 checkpoint held as ") +
                (experts_fp8 || facts.load.dense_fp8_resident ? "partly fp8" : "bf16");
  const std::string state =
      c.min_state ? " + the linear state of " + std::to_string(kFitMinStateRows) + " request rows " +
                        gb(c.min_state)
                  : "";
  std::string t = facts.model + " does not fit one " + card + ": weights " + gb(c.weights) + " (" +
                  precision + ", estimated from config.json) + headroom " + gb(c.headroom) +
                  " (max(2 GB, 5.1% of the card)) + the smallest KV pool the engine starts with " +
                  gb(c.min_kv) + " (" + std::to_string(kFitMinKvBlocks) + " blocks x " +
                  std::to_string(kFitBlockTokens) + " tokens x " + std::to_string(kv_tok) +
                  " B/token)" + state + " = " + gb(c.need) + ", over the card's " + gb(c.gpu_memory) + ".";
  if (node.gpus_differ()) {
    const GpuInfo *largest = &node.gpus.front();
    for (const auto &x : node.gpus)
      if (x.memory_bytes > largest->memory_bytes) largest = &x;
    t += " The GPUs differ: a single process runs on the first visible GPU, and replicas are sized "
         "from the smallest.";
    if (largest->memory_bytes > g.memory_bytes)
      t += " CUDA_VISIBLE_DEVICES can put the " + largest->name + " (" + gb(largest->memory_bytes) +
           ") first.";
  }
  t += " Layouts tried: single GPU, and one copy per GPU (replicas); both hold every weight on one "
       "GPU. Expert parallelism: ";
  t += profile_has_ep ? "profile " + profile + " plans it on no GPU of this kind and count."
                      : "profile " + profile + " has no rule for it.";
  t += " Tensor parallelism: " + tp_text;
  if (q == "fp8" && !(experts_fp8 && facts.load.dense_fp8_resident))
    t += " The loader dequantizes an fp8 checkpoint to bf16 unless TND_EXPERT_FP8_RESIDENT=1 "
         "(experts; on with no flag for a block-FP8 [128, 128] e4m3 checkpoint) or "
         "TND_DENSE_FP8_RESIDENT=1 (dense linears) keeps it fp8.";
  if (!facts.load.quantization.empty())
    t += " --quantization " + facts.load.quantization +
         " does not lower this: online quantization converts the weights after the full bf16 "
         "load, so the peak is the bf16 size.";
  t += " Use a GPU with more memory or a smaller model.";
  return t;
}

std::string fit_numbers(const FitCheck &c) {
  return "weights " + gb(c.weights) + " + headroom " + gb(c.headroom) + " + minimum KV pool " +
         gb(c.min_kv) + (c.min_state ? " + linear state " + gb(c.min_state) : "");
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
  f.num_attention_heads = static_cast<int>(heads);
  f.num_key_value_heads = static_cast<int>(kv_heads);
  f.intermediate_size = inter;
  if (layers > 0 && hidden > 0 && vocab > 0 && heads > 0 && head_dim > 0) {
    const bool tied = truthy(get(text, "tie_word_embeddings")) || truthy(get(*cfg, "tie_word_embeddings"));
    // The layer kinds, when the config lists them: `full_attention` layers keep KV in the block
    // pool; a `linear_attention` layer (Qwen3.5/3.6) keeps a per-request state instead.
    long long kv_layers = layers, linear_layers = 0;
    bool linear_hybrid = false;
    if (const json *types = get(text, "layer_types"); types && types->is_array() && !types->empty()) {
      kv_layers = 0;
      for (const auto &t : *types) {
        if (!t.is_string()) continue;
        const std::string kind = lower(t.get<std::string>());
        if (kind == "full_attention") ++kv_layers;
        if (kind.find("linear") != std::string::npos) {
          linear_hybrid = true;
          ++linear_layers;
        }
      }
    }
    // A Qwen3.5/3.6 hybrid counted layer by layer (python/tnd/models/qwen3_x_moe.py). 0 when a
    // linear_* field is missing, and then the hybrid is counted as before and not fit-checked.
    const long long lin_kh = positive("linear_num_key_heads"), lin_vh = positive("linear_num_value_heads");
    const long long lin_kd = positive("linear_key_head_dim"), lin_vd = positive("linear_value_head_dim");
    const long long lin_k = positive("linear_conv_kernel_dim");
    const bool hybrid_known = linear_hybrid && lin_kh && lin_vh && lin_kd && lin_vd && lin_k;
    double attention = 2.0 * hidden * heads * head_dim + 2.0 * hidden * kv_heads * head_dim;
    double per_layer_dense = attention;  // the dense weights of one average layer, experts aside
    if (hybrid_known) {
      // Full-attention layer (`Qwen3XGatedAttention`): q_proj emits the query and its output gate
      // (2 x heads x head_dim), k and v the kv heads, o_proj heads x head_dim back to hidden.
      const double full = 3.0 * hidden * heads * head_dim + 2.0 * hidden * kv_heads * head_dim;
      // Linear layer (`Qwen3XGatedDeltaNet`): in_proj_qkv (hidden -> conv_dim), in_proj_z
      // (hidden -> value dim), in_proj_a and in_proj_b (hidden -> value heads each), out_proj
      // (value dim -> hidden) and the depthwise conv (conv_dim x kernel).
      const double kd = static_cast<double>(lin_kh) * lin_kd, vd = static_cast<double>(lin_vh) * lin_vd;
      const double conv_dim = 2.0 * kd + vd;
      const double linear = hidden * conv_dim + hidden * vd + 2.0 * hidden * lin_vh + vd * hidden +
                            conv_dim * lin_k;
      // The shared expert (gate, up, down of width shared_expert_intermediate_size) and its
      // one-output gate sit in every layer.
      const double shared = 3.0 * hidden * positive("shared_expert_intermediate_size") + hidden;
      per_layer_dense = (kv_layers * full + linear_layers * linear) / layers + shared;
      f.linear_state_bytes_per_request = static_cast<uint64_t>(
          linear_layers * (conv_dim * lin_k * 2.0 + static_cast<double>(lin_vh) * lin_kd * lin_vd * 4.0 + 4.0));
    }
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
      const double bytes = layers * (experts * expert_bytes + per_layer_dense * dense_bytes + router * 2.0) +
                           embed * 2.0;
      f.approx_weight_bytes = static_cast<uint64_t>(bytes);
      f.expert_weights = layers * experts;
      f.linear_weights = layers * per_layer_dense;
      f.wide_weights = layers * router + embed;
      // The FP8-resident expert layout (python/tnd/config.py:expert_fp8_resident_for, and the
      // shape check of model_loader._expert_fp8_residency_decision: the widths tile the grid).
      if (quant == "fp8" && hidden % 128 == 0 && moe_inter % 128 == 0)
        for (const json *q : {get(text, "quantization_config"), get(*cfg, "quantization_config")}) {
          if (!q || !q->is_object()) continue;
          const json *block = get(*q, "weight_block_size");
          const json *fmt = get(*q, "fmt");
          const json *scale_fmt = get(*q, "scale_fmt");
          const bool grid = block && block->is_array() && block->size() == 2 && (*block)[0] == 128 &&
                            (*block)[1] == 128;
          const bool e4m3 = !fmt || fmt->is_null() || (fmt->is_string() && fmt->get<std::string>() == "e4m3");
          const bool scales = !scale_fmt || scale_fmt->is_null() ||
                              (scale_fmt->is_string() && (scale_fmt->get<std::string>().empty() ||
                                                          scale_fmt->get<std::string>() == "float32"));
          f.fp8_block_128_e4m3 = grid && e4m3 && scales;
          break;
        }
    } else {
      const double mlp = 3.0 * hidden * inter;
      const double params = layers * (attention + mlp) + embed;
      f.approx_weight_bytes = static_cast<uint64_t>(params * 2.0);
      f.linear_weights = layers * (attention + mlp);
      f.wide_weights = embed;
    }

    // KV bytes per token, the rule python/tnd/serve.py:_apply_auto_config prices the pool with
    // (`kv_per_tok`): K and V, 16-bit, every layer that keeps KV in the block pool. A hybrid's
    // full-attention layers count; its linear layers hold the state above instead.
    const bool mla = positive("kv_lora_rank") > 0;
    if (!mla && !f.has_compress_ratios && (!linear_hybrid || hybrid_known) && kv_layers > 0)
      f.kv_bytes_per_token = static_cast<uint64_t>(2 * kv_heads * head_dim * 2 * kv_layers);
  }
  return f;
}

ModelFacts::LoadOptions load_options_from(const std::vector<std::string> &argv,
                                          const std::function<const char *(const char *)> &getenv_fn) {
  // python/tnd/config.py:expert_fp8_resident / dense_fp8_resident read the same values as true.
  auto on = [&](const char *name) {
    const char *v = getenv_fn(name);
    if (v == nullptr) return false;
    const std::string s = v;
    return s == "1" || s == "true" || s == "True";
  };
  ModelFacts::LoadOptions o;
  o.expert_fp8_resident = on("TND_EXPERT_FP8_RESIDENT");
  const char *expert_env = getenv_fn("TND_EXPERT_FP8_RESIDENT");
  o.expert_fp8_resident_explicit = expert_env != nullptr && expert_env[0] != '\0';
  o.dense_fp8_resident = on("TND_DENSE_FP8_RESIDENT");
  o.quantization = flag_value(argv, "--quantization").value_or("");
  o.kv_cache_dtype = flag_value(argv, "--kv-cache-dtype").value_or("");
  return o;
}

bool experts_fp8_resident(const ModelFacts &f) {
  if (f.load.expert_fp8_resident_explicit) return f.load.expert_fp8_resident;
  return f.fp8_block_128_e4m3;
}

uint64_t resident_weight_bytes(const ModelFacts &f) {
  if (!f.config_read || f.approx_weight_bytes == 0) return 0;
  // The precision the loader keeps each group in (python/tnd/model_loader.py):
  //   none     16-bit.
  //   fp8      experts FP8-resident when `experts_fp8_resident` says so (a block-FP8 [128, 128]
  //            e4m3 checkpoint, with no flag), else dequantized to bf16; dense linears bf16
  //            unless TND_DENSE_FP8_RESIDENT=1 (fused qkv / gate_up stay bf16, so 1 B is a
  //            lower bound there).
  //   mxfp4    gpt-oss experts stay mxfp4 (GptOssMxFp4Residency): 0.53125 B.
  //   anything else (compressed-tensors 4-bit): not estimated, so no fit is checked.
  const std::string q = lower(f.checkpoint_quant);
  double expert_b = 2.0, linear_b = 2.0;
  if (q == "fp8") {
    if (experts_fp8_resident(f)) expert_b = 1.0;
    if (f.load.dense_fp8_resident) linear_b = 1.0;
  } else if (q == "mxfp4") {
    expert_b = 0.53125;
  } else if (!q.empty()) {
    return 0;
  }
  return static_cast<uint64_t>(f.expert_weights * expert_b + f.linear_weights * linear_b +
                               f.wide_weights * 2.0);
}

FitCheck check_fit(const GpuInfo &gpu, const ModelFacts &facts) {
  FitCheck c;
  c.gpu_memory = gpu.memory_bytes;
  c.weights = resident_weight_bytes(facts);
  const bool fp8_kv = facts.load.kv_cache_dtype == "fp8_e4m3fn";
  const uint64_t kv_per_token = fp8_kv ? facts.kv_bytes_per_token / 2 : facts.kv_bytes_per_token;
  if (c.gpu_memory == 0 || c.weights == 0 || kv_per_token == 0) return c;
  c.known = true;
  c.headroom = std::max(kFitHeadroomFloorBytes,
                        static_cast<uint64_t>(kFitHeadroomFraction * static_cast<double>(c.gpu_memory)));
  c.min_kv = kFitMinKvBlocks * kFitBlockTokens * kv_per_token;
  c.min_state = kFitMinStateRows * facts.linear_state_bytes_per_request;
  c.need = c.weights + c.headroom + c.min_kv + c.min_state;
  c.fits = c.need <= c.gpu_memory;
  return c;
}

std::string tp_width_blocker(const ModelFacts &f, int w) {
  const int heads = f.num_attention_heads, kv = f.num_key_value_heads;
  const long long inter = f.intermediate_size;
  if (w < 2) return "a width below 2 is one GPU";
  if (heads <= 0 || kv <= 0 || inter <= 0)
    return "config.json lacks num_attention_heads, num_key_value_heads or intermediate_size";
  if (heads % w != 0)
    return std::to_string(heads) + " query heads % " + std::to_string(w) + " = " + std::to_string(heads % w);
  if (kv % w != 0 && w % kv != 0)
    return std::to_string(kv) + " KV heads neither divide by " + std::to_string(w) + " nor divide it";
  if (inter % w != 0)
    return "intermediate_size " + std::to_string(inter) + " % " + std::to_string(w) + " = " +
           std::to_string(inter % w);
  return "";
}

FitCheck check_tp_fit(const GpuInfo &gpu, const ModelFacts &facts, int width) {
  FitCheck c = check_fit(gpu, facts);
  if (!c.known || width < 2) return c;
  if (facts.num_key_value_heads <= 0) {
    c.known = false;
    return c;
  }
  const uint64_t w = static_cast<uint64_t>(width);
  const uint64_t kv = static_cast<uint64_t>(facts.num_key_value_heads);
  // KV heads one rank holds: kv / width, or one replicated head when width > kv.
  const uint64_t kv_local = kv % w == 0 ? kv / w : 1;
  c.weights = (c.weights + w - 1) / w;
  c.min_kv = c.min_kv / kv * kv_local;
  // The linear-attention state of a hybrid model is not split: no TP path shards it, so each rank
  // keeps the whole of check_fit's min_state.
  c.need = c.weights + c.headroom + c.min_kv + c.min_state;
  c.fits = c.need <= c.gpu_memory;
  return c;
}

int largest_tp_width(int gpus, const ModelFacts &facts) {
  if (facts.num_attention_heads <= 0 || facts.num_key_value_heads <= 0 || facts.intermediate_size <= 0)
    return gpus;
  for (int w = gpus; w >= 2; --w)
    if (tp_width_blocker(facts, w).empty()) return w;
  return 1;
}

TpChoice choose_tp_width(const NodeProbe &node, const ModelFacts &facts) {
  TpChoice out;
  const int n = node.gpu_count();
  if (n < 2) return out;
  std::vector<int> order;
  for (int w = 2; w <= n; w *= 2) order.push_back(w);
  for (int w = 3; w <= n; ++w)
    if ((w & (w - 1)) != 0) order.push_back(w);
  const GpuInfo &smallest = *node.smallest_gpu();
  for (const int w : order) {
    if (const std::string why = tp_width_blocker(facts, w); !why.empty()) {
      out.tried.push_back(std::to_string(w) + " (" + why + ")");
      continue;
    }
    const FitCheck c = check_tp_fit(smallest, facts, w);
    if (!c.known) {
      out.tried.push_back(std::to_string(w) + " (the weights or the KV size are unknown)");
      continue;
    }
    out.tried.push_back(std::to_string(w) + " (needs " + gb(c.need) + " per GPU of " + gb(c.gpu_memory) + ")");
    if (c.fits) {
      out.width = w;
      out.fit = c;
      return out;
    }
  }
  return out;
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
  std::set<std::string> allowed = {"gpu_family", "every_gpu_family_in", "gpus", "gpus_min",
                                   "weights_max_gpu_share", "copy_fits_smallest_gpu"};
  if (for_notes) allowed.insert({"layout", "group_size_max"});
  check_keys(j, where, allowed);
  When w;
  if (const json *v = get(j, "gpu_family")) w.gpu_family = str_list(*v, where + ".gpu_family");
  if (const json *v = get(j, "every_gpu_family_in"))
    w.every_gpu_family_in = str_list(*v, where + ".every_gpu_family_in");
  if (const json *v = get(j, "gpus")) w.gpus = positive_int(*v, where + ".gpus");
  if (const json *v = get(j, "gpus_min")) w.gpus_min = positive_int(*v, where + ".gpus_min");
  if (const json *v = get(j, "weights_max_gpu_share")) {
    if (!v->is_number() || v->get<double>() <= 0.0 || v->get<double>() > 1.0)
      fail(where + ".weights_max_gpu_share", "must be a number above 0 and at most 1");
    w.weights_max_gpu_share = v->get<double>();
  }
  if (const json *v = get(j, "copy_fits_smallest_gpu")) {
    if (!v->is_boolean() || !v->get<bool>()) fail(where + ".copy_fits_smallest_gpu", "must be true when present");
    w.copy_fits_smallest_gpu = true;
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
  if (!w.every_gpu_family_in.empty() && !node.every_gpu_family_in(w.every_gpu_family_in)) return false;
  if (w.gpus && n != *w.gpus) return false;
  if (w.gpus_min && n < *w.gpus_min) return false;
  if (w.weights_max_gpu_share) {
    // The smallest GPU: every copy must fit the card it lands on (audit AC-8).
    const uint64_t memory = node.min_gpu_memory_bytes();
    if (facts.approx_weight_bytes == 0 || memory == 0) return false;
    if (static_cast<double>(facts.approx_weight_bytes) > *w.weights_max_gpu_share * static_cast<double>(memory))
      return false;
  }
  if (w.copy_fits_smallest_gpu) {
    const GpuInfo *smallest = node.smallest_gpu();
    if (smallest == nullptr) return false;
    const FitCheck c = check_fit(*smallest, facts);
    if (!c.known || !c.fits) return false;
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
      if (rule.layout != "single" && rule.layout != "ep" && rule.layout != "replicas" && rule.layout != "tp")
        fail(where, "layout must be single, ep, replicas or tp (got \"" + rule.layout + "\")");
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
        // under ep, at every rank count) and falls back to off where it cannot run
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
  // The pre-load fit check (audit AC-1). Single and replicas both put every weight on one GPU. A
  // replicas plan puts a copy on every GPU, so it is checked against the smallest; a single
  // process runs on the first visible GPU (cuda:0), so it is checked against that one, the GPU
  // resolve_for_layout gives one process. When the copies do not fit the smallest card but one
  // process fits the first, the plan becomes single and the other GPUs are left idle. An EP plan
  // splits the experts; it is not checked here.
  if (!plan.refusal && plan.layout == "replicas") {
    const GpuInfo &smallest = *node.smallest_gpu();
    const FitCheck c = check_fit(smallest, facts);
    if (!c.known) {
      plan.decide("fit", "not checked",
                  "the resident weights, the KV bytes per token or the GPU memory are unknown; the "
                  "engine checks its pool after load");
    } else if (c.fits) {
      plan.decide("fit", gb(c.need) + " of " + gb(c.gpu_memory),
                  fit_numbers(c) + " fit the smallest GPU, " + smallest.name + ", so every copy fits");
    } else {
      const int n = node.gpu_count();
      plan.layout = "single";
      plan.group_size = 1;
      plan.groups = 1;
      plan.decide("layout", "single GPU",
                  "one copy per GPU does not fit the smallest, " + smallest.name + " (" +
                      fit_numbers(c) + " = " + gb(c.need) + " of " + gb(c.gpu_memory) +
                      "); one process on the first GPU, " + node.gpus.front().name + ", and the other " +
                      std::to_string(n - 1) + " GPU(s) left idle");
    }
  }
  if (!plan.refusal && plan.layout == "single") {
    const GpuInfo &first = node.gpus.front();
    const FitCheck c = check_fit(first, facts);
    if (!c.known) {
      plan.decide("fit", "not checked",
                  "the resident weights, the KV bytes per token or the GPU memory are unknown; the "
                  "engine checks its pool after load");
    } else if (c.fits) {
      plan.decide("fit", gb(c.need) + " of " + gb(c.gpu_memory),
                  fit_numbers(c) + " fit the GPU the process runs on, the first, " + first.name);
    } else {
      std::string tp = "profile " + name_ + " has no rule for it.";
      if (node.gpu_count() < 2) tp = "needs 2 or more GPUs; this node has 1.";
      else if (has_layout_rule("tp")) tp = "profile " + name_ + " plans it on no GPU of this kind and count.";
      plan.refusal = fit_refusal_text(node, first, facts, c, name_, has_layout_rule("ep"), tp);
    }
  }
  // The layout above stays in the plan for the log. The refusal wins over a node-side one
  // ("no GPU is visible"): a checkpoint the loader refuses fails on every node.
  if (auto why = checkpoint_refusal(facts, extra_checkpoint_quant_)) plan.refusal = std::move(*why);
  return plan;
}

bool ServingProfile::has_layout_rule(const std::string &layout) const {
  for (const auto &r : rules_)
    if (!r.refuse && r.layout == layout) return true;
  return false;
}

void ServingProfile::resolve_tp(ServingPlan &plan, const NodeProbe &node, const ModelFacts &facts,
                                const std::string &reason, const std::string &evidence) const {
  const int n = node.gpu_count();
  const GpuInfo &first = node.gpus.front();
  const GpuInfo &smallest = *node.smallest_gpu();
  const FitCheck first_fit = check_fit(first, facts);
  if (!first_fit.known) {
    plan.decide("layout", "single GPU",
                "the resident weights, the KV bytes per token or the GPU memory are unknown, so "
                "neither a copy per GPU nor a tensor-parallel width can be sized; one process");
    return;
  }
  // A GPU that holds a whole copy runs it as one process: no all-reduce per layer. On a mixed rig
  // the smallest card may miss a copy that the first one holds.
  if (first_fit.fits) {
    const FitCheck s = check_fit(smallest, facts);
    plan.decide("layout", "single GPU",
                "one copy per GPU does not fit the smallest, " + smallest.name + " (" + fit_numbers(s) +
                    " = " + gb(s.need) + " of " + gb(s.gpu_memory) + "); one process on the first GPU, " +
                    first.name + ", and the other " + std::to_string(n - 1) +
                    " GPU(s) left idle. Tensor parallelism is not chosen while one GPU holds a whole copy");
    return;
  }
  for (const auto &g : node.gpus) {
    if (!check_fit(g, facts).fits) continue;
    plan.decide("layout", "single GPU",
                "a whole copy fits " + g.name + " but not the first visible GPU, " + first.name +
                    ", where a single process runs");
    plan.refusal = fit_refusal_text(node, first, facts, first_fit, name_, has_layout_rule("ep"),
                                    "not chosen: a whole copy fits another visible GPU, where one "
                                    "process needs no all-reduce.");
    return;
  }
  const TpChoice t = choose_tp_width(node, facts);
  std::string tried;
  for (const auto &x : t.tried) tried += (tried.empty() ? "" : ", ") + x;
  if (t.width == 0) {
    plan.decide("layout", "single GPU",
                "no tensor-parallel width splits the model and fits the smallest GPU, " + smallest.name +
                    " (widths tried: " + tried + ")");
    plan.refusal = fit_refusal_text(node, first, facts, first_fit, name_, has_layout_rule("ep"),
                                    "widths tried, each rank on the smallest GPU, " + smallest.name +
                                        ": " + tried + "; none fits.");
    return;
  }
  const int w = t.width;
  plan.layout = "tp";
  plan.group_size = w;
  plan.groups = n / w;
  const int idle = n - w * plan.groups;
  std::string label = std::to_string(plan.groups) + " TP group(s) of " + std::to_string(w) + " ranks";
  label += plan.groups == 1 ? ", rank 0 serves HTTP" : ", behind tnd-node-router --on-dead fail";
  if (idle) label += ", " + std::to_string(idle) + " GPU(s) idle";
  plan.decide("layout", label, reason + " (widths tried: " + tried + ")", evidence);
  plan.decide("fit", gb(t.fit.need) + " of " + gb(t.fit.gpu_memory) + " per GPU",
              "one rank of " + std::to_string(w) + ": " + fit_numbers(t.fit) +
                  " (weights / " + std::to_string(w) + ", the KV pool at this rank's KV heads) fit the "
                  "smallest GPU, " + smallest.name);
  if (w > facts.num_key_value_heads)
    plan.decide("kv-heads", "replicated",
                "the TP width " + std::to_string(w) + " is above the model's " +
                    std::to_string(facts.num_key_value_heads) + " KV heads: each rank holds one KV head "
                    "(head rank x " + std::to_string(facts.num_key_value_heads) + " / " + std::to_string(w) +
                    "), shared by " + std::to_string(w / facts.num_key_value_heads) +
                    " ranks (python/tnd/config.py:tp_shard_dims, vLLM's scheme)");
}

ServingPlan ServingProfile::resolve_layout(const NodeProbe &node, const ModelFacts &facts) const {
  ServingPlan plan;
  plan.profile = name_;
  const int n = node.gpu_count();
  if (n == 0) {
    plan.refusal = refuse_without_gpu_ + kCpuOnlyText;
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
    } else if (rule->layout == "tp") {
      resolve_tp(plan, node, facts, reason, rule->evidence);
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
  plan.groups = (layout == "ep" || layout == "tp") ? groups : 1;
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
  // ep and tp span GPUs: their settings come from the first rule written for that layout.
  const bool ep = layout == "ep" || layout == "tp";
  // One process's view of the node: a replica copy, like a single process, owns one GPU.
  NodeProbe view = node;
  if (!ep && view.gpus.size() > 1) view.gpus.resize(1);
  const Rule *rule = nullptr;
  for (const auto &r : rules_) {
    if (!holds(r.when, view, facts, nullptr)) continue;
    if (ep && (r.refuse || r.layout != layout)) continue;  // the first rule written for the layout
    rule = &r;
    break;
  }
  const std::string scope =
      ep ? "the profile's " + std::string(layout == "ep" ? "EP" : "TP") + " rule for " + node.describe()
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
  ServingPlan plan;
  bool matched = false;
  for (const auto &p : profiles)
    if (p.matches(facts)) {
      plan = p.resolve_for_layout(node, facts, layout, group_size, groups);
      matched = true;
      break;
    }
  if (!matched) {
    plan = operator_plan("operator", layout, group_size, groups);
    plan.decide("per-process settings", "none",
                facts.config_read ? "no serving profile for this model"
                                  : "config.json could not be read, so no profile applies");
    if (auto why = checkpoint_refusal(facts, {})) plan.refusal = std::move(*why);
  }
  // A TP width the loader would refuse (python/tnd/config.py:tp_shard_dims) is refused here,
  // before a rank starts. Unknown geometry is left to the loader.
  if (layout == "tp" && !plan.refusal && facts.num_attention_heads > 0 && facts.intermediate_size > 0) {
    if (const std::string why = tp_width_blocker(facts, group_size); !why.empty())
      plan.refusal = "--layout tp --group-size " + std::to_string(group_size) + " cannot split " +
                     facts.model + ": " + why + ". python/tnd/config.py:tp_shard_dims refuses the same "
                     "width at load. Widths that split it: " +
                     [&] {
                       std::string ok;
                       for (int w = 2; w <= std::max(2, node.gpu_count()); ++w)
                         if (tp_width_blocker(facts, w).empty()) ok += (ok.empty() ? "" : ", ") + std::to_string(w);
                       return ok.empty() ? std::string("none on this node") : ok;
                     }() + ".";
  }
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
  if (node.gpu_count() == 0) plan.refusal = std::string("no GPU is visible to this process") + kCpuOnlyText;
  if (auto why = checkpoint_refusal(facts, {})) plan.refusal = std::move(*why);
  return plan;
}

}  // namespace tnd::serve_auto
