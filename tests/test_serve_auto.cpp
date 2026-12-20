// tnd-serve (csrc/serve_auto/): the DeepSeek-V4-Flash profile file, the
// resolver, the probe parsing, the argv rules, and the supervisor run for real
// against fake ranks and a fake router. Ports every case of the removed
// tests/test_serve_auto_layout_v4_flash.py and tests/test_serve_ep_launch.py.
// GPU-free.

#include <gtest/gtest.h>

#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <thread>

#include "csrc/serve_auto/launch.h"
#include "csrc/serve_auto/model_config.h"
#include "csrc/serve_auto/node_probe.h"
#include "csrc/serve_auto/proc.h"
#include "csrc/serve_auto/qix_settings.h"
#include "csrc/serve_auto/serving_profile.h"

namespace fs = std::filesystem;
using nlohmann::json;
using namespace tnd::serve_auto;

namespace {

const json kV4Flash = {{"model_type", "deepseek_v4"},
                       {"architectures", {"DeepseekV4ForCausalLM"}},
                       {"n_routed_experts", 256},
                       {"compress_ratios", {0, 0, 4, 128, 4}}};
const json kV41 = {{"model_type", "deepseek_v41"},
                   {"architectures", {"DeepseekV41ForCausalLM"}},
                   {"text_config", {{"n_routed_experts", 256}, {"compress_ratios", {4, 128}}}}};
const json kLlama = {{"model_type", "llama"}, {"architectures", {"LlamaForCausalLM"}}};
// Real dense configs, with the fields the weight estimate reads.
json qwen2(int layers, int hidden, int inter, int heads, int kv_heads) {
  return {{"model_type", "qwen2"},        {"architectures", {"Qwen2ForCausalLM"}},
          {"num_hidden_layers", layers},  {"hidden_size", hidden},
          {"intermediate_size", inter},   {"num_attention_heads", heads},
          {"num_key_value_heads", kv_heads}, {"vocab_size", 152064}};
}
const json kQwen7B = qwen2(28, 3584, 18944, 28, 4);     // 15.2 GB
const json kQwen14B = qwen2(48, 5120, 13824, 40, 8);    // 29.5 GB
const json kQwen32B = qwen2(64, 5120, 27648, 40, 8);    // 65.5 GB
// Real MoE configs (the fields the estimate reads), from each model's config.json.
json gpt_oss(int layers, int experts) {
  return {{"model_type", "gpt_oss"},      {"architectures", {"GptOssForCausalLM"}},
          {"num_hidden_layers", layers},  {"hidden_size", 2880},
          {"intermediate_size", 2880},    {"num_attention_heads", 64},
          {"num_key_value_heads", 8},     {"head_dim", 64},
          {"vocab_size", 201088},         {"num_local_experts", experts},
          {"num_experts_per_tok", 4},     {"tie_word_embeddings", false},
          {"quantization_config", {{"quant_method", "mxfp4"}}}};
}
const json kGptOss120B = gpt_oss(36, 128);  // checkpoint ~65 GB
const json kGptOss20B = gpt_oss(24, 32);    // checkpoint ~13.8 GB
json qwen3_moe(int layers, int hidden, int heads, int moe_inter, bool fp8) {
  json j = {{"model_type", "qwen3_moe"},     {"architectures", {"Qwen3MoeForCausalLM"}},
            {"num_hidden_layers", layers},   {"hidden_size", hidden},
            {"intermediate_size", 4 * hidden}, {"moe_intermediate_size", moe_inter},
            {"num_attention_heads", heads},  {"num_key_value_heads", 4},
            {"head_dim", 128},               {"vocab_size", 151936},
            {"num_experts", 128},            {"num_experts_per_tok", 8}};
  if (fp8) j["quantization_config"] = {{"quant_method", "fp8"}, {"weight_block_size", {128, 128}}};
  return j;
}
const json kQwen3_235B_FP8 = qwen3_moe(94, 4096, 64, 1536, true);  // ~236 GB
const json kQwen3_30B = qwen3_moe(48, 2048, 32, 768, false);       // ~61 GB bf16

const GpuInfo kB200{"NVIDIA B200", 179ull << 30, 10, 0};
const GpuInfo kB300{"NVIDIA B300 SXM6 AC", 268ull << 30, 10, 3};
const GpuInfo kH100{"NVIDIA H100 80GB HBM3", 80ull << 30, 9, 0};
const GpuInfo kH200{"NVIDIA H200", 141ull << 30, 9, 0};
const GpuInfo kOther{"NVIDIA RTX PRO 6000", 96ull << 30, 12, 0};

NodeProbe node(const GpuInfo &g, int n) {
  NodeProbe p;
  p.gpus.assign(n, g);
  p.host_mem_available_bytes = 1500ull << 30;
  return p;
}

ModelFacts facts(const json &cfg = kV4Flash, const std::string &model = "deepseek-ai/DeepSeek-V4-Flash") {
  return facts_from_config(model, &cfg);
}

const std::vector<ServingProfile> &profiles() {
  static const std::vector<ServingProfile> p = load_profiles(TND_SERVE_PROFILE_SOURCE_DIR);
  return p;
}

ServingPlan plan_for(const GpuInfo &g, int n, const json &cfg = kV4Flash) {
  return resolve_plan(profiles(), node(g, n), facts(cfg));
}

const Decision *find(const ServingPlan &p, const std::string &key) {
  for (const auto &d : p.decisions)
    if (d.key == key) return &d;
  return nullptr;
}

}  // namespace

// ---- profile selection ------------------------------------------------------

TEST(ServeAutoProfile, ShippedProfilesLoad) {
  ASSERT_EQ(profiles().size(), 5u);  // sorted by file name
  EXPECT_EQ(profiles()[0].name(), "deepseek-v4-flash");
  EXPECT_EQ(profiles()[1].name(), "deepseek-v41-flash");
  EXPECT_EQ(profiles()[2].name(), "dense-one-gpu");
  EXPECT_EQ(profiles()[3].name(), "moe-hopper");
  EXPECT_EQ(profiles()[4].name(), "qwen3_5-moe-hopper");
}

TEST(ServeAutoProfile, V4FlashSelectsItsProfile) {
  EXPECT_EQ(plan_for(kB200, 4).profile, "deepseek-v4-flash");
}

// V4.1 has its own profile since 2026-11-25 (deepseek-v41-flash.json): EP4 on 4x B200, and the
// rule hands every rank TND_V41_SERVE=1. Before, it fell to "default" (one process, which cannot
// hold the model).
TEST(ServeAutoProfile, V41GetsItsProfileAndDenseModelsTheirOwnProfile) {
  const auto v41 = plan_for(kB200, 4, kV41);
  EXPECT_EQ(v41.profile, "deepseek-v41-flash");
  EXPECT_EQ(v41.layout, "ep");
  EXPECT_EQ(resolve_plan(profiles(), node(kB200, 4), facts(kLlama, "meta-llama/x")).profile,
            "dense-one-gpu");
}

TEST(ServeAutoProfile, DefaultKeepsOneProcess) {
  const auto plan = plan_for(kB200, 4, kLlama);
  EXPECT_EQ(plan.layout, "single");
  EXPECT_FALSE(plan.needs_group_launch());
  EXPECT_FALSE(plan.refusal.has_value());
}

TEST(ServeAutoProfile, UnreadableConfigGetsTheDefaultAndSaysWhy) {
  const auto plan = resolve_plan(profiles(), node(kB200, 4), facts_from_config("x", nullptr));
  EXPECT_EQ(plan.profile, "default");
  EXPECT_NE(plan.decisions.at(0).reason.find("config.json could not be read"), std::string::npos);
}

TEST(ServeAutoProfile, ExpertCountMustMatch) {
  json cfg = kV4Flash;
  cfg["n_routed_experts"] = 384;
  EXPECT_EQ(plan_for(kB200, 4, cfg).profile, "default");
}

// ---- V4-Flash layout rules --------------------------------------------------

TEST(ServeAutoV4Flash, OneB200RunsSingleAt095) {
  const auto plan = plan_for(kB200, 1);
  EXPECT_EQ(plan.layout, "single");
  EXPECT_EQ(plan.args, (std::map<std::string, std::string>{{"gpu-memory-utilization", "0.95"}}));
  ASSERT_NE(find(plan, "gpu-memory-utilization"), nullptr);
}

TEST(ServeAutoV4Flash, TwoAndFourB200RunOneEpGroup) {
  for (int n : {2, 4}) {
    const auto plan = plan_for(kB200, n);
    EXPECT_EQ(plan.layout, "ep");
    EXPECT_EQ(plan.group_size, n);
    EXPECT_EQ(plan.groups, 1);
    EXPECT_TRUE(plan.needs_group_launch());
    EXPECT_TRUE(plan.args.empty());
  }
}

TEST(ServeAutoV4Flash, EightB200RunTwoEp4GroupsNotEp8) {
  const auto plan = plan_for(kB200, 8);
  EXPECT_EQ(plan.layout, "ep");
  EXPECT_EQ(plan.group_size, 4);
  EXPECT_EQ(plan.groups, 2);
}

TEST(ServeAutoV4Flash, SixB200LeaveTwoGpusIdleAndSaySo) {
  const auto plan = plan_for(kB200, 6);
  EXPECT_EQ(plan.group_size, 4);
  EXPECT_EQ(plan.groups, 1);
  EXPECT_NE(find(plan, "layout")->value.find("2 GPU(s) idle"), std::string::npos);
}

// Since 2026-11-25 V4-Flash on 2+ B300 runs as EP groups of at most 4 ranks, like B200: on one
// 4x B300, EP4 beat 4 replicas on 6 of 7 benchmark workloads with the fixes of PR #1036.
TEST(ServeAutoV4Flash, FourB300RunOneEp4Group) {
  const auto plan = plan_for(kB300, 4);
  EXPECT_EQ(plan.layout, "ep");
  EXPECT_EQ(plan.group_size, 4);
  EXPECT_EQ(plan.groups, 1);
  EXPECT_TRUE(plan.needs_group_launch());
  EXPECT_TRUE(plan.args.empty());
}

// Boundary: one B300 stays a single process; eight make two EP4 groups, never one EP8 group.
TEST(ServeAutoV4Flash, OneB300IsSingleEightB300AreTwoEp4Groups) {
  EXPECT_EQ(plan_for(kB300, 1).layout, "single");
  const auto two = plan_for(kB300, 2);
  EXPECT_EQ(two.layout, "ep");
  EXPECT_EQ(two.group_size, 2);
  const auto eight = plan_for(kB300, 8);
  EXPECT_EQ(eight.layout, "ep");
  EXPECT_EQ(eight.group_size, 4);
  EXPECT_EQ(eight.groups, 2);
}

// The B300 rule's reason is what the engine logs as its justification at every start, so a figure
// in it is a claim the project is making. It must say what the flip measured and that only 4x B300
// is measured, and neither it nor its evidence may offer the figures withdrawn on 2026-11-14
// ("16,806 total tok/s/GPU", from one benchmark run). The runs behind it (date, cells) are its
// evidence, logged only with TND_AUTOCONFIG_EVIDENCE=1.
TEST(ServeAutoV4Flash, B300ReasonCitesTheFlipMeasurementAndNoWithdrawnFigure) {
  const auto plan = plan_for(kB300, 4); // find() returns a pointer into the plan: keep it alive
  const auto *d = find(plan, "layout");
  ASSERT_NE(d, nullptr);
  const std::string &r = d->reason;
  EXPECT_NE(r.find("6 of 7 benchmark workloads"), std::string::npos);
  EXPECT_NE(r.find("Only 4x B300 is measured"), std::string::npos);
  for (const std::string *text : {&d->reason, &d->evidence})
    for (const char *withdrawn : {"16,806", "39115492614"})
      EXPECT_EQ(text->find(withdrawn), std::string::npos) << withdrawn;
}


// The dense and MoE profiles' replicas reasons quoted the same withdrawn figure as the B300 rule
// above (16,806 total tok/s/GPU) as live evidence. Both must cite the 2026-11-05
// run instead, in their evidence: `tnd-serve` logs the reason at every start, and the evidence only
// with TND_AUTOCONFIG_EVIDENCE=1.
TEST(ServeAutoProfiles, ReplicasReasonsDoNotCiteWithdrawnEvidence) {
  const auto moe = resolve_plan(profiles(), node(kH100, 2), facts(kGptOss20B, "openai/gpt-oss-20b"));
  const auto dense = resolve_plan(profiles(), node(kH100, 2), facts(kQwen7B, "Qwen/Qwen2.5-7B"));
  EXPECT_EQ(moe.profile, "moe-hopper");
  EXPECT_EQ(dense.profile, "dense-one-gpu");
  for (const ServingPlan *plan : {&moe, &dense}) {
    ASSERT_EQ(plan->layout, "replicas") << plan->profile;
    const auto *d = find(*plan, "layout");
    ASSERT_NE(d, nullptr) << plan->profile;
    for (const std::string *text : {&d->reason, &d->evidence}) {
      EXPECT_EQ(text->find("16,806"), std::string::npos) << plan->profile;
      EXPECT_EQ(text->find("39115492614"), std::string::npos) << plan->profile;
    }
    // Another model's run is evidence, not the reason.
    EXPECT_EQ(d->reason.find("DeepSeek-V4-Flash"), std::string::npos) << plan->profile;
  }
}

TEST(ServeAutoV4Flash, HopperIsRefusedWithAReason) {
  const auto plan = plan_for(kH200, 8);
  ASSERT_TRUE(plan.refusal.has_value());
  EXPECT_NE(plan.refusal->find("Hopper"), std::string::npos);
  EXPECT_NE(plan.refusal->find("NVIDIA H200"), std::string::npos);
  // The dated faults behind it are the rule's evidence, not the refusal text.
  EXPECT_EQ(plan.refusal->find("2026-"), std::string::npos);
}

TEST(ServeAutoV4Flash, NoGpuIsRefused) {
  EXPECT_TRUE(resolve_plan(profiles(), NodeProbe{}, facts()).refusal.has_value());
}

TEST(ServeAutoV4Flash, UnmeasuredGpuSaysUnmeasured) {
  const auto plan = plan_for(kOther, 4);
  EXPECT_EQ(plan.layout, "ep");
  EXPECT_NE(find(plan, "layout")->reason.find("unmeasured on NVIDIA RTX PRO 6000"), std::string::npos);
}

TEST(ServeAutoV4Flash, TensorParallelIsNeverChosen) {
  for (const auto &g : {kB200, kB300, kOther})
    for (int n : {1, 2, 4, 8}) EXPECT_NE(plan_for(g, n).layout, "tp");
}

TEST(ServeAutoV4Flash, EveryDecisionCarriesAReasonAndKvPolicyIsLogged) {
  const auto plan = plan_for(kB200, 4);
  for (const auto &d : plan.decisions) EXPECT_FALSE(d.reason.empty()) << d.key;
  for (const char *k : {"kv prefix cache", "kv window"}) EXPECT_NE(find(plan, k), nullptr) << k;
  // The host tier is model-agnostic (--kv-host-tier-gib, any model): no V4-Flash note.
  EXPECT_EQ(find(plan, "kv host tier"), nullptr);
}

// The MoE note says what the rank does: MegaMoE on by code default (TND_V4_FFN=auto). Until
// 2026-11-10 it logged "candidate not applied" while every EP rank converted 43 layers
// (review-2026-11-10-autoconfig-optimality, D7). The plan sets no TND_V4_FFN of its own.
TEST(ServeAutoV4Flash, MoeNoteMatchesTheCodeDefault) {
  for (const auto &plan : {plan_for(kB200, 4), plan_for(kB200, 1), plan_for(kB300, 4)}) {
    EXPECT_EQ(plan.env.count("TND_V4_FFN"), 0u);
    const auto *d = find(plan, "MoE FFN");
    ASSERT_NE(d, nullptr);
    EXPECT_NE(d->value.find("MegaMoE"), std::string::npos);
    EXPECT_EQ(find(plan, "candidate not applied"), nullptr);
  }
}

TEST(ServeAutoV4Flash, EpWidthMustDivideTheExperts) {
  EXPECT_EQ(ep_group_size(8, 256, 4), 4);
  EXPECT_EQ(ep_group_size(3, 256, 4), 2);
  EXPECT_EQ(ep_group_size(3, 9, 4), 3);
  EXPECT_EQ(ep_group_size(4, 7, 4), 1);
  EXPECT_EQ(ep_group_size(6, std::nullopt, 4), 4);
}

// ---- profile file validation -----------------------------------------------

TEST(ServeAutoProfileFile, UnknownKeysAndMissingEvidenceAreErrors) {
  const json base = {{"name", "x"},
                     {"match", {{"model_type_prefix", {"x"}}}},
                     {"rules", {{{"layout", "single"}, {"reason", "measured"}}}}};
  EXPECT_NO_THROW(ServingProfile::from_json(base, "t"));
  json bad = base;
  bad["evidence"] = "the run";
  bad["rules"][0]["evidence"] = "the run";
  EXPECT_NO_THROW(ServingProfile::from_json(bad, "t"));  // "evidence" is optional text
  bad["rules"][0]["evidence"] = 1;
  EXPECT_THROW(ServingProfile::from_json(bad, "t"), std::runtime_error);
  bad = base;
  bad["rulez"] = json::array();
  EXPECT_THROW(ServingProfile::from_json(bad, "t"), std::runtime_error);
  bad = base;
  bad["rules"][0].erase("reason");
  EXPECT_THROW(ServingProfile::from_json(bad, "t"), std::runtime_error);
  bad = base;
  bad["rules"][0]["layout"] = "pp";
  EXPECT_THROW(ServingProfile::from_json(bad, "t"), std::runtime_error);
  bad = base;
  bad["rules"][0]["layout"] = "tp";
  EXPECT_NO_THROW(ServingProfile::from_json(bad, "t"));  // tp takes its width from the model
  bad["rules"][0]["max_group"] = 4;
  EXPECT_THROW(ServingProfile::from_json(bad, "t"), std::runtime_error);
  bad = base;
  bad["rules"][0]["when"] = {{"copy_fits_smallest_gpu", false}};
  EXPECT_THROW(ServingProfile::from_json(bad, "t"), std::runtime_error);  // true or absent
  bad = base;
  bad["rules"][0]["layout"] = "ep";
  EXPECT_THROW(ServingProfile::from_json(bad, "t"), std::runtime_error);  // ep needs max_group
  bad = base;
  bad["rules"][0]["args"] = {{"--gpu-memory-utilization", "0.9"}};
  EXPECT_THROW(ServingProfile::from_json(bad, "t"), std::runtime_error);
}

TEST(ServeAutoProfileFile, ANewModelIsAFile) {
  const fs::path dir = fs::temp_directory_path() / ("tnd_serve_profiles_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  fs::copy_file(fs::path(TND_SERVE_PROFILE_SOURCE_DIR) / "deepseek-v4-flash.json", dir / "a.json",
                fs::copy_options::overwrite_existing);
  std::ofstream(dir / "b.json") << R"({"name": "llama", "match": {"model_type_prefix": ["llama"]},
    "rules": [{"layout": "replicas", "reason": "test rule"}]})";
  const auto loaded = load_profiles(dir.string());
  ASSERT_EQ(loaded.size(), 2u);
  const auto plan = resolve_plan(loaded, node(kB200, 4), facts(kLlama, "meta-llama/x"));
  EXPECT_EQ(plan.profile, "llama");
  EXPECT_EQ(plan.layout, "replicas");
  std::ofstream(dir / "c.json") << R"({"name": "llama", "match": {}, "rules": [{"layout": "single", "reason": "r"}]})";
  EXPECT_THROW(load_profiles(dir.string()), std::runtime_error);  // duplicate name
  fs::remove_all(dir);
}

// ---- dense models that fit one GPU (H2) ---------------------------------------

// Replicas on 2 and 4 GPUs: one whole copy per GPU, behind the node router.
TEST(ServeAutoDense, AModelThatFitsGetsOneReplicaPerGpuOnTwoAndFourGpus) {
  for (int gpus : {2, 4}) {
    const auto plan = resolve_plan(profiles(), node(kH100, gpus), facts(kQwen7B, "Qwen/Qwen2.5-7B"));
    EXPECT_EQ(plan.profile, "dense-one-gpu") << gpus;
    EXPECT_EQ(plan.layout, "replicas") << gpus;
    EXPECT_EQ(plan.group_size, gpus);
    EXPECT_EQ(plan.gpus_used(), gpus);
    EXPECT_TRUE(plan.needs_group_launch());
    EXPECT_TRUE(plan.args.empty());  // no flag is set for the operator
    EXPECT_FALSE(plan.refusal.has_value());
  }
  // The 14B model (29.5 GB) fits an 80 GiB card too.
  EXPECT_EQ(resolve_plan(profiles(), node(kH100, 4), facts(kQwen14B, "Qwen/Qwen2.5-14B")).layout,
            "replicas");
}

TEST(ServeAutoDense, OneGpuIsOneProcess) {
  for (const json &cfg : {kQwen7B, kQwen32B}) {  // the fit test does not apply to one GPU
    const auto plan = resolve_plan(profiles(), node(kH100, 1), facts(cfg, "Qwen/x"));
    EXPECT_EQ(plan.profile, "dense-one-gpu");
    EXPECT_EQ(plan.layout, "single");
    EXPECT_FALSE(plan.needs_group_launch());
  }
}

// The boundary: a model past 60% of the card is not replicated; the same model on a larger
// card is. Tensor parallelism is never chosen.
TEST(ServeAutoDense, AModelPastTheShareStaysOneProcessAndSaysWhy) {
  const auto small = resolve_plan(profiles(), node(kH100, 4), facts(kQwen32B, "Qwen/Qwen2.5-32B"));
  EXPECT_EQ(small.layout, "single");
  ASSERT_NE(find(small, "layout"), nullptr);
  EXPECT_NE(find(small, "layout")->reason.find("not known to fit"), std::string::npos);
  const auto big = resolve_plan(profiles(), node(kH200, 4), facts(kQwen32B, "Qwen/Qwen2.5-32B"));
  EXPECT_EQ(big.layout, "replicas");  // 65.5 GB is under 60% of 141 GiB
  EXPECT_EQ(big.group_size, 4);
}

// A config that lacks the fields the estimate needs reads as "unknown", never as "fits".
TEST(ServeAutoDense, UnknownWeightsAreNotReplicated) {
  const auto plan = resolve_plan(profiles(), node(kH100, 4), facts(kLlama, "meta-llama/x"));
  EXPECT_EQ(plan.profile, "dense-one-gpu");
  EXPECT_EQ(plan.layout, "single");
  EXPECT_FALSE(plan.needs_group_launch());
}

TEST(ServeAutoDense, MixtureOfExpertsModelsDoNotMatch) {
  json moe = kQwen7B;
  moe["model_type"] = "qwen2_moe";
  moe["architectures"] = {"Qwen2MoeForCausalLM"};
  EXPECT_EQ(resolve_plan(profiles(), node(kH100, 4), facts(moe, "Qwen/x")).profile, "default");
}

// The estimate matches the checkpoint sizes it stands for, within 1%.
TEST(ServeAutoConfig, WeightEstimateFollowsGroupedAttentionAndTiedEmbeddings) {
  EXPECT_NEAR(static_cast<double>(facts(kQwen7B).approx_weight_bytes), 15.23e9, 0.15e9);
  EXPECT_NEAR(static_cast<double>(facts(kQwen14B).approx_weight_bytes), 29.54e9, 0.3e9);
  EXPECT_NEAR(static_cast<double>(facts(kQwen32B).approx_weight_bytes), 65.52e9, 0.65e9);
  json tied = kQwen7B;
  tied["tie_word_embeddings"] = true;
  // Tying removes one vocab x hidden matrix: 152064 * 3584 * 2 bytes.
  EXPECT_EQ(facts(kQwen7B).approx_weight_bytes - facts(tied).approx_weight_bytes,
            static_cast<uint64_t>(152064ull * 3584ull * 2ull));
  EXPECT_EQ(facts(kLlama).approx_weight_bytes, 0u);  // fields missing
  EXPECT_EQ(facts_from_config("x", nullptr).approx_weight_bytes, 0u);
}

TEST(ServeAutoProfileFile, TheWeightShareMustBeInsideZeroToOne) {
  json base = {{"name", "x"},
               {"match", {{"model_type_prefix", {"x"}}}},
               {"rules", {{{"when", {{"weights_max_gpu_share", 0.6}}}, {"layout", "single"}, {"reason", "r"}}}}};
  EXPECT_NO_THROW(ServingProfile::from_json(base, "t"));
  for (const json &bad : {json(0), json(-0.5), json(1.5), json("0.6")}) {
    json p = base;
    p["rules"][0]["when"]["weights_max_gpu_share"] = bad;
    EXPECT_THROW(ServingProfile::from_json(p, "t"), std::runtime_error) << bad.dump();
  }
}

// ---- probe ------------------------------------------------------------------

TEST(ServeAutoProbe, AllGpusWithoutCudaVisibleDevices) {
  const std::vector<GpuInfo> machine(4, kB200);
  const auto gpus = select_visible(machine, nullptr);
  EXPECT_EQ(gpus.size(), 4u);
  NodeProbe p;
  p.gpus = gpus;
  EXPECT_EQ(p.gpu_family(), "b200");
}

TEST(ServeAutoProbe, CudaVisibleDevicesWins) {
  std::vector<GpuInfo> machine(4, kB200);
  machine[2] = kB300;
  const auto gpus = select_visible(machine, "2");
  ASSERT_EQ(gpus.size(), 1u);
  EXPECT_EQ(gpus[0].name, kB300.name);
  EXPECT_TRUE(select_visible(machine, "").empty());
  EXPECT_EQ(select_visible(machine, "GPU-aaaa,GPU-bbbb").size(), 2u);
  EXPECT_EQ(select_visible(machine, "1,9").size(), 1u);
}

TEST(ServeAutoProbe, FamilyFromNameThenCapability) {
  NodeProbe p;
  p.gpus = {GpuInfo{"Unnamed", 0, 10, 3}};
  EXPECT_EQ(p.gpu_family(), "b300");
  p.gpus = {GpuInfo{"NVIDIA H100 80GB HBM3", 0, 9, 0}};
  EXPECT_EQ(p.gpu_family(), "h100");
  EXPECT_EQ(NodeProbe{}.gpu_family(), "none");
}

// Hopper (plan defect D6). Before this, `gpu_family` found Hopper by name only, and
// "GH200" contains "H200", so a Grace Hopper node read as an H200.
TEST(ServeAutoProbe, GraceHopperIsNotAnH200) {
  NodeProbe p;
  p.gpus = {GpuInfo{"NVIDIA GH200 480GB", 96ull << 30, 9, 0}};
  EXPECT_EQ(p.gpu_family(), "other");
  p.gpus = {GpuInfo{"NVIDIA GH200 144G HBM3e", 141ull << 30, 9, 0}};
  EXPECT_EQ(p.gpu_family(), "other");
  // The real H200 still reads as an H200.
  p.gpus = {GpuInfo{"NVIDIA H200", 141ull << 30, 9, 0}};
  EXPECT_EQ(p.gpu_family(), "h200");
}

// A compute-capability-9 card whose name says neither H100 nor H200 is split by
// memory. 100 GiB is the line: H100 is 80 GiB, H100 NVL 94 GiB, H200 141 GiB.
TEST(ServeAutoProbe, HopperWithoutAModelNameSplitsByMemory) {
  NodeProbe p;
  p.gpus = {GpuInfo{"NVIDIA GPU", 80ull << 30, 9, 0}};
  EXPECT_EQ(p.gpu_family(), "h100");
  p.gpus = {GpuInfo{"NVIDIA GPU", 94ull << 30, 9, 0}};
  EXPECT_EQ(p.gpu_family(), "h100");
  p.gpus = {GpuInfo{"NVIDIA GPU", (100ull << 30) - 1, 9, 0}};
  EXPECT_EQ(p.gpu_family(), "h100");
  p.gpus = {GpuInfo{"NVIDIA GPU", 100ull << 30, 9, 0}};
  EXPECT_EQ(p.gpu_family(), "h200");
  p.gpus = {GpuInfo{"NVIDIA GPU", 141ull << 30, 9, 0}};
  EXPECT_EQ(p.gpu_family(), "h200");
  // Memory unknown (0): do not guess an H200.
  p.gpus = {GpuInfo{"NVIDIA GPU", 0, 9, 0}};
  EXPECT_EQ(p.gpu_family(), "h100");
  // Not Hopper: a nameless sm_120 card stays `other`, whatever its memory.
  p.gpus = {GpuInfo{"NVIDIA GPU", 141ull << 30, 12, 0}};
  EXPECT_EQ(p.gpu_family(), "other");
}

TEST(ServeAutoProbe, HostMemoryFromMeminfo) {
  const fs::path f = fs::temp_directory_path() / ("tnd_meminfo_" + std::to_string(::getpid()));
  std::ofstream(f) << "MemTotal: 2000 kB\nMemAvailable: 1024 kB\n";
  EXPECT_EQ(probe_host_memory(f.string()), std::optional<uint64_t>(1024ull * 1024));
  fs::remove(f);
  EXPECT_FALSE(probe_host_memory("/nonexistent/meminfo").has_value());
}

TEST(ServeAutoProbe, VisibleGpuIds) {
  EXPECT_EQ(visible_gpu_ids("3, 5", 8), (std::vector<std::string>{"3", "5"}));
  EXPECT_EQ(visible_gpu_ids(nullptr, 2), (std::vector<std::string>{"0", "1"}));
}

// ---- --assume-node: a CPU box plans for a node it is not -------------------------

TEST(ServeAutoAssume, ParsesFamilyAndCount) {
  std::string why;
  const auto b200 = assumed_node("b200x4", &why);
  ASSERT_TRUE(b200.has_value()) << why;
  EXPECT_EQ(b200->gpu_count(), 4);
  EXPECT_EQ(b200->gpu_family(), "b200");
  EXPECT_EQ(assumed_node("b300x8", &why)->gpu_family(), "b300");
  EXPECT_EQ(assumed_node("h200x1", &why)->gpu_family(), "h200");
  EXPECT_EQ(assumed_node("h100x16", &why)->gpu_count(), 16);
}

TEST(ServeAutoAssume, RefusesWhatItCannotRead) {
  for (const char *spec : {"", "b200", "x4", "b200x", "b200x0", "b200x17", "b200x-1", "b200x4x", "t4x2", "B200x4", "rtx5090"}) {
    std::string why;
    EXPECT_FALSE(assumed_node(spec, &why).has_value()) << spec;
    EXPECT_NE(why.find("--assume-node"), std::string::npos) << spec << ": " << why;
  }
}

TEST(ServeAutoAssume, AnAssumedNodeGetsTheSamePlanAsTheRealOne) {
  // The tests above build nodes from kB200 and kH100 by hand. The assumed node must plan the same way.
  std::string why;
  for (const char *spec : {"b200x4", "h100x2"}) {
    const auto fake = assumed_node(spec, &why);
    ASSERT_TRUE(fake.has_value()) << why;
    const GpuInfo &gpu = std::string(spec).rfind("b200", 0) == 0 ? kB200 : kH100;
    const ServingPlan real = plan_for(gpu, fake->gpu_count());
    const ServingPlan got = resolve_plan(profiles(), *fake, facts());
    EXPECT_EQ(got.profile, real.profile) << spec;
    EXPECT_EQ(got.layout, real.layout) << spec;
    EXPECT_EQ(got.group_size, real.group_size) << spec;
    EXPECT_EQ(got.refusal.has_value(), real.refusal.has_value()) << spec;
  }
}

// ---- config.json ------------------------------------------------------------

TEST(ServeAutoConfig, FactsReadNestedTextConfig) {
  const auto f = facts(kV41);
  EXPECT_EQ(f.n_routed_experts, std::optional<int>(256));
  EXPECT_TRUE(f.has_compress_ratios);
  EXPECT_EQ(f.model_type, "deepseek_v41");
}

TEST(ServeAutoConfig, LocalDirectoryAndHubCache) {
  const fs::path root = fs::temp_directory_path() / ("tnd_cfg_" + std::to_string(::getpid()));
  fs::create_directories(root / "local");
  std::ofstream(root / "local" / "config.json") << kV4Flash.dump();
  const auto local = read_model_config((root / "local").string(), "");
  ASSERT_TRUE(local.config.has_value());
  EXPECT_EQ((*local.config)["n_routed_experts"], 256);

  const fs::path repo = root / "hub" / "models--deepseek-ai--DeepSeek-V4-Flash";
  fs::create_directories(repo / "refs");
  fs::create_directories(repo / "snapshots" / "abc123");
  std::ofstream(repo / "refs" / "main") << "abc123\n";
  std::ofstream(repo / "snapshots" / "abc123" / "config.json") << kV4Flash.dump();
  const std::string hub = (root / "hub").string();
  EXPECT_EQ(cached_config_path(hub, "deepseek-ai/DeepSeek-V4-Flash", ""),
            (repo / "snapshots" / "abc123" / "config.json").string());
  EXPECT_EQ(cached_config_path(hub, "deepseek-ai/DeepSeek-V4-Flash", "abc123"),
            (repo / "snapshots" / "abc123" / "config.json").string());
  EXPECT_EQ(cached_config_path(hub, "deepseek-ai/DeepSeek-V4-Flash", "v2"), "");
  EXPECT_EQ(cached_config_path(hub, "other/model", ""), "");
  fs::remove_all(root);
}

// ---- argv rules -------------------------------------------------------------

TEST(ServeAutoArgv, LayoutFlagsAndEnvAreRespected) {
  auto none = [](const char *) -> const char * { return nullptr; };
  auto child = [](const char *n) -> const char * {
    return std::string(n) == "TND_AUTOCONFIG_CHILD" ? "1" : nullptr;
  };
  EXPECT_EQ(layout_chosen_by_operator({"--expert-parallel-size", "4"}, none),
            std::optional<std::string>("--expert-parallel-size"));
  EXPECT_EQ(layout_chosen_by_operator({"--tensor-parallel-size=2"}, none),
            std::optional<std::string>("--tensor-parallel-size"));
  EXPECT_EQ(layout_chosen_by_operator({}, child), std::optional<std::string>("TND_AUTOCONFIG_CHILD"));
  EXPECT_FALSE(layout_chosen_by_operator({"--model", "m"}, none).has_value());
}

// D4 of review-2026-11-10-autoconfig-optimality: a world of 1 / a rank of 0 is no layout. Until
// 2026-11-10 `TND_EP_WORLD_SIZE=1` skipped the profile (one B200 lost its 0.95) and the rank
// attached the EP convoy at world 1 (-3.9 % at c64).
TEST(ServeAutoArgv, AWorldOfOneIsNoLayout) {
  auto env = [](std::map<std::string, std::string> m) {
    return [m](const char *n) -> const char * {
      auto it = m.find(n);
      return it == m.end() ? nullptr : it->second.c_str();
    };
  };
  EXPECT_FALSE(layout_chosen_by_operator({}, env({{"TND_EP_WORLD_SIZE", "1"}})).has_value());
  EXPECT_FALSE(layout_chosen_by_operator({}, env({{"TND_EP_WORLD_SIZE", "1"}, {"TND_EP_RANK", "0"}})).has_value());
  EXPECT_FALSE(layout_chosen_by_operator({}, env({{"TND_TP_WORLD_SIZE", "1"}, {"TND_TP_RANK", "0"}})).has_value());
  EXPECT_FALSE(layout_chosen_by_operator({"--expert-parallel-size", "1"}, env({})).has_value());
  EXPECT_FALSE(layout_chosen_by_operator({"--tensor-parallel-size=1", "--tp-rank", "0"}, env({})).has_value());
  // a real world is still the operator's
  EXPECT_EQ(layout_chosen_by_operator({}, env({{"TND_EP_WORLD_SIZE", "2"}})),
            std::optional<std::string>("TND_EP_WORLD_SIZE"));
  EXPECT_EQ(layout_chosen_by_operator({"--expert-parallel-size", "2", "--ep-rank", "0"}, env({})),
            std::optional<std::string>("--expert-parallel-size"));
  EXPECT_EQ(layout_chosen_by_operator({}, env({{"TND_EP_RANK", "1"}})),
            std::optional<std::string>("TND_EP_RANK"));
  // the trivial values are what the rank does not inherit
  EXPECT_EQ(trivial_layout_env(env({{"TND_EP_WORLD_SIZE", "1"}, {"TND_EP_RANK", "0"}, {"TND_TP_WORLD_SIZE", "2"}})),
            (std::vector<std::string>{"TND_EP_WORLD_SIZE", "TND_EP_RANK"}));
  EXPECT_TRUE(trivial_layout_env(env({{"TND_EP_WORLD_SIZE", "4"}})).empty());
}

TEST(ServeAutoArgv, AnOperatorValueBeatsThePlan) {
  const auto plan = plan_for(kB200, 1);
  std::vector<std::string> overrides;
  auto out = with_plan_args({"--model", "m", "--gpu-memory-utilization", "0.85"}, plan.args, &overrides);
  EXPECT_EQ(out, (std::vector<std::string>{"--model", "m", "--gpu-memory-utilization", "0.85"}));
  ASSERT_EQ(overrides.size(), 1u);
  out = with_plan_args({"--model", "m"}, plan.args, nullptr);
  EXPECT_EQ(out, (std::vector<std::string>{"--model", "m", "--gpu-memory-utilization", "0.95"}));
}

// TND_AUTOCONFIG_ARGS names what the plan added, never what the operator set: tnd.serve lets
// the KV pool grow past a planned --gpu-memory-utilization, not past an operator's.
TEST(ServeAutoArgv, TheChildLearnsWhichFlagsThePlanAdded) {
  const auto plan = plan_for(kB200, 1);
  EXPECT_EQ(added_plan_arg_names({"--model", "m"}, plan.args), "gpu-memory-utilization");
  EXPECT_EQ(added_plan_arg_names({"--model", "m", "--gpu-memory-utilization", "0.85"}, plan.args), "");
  EXPECT_EQ(added_plan_arg_names({"--model", "m", "--gpu-memory-utilization=0.85"}, plan.args), "");
  EXPECT_EQ(added_plan_arg_names({"--model", "m"}, {{"a", "1"}, {"b", "2"}}), "a,b");
  EXPECT_EQ(added_plan_arg_names({"--model", "m", "--b", "3"}, {{"a", "1"}, {"b", "2"}}), "a");
}

// --mtp-speculative auto|on|off (D5 of MTP default-on without EP). A profile
// row turns MTP on by passing the flag. tnd.serve's `auto` is off, so a plan without the
// flag serves without MTP.
TEST(ServeAutoMtp, AProfileRowTurnsItOnAndTheOperatorsFlagIsKept) {
  const std::map<std::string, std::string> plan_args{{"mtp-speculative", "on"}};
  using Argv = std::vector<std::string>;
  EXPECT_EQ(with_plan_args({"--model", "m"}, plan_args, nullptr),
            (Argv{"--model", "m", "--mtp-speculative", "on"}));
  // The operator's flag is kept in each form argparse takes: a value, `=value`, and the
  // bare flag before another flag or last on the line.
  for (const Argv &argv : {Argv{"--model", "m", "--mtp-speculative", "off"},
                           Argv{"--model", "m", "--mtp-speculative=off"},
                           Argv{"--mtp-speculative", "--model", "m"},
                           Argv{"--model", "m", "--mtp-speculative"}}) {
    std::vector<std::string> overrides;
    EXPECT_EQ(with_plan_args(argv, plan_args, &overrides), argv);
    ASSERT_EQ(overrides.size(), 1u);
    EXPECT_NE(overrides[0].find("kept (plan said on)"), std::string::npos) << overrides[0];
    EXPECT_EQ(overrides[0].find("--model"), std::string::npos) << overrides[0];
    EXPECT_EQ(added_plan_arg_names(argv, plan_args), "");
  }
}

TEST(ServeAutoMtp, NoShippedRowTurnsItOnAndAnEpRowCannotAskForIt) {
  // Off everywhere today: the plain-against-MTP matrix has not run (D6).
  for (const auto &[gpu, n] : std::vector<std::pair<GpuInfo, int>>{
           {kB300, 1}, {kB300, 2}, {kB300, 4}, {kB300, 8}, {kB200, 1}, {kB200, 8}, {kOther, 1}})
    EXPECT_EQ(plan_for(gpu, n).args.count("mtp-speculative"), 0u) << gpu.name << " x" << n;
  json base = {{"name", "x"},
               {"match", {{"model_type_prefix", {"x"}}}},
               {"rules", {{{"layout", "single"}, {"reason", "measured"}}}}};
  json p = base;
  p["rules"][0]["args"] = {{"mtp-speculative", "on"}};
  EXPECT_NO_THROW(ServingProfile::from_json(p, "t"));
  p["rules"][0]["layout"] = "replicas";
  EXPECT_NO_THROW(ServingProfile::from_json(p, "t"));
  p["rules"][0]["layout"] = "ep";
  p["rules"][0]["max_group"] = 4;
  EXPECT_THROW(ServingProfile::from_json(p, "t"), std::runtime_error);  // on under ep
  p["rules"][0]["args"] = {{"mtp-speculative", "off"}};
  EXPECT_NO_THROW(ServingProfile::from_json(p, "t"));
  p = base;
  p["rules"][0]["args"] = {{"mtp-speculative", "yes"}};
  EXPECT_THROW(ServingProfile::from_json(p, "t"), std::runtime_error);  // not a value
}

TEST(ServeAutoArgv, BindFlagsMoveToTheRouter) {
  EXPECT_EQ(strip_bind_flags({"--model", "m", "--host", "0.0.0.0", "--port=9000", "--x"}),
            (std::vector<std::string>{"--model", "m", "--x"}));
  EXPECT_EQ(flag_value({"--port", "1", "--port=2"}, "--port"), std::optional<std::string>("2"));
}

TEST(ServeAutoArgv, RankCommandsForTwoEpGroups) {
  GroupSpec s;
  s.layout = "ep";
  s.group_size = 2;
  s.groups = 2;
  s.host = "0.0.0.0";
  s.port = 8000;
  s.serve_args = {"--model", "m"};
  s.rank_cmd = {"tnd-serve-launch", "--"};
  s.router = "/x/tnd-node-router";
  s.log_dir = "/tmp";
  s.gpu_ids = {"0", "1", "2", "3"};
  const auto ranks = rank_commands(s);
  ASSERT_EQ(ranks.size(), 4u);
  const auto &r3 = ranks[3];  // group 1, rank 1
  EXPECT_EQ(r3.env.at("CUDA_VISIBLE_DEVICES"), "3");
  EXPECT_EQ(r3.env.at("TND_AUTOCONFIG_CHILD"), "1");
  EXPECT_EQ(r3.env.at("MASTER_PORT"), "29510");
  EXPECT_EQ(flag_value(r3.argv, "--ep-rank"), std::optional<std::string>("1"));
  EXPECT_EQ(flag_value(r3.argv, "--expert-parallel-size"), std::optional<std::string>("2"));
  EXPECT_EQ(flag_value(r3.argv, "--ep-master-port"), std::optional<std::string>("29510"));
  EXPECT_EQ(flag_value(r3.argv, "--host"), std::optional<std::string>("127.0.0.1"));
  EXPECT_EQ(flag_value(r3.argv, "--port"), std::optional<std::string>("18003"));
  const auto router = router_command(s, ranks);
  EXPECT_EQ(flag_value(router.argv, "--on-dead"), std::optional<std::string>("fail"));
  EXPECT_EQ(flag_value(router.argv, "--port"), std::optional<std::string>("8000"));
  EXPECT_EQ(flag_value(router.argv, "--route-key"), std::optional<std::string>("session"));
}

// The route-key line is logged at every multi-GPU start: one public sentence per layout. The run
// behind it is its evidence, logged only with TND_AUTOCONFIG_EVIDENCE=1.
TEST(ServeAutoLaunch, RouteKeyReasonsCarryNoRunEvidence) {
  for (const char *layout : {"ep", "replicas"}) {
    const Decision d = route_key_decision(layout, nullptr);
    EXPECT_EQ(d.value, "session") << layout;
    for (const char *run : {"2026-", "B300", "c128", "pending"})
      EXPECT_EQ(d.reason.find(run), std::string::npos) << layout << ": " << run;
  }
  EXPECT_EQ(route_key_decision("ep", "load").value, "load");
}

// A restart that reuses the log folder keeps the earlier life: on 4x B300 (2026-11-24) the
// kit's restart after a dead copy truncated router.log to its start-up lines and lost every
// "done copy=" line and server_copy0.log's crash. Each start appends its own start line.
TEST(ServeAutoLog, ARestartAppendsAndKeepsTheEarlierLife) {
  const fs::path dir = fs::temp_directory_path() /
                       ("tnd_serve_log_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  const std::string path = (dir / "router.log").string();
  fs::remove(path);
  for (const char *text : {"done copy=0 key=a status=200\n", "ready: 4 of 4 copies UP\n"}) {
    const int fd = open_process_log(path, "router");
    ASSERT_GE(fd, 0);
    ASSERT_EQ(::write(fd, text, std::strlen(text)), static_cast<ssize_t>(std::strlen(text)));
    ::close(fd);
  }
  std::ifstream in(path);
  std::stringstream all;
  all << in.rdbuf();
  const std::string s = all.str();
  EXPECT_NE(s.find("done copy=0 key=a status=200"), std::string::npos) << s;
  EXPECT_LT(s.find("done copy=0"), s.find("ready: 4 of 4"));
  size_t starts = 0;
  for (size_t at = s.find("[tnd-serve] router started "); at != std::string::npos;
       at = s.find("[tnd-serve] router started ", at + 1))
    ++starts;
  EXPECT_EQ(starts, 2u) << s;
  // boundary: a folder that does not exist gives -1, not a crash
  EXPECT_EQ(open_process_log((dir / "no" / "such" / "router.log").string(), "router"), -1);
  fs::remove_all(dir);
}

TEST(ServeAutoArgv, ReplicasGetOwnPortFamiliesAndNoEpEnv) {
  GroupSpec s;
  s.layout = "replicas";
  s.group_size = 3;
  s.rank_cmd = {"r"};
  s.gpu_ids = {"0", "1", "2"};
  const auto ranks = rank_commands(s);
  ASSERT_EQ(ranks.size(), 3u);
  EXPECT_FALSE(has_flag(ranks[0].argv, "--expert-parallel-size"));
  EXPECT_EQ(ranks[2].env.at("MASTER_PORT"), "29520");
  EXPECT_EQ(flag_value(ranks[2].argv, "--tp-master-port"), std::optional<std::string>("29520"));
  EXPECT_EQ(ranks[1].unset, (std::vector<std::string>{"TND_EP_WORLD_SIZE", "TND_EP_RANK"}));
  EXPECT_EQ(flag_value(router_command(s, ranks).argv, "--on-dead"), std::optional<std::string>("reroute"));
}

// A replica copy and a one-GPU server both run an EP world of 1; only these variables tell the
// rank which it is, and over how many processes the router spreads the sessions. TND_SERVE_RANKS
// counts every rank of every EP group (the router spreads over all of them), not one group, and
// not an inherited TND_NODE_SERVER_PROCS (another launch's processes get none of the sessions).
TEST(ServeAutoArgv, EveryRankLearnsItsLayoutAndHowManyShareTheSessions) {
  GroupSpec s;
  s.rank_cmd = {"r"};
  s.gpu_ids = {"0", "1", "2", "3", "4", "5", "6", "7"};
  s.layout = "replicas";
  s.group_size = 4;
  s.env = {{"TND_NODE_SERVER_PROCS", "8"}};
  for (const auto &c : rank_commands(s)) {
    EXPECT_EQ(c.env.at("TND_SERVE_LAYOUT"), "replicas");
    EXPECT_EQ(c.env.at("TND_SERVE_RANKS"), "4");
    EXPECT_EQ(c.env.at("TND_NODE_SERVER_PROCS"), "8");
  }
  s.layout = "ep";
  s.group_size = 4;
  s.groups = 2;
  const auto ranks = rank_commands(s);
  ASSERT_EQ(ranks.size(), 8u);
  for (const auto &c : ranks) {
    EXPECT_EQ(c.env.at("TND_SERVE_LAYOUT"), "ep");
    EXPECT_EQ(c.env.at("TND_SERVE_RANKS"), "8");
  }
}

TEST(ServeAutoArgv, TheRouteKeyReachesTheRouterInBothLayouts) {
  GroupSpec s;
  s.group_size = 2;
  s.groups = 2;
  s.rank_cmd = {"r"};
  s.gpu_ids = {"0", "1", "2", "3"};
  s.layout = "ep";
  s.route_key = "load";
  auto router = router_command(s, rank_commands(s));
  EXPECT_EQ(flag_value(router.argv, "--route-key"), std::optional<std::string>("load"));
  EXPECT_EQ(flag_value(router.argv, "--group-size"), std::optional<std::string>("2"));
  // The router reads the route key from its flag only, never the inherited env.
  EXPECT_EQ(router.unset, (std::vector<std::string>{"TND_ROUTE_KEY"}));
  // Session routing under EP gets the group size too: the router never re-pins a
  // session inside its lockstep group.
  s.route_key = "session";
  router = router_command(s, rank_commands(s));
  EXPECT_EQ(flag_value(router.argv, "--route-key"), std::optional<std::string>("session"));
  EXPECT_EQ(flag_value(router.argv, "--group-size"), std::optional<std::string>("2"));
  // pending is load routing without the in-flight window: it needs the group size too.
  s.route_key = "pending";
  router = router_command(s, rank_commands(s));
  EXPECT_EQ(flag_value(router.argv, "--route-key"), std::optional<std::string>("pending"));
  EXPECT_EQ(flag_value(router.argv, "--group-size"), std::optional<std::string>("2"));
  s.route_key = "prefix";
  EXPECT_THROW(router_command(s, rank_commands(s)), std::invalid_argument);
  // Replicas take the same keys. Their copies are independent, so the router's
  // group is 1 whatever the copy count, which is what group_size holds here.
  s.layout = "replicas";
  s.group_size = 4;
  s.groups = 1;
  for (const char *key : {"load", "pending"}) {
    s.route_key = key;
    router = router_command(s, rank_commands(s));
    EXPECT_EQ(flag_value(router.argv, "--route-key"), std::optional<std::string>(key)) << key;
    EXPECT_EQ(flag_value(router.argv, "--group-size"), std::optional<std::string>("1")) << key;
    EXPECT_EQ(flag_value(router.argv, "--on-dead"), std::optional<std::string>("reroute")) << key;
  }
  EXPECT_EQ(router.unset, (std::vector<std::string>{"TND_ROUTE_KEY"}));
  // The default replicas argv is develop's: session, no --group-size.
  s.route_key = "session";
  router = router_command(s, rank_commands(s));
  EXPECT_EQ(flag_value(router.argv, "--route-key"), std::optional<std::string>("session"));
  EXPECT_FALSE(has_flag(router.argv, "--group-size"));
  s.route_key = "prefix";
  EXPECT_THROW(router_command(s, rank_commands(s)), std::invalid_argument);
}

// Every server process learns how many server processes share the node, so it
// can divide the container's CPU quota (python/tnd/cpu_quota.py). 2026-11-18,
// 4x B300 Vast container: four copies that each sized for the whole quota were
// throttled in 99.2 % of CPU periods.
TEST(ServeAutoArgv, EveryRankIsToldHowManyServerProcessesShareTheNode) {
  GroupSpec s;
  s.rank_cmd = {"r"};
  s.gpu_ids = {"0", "1", "2", "3"};
  s.layout = "replicas";
  s.group_size = 4;
  for (const auto &r : rank_commands(s)) EXPECT_EQ(r.env.at("TND_NODE_SERVER_PROCS"), "4") << r.name;
  // Two EP groups of two: four processes, not the group size.
  s.layout = "ep";
  s.group_size = 2;
  s.groups = 2;
  const auto ranks = rank_commands(s);
  ASSERT_EQ(ranks.size(), 4u);
  for (const auto &r : ranks) EXPECT_EQ(r.env.at("TND_NODE_SERVER_PROCS"), "4") << r.name;
  // A smaller or unreadable inherited count is ignored: this launch alone starts 2.
  s.groups = 1;
  for (const char *v : {"1", "x", "", "-3"}) {
    s.env["TND_NODE_SERVER_PROCS"] = v;
    for (const auto &r : rank_commands(s)) EXPECT_EQ(r.env.at("TND_NODE_SERVER_PROCS"), "2") << v;
  }
  // A larger one wins: two launches on one node, the operator exported the node's total.
  s.env["TND_NODE_SERVER_PROCS"] = "8";
  for (const auto &r : rank_commands(s)) EXPECT_EQ(r.env.at("TND_NODE_SERVER_PROCS"), "8") << r.name;
  // Not in the plan env: tnd-serve's own environment is read.
  s.env.erase("TND_NODE_SERVER_PROCS");
  ::setenv("TND_NODE_SERVER_PROCS", "6", 1);
  const auto from_env = rank_commands(s);
  ::unsetenv("TND_NODE_SERVER_PROCS");
  for (const auto &r : from_env) EXPECT_EQ(r.env.at("TND_NODE_SERVER_PROCS"), "6") << r.name;
  // The router runs no thread pool and is not told.
  EXPECT_EQ(router_command(s, rank_commands(s)).env.count("TND_NODE_SERVER_PROCS"), 0u);
}

// The router learns the copies' pids only once they run: router_command (and so
// --dry-run) carries none, and set_copy_pids adds them in rank order.
TEST(ServeAutoArgv, TheRouterGetsTheCopyPidsOnlyAtSpawn) {
  GroupSpec s;
  s.layout = "replicas";
  s.group_size = 2;
  s.rank_cmd = {"r"};
  s.gpu_ids = {"0", "1"};
  ProcCmd router = router_command(s, rank_commands(s));
  EXPECT_EQ(router.env.count(kCopyPidsEnv), 0u);
  set_copy_pids(router, {4242, 4243});
  EXPECT_EQ(router.env.at(kCopyPidsEnv), "4242,4243");
  set_copy_pids(router, {}); // the boundary: no copy started
  EXPECT_EQ(router.env.at(kCopyPidsEnv), "");
}

TEST(ServeAutoArgv, TooFewGpusIsRefused) {
  GroupSpec s;
  s.layout = "ep";
  s.group_size = 4;
  s.rank_cmd = {"r"};
  s.gpu_ids = {"0", "1"};
  EXPECT_THROW(rank_commands(s), std::invalid_argument);
}

// ---- the binary, against fake ranks and a fake router ----------------------

class ServeAutoBinary : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = fs::temp_directory_path() /
           ("tnd_serve_bin_" + std::to_string(::getpid()) + "_" +
            ::testing::UnitTest::GetInstance()->current_test_info()->name());
    fs::remove_all(dir_);
    fs::create_directories(dir_);
    write_exec(dir_ / "rank.sh", R"(#!/bin/sh
port=""; prev=""
for a in "$@"; do [ "$prev" = "--port" ] && port="$a"; prev="$a"; done
printf '%s\n' "$@" > "$FAKE_OUT/rank_$port.args"
echo $$ > "$FAKE_OUT/rank_$port.pid"
echo "gpu=$CUDA_VISIBLE_DEVICES child=$TND_AUTOCONFIG_CHILD master=$MASTER_PORT ep=${TND_EP_WORLD_SIZE-unset}" > "$FAKE_OUT/rank_$port.env"
echo "rank on port $port up"
if [ "$FAKE_DIE_PORT" = "$port" ]; then sleep 0.5; exit 1; fi
# The shutdown line arrives 1.5 s after the rank exits (a child still holding
# the pipe), as output in flight does when a rank stops.
trap '(sleep 1.5; echo "port $port shutdown degraded_batches=0") & exit 0' TERM
sleep 60 &
wait
)");
    write_exec(dir_ / "router.sh", R"(#!/bin/sh
printf '%s\n' "$@" > "$FAKE_OUT/router.args"
echo "route_key_env=${TND_ROUTE_KEY-unset}" > "$FAKE_OUT/router.env"
echo "${TND_NODE_ROUTER_COPY_PIDS-unset}" > "$FAKE_OUT/router.pids"
echo $$ > "$FAKE_OUT/router.pid"
exec sleep 60
)");
  }
  void TearDown() override {
    if (pid_ > 0) {
      ::kill(pid_, SIGKILL);
      ::waitpid(pid_, nullptr, 0);
    }
    fs::remove_all(dir_);
  }

  static void write_exec(const fs::path &p, const std::string &body) {
    std::ofstream(p) << body;
    fs::permissions(p, fs::perms::owner_all);
  }

  void start(const std::vector<std::string> &args, const std::string &gpus,
             const std::string &die_port = "", const std::string &route_key = "") {
    std::vector<std::string> argv = {TND_SERVE_BIN};
    argv.insert(argv.end(), args.begin(), args.end());
    std::map<std::string, std::string> env = {
        {"CUDA_VISIBLE_DEVICES", gpus},          {"FAKE_OUT", dir_.string()},
        {"TND_SERVE_RANK_CMD", (dir_ / "rank.sh").string()},
        {"TND_NODE_ROUTER", (dir_ / "router.sh").string()},
        {"TND_SERVE_LOG_DIR", dir_.string()},    {"TND_SERVE_RANK_PORT", "18000"},
        {"TND_SERVE_MASTER_PORT", "29500"},      {"FAKE_DIE_PORT", die_port},
        // `--layout` reads the model's config.json since 2026-11-24 (resolve_operator_layout):
        // a fake repo id like "m" must not cost a 20 s fetch from the hub.
        {"HF_HUB_OFFLINE", "1"}};
    if (!route_key.empty()) env["TND_ROUTE_KEY"] = route_key;
    auto e = merged_env(env);
    for (const char *drop : {"TND_AUTOCONFIG_CHILD", "TND_EP_WORLD_SIZE", "TND_EP_RANK", "TND_ROUTE_KEY"})
      if (env.count(drop) == 0)
      e.erase(std::remove_if(e.begin(), e.end(),
                             [&](const std::string &kv) { return kv.rfind(std::string(drop) + "=", 0) == 0; }),
              e.end());
    const int out = ::open((dir_ / "serve.out").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    pid_ = spawn(argv, e, out);
    ::close(out);
    ASSERT_GT(pid_, 0);
  }

  void wait_files(size_t n) {
    for (int i = 0; i < 200; ++i) {
      size_t found = 0;
      for (const auto &f : fs::directory_iterator(dir_)) {
        const auto name = f.path().filename().string();
        if ((name.rfind("rank_", 0) == 0 && f.path().extension() == ".env") || name == "router.args") ++found;
      }
      if (found >= n) return;
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    FAIL() << "fewer than " << n << " processes started";
  }

  // Exit code, or -1 on timeout.
  int wait_exit(int seconds) {
    for (int i = 0; i < seconds * 10; ++i) {
      int status = 0;
      if (::waitpid(pid_, &status, WNOHANG) == pid_) {
        pid_ = -1;
        return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return -1;
  }

  std::vector<std::string> lines(const std::string &name) {
    std::ifstream in(dir_ / name);
    std::vector<std::string> out;
    for (std::string l; std::getline(in, l);) out.push_back(l);
    return out;
  }

  std::string text(const std::string &name) {
    std::ifstream in(dir_ / name);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
  }

  // True once no process whose pid a fake wrote to `name` is still running.
  bool gone(const std::string &name) {
    const auto l = lines(name);
    return !l.empty() && ::kill(std::stoi(l[0]), 0) != 0 && errno == ESRCH;
  }

  fs::path dir_;
  pid_t pid_ = -1;
};

TEST_F(ServeAutoBinary, TwoEpGroupsGetTheirGpusFlagsAndRouter) {
  start({"--layout", "ep", "--group-size", "2", "--groups", "2", "--", "--model", "m", "--host",
         "0.0.0.0", "--port", "8000"},
        "0,1,2,3");
  wait_files(5);
  EXPECT_EQ(text("rank_18003.env"), "gpu=3 child=1 master=29510 ep=unset\n");
  const auto a = lines("rank_18003.args");
  ASSERT_GE(a.size(), 2u);
  EXPECT_EQ(std::vector<std::string>(a.begin(), a.begin() + 2), (std::vector<std::string>{"--model", "m"}));
  EXPECT_EQ(flag_value(a, "--host"), std::optional<std::string>("127.0.0.1"));
  EXPECT_EQ(flag_value(a, "--ep-rank"), std::optional<std::string>("1"));
  const auto router = lines("router.args");
  EXPECT_EQ(flag_value(router, "--on-dead"), std::optional<std::string>("fail"));
  EXPECT_EQ(flag_value(router, "--port"), std::optional<std::string>("8000"));
  EXPECT_EQ(flag_value(router, "--route-key"), std::optional<std::string>("session"));
  // Session routing under EP carries the group size: a session is never re-pinned
  // inside its lockstep group.
  EXPECT_EQ(flag_value(router, "--group-size"), std::optional<std::string>("2"));
  // Each rank's output lands in its own log file.
  EXPECT_NE(text("server_g1r1.log").find("rank on port 18003 up"), std::string::npos);
  ::kill(pid_, SIGTERM);
  EXPECT_EQ(wait_exit(40), kExitOk);
  // A rank's shutdown lines reach tnd-serve's own output, prefixed, before it
  // exits: a benchmark asserts degraded_batches= from that stream.
  const std::string out = text("serve.out");
  EXPECT_NE(out.find("[g1r1] port 18003 shutdown degraded_batches=0"), std::string::npos) << out;
  EXPECT_NE(out.find("[tnd-serve] mode=ep group_size=2 groups=2"), std::string::npos) << out;
}

TEST_F(ServeAutoBinary, AnEpLaunchPassesTheRouteKeyAndStopsEveryChild) {
  start({"--layout", "ep", "--group-size", "2", "--", "--model", "m"}, "0,1", "", "load");
  wait_files(3);
  const auto router = lines("router.args");
  EXPECT_EQ(flag_value(router, "--route-key"), std::optional<std::string>("load"));
  EXPECT_EQ(flag_value(router, "--group-size"), std::optional<std::string>("2"));
  EXPECT_EQ(text("router.env"), "route_key_env=unset\n");
  ::kill(pid_, SIGTERM);
  EXPECT_EQ(wait_exit(40), kExitOk);
  for (const char *f : {"router.pid", "rank_18000.pid", "rank_18001.pid"})
    EXPECT_TRUE(gone(f)) << f << " is still running after a clean stop";
}

TEST_F(ServeAutoBinary, AReplicasLaunchPassesTheRouteKeyWithGroupSizeOne) {
  start({"--layout", "replicas", "--group-size", "2", "--", "--model", "m"}, "0,1", "", "load");
  wait_files(3);
  const auto router = lines("router.args");
  EXPECT_EQ(flag_value(router, "--route-key"), std::optional<std::string>("load"));
  EXPECT_EQ(flag_value(router, "--group-size"), std::optional<std::string>("1"));
  EXPECT_EQ(text("router.env"), "route_key_env=unset\n");
  ::kill(pid_, SIGTERM);
  EXPECT_EQ(wait_exit(40), kExitOk);
  for (const char *f : {"router.pid", "rank_18000.pid", "rank_18001.pid"})
    EXPECT_TRUE(gone(f)) << f << " is still running after a clean stop";
}

TEST_F(ServeAutoBinary, AnUnknownReplicasRouteKeyIsRefusedWith2) {
  start({"--layout", "replicas", "--group-size", "2", "--", "--model", "m"}, "0,1", "", "prefix");
  EXPECT_EQ(wait_exit(10), kExitBadArgs);
}

TEST_F(ServeAutoBinary, AReplicasLaunchUnderLoadSurvivesADeadCopy) {
  start({"--layout", "replicas", "--group-size", "3", "--", "--model", "m"}, "0,1,2", "18001", "load");
  wait_files(4);
  std::this_thread::sleep_for(std::chrono::seconds(2));
  EXPECT_EQ(wait_exit(0), -1) << "a replicas launch must keep serving after one copy dies";
  EXPECT_EQ(flag_value(lines("router.args"), "--on-dead"), std::optional<std::string>("reroute"));
  EXPECT_EQ(flag_value(lines("router.args"), "--route-key"), std::optional<std::string>("load"));
  ::kill(pid_, SIGTERM);
  EXPECT_EQ(wait_exit(40), kExitOk);
}

TEST_F(ServeAutoBinary, AnUnknownEpRouteKeyIsRefusedWith2) {
  start({"--layout", "ep", "--group-size", "2", "--", "--model", "m"}, "0,1", "", "prefix");
  EXPECT_EQ(wait_exit(10), kExitBadArgs);
}

TEST_F(ServeAutoBinary, ADeadEpRankEndsTheLaunchWith9) {
  start({"--layout", "ep", "--group-size", "2", "--", "--model", "m"}, "0,1", "18001");
  EXPECT_EQ(wait_exit(45), kExitDied);
}

// The router's start-up gate stops waiting for a copy whose process exited; it
// can tell only from the pids tnd-serve hands it, in upstream order.
TEST_F(ServeAutoBinary, AReplicasLaunchHandsTheRouterEveryCopyPid) {
  start({"--layout", "replicas", "--group-size", "3", "--", "--model", "m"}, "0,1,2");
  wait_files(4);
  std::string want;
  for (const char *f : {"rank_18000.pid", "rank_18001.pid", "rank_18002.pid"}) {
    for (int i = 0; i < 50 && lines(f).empty(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    ASSERT_FALSE(lines(f).empty()) << f;
    want += (want.empty() ? "" : ",") + lines(f)[0];
  }
  for (int i = 0; i < 50 && lines("router.pids").empty(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_EQ(lines("router.pids"), std::vector<std::string>{want});
  ::kill(pid_, SIGTERM);
  EXPECT_EQ(wait_exit(40), kExitOk);
}

TEST_F(ServeAutoBinary, ReplicasSurviveADeadCopyAndReroute) {
  start({"--layout", "replicas", "--group-size", "3", "--", "--model", "m"}, "0,1,2", "18001");
  wait_files(4);
  std::this_thread::sleep_for(std::chrono::seconds(2));
  EXPECT_EQ(wait_exit(0), -1) << "a replicas launch must keep serving after one copy dies";
  EXPECT_FALSE(has_flag(lines("rank_18000.args"), "--expert-parallel-size"));
  EXPECT_EQ(flag_value(lines("router.args"), "--on-dead"), std::optional<std::string>("reroute"));
  ::kill(pid_, SIGTERM);
  EXPECT_EQ(wait_exit(40), kExitOk);
}

TEST_F(ServeAutoBinary, TooFewGpusIsRefusedWith2) {
  start({"--layout", "ep", "--group-size", "4", "--", "--model", "m"}, "0,1");
  EXPECT_EQ(wait_exit(10), kExitBadArgs);
}

// The case 2026-11-24 makes true (auto-config per layout, D1): an operator's
// --layout keeps the layout and still gets the profile's per-process settings for it. On one
// B200 `--layout single` and on four B200 `--layout replicas` each process is a one-B200 server,
// so each gets the one-B200 rule's 0.95, listed in TND_AUTOCONFIG_ARGS as the plan's (the KV
// pool may grow past it). Before, --layout skipped the profile and every copy ran without it.
TEST_F(ServeAutoBinary, AnOperatorLayoutKeepsTheProfilesOneGpuSettings) {
  const std::string v4 = std::string(TND_SERVE_PROFILE_SOURCE_DIR) + "/../../../tests/fixtures/deepseek_v4_flash";
  start({"--dry-run", "--assume-node", "b200x1", "--layout", "single", "--", "--model", v4}, "");
  EXPECT_EQ(wait_exit(30), kExitOk);
  std::string out = text("serve.out");
  EXPECT_NE(out.find("--gpu-memory-utilization 0.95"), std::string::npos) << out;
  EXPECT_NE(out.find("TND_AUTOCONFIG_ARGS=gpu-memory-utilization "), std::string::npos) << out;
  EXPECT_NE(out.find("TND_SERVE_LAYOUT=single "), std::string::npos) << out;

  start({"--dry-run", "--assume-node", "b200x4", "--layout", "replicas", "--group-size", "4", "--",
         "--model", v4},
        "");
  EXPECT_EQ(wait_exit(30), kExitOk);
  out = text("serve.out");
  size_t copies = 0;
  for (std::istringstream in(out); std::getline(in, out);) {
    if (out.find("--tp-master-port") == std::string::npos) continue;  // a copy's command line
    ++copies;
    EXPECT_NE(out.find("--gpu-memory-utilization 0.95"), std::string::npos) << out;
    EXPECT_NE(out.find("TND_SERVE_LAYOUT=replicas "), std::string::npos) << out;
    EXPECT_NE(out.find("TND_SERVE_RANKS=4 "), std::string::npos) << out;
    EXPECT_NE(out.find("TND_SERVE_GPU_FAMILY=b200 "), std::string::npos) << out;
  }
  EXPECT_EQ(copies, 4u);
  // The boundary: --layout ep on 4x B200 is what the profile plans there, and its EP rule
  // sets no per-process flag, so the ranks get none.
  start({"--dry-run", "--assume-node", "b200x4", "--layout", "ep", "--group-size", "4", "--",
         "--model", v4},
        "");
  EXPECT_EQ(wait_exit(30), kExitOk);
  out = text("serve.out");
  EXPECT_EQ(out.find("--gpu-memory-utilization"), std::string::npos) << out;
  EXPECT_NE(out.find("TND_SERVE_LAYOUT=ep "), std::string::npos) << out;
}

// on 2x RTX PRO 6000, `qix-serve --layout replicas --group-size 1 --groups 2 --model
// Qwen/Qwen3-30B-A3B` exec'd ONE process: the replicas branch of the operator plan dropped --groups,
// so it planned 1 copy and needs_group_launch() was false. The auto-chosen replicas layout and
// `--layout ep --group-size 2` started two processes behind tnd-node-router. Each case below is a
// dry run on an assumed 2-GPU node; every one must print two one-GPU processes and the router.
namespace {

struct Launch {
  std::vector<std::string> procs;  // the rank or copy command lines, in slot order
  std::string router;              // the router's command line, empty when none was printed
};

Launch launch_lines(const std::string &out) {
  Launch l;
  std::istringstream in(out);
  for (std::string line; std::getline(in, line);) {
    if (line.find("TND_SERVE_SLOT=") != std::string::npos) l.procs.push_back(line);
    else if (line.find("router.sh --upstreams ") != std::string::npos) l.router = line;
  }
  return l;
}

}  // namespace

TEST_F(ServeAutoBinary, AnyTwoGpuLayoutStartsTwoProcessesBehindTheRouter) {
  const fs::path moe = dir_ / "qwen3_30b_a3b", dense = dir_ / "qwen25_7b";
  fs::create_directories(moe);
  fs::create_directories(dense);
  std::ofstream(moe / "config.json") << kQwen3_30B.dump();
  std::ofstream(dense / "config.json") << kQwen7B.dump();
  struct Case {
    const char *what;
    std::vector<std::string> flags;  // tnd-serve flags before `--`
    fs::path model;
    const char *layout;
  };
  const Case cases[] = {
      {"explicit replicas, MoE, --group-size 1 --groups 2",
       {"--layout", "replicas", "--group-size", "1", "--groups", "2"}, moe, "replicas"},
      {"explicit replicas, MoE, copies as --group-size", {"--layout", "replicas", "--group-size", "2"}, moe,
       "replicas"},
      {"explicit replicas, MoE, copies as --groups alone", {"--layout", "replicas", "--groups", "2"}, moe,
       "replicas"},
      {"explicit replicas, dense", {"--layout", "replicas", "--group-size", "1", "--groups", "2"}, dense,
       "replicas"},
      {"explicit ep, MoE", {"--layout", "ep", "--group-size", "2"}, moe, "ep"},
      {"auto, MoE", {}, moe, "replicas"},
      {"auto, dense", {}, dense, "replicas"},
  };
  for (const auto &c : cases) {
    std::vector<std::string> args = {"--dry-run", "--assume-node", "b200x2"};
    args.insert(args.end(), c.flags.begin(), c.flags.end());
    args.insert(args.end(), {"--", "--model", c.model.string()});
    start(args, "");
    EXPECT_EQ(wait_exit(30), kExitOk) << c.what;
    const std::string out = text("serve.out");
    const Launch l = launch_lines(out);
    ASSERT_EQ(l.procs.size(), 2u) << c.what << "\n" << out;
    for (size_t i = 0; i < l.procs.size(); ++i) {
      const std::string &p = l.procs[i];
      EXPECT_EQ(p.rfind("CUDA_VISIBLE_DEVICES=" + std::to_string(i) + " ", 0), 0u) << c.what << "\n" << p;
      EXPECT_NE(p.find("TND_SERVE_SLOT=" + std::to_string(i) + " "), std::string::npos) << c.what << "\n" << p;
      EXPECT_NE(p.find(std::string("TND_SERVE_LAYOUT=") + c.layout + " "), std::string::npos) << c.what << "\n" << p;
      EXPECT_NE(p.find("TND_SERVE_RANKS=2 "), std::string::npos) << c.what << "\n" << p;
      EXPECT_NE(p.find("--port " + std::to_string(18000 + i)), std::string::npos) << c.what << "\n" << p;
    }
    EXPECT_NE(l.router.find("--upstreams http://127.0.0.1:18000,http://127.0.0.1:18001 "), std::string::npos)
        << c.what << "\n" << out;
    EXPECT_NE(l.router.find(std::string("--on-dead ") + (std::string(c.layout) == "ep" ? "fail" : "reroute")),
              std::string::npos)
        << c.what << "\n" << out;
    EXPECT_EQ(out.find("TND_SERVE_LAYOUT=single"), std::string::npos) << c.what << "\n" << out;
  }
}

// Replicas copies are one GPU each: --group-size 2 --groups 2 asks for two 2-GPU copies, which no
// launch starts. It is refused, never silently planned as 2 or 4 one-GPU copies.
TEST_F(ServeAutoBinary, ReplicasWithBothGroupSizeAndGroupsAboveOneIsRefused) {
  const fs::path moe = dir_ / "qwen3_30b_a3b";
  fs::create_directories(moe);
  std::ofstream(moe / "config.json") << kQwen3_30B.dump();
  start({"--dry-run", "--assume-node", "b200x4", "--layout", "replicas", "--group-size", "2", "--groups", "2",
         "--", "--model", moe.string()},
        "");
  EXPECT_EQ(wait_exit(30), kExitBadArgs);
  const std::string out = text("serve.out");
  EXPECT_NE(out.find("FATAL: --layout replicas starts one-GPU copies"), std::string::npos) << out;
  EXPECT_TRUE(launch_lines(out).procs.empty()) << out;
}

// The resolver half of replicas with --groups N is N copies, for a MoE and a dense model.
TEST(ServeAutoOperatorLayout, ReplicasCountsGroupsAsCopies) {
  for (const json *cfg : {&kQwen3_30B, &kQwen7B}) {
    const ServingPlan p = resolve_operator_layout(profiles(), node(kOther, 2), facts(*cfg, "m"), "replicas", 1, 2);
    EXPECT_EQ(p.layout, "replicas");
    EXPECT_EQ(p.group_size, 2);
    EXPECT_EQ(p.groups, 1);
    EXPECT_TRUE(p.needs_group_launch());
    ASSERT_NE(find(p, "layout"), nullptr);
    EXPECT_EQ(find(p, "layout")->reason, "set by --layout: 2 one-GPU copies");
  }
  // --group-size N alone, as before.
  EXPECT_EQ(resolve_operator_layout(profiles(), node(kB200, 4), facts(kQwen7B, "m"), "replicas", 4, 1).group_size, 4);
  // ep keeps its groups.
  const ServingPlan ep = resolve_operator_layout(profiles(), node(kB200, 4), facts(kQwen3_30B, "m"), "ep", 2, 2);
  EXPECT_EQ(ep.group_size, 2);
  EXPECT_EQ(ep.groups, 2);
  EXPECT_EQ(ep.gpus_used(), 4);
}

// `qix-serve --help` printed "usage: tnd-serve ...": the public alias runs this binary, so the
// usage line takes the name from TND_SERVE_INVOKED_AS (the alias sets it), else from argv[0].
TEST_F(ServeAutoBinary, HelpNamesTheCommandTheOperatorTyped) {
  start({"--help"}, "");
  EXPECT_EQ(wait_exit(10), kExitOk);
  EXPECT_EQ(text("serve.out").rfind("usage: " + fs::path(TND_SERVE_BIN).filename().string() + " ", 0), 0u)
      << text("serve.out");
  ::setenv("TND_SERVE_INVOKED_AS", "qix-serve", 1);
  start({"--help"}, "");
  ::unsetenv("TND_SERVE_INVOKED_AS");
  EXPECT_EQ(wait_exit(10), kExitOk);
  EXPECT_EQ(text("serve.out").rfind("usage: qix-serve ", 0), 0u) << text("serve.out");
}

TEST_F(ServeAutoBinary, OperatorLayoutExecsTheRankAsGiven) {
  start({"--", "--model", "m", "--expert-parallel-size", "2", "--ep-rank", "1", "--port", "18005"}, "0");
  wait_files(1);
  EXPECT_EQ(text("rank_18005.env").rfind("gpu=0 child=1 ", 0), 0u) << text("rank_18005.env");
  EXPECT_EQ(flag_value(lines("rank_18005.args"), "--ep-rank"), std::optional<std::string>("1"));
}

// ---- mixture-of-experts on Hopper (G5a) ---------------------------------------

// The case the change makes true: gpt-oss-120b matched no profile and ran as one process.
TEST(ServeAutoMoe, GptOss120bGetsALayoutPerHopperNode) {
  const auto one = resolve_plan(profiles(), node(kH100, 1), facts(kGptOss120B, "openai/gpt-oss-120b"));
  EXPECT_EQ(one.profile, "moe-hopper");
  EXPECT_EQ(one.layout, "single");
  // ~65 GB is 44% of a 141 GiB H200: one whole copy per GPU.
  const auto h200 = resolve_plan(profiles(), node(kH200, 4), facts(kGptOss120B, "openai/gpt-oss-120b"));
  EXPECT_EQ(h200.layout, "replicas");
  EXPECT_EQ(h200.gpus_used(), 4);
  // ~65 GB is ~81% of an 80 GiB H100. It used to read as "over 60%" and chose ep, but gpt_oss.py has
  // no expert-parallel path, so 2 or 4 H100s planned a group that cannot serve. Now one whole copy
  // per GPU, the layout the one-GPU rule already runs.
  const auto h100 = resolve_plan(profiles(), node(kH100, 4), facts(kGptOss120B, "openai/gpt-oss-120b"));
  EXPECT_EQ(h100.layout, "replicas");
  EXPECT_EQ(h100.gpus_used(), 4);
  EXPECT_TRUE(h100.args.empty());  // no flag is set for the operator
  EXPECT_EQ(resolve_plan(profiles(), node(kH100, 2), facts(kGptOss120B, "openai/gpt-oss-120b")).layout,
            "replicas");
  // gpt-oss-20b fits any Hopper card: replicas on 2 GPUs.
  EXPECT_EQ(resolve_plan(profiles(), node(kH100, 2), facts(kGptOss20B, "openai/gpt-oss-20b")).layout,
            "replicas");
}

// Qwen3.6-35B-A3B (hybrid linear-attention MoE). The multimodal checkpoint nests the text tower
// under text_config and names the wrapper class, so the profile matches that name too.
const json kQwen36 = {{"model_type", "qwen3_5_moe"},
                      {"architectures", {"Qwen3_5MoeForConditionalGeneration"}},
                      {"text_config",
                       {{"model_type", "qwen3_5_moe_text"},
                        {"num_hidden_layers", 40},
                        {"hidden_size", 2048},
                        {"num_experts", 256},
                        {"moe_intermediate_size", 512}}}};

// Before F1 a Qwen3.6 config matched no profile and fell to the built-in one process. The profile
// names it on every Hopper and Blackwell node, and no rule reads the weight estimate (the fit check
// does: ServeAutoFit.Qwen36HybridIsFitCheckedWithItsLinearState). Since 2026-12-17 a node of 2 or more of those GPUs runs one copy per GPU
// behind the node router, instead of one process with the other GPUs idle.
TEST(ServeAutoMoe, Qwen36HybridGetsItsOwnProfileAndOneCopyPerGpu) {
  for (const GpuInfo *g : {&kH100, &kH200}) {
    const auto one = resolve_plan(profiles(), node(*g, 1), facts(kQwen36, "Qwen/Qwen3.6-35B-A3B"));
    EXPECT_EQ(one.profile, "qwen3_5-moe-hopper");
    EXPECT_EQ(one.layout, "single");
    EXPECT_TRUE(one.args.empty());  // no flag is set for the operator
    EXPECT_FALSE(one.refusal);
    const auto four = resolve_plan(profiles(), node(*g, 4), facts(kQwen36, "Qwen/Qwen3.6-35B-A3B"));
    EXPECT_EQ(four.profile, "qwen3_5-moe-hopper");
    EXPECT_EQ(four.layout, "replicas");
    EXPECT_EQ(four.gpus_used(), 4);
    EXPECT_FALSE(four.refusal);
    EXPECT_TRUE(four.args.empty());  // still no flag for the operator
  }
  // One B200 or B300 has its own single-GPU rule (UNMEASURED: no Qwen3.6 run on Blackwell), so the
  // plan names the profile and the layout through a rule and not through the "no rule matches" default.
  for (const GpuInfo *g : {&kB200, &kB300}) {
    const auto one = resolve_plan(profiles(), node(*g, 1), facts(kQwen36, "Qwen/Qwen3.6-35B-A3B"));
    EXPECT_EQ(one.profile, "qwen3_5-moe-hopper");
    EXPECT_EQ(one.layout, "single");
    EXPECT_FALSE(one.refusal);
    ASSERT_NE(find(one, "layout"), nullptr);
    EXPECT_EQ(find(one, "layout")->reason.find("no rule of profile"), std::string::npos);
    EXPECT_NE(find(one, "layout")->reason.find("UNMEASURED"), std::string::npos);
    const auto four = resolve_plan(profiles(), node(*g, 4), facts(kQwen36, "Qwen/Qwen3.6-35B-A3B"));
    EXPECT_EQ(four.layout, "replicas");
    EXPECT_EQ(four.gpus_used(), 4);
  }
  // The text-only class name matches too, and Qwen3-MoE keeps its own profile.
  json text_only = kQwen36;
  text_only["architectures"] = {"Qwen3_5MoeForCausalLM"};
  EXPECT_EQ(resolve_plan(profiles(), node(kH200, 1), facts(text_only, "Qwen/Qwen3.6-35B-A3B")).profile,
            "qwen3_5-moe-hopper");
  EXPECT_EQ(resolve_plan(profiles(), node(kH200, 1), facts(kQwen3_235B_FP8, "Qwen/Qwen3-235B-A22B-FP8")).profile,
            "moe-hopper");
}

TEST(ServeAutoMoe, Qwen3MoeIsMatchedAndQwen3DenseGetsTheDenseProfile) {
  const auto big = resolve_plan(profiles(), node(kH200, 4), facts(kQwen3_235B_FP8, "Qwen/Qwen3-235B-A22B-FP8"));
  EXPECT_EQ(big.profile, "moe-hopper");
  EXPECT_EQ(big.layout, "ep");
  EXPECT_EQ(big.group_size, 4);
  EXPECT_EQ(resolve_plan(profiles(), node(kH200, 4), facts(kQwen3_30B, "Qwen/Qwen3-30B-A3B")).layout,
            "replicas");  // 61 GB bf16 is 40% of an H200
  // 61 GB is 76% of an 80 GiB H100: under the 90% cut it is replicas as well (it was ep).
  EXPECT_EQ(resolve_plan(profiles(), node(kH100, 4), facts(kQwen3_30B, "Qwen/Qwen3-30B-A3B")).layout,
            "replicas");
  // Qwen3 dense: "Qwen2ForCausalLM" is a substring match and never matched Qwen3ForCausalLM.
  json dense = kQwen7B;
  dense["model_type"] = "qwen3";
  dense["architectures"] = {"Qwen3ForCausalLM"};
  const auto d = resolve_plan(profiles(), node(kH100, 4), facts(dense, "Qwen/Qwen3-8B"));
  EXPECT_EQ(d.profile, "dense-one-gpu");
  EXPECT_EQ(d.layout, "replicas");
}

// Boundary: other GPUs keep one process, and an unknown size never reads as "fits".
// Since 2026-11-25 a MoE model that fits one card runs as replicas on 2+ B200 / B300 too (the
// plan matrix found Qwen3-30B-A3B on one GPU of 4); a GPU outside Hopper and Blackwell keeps one
// process.
TEST(ServeAutoMoe, BlackwellReplicatesOtherGpusKeepOneProcessAndUnknownSizeIsNotReplicated) {
  const auto b200 = resolve_plan(profiles(), node(kB200, 4), facts(kQwen3_30B, "Qwen/Qwen3-30B-A3B"));
  EXPECT_EQ(b200.profile, "moe-hopper");
  EXPECT_EQ(b200.layout, "replicas");
  // Since 2026-12-16 (audit AC-4) a copy that fits the smallest card of another family is replicated:
  // 61 GB + 4.9 GB headroom + 0.8 GB of minimum KV fit a 96 GiB RTX PRO 6000.
  const auto other = resolve_plan(profiles(), node(kOther, 4), facts(kQwen3_30B, "Qwen/Qwen3-30B-A3B"));
  EXPECT_EQ(other.layout, "replicas");
  EXPECT_EQ(other.group_size, 4);
  EXPECT_FALSE(other.refusal.has_value());
  const auto one = resolve_plan(profiles(), node(kOther, 1), facts(kQwen3_30B, "Qwen/Qwen3-30B-A3B"));
  EXPECT_EQ(one.layout, "single");
  ASSERT_NE(find(one, "layout"), nullptr);
  EXPECT_NE(find(one, "layout")->reason.find("no measured MoE rule"), std::string::npos);
  json bare = {{"model_type", "gpt_oss"}, {"architectures", {"GptOssForCausalLM"}}, {"num_local_experts", 128}};
  const auto unknown = resolve_plan(profiles(), node(kH200, 4), facts(bare, "x"));
  EXPECT_EQ(unknown.layout, "ep");  // not replicas: the weights are unknown
  EXPECT_EQ(unknown.group_size, 4);
}

// Would have caught the missing count on a CPU: all three key names give the expert count, and
// the MoE estimate matches the checkpoint sizes within 2%.
TEST(ServeAutoConfig, ExpertCountUnderEveryNameAndMoeWeightEstimate) {
  EXPECT_EQ(facts(kGptOss120B).n_routed_experts, 128);       // num_local_experts
  EXPECT_EQ(facts(kQwen3_235B_FP8).n_routed_experts, 128);   // num_experts
  EXPECT_EQ(facts(kV4Flash).n_routed_experts, 256);          // n_routed_experts
  EXPECT_FALSE(facts(kQwen7B).n_routed_experts.has_value());
  EXPECT_NEAR(static_cast<double>(facts(kGptOss120B).approx_weight_bytes), 65.2e9, 1.3e9);
  EXPECT_NEAR(static_cast<double>(facts(kGptOss20B).approx_weight_bytes), 13.8e9, 0.3e9);
  EXPECT_NEAR(static_cast<double>(facts(kQwen3_235B_FP8).approx_weight_bytes), 236e9, 4.7e9);
  EXPECT_NEAR(static_cast<double>(facts(kQwen3_30B).approx_weight_bytes), 61e9, 1.2e9);
  // Without quantization_config the experts count at 16 bits: about 3.8x the mxfp4 size.
  json bf16 = kGptOss120B;
  bf16.erase("quantization_config");
  EXPECT_GT(facts(bf16).approx_weight_bytes, 3 * facts(kGptOss120B).approx_weight_bytes);
}

// ---- the pre-load fit check (audit AC-1, MC-1(a), AC-8, AC-2 and AC-7 messages) -----------------
//
// A model that cannot fit one GPU used to be planned as `single`, and the rank died with a CUDA
// out-of-memory traceback during load. The planner now refuses first, with the numbers. These
// nodes are built the way `--assume-node` builds one: a GPU name, its NVML total and its compute
// capability, no probe.

namespace {

json qwen3_dense(int layers, int hidden, int inter, int heads, int kv_heads, bool tied) {
  return {{"model_type", "qwen3"},           {"architectures", {"Qwen3ForCausalLM"}},
          {"num_hidden_layers", layers},     {"hidden_size", hidden},
          {"intermediate_size", inter},      {"num_attention_heads", heads},
          {"num_key_value_heads", kv_heads}, {"head_dim", 128},
          {"vocab_size", 151936},            {"tie_word_embeddings", tied}};
}
// Public config.json fields of each model.
const json kQwen3_8B = qwen3_dense(36, 4096, 12288, 32, 8, false);   // 16.38e9 B bf16
const json kQwen3_4B = qwen3_dense(36, 2560, 9728, 32, 8, true);     // 8.04e9 B
const json kQwen3_06B = qwen3_dense(28, 1024, 3072, 16, 8, true);    // 1.19e9 B
// NVML totals of the consumer cards (MiB as NVML reports them).
const GpuInfo kRtx5090{"NVIDIA GeForce RTX 5090", 32607ull << 20, 12, 0};
const GpuInfo kRtx5080{"NVIDIA GeForce RTX 5080", 16303ull << 20, 12, 0};
const GpuInfo kRtx5060Ti8{"NVIDIA GeForce RTX 5060 Ti", 8151ull << 20, 12, 0};

bool has(const std::optional<std::string> &text, const std::string &part) {
  return text && text->find(part) != std::string::npos;
}

}  // namespace

TEST(ServeAutoFit, TheEstimateAndTheKvBytesMatchTheModels) {
  EXPECT_NEAR(static_cast<double>(facts(kQwen3_8B).approx_weight_bytes), 16.38e9, 0.05e9);
  EXPECT_NEAR(static_cast<double>(facts(kQwen3_4B).approx_weight_bytes), 8.04e9, 0.05e9);
  EXPECT_NEAR(static_cast<double>(facts(kQwen3_06B).approx_weight_bytes), 1.19e9, 0.05e9);
  // 36 layers x 2 x 8 kv heads x 128 x 2 B: the number python/tnd/serve.py prices the pool with.
  EXPECT_EQ(facts(kQwen3_8B).kv_bytes_per_token, 147456u);
  // A bf16 checkpoint is held as it is.
  EXPECT_EQ(resident_weight_bytes(facts(kQwen3_8B)), facts(kQwen3_8B).approx_weight_bytes);
}

TEST(ServeAutoFit, Qwen3_8BOnA16GbCardIsRefusedWithTheNumbers) {
  const auto plan = resolve_plan(profiles(), node(kRtx5080, 1), facts(kQwen3_8B, "Qwen/Qwen3-8B"));
  EXPECT_EQ(plan.profile, "dense-one-gpu");
  EXPECT_EQ(plan.layout, "single");  // the layout line keeps its format; the refusal follows it
  ASSERT_TRUE(plan.refusal.has_value());
  const std::string &r = *plan.refusal;
  EXPECT_TRUE(has(r, "Qwen/Qwen3-8B does not fit one NVIDIA GeForce RTX 5080")) << r;
  EXPECT_TRUE(has(r, "weights 16.38 GB")) << r;
  EXPECT_TRUE(has(r, "headroom 2.00 GB")) << r;
  EXPECT_TRUE(has(r, "1.21 GB (512 blocks x 16 tokens x 147456 B/token)")) << r;
  EXPECT_TRUE(has(r, "over the card's 17.09 GB")) << r;
  EXPECT_TRUE(has(r, "Layouts tried: single GPU, and one copy per GPU (replicas)")) << r;
  EXPECT_TRUE(has(r, "Tensor parallelism: needs 2 or more GPUs; this node has 1.")) << r;
  EXPECT_FALSE(has(r, "--quantization")) << r;
  // Two such cards: a copy fits neither, so the weights are split over both (audit AC-3).
  const auto two = resolve_plan(profiles(), node(kRtx5080, 2), facts(kQwen3_8B, "Qwen/Qwen3-8B"));
  EXPECT_FALSE(two.refusal.has_value()) << *two.refusal;
  EXPECT_EQ(two.layout, "tp");
}

TEST(ServeAutoFit, OnlineQuantizationIsNamedAsNoHelp) {
  ModelFacts f = facts(kQwen3_8B, "Qwen/Qwen3-8B");
  f.load = load_options_from({"--model", "Qwen/Qwen3-8B", "--quantization", "fp8_e4m3fn"},
                             [](const char *) -> const char * { return nullptr; });
  EXPECT_EQ(f.load.quantization, "fp8_e4m3fn");
  const auto plan = resolve_plan(profiles(), node(kRtx5080, 1), f);
  EXPECT_TRUE(has(plan.refusal, "--quantization fp8_e4m3fn does not lower this")) << *plan.refusal;
  EXPECT_TRUE(has(plan.refusal, "after the full bf16 load")) << *plan.refusal;
}

TEST(ServeAutoFit, Qwen3_4BOnAn8GbCardIsRefusedAndQwen3_06BRuns) {
  const auto big = resolve_plan(profiles(), node(kRtx5060Ti8, 1), facts(kQwen3_4B, "Qwen/Qwen3-4B"));
  ASSERT_TRUE(big.refusal.has_value());
  EXPECT_TRUE(has(big.refusal, "weights 8.04 GB")) << *big.refusal;
  const auto small = resolve_plan(profiles(), node(kRtx5060Ti8, 1), facts(kQwen3_06B, "Qwen/Qwen3-0.6B"));
  EXPECT_FALSE(small.refusal.has_value()) << *small.refusal;
  EXPECT_EQ(small.layout, "single");
  const Decision *fit = find(small, "fit");
  ASSERT_NE(fit, nullptr);
  EXPECT_NE(fit->value.find(" of 8.55 GB"), std::string::npos) << fit->value;
}

// AC-8: a 5090 beside an 8 GB card. Sized from the first GPU, Qwen3-4B read as 24% of 32 GB and was
// planned as two replicas; the copy on the 8 GB card died at load. Replicas are now sized from the
// smallest card, so Qwen3-4B is not planned as replicas. A single process runs on the first GPU
// (cuda:0), so it is checked against the 5090 and runs there.
TEST(ServeAutoFit, AMixedRigSizesReplicasFromItsSmallestCardAndSingleFromItsFirst) {
  NodeProbe mixed;
  mixed.gpus = {kRtx5090, kRtx5060Ti8};
  EXPECT_EQ(mixed.min_gpu_memory_bytes(), kRtx5060Ti8.memory_bytes);
  EXPECT_TRUE(mixed.gpus_differ());
  EXPECT_NE(mixed.describe().find("; smallest NVIDIA GeForce RTX 5060 Ti (8 GiB)"), std::string::npos)
      << mixed.describe();
  const auto four_b = resolve_plan(profiles(), mixed, facts(kQwen3_4B, "Qwen/Qwen3-4B"));
  EXPECT_EQ(four_b.layout, "single");
  EXPECT_FALSE(four_b.refusal.has_value()) << *four_b.refusal;
  ASSERT_NE(find(four_b, "fit"), nullptr);
  EXPECT_NE(find(four_b, "fit")->reason.find("the first, NVIDIA GeForce RTX 5090"), std::string::npos)
      << find(four_b, "fit")->reason;
  // A model that fits the small card still gets a copy on each.
  const auto tiny = resolve_plan(profiles(), mixed, facts(kQwen3_06B, "Qwen/Qwen3-0.6B"));
  EXPECT_EQ(tiny.layout, "replicas");
  EXPECT_FALSE(tiny.refusal.has_value());
  // GPUs of two families match no family's rule.
  NodeProbe hopper_mix;
  hopper_mix.gpus = {kH100, kH200};
  EXPECT_EQ(hopper_mix.gpu_family(), "other");
  EXPECT_EQ(node(kH200, 4).gpu_family(), "h200");
}

// The reviewer's case (2026-12-16): Qwen3-14B (29.5e9 B) on [5090, 8 GB]. Replicas are refused by the
// 60% rule, the plan is single, and the single process on the 5090 needs 29.5 + 2.0 + 1.34 = 32.9 GB of
// 34.19. An earlier draft of this check read the 8 GB card for `single` and refused it.
TEST(ServeAutoFit, Qwen3_14BOnA5090Beside8GbRunsSingleOnThe5090) {
  NodeProbe mixed;
  mixed.gpus = {kRtx5090, kRtx5060Ti8};
  const json qwen3_14b = qwen3_dense(40, 5120, 17408, 40, 8, false);
  EXPECT_NEAR(static_cast<double>(facts(qwen3_14b).approx_weight_bytes), 29.5e9, 0.1e9);
  const auto plan = resolve_plan(profiles(), mixed, facts(qwen3_14b, "Qwen/Qwen3-14B"));
  EXPECT_EQ(plan.layout, "single");
  EXPECT_FALSE(plan.refusal.has_value()) << *plan.refusal;
  ASSERT_NE(find(plan, "fit"), nullptr);
  EXPECT_NE(find(plan, "fit")->value.find(" of 34.19 GB"), std::string::npos) << find(plan, "fit")->value;
}

// Weights under 60% of the 8 GB card pass the replicas rule, but the copy there has no room for the
// minimum KV pool. The plan falls back to one process on the 5090 and says the other GPU is idle.
TEST(ServeAutoFit, ReplicasThatDoNotFitTheSmallestCardFallBackToSingleOnTheFirst) {
  NodeProbe mixed;
  mixed.gpus = {kRtx5090, kRtx5060Ti8};
  // 40 layers, 16 KV heads: 4.98e9 B of weights (<= 0.6 x 8.55e9) and 327,680 B/token of KV.
  const json mha = qwen3_dense(40, 2048, 6144, 16, 16, true);
  const ModelFacts f = facts(mha, "x/mha-2b");
  ASSERT_LE(static_cast<double>(f.approx_weight_bytes), 0.6 * static_cast<double>(kRtx5060Ti8.memory_bytes));
  ASSERT_FALSE(check_fit(kRtx5060Ti8, f).fits);
  ASSERT_TRUE(check_fit(kRtx5090, f).fits);
  const auto plan = resolve_plan(profiles(), mixed, f);
  EXPECT_EQ(plan.layout, "single");
  EXPECT_EQ(plan.gpus_used(), 1);
  EXPECT_FALSE(plan.refusal.has_value()) << *plan.refusal;
  const Decision *last_layout = nullptr;
  for (const auto &d : plan.decisions)
    if (d.key == "layout") last_layout = &d;
  ASSERT_NE(last_layout, nullptr);
  EXPECT_EQ(last_layout->value, "single GPU");
  EXPECT_NE(last_layout->reason.find("does not fit the smallest, NVIDIA GeForce RTX 5060 Ti"), std::string::npos)
      << last_layout->reason;
  EXPECT_NE(last_layout->reason.find("1 GPU(s) left idle"), std::string::npos) << last_layout->reason;
  // Two 8 GB cards: no larger first GPU to fall back to. A copy fits neither, so the weights are split
  // over both: 2.49 + 2.00 + 1.34 = 5.83 GB per card of 8.55.
  const auto two = resolve_plan(profiles(), node(kRtx5060Ti8, 2), f);
  EXPECT_FALSE(two.refusal.has_value()) << *two.refusal;
  EXPECT_EQ(two.layout, "tp");
  EXPECT_EQ(two.group_size, 2);
}

// The 8 GB card first: the single process would run on it. Refused, and the message says the 5090
// can be put first.
TEST(ServeAutoFit, ASmallFirstCardIsRefusedAndTheLargerOneIsNamed) {
  NodeProbe mixed;
  mixed.gpus = {kRtx5060Ti8, kRtx5090};
  const auto plan = resolve_plan(profiles(), mixed, facts(kQwen3_4B, "Qwen/Qwen3-4B"));
  ASSERT_TRUE(plan.refusal.has_value());
  EXPECT_TRUE(has(plan.refusal, "does not fit one NVIDIA GeForce RTX 5060 Ti")) << *plan.refusal;
  EXPECT_TRUE(has(plan.refusal, "a single process runs on the first visible GPU")) << *plan.refusal;
  EXPECT_TRUE(has(plan.refusal, "CUDA_VISIBLE_DEVICES can put the NVIDIA GeForce RTX 5090")) << *plan.refusal;
}

TEST(ServeAutoFit, Qwen3_30B_A3BOnA32GbCardIsRefused) {
  const auto plan = resolve_plan(profiles(), node(kRtx5090, 1), facts(kQwen3_30B, "Qwen/Qwen3-30B-A3B"));
  EXPECT_EQ(plan.profile, "moe-hopper");
  ASSERT_TRUE(plan.refusal.has_value());
  EXPECT_TRUE(has(plan.refusal, "Expert parallelism: profile moe-hopper plans it on no GPU")) << *plan.refusal;
  // Its block-FP8 [128, 128] checkpoint keeps the experts fp8 with no flag, as the loader does
  // (python/tnd/config.py:expert_fp8_resident_for); TND_EXPERT_FP8_RESIDENT=0 dequantizes them to bf16.
  json fp8 = kQwen3_30B;
  fp8["quantization_config"] = {{"quant_method", "fp8"}, {"weight_block_size", {128, 128}}};
  const ModelFacts f = facts(fp8, "Qwen/Qwen3-30B-A3B-FP8");
  EXPECT_LT(f.approx_weight_bytes, 32e9);
  EXPECT_LT(resident_weight_bytes(f), 35e9);
  ModelFacts bf16 = f;
  bf16.load = load_options_from({}, [](const char *n) -> const char * {
    return std::string(n) == "TND_EXPERT_FP8_RESIDENT" ? "0" : nullptr;
  });
  EXPECT_GT(resident_weight_bytes(bf16), 60e9);
  const auto bf16_plan = resolve_plan(profiles(), node(kRtx5090, 1), bf16);
  ASSERT_TRUE(bf16_plan.refusal.has_value());
  EXPECT_TRUE(has(bf16_plan.refusal, "fp8 checkpoint held as bf16")) << *bf16_plan.refusal;
  EXPECT_TRUE(has(bf16_plan.refusal, "TND_EXPERT_FP8_RESIDENT=1")) << *bf16_plan.refusal;
}

// The invariant: every plan that served on H100 / H200 / B200 / B300 still plans the same way.
TEST(ServeAutoFit, DatacenterPlansAreUnchanged) {
  EXPECT_FALSE(resolve_plan(profiles(), node(kH100, 1), facts(kQwen32B, "Qwen/Qwen2.5-32B")).refusal);
  EXPECT_FALSE(resolve_plan(profiles(), node(kH100, 1), facts(kQwen3_30B, "Qwen/Qwen3-30B-A3B")).refusal);
  EXPECT_FALSE(resolve_plan(profiles(), node(kH100, 1), facts(kGptOss120B, "openai/gpt-oss-120b")).refusal);
  EXPECT_FALSE(resolve_plan(profiles(), node(kB200, 1), facts(kQwen3_8B, "Qwen/Qwen3-8B")).refusal);
  // EP plans and the V4 profiles are not fit-checked here.
  EXPECT_FALSE(resolve_plan(profiles(), node(kH200, 4), facts(kQwen3_235B_FP8, "x")).refusal);
  EXPECT_FALSE(plan_for(kB200, 4).refusal);
  // A hybrid with its linear_* fields missing, or an unknown size, is not checked, and the log says so.
  const auto hybrid = resolve_plan(profiles(), node(kH100, 1), facts(kQwen36, "Qwen/Qwen3.6-35B-A3B"));
  ASSERT_NE(find(hybrid, "fit"), nullptr);
  EXPECT_EQ(find(hybrid, "fit")->value, "not checked");
}

// Qwen3.6-35B-A3B-FP8 with every field the hybrid count reads (the public config.json's text tower).
// The count follows python/tnd/models/qwen3_x_moe.py layer by layer: the block-FP8 [128, 128]
// experts stay fp8 with no flag (python/tnd/config.py:expert_fp8_resident_for), the KV lives on
// the 10 full-attention layers, and each request row holds 61.9 MiB of linear state.
TEST(ServeAutoFit, Qwen36HybridIsFitCheckedWithItsLinearState) {
  json types = json::array();
  for (int i = 0; i < 40; ++i) types.push_back(i % 4 == 3 ? "full_attention" : "linear_attention");
  json cfg = kQwen36;
  cfg["quantization_config"] = {{"quant_method", "fp8"}, {"weight_block_size", {128, 128}}, {"fmt", "e4m3"}};
  auto &t = cfg["text_config"];
  t["num_attention_heads"] = 16;
  t["num_key_value_heads"] = 2;
  t["head_dim"] = 256;
  t["vocab_size"] = 248320;
  t["shared_expert_intermediate_size"] = 512;
  t["linear_num_key_heads"] = 16;
  t["linear_num_value_heads"] = 32;
  t["linear_key_head_dim"] = 128;
  t["linear_value_head_dim"] = 128;
  t["linear_conv_kernel_dim"] = 4;
  t["layer_types"] = types;
  const ModelFacts f = facts(cfg, "Qwen/Qwen3.6-35B-A3B-FP8");
  EXPECT_EQ(f.linear_state_bytes_per_request, 64880760u);  // the Python rule's 61.9 MiB
  EXPECT_EQ(f.kv_bytes_per_token, 20480u);                 // 10 full-attention layers
  EXPECT_TRUE(f.fp8_block_128_e4m3);
  // FP8 experts plus bf16 dense, router and embeddings: near the 37.5 GB checkpoint.
  EXPECT_GT(resident_weight_bytes(f), 36e9);
  EXPECT_LT(resident_weight_bytes(f), 39e9);
  for (int n : {1, 4}) {
    const auto plan = resolve_plan(profiles(), node(kH100, n), f);
    EXPECT_FALSE(plan.refusal);
    EXPECT_EQ(plan.layout, n == 1 ? "single" : "replicas");
    ASSERT_NE(find(plan, "fit"), nullptr);
    EXPECT_NE(find(plan, "fit")->reason.find("linear state"), std::string::npos) << find(plan, "fit")->reason;
  }
  // TND_EXPERT_FP8_RESIDENT=0 doubles the experts; a 32 GB card is then refused with the state named.
  ModelFacts bf16 = f;
  bf16.load = load_options_from({}, [](const char *n) -> const char * {
    return std::string(n) == "TND_EXPERT_FP8_RESIDENT" ? "0" : nullptr;
  });
  EXPECT_GT(resident_weight_bytes(bf16), 68e9);
  const auto small = resolve_plan(profiles(), node(kRtx5090, 1), f);
  ASSERT_TRUE(small.refusal.has_value());
  EXPECT_TRUE(has(small.refusal, "the linear state of 3 request rows")) << *small.refusal;
}

TEST(ServeAutoFit, ACpuOnlyHostIsToldItIsNotSupported) {
  EXPECT_TRUE(has(resolve_plan(profiles(), NodeProbe{}, facts(kQwen3_06B, "Qwen/Qwen3-0.6B")).refusal,
                  "CPU-only hosts are not supported"));
  // A model with no profile, too.
  json mamba = {{"model_type", "mamba"}, {"architectures", {"MambaForCausalLM"}}};
  const auto plan = resolve_plan(profiles(), NodeProbe{}, facts(mamba, "x/mamba"));
  EXPECT_EQ(plan.profile, "default");
  EXPECT_TRUE(has(plan.refusal, "CPU-only hosts are not supported"));
}

// ---- tensor parallelism and the absolute replica test (audit AC-3, AC-5, MC-1(b), MC-2, RT-5) ----
//
// On GPUs outside H100 / H200 / B200 / B300 a dense model gets one copy per GPU when the copy, the
// headroom and the smallest KV pool fit the smallest card; else the narrowest tensor-parallel group
// that splits the model and fits; else a refusal that lists every width tried. Nodes come from
// `assumed_node`, the parser behind `tnd-serve --dry-run --assume-node`.

namespace {

NodeProbe assumed(const std::string &spec) {
  std::string why;
  auto n = assumed_node(spec, &why);
  EXPECT_TRUE(n.has_value()) << why;
  return n ? *n : NodeProbe{};
}

const json kLlama31_8B = {{"model_type", "llama"},          {"architectures", {"LlamaForCausalLM"}},
                          {"num_hidden_layers", 32},        {"hidden_size", 4096},
                          {"intermediate_size", 14336},     {"num_attention_heads", 32},
                          {"num_key_value_heads", 8},       {"vocab_size", 128256}};  // 16.06e9 B
json qwen25_3b() {
  json j = qwen2(36, 2048, 11008, 16, 2);  // 2 KV heads
  j["vocab_size"] = 151936;
  j["tie_word_embeddings"] = true;
  return j;
}

}  // namespace

TEST(ServeAutoTp, AssumedSmallGpuNodesMatchTheHandBuiltOnes) {
  const NodeProbe n = assumed("rtx5080x2");
  ASSERT_EQ(n.gpu_count(), 2);
  EXPECT_EQ(n.gpus[0].memory_bytes, kRtx5080.memory_bytes);
  EXPECT_EQ(n.gpu_family(), "other");
  EXPECT_EQ(assumed("l4x4").gpus[0].name, "NVIDIA L4");
  EXPECT_EQ(assumed("a100-80x2").gpu_count(), 2);
  EXPECT_EQ(assumed("rtx5090x16").gpu_count(), 16);
}

TEST(ServeAutoTp, Qwen3_8BOnTwo16GbCardsIsTp2) {
  const auto plan = resolve_plan(profiles(), assumed("rtx5080x2"), facts(kQwen3_8B, "Qwen/Qwen3-8B"));
  EXPECT_EQ(plan.profile, "dense-one-gpu");
  ASSERT_FALSE(plan.refusal.has_value()) << *plan.refusal;
  EXPECT_EQ(plan.layout, "tp");
  EXPECT_EQ(plan.group_size, 2);
  EXPECT_EQ(plan.groups, 1);
  EXPECT_TRUE(plan.needs_group_launch());
  const Decision *layout = find(plan, "layout");
  ASSERT_NE(layout, nullptr);
  EXPECT_EQ(layout->value, "1 TP group(s) of 2 ranks, rank 0 serves HTTP");
  EXPECT_NE(layout->reason.find("widths tried: 2 (needs 10.79 GB per GPU of 17.09 GB)"), std::string::npos)
      << layout->reason;
  // 16.38 / 2 + 2.00 + 0.60 (4 of 8 KV heads) = 10.79 GB.
  const Decision *fit = find(plan, "fit");
  ASSERT_NE(fit, nullptr);
  EXPECT_EQ(fit->value, "10.79 GB of 17.09 GB per GPU");
  EXPECT_EQ(find(plan, "kv-heads"), nullptr);  // 8 KV heads split 4 + 4
  // Four such cards: two TP2 groups behind the router.
  const auto four = resolve_plan(profiles(), assumed("rtx5080x4"), facts(kQwen3_8B, "Qwen/Qwen3-8B"));
  EXPECT_EQ(four.layout, "tp");
  EXPECT_EQ(four.group_size, 2);
  EXPECT_EQ(four.groups, 2);
  EXPECT_EQ(four.gpus_used(), 4);
  // Four 8 GB cards: TP2 needs 10.79 GB per card, so the narrowest fit is TP4.
  const auto small = resolve_plan(profiles(), assumed("rtx5060ti8x4"), facts(kQwen3_8B, "Qwen/Qwen3-8B"));
  EXPECT_EQ(small.layout, "tp");
  EXPECT_EQ(small.group_size, 4);
}

TEST(ServeAutoTp, Qwen25_7BOnThree16GbCardsIsTp2WithOneIdle) {
  const auto plan = resolve_plan(profiles(), assumed("rtx5080x3"), facts(kQwen7B, "Qwen/Qwen2.5-7B"));
  ASSERT_FALSE(plan.refusal.has_value()) << *plan.refusal;
  EXPECT_EQ(plan.layout, "tp");
  EXPECT_EQ(plan.group_size, 2);
  EXPECT_EQ(plan.groups, 1);
  EXPECT_EQ(plan.gpus_used(), 2);
  ASSERT_NE(find(plan, "layout"), nullptr);
  EXPECT_NE(find(plan, "layout")->value.find("1 GPU(s) idle"), std::string::npos) << find(plan, "layout")->value;
  // 28 heads: no group of 3.
  EXPECT_NE(tp_width_blocker(facts(kQwen7B), 3).find("28 query heads % 3 = 1"), std::string::npos);
}

TEST(ServeAutoTp, SmallModelsThatFitOneCardAreReplicated) {
  const auto tiny = resolve_plan(profiles(), assumed("rtx5060ti8x4"), facts(kQwen3_06B, "Qwen/Qwen3-0.6B"));
  EXPECT_EQ(tiny.layout, "replicas");
  EXPECT_EQ(tiny.group_size, 4);
  // AC-5: 16.06 + 2.00 + 1.07 = 19.13 GB of an L4's 24.15. The 60% cut planned one process.
  const auto l4 = resolve_plan(profiles(), assumed("l4x4"), facts(kLlama31_8B, "meta-llama/Llama-3.1-8B"));
  EXPECT_EQ(l4.layout, "replicas");
  EXPECT_EQ(l4.group_size, 4);
  EXPECT_FALSE(l4.refusal.has_value());
  ASSERT_NE(find(l4, "fit"), nullptr);
  EXPECT_EQ(find(l4, "fit")->value, "19.13 GB of 24.15 GB");
}

TEST(ServeAutoTp, Qwen3_30B_A3BOnFour32GbCardsIsRefusedNamingEveryLayout) {
  const auto plan = resolve_plan(profiles(), assumed("rtx5090x4"), facts(kQwen3_30B, "Qwen/Qwen3-30B-A3B"));
  EXPECT_EQ(plan.profile, "moe-hopper");
  ASSERT_TRUE(plan.refusal.has_value());
  EXPECT_TRUE(has(plan.refusal, "Layouts tried: single GPU, and one copy per GPU (replicas)")) << *plan.refusal;
  EXPECT_TRUE(has(plan.refusal, "Tensor parallelism: profile moe-hopper has no rule for it.")) << *plan.refusal;
  // The same model fits an A100-80 with room for KV: one copy per GPU.
  EXPECT_EQ(resolve_plan(profiles(), assumed("a100-80x2"), facts(kQwen3_30B, "Qwen/Qwen3-30B-A3B")).layout,
            "replicas");
}

TEST(ServeAutoTp, ADenseModelNoWidthFitsIsRefusedWithEveryWidthTried) {
  const auto plan = resolve_plan(profiles(), assumed("rtx5060ti8x2"), facts(kQwen14B, "Qwen/Qwen2.5-14B"));
  ASSERT_TRUE(plan.refusal.has_value());
  EXPECT_TRUE(has(plan.refusal, "Tensor parallelism: widths tried, each rank on the smallest GPU")) << *plan.refusal;
  EXPECT_TRUE(has(plan.refusal, "2 (needs ")) << *plan.refusal;
  EXPECT_TRUE(has(plan.refusal, "none fits.")) << *plan.refusal;
}

TEST(ServeAutoTp, KvHeadReplicationAcceptsWidthsAboveTheKvHeads) {
  const ModelFacts f = facts(qwen25_3b(), "Qwen/Qwen2.5-3B");
  EXPECT_EQ(f.num_key_value_heads, 2);
  EXPECT_EQ(tp_width_blocker(f, 4), "");  // 4 % 2 == 0: each rank holds one KV head
  EXPECT_EQ(tp_width_blocker(f, 2), "");
  EXPECT_FALSE(tp_width_blocker(f, 3).empty());  // 16 heads % 3
  // One rank of four holds one of the two KV heads, so its minimum pool is half the model's.
  const FitCheck one = check_fit(kRtx5060Ti8, f), four = check_tp_fit(kRtx5060Ti8, f, 4);
  EXPECT_EQ(four.min_kv * 2, one.min_kv);
  EXPECT_EQ(four.weights, (one.weights + 3) / 4);
  // The operator's --layout tp --group-size 4 is accepted; a width the heads refuse is not.
  const auto op = resolve_operator_layout(profiles(), assumed("rtx5060ti8x4"), f, "tp", 4, 1);
  EXPECT_FALSE(op.refusal.has_value()) << *op.refusal;
  EXPECT_EQ(op.layout, "tp");
  EXPECT_EQ(op.gpus_used(), 4);
  const auto three = resolve_operator_layout(profiles(), assumed("rtx5060ti8x4"), f, "tp", 3, 1);
  EXPECT_TRUE(has(three.refusal, "--layout tp --group-size 3 cannot split")) << three.refusal.value_or("");
  EXPECT_TRUE(has(three.refusal, "Widths that split it: 2, 4.")) << three.refusal.value_or("");
}

TEST(ServeAutoTp, TpAutoTakesTheWidestWidthThatSplitsTheModel) {
  EXPECT_EQ(largest_tp_width(3, facts(kLlama31_8B)), 2);  // 32 heads, 8 KV heads: 3 splits neither
  EXPECT_EQ(largest_tp_width(4, facts(kLlama31_8B)), 4);
  EXPECT_EQ(largest_tp_width(8, facts(kQwen7B)), 4);      // 28 heads: 8 does not divide them
  EXPECT_EQ(largest_tp_width(4, facts(qwen25_3b())), 4);  // KV heads replicated
  EXPECT_EQ(largest_tp_width(3, facts(kLlama)), 3);       // unknown geometry: the loader decides
}

// The invariant: the datacenter families keep their 60% rule and never get a TP plan.
TEST(ServeAutoTp, DatacenterFamiliesNeverGetATpPlan) {
  for (const GpuInfo &g : {kH100, kH200, kB200, kB300})
    for (int n : {2, 4})
      for (const json &cfg : {kQwen7B, kQwen14B, kQwen32B, kQwen3_8B})
        EXPECT_NE(resolve_plan(profiles(), node(g, n), facts(cfg, "m")).layout, "tp") << g.name << " x" << n;
}

// A rig of two datacenter families (H100 + H200, B200 + B300) is `other` to gpu_family(), but it
// keeps the rules written for those cards, as before 2026-12-16: the 60% replica cut, else one
// process, and never a TP plan. The absolute replica test and the TP rule are for nodes with an
// RTX, L4 or A100 card in them.
TEST(ServeAutoTp, AMixedDatacenterRigKeepsTheDatacenterRules) {
  NodeProbe hopper;
  hopper.gpus = {kH100, kH200};
  NodeProbe blackwell;
  blackwell.gpus = {kB200, kB300};
  NodeProbe with_rtx;
  with_rtx.gpus = {kH100, kOther};
  EXPECT_EQ(hopper.gpu_family(), "other");
  EXPECT_TRUE(hopper.every_gpu_family_in({"h100", "h200", "b200", "b300"}));
  EXPECT_TRUE(blackwell.every_gpu_family_in({"h100", "h200", "b200", "b300"}));
  EXPECT_FALSE(with_rtx.every_gpu_family_in({"h100", "h200", "b200", "b300"}));
  EXPECT_FALSE(NodeProbe{}.every_gpu_family_in({"h100"}));
  // Llama-3.1-70B (141.1 GB): no card holds a copy. One process, not a TP2 group over H100 + H200.
  const json llama70b = {{"model_type", "llama"},       {"architectures", {"LlamaForCausalLM"}},
                         {"num_hidden_layers", 80},     {"hidden_size", 8192},
                         {"intermediate_size", 28672},  {"num_attention_heads", 64},
                         {"num_key_value_heads", 8},    {"vocab_size", 128256}};
  EXPECT_NEAR(static_cast<double>(facts(llama70b).approx_weight_bytes), 141.1e9, 0.5e9);
  EXPECT_EQ(resolve_plan(profiles(), hopper, facts(llama70b, "m")).layout, "single");
  // Qwen2.5-32B (65.5 GB) fits the H100 with the minimum KV pool but is over 60% of it: single,
  // not the 2 replicas the absolute test would give.
  EXPECT_EQ(resolve_plan(profiles(), hopper, facts(kQwen32B, "m")).layout, "single");
  // Qwen2.5-7B (15.2 GB) is under 60% of the H100: replicas, from the datacenter rule.
  const auto small = resolve_plan(profiles(), hopper, facts(kQwen7B, "m"));
  EXPECT_EQ(small.layout, "replicas");
  ASSERT_NE(find(small, "layout"), nullptr);
  EXPECT_NE(find(small, "layout")->reason.find("at most 60%"), std::string::npos) << find(small, "layout")->reason;
  for (const json &cfg : {kQwen7B, kQwen14B, kQwen32B, kQwen3_8B, llama70b}) {
    EXPECT_NE(resolve_plan(profiles(), hopper, facts(cfg, "m")).layout, "tp");
    EXPECT_NE(resolve_plan(profiles(), blackwell, facts(cfg, "m")).layout, "tp");
  }
  // Qwen3-30B-A3B (61 GB bf16) on H100 + H200: one process, as before (no rule for the pair).
  const auto moe = resolve_plan(profiles(), hopper, facts(kQwen3_30B, "Qwen/Qwen3-30B-A3B"));
  EXPECT_EQ(moe.layout, "single");
  ASSERT_NE(find(moe, "layout"), nullptr);
  EXPECT_NE(find(moe, "layout")->reason.find("two families"), std::string::npos) << find(moe, "layout")->reason;
  EXPECT_EQ(resolve_plan(profiles(), blackwell, facts(kQwen3_30B, "Qwen/Qwen3-30B-A3B")).layout, "single");
  // An H100 beside an RTX PRO 6000 takes the absolute test: a copy of Qwen2.5-32B fits the 80 GB card.
  EXPECT_EQ(resolve_plan(profiles(), with_rtx, facts(kQwen32B, "m")).layout, "replicas");
}

TEST(ServeAutoArgv, OneTpGroupBindsThePublicAddressOnRankZeroAndNeedsNoRouter) {
  GroupSpec s;
  s.layout = "tp";
  s.group_size = 2;
  s.groups = 1;
  s.host = "0.0.0.0";
  s.port = 8000;
  s.rank_cmd = {"r"};
  s.serve_args = {"--model", "m"};
  s.gpu_ids = {"0", "1", "2"};
  s.log_dir = "/tmp";
  EXPECT_FALSE(needs_router(s));
  const auto ranks = rank_commands(s);
  ASSERT_EQ(ranks.size(), 2u);
  EXPECT_EQ(flag_value(ranks[0].argv, "--host"), std::optional<std::string>("0.0.0.0"));
  EXPECT_EQ(flag_value(ranks[0].argv, "--port"), std::optional<std::string>("8000"));
  EXPECT_EQ(flag_value(ranks[1].argv, "--host"), std::optional<std::string>("127.0.0.1"));
  for (int r = 0; r < 2; ++r) {
    EXPECT_EQ(ranks[r].env.at("CUDA_VISIBLE_DEVICES"), "0,1");  // every rank sees the group's GPUs
    EXPECT_EQ(flag_value(ranks[r].argv, "--tensor-parallel-size"), std::optional<std::string>("2"));
    EXPECT_EQ(flag_value(ranks[r].argv, "--tp-rank"), std::optional<std::string>(std::to_string(r)));
    EXPECT_EQ(flag_value(ranks[r].argv, "--tp-master-port"), std::optional<std::string>("29500"));
    EXPECT_EQ(ranks[r].env.at("TND_TP_RANK"), std::to_string(r));
    EXPECT_EQ(ranks[r].env.at(kServeLayoutEnv), "tp");
    EXPECT_EQ(ranks[r].name, "rank" + std::to_string(r));
  }
  EXPECT_THROW(router_command(s, ranks), std::invalid_argument);
}

TEST(ServeAutoArgv, TwoTpGroupsPutRankZeroOfEachBehindTheRouter) {
  GroupSpec s;
  s.layout = "tp";
  s.group_size = 2;
  s.groups = 2;
  s.rank_cmd = {"r"};
  s.router = "router";
  s.gpu_ids = {"0", "1", "2", "3"};
  s.log_dir = "/tmp";
  ASSERT_TRUE(needs_router(s));
  const auto ranks = rank_commands(s);
  ASSERT_EQ(ranks.size(), 4u);
  EXPECT_EQ(ranks[2].env.at("CUDA_VISIBLE_DEVICES"), "2,3");
  EXPECT_EQ(ranks[3].env.at("CUDA_VISIBLE_DEVICES"), "2,3");
  EXPECT_EQ(flag_value(ranks[3].argv, "--tp-master-port"), std::optional<std::string>("29510"));
  EXPECT_EQ(ranks[0].env.at(kServeRanksEnv), "2");  // two schedulers share the sessions
  const auto router = router_command(s, ranks);
  EXPECT_EQ(flag_value(router.argv, "--upstreams"),
            std::optional<std::string>("http://127.0.0.1:18000,http://127.0.0.1:18002"));
  EXPECT_EQ(flag_value(router.argv, "--on-dead"), std::optional<std::string>("fail"));
}

TEST(ServeAutoArgv, AnOperatorTpSizeStartsTheGroupUnlessThisIsAlreadyARank) {
  const auto none = [](const char *) -> const char * { return nullptr; };
  std::string why;
  EXPECT_EQ(operator_tp_group({"--model", "m", "--tp", "2"}, none, &why), std::optional<int>(2));
  EXPECT_EQ(operator_tp_group({"--tensor-parallel-size=4"}, none, &why), std::optional<int>(4));
  EXPECT_EQ(operator_tp_group({"--tp", "auto"}, none, &why), std::optional<int>(0));
  EXPECT_FALSE(operator_tp_group({"--tp", "1"}, none, &why).has_value());
  EXPECT_FALSE(operator_tp_group({"--tp", "2", "--tp-rank", "0"}, none, &why).has_value());
  const auto rank_env = [](const char *n) -> const char * {
    return std::string(n) == "TND_TP_WORLD_SIZE" ? "2" : nullptr;
  };
  EXPECT_FALSE(operator_tp_group({"--tp", "2"}, rank_env, &why).has_value());
  EXPECT_TRUE(why.empty());
  EXPECT_FALSE(operator_tp_group({"--tp", "two"}, none, &why).has_value());
  EXPECT_NE(why.find("positive integer or auto"), std::string::npos);
  EXPECT_EQ(strip_tp_size_flags({"--model", "m", "--tp", "2", "--tensor-parallel-size=2", "--port", "1"}),
            (std::vector<std::string>{"--model", "m", "--port", "1"}));
}

// ---- a checkpoint the loader cannot read ------------------------
//
// tnd-serve chose 4 replicas for openai/gpt-oss-120b on 4x H200 and started them. All four died in
// python/tnd/model_loader.py: quant_method 'mxfp4' was a layout the loader refused. The planner then
// refused first, on any node, with the loader's rule. Since G1a step 7 (2026-11-19) the loader reads
// mxfp4 for GptOssForCausalLM, so gpt-oss is planned and an mxfp4 checkpoint of any other
// architecture is still refused. csrc/serve_auto/checkpoint_quant_cases.json holds the rule as a
// table, and CheckpointQuantParityTest in tests/test_serve_generic_row_cap.py checks the loader
// against it.

TEST(ServeAutoCheckpoint, AnMxfp4GptOssIsPlannedAndAnMxfp4OfAnotherArchitectureIsRefused) {
  const ModelFacts f = facts(kGptOss120B, "openai/gpt-oss-120b");
  EXPECT_EQ(f.checkpoint_quant, "mxfp4");
  EXPECT_TRUE(f.checkpoint_quant_readable);
  const auto h200 = resolve_plan(profiles(), node(kH200, 4), f);  // the node of the failed run
  EXPECT_EQ(h200.profile, "moe-hopper");
  EXPECT_EQ(h200.layout, "replicas");
  EXPECT_FALSE(h200.refusal.has_value()) << *h200.refusal;
  // A box with no GPU is refused for that, no longer for the checkpoint.
  const auto cpu = resolve_plan(profiles(), node(kH200, 0), f);
  ASSERT_TRUE(cpu.refusal.has_value());
  EXPECT_EQ(cpu.refusal->find("mxfp4"), std::string::npos) << *cpu.refusal;
  // NOT refused here on a B200: the MXFP4 expert GEMM is sm_90 only, and the loader refuses a
  // non-sm_90 GPU before reading an expert byte (GptOssMxFp4Residency). A planner refusal per GPU
  // family for this case is not built.
  EXPECT_FALSE(resolve_plan(profiles(), node(kB200, 1), f).refusal.has_value());
  // mxfp4 on any other architecture is refused as before.
  json qwen_mxfp4 = kQwen3_30B;
  qwen_mxfp4["quantization_config"] = {{"quant_method", "mxfp4"}};
  const auto other = resolve_plan(profiles(), node(kH200, 4), facts(qwen_mxfp4, "x/qwen3-mxfp4"));
  ASSERT_TRUE(other.refusal.has_value());
  EXPECT_NE(other.refusal->find("quant_method='mxfp4'"), std::string::npos) << *other.refusal;
  // A model no profile matches (an architecture with no profile gets the default) is refused the
  // same way.
  json awq = {{"model_type", "mamba"}, {"architectures", {"MambaForCausalLM"}}};
  awq["quantization_config"] = {{"quant_method", "awq"}, {"bits", 4}};
  const auto unmatched = resolve_plan(profiles(), node(kH200, 1), facts(awq, "x/mamba-awq"));
  EXPECT_EQ(unmatched.profile, "default");
  ASSERT_TRUE(unmatched.refusal.has_value());
  EXPECT_NE(unmatched.refusal->find("quant_method='awq'"), std::string::npos) << *unmatched.refusal;
}

// Boundary: every layout the loader reads is planned, not refused; an unread config is left to the
// loader. The table is the loader's rule, 16 cases.
TEST(ServeAutoCheckpoint, AgreesWithTheLoaderOnEveryCase) {
  // The table sits beside the profiles directory: csrc/serve_auto/checkpoint_quant_cases.json.
  std::ifstream in(fs::path(TND_SERVE_PROFILE_SOURCE_DIR).parent_path() / "checkpoint_quant_cases.json");
  ASSERT_TRUE(in) << "csrc/serve_auto/checkpoint_quant_cases.json is missing";
  json table;
  in >> table;
  ASSERT_GE(table.at("cases").size(), 10u);
  for (const auto &c : table.at("cases")) {
    const std::string name = c.at("name").get<std::string>();
    const bool loadable = c.at("loadable").get<bool>();
    const ModelFacts f = facts_from_config("x/y", &c.at("config"));
    EXPECT_EQ(f.checkpoint_quant, c.at("quant").get<std::string>()) << name;
    EXPECT_EQ(f.checkpoint_quant_readable, loadable) << name;
    EXPECT_EQ(checkpoint_refusal(f, {}).has_value(), !loadable) << name;
  }
  EXPECT_FALSE(checkpoint_refusal(facts_from_config("x/y", nullptr), {}).has_value());
  // bf16 gpt-oss and block-FP8 Qwen3 plan as before.
  json bf16 = kGptOss120B;
  bf16.erase("quantization_config");
  EXPECT_FALSE(resolve_plan(profiles(), node(kH200, 4), facts(bf16)).refusal.has_value());
  EXPECT_FALSE(resolve_plan(profiles(), node(kH200, 4), facts(kQwen3_235B_FP8)).refusal.has_value());
}

// `extra_checkpoint_quant`: a profile can say its model's loader path reads a format the loader's
// global rule does not. mxfp4 no longer needs it (the rule reads it for gpt-oss, see above), so the
// mechanism is pinned with awq, which nothing reads.
TEST(ServeAutoCheckpoint, AProfileThatListsAFormatItReadsIsNotRefusedForIt) {
  std::ifstream in(fs::path(TND_SERVE_PROFILE_SOURCE_DIR) / "moe-hopper.json");
  ASSERT_TRUE(in);
  json j;
  in >> j;
  json awq = kGptOss120B;
  awq["quantization_config"] = {{"quant_method", "awq"}, {"bits", 4}};
  const ModelFacts gpt_oss_awq = facts(awq, "x/gpt-oss-awq");
  const NodeProbe h200x4 = node(kH200, 4);
  EXPECT_TRUE(ServingProfile::from_json(j, "moe-hopper.json").resolve(h200x4, gpt_oss_awq).refusal.has_value());
  j["extra_checkpoint_quant"] = {"awq"};
  const ServingProfile reads_awq = ServingProfile::from_json(j, "moe-hopper.json");
  const ServingPlan plan = reads_awq.resolve(h200x4, gpt_oss_awq);
  EXPECT_FALSE(plan.refusal.has_value());
  EXPECT_EQ(plan.layout, "ep");  // awq experts count at 16 bits: ~230 GB, over 60% of one H200
  json gptq = kGptOss120B;
  gptq["quantization_config"] = {{"quant_method", "gptq"}, {"bits", 4}};
  EXPECT_TRUE(reads_awq.resolve(h200x4, facts(gptq, "x/gpt-oss-gptq")).refusal.has_value());
  j["extra_checkpoint_quant"] = "awq";  // a string, not a list
  EXPECT_THROW(ServingProfile::from_json(j, "moe-hopper.json"), std::runtime_error);
}

// ---- node probe: driver, CUDA driver, NVLink ----------------------------------

// `describe()` is the `auto-config: node` line. The driver, CUDA driver and NVLink fields appear
// only when the probe knew them; a field it did not know is left out, never printed as 0 or "?".
// No rule reads them yet (no driver-specific measurement exists), so this pins the log text only.
TEST(ServeAutoNode, DescribePrintsDriverCudaAndNvlinkWhenKnown) {
  NodeProbe known = node(kB200, 4);
  known.gpus.front().nvlink_active_links = 18;
  known.driver_version = "580.95.05";
  known.cuda_driver_version = 13000;
  EXPECT_EQ(known.describe(),
            "4x NVIDIA B200 (sm_100, 179 GiB, NVLink 18 links), host 1500 GiB available, "
            "driver 580.95.05, CUDA 13.0");

  // Nothing known: the line is what it was before the probe learned these fields.
  EXPECT_EQ(node(kB200, 4).describe(), "4x NVIDIA B200 (sm_100, 179 GiB), host 1500 GiB available");

  // A PCIe card reports 0 active links, which is a fact and is printed; the CUDA version alone is
  // enough to print its own field.
  NodeProbe pcie = node(kB200, 2);
  pcie.gpus.front().nvlink_active_links = 0;
  pcie.cuda_driver_version = 12080;
  EXPECT_EQ(pcie.describe(),
            "2x NVIDIA B200 (sm_100, 179 GiB, NVLink 0 links), host 1500 GiB available, CUDA 12.8");

  // `--assume-node` probes nothing, so every one of them stays unknown.
  std::string why;
  const auto assumed = assumed_node("b200x4", &why);
  ASSERT_TRUE(assumed.has_value()) << why;
  EXPECT_EQ(assumed->describe().find("NVLink"), std::string::npos);
  EXPECT_EQ(assumed->describe().find("driver"), std::string::npos);

  EXPECT_EQ(cuda_version_text(12080), "12.8");
  EXPECT_EQ(cuda_version_text(13000), "13.0");
}


// ---- v1 models: the real binary plans each one on a CPU box -----------------------
//
// D46 step 5 asks for per-model validation of every v1 model. This is the CPU half: `tnd-serve
// --dry-run --assume-node <family>x<count>` plans for a node this machine is not, reads the model's
// config.json from a checked-in fixture (no network), and prints its `profile` and `layout` lines.
// The GPU half (gate A4: the model loads, serves and answers correctly on the node) still needs a
// GPU run. docs/user/model-validation.md lists what each half proves.
//
// V4 and V4.1 use the existing tests/fixtures/deepseek_v4_flash and deepseek_v41 directories. The
// Qwen3-MoE and the two dense reference models are entries of tests/fixtures/serving_v1_models.json
// (their public config.json fields), written to a temporary directory as config.json.

namespace {

struct V1Model {
  const char *name;     // a directory under tests/fixtures/, or a key of serving_v1_models.json
  bool fixture_dir;     // true: a directory holding config.json
  const char *profile;  // the serving profile tnd-serve must pick
};

const V1Model kV1Models[] = {
    {"deepseek_v4_flash", true, "deepseek-v4-flash"},
    {"deepseek_v41", true, "deepseek-v41-flash"},
    {"Qwen/Qwen3-30B-A3B", false, "moe-hopper"},
    {"Qwen/Qwen3-8B", false, "dense-one-gpu"},
    {"meta-llama/Llama-3.1-8B-Instruct", false, "dense-one-gpu"},
};

const char *const kV1Nodes[] = {"b300x1", "b300x2", "b300x4", "b300x8", "b200x1",
                                "b200x4", "b200x8", "h200x1", "h200x4", "h200x8"};

// Plans the profile refuses today, by design of the profile file. Each is a finding of
// docs/user/model-validation.md, not a defect this test hides: a change that makes one plan must
// move it out of this list and into the docs page's table.
struct Refusal {
  const char *model, *node, *reason;
};
const Refusal kV1Refusals[] = {
    {"deepseek_v4_flash", "h200x1", "no working layout on Hopper"},
    {"deepseek_v4_flash", "h200x4", "no working layout on Hopper"},
    {"deepseek_v4_flash", "h200x8", "no working layout on Hopper"},
    {"deepseek_v41", "b300x1", "cannot hold DeepSeek-V4.1-Flash"},
    {"deepseek_v41", "b200x1", "cannot hold DeepSeek-V4.1-Flash"},
    {"deepseek_v41", "h200x1", "has no Hopper path"},
    {"deepseek_v41", "h200x4", "has no Hopper path"},
    {"deepseek_v41", "h200x8", "has no Hopper path"},
};

struct DryRun {
  int exit_code = -1;
  std::string out;  // stdout and stderr together
};

DryRun dry_run(const std::string &model_dir, const std::string &node_spec, const fs::path &scratch) {
  const fs::path out_path = scratch / "out.txt";
  const std::vector<std::string> argv = {TND_SERVE_BIN, "--dry-run", "--assume-node", node_spec,
                                         "--profile-dir", TND_SERVE_PROFILE_SOURCE_DIR,
                                         "--", "--model", model_dir};
  // No network and no inherited layout: the config comes from the fixture directory, and nothing in
  // the caller's shell may choose the layout for the planner.
  auto env = merged_env({{"HF_HUB_OFFLINE", "1"}, {"TND_SERVE_RANK_CMD", "python3 -m tnd.serve"},
                         {"HF_HOME", (scratch / "hf").string()}});
  for (const char *drop : {"TND_AUTOCONFIG_CHILD", "TND_EP_WORLD_SIZE", "TND_EP_RANK", "TND_SERVING_PROFILE_DIR",
                           "CUDA_VISIBLE_DEVICES", "TND_EP_WORLD1"})
    env.erase(std::remove_if(env.begin(), env.end(),
                             [&](const std::string &kv) { return kv.rfind(std::string(drop) + "=", 0) == 0; }),
              env.end());
  const int fd = ::open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  DryRun r;
  const pid_t pid = spawn(argv, env, fd);
  ::close(fd);
  if (pid <= 0) return r;
  int status = 0;
  for (int i = 0; i < 6000; ++i) {  // 30 s; a dry run takes milliseconds
    if (::waitpid(pid, &status, WNOHANG) == pid) {
      r.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  if (r.exit_code == -1) {
    ::kill(pid, SIGKILL);
    ::waitpid(pid, nullptr, 0);
  }
  std::ifstream in(out_path);
  std::stringstream ss;
  ss << in.rdbuf();
  r.out = ss.str();
  return r;
}

const Refusal *expected_refusal(const std::string &model, const std::string &node_spec) {
  for (const auto &r : kV1Refusals)
    if (model == r.model && node_spec == r.node) return &r;
  return nullptr;
}

}  // namespace

TEST(ServeAutoV1Models, EveryV1ModelGetsAProfileAndALayoutOnEveryTargetNode) {
  // TND_SERVE_PROFILE_SOURCE_DIR is <source>/csrc/serve_auto/profiles, so the fixtures are three folders up.
  const fs::path fixtures = fs::path(TND_SERVE_PROFILE_SOURCE_DIR).parent_path().parent_path().parent_path() /
                            "tests" / "fixtures";
  std::ifstream configs_in(fixtures / "serving_v1_models.json");
  ASSERT_TRUE(configs_in.good()) << fixtures / "serving_v1_models.json";
  const json configs = json::parse(configs_in);
  const fs::path scratch = fs::temp_directory_path() / ("tnd_v1_dry_" + std::to_string(::getpid()));
  fs::remove_all(scratch);
  fs::create_directories(scratch);
  // Removes the scratch folder on every exit, a failed ASSERT included.
  struct RemoveOnExit {
    fs::path dir;
    ~RemoveOnExit() {
      std::error_code ec;
      fs::remove_all(dir, ec);
    }
  } cleanup{scratch};
  for (const auto &m : kV1Models) {
    fs::path model_dir = fixtures / m.name;
    if (!m.fixture_dir) {
      ASSERT_TRUE(configs.contains(m.name)) << m.name;
      model_dir = scratch / "models" / m.name;
      fs::create_directories(model_dir);
      std::ofstream(model_dir / "config.json") << configs.at(m.name).dump(2);
    }
    ASSERT_TRUE(fs::is_regular_file(model_dir / "config.json")) << model_dir;
    for (const char *node_spec : kV1Nodes) {
      const std::string where = std::string(m.name) + " on " + node_spec;
      const DryRun r = dry_run(model_dir.string(), node_spec, scratch);
      // The config came from the fixture, never from the hub or the network.
      EXPECT_NE(r.out.find("-> profile " + std::string(m.profile) + " (config.json: " + model_dir.string()),
                std::string::npos)
          << where << "\n" << r.out;
      if (const Refusal *refusal = expected_refusal(m.name, node_spec)) {
        EXPECT_EQ(r.exit_code, kExitBadArgs) << where << "\n" << r.out;
        EXPECT_NE(r.out.find("auto-config: refused -- "), std::string::npos) << where << "\n" << r.out;
        EXPECT_NE(r.out.find(refusal->reason), std::string::npos) << where << "\n" << r.out;
        continue;
      }
      EXPECT_EQ(r.exit_code, kExitOk) << where << "\n" << r.out;
      EXPECT_EQ(r.out.find("refused"), std::string::npos) << where << "\n" << r.out;
      EXPECT_NE(r.out.find("auto-config: layout = "), std::string::npos) << where << "\n" << r.out;
      // The plan printed at least one command to start.
      EXPECT_NE(r.out.find("python3 -m tnd.serve --model " + model_dir.string()), std::string::npos)
          << where << "\n" << r.out;
    }
  }
}

// ---- the QIX_ settings (qix_settings.h; the same cases in tests/test_qix_settings.py) ---------------

namespace {

// A fake environment for resolve_qix_settings.
struct FakeEnv {
  std::map<std::string, std::string> vars;
  std::function<const char *(const char *)> fn() const {
    return [this](const char *n) -> const char * {
      auto it = vars.find(n);
      return it == vars.end() ? nullptr : it->second.c_str();
    };
  }
};

const QixSetting &row(const QixSettings &s, const std::string &name) {
  for (const auto &r : s.table)
    if (r.name == name) return r;
  throw std::out_of_range(name);
}

}  // namespace

TEST(QixSettings, ModelFromEnv) {
  FakeEnv env{{{"QIX_MODEL", "Qwen/Qwen3-8B"}}};
  const auto s = resolve_qix_settings({}, env.fn());
  EXPECT_EQ(flag_value(s.argv, "--model"), std::optional<std::string>("Qwen/Qwen3-8B"));
  EXPECT_EQ(row(s, "model").source, "env QIX_MODEL");
  // Unset: no --model is added, and the row says so.
  const auto none = resolve_qix_settings({}, FakeEnv{}.fn());
  EXPECT_FALSE(flag_value(none.argv, "--model"));
  EXPECT_EQ(row(none, "model").source, "default");
}

TEST(QixSettings, HostFromEnvAndLoopbackByDefault) {
  FakeEnv env{{{"QIX_HOST", "0.0.0.0"}}};
  const auto s = resolve_qix_settings({}, env.fn());
  EXPECT_EQ(flag_value(s.argv, "--host"), std::optional<std::string>("0.0.0.0"));
  EXPECT_EQ(row(s, "host").source, "env QIX_HOST");
  const auto def = resolve_qix_settings({}, FakeEnv{}.fn());
  EXPECT_EQ(row(def, "host").value, "127.0.0.1");
  EXPECT_EQ(row(def, "host").source, "default");
}

TEST(QixSettings, PortFromEnvAndABadPortIsRefused) {
  FakeEnv env{{{"QIX_PORT", "9001"}}};
  const auto s = resolve_qix_settings({}, env.fn());
  EXPECT_EQ(flag_value(s.argv, "--port"), std::optional<std::string>("9001"));
  EXPECT_EQ(row(s, "port").source, "env QIX_PORT");
  EXPECT_EQ(row(resolve_qix_settings({}, FakeEnv{}.fn()), "port").value, "8000");
  for (const char *bad : {"0", "65536", "80a", "-1", " 80", "+80"}) {
    FakeEnv b{{{"QIX_PORT", bad}}};
    EXPECT_NE(resolve_qix_settings({}, b.fn()).error.find("QIX_PORT"), std::string::npos) << bad;
  }
}

TEST(QixSettings, CacheDirFromEnvFillsOnlyUnsetCacheVariables) {
  FakeEnv env{{{"QIX_CACHE_DIR", "/cache/qix"}, {"TRITON_CACHE_DIR", "/mine/triton"}}};
  const auto s = resolve_qix_settings({"--model", "m"}, env.fn());
  EXPECT_EQ(s.cache_dir, "/cache/qix");
  EXPECT_EQ(row(s, "cache-dir").source, "env QIX_CACHE_DIR");
  EXPECT_EQ(s.env.at("TND_STARTUP_CACHE_DIR"), "/cache/qix/startup");
  EXPECT_EQ(s.env.at("FLASHINFER_WORKSPACE_BASE"), "/cache/qix/flashinfer");
  EXPECT_EQ(s.env.at("TORCHINDUCTOR_CACHE_DIR"), "/cache/qix/inductor");
  EXPECT_EQ(s.env.count("TRITON_CACHE_DIR"), 0u);  // the operator's own value stays
  EXPECT_EQ(s.env.at("QIX_CACHE_DIR"), "/cache/qix");  // every process started gets the resolved value
  // --cache-dir is the launcher's: it never reaches tnd.serve.
  const auto f = resolve_qix_settings({"--cache-dir", "/c", "--model", "m", "--cache-dir=/d"}, FakeEnv{}.fn());
  EXPECT_EQ(f.cache_dir, "/d");
  EXPECT_EQ(f.argv, (std::vector<std::string>{"--model", "m"}));
  EXPECT_EQ(f.env.at("QIX_CACHE_DIR"), "/d");
}

TEST(QixSettings, CacheDirDefaultIsXdgCacheHomeQix) {
  FakeEnv home{{{"HOME", "/home/u"}}};
  const auto d = resolve_qix_settings({}, home.fn());
  EXPECT_EQ(d.cache_dir, "/home/u/.cache/qix");
  EXPECT_EQ(row(d, "cache-dir").source, "default");
  EXPECT_EQ(d.env.at("TND_CUDA_HOME_CACHE"), "/home/u/.cache/qix/cuda-home");
  EXPECT_EQ(d.env.at("QIX_CACHE_DIR"), "/home/u/.cache/qix");
  FakeEnv xdg{{{"HOME", "/home/u"}, {"XDG_CACHE_HOME", "/x"}}};
  EXPECT_EQ(resolve_qix_settings({}, xdg.fn()).cache_dir, "/x/qix");
}

TEST(QixSettings, ArgsAreShellSplitAndComeBeforeTheCommandLine) {
  FakeEnv env{{{"QIX_ARGS", "--max-num-seqs 64 --served-model-name 'my model' --x \"a \\\"b\\\"\""}}};
  const auto s = resolve_qix_settings({"--model", "m", "--max-num-seqs", "8"}, env.fn());
  EXPECT_EQ(s.argv, (std::vector<std::string>{"--max-num-seqs", "64", "--served-model-name", "my model", "--x",
                                              "a \"b\"", "--model", "m", "--max-num-seqs", "8"}));
  EXPECT_EQ(flag_value(s.argv, "--max-num-seqs"), std::optional<std::string>("8"));  // the command line wins
  EXPECT_EQ(row(s, "extra args").source, "env QIX_ARGS");
  std::string why;
  EXPECT_FALSE(shell_split("--a 'open", &why));
  EXPECT_FALSE(shell_split("--a \\", &why));
  EXPECT_EQ(*shell_split("a'b c'd '' \\ x", &why), (std::vector<std::string>{"ab cd", "", " x"}));
  FakeEnv bad{{{"QIX_ARGS", "--a \"open"}}};
  EXPECT_NE(resolve_qix_settings({}, bad.fn()).error.find("QIX_ARGS"), std::string::npos);
}

TEST(QixSettings, FlagBeatsEnv) {
  FakeEnv env{{{"QIX_MODEL", "env-model"},
               {"QIX_HOST", "0.0.0.0"},
               {"QIX_PORT", "9001"},
               {"QIX_CACHE_DIR", "/env-cache"},
               {"QIX_ARGS", "--port 9002"}}};
  const auto s = resolve_qix_settings({"--model", "flag-model", "--host=10.0.0.1", "--cache-dir", "/flag-cache"},
                                      env.fn());
  EXPECT_EQ(flag_value(s.argv, "--model"), std::optional<std::string>("flag-model"));
  EXPECT_EQ(flag_value(s.argv, "--host"), std::optional<std::string>("10.0.0.1"));
  EXPECT_EQ(row(s, "model").source, "flag");
  EXPECT_EQ(row(s, "host").source, "flag");
  EXPECT_EQ(s.cache_dir, "/flag-cache");
  // A flag in QIX_ARGS beats the dedicated variable, and a command-line flag beats both.
  EXPECT_EQ(flag_value(s.argv, "--port"), std::optional<std::string>("9002"));
  EXPECT_EQ(row(s, "port").source, "env QIX_ARGS");
  const auto c = resolve_qix_settings({"--port", "9003"}, env.fn());
  EXPECT_EQ(flag_value(c.argv, "--port"), std::optional<std::string>("9003"));
  EXPECT_EQ(row(c, "port").source, "flag");
}

// The binary end to end: a replicas launch from QIX_ variables alone. Every copy gets the model and
// QIX_ARGS as flags, the cache variables, and HF_TOKEN / HF_HOME unchanged; the router gets the
// QIX_HOST / QIX_PORT bind; the log names each value's source and never prints the token.
TEST_F(ServeAutoBinary, QixSettingsAndHfVariablesReachEveryRank) {
  write_exec(dir_ / "rank.sh", R"(#!/bin/sh
port=""; prev=""
for a in "$@"; do [ "$prev" = "--port" ] && port="$a"; prev="$a"; done
printf '%s\n' "$@" > "$FAKE_OUT/rank_$port.args"
echo "token=$HF_TOKEN home=$HF_HOME startup=$TND_STARTUP_CACHE_DIR qix=$QIX_CACHE_DIR" > "$FAKE_OUT/rank_$port.env"
exec sleep 60
)");
  const std::map<std::string, std::string> vars = {
      {"QIX_MODEL", "m"},          {"QIX_HOST", "0.0.0.0"},        {"QIX_PORT", "9100"},
      {"QIX_CACHE_DIR", (dir_ / "cache").string()}, {"QIX_ARGS", "--max-num-seqs 7"},
      {"HF_TOKEN", "hf_secret_test"}, {"HF_HOME", (dir_ / "hf").string()}};
  for (const auto &[k, v] : vars) ::setenv(k.c_str(), v.c_str(), 1);
  start({"--layout", "replicas", "--group-size", "2"}, "0,1");
  for (const auto &[k, v] : vars) ::unsetenv(k.c_str());
  wait_files(3);
  for (const char *port : {"18000", "18001"}) {
    const auto args = lines(std::string("rank_") + port + ".args");
    EXPECT_EQ(flag_value(args, "--model"), std::optional<std::string>("m")) << port;
    EXPECT_EQ(flag_value(args, "--max-num-seqs"), std::optional<std::string>("7")) << port;
    EXPECT_EQ(text(std::string("rank_") + port + ".env"),
              "token=hf_secret_test home=" + (dir_ / "hf").string() + " startup=" + (dir_ / "cache").string() +
                  "/startup qix=" + (dir_ / "cache").string() + "\n");
  }
  const auto router = lines("router.args");
  EXPECT_EQ(flag_value(router, "--port"), std::optional<std::string>("9100"));
  EXPECT_EQ(flag_value(router, "--host"), std::optional<std::string>("0.0.0.0"));
  const std::string out = text("serve.out");
  EXPECT_NE(out.find("settings: port = 9100 (env QIX_PORT)"), std::string::npos) << out;
  EXPECT_NE(out.find("settings: model = m (env QIX_MODEL)"), std::string::npos) << out;
  EXPECT_NE(out.find("settings: HF_TOKEN set (value not printed)"), std::string::npos) << out;
  EXPECT_EQ(out.find("hf_secret_test"), std::string::npos) << out;
  EXPECT_TRUE(fs::is_directory(dir_ / "cache"));
}

// An operator's --tp 2 (audit AC-3): tnd-serve starts both ranks, rank 0 on the public port, every
// rank seeing both GPUs, no router. Before 2026-12-16 it exec'd one process that waited for a rank 1
// nobody started.
TEST_F(ServeAutoBinary, AnOperatorTpSizeStartsEveryRankAndRankZeroTakesThePort) {
  start({"--", "--model", "m", "--tp", "2", "--port", "8000"}, "0,1");
  wait_files(2);
  EXPECT_EQ(text("rank_8000.env"), "gpu=0,1 child=1 master=29500 ep=unset\n");
  EXPECT_EQ(text("rank_18001.env"), "gpu=0,1 child=1 master=29500 ep=unset\n");
  const auto a1 = lines("rank_18001.args");
  EXPECT_EQ(flag_value(a1, "--tp-rank"), std::optional<std::string>("1"));
  EXPECT_EQ(flag_value(a1, "--tensor-parallel-size"), std::optional<std::string>("2"));
  EXPECT_EQ(std::count(a1.begin(), a1.end(), "--tp"), 0);  // the operator's flag is replaced
  EXPECT_FALSE(fs::exists(dir_ / "router.args"));
  ::kill(pid_, SIGTERM);
  EXPECT_EQ(wait_exit(40), kExitOk);
  const std::string out = text("serve.out");
  EXPECT_NE(out.find("-> layout tp"), std::string::npos) << out;
  EXPECT_NE(out.find("TP rank 0 on 127.0.0.1:8000"), std::string::npos) << out;
}

TEST_F(ServeAutoBinary, ADeadTpRankEndsTheLaunchWith9) {
  start({"--layout", "tp", "--group-size", "2", "--", "--model", "m", "--port", "8000"}, "0,1", "18001");
  EXPECT_EQ(wait_exit(40), kExitDied);
}
