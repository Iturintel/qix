// The step-2 gate's host replay.
//
// It drives a ServeLoop with a stub forward, the same way tests/test_server_loop_stub.cpp
// does, through ServeLoop::run_iteration_for_test(): one call is one driver iteration,
// the same calls driver_main makes. No GPU, no Python, no thread of its own.
//
// The workload is fixed by --seed: --requests requests with mixed prompt and output
// lengths, a few submitted every few iterations, so the replay sees prompt steps,
// mixed steps, decode steps and retirements. The stub forward returns a token that
// depends only on (request id, step), so two runs of one binary do the same work.
//
// Output:
//   * --csv PATH: one row per iteration: iteration, scheduled, rows, tokens, the bytes
//     of the arrays the step would upload, and an FNV-1a hash of those arrays. Base
//     and head must write the same file (the "bytes per step no higher" gate).
//   * stdout: one summary line, `replay: iterations=N requests=R tokens_out=T`.
//   * exit 3 when the loop refuses a submit (the queue cap, #1050): the message on stderr
//     names the request and the counts. A refused request would make base and head run
//     different workloads, so the replay never drops one silently.
//   * --vocab V (default 0): the vocabulary the assembler sizes its token mask for. With
//     V > 0 the byte count includes the mask a step copies to the GPU, under the runner's
//     rule (CUDAGraphRunner._bitmask_to_copy, #1044): copy when a row has a grammar, when
//     the engine does not say (no AssembledBatch::num_grammar_rows), or on the
//     first clean step after a grammar step; skip while the device mask is all ones.
//
// scripts/plugin_abi/step_gate.sh runs it under callgrind with
// --toggle-collect=*run_iteration_for_test* and divides the instructions by N. The judged
// number leaves the stub forward out (a second --toggle-collect=*tnd_gate_stub_forward*);
// a third run without it gives the total, stub included, for continuity.
//
// With a plugin host in the build, the replay loads it before the first iteration (from
// TND_PLUGIN_CONFIG when the gate sets it) and prints `provider_calls=N`; with
// TND_GATE_FIXTURE_LIB it also prints the fixture plugin's own count, `fixture_calls=M`.
#include <dlfcn.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "csrc/core/batch_assembler.h"
#include "csrc/server/serve_loop.h"
#include "csrc/server/sink.h"
#if __has_include("csrc/plugin_host/plugin_host.h")
#include "csrc/plugin_host/plugin_host.h"
#define TND_REPLAY_HAS_PLUGIN_HOST 1
#endif

using namespace tnd::server;

namespace {

uint64_t fnv1a(uint64_t h, const void *p, size_t n) {
  const auto *b = static_cast<const uint8_t *>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ull;
  }
  return h;
}

struct Lcg {
  uint64_t s;
  uint32_t next() {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>(s >> 33);
  }
  int range(int lo, int hi) { return lo + static_cast<int>(next() % uint32_t(hi - lo + 1)); }
};

struct StepRow {
  int32_t scheduled, rows, tokens;
  uint64_t bytes, hash;
};

const char *arg(int argc, char **argv, const char *name, const char *dflt) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
  return dflt;
}

// AssembledBatch::num_grammar_rows when the build has it, else -1: the engine
// does not say, so the runner copies the mask every step.
template <class B>
auto grammar_rows_of(const B &b, int) -> decltype(int32_t(b.num_grammar_rows)) {
  return b.num_grammar_rows;
}
template <class B>
int32_t grammar_rows_of(const B &, long) {
  return -1;
}

struct StubState {
  int32_t mbps = 0;
  int32_t mask_words = 0;
  bool device_mask_clean = true;  // CUDAGraphBuffers fills the device mask with ones
  StepRow cur{};
};

}  // namespace

// The stub forward. It stands in for the model: it hashes the arrays a step would upload
// and returns one token per row. It is NOT driver code, so the gate does not judge it:
// step_gate.sh passes callgrind a second --toggle-collect on this function's name, which
// turns counting off on entry and back on at exit (plan decision H7). The function has a
// name of its own and is never inlined or cloned, so callgrind can find it.
__attribute__((noinline, noclone)) int32_t tnd_gate_stub_forward(
    StubState &st, const tnd::BatchAssembler::AssembledBatch &b, uint64_t *rid, int32_t *tok,
    bool *fin) {
  const int n = b.num_reqs;
  const int t = b.num_tokens;
  uint64_t h = 1469598103934665603ull, bytes = 0;
  auto take = [&](const void *p, size_t sz) {
    if (p == nullptr) return;
    h = fnv1a(h, p, sz);
    bytes += sz;
  };
  take(b.block_table, size_t(n) * size_t(st.mbps) * 4);
  take(b.slot_mapping, size_t(t) * 4);
  take(b.seq_lens, size_t(n) * 4);
  take(b.query_start_loc, size_t(n + 1) * 4);
  take(b.token_ids, size_t(t) * 4);
  take(b.positions, size_t(t) * 4);
  take(b.sample_indices, size_t(n) * 4);
  take(b.req_ids, size_t(n) * 8);
  if (st.mask_words > 0 && b.logit_bitmasks != nullptr) {
    const int32_t g = grammar_rows_of(b, 0);
    bool copy = true;
    if (g == 0 && st.device_mask_clean) copy = false;
    st.device_mask_clean = (g == 0);
    if (copy) take(b.logit_bitmasks, size_t(n) * size_t(st.mask_words) * 4);
  }
  st.cur.rows = n;
  st.cur.tokens = t;
  st.cur.bytes = bytes;
  st.cur.hash = h;
  for (int i = 0; i < n; ++i) {
    rid[i] = b.req_ids[i];
    const int32_t pos = b.positions[b.sample_indices[i]];
    tok[i] = static_cast<int32_t>((b.req_ids[i] * 31u + uint64_t(pos)) % 32000u);
    fin[i] = false;
  }
  return n;
}

// The workload's length ranges, in tokens. The pool below is sized from them.
constexpr int kPromptMin = 16, kPromptMax = 600;
constexpr int kOutputMin = 16, kOutputMax = 256;

int main(int argc, char **argv) {
  const int n_requests = std::atoi(arg(argc, argv, "--requests", "64"));
  const uint64_t seed = std::strtoull(arg(argc, argv, "--seed", "1"), nullptr, 10);
  const int max_iters = std::atoi(arg(argc, argv, "--max-iters", "20000"));
  const char *csv_path = arg(argc, argv, "--csv", "");
  const int32_t vocab = std::atoi(arg(argc, argv, "--vocab", "0"));

  ServeConfig cfg;
  cfg.max_num_seqs = 16;
  cfg.max_num_tokens = 1024;  // prompts are chunked
  cfg.block_size = 16;
  cfg.vocab_size = vocab;
  // The pool is sized from the workload so the queue cap (queue_cap_sessions:
  // max(max_num_seqs, num_blocks / max_blocks_per_seq), #1050) admits every request
  // the replay submits, even if all of them wait at once:
  //   max_blocks_per_seq = ceil((kPromptMax + kOutputMax) / block_size), the longest request;
  //   num_blocks         = n_requests x max_blocks_per_seq, so the cap is >= n_requests.
  // A base without the cap runs the same workload, so base and head run the same
  // iterations. The pool then holds every request at full length: the replay no longer
  // reaches the KV-full paths (it did at 512 blocks, before the cap refused submits).
  cfg.max_blocks_per_seq = (kPromptMax + kOutputMax + cfg.block_size - 1) / cfg.block_size;
  cfg.num_blocks = n_requests * cfg.max_blocks_per_seq;
  const int32_t mask_words = vocab > 0 ? (vocab + 31) / 32 : 0;

  StubState st;
  st.mbps = cfg.max_blocks_per_seq;
  st.mask_words = mask_words;
  ForwardSampleFn stub = [&st](const tnd::BatchAssembler::AssembledBatch &b,
                               const ServerSamplingParams &,
                               const std::vector<std::vector<int32_t>> *, const RowSampling *,
                               uint64_t *rid, int32_t *tok, bool *fin, int32_t *, int32_t *,
                               int32_t *) -> int32_t {
    return tnd_gate_stub_forward(st, b, rid, tok, fin);
  };
  StepRow &cur = st.cur;
  DecodeFn decode = [](const std::vector<int32_t> &ids) { return std::string(ids.size(), 'x'); };

#ifdef TND_REPLAY_HAS_PLUGIN_HOST
  char why[1024];  // the error names the config path twice; 512 cut a long checkout path short
  if (tnd_ph_load(TND_PH_ROLE_TEST, nullptr, why, sizeof why) != TND_PH_OK) {
    std::fprintf(stderr, "replay: plugin host: %s\n", why);
    return 2;
  }
  const uint64_t calls_before = tnd_ph_counter(TND_PH_COUNT_PROVIDER_CALLS);
#endif
  ServeLoop loop(cfg, stub, decode);
  loop.open_for_test();

  Lcg rng{seed};
  std::vector<std::shared_ptr<CollectingSink>> sinks;
  std::vector<StepRow> rows;
  rows.reserve(size_t(max_iters));
  int submitted = 0;
  int it = 0;
  for (; it < max_iters; ++it) {
    // A few arrivals every 8 iterations until every request is in.
    if (submitted < n_requests && it % 8 == 0) {
      const int burst = rng.range(1, 4);
      for (int k = 0; k < burst && submitted < n_requests; ++k, ++submitted) {
        std::vector<int32_t> prompt(size_t(rng.range(kPromptMin, kPromptMax)));
        // A shared 64-token head on every third request, so the prefix map hits.
        for (size_t j = 0; j < prompt.size(); ++j)
          prompt[j] = (submitted % 3 == 0 && j < 64) ? int32_t(j + 1) : int32_t(rng.range(1, 31999));
        ServerSamplingParams sp;
        sp.max_new_tokens = rng.range(kOutputMin, kOutputMax);
        auto s = std::make_shared<CollectingSink>();
        // A refused submit changes the workload under the gate (base and head would no
        // longer run the same requests), so it ends the replay with an error.
        if (!loop.submit(std::move(prompt), sp, s).accepted) {
          std::fprintf(stderr,
                       "replay: request %d of %d was refused at submit at iteration %d "
                       "(%d submitted, %d accepted); the pool (%d blocks, %d per sequence) "
                       "does not admit the workload\n",
                       submitted + 1, n_requests, it, submitted + 1, submitted, cfg.num_blocks,
                       cfg.max_blocks_per_seq);
          return 3;
        }
        sinks.push_back(std::move(s));
      }
    }
    cur = StepRow{};
    cur.scheduled = loop.run_iteration_for_test();
    rows.push_back(cur);
    if (submitted == n_requests && cur.scheduled == 0 && loop.idle_for_test()) {
      ++it;
      break;
    }
  }

  uint64_t tokens_out = 0;
  for (auto &s : sinks) tokens_out += s->completion_tokens;
  if (csv_path[0] != '\0') {
    FILE *f = std::fopen(csv_path, "w");
    if (f == nullptr) {
      std::perror(csv_path);
      return 2;
    }
    std::fprintf(f, "iteration,scheduled,rows,tokens,bytes,hash\n");
    for (size_t i = 0; i < rows.size(); ++i)
      std::fprintf(f, "%zu,%d,%d,%d,%llu,%016llx\n", i, rows[i].scheduled, rows[i].rows,
                   rows[i].tokens, (unsigned long long)rows[i].bytes,
                   (unsigned long long)rows[i].hash);
    std::fclose(f);
  }
  std::printf("replay: iterations=%d requests=%d tokens_out=%llu\n", it, submitted,
              (unsigned long long)tokens_out);
#ifdef TND_REPLAY_HAS_PLUGIN_HOST
  // Provider calls made while the replay ran (step gate: must be 0). The host
  // loads from TND_PLUGIN_CONFIG when the gate sets it, before the first iteration.
  std::printf("replay: provider_calls=%llu dlopens=%llu\n",
              (unsigned long long)(tnd_ph_counter(TND_PH_COUNT_PROVIDER_CALLS) - calls_before),
              (unsigned long long)tnd_ph_counter(TND_PH_COUNT_DLOPENS));
#endif
  // The plugin's own count of calls into it (tests/plugins/fixture_plugin.c
  // fx_call_count). The host counter sees only calls the host makes; this sees any.
  if (const char *lib = std::getenv("TND_GATE_FIXTURE_LIB"); lib != nullptr && lib[0] != '\0') {
    void *h = dlopen(lib, RTLD_NOW | RTLD_NOLOAD);
    auto count = h ? reinterpret_cast<unsigned long (*)()>(dlsym(h, "fx_call_count")) : nullptr;
    if (count == nullptr) {
      std::fprintf(stderr, "replay: %s is not loaded or has no fx_call_count\n", lib);
      return 2;
    }
    std::printf("replay: fixture_calls=%lu\n", count());
    dlclose(h);
  }
  return (submitted == n_requests && it < max_iters) ? 0 : 1;
}
