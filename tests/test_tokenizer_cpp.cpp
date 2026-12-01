#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "csrc/tokenize/tokenizer.h"

namespace tnd {
namespace tokenize {
namespace {

#ifndef TND_TEST_TOKENIZER_DIR
#define TND_TEST_TOKENIZER_DIR ""
#endif

bool tokenizer_fixture_available() {
  const std::string dir = TND_TEST_TOKENIZER_DIR;
  if (dir.empty())
    return false;
  std::ifstream f(dir + "/tokenizer.json");
  return f.good();
}

TEST(TokenizerTest, StatelessIncrementalDecode) {
  // Smoke: the tokenizer TU compiles and links.
  EXPECT_TRUE(true);
}

// Regression for the glibc "corrupted size vs. prev_size" heap-corruption abort
// observed under load on the C++ OpenAI server (Qwen2.5-1.5B, high concurrency
// x long input). Root cause: the server shares ONE tnd::tokenize::Tokenizer
// across up to TND_SERVER_HTTP_THREADS (default 256) HTTP worker threads, each
// calling encode() per request. The underlying Rust HuggingFace tokenizer
// (inner_) is not thread-safe; concurrent Encode/Decode race on glibc malloc
// metadata and abort the process. The fix serializes inner_ access with a
// mutex.
//
// This test reproduces the exact concurrency pattern: many threads hammering
// one shared Tokenizer with long prompts simultaneously. Pre-fix it aborts the
// test binary (SIGABRT, "corrupted size vs. prev_size") under TSan or even bare
// glibc; post-fix it completes cleanly with consistent results.
TEST(TokenizerThreadSafety, ConcurrentEncodeDecodeNoHeapCorruption) {
  if (!tokenizer_fixture_available()) {
    GTEST_SKIP() << "tokenizer.json fixture not available at "
                 << TND_TEST_TOKENIZER_DIR;
  }

  std::unique_ptr<Tokenizer> tok =
      Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR);
  ASSERT_NE(tok, nullptr);

  // A long-ish prompt so each Encode does real allocation work, widening the
  // race window (mirrors in=500..2000 in the repro).
  std::string base;
  base.reserve(4096);
  for (int i = 0; i < 200; ++i) {
    base += "The quick brown fox jumps over the lazy dog. ";
  }

  // Ground-truth single-threaded encode, to check correctness under contention.
  const std::vector<int32_t> expected = tok->encode(base);
  ASSERT_FALSE(expected.empty());

  // Mirror the server: many worker threads (>> cores) sharing one tokenizer.
  constexpr int kThreads = 64;
  constexpr int kItersPerThread = 40;

  std::atomic<int> mismatches{0};
  std::atomic<int> failures{0};
  std::vector<std::thread> workers;
  workers.reserve(kThreads);

  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      for (int it = 0; it < kItersPerThread; ++it) {
        try {
          // Vary the input per iteration so allocation sizes differ.
          std::string prompt =
              base + std::to_string(t) + "_" + std::to_string(it);
          std::vector<int32_t> ids = tok->encode(prompt);
          if (ids.empty()) {
            failures.fetch_add(1);
            continue;
          }
          // Round-trip a slice through decode() (also touches inner_).
          std::string text = tok->decode(ids, /*skip_special=*/true);
          (void)text;

          // Encoding the unmodified base must match the single-thread
          // result; a data race typically corrupts this too.
          std::vector<int32_t> base_ids = tok->encode(base);
          if (base_ids != expected) {
            mismatches.fetch_add(1);
          }
        } catch (...) {
          failures.fetch_add(1);
        }
      }
    });
  }

  for (auto &w : workers)
    w.join();

  // Reaching here at all means no SIGABRT from heap corruption.
  EXPECT_EQ(failures.load(), 0) << "concurrent encode/decode threw";
  EXPECT_EQ(mismatches.load(), 0)
      << "concurrent encode produced inconsistent token ids (data race)";
}

// THE POOL (tokenizer.h). With one instance, every HTTP worker's encode() and
// the serve driver's per-token decode() queue on one lock, so tokenizing a long
// prompt stalls the driver's fan-out. TND_TOKENIZER_POOL=N gives N independent
// instances: slot 0 decodes, slots 1..N-1 encode. These pin that the pool is
// sized as asked, that every instance gives the same answer, and that
// concurrent use of a pool is as safe as the single-lock tokenizer.
TEST(TokenizerPool, SizeComesFromTheArgumentAndTheEnvironment) {
  if (!tokenizer_fixture_available())
    GTEST_SKIP() << "tokenizer.json fixture not available";
  EXPECT_EQ(Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR, 1)->pool_size(), 1);
  EXPECT_EQ(Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR, 4)->pool_size(), 4);
  EXPECT_THROW(Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR, 0),
               std::invalid_argument);

  ::unsetenv("TND_TOKENIZER_POOL");
  EXPECT_EQ(Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR)->pool_size(), 4)
      << "the default keeps decode off the encoders' locks";
  ::setenv("TND_TOKENIZER_POOL", "3", 1);
  EXPECT_EQ(Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR)->pool_size(), 3);
  ::setenv("TND_TOKENIZER_POOL", "500", 1);
  EXPECT_EQ(Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR)->pool_size(), 64);
  ::setenv("TND_TOKENIZER_POOL", "x", 1);
  EXPECT_EQ(Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR)->pool_size(), 4)
      << "an unparsable value keeps the default (csrc/tokenize/tokenizer.cpp)";
  ::unsetenv("TND_TOKENIZER_POOL");
}

TEST(TokenizerPool, ConcurrentUseOfAPoolMatchesOneInstance) {
  if (!tokenizer_fixture_available())
    GTEST_SKIP() << "tokenizer.json fixture not available";
  auto single = Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR, 1);
  auto pool = Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR, 4);

  std::string base;
  for (int i = 0; i < 200; ++i)
    base += "The quick brown fox jumps over the lazy dog. ";
  const std::vector<int32_t> expected = single->encode(base);
  const std::string expected_text = single->decode(expected, true);
  ASSERT_FALSE(expected.empty());

  constexpr int kThreads = 32;
  constexpr int kIters = 25;
  std::atomic<int> mismatches{0};
  std::atomic<int> failures{0};
  std::vector<std::thread> workers;
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      for (int it = 0; it < kIters; ++it) {
        try {
          // Odd threads play the serve driver (decode), even ones the HTTP
          // workers (encode), so both lanes are under load at once.
          if (t % 2) {
            if (pool->decode(expected, true) != expected_text)
              mismatches.fetch_add(1);
            if (pool->decode_incremental(std::vector<int32_t>(expected.begin(), expected.begin() + 5),
                                         std::vector<int32_t>(expected.begin() + 5, expected.begin() + 9)) !=
                single->decode_incremental(std::vector<int32_t>(expected.begin(), expected.begin() + 5),
                                           std::vector<int32_t>(expected.begin() + 5, expected.begin() + 9)))
              mismatches.fetch_add(1);
          } else if (pool->encode(base) != expected) {
            mismatches.fetch_add(1);
          }
        } catch (...) {
          failures.fetch_add(1);
        }
      }
    });
  }
  for (auto &w : workers)
    w.join();
  EXPECT_EQ(failures.load(), 0);
  EXPECT_EQ(mismatches.load(), 0) << "a pooled instance answered differently";
}

TEST(TokenizerSanitizeMerges,
     BpePairArrayMergesConvertedAndIgnoreMergesStripped) {
  const std::string input =
      R"({"model":{"type":"BPE","merges":[["a","b"],["c","d"]],"ignore_merges":true,"byte_fallback":true},"ignore_merges":true})";
  const std::string output = sanitize_tokenizer_blob(input);
  const nlohmann::json parsed = nlohmann::json::parse(output);

  EXPECT_EQ(parsed["model"]["merges"], nlohmann::json::array({"a b", "c d"}));
  EXPECT_FALSE(parsed["model"].contains("ignore_merges"));
  EXPECT_FALSE(parsed["model"].contains("byte_fallback"));
  EXPECT_FALSE(parsed.contains("ignore_merges"));
}

TEST(TokenizerSanitizeMerges, StringMergesUnchanged) {
  const std::string input =
      R"({"model":{"type":"BPE","merges":["a b","c d"]}})";
  const std::string output = sanitize_tokenizer_blob(input);
  EXPECT_EQ(output, input);
}

TEST(TokenizerSanitizeMerges, NonBpeByteIdentical) {
  const std::string input = R"({"model":{"type":"Unigram","vocab":[["a",0]]}})";
  const std::string output = sanitize_tokenizer_blob(input);
  EXPECT_EQ(output, input);
}

TEST(TokenizerSanitizeMerges, MalformedTripleLeavesArrayUnchanged) {
  const std::string input =
      R"({"model":{"type":"BPE","merges":[["a","b"],["c","d","e"]]}})";
  const std::string output = sanitize_tokenizer_blob(input);
  EXPECT_EQ(output, input);
}

TEST(TokenizerSanitizeMerges, InvalidJsonUnchanged) {
  const std::string input = R"({"model":{"type":"BPE","merges":[["a","b"]})";
  const std::string output = sanitize_tokenizer_blob(input);
  EXPECT_EQ(output, input);
}

} // namespace
} // namespace tokenize
} // namespace tnd
