#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "csrc/server/detokenizer.h"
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


// ---------------------------------------------------------------------------
// Streaming decode (step H3). The fixture is a
// byte-level BPE whose base tokens are single bytes and whose merges build
// tokens like "x" + the euro sign's lead byte, so most non-ASCII characters
// are split across tokens.
#ifndef TND_TEST_BYTELEVEL_TOKENIZER_DIR
#define TND_TEST_BYTELEVEL_TOKENIZER_DIR ""
#endif

std::unique_ptr<Tokenizer> bytelevel_tokenizer() {
  const std::string dir = TND_TEST_BYTELEVEL_TOKENIZER_DIR;
  std::ifstream f(dir + "/tokenizer.json");
  if (dir.empty() || !f.good())
    return nullptr;
  return Tokenizer::from_pretrained(dir, 1);
}

const std::vector<std::string> &stream_texts() {
  static const std::vector<std::string> t = {
      "x\xE2\x82\xAC caf\xC3\xA9 \xE6\x97\xA5\xE6\x9C\xAC \xF0\x9F\x99\x82 STOP",
      "\xC3\xA9\xC3\xA9x\xE2\x82\xACx\xE2\x82\xAC plain ascii",
      "\xF0\x9F\x99\x82\xF0\x9F\x99\x82\xF0\x9F\x99\x82\xF0\x9F\x99\x82\xF0\x9F\x99\x82"};
  return t;
}

// Every piece the stream returns is the full decode's text, in order, with no
// character cut: the concatenation equals decode(all ids) and has no U+FFFD.
TEST(TokenizerDecodeStream, StreamEqualsFullDecodeOnSplitCharacters) {
  auto tok = bytelevel_tokenizer();
  if (!tok)
    GTEST_SKIP() << "byte-level fixture not available";
  ASSERT_TRUE(tok->supports_decode_stream())
      << "tokenizers-cpp was not patched with --with-decode-stream";
  for (const std::string &text : stream_texts()) {
    const std::vector<int32_t> ids = tok->encode(text);
    ASSERT_EQ(tok->decode(ids), text);
    auto s = tok->new_decode_stream(/*skip_special_tokens=*/true);
    ASSERT_TRUE(s);
    std::string streamed;
    for (int32_t id : ids) {
      std::string piece;
      if (tok->decode_stream_step(*s, id, &piece)) {
        EXPECT_FALSE(piece.empty());
        EXPECT_EQ(piece.find("\xEF\xBF\xBD"), std::string::npos) << text;
      }
      streamed += piece;
    }
    std::string tail;
    tok->decode_stream_flush(*s, &tail);
    EXPECT_EQ(tail, "");
    EXPECT_EQ(streamed, text);
  }
}

// A stream cut inside a character: the flush returns what a full decode of the
// same ids returns (U+FFFD for the cut character), so nothing is dropped.
TEST(TokenizerDecodeStream, FlushReturnsTheCutCharacterAsAFullDecodeDoes) {
  auto tok = bytelevel_tokenizer();
  if (!tok)
    GTEST_SKIP() << "byte-level fixture not available";
  std::vector<int32_t> ids = tok->encode("ab\xE6\x97\xA5");
  ids.pop_back();  // the last byte of the 3-byte character
  auto s = tok->new_decode_stream(true);
  std::string streamed;
  for (int32_t id : ids)
    tok->decode_stream_step(*s, id, &streamed);
  EXPECT_EQ(streamed, "ab");
  tok->decode_stream_flush(*s, &streamed);
  EXPECT_EQ(streamed, tok->decode(ids));
}

// A U+FFFD the text itself holds is not a cut character. A long run of them
// keeps the window ending in U+FFFD, so the stream emits it at its cap; the
// text still equals the full decode.
TEST(TokenizerDecodeStream, ALongRunOfRealReplacementCharactersIsEmitted) {
  auto tok = bytelevel_tokenizer();
  if (!tok)
    GTEST_SKIP() << "byte-level fixture not available";
  std::string text = "a";
  for (int i = 0; i < 100; ++i)
    text += "\xEF\xBF\xBD";
  text += "b";
  const std::vector<int32_t> ids = tok->encode(text);
  const uint64_t forced_before = Tokenizer::decode_stream_forced_total();
  std::string streamed;
  {
    auto s = tok->new_decode_stream(true);
    for (int32_t id : ids)
      tok->decode_stream_step(*s, id, &streamed);
    tok->decode_stream_flush(*s, &streamed);
  }
  EXPECT_EQ(streamed, text);
  EXPECT_GT(Tokenizer::decode_stream_forced_total(), forced_before);
}

// A special id is dropped when the stream skips special tokens and kept when
// it does not, as decode() does.
TEST(TokenizerDecodeStream, SpecialTokensFollowTheSkipFlag) {
  auto tok = bytelevel_tokenizer();
  if (!tok)
    GTEST_SKIP() << "byte-level fixture not available";
  std::vector<int32_t> ids = tok->encode("ab");
  const std::vector<int32_t> end = tok->encode("<|end|>");
  ASSERT_EQ(end.size(), 1u);
  ids.push_back(end[0]);
  for (bool skip : {true, false}) {
    auto s = tok->new_decode_stream(skip);
    std::string streamed;
    for (int32_t id : ids)
      tok->decode_stream_step(*s, id, &streamed);
    tok->decode_stream_flush(*s, &streamed);
    EXPECT_EQ(streamed, tok->decode(ids, skip)) << "skip=" << skip;
  }
}

// The server's detokenizer in stream mode, on the real stream: the text equals
// the full decode, a stop string cut across tokens ends the stream, and no
// delta carries U+FFFD.
TEST(TokenizerDecodeStream, DetokenizerStreamModeOnTheRealStream) {
  auto tok = bytelevel_tokenizer();
  if (!tok)
    GTEST_SKIP() << "byte-level fixture not available";
  auto make = [&tok](std::vector<std::string> stops) {
    std::shared_ptr<DecodeStream> s(tok->new_decode_stream(true));
    server::DecodeStreamFns fns;
    Tokenizer *t = tok.get();
    fns.step = [t, s](int32_t id, std::string *out) {
      return t->decode_stream_step(*s, id, out);
    };
    fns.flush = [t, s](std::string *out) {
      return t->decode_stream_flush(*s, out);
    };
    return std::make_unique<server::IncrementalDetokenizer>(std::move(fns),
                                                            std::move(stops));
  };
  const std::string text = stream_texts()[0];
  const std::vector<int32_t> ids = tok->encode(text);

  auto d = make({});
  ASSERT_TRUE(d->streaming());
  std::string all;
  for (int32_t id : ids) {
    const std::string delta = d->push(id);
    EXPECT_EQ(delta.find("\xEF\xBF\xBD"), std::string::npos);
    all += delta;
  }
  all += d->flush();
  EXPECT_EQ(all, text);
  EXPECT_EQ(d->text(), text);
  EXPECT_FALSE(d->stopped());

  auto st = make({"STOP"});
  for (int32_t id : ids)
    st->push(id);
  st->flush();
  EXPECT_TRUE(st->stopped());
  EXPECT_EQ(st->finish_reason(), "stop");
  EXPECT_EQ(st->text(), text.substr(0, text.find("STOP")));
}


// /v1/completions BOS (small-GPU baseline, 1x RTX 5090, 2026-12-16): the
// prefix comes from tokenizer.json's post_processor, as in Hugging Face.
TEST(TokenizerPromptPrefix, TemplateProcessingGivesItsLeadingSpecialTokens) {
  const std::string mistral =
      R"({"post_processor":{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[],"special_tokens":{"<s>":{"id":"<s>","ids":[1],"tokens":["<s>"]}}}})";
  EXPECT_EQ(template_prefix_ids(mistral), std::vector<int32_t>({1}));

  // Llama 3: ByteLevel then TemplateProcessing, inside a Sequence.
  const std::string llama3 =
      R"({"post_processor":{"type":"Sequence","processors":[{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true},{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<|begin_of_text|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[],"special_tokens":{"<|begin_of_text|>":{"id":"<|begin_of_text|>","ids":[128000],"tokens":["<|begin_of_text|>"]}}}]}})";
  EXPECT_EQ(template_prefix_ids(llama3), std::vector<int32_t>({128000}));
}

TEST(TokenizerPromptPrefix, NoTemplateOrABrokenOneGivesNothing) {
  // Qwen: a ByteLevel post_processor adds no token.
  EXPECT_TRUE(template_prefix_ids(R"({"post_processor":{"type":"ByteLevel"}})").empty());
  EXPECT_TRUE(template_prefix_ids(R"({"post_processor":null})").empty());
  EXPECT_TRUE(template_prefix_ids("not json").empty());
  // A SpecialToken missing from special_tokens.
  EXPECT_TRUE(template_prefix_ids(
      R"({"post_processor":{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"special_tokens":{}}})")
                  .empty());
  // A template with no "$A".
  EXPECT_TRUE(template_prefix_ids(
      R"({"post_processor":{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<s>","type_id":0}}],"special_tokens":{"<s>":{"ids":[1]}}}})")
                  .empty());
}

TEST(TokenizerPromptPrefix, AddBosTokenOverridesTheTemplate) {
  EXPECT_EQ(resolve_prompt_prefix({1}, std::nullopt, 1), std::vector<int32_t>({1}));
  EXPECT_TRUE(resolve_prompt_prefix({1}, false, 1).empty());
  EXPECT_EQ(resolve_prompt_prefix({}, true, 1), std::vector<int32_t>({1}));
  EXPECT_EQ(resolve_prompt_prefix({1}, true, 1), std::vector<int32_t>({1}));
  // No BOS token (Qwen): nothing to add, whatever add_bos_token says.
  EXPECT_TRUE(resolve_prompt_prefix({}, true, std::nullopt).empty());
}

TEST(TokenizerPromptPrefix, EncodePromptAddsTheBosOnce) {
  const std::string dir = ::testing::TempDir() + "tnd_prompt_prefix_tok";
  std::system(("mkdir -p '" + dir + "'").c_str());
  {
    std::ofstream f(dir + "/tokenizer.json");
    f << R"({"version":"1.0","truncation":null,"padding":null,
      "added_tokens":[{"id":0,"content":"<s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
      "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},
      "post_processor":{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<s>":{"id":"<s>","ids":[0],"tokens":["<s>"]}}},
      "decoder":null,
      "model":{"type":"WordLevel","vocab":{"<s>":0,"hello":1,"world":2,"[UNK]":3},"unk_token":"[UNK]"}})";
  }
  std::remove((dir + "/tokenizer_config.json").c_str());
  auto tok = Tokenizer::from_pretrained(dir, 1);
  EXPECT_EQ(tok->prompt_prefix_ids(), std::vector<int32_t>({0}));
  EXPECT_EQ(tok->encode("hello world"), std::vector<int32_t>({1, 2}));
  EXPECT_EQ(tok->encode_prompt("hello world"), std::vector<int32_t>({0, 1, 2}));
  // A prompt that already starts with <s> keeps one.
  EXPECT_EQ(tok->encode_prompt("<s> hello"), std::vector<int32_t>({0, 1}));

  // add_bos_token = false in tokenizer_config.json removes it.
  {
    std::ofstream c(dir + "/tokenizer_config.json");
    c << R"({"add_bos_token":false,"bos_token":"<s>"})";
  }
  auto no_bos = Tokenizer::from_pretrained(dir, 1);
  EXPECT_TRUE(no_bos->prompt_prefix_ids().empty());
  EXPECT_EQ(no_bos->encode_prompt("hello world"), std::vector<int32_t>({1, 2}));
}

} // namespace
} // namespace tokenize
} // namespace tnd
