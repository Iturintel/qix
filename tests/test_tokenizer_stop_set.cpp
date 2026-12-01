// Gate for plan G1c: "csrc/tokenize/tokenizer.h:41 holds one stop
// id. It becomes a set." Self-skips when the fixture directory (tests/
// fixtures/tokenizer/) is absent, same contract as test_tokenizer_cpp.cpp.

#include <gtest/gtest.h>

#include <fstream>
#include <string>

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

TEST(TokenizerStopSet, UnionsGenerationConfigEosIdsRejectingNonIntegers) {
  if (!tokenizer_fixture_available()) {
    GTEST_SKIP() << "no tokenizer fixture at " << TND_TEST_TOKENIZER_DIR;
  }
  // tests/fixtures/tokenizer/generation_config.json: [7, 11, 11, -3, 2.5,
  // "x", true]. The filter mirrors python/tnd/generation_config.py's
  // _coerce_eos_ids: non-negative integers only, deduplicated by the set.
  auto tok = Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR);
  const auto &ids = tok->stop_token_ids();

  EXPECT_NE(ids.find(7), ids.end());
  EXPECT_NE(ids.find(11), ids.end());
  EXPECT_EQ(ids.find(-3), ids.end());  // negative: not an id
  EXPECT_EQ(ids.find(2), ids.end());   // 2.5 is not an integer
  EXPECT_EQ(ids.find(1), ids.end());   // true must not become id 1
  EXPECT_EQ(ids.find(0), ids.end());   // and must not silently become id 0
}

TEST(TokenizerStopSet, MissingGenerationConfigLeavesWhateverTokenizerConfigGave) {
  if (!tokenizer_fixture_available()) {
    GTEST_SKIP() << "no tokenizer fixture at " << TND_TEST_TOKENIZER_DIR;
  }
  // No tokenizer_config.json in this fixture either (checked: the directory
  // holds only tokenizer.json and generation_config.json), so eos_token_id()
  // stays nullopt and the only ids in the set are generation_config.json's.
  auto tok = Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR);
  EXPECT_FALSE(tok->eos_token_id().has_value());
  EXPECT_EQ(tok->stop_token_ids().size(), 2u);  // {7, 11}
}

}  // namespace
}  // namespace tokenize
}  // namespace tnd
