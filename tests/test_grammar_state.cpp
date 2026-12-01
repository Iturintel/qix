#include <gtest/gtest.h>
#include "csrc/sampling/grammar_state.h"
#include <xgrammar/xgrammar.h>
#include <vector>
#include <string>

namespace tnd {
namespace {

TEST(GrammarStateTest, BasicRegex) {
    // 1. Create a dummy vocabulary
    // 0: "a", 1: "b", 2: "c", 3: "<stop>"
    std::vector<std::string> vocab = {"a", "b", "c", "<stop>"};
    xgrammar::TokenizerInfo tokenizer_info(vocab, xgrammar::VocabType::RAW, vocab.size(), std::vector<int32_t>{3});
    
    // 2. Create GrammarCompiler
    xgrammar::GrammarCompiler compiler(tokenizer_info);
    
    // 3. Compile a regex: "a*b"
    auto compiled_grammar = compiler.CompileRegex("a*b");
    
    // 4. Instantiate GrammarState
    GrammarState state(compiled_grammar);
    
    // 5. Check initial bitmask
    std::vector<uint32_t> mask(xgrammar::GetBitmaskSize(vocab.size()), 0);
    bool active = state.fill_next_token_bitmask(mask.data(), vocab.size());
    EXPECT_TRUE(active);
    
    // bit 0 ('a'): 1, bit 1 ('b'): 1, bit 2 ('c'): 0, bit 3 ('<stop>'): 0
    // Binary: 0011 -> 0x3
    EXPECT_EQ(mask[0] & 0xF, 0x3);
    
    // 6. Advance with 'a' (0)
    EXPECT_TRUE(state.advance(0));
    
    // 7. Advance with 'b' (1)
    EXPECT_TRUE(state.advance(1));
    
    // 8. Now it should be completed, only stop token (3) allowed.
    state.fill_next_token_bitmask(mask.data(), vocab.size());
    // bit 3 is the 4th bit: 1000 -> 0x8
    EXPECT_EQ(mask[0] & 0xF, 0x8);
    EXPECT_TRUE(state.is_completed());
}

TEST(GrammarStateTest, Fork) {
    std::vector<std::string> vocab = {"a", "b", "c", "<stop>"};
    xgrammar::TokenizerInfo tokenizer_info(vocab, xgrammar::VocabType::RAW, vocab.size(), std::vector<int32_t>{3});
    xgrammar::GrammarCompiler compiler(tokenizer_info);
    auto compiled_grammar = compiler.CompileRegex("a+");
    
    GrammarState state(compiled_grammar);
    state.advance(0); // "a"
    
    auto forked = state.fork();
    
    std::vector<uint32_t> mask(xgrammar::GetBitmaskSize(vocab.size()), 0);
    forked->fill_next_token_bitmask(mask.data(), vocab.size());
    
    // Both "a" (0) and "<stop>" (3) should be allowed for "a+" after one "a".
    // bit 0 and bit 3: 1001 -> 0x9
    EXPECT_EQ(mask[0] & 0xF, 0x9);
}

// Once the stop token is accepted the grammar has ended. A request can
// still run (ignore_eos, min_tokens), and XGrammar's FillNextTokenBitmask raises
// in that state. The driver thread calls both functions, so neither may throw:
// the mask is all ones and further tokens are ignored (vLLM does the same).
TEST(GrammarStateTest, AfterTheStopTokenTheMaskIsAllOnes) {
    std::vector<std::string> vocab = {"a", "b", "c", "<stop>"};
    xgrammar::TokenizerInfo tokenizer_info(vocab, xgrammar::VocabType::RAW, vocab.size(), std::vector<int32_t>{3});
    xgrammar::GrammarCompiler compiler(tokenizer_info);
    GrammarState state(compiler.CompileRegex("ab"));
    EXPECT_TRUE(state.advance(0));
    EXPECT_TRUE(state.advance(1));
    EXPECT_TRUE(state.advance(3));  // the stop token
    ASSERT_TRUE(state.is_terminated());

    std::vector<uint32_t> mask(xgrammar::GetBitmaskSize(vocab.size()), 0);
    bool active = true;
    EXPECT_NO_THROW(active = state.fill_next_token_bitmask(mask.data(), vocab.size()));
    EXPECT_FALSE(active);
    EXPECT_EQ(mask[0], 0xFFFFFFFFu);
    bool ok = false;
    EXPECT_NO_THROW(ok = state.advance(2));
    EXPECT_TRUE(ok);
}

} // namespace
} // namespace tnd
