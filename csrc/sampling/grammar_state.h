#ifndef TND_INFERENCE_SAMPLING_GRAMMAR_STATE_H_
#define TND_INFERENCE_SAMPLING_GRAMMAR_STATE_H_

#include <xgrammar/xgrammar.h>
#include <memory>
#include <string>
#include <vector>
#include <optional>

namespace tnd {

/**
 * @brief Manages the per-request state for grammar-constrained decoding using XGrammar.
 * 
 * This class wraps xgrammar::GrammarMatcher and provides a clean interface for
 * advancing the FSM and extracting token bitmasks.
 */
class GrammarState {
public:
    /**
     * @brief Construct a new GrammarState from a compiled grammar.
     * 
     * @param compiled_grammar The pre-compiled grammar and tokenizer info from XGrammar.
     */
    explicit GrammarState(const xgrammar::CompiledGrammar& compiled_grammar);

    /**
     * @brief Advance the FSM state by accepting a generated token.
     * 
     * @param token_id The ID of the token to accept.
     * @return true if the token was valid and accepted, false otherwise.
     */
    bool advance(int32_t token_id);

    /**
     * @brief Fill a contiguous bitmask with allowed/disallowed tokens for the next step.
     * 
     * @param mask_ptr Pointer to the output bitmask (allocated by BatchAssembler).
     * @param vocab_size The total vocabulary size (must match XGrammar's expectations).
     * @return true if a constraint is active (not all tokens allowed), false otherwise.
     */
    bool fill_next_token_bitmask(uint32_t* mask_ptr, int vocab_size);

    /**
     * @brief Check if the grammar's root rule has been fully matched.
     */
    bool is_completed() const;

    /**
     * @brief Check if the matcher has accepted a stop token and terminated.
     */
    bool is_terminated() const;

    /**
     * @brief Create a GrammarState from serialized JSON components.
     * 
     * @param compiled_grammar_json Serialized CompiledGrammar.
     * @param tokenizer_info_json Serialized TokenizerInfo.
     * @return std::shared_ptr<GrammarState> New instance.
     */
    static std::shared_ptr<GrammarState> from_serialized(
        const std::string& compiled_grammar_json,
        const std::string& tokenizer_info_json);

    /**
     * @brief Create a deep copy of this GrammarState (for speculative decoding or forking).
     */
    std::unique_ptr<GrammarState> fork() const;

private:
    /**
     * @brief Private constructor for forking.
     */
    explicit GrammarState(const xgrammar::GrammarMatcher& matcher);

    xgrammar::GrammarMatcher matcher_;
};

} // namespace tnd

#endif // TND_INFERENCE_SAMPLING_GRAMMAR_STATE_H_
