#include "csrc/sampling/grammar_state.h"
#include <cstring>
#include <stdexcept>
#include <variant>

namespace tnd {

GrammarState::GrammarState(const xgrammar::CompiledGrammar& compiled_grammar)
    : matcher_(compiled_grammar) {}

GrammarState::GrammarState(const xgrammar::GrammarMatcher& matcher)
    : matcher_(matcher) {}

bool GrammarState::advance(int32_t token_id) {
    // After the stop token the grammar has ended. A request can still produce
    // tokens (ignore_eos, min_tokens); they are ignored, as vLLM ignores them
    // (backend_xgrammar.py accept_tokens: "Tokens after termination are ignored").
    if (matcher_.IsTerminated()) return true;
    return matcher_.AcceptToken(token_id);
}

bool GrammarState::fill_next_token_bitmask(uint32_t* mask_ptr, int vocab_size) {
    // XGrammar's FillNextTokenBitmask raises once the stop token is accepted.
    // This runs on the driver thread, so an ended grammar allows every token
    // instead (vLLM applies no mask to a terminated grammar).
    if (matcher_.IsTerminated()) {
        std::memset(mask_ptr, 0xFF,
                    static_cast<size_t>(xgrammar::GetBitmaskSize(vocab_size)) * sizeof(uint32_t));
        return false;
    }
    // Wrap the raw pointer in a DLTensor for XGrammar
    DLTensor mask_tensor;
    mask_tensor.data = mask_ptr;
    mask_tensor.device = {kDLCPU, 0};
    mask_tensor.ndim = 1;
    mask_tensor.dtype = xgrammar::GetBitmaskDLType();
    
    // XGrammar expects bitmask size to be (vocab_size + 31) / 32
    int64_t shape = xgrammar::GetBitmaskSize(vocab_size);
    mask_tensor.shape = &shape;
    mask_tensor.strides = nullptr;
    mask_tensor.byte_offset = 0;

    const bool need_apply = matcher_.FillNextTokenBitmask(&mask_tensor);
    // The row is whole 32-bit words, so its last word can hold bits past
    // vocab_size. XGrammar leaves them set on its "few tokens rejected" path
    // (it sets the whole buffer, then clears rejected ids below vocab_size).
    // A model whose logits are wider than its tokenizer has a logit column for
    // each such bit and no token: clear them so no such column is sampled.
    // One AND per grammar row; rows without a grammar never come here.
    const int tail = vocab_size % 32;
    if (tail != 0) {
        const uint32_t keep = (uint32_t{1} << tail) - 1u;
        uint32_t& last = mask_ptr[shape - 1];
        if ((last & ~keep) != 0) {
            last &= keep;
            return true;  // the row now rejects something: it must be applied
        }
    }
    return need_apply;
}

bool GrammarState::is_completed() const {
    return matcher_.IsCompleted();
}

bool GrammarState::is_terminated() const {
    return matcher_.IsTerminated();
}

std::shared_ptr<GrammarState> GrammarState::from_serialized(
    const std::string& compiled_grammar_json,
    const std::string& tokenizer_info_json) {
    
    auto ti_res = xgrammar::TokenizerInfo::DeserializeJSON(tokenizer_info_json);
    if (auto* err_ptr = std::get_if<xgrammar::SerializationError>(&ti_res)) {
        std::string msg = std::visit([](auto&& e) { return std::string(e.what()); }, *err_ptr);
        throw std::runtime_error("Failed to deserialize TokenizerInfo: " + msg);
    }
    auto tokenizer_info = std::get<xgrammar::TokenizerInfo>(ti_res);

    auto cg_res = xgrammar::CompiledGrammar::DeserializeJSON(compiled_grammar_json, tokenizer_info);
    if (auto* err_ptr = std::get_if<xgrammar::SerializationError>(&cg_res)) {
        std::string msg = std::visit([](auto&& e) { return std::string(e.what()); }, *err_ptr);
        throw std::runtime_error("Failed to deserialize CompiledGrammar: " + msg);
    }
    auto compiled_grammar = std::get<xgrammar::CompiledGrammar>(cg_res);

    return std::make_shared<GrammarState>(compiled_grammar);
}

std::unique_ptr<GrammarState> GrammarState::fork() const {
    // GrammarMatcher::Fork() returns a new GrammarMatcher
    return std::unique_ptr<GrammarState>(new GrammarState(matcher_.Fork()));
}

} // namespace tnd
