#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

// Forward declaration of the underlying tokenizer
namespace tokenizers {
class Tokenizer;
}

namespace tnd {
namespace tokenize {

class Tokenizer {
public:
  Tokenizer(std::unique_ptr<tokenizers::Tokenizer> inner,
            std::optional<int32_t> eos_token_id = std::nullopt,
            std::optional<int32_t> pad_token_id = std::nullopt);
  ~Tokenizer();

  // Pool size from TND_TOKENIZER_POOL (default 4; see the pool note below).
  static std::unique_ptr<Tokenizer> from_pretrained(const std::string &path);
  static std::unique_ptr<Tokenizer> from_pretrained(const std::string &path,
                                                    int pool_size);

  // Number of independent tokenizer instances.
  int pool_size() const { return static_cast<int>(slots_.size()); }

  std::vector<int32_t> encode(const std::string &text);
  std::string decode(const std::vector<int32_t> &ids,
                     bool skip_special_tokens = false) const;

  std::string decode_incremental(const std::vector<int32_t> &prev_tokens,
                                 const std::vector<int32_t> &new_tokens);

  std::optional<int32_t> eos_token_id() const { return eos_token_id_; }
  std::optional<int32_t> pad_token_id() const { return pad_token_id_; }
  std::optional<int32_t> bos_token_id() const { return bos_token_id_; }

  // Every id that ends a sequence: the union of `eos_token_id()` (resolved
  // from tokenizer_config.json's "eos_token" string, as above) and
  // generation_config.json's "eos_token_id" (scalar or list; non-negative
  // integers only -- see the filter in tokenizer.cpp). A model with more than
  // one stop id (gpt-oss: `<|return|>` 200002, `<|call|>` 200012, pad/eos
  // 199999, all three in its own generation_config.json) is otherwise seen by
  // the native server through `eos_token_id()` alone, which holds only one.
  const std::unordered_set<int32_t> &stop_token_ids() const {
    return stop_token_ids_;
  }

  const std::string &chat_template() const { return chat_template_; }

  // True for a Harmony checkpoint (gpt-oss): `<|channel|>` is one token.
  // Harmony's channel markers are special tokens, and the server's chat
  // splitter (`harmony_view`) reads them from decoded text, so a Harmony
  // chat request's detokenizer must keep special tokens
  // (ServerSamplingParams::skip_special_tokens = false).
  bool is_harmony() const { return harmony_; }
  bool add_bos_token() const { return add_bos_token_; }

  // The text of every special token: tokenizer.json "added_tokens" entries
  // with special == true, in file order. The chat handler reads it once at
  // start to learn whether a model's tool-call tags are special tokens
  // (Hermes-2-Pro: yes; Qwen3: no), and to remove other special tokens from a
  // reply it had to decode with special tokens kept.
  const std::vector<std::string> &special_token_texts() const {
    return special_token_texts_;
  }

  // True when tokenizer.json's "added_tokens" has an entry whose "content" is
  // exactly `content` (special or not). The chat renderer's selection reads it:
  // a checkpoint with no Jinja template and DeepSeek-V4's format tokens gets
  // the V4 renderer (csrc/server/chat_template.cpp:select_chat_format).
  bool has_added_token(const std::string &content) const {
    return added_token_contents_.count(content) != 0;
  }

private:
  // The underlying Rust HuggingFace tokenizer is NOT thread-safe: a single
  // object's Encode/Decode allocate/free on a shared internal state, so
  // concurrent calls race on glibc malloc metadata and abort with "corrupted
  // size vs. prev_size". Each instance therefore sits in a Slot with its own
  // mutex, and exactly one Encode/Decode runs on an instance at a time.
  //
  // THE POOL. With one instance, every HTTP worker's encode() and the serve
  // driver's per-token decode() queue on ONE lock, so a long prompt being
  // tokenized stalls the driver's fan-out and with it the whole step. With
  // N >= 2 instances, slot 0 serves decode() and decode_incremental() only
  // (the driver), and slots 1..N-1 serve encode() (any free one, else a
  // round-robin wait). N = 1 is the original single-lock behaviour exactly.
  struct Slot {
    std::unique_ptr<tokenizers::Tokenizer> inner;
    mutable std::mutex mu;
  };

  // Decode body on one slot; the caller must hold that slot's mutex.
  std::string decode_locked(const Slot &slot, const std::vector<int32_t> &ids,
                            bool skip_special_tokens) const;
  // The slot decode() uses: always slot 0.
  Slot &decode_slot() const { return *slots_.front(); }
  // Lock and return a slot for encode().
  Slot &lock_encode_slot(std::unique_lock<std::mutex> &lk);

  std::vector<std::unique_ptr<Slot>> slots_;
  std::atomic<uint32_t> next_encode_{0};
  std::optional<int32_t> eos_token_id_;
  std::optional<int32_t> pad_token_id_;
  std::optional<int32_t> bos_token_id_;
  std::unordered_set<int32_t> stop_token_ids_;
  std::string chat_template_;
  bool add_bos_token_ = true;
  bool harmony_ = false;
  // Special-token ids parsed from tokenizer.json "added_tokens"
  // (special==true). The vendored tokenizers-cpp Decode() has no
  // skip_special_tokens flag, so we filter these ids out ourselves when
  // skip_special_tokens is requested.
  std::unordered_set<int32_t> special_token_ids_;
  std::vector<std::string> special_token_texts_;
  // Every "added_tokens" entry's "content" (special or not).
  std::unordered_set<std::string> added_token_contents_;
};

std::string sanitize_tokenizer_blob(const std::string &blob);

} // namespace tokenize
} // namespace tnd
