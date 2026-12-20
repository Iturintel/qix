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

class Tokenizer;

// One request's streaming-decode state (the Rust `TndDecodeStream`, see
// patch_tokenizers.py). Owned by one request; freed with it.
class DecodeStream {
public:
  ~DecodeStream();
  DecodeStream(const DecodeStream &) = delete;
  DecodeStream &operator=(const DecodeStream &) = delete;

private:
  friend class Tokenizer;
  DecodeStream(void *state, bool skip_special_tokens)
      : state_(state), skip_special_tokens_(skip_special_tokens) {}
  void *state_;
  bool skip_special_tokens_;
};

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

  // Encode a text prompt the way Hugging Face's tokenizer(text) does: the
  // model's leading special tokens (prompt_prefix_ids(), the BOS of Llama,
  // Mistral and TinyLlama) come first, then encode(text). A text that already
  // starts with those ids keeps one copy. /v1/completions calls this; chat
  // does not, because a chat template writes its own BOS into the text.
  std::vector<int32_t> encode_prompt(const std::string &text);

  // The ids encode_prompt() puts in front of a prompt. Empty for a model whose
  // tokenizer adds none (Qwen). Set at load, see from_pretrained().
  const std::vector<int32_t> &prompt_prefix_ids() const {
    return prompt_prefix_ids_;
  }
  std::string decode(const std::vector<int32_t> &ids,
                     bool skip_special_tokens = false) const;

  // Streaming decode, one id at a time (the Rust shim's
  // tokenizers_decode_stream_*). new_decode_stream() returns nullptr when the
  // build has no stream decode (tokenizers-cpp not patched by
  // patch_tokenizers.py --with-decode-stream) or the stream handle failed to
  // load; the caller then keeps the window decode.
  //
  // decode_stream_step() feeds one id and appends the text it completes to
  // *out; it appends nothing while a character is still cut across tokens.
  // A special id is dropped when the stream skips special tokens, as decode()
  // drops it. decode_stream_flush() appends what the stream still holds and
  // empties it. Each returns true when it appended. A stream is used by one
  // thread at a time; different streams may step concurrently: they share one
  // tokenizer handle that the step only reads.
  bool supports_decode_stream() const { return stream_handle_ != nullptr; }
  std::unique_ptr<DecodeStream> new_decode_stream(bool skip_special_tokens) const;
  bool decode_stream_step(DecodeStream &s, int32_t id, std::string *out) const;
  bool decode_stream_flush(DecodeStream &s, std::string *out) const;
  // Over freed streams (patch_tokenizers.py, TndDecodeStream): decodes that
  // did not extend the previous window text (upstream's InvalidPrefix);
  // windows emitted with a cut character because it stayed cut past the
  // stream's cap; the longest wait of any emit, in ids.
  static uint64_t decode_stream_invalid_prefix_total();
  static uint64_t decode_stream_forced_total();
  static uint64_t decode_stream_max_pending();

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
  // A separate tokenizer instance (the Rust TokenizerHandle) for streaming
  // decode. The stream step only reads it, so it needs no slot lock, and the
  // driver never waits behind decode() or encode(). nullptr = no stream.
  void *stream_handle_ = nullptr;
  std::atomic<uint32_t> next_encode_{0};
  std::optional<int32_t> eos_token_id_;
  std::optional<int32_t> pad_token_id_;
  std::optional<int32_t> bos_token_id_;
  std::unordered_set<int32_t> stop_token_ids_;
  std::string chat_template_;
  bool add_bos_token_ = true;
  std::vector<int32_t> prompt_prefix_ids_;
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

// The special-token ids tokenizer.json's post_processor puts in front of a
// single sequence: the SpecialToken items of a TemplateProcessing "single"
// template that come before the "$A" sequence, found at the top level or inside
// a "Sequence" post_processor. Empty when there is no TemplateProcessing or the
// blob does not parse. Tokens after "$A" are not returned.
std::vector<int32_t> template_prefix_ids(const std::string &tokenizer_json);

// The prefix encode_prompt() uses, from the template's prefix and
// tokenizer_config.json. add_bos_token = false removes the BOS id from the
// prefix; add_bos_token = true adds it when the template has no prefix, as
// transformers' Llama tokenizer does. Unset leaves the template's prefix.
std::vector<int32_t> resolve_prompt_prefix(std::vector<int32_t> template_prefix,
                                           std::optional<bool> add_bos_token,
                                           std::optional<int32_t> bos_token_id);

} // namespace tokenize
} // namespace tnd
