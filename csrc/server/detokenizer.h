// Incremental detokenizer for the TND C++ OpenAI server.
//
//
// tokenizers-cpp exposes only Decode(ids) -> string (no IdToToken, no
// byte-stream API). The only way to stream text is therefore "decode the
// running prefix and diff against what we already emitted". This unit wraps
// that in a per-request object that is:
//   * UTF-8-boundary safe — it never emits the trailing bytes of an
//     incomplete multi-byte UTF-8 sequence; those bytes are withheld until a
//     later push completes the codepoint.
//   * stop-string aware — once any configured stop string appears in the
//     accumulated text, the stop string and everything after it are excluded,
//     stopped() flips true, and finish_reason() becomes "stop".
//
// GPU-free and dependency-free (only the standard library + an injected
// DecodeFn), so it is exercised by the gtest core suite without a tokenizer.

#ifndef TND_SERVER_DETOKENIZER_H_
#define TND_SERVER_DETOKENIZER_H_

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace tnd {
namespace server {

// Decode of an id list to a UTF-8 string. The detokenizer calls this with a
// bounded window of the pushed ids, ids_[prefix_offset_..end) and
// ids_[prefix_offset_..read_offset_), never the whole running list, with or
// without stop strings. The new text of a push is the window decode beyond the
// read sub-window decode, so a tokenizer that renormalizes the first token of a
// window (a stripped leading space) does so on both sides of the diff.
using DecodeFn = std::function<std::string(const std::vector<int32_t>&)>;

// One request's streaming decode (Tokenizer::new_decode_stream, the Rust
// `tokenizers_decode_stream_*` shim). `step` takes one id and appends the text
// that id completes to *out; it appends nothing while a character is still cut
// across tokens. `flush` appends what the stream still holds at the end. Each
// returns true when it appended. Empty `step` = no stream.
struct DecodeStreamFns {
  std::function<bool(int32_t, std::string*)> step;
  std::function<bool(std::string*)> flush;
};

// Makes a fresh stream per request; the argument is skip_special_tokens.
// Returns empty DecodeStreamFns when the tokenizer has no stream decode.
using DecodeStreamFactory = std::function<DecodeStreamFns(bool)>;

class IncrementalDetokenizer {
 public:
  // Window mode: re-decode a bounded window of ids each push and diff it.
  IncrementalDetokenizer(DecodeFn decode, std::vector<std::string> stop_strings);

  // Stream mode: each push hands one id to `stream.step`, which returns only
  // complete characters, so no diff and no UTF-8 repair happens here. Stop
  // strings are matched on the streamed text with the same holdback rule as
  // window mode. The window mode cuts a character split across tokens into
  // U+FFFD (step H3); this mode does not.
  IncrementalDetokenizer(DecodeStreamFns stream, std::vector<std::string> stop_strings);

  // True when built in stream mode.
  bool streaming() const { return static_cast<bool>(stream_.step); }

  // Append one token id and return the NEW text delta that is safe to emit
  // right now. Returns "" when nothing can be emitted yet — either because the
  // freshly produced suffix ends in an incomplete UTF-8 sequence, or because
  // the suffix is a partial match for a stop string (we must wait to see
  // whether it completes). Once a stop string has matched, further pushes
  // return "".
  std::string push(int32_t token_id);

  // Drain any text still withheld once the stream is over: the trailing bytes
  // of an incomplete UTF-8 sequence and any stop-string-prefix holdback that
  // never completed. The bytes are returned as-is — an incomplete sequence may
  // surface as replacement characters downstream, but it must not be silently
  // dropped. Returns "" when nothing is withheld (empty buffer, clean
  // codepoint boundary) or once a stop string has matched (the stop string
  // and everything after it stay excluded). Terminal: call only when no
  // further push() will follow. Idempotent: a second call returns "".
  std::string flush();

  // True once a stop string has matched.
  bool stopped() const { return stopped_; }

  // "stop" once a stop string matched, otherwise empty. (EOS / length finish
  // reasons are owned by the caller, not this unit.)
  const std::string& finish_reason() const { return finish_reason_; }

  // Full committed text emitted so far, with the stop string (and anything
  // after it) excluded and any incomplete trailing UTF-8 bytes withheld until
  // flush(). This is exactly the concatenation of every non-empty value
  // returned by push() and, once called, flush().
  const std::string& text() const { return committed_; }

  // Test hook: number of ids passed to DecodeFn on the most recent push() that
  // performed a decode (the bounded-window size). Used by Detok.WindowIsBounded
  // to assert the per-call decode window does not grow with sequence length.
  size_t last_window_len() const { return last_window_len_; }

  // Test hook: when on, a detokenizer with stop strings decodes and matches the
  // whole output on every push (window pinned at ids_[0]) — the pre-H1 path.
  // Tests use it as the reference the bounded window must equal. Set it before
  // the first push. Production never sets it.
  void set_full_decode_for_test(bool on) { full_decode_for_test_ = on; }

 private:
  // Length, in bytes, of the longest configured stop string (0 if none). Used
  // to bound how much of the freshly decoded suffix we must hold back to avoid
  // emitting a partial stop-string prefix.
  static size_t MaxStopLen(const std::vector<std::string>& stop);

  // Returns the number of trailing bytes of `s` that form an incomplete UTF-8
  // sequence (0 if `s` ends on a clean codepoint boundary). Those bytes must be
  // withheld from emission.
  static size_t IncompleteUtf8TailLen(const std::string& s);

  // Returns the number of LEADING UTF-8 continuation bytes (10xxxxxx) of `s` —
  // how many bytes `s` begins mid-codepoint (0 for any well-formed string). The
  // bounded-window diff (delta = emittable.substr(prefix_text.size())) can cut
  // the byte string in the interior of a multi-byte codepoint; those leading
  // continuation bytes are dropped so a delta never starts mid-codepoint and
  // never reaches the JSON encoder as invalid UTF-8.
  static size_t Utf8ContinuationHeadLen(const std::string& s);

  // Decode the bounded window ids_[lo..hi) (empty -> "", no DecodeFn call) with
  // TND_SERVE_PROFILE accounting and updates last_window_len_.
  std::string DecodeWindow(size_t lo, size_t hi);

  // Move the window start to read_offset_ and read_offset_ to the end, and
  // append `prefix_text` (the decode of the region left behind) to stop_ctx_,
  // trimmed to its last (max_stop_len_ - 1) bytes.
  void AdvanceWindow(const std::string& prefix_text);

  // Stream mode bodies of push() and flush().
  std::string PushStream(int32_t token_id);
  std::string FlushStream();
  // Stream mode: emit pending_ up to a stop match or a stop-prefix holdback.
  std::string EmitPending();

  DecodeFn decode_;
  DecodeStreamFns stream_;
  // Stream mode: text the stream returned that is not yet committed (a
  // possible stop-string prefix), and the scratch the stream appends into.
  std::string pending_;
  std::string piece_;
  size_t n_pushed_ = 0;
  std::vector<std::string> stop_;
  size_t max_stop_len_ = 0;

  std::vector<int32_t> ids_;     // every pushed id, in order
  std::string committed_;        // text already returned to the caller
  bool stopped_ = false;
  std::string finish_reason_;

  // vLLM-style bounded decode window. `read_offset_` marks the end of the ids
  // whose decode is the current committed text; `prefix_offset_` marks the
  // start of the small window that is re-decoded each push. Each time a
  // complete piece is emitted both offsets advance toward the end, so the
  // window ids_[prefix_offset_..end) stays bounded (a few tokens) regardless of
  // sequence length — making decode O(window) per token instead of O(seq_len).
  size_t prefix_offset_ = 0;
  size_t read_offset_ = 0;
  size_t last_window_len_ = 0;   // test hook: size of the most recent decode window
  // Bytes past the read sub-window's text that were emitted from the current
  // window while the rest of it was withheld; the next delta starts after them.
  size_t window_emitted_ = 0;

  // Last (max_stop_len_ - 1) bytes of the text decoded before the window start
  // ids_[prefix_offset_]. The stop matcher searches stop_ctx_ + window text, so
  // a stop string that straddles the window start is still found without
  // re-decoding the whole output. Empty when max_stop_len_ <= 1.
  std::string stop_ctx_;
  bool full_decode_for_test_ = false;  // see set_full_decode_for_test()
};

// Print the process-global TND_SERVE_PROFILE detokenizer decode() stats
// (decode-call count, avg per-call us, id-list-length growth buckets) to stderr.
// No-op unless TND_SERVE_PROFILE=1. Called by ServeLoop::stop().
void print_detok_profile_on_stop();

}  // namespace server
}  // namespace tnd

#endif  // TND_SERVER_DETOKENIZER_H_
