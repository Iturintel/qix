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

// Full-decode of an id list to a UTF-8 string. The detokenizer calls this with
// the entire running list of pushed ids on every push (it does not assume the
// decode of a prefix is itself a prefix of the decode of the whole — many
// tokenizers renormalize whitespace/specials, which the diff logic handles).
using DecodeFn = std::function<std::string(const std::vector<int32_t>&)>;

class IncrementalDetokenizer {
 public:
  IncrementalDetokenizer(DecodeFn decode, std::vector<std::string> stop_strings);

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

  DecodeFn decode_;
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
};

// Print the process-global TND_SERVE_PROFILE detokenizer decode() stats
// (decode-call count, avg per-call us, id-list-length growth buckets) to stderr.
// No-op unless TND_SERVE_PROFILE=1. Called by ServeLoop::stop().
void print_detok_profile_on_stop();

}  // namespace server
}  // namespace tnd

#endif  // TND_SERVER_DETOKENIZER_H_
