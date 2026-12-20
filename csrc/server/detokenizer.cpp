#include "csrc/server/detokenizer.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>

namespace tnd {
namespace server {

// ---------------------------------------------------------------------------
// TND_SERVE_PROFILE detokenizer decode() profiler.
//
// Env-gated (TND_SERVE_PROFILE=1). Counts DecodeFn invocations, accumulates
// their wall ns, and tracks the running id-list length so the per-call cost can
// be correlated with sequence length (the full-prefix re-decode is O(seq_len)).
// Process-global (summed across every per-request detokenizer); printed every
// kPrintEvery calls and once via print_detok_profile_on_stop(). Zero cost when
// the env is unset: one thread-local bool read per push().
// ---------------------------------------------------------------------------
namespace {

struct DetokProfiler {
  bool enabled = false;
  uint64_t calls = 0;
  uint64_t ns = 0;
  uint64_t sum_len = 0;     // running sum of id-list lengths at decode time
  uint64_t max_len = 0;
  // Per-length-bucket accumulation so growth with seq len is visible. Buckets
  // chosen around the bench's out=200: <=50, <=100, <=150, <=200, >200.
  static constexpr int kB = 5;
  uint64_t b_calls[kB] = {0, 0, 0, 0, 0};
  uint64_t b_ns[kB] = {0, 0, 0, 0, 0};
  static constexpr uint64_t kPrintEvery = 5000;

  DetokProfiler() {
    const char* e = std::getenv("TND_SERVE_PROFILE");
    enabled = (e != nullptr && e[0] == '1');
  }

  static int bucket(uint64_t len) {
    if (len <= 50) return 0;
    if (len <= 100) return 1;
    if (len <= 150) return 2;
    if (len <= 200) return 3;
    return 4;
  }

  void print() const {
    if (calls == 0) return;
    const double per_call_us =
        (ns / static_cast<double>(calls)) / 1000.0;
    const double avg_len = sum_len / static_cast<double>(calls);
    std::fprintf(stderr,
                 "[TND_SERVE_PROFILE detok] decode_calls=%llu  "
                 "avg_per_call=%.2fus  avg_idlen=%.1f  max_idlen=%llu\n",
                 static_cast<unsigned long long>(calls), per_call_us, avg_len,
                 static_cast<unsigned long long>(max_len));
    static const char* names[kB] = {"<=50", "<=100", "<=150", "<=200", ">200"};
    for (int i = 0; i < kB; ++i) {
      if (b_calls[i] == 0) continue;
      std::fprintf(stderr,
                   "[TND_SERVE_PROFILE detok]   idlen %-5s: calls=%llu  "
                   "per_call=%.2fus\n",
                   names[i], static_cast<unsigned long long>(b_calls[i]),
                   (b_ns[i] / static_cast<double>(b_calls[i])) / 1000.0);
    }
    std::fflush(stderr);
  }
};

DetokProfiler& detok_profiler() {
  static DetokProfiler p;
  return p;
}

using clk = std::chrono::steady_clock;
inline uint64_t now_ns() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          clk::now().time_since_epoch())
          .count());
}

}  // namespace

void print_detok_profile_on_stop() {
  if (detok_profiler().enabled) detok_profiler().print();
}

IncrementalDetokenizer::IncrementalDetokenizer(DecodeFn decode,
                                               std::vector<std::string> stop_strings)
    : decode_(std::move(decode)),
      stop_(std::move(stop_strings)),
      max_stop_len_(MaxStopLen(stop_)) {}

IncrementalDetokenizer::IncrementalDetokenizer(DecodeStreamFns stream,
                                               std::vector<std::string> stop_strings)
    : stream_(std::move(stream)),
      stop_(std::move(stop_strings)),
      max_stop_len_(MaxStopLen(stop_)) {}

size_t IncrementalDetokenizer::MaxStopLen(const std::vector<std::string>& stop) {
  size_t m = 0;
  for (const auto& s : stop) m = std::max(m, s.size());
  return m;
}

size_t IncrementalDetokenizer::Utf8ContinuationHeadLen(const std::string& s) {
  // Returns the number of LEADING continuation bytes (10xxxxxx) at the start of
  // `s` — i.e. how many bytes `s` begins mid-codepoint. A well-formed UTF-8
  // string starts with a lead byte (0xxxxxxx / 11xxxxxx), so this is 0 for any
  // valid string. It is non-zero only when a byte-slice landed in the interior
  // of a multi-byte codepoint, which is exactly the alignment hazard at the
  // bounded-window diff boundary (delta = emittable.substr(prefix_text.size())).
  size_t i = 0;
  const size_t n = s.size();
  while (i < n && (static_cast<unsigned char>(s[i]) & 0xC0) == 0x80) ++i;
  return i;
}

size_t IncrementalDetokenizer::IncompleteUtf8TailLen(const std::string& s) {
  // Walk backwards over trailing continuation bytes (10xxxxxx) to find the
  // last lead byte, then check whether the sequence it starts is complete.
  const size_t n = s.size();
  size_t cont = 0;
  size_t i = n;
  while (i > 0) {
    unsigned char b = static_cast<unsigned char>(s[i - 1]);
    if ((b & 0xC0) == 0x80) {  // continuation byte 10xxxxxx
      ++cont;
      --i;
      if (cont > 3) break;  // malformed run of continuations; give up scanning
      continue;
    }
    // i-1 is a lead (or single) byte; determine its expected total length.
    size_t need;
    if ((b & 0x80) == 0x00) {
      need = 1;  // 0xxxxxxx
    } else if ((b & 0xE0) == 0xC0) {
      need = 2;  // 110xxxxx
    } else if ((b & 0xF0) == 0xE0) {
      need = 3;  // 1110xxxx
    } else if ((b & 0xF8) == 0xF0) {
      need = 4;  // 11110xxx
    } else {
      // Stray continuation/invalid lead at the boundary — not an incomplete
      // sequence we can complete; treat as nothing withheld.
      return 0;
    }
    const size_t have = cont + 1;  // this lead byte plus trailing continuations
    if (have >= need) return 0;        // sequence is complete
    return have;                       // withhold the incomplete trailing bytes
  }
  // String is all continuation bytes (or empty) — withhold them all.
  return cont;
}

// Decode the bounded window ids_[lo..hi) with TND_SERVE_PROFILE accounting.
// Returns "" without invoking DecodeFn when the window is empty (lo == hi), so
// callers never hand an empty id list to a tokenizer that assumes non-empty.
std::string IncrementalDetokenizer::DecodeWindow(size_t lo, size_t hi) {
  if (lo >= hi) {
    last_window_len_ = 0;
    return std::string();
  }
  std::vector<int32_t> window(ids_.begin() + lo, ids_.begin() + hi);
  last_window_len_ = window.size();

  DetokProfiler& dp = detok_profiler();
  if (dp.enabled) {
    // The M2 metric is "does per-call decode cost grow with the sequence
    // position?". With the bounded window the window size stays tiny, so bucket
    // the timing by the running sequence length (ids_.size()) — that is the axis
    // along which M1 grew 9->46us. A flat curve across 50/100/150/200 confirms
    // the windowed re-decode made per-call cost independent of seq position.
    const uint64_t seq_pos = ids_.size();
    const uint64_t t0 = now_ns();
    std::string out = decode_(window);
    const uint64_t dt = now_ns() - t0;
    ++dp.calls;
    dp.ns += dt;
    dp.sum_len += seq_pos;
    if (seq_pos > dp.max_len) dp.max_len = seq_pos;
    const int b = DetokProfiler::bucket(seq_pos);
    ++dp.b_calls[b];
    dp.b_ns[b] += dt;
    if (dp.calls % DetokProfiler::kPrintEvery == 0) dp.print();
    return out;
  }
  return decode_(window);
}

std::string IncrementalDetokenizer::push(int32_t token_id) {
  if (stopped_) return std::string();
  if (streaming()) return PushStream(token_id);

  ids_.push_back(token_id);

  // vLLM-style bounded window. Re-decode only ids_[prefix_offset_..end) plus
  // its already-read sub-window ids_[prefix_offset_..read_offset_) instead of
  // the whole running list. `prefix_text` is the decode of the read sub-window;
  // `new_text` is the decode of the full window; the new content this step is
  // the portion of new_text beyond prefix_text. Both windows are bounded by the
  // few tokens since the last emit, so decode cost is independent of sequence
  // length — O(window) per token instead of O(seq_len).
  //
  // Stop strings use the same bounded window. A stop string can straddle the
  // window start ids_[prefix_offset_], so the matcher also sees `stop_ctx_`:
  // the last (max_stop_len_ - 1) bytes of the text decoded before the window.
  // Any occurrence that ends inside the window starts at most that many bytes
  // before it, and an occurrence wholly before the window was already found on
  // an earlier push. So the per-token cost is O(window + max_stop_len_), not
  // O(output length). (H1.)
  const bool windowed = stop_.empty() || !full_decode_for_test_;
  const size_t window_lo = windowed ? prefix_offset_ : 0;
  const std::string prefix_text =
      (read_offset_ > window_lo) ? DecodeWindow(window_lo, read_offset_)
                                 : std::string();
  const std::string new_text = DecodeWindow(window_lo, ids_.size());
  // Bytes of new_text already committed: the read sub-window's text plus what
  // earlier pushes emitted from this window while part of it was withheld.
  const size_t base = prefix_text.size() + window_emitted_;

  // Withhold an incomplete trailing UTF-8 sequence so we never emit a partial
  // codepoint. The withheld bytes stay in the window and are flushed once a
  // later push completes (or extends) them — offsets do not advance, so the
  // window grows until a complete piece emerges.
  const size_t utf8_withhold = IncompleteUtf8TailLen(new_text);
  const std::string safe_new =
      new_text.substr(0, new_text.size() - utf8_withhold);

  // ---- Stop-string detection ----------------------------------------------
  // new_text spans the window; bytes before prefix_text.size() are already
  // committed for this window, so committed text grows from prefix_text.size().
  if (!stop_.empty()) {
    // Search stop_ctx_ + new_text; `ctx` is empty in the full-decode test mode.
    const std::string& ctx = windowed ? stop_ctx_ : std::string();
    const std::string hay = ctx + new_text;
    size_t best = std::string::npos;
    for (const auto& s : stop_) {
      if (s.empty()) continue;
      size_t pos = hay.find(s);
      if (pos != std::string::npos && pos < best) best = pos;
    }
    if (best != std::string::npos) {
      // Truncate at the first stop occurrence; stop string + everything after
      // it is excluded. Emit only the pre-stop portion that is new this step.
      // A match that starts inside ctx starts before the committed text ends,
      // so it emits nothing.
      std::string delta;
      if (best >= ctx.size() && best - ctx.size() > base) {
        const std::string pre = new_text.substr(0, best - ctx.size());
        delta = pre.substr(base);
        // The cut at prefix_text.size() may land in the interior of a multi-byte
        // codepoint when the bounded prefix-window decode and the full-window
        // decode disagree on byte alignment (Qwen byte-fallback / U+FFFD
        // substitution). Those leading continuation bytes are a stale fragment
        // of a codepoint already accounted for by prefix_text — drop them so the
        // delta begins on a codepoint boundary and never starts mid-codepoint.
        delta.erase(0, Utf8ContinuationHeadLen(delta));
      }
      committed_ += delta;
      stopped_ = true;
      finish_reason_ = "stop";
      return delta;
    }
  }

  // Withhold a trailing fragment that could be the start of a stop string, so
  // we never emit text that a future token might retroactively place inside a
  // stop string. Hold back up to (max_stop_len_ - 1) trailing bytes of the safe
  // text when they form a prefix of some stop string. Leaving the offsets
  // unchanged (no advance below) keeps these bytes in the window for next push.
  std::string emittable = safe_new;
  if (max_stop_len_ > 1 && emittable.size() > base) {
    size_t maxhold = std::min(max_stop_len_ - 1, emittable.size() - base);
    for (size_t h = maxhold; h >= 1; --h) {
      std::string tail = emittable.substr(emittable.size() - h, h);
      bool is_prefix = false;
      for (const auto& s : stop_) {
        if (s.empty()) continue;
        if (s.size() > tail.size() && s.compare(0, tail.size(), tail) == 0) {
          is_prefix = true;
          break;
        }
      }
      if (is_prefix) {
        emittable.resize(emittable.size() - h);
        break;
      }
      if (h == 1) break;  // avoid size_t underflow
    }
  }

  // Emit only if the safe, stop-clean text extends past what `prefix_text`
  // already accounts for. Otherwise withhold and leave offsets unchanged so the
  // window grows on the next push until a complete piece emerges.
  if (emittable.size() <= base) return std::string();

  std::string delta = emittable.substr(base);
  // Guard the HEAD of the delta. prefix_text.size() is a byte offset into the
  // full-window decode; it can land inside a multi-byte codepoint when the
  // shorter prefix-window decode rendered a partial byte-fallback sequence at a
  // different byte length than the full-window decode (the U+FFFD-substitution
  // misalignment that surfaced as nlohmann type_error.316 "continuation byte at
  // index 0"). Drop the stale leading continuation bytes so the emitted delta
  // always begins on a UTF-8 codepoint boundary — without this the partial bytes
  // reach the JSON encoder and abort the server. This never drops a *valid*
  // multi-byte char: a complete codepoint always begins with a lead byte, so a
  // continuation byte at offset 0 is by definition an interior fragment whose
  // lead byte is already in prefix_text.
  delta.erase(0, Utf8ContinuationHeadLen(delta));
  if (delta.empty()) return std::string();
  committed_ += delta;

  // Part of the window's text is still withheld (a stop-string prefix or an
  // incomplete UTF-8 tail): keep the window where it is and remember how much
  // of it is committed. Advancing here marked the withheld bytes as read, and
  // they were never emitted: ids "S","S" with stop "STOP" streamed "S"
  // (step H4).
  if (emittable.size() < new_text.size()) {
    window_emitted_ = emittable.size() - prefix_text.size();
    return delta;
  }

  // A complete piece emerged: advance the window. The just-read region becomes
  // the new prefix region and the window starts fresh from there, keeping the
  // re-decoded window bounded by the tokens since this emit.
  AdvanceWindow(prefix_text);
  read_offset_ = ids_.size();
  return delta;
}

std::string IncrementalDetokenizer::flush() {
  // A matched stop string excludes itself and everything after it — there is
  // nothing legitimate left to drain.
  if (stopped_) return std::string();
  if (streaming()) return FlushStream();
  if (ids_.empty()) return std::string();

  // Re-decode the same window push() would use and take everything past the
  // already-committed prefix: the incomplete trailing UTF-8 bytes and any
  // stop-string-prefix holdback are both part of that tail. Unlike push() we
  // do NOT withhold the incomplete tail — the stream is over, so the bytes
  // are emitted as-is rather than silently dropped.
  const bool windowed = stop_.empty() || !full_decode_for_test_;
  const size_t window_lo = windowed ? prefix_offset_ : 0;
  const std::string prefix_text =
      (read_offset_ > window_lo) ? DecodeWindow(window_lo, read_offset_)
                                 : std::string();
  const std::string new_text = DecodeWindow(window_lo, ids_.size());
  const size_t base = prefix_text.size() + window_emitted_;
  if (new_text.size() <= base) return std::string();

  std::string tail = new_text.substr(base);
  // Same head guard as push(): the cut at prefix_text.size() can land inside
  // a multi-byte codepoint when the prefix-window and full-window decodes
  // disagree on byte alignment; drop the stale leading continuation bytes.
  tail.erase(0, Utf8ContinuationHeadLen(tail));
  if (tail.empty()) return std::string();
  committed_ += tail;

  // Advance the window so a second flush() finds nothing to drain.
  AdvanceWindow(prefix_text);
  return tail;
}

// ---------------------------------------------------------------------------
// Stream mode. The stream returns whole characters only, so its text is final.
// It goes into pending_, and pending_ is committed up to the first stop match,
// or up to a trailing fragment that could still grow into a stop string.
// stop_ctx_ keeps the last (max_stop_len_ - 1) committed bytes, and the
// matcher searches stop_ctx_ + pending_, the same rule as window mode.
// ---------------------------------------------------------------------------
std::string IncrementalDetokenizer::PushStream(int32_t token_id) {
  ++n_pushed_;
  piece_.clear();
  bool got;
  DetokProfiler& dp = detok_profiler();
  if (dp.enabled) {
    const uint64_t t0 = now_ns();
    got = stream_.step(token_id, &piece_);
    const uint64_t dt = now_ns() - t0;
    ++dp.calls;
    dp.ns += dt;
    dp.sum_len += n_pushed_;
    if (n_pushed_ > dp.max_len) dp.max_len = n_pushed_;
    const int b = DetokProfiler::bucket(n_pushed_);
    ++dp.b_calls[b];
    dp.b_ns[b] += dt;
    if (dp.calls % DetokProfiler::kPrintEvery == 0) dp.print();
  } else {
    got = stream_.step(token_id, &piece_);
  }
  if (!got || piece_.empty()) return std::string();
  pending_ += piece_;
  return EmitPending();
}

std::string IncrementalDetokenizer::EmitPending() {
  if (pending_.empty()) return std::string();
  if (!stop_.empty()) {
    const std::string hay = stop_ctx_ + pending_;
    size_t best = std::string::npos;
    for (const auto& s : stop_) {
      if (s.empty()) continue;
      const size_t pos = hay.find(s);
      if (pos != std::string::npos && pos < best) best = pos;
    }
    if (best != std::string::npos) {
      // The stop string and everything after it are excluded.
      std::string delta;
      if (best > stop_ctx_.size()) delta = pending_.substr(0, best - stop_ctx_.size());
      committed_ += delta;
      pending_.clear();
      stopped_ = true;
      finish_reason_ = "stop";
      return delta;
    }
  }
  // Hold back the longest tail (at most max_stop_len_ - 1 bytes) that is a
  // proper prefix of some stop string: the next piece may complete it. A stop
  // string is valid UTF-8, so the cut lands on a character boundary.
  size_t hold = 0;
  if (max_stop_len_ > 1) {
    const size_t maxhold = std::min(max_stop_len_ - 1, pending_.size());
    for (size_t h = maxhold; h >= 1 && hold == 0; --h) {
      const char* tail = pending_.data() + (pending_.size() - h);
      for (const auto& s : stop_) {
        if (s.size() > h && s.compare(0, h, tail, h) == 0) {
          hold = h;
          break;
        }
      }
    }
  }
  if (hold == pending_.size()) return std::string();
  std::string delta = pending_.substr(0, pending_.size() - hold);
  pending_.erase(0, delta.size());
  committed_ += delta;
  if (max_stop_len_ > 1) {
    const size_t keep = max_stop_len_ - 1;
    stop_ctx_ += delta;
    if (stop_ctx_.size() > keep) stop_ctx_.erase(0, stop_ctx_.size() - keep);
  }
  return delta;
}

std::string IncrementalDetokenizer::FlushStream() {
  // The stream is over: the stop-prefix holdback and the stream's own tail (a
  // character the last token left incomplete, rendered as U+FFFD exactly as a
  // full decode renders it) are emitted as they are, as window mode does.
  piece_.clear();
  if (stream_.flush && stream_.flush(&piece_)) pending_ += piece_;
  if (pending_.empty()) return std::string();
  std::string tail;
  tail.swap(pending_);
  committed_ += tail;
  return tail;
}

void IncrementalDetokenizer::AdvanceWindow(const std::string& prefix_text) {
  // The text before the new window start is the old pre-window text plus
  // prefix_text (the decode of ids_[prefix_offset_..read_offset_)). Keep only
  // its last (max_stop_len_ - 1) bytes: a stop string that straddles the new
  // window start begins inside them.
  if (max_stop_len_ > 1 && !full_decode_for_test_) {
    const size_t keep = max_stop_len_ - 1;
    stop_ctx_ += prefix_text;
    if (stop_ctx_.size() > keep) stop_ctx_.erase(0, stop_ctx_.size() - keep);
  }
  prefix_offset_ = read_offset_;
  read_offset_ = ids_.size();
  window_emitted_ = 0;
}

}  // namespace server
}  // namespace tnd
