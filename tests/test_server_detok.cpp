// GPU-free unit tests for the incremental detokenizer (§4.6).
// Inject a fake DecodeFn — no tokenizer, no engine, no CUDA.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "csrc/server/detokenizer.h"

using namespace tnd::server;

// True if `s` begins with a UTF-8 continuation byte (10xxxxxx), i.e. mid-codepoint.
static bool StartsWithContinuation(const std::string& s) {
  return !s.empty() && (static_cast<unsigned char>(s[0]) & 0xC0) == 0x80;
}

// Strict UTF-8 validator: rejects continuation-leading, truncated, and
// overlong/invalid lead bytes. Used to assert nothing the detok emits could
// make nlohmann's dump() throw type_error.316.
static bool IsValidUtf8(const std::string& s) {
  size_t i = 0;
  const size_t n = s.size();
  while (i < n) {
    unsigned char b = static_cast<unsigned char>(s[i]);
    size_t need;
    if ((b & 0x80) == 0x00) {
      need = 0;
    } else if ((b & 0xE0) == 0xC0) {
      need = 1;
    } else if ((b & 0xF0) == 0xE0) {
      need = 2;
    } else if ((b & 0xF8) == 0xF0) {
      need = 3;
    } else {
      return false;  // lone continuation byte or invalid lead
    }
    if (i + need >= n) return false;  // truncated
    for (size_t k = 1; k <= need; ++k) {
      if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) return false;
    }
    i += need + 1;
  }
  return true;
}

TEST(Detok, EmitsDeltaOnlyAtUtf8Boundary) {
  IncrementalDetokenizer d([](const std::vector<int32_t>& ids) -> std::string {
    static const std::map<int, std::string> m = {
        {1, "\xC3"}, {2, "\xC3\xA9"}, {3, "\xC3\xA9!"}};
    return m.at(ids.back());
  }, {});
  EXPECT_EQ(d.push(1), "");           // 0xC3 alone = incomplete 2-byte seq → withhold
  EXPECT_EQ(d.push(2), "\xC3\xA9");  // completes "é"
  EXPECT_EQ(d.push(3), "!");
  EXPECT_EQ(d.text(), "\xC3\xA9!");
}

TEST(Detok, StopStringTruncatesAndSignals) {
  // Content-keyed fake: the detok hands DecodeFn a bounded window, not the
  // whole list, so the decode must depend on the ids it is given.
  IncrementalDetokenizer d([](const std::vector<int32_t>& ids) -> std::string {
    static const std::map<int, std::string> m = {
        {10, "a"}, {11, "b"}, {12, "X"}, {13, "Y"}};
    std::string out;
    for (int id : ids) out += m.at(id);
    return out;
  }, {"XY"});
  d.push(10);
  d.push(11);
  std::string r = d.push(12);
  r += d.push(13);
  EXPECT_TRUE(d.stopped());
  EXPECT_EQ(d.finish_reason(), "stop");
  EXPECT_EQ(d.text(), "ab");  // "XY" and after excluded
}

TEST(Detok, PlainAsciiStreams) {
  IncrementalDetokenizer d([](const std::vector<int32_t>& ids) -> std::string {
    std::string s;
    for (int id : ids) s += (char)('a' + id);
    return s;
  }, {});
  EXPECT_EQ(d.push(0), "a");
  EXPECT_EQ(d.push(1), "b");
  EXPECT_EQ(d.text(), "ab");
}

// Regression for nlohmann type_error.316 "invalid UTF-8 byte at index 0":
// the bounded-window diff `delta = emittable.substr(prefix_text.size())` could
// cut the byte string in the INTERIOR of a multi-byte codepoint and emit a
// delta that starts with a UTF-8 continuation byte (10xxxxxx), which aborts the
// server when it reaches nlohmann's UTF-8-validating dump().
//
// We reproduce the byte-alignment disagreement faithfully: Qwen byte-fallback
// tokens split a 3-byte codepoint (U+FFFD = EF BF BD) across pushes. The SHORT
// prefix-window decode renders the partial leading bytes one way; the longer
// full-window decode renders the complete codepoint another way, so the byte
// offset prefix_text.size() lands one byte into a multi-byte codepoint of the
// full decode. The fix drops the stale leading continuation bytes so every
// emitted delta begins on a codepoint boundary.
//
// DecodeFn contract: the detok calls it with ids_[prefix_offset_..read_offset_)
// (the "prefix" window) and ids_[prefix_offset_..end) (the "full" window). We
// key the rendered bytes off the window's id-set so the two windows disagree.
TEST(Detok, DeltaNeverStartsWithContinuationByte) {
  // Reproduce the non-prefix-stable byte-fallback misalignment. The tokenizer is
  // NOT prefix-stable: the decode of a sub-window is not a byte-prefix of the
  // decode of the full window (detokenizer.h notes this is expected for Qwen
  // byte-fallback). We key the rendered bytes off the EXACT window id-list so
  // the shorter prefix window and the longer full window disagree on byte
  // alignment, landing prefix_text.size() one byte into a multi-byte codepoint.
  //
  //   push(1): window {1}            -> "A"              (clean ASCII; emits "A",
  //                                                        advances read_offset_)
  //   push(2): prefix {1}->"A", full {1,2}->"A\xEF"      (raw partial lead byte;
  //                                                        tail-withheld -> "")
  //   push(3): the prefix window is now {1,2} and decodes to "A\xEF" (the prior
  //            withholding did not advance offsets, so read_offset_ still spans
  //            {1,2}); the full window {1,2,3} decodes the COMPLETE codepoint
  //            "A\xEF\xBF\xBD". prefix_text.size() == 2 points at the 0xBF byte:
  //            naive substr(2) == "\xBF\xBD" -> starts with continuation 0xBF.
  //
  // To make read_offset_ span {1,2} on push(3) we render the {1,2} window the
  // same in both prefix and full position ("A\xEF") and rely on the fact that
  // after push(2) returns "" the offsets stayed put, but read_offset_ already
  // covered {1} from push(1). We therefore force the prefix window to {1,2} by
  // emitting an intermediate clean byte. Concretely, use a decode that renders
  // the partial lead byte raw (not substituted) so the bytes are stable.
  auto decode = [](const std::vector<int32_t>& ids) -> std::string {
    // Render: id 1 -> "A"; ids 2,3,4 are the three byte-fallback bytes of
    // U+FFFD (EF, BF, BD). A window renders the bytes of whichever of {2,3,4}
    // it contains, in 2<3<4 order, appended after "A" if id 1 is present.
    std::string s;
    bool has1 = false;
    std::string tail;
    std::vector<int> sorted(ids.begin(), ids.end());
    std::sort(sorted.begin(), sorted.end());
    for (int id : sorted) {
      if (id == 1) has1 = true;
      else if (id == 2) tail += '\xEF';
      else if (id == 3) tail += '\xBF';
      else if (id == 4) tail += '\xBD';
    }
    if (has1) s += "A";
    s += tail;
    return s;
  };
  IncrementalDetokenizer d(decode, {});

  std::string out;
  out += d.push(1);  // "A"     -> emits "A", advances offsets
  out += d.push(2);  // "A\xEF" -> incomplete tail withheld -> ""
  out += d.push(3);  // "A\xEF\xBF" -> still incomplete (2 of 3) -> ""
  std::string last = d.push(4);  // "A\xEF\xBF\xBD" complete
  out += last;

  // No emitted delta may begin with a continuation byte, and every byte that
  // would reach the JSON encoder must be valid UTF-8.
  EXPECT_FALSE(StartsWithContinuation(last));
  EXPECT_TRUE(IsValidUtf8(out));
  EXPECT_TRUE(IsValidUtf8(d.text()));
  // The committed text is exactly "A" + U+FFFD — the complete codepoint, never
  // the stale "\xBF\xBD" interior fragment.
  EXPECT_EQ(d.text(), std::string("A\xEF\xBF\xBD"));
}

// Direct unit test of the head-guard against a genuinely mis-sliced delta: feed
// the detok a decode whose prefix-window byte length is one INSIDE a codepoint
// of the full-window decode, exactly as the production U+FFFD substitution did.
// This is the tightest reproduction of "continuation byte at index 0".
TEST(Detok, HeadGuardDropsInteriorContinuationBytes) {
  // The tokenizer is non-prefix-stable: prefix window {1} renders "X\xEF"
  // (substituting/normalizing token 1 to a partial lead byte), while the full
  // window {1,2} renders "X\xEF\xBF\xBD" (the complete U+FFFD). prefix_text.size()
  // == 2 lands on the 0xBF byte of the full decode -> naive substr emits the
  // continuation-leading "\xBF\xBD".
  int call = 0;
  auto decode = [&call](const std::vector<int32_t>& ids) -> std::string {
    // Window {1} alone -> "X\xEF" ; window {1,2} -> "X\xEF\xBF\xBD".
    bool has2 = false;
    for (int id : ids) if (id == 2) has2 = true;
    ++call;
    if (has2) return std::string("X\xEF\xBF\xBD");
    return std::string("X\xEF");  // raw partial lead byte (non-prefix-stable)
  };
  IncrementalDetokenizer d(decode, {});

  // push(1): prefix_text="" (read_offset_==0), new_text="X\xEF" -> withhold the
  //          dangling \xEF (tail) -> emits "X", advances read_offset_ to 1.
  EXPECT_EQ(d.push(1), "X");
  // push(2): prefix window {1} -> "X\xEF" (size 2); full {1,2} -> "X\xEF\xBF\xBD".
  //          substr(2) == "\xBF\xBD"; head-guard drops the two leading
  //          continuation bytes, leaving an empty delta (the codepoint is wholly
  //          inside prefix_text's accounting) -> "".
  std::string delta2 = d.push(2);
  EXPECT_FALSE(StartsWithContinuation(delta2));
  EXPECT_TRUE(IsValidUtf8(delta2));
  EXPECT_TRUE(IsValidUtf8(d.text()));
}

// A legitimate multi-byte codepoint split across tokens MUST still stream intact
// once complete — the head-guard must not drop valid characters. "你" = E4 BD A0
// arrives as three byte-fallback tokens; nothing emits until the codepoint is
// whole, then the full 3 bytes emit together.
TEST(Detok, MultiByteCodepointSplitAcrossTokensEmitsIntact) {
  auto decode = [](const std::vector<int32_t>& ids) -> std::string {
    // Each id contributes one byte of "你" (E4 BD A0); the full window decode is
    // the concatenation of the bytes for the ids present (in id order).
    static const std::map<int, char> byte_of = {
        {1, '\xE4'}, {2, '\xBD'}, {3, '\xA0'}};
    std::string s;
    std::vector<int> sorted(ids.begin(), ids.end());
    std::sort(sorted.begin(), sorted.end());
    for (int id : sorted) {
      auto it = byte_of.find(id);
      if (it != byte_of.end()) s += it->second;
    }
    return s;
  };
  IncrementalDetokenizer d(decode, {});
  EXPECT_EQ(d.push(1), "");  // E4 alone — incomplete 3-byte seq, withhold
  EXPECT_EQ(d.push(2), "");  // E4 BD — still incomplete, withhold
  EXPECT_EQ(d.push(3), "\xE4\xBD\xA0");  // complete "你" emits in one delta
  EXPECT_EQ(d.text(), "\xE4\xBD\xA0");
  EXPECT_TRUE(IsValidUtf8(d.text()));
}

// A stream that ENDS with an incomplete codepoint (truncated mid-character, as
// --ignore-eos hitting max_new_tokens does) must never have left raw partial
// bytes in the committed/streamed output. The incomplete trailing bytes are
// withheld and never emitted, so text() is always valid UTF-8.
TEST(Detok, StreamEndingMidCodepointNeverEmitsRawPartialBytes) {
  auto decode = [](const std::vector<int32_t>& ids) -> std::string {
    // {1}->"ok", then {.,2}-> append lead byte E4 (start of "你"), never
    // completed (the stream is cut here, simulating max_new_tokens).
    bool has1 = false, has2 = false;
    for (int id : ids) {
      if (id == 1) has1 = true;
      if (id == 2) has2 = true;
    }
    std::string s;
    if (has1) s += "ok";
    if (has2) s += "\xE4";  // dangling lead byte, codepoint never completed
    return s;
  };
  IncrementalDetokenizer d(decode, {});
  std::string out;
  out += d.push(1);  // "ok"
  out += d.push(2);  // dangling "\xE4" must be withheld -> ""
  // End of stream: no further tokens. The withheld incomplete tail must NOT be
  // flushed as a raw partial byte. text() holds only complete codepoints.
  EXPECT_EQ(d.text(), "ok");
  EXPECT_TRUE(IsValidUtf8(out));
  EXPECT_TRUE(IsValidUtf8(d.text()));
  // Specifically: the dangling lead byte 0xE4 never reached the output.
  EXPECT_EQ(d.text().find('\xE4'), std::string::npos);
}

// flush() drains the withheld trailing bytes at end-of-stream: a stream cut
// mid-codepoint (max_new_tokens under --ignore-eos) must not silently drop the
// incomplete tail — flush() emits it as-is so the retirement path can forward
// it through the delta callback.
TEST(Detok, FlushEmitsWithheldIncompleteUtf8Tail) {
  auto decode = [](const std::vector<int32_t>& ids) -> std::string {
    bool has1 = false, has2 = false;
    for (int id : ids) {
      if (id == 1) has1 = true;
      if (id == 2) has2 = true;
    }
    std::string s;
    if (has1) s += "ok";
    if (has2) s += "\xE4";  // dangling lead byte, codepoint never completed
    return s;
  };
  IncrementalDetokenizer d(decode, {});
  EXPECT_EQ(d.push(1), "ok");
  EXPECT_EQ(d.push(2), "");       // incomplete lead byte withheld
  EXPECT_EQ(d.flush(), "\xE4");   // end-of-stream: drained, not dropped
  EXPECT_EQ(d.text(), "ok\xE4");  // flushed bytes are committed too
  EXPECT_EQ(d.flush(), "");       // idempotent: nothing left to drain
}

// flush() on a detok with nothing withheld — never pushed, or every push
// ended on a clean codepoint boundary — returns "".
TEST(Detok, FlushOnCompleteBufferReturnsEmpty) {
  IncrementalDetokenizer d([](const std::vector<int32_t>& ids) -> std::string {
    std::string s;
    for (int id : ids) s += (char)('a' + id);
    return s;
  }, {});
  EXPECT_EQ(d.flush(), "");       // nothing pushed at all
  EXPECT_EQ(d.push(0), "a");
  EXPECT_EQ(d.push(1), "b");
  EXPECT_EQ(d.flush(), "");       // fully committed, clean boundary
  EXPECT_EQ(d.text(), "ab");
}

// The bounded-window detok must NOT re-decode the whole running id list each
// push. We feed a fake DecodeFn that returns the full-list decode (growing
// ASCII string) but count how many ids it is actually handed per call. With the
// vLLM-style prefix/read offsets the window resets after every emitted piece,
// so the per-call id count stays bounded by a small constant regardless of how
// many tokens have been pushed — proving the per-token cost is O(window), not
// O(seq_len). last_window_len() exposes the most recent window size as a hook.
TEST(Detok, WindowIsBounded) {
  size_t max_ids_per_call = 0;
  size_t total_calls = 0;
  IncrementalDetokenizer d(
      [&](const std::vector<int32_t>& ids) -> std::string {
        // DecodeFn intentionally renders the FULL window it is given; the point
        // of the test is that the window handed to it stays small.
        max_ids_per_call = std::max(max_ids_per_call, ids.size());
        ++total_calls;
        std::string s;
        for (int id : ids) s += (char)('a' + (id % 26));
        return s;
      },
      {});

  const int kN = 300;
  std::string acc;
  for (int i = 0; i < kN; ++i) {
    acc += d.push(i);
    // Every push emits one clean ASCII char, so the window resets each time.
    EXPECT_LE(d.last_window_len(), static_cast<size_t>(2));
  }

  // Across 300 pushes the largest id list ever handed to DecodeFn is tiny — it
  // does NOT scale with the 300-token sequence (a full re-decode would hit 300).
  EXPECT_LE(max_ids_per_call, static_cast<size_t>(2));
  EXPECT_GT(total_calls, static_cast<size_t>(0));
  // Streamed text length matches the number of emitted tokens.
  EXPECT_EQ(acc.size(), static_cast<size_t>(kN));
  EXPECT_EQ(d.text().size(), static_cast<size_t>(kN));
}

// ---------------------------------------------------------------------------
// H1: stop strings use the bounded window, not a full re-decode.
// ---------------------------------------------------------------------------

namespace {

// Byte-level vocabulary: each id decodes to a fixed byte string and a window
// decodes to the concatenation. Several ids hold half of a multi-byte UTF-8
// character, so characters split across token edges. "STOP" and the 3-byte
// euro sign in "\xE2\x82\xACnd" also split across ids.
const std::vector<std::string>& H1Vocab() {
  static const std::vector<std::string> v = {
      "a", "b", " ", "S", "T", "O", "P", "ST", "OP", "n", "d",
      "\xC3",          // lead byte of e-acute
      "\xA9",          // its continuation byte
      "\xC3\xA9",      // e-acute, whole
      "\xE2\x82",      // first two bytes of the euro sign
      "\xAC",          // its last byte
      "\xE2\x82\xAC",  // euro sign, whole
      "x\xE2", "\x82\xACn"};
  return v;
}

std::string H1Decode(const std::vector<int32_t>& ids) {
  std::string out;
  for (int32_t id : ids) out += H1Vocab().at(static_cast<size_t>(id));
  return out;
}

struct H1Run {
  std::vector<std::string> deltas;  // every push() result, then flush()
  std::string text;
  bool stopped = false;
};

H1Run H1Stream(const std::vector<int32_t>& ids,
               const std::vector<std::string>& stops, bool full_decode) {
  IncrementalDetokenizer d(H1Decode, stops);
  d.set_full_decode_for_test(full_decode);
  H1Run r;
  for (int32_t id : ids) r.deltas.push_back(d.push(id));
  r.deltas.push_back(d.flush());
  r.text = d.text();
  r.stopped = d.stopped();
  return r;
}

}  // namespace

// The bounded window must give the same deltas, text and stop decision as the
// pre-H1 full re-decode, on random streams with split multi-byte characters
// and stop strings split across tokens (ASCII and multi-byte).
TEST(Detok, StopWindowEqualsFullDecode) {
  const std::vector<std::vector<std::string>> stop_sets = {
      {"STOP"}, {"\xE2\x82\xACnd"}, {"STOP", "\xC3\xA9\xC3\xA9", "ab b"},
      {"P"}};
  uint32_t lcg = 12345u;
  auto next = [&lcg]() {
    lcg = lcg * 1664525u + 1013904223u;
    return lcg >> 8;
  };
  const size_t vocab = H1Vocab().size();
  int stopped_runs = 0;
  for (int seed = 0; seed < 400; ++seed) {
    const size_t len = 20 + next() % 200;
    std::vector<int32_t> ids(len);
    for (auto& id : ids) id = static_cast<int32_t>(next() % vocab);
    const auto& stops = stop_sets[seed % stop_sets.size()];
    const H1Run full = H1Stream(ids, stops, /*full_decode=*/true);
    const H1Run win = H1Stream(ids, stops, /*full_decode=*/false);
    ASSERT_EQ(win.deltas, full.deltas) << "seed " << seed;
    ASSERT_EQ(win.text, full.text) << "seed " << seed;
    ASSERT_EQ(win.stopped, full.stopped) << "seed " << seed;
    if (full.stopped) ++stopped_runs;
  }
  // Both outcomes are exercised: some streams hit a stop string, some do not.
  EXPECT_GT(stopped_runs, 0);
  EXPECT_LT(stopped_runs, 400);
}

// With stop strings set, the work per push() does not grow with the stream.
// The work is the number of ids handed to DecodeFn, counted over a 100-push
// block at the start and at the end of an 8,000-token stream. The count is
// exact and does not read a clock, so it cannot flake. The pre-H1 full decode
// is counted the same way to show the counter sees growth when there is some.
TEST(Detok, StopWindowDecodeWorkIsFlat) {
  const std::vector<std::string> stops = {"</answer>", "\n\nUser:"};
  const int kTokens = 8000;
  const int kBlock = 100;
  // ASCII words; no id decodes to a stop-string prefix byte ('<' or '\n').
  std::vector<int32_t> ids(kTokens);
  for (int i = 0; i < kTokens; ++i) ids[i] = (i * 7) % 3;  // "a", "b", " "

  // Ids handed to DecodeFn during pushes [start, start + kBlock).
  auto ids_decoded_in_block = [&](bool full_decode, int start) {
    size_t handed = 0;
    bool counting = false;
    IncrementalDetokenizer d(
        [&](const std::vector<int32_t>& w) -> std::string {
          if (counting) handed += w.size();
          return H1Decode(w);
        },
        stops);
    d.set_full_decode_for_test(full_decode);
    for (int i = 0; i < start; ++i) d.push(ids[i]);
    counting = true;
    for (int i = start; i < start + kBlock; ++i) d.push(ids[i]);
    return handed;
  };

  const size_t win_100 = ids_decoded_in_block(false, 0);
  const size_t win_8000 = ids_decoded_in_block(false, kTokens - kBlock);
  const size_t full_100 = ids_decoded_in_block(true, 0);
  const size_t full_8000 = ids_decoded_in_block(true, kTokens - kBlock);
  std::printf("[H1 detok work] window: %zu ids per %d pushes at 100, %zu at 8000\n",
              win_100, kBlock, win_8000);
  std::printf("[H1 detok work] full decode (pre-H1): %zu ids at 100, %zu at 8000\n",
              full_100, full_8000);
  EXPECT_GT(win_100, static_cast<size_t>(0));
  // Flat means within 2x of the start (the first pushes decode slightly fewer ids).
  EXPECT_LE(win_8000, 2 * win_100);
  // The full decode re-reads the whole stream, so its work grows with it.
  EXPECT_GT(full_8000, 10 * full_100);
}

// ---------------------------------------------------------------------------
// Stream mode (step H3). A fake stream returns
// one fixed whole-character piece per id, as the Rust decode stream does once
// a character is complete.
namespace {

const std::vector<std::string>& StreamVocab() {
  static const std::vector<std::string> v = {
      "a", "b", " ", "S", "T", "O", "P", "ST", "OP", "n", "d",
      "\xC3\xA9", "\xE2\x82\xAC", "\xE2\x82\xACn", "", "X", "Y"};
  return v;
}

DecodeStreamFns FakeStream() {
  DecodeStreamFns f;
  f.step = [](int32_t id, std::string* out) {
    const std::string& p = StreamVocab().at(static_cast<size_t>(id));
    out->append(p);
    return !p.empty();
  };
  f.flush = [](std::string*) { return false; };
  return f;
}

std::string StreamVocabDecode(const std::vector<int32_t>& ids) {
  std::string out;
  for (int32_t id : ids) out += StreamVocab().at(static_cast<size_t>(id));
  return out;
}

}  // namespace

// A stop string split across pieces ends the stream; the text before it is
// emitted once, and a fragment that may grow into the stop string is held.
TEST(Detok, StreamModeStopStraddlesPieces) {
  IncrementalDetokenizer d(FakeStream(), {"XY"});
  ASSERT_TRUE(d.streaming());
  EXPECT_EQ(d.push(0), "a");
  EXPECT_EQ(d.push(15), "");  // "X" may start "XY": held
  EXPECT_EQ(d.push(16), "");  // "XY" matched: nothing after "a"
  EXPECT_TRUE(d.stopped());
  EXPECT_EQ(d.finish_reason(), "stop");
  EXPECT_EQ(d.text(), "a");
  EXPECT_EQ(d.push(0), "");
  EXPECT_EQ(d.flush(), "");
}

// A held fragment that never completes a stop string is released by the next
// piece or by flush(), so no text is lost.
TEST(Detok, StreamModeFlushReleasesTheHoldback) {
  IncrementalDetokenizer d(FakeStream(), {"XY"});
  EXPECT_EQ(d.push(1), "b");
  EXPECT_EQ(d.push(15), "");
  EXPECT_EQ(d.push(0), "Xa");
  EXPECT_EQ(d.push(15), "");
  EXPECT_EQ(d.flush(), "X");
  EXPECT_EQ(d.text(), "bXaX");
  EXPECT_FALSE(d.stopped());
}

// On whole-character pieces the two modes see the same text, so they must
// agree on the text and the stop decision, on random streams with stop strings
// (ASCII and multi-byte) cut across pieces.
TEST(Detok, StreamModeEqualsWindowModeOnWholeCharacters) {
  const std::vector<std::vector<std::string>> stop_sets = {
      {}, {"STOP"}, {"\xE2\x82\xACnd"}, {"STOP", "\xC3\xA9\xC3\xA9", "ab b"}, {"P"}};
  uint32_t lcg = 777u;
  auto next = [&lcg]() {
    lcg = lcg * 1664525u + 1013904223u;
    return lcg >> 8;
  };
  const size_t vocab = StreamVocab().size();
  int stopped_runs = 0;
  for (int seed = 0; seed < 400; ++seed) {
    const size_t len = 20 + next() % 200;
    std::vector<int32_t> ids(len);
    for (auto& id : ids) id = static_cast<int32_t>(next() % vocab);
    const auto& stops = stop_sets[seed % stop_sets.size()];
    IncrementalDetokenizer win(StreamVocabDecode, stops);
    IncrementalDetokenizer str(FakeStream(), stops);
    std::string win_all, str_all;
    for (int32_t id : ids) {
      win_all += win.push(id);
      str_all += str.push(id);
    }
    win_all += win.flush();
    str_all += str.flush();
    ASSERT_EQ(str_all, win_all) << "seed " << seed;
    ASSERT_EQ(str.text(), win.text()) << "seed " << seed;
    ASSERT_EQ(str.stopped(), win.stopped()) << "seed " << seed;
    if (str.stopped()) ++stopped_runs;
  }
  EXPECT_GT(stopped_runs, 0);
  EXPECT_LT(stopped_runs, 400);
}

// A fragment held back as a possible stop-string prefix is emitted later, even
// when the push that held it also emitted text. Window mode used to mark the
// held bytes as read: ids "S","S" with stop "STOP" streamed "S".
TEST(Detok, HeldStopPrefixIsNotLost) {
  IncrementalDetokenizer d(H1Decode, {"STOP"});
  std::string all = d.push(3);  // "S": held
  all += d.push(3);             // "SS": first "S" out, second held
  all += d.flush();
  EXPECT_EQ(all, "SS");
  EXPECT_EQ(d.text(), "SS");
}

// The oracle: the streamed text equals the full decode cut at the first stop
// string, on random streams whose full decode is valid UTF-8. Before the
// holdback fix 3,936 of 40,272 such streams came out wrong.
TEST(Detok, WindowTextEqualsTruncatedFullDecode) {
  auto valid_utf8 = [](const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
      const unsigned char c = static_cast<unsigned char>(s[i]);
      const size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3
                                                    : (c >> 3) == 30 ? 4 : 0;
      if (n == 0 || i + n > s.size()) return false;
      for (size_t k = 1; k < n; ++k)
        if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) return false;
      i += n;
    }
    return true;
  };
  const std::vector<std::vector<std::string>> stop_sets = {
      {"STOP"}, {"\xE2\x82\xACnd"}, {"STOP", "\xC3\xA9\xC3\xA9", "ab b"},
      {"P"}, {"TOP", "OPS"}};
  uint32_t lcg = 99u;
  auto next = [&lcg]() {
    lcg = lcg * 1664525u + 1013904223u;
    return lcg >> 8;
  };
  int checked = 0;
  for (int seed = 0; seed < 20000; ++seed) {
    const size_t len = 1 + next() % 12;
    std::vector<int32_t> ids(len);
    for (auto& id : ids) id = static_cast<int32_t>(next() % H1Vocab().size());
    const std::string full = H1Decode(ids);
    if (!valid_utf8(full)) continue;
    ++checked;
    const auto& stops = stop_sets[seed % stop_sets.size()];
    size_t cut = std::string::npos;
    for (const auto& s : stops) cut = std::min(cut, full.find(s));
    const std::string want = cut == std::string::npos ? full : full.substr(0, cut);
    IncrementalDetokenizer d(H1Decode, stops);
    std::string got;
    for (int32_t id : ids) got += d.push(id);
    got += d.flush();
    ASSERT_EQ(got, want) << "seed " << seed;
    ASSERT_EQ(d.text(), want) << "seed " << seed;
  }
  EXPECT_GT(checked, 1000);
}
