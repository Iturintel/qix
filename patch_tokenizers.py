"""BUILD DEPENDENCY - DO NOT DELETE.

Invoked by CMakeLists.txt FetchContent PATCH_COMMAND for tokenizers-cpp
(FetchContent_Declare(tokenizers-cpp ... PATCH_COMMAND python3
${CMAKE_SOURCE_DIR}/patch_tokenizers.py rust/src/lib.rs --with-decode-stream)).
Deleting it breaks EVERY cold-cache build at the populate/patch step (masked by
warm FetchContent caches; release failed on all 3 legs this way
after the file was swept in a root cleanup, 32ffb5a).

What it changes in the tokenizers-cpp checkout (v0.1.0, tokenizers 0.13.x):

1. rust/src/lib.rs: two borrow fixes so the crate builds against tokenizers
   0.13.4 (cargo resolves "0.13.3" to 0.13.4; there is no lockfile).
2. rust/src/lib.rs: a streaming decode, `TndDecodeStream`, and its C ABI
   (`tokenizers_decode_stream_*`). It ports `step_decode_stream` from HF
   tokenizers 0.21+ (src/tokenizer/mod.rs, Apache-2.0) onto the 0.13 API. The
   C++ detokenizer (csrc/server/detokenizer.cpp) uses it to emit each token's
   text once, after the character it belongs to is complete. Plan:
   step H3.
3. include/tokenizers_c.h: the C declarations of (2) and the macro
   TOKENIZERS_C_HAS_DECODE_STREAM. csrc/tokenize/tokenizer.cpp compiles the
   stream path only when the macro is defined, so a checkout this script did
   not patch still builds, on the old window decode.
4. CMakeLists.txt: the cargo custom command DEPENDS on rust/src/lib.rs and
   rust/Cargo.toml. Upstream lists no dependency, so a warm build directory
   kept a stale libtokenizers_c.a after lib.rs changed.

Every step is idempotent, and a re-run replaces the stream blocks with this
script's current ones. CMakeLists.txt passes this file's SHA-256 in the
PATCH_COMMAND, so any edit here changes the command, and ExternalProject
re-runs the patch step on a warm tree (it tracks the command in
patch-info.txt; it does not track this file's content).
"""

import os
import sys

STREAM_MARK = "// ---- TND decode stream (patch_tokenizers.py) ----"

STREAM_RS = STREAM_MARK + r"""
// A streaming decode: feed one id at a time, get back the text that id
// completes. Port of `step_decode_stream` (HF tokenizers >= 0.21,
// src/tokenizer/mod.rs, Apache-2.0) onto the 0.13 `decode(&[u32])` API.
//
// `ids[..prefix_index]` is the context window and `prefix` its decode. A step
// appends the id and decodes the window. The text past `prefix` is emitted
// once it is longer than `prefix` and does not end in U+FFFD (a byte-level
// BPE decode renders an incomplete UTF-8 character as U+FFFD). Then the
// window drops its old context: the ids just emitted become the next context.
//
// Departures from upstream, so the server never stalls or aborts:
// * Ids that decode to no new text and no cut character (the decode is not
//   longer than `prefix` and does not end in U+FFFD) are dropped from the
//   window once more than TND_UTF8_MAX_SEQ of them wait. Upstream keeps them,
//   and every later step decodes them again.
// * A window that still ends in U+FFFD after TND_STREAM_MAX_PENDING ids past
//   its context is emitted as it is (`forced`). Characters cut across tokens
//   can chain (each token ends inside the next character), so a cut tail may
//   need many ids; only a U+FFFD the model itself wrote stays that long.
//   Upstream waits for ever, and each step's decode grows with the wait.
// * A decode that does not start with `prefix` (upstream's InvalidPrefix
//   error) emits from the first character boundary at or after
//   `prefix.len()` and counts it in `invalid_prefix`.
// `max_pending` records the longest wait, in ids, of any emit.
const TND_UTF8_MAX_SEQ: usize = 4;
// A safety cap, UNMEASURED on a real checkpoint: on the 32k byte-level BPE
// proxy (21,467 ids) the longest wait was 6 ids. Text cut at the cap is still the full decode's text; only a cut
// character that is still waiting comes out as U+FFFD.
const TND_STREAM_MAX_PENDING: usize = 64;

pub struct TndDecodeStream {
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
    out: String,
    invalid_prefix: u64,
    forced: u64,
    max_pending: u64,
}

fn tnd_char_ceil(s: &str, i: usize) -> usize {
    let mut i = if i > s.len() { s.len() } else { i };
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

impl TndDecodeStream {
    fn new() -> TndDecodeStream {
        TndDecodeStream {
            ids: Vec::new(),
            prefix: String::new(),
            prefix_index: 0,
            out: String::new(),
            invalid_prefix: 0,
            forced: 0,
            max_pending: 0,
        }
    }

    // Start of the new text in `string`: past `prefix` when `string` extends
    // it, else the first character boundary at or after prefix.len().
    fn new_text_start(&mut self, string: &str) -> usize {
        if string.starts_with(self.prefix.as_str()) {
            self.prefix.len()
        } else {
            self.invalid_prefix += 1;
            tnd_char_ceil(string, self.prefix.len())
        }
    }

    // Feed one id. Returns true when `out` holds new text.
    fn step(&mut self, tok: &Tokenizer, id: u32) -> bool {
        self.out.clear();
        if self.prefix.is_empty() && !self.ids.is_empty() {
            if let Ok(p) = tok.decode(&self.ids, false) {
                if !p.ends_with('\u{FFFD}') {
                    self.prefix = p;
                    self.prefix_index = self.ids.len();
                }
            }
        }
        self.ids.push(id);
        let string = match tok.decode(&self.ids, false) {
            Ok(s) => s,
            Err(_) => return false,
        };
        let cut = string.ends_with('\u{FFFD}');
        let pending = self.ids.len() - self.prefix_index;
        if cut {
            if pending <= TND_STREAM_MAX_PENDING {
                return false;
            }
            self.forced += 1;
        } else if string.len() <= self.prefix.len() && pending <= TND_UTF8_MAX_SEQ {
            return false;
        }
        if pending as u64 > self.max_pending {
            self.max_pending = pending as u64;
        }
        let start = self.new_text_start(&string);
        self.out.push_str(&string[start..]);
        let new_prefix_index = self.ids.len() - self.prefix_index;
        self.ids.drain(..self.prefix_index);
        self.prefix = tok.decode(&self.ids, false).unwrap_or_default();
        self.prefix_index = new_prefix_index;
        !self.out.is_empty()
    }

    // End of stream: emit what the window still holds past its context (a
    // character cut off by the last token comes out as U+FFFD, as in a full
    // decode). Returns true when `out` holds text. The stream is empty after.
    fn flush(&mut self, tok: &Tokenizer) -> bool {
        self.out.clear();
        if self.ids.len() > self.prefix_index {
            if let Ok(string) = tok.decode(&self.ids, false) {
                if string.len() > self.prefix.len() {
                    let start = self.new_text_start(&string);
                    self.out.push_str(&string[start..]);
                }
            }
        }
        self.ids.clear();
        self.prefix.clear();
        self.prefix_index = 0;
        !self.out.is_empty()
    }
}

#[no_mangle]
extern "C" fn tokenizers_decode_stream_new() -> *mut TndDecodeStream {
    Box::into_raw(Box::new(TndDecodeStream::new()))
}

// Returns 1 and points *out_cstr / *out_len at the new text, or returns 0.
// The text stays valid until the next call on this stream. The tokenizer is
// only read (`decode(&self)`).
#[no_mangle]
extern "C" fn tokenizers_decode_stream_step(
    handle: *const TokenizerWrapper,
    stream: *mut TndDecodeStream,
    id: u32,
    out_cstr: *mut *const u8,
    out_len: *mut usize,
) -> i32 {
    unsafe {
        let tok = &(*handle).tokenizer;
        let s = &mut *stream;
        let emitted = s.step(tok, id);
        *out_cstr = s.out.as_ptr();
        *out_len = s.out.len();
        emitted as i32
    }
}

#[no_mangle]
extern "C" fn tokenizers_decode_stream_flush(
    handle: *const TokenizerWrapper,
    stream: *mut TndDecodeStream,
    out_cstr: *mut *const u8,
    out_len: *mut usize,
) -> i32 {
    unsafe {
        let tok = &(*handle).tokenizer;
        let s = &mut *stream;
        let emitted = s.flush(tok);
        *out_cstr = s.out.as_ptr();
        *out_len = s.out.len();
        emitted as i32
    }
}

#[no_mangle]
extern "C" fn tokenizers_decode_stream_counters(
    stream: *const TndDecodeStream,
    invalid_prefix: *mut u64,
    forced: *mut u64,
    max_pending: *mut u64,
) {
    unsafe {
        *invalid_prefix = (*stream).invalid_prefix;
        *forced = (*stream).forced;
        *max_pending = (*stream).max_pending;
    }
}

#[no_mangle]
extern "C" fn tokenizers_decode_stream_free(stream: *mut TndDecodeStream) {
    if !stream.is_null() {
        unsafe {
            drop(Box::from_raw(stream));
        }
    }
}
"""

STREAM_H_MARK = "// ---- TND decode stream (patch_tokenizers.py) ----"
STREAM_H_END = "// ---- end TND decode stream ----\n"

STREAM_H = """
// ---- TND decode stream (patch_tokenizers.py) ----
// Streaming decode: one id in, the text it completes out. See rust/src/lib.rs.
#define TOKENIZERS_C_HAS_DECODE_STREAM 1
typedef void* TokenizerDecodeStreamHandle;

TokenizerDecodeStreamHandle tokenizers_decode_stream_new(void);

// Returns 1 with *data/*len set to the new text (valid until the next call on
// `stream`), or 0 when the id completes no text yet.
int tokenizers_decode_stream_step(TokenizerHandle handle, TokenizerDecodeStreamHandle stream,
                                  uint32_t id, const char** data, size_t* len);

// End of stream: returns 1 with the withheld tail, or 0. Empties the stream.
int tokenizers_decode_stream_flush(TokenizerHandle handle, TokenizerDecodeStreamHandle stream,
                                   const char** data, size_t* len);

void tokenizers_decode_stream_counters(TokenizerDecodeStreamHandle stream,
                                       uint64_t* invalid_prefix, uint64_t* forced,
                                       uint64_t* max_pending);

void tokenizers_decode_stream_free(TokenizerDecodeStreamHandle stream);
// ---- end TND decode stream ----
"""

CARGO_CMD_OLD = "  OUTPUT ${TOKENIZERS_RUST_LIB}\n  COMMAND\n"
CARGO_CMD_NEW = (
    "  OUTPUT ${TOKENIZERS_RUST_LIB}\n"
    "  DEPENDS ${TOKENIZERS_CPP_CARGO_SOURCE_PATH}/src/lib.rs"
    " ${TOKENIZERS_CPP_CARGO_SOURCE_PATH}/Cargo.toml\n"
    "  COMMAND\n"
)


def _rewrite(path, fn):
    with open(path, "r") as f:
        text = f.read()
    new = fn(text)
    if new != text:
        with open(path, "w") as f:
            f.write(new)


def patch_lib_rs(text, with_stream):
    text = text.replace("self.tokenizer.decode(ids, skip_special_tokens)",
                        "self.tokenizer.decode(&ids, skip_special_tokens)")
    text = text.replace("*out_len = (*handle).decode_str.len();",
                        "*out_len = (&(*handle).decode_str).len();")
    if with_stream:
        # The stream block runs from its marker to the end of the file; an
        # older block is replaced, so a re-run applies the current one.
        if STREAM_MARK in text:
            text = text[:text.index(STREAM_MARK)]
        text = text.rstrip("\n") + "\n\n" + STREAM_RS
    return text


def patch_c_header(text):
    if STREAM_H_MARK in text:
        start = text.rindex("\n", 0, text.index(STREAM_H_MARK))
        if STREAM_H_END in text[start:]:
            end = text.index(STREAM_H_END, start) + len(STREAM_H_END)
        else:  # a block written before the end marker existed
            last = "void tokenizers_decode_stream_free(TokenizerDecodeStreamHandle stream);\n"
            end = text.index(last, start) + len(last)
        text = text[:start] + text[end:]
    anchor = "void tokenizers_free(TokenizerHandle handle);\n"
    if anchor not in text:
        sys.exit("patch_tokenizers.py: anchor not found in tokenizers_c.h")
    return text.replace(anchor, anchor + STREAM_H, 1)


def patch_cmake(text):
    if CARGO_CMD_NEW in text:
        return text
    if CARGO_CMD_OLD not in text:
        sys.exit("patch_tokenizers.py: cargo custom command not found in CMakeLists.txt")
    return text.replace(CARGO_CMD_OLD, CARGO_CMD_NEW, 1)


def main(argv):
    # --sha=<hash of this file> only changes the command line; it is unused.
    args = [a for a in argv if not a.startswith("--")]
    with_stream = "--with-decode-stream" in argv
    lib_rs = args[0]
    _rewrite(lib_rs, lambda t: patch_lib_rs(t, with_stream))
    if not with_stream:
        return
    # lib_rs is <root>/rust/src/lib.rs
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(lib_rs))))
    _rewrite(os.path.join(root, "include", "tokenizers_c.h"), patch_c_header)
    _rewrite(os.path.join(root, "CMakeLists.txt"), patch_cmake)


if __name__ == "__main__":
    main(sys.argv[1:])
