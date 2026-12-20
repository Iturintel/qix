"""Writes tokenizer.json: a byte-level BPE for the decode-stream gtests.

Base tokens are the 256 single bytes (GPT-2 byte-to-unicode alphabet), so most
non-ASCII characters are cut across tokens. Five merges build tokens that mix
bytes of two characters ("x" + the euro sign's lead byte) or hold a whole one.
One special token, <|end|>. Run: python3 gen_tokenizer.py tokenizer.json
(tests/test_tokenizer_cpp.cpp, TokenizerDecodeStream.*).
"""
import json, sys
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~")+1)) + list(range(ord("¡"), ord("¬")+1)) + list(range(ord("®"), ord("ÿ")+1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256+n); n += 1
    return dict(zip(bs, map(chr, cs)))
b2u = bytes_to_unicode()
vocab = {b2u[b]: b for b in range(256)}
def enc(bs): return "".join(b2u[b] for b in bs)
# Merges that make tokens holding part of a multi-byte character next to
# other bytes ("x" + the euro sign's lead byte), and whole characters.
pairs = [(b"x", b"\xe2"), (b"\x82", b"\xac"), (b"\xc3", b"\xa9"), (b" ", b"S"), (b"T", b"O")]
merges = []
nid = 256
for a, b in pairs:
    merges.append(f"{enc(a)} {enc(b)}")
    vocab[enc(a)+enc(b)] = nid; nid += 1
added = [{"id": nid, "content": "<|end|>", "single_word": False, "lstrip": False,
          "rstrip": False, "normalized": False, "special": True}]
tj = {"version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
      "normalizer": None,
      "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
      "post_processor": None,
      "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
      "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                "end_of_word_suffix": None, "fuse_unk": False, "vocab": vocab, "merges": merges}}
json.dump(tj, open(sys.argv[1], "w"), ensure_ascii=False, indent=None, separators=(",", ":"))
