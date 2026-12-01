"""BUILD DEPENDENCY - DO NOT DELETE.

Invoked by CMakeLists.txt FetchContent PATCH_COMMAND for tokenizers-cpp
(FetchContent_Declare(tokenizers-cpp ... PATCH_COMMAND python3
${CMAKE_SOURCE_DIR}/patch_tokenizers.py rust/src/lib.rs)). Deleting it breaks
EVERY cold-cache build at the populate/patch step (masked by warm FetchContent
caches; release failed on all 3 legs this way after the file
was swept in a root cleanup, 32ffb5a)."""

import sys
path = sys.argv[1]
with open(path, "r") as f:
    text = f.read()
text = text.replace("self.tokenizer.decode(ids, skip_special_tokens)", "self.tokenizer.decode(&ids, skip_special_tokens)")
text = text.replace("*out_len = (*handle).decode_str.len();", "*out_len = (&(*handle).decode_str).len();")
with open(path, "w") as f:
    f.write(text)
