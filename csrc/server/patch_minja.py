"""BUILD DEPENDENCY - DO NOT DELETE.

Invoked by CMakeLists.txt FetchContent PATCH_COMMAND for minja
(FetchContent_Declare(minja ... PATCH_COMMAND python3
${CMAKE_SOURCE_DIR}/csrc/server/patch_minja.py include/minja/minja.hpp)), in the minja
checkout. Deleting it breaks every cold-cache build at the patch step.

minja is the C++ Jinja engine that renders a checkpoint's chat template
(csrc/server/chat_template.cpp). It lacks two Python features that
DeepSeek-V4.1-Flash's chat_template.jinja uses, so every
/v1/chat/completions request to V4.1 failed with HTTP 500 "Object is not
callable: null at row 99" (4x B200, 2026-12-15). What this script changes in
include/minja/minja.hpp:

1. A global `dict(mapping=(), **kwargs)`: a new object holding the mapping's
   keys (or a list of [key, value] pairs), then the keyword arguments. The
   template calls it nine times, e.g. `dict(msg, content_blocks=blocks)` and
   `dict(schema.d, **{k: v})`.
2. `str.split(sep, maxsplit)`: upstream takes only `sep`. The template calls
   `name.split("::", 1)` when it renders tools.

With both, minja renders the V4.1 template byte-identical to transformers'
`apply_chat_template` (plain chat, system prompt, multi-turn, reasoning
effort, tool schemas, tool calls and tool results; tests/test_server_chat_template.cpp
holds the cases).

Each edit is idempotent: a marker comment says it is in, and a re-run leaves
the file alone. An anchor that is missing (an upstream change) fails the build
with the anchor named, rather than shipping an unpatched engine.
"""
from __future__ import annotations

import argparse
import sys

DICT_MARKER = "// TND patch: dict()"
DICT_ANCHOR = '  globals.set("namespace", Value::callable('
DICT_CODE = r'''  // TND patch: dict() -- Python's dict(mapping=(), **kwargs), a new object
  // (csrc/server/patch_minja.py). DeepSeek-V4.1's chat template calls it, e.g.
  // `dict(msg, content_blocks=blocks)`.
  globals.set("dict", Value::callable([=](const std::shared_ptr<Context> &, ArgumentsValue & args) {
    args.expectArgs("dict", {0, 1}, {0, (std::numeric_limits<size_t>::max)()});
    auto out = Value::object();
    if (!args.args.empty()) {
      auto & src = args.args[0];
      if (src.is_object()) {
        for (auto & key : src.keys()) out.set(key, src.at(key));
      } else if (src.is_array()) {
        for (size_t i = 0; i < src.size(); ++i) {
          auto & kv = src.at(i);
          if (!kv.is_array() || kv.size() != 2)
            throw std::runtime_error("dict expects a list of [key, value] pairs, got: " + kv.dump());
          out.set(kv.at(0), kv.at(1));
        }
      } else if (!src.is_null()) {
        throw std::runtime_error("dict expects a mapping or a list of pairs, got: " + src.dump());
      }
    }
    for (auto & [name, value] : args.kwargs) out.set(name, value);
    return out;
  }));
'''

SPLIT_MARKER = "// TND patch: split maxsplit"
SPLIT_OLD = '''            vargs.expectArgs("split method", {1, 1}, {0, 0});
            auto sep = vargs.args[0].get<std::string>();
            auto parts = split(str, sep);
            Value result = Value::array();
            for (const auto& part : parts) {
              result.push_back(Value(part));
            }
            return result;'''
SPLIT_NEW = '''            // TND patch: split maxsplit -- Python's optional second argument
            // (csrc/server/patch_minja.py). DeepSeek-V4.1's template calls `name.split("::", 1)`.
            vargs.expectArgs("split method", {1, 2}, {0, 0});
            auto sep = vargs.args[0].get<std::string>();
            int64_t maxsplit = vargs.args.size() > 1 ? vargs.args[1].get<int64_t>() : -1;
            if (sep.empty()) throw std::runtime_error("split method: empty separator");
            Value result = Value::array();
            size_t start = 0;
            for (int64_t n = 0; maxsplit < 0 || n < maxsplit; ++n) {
              auto pos = str.find(sep, start);
              if (pos == std::string::npos) break;
              result.push_back(Value(str.substr(start, pos - start)));
              start = pos + sep.size();
            }
            result.push_back(Value(str.substr(start)));
            return result;'''


def patch(src: str) -> str:
    if DICT_MARKER not in src:
        if src.count(DICT_ANCHOR) != 1:
            raise SystemExit(f"patch_minja.py: anchor for dict() not found once: {DICT_ANCHOR!r}")
        src = src.replace(DICT_ANCHOR, DICT_CODE + DICT_ANCHOR)
    if SPLIT_MARKER not in src:
        if src.count(SPLIT_OLD) != 1:
            raise SystemExit("patch_minja.py: upstream str.split body not found once")
        src = src.replace(SPLIT_OLD, SPLIT_NEW)
    return src


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("header", help="include/minja/minja.hpp, relative to the minja checkout")
    ap.add_argument("--sha", default="", help="this script's SHA-256 (CMake passes it so an "
                    "edit here changes the PATCH_COMMAND); unused")
    a = ap.parse_args(argv)
    with open(a.header, encoding="utf-8") as f:
        old = f.read()
    new = patch(old)
    if new != old:
        with open(a.header, "w", encoding="utf-8") as f:
            f.write(new)
    return 0


if __name__ == "__main__":
    sys.exit(main())
