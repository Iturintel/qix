#include <gtest/gtest.h>

#include <string>

#include "csrc/server/chat_template.h"

using namespace tnd::server;

TEST(ChatTemplate, RendersMessagesWithGenerationPrompt) {
    std::string tmpl =
        "{% for m in messages %}<|{{m.role}}|>\n{{m.content}}</s>\n{% endfor "
        "%}<|assistant|>\n";
    ChatTemplate ct(tmpl);
    auto out = ct.apply({{"user", "hi"}}, true);
    EXPECT_NE(out.find("<|user|>"), std::string::npos);
    EXPECT_NE(out.find("hi"), std::string::npos);
    EXPECT_NE(out.find("<|assistant|>"), std::string::npos);
}

TEST(ChatTemplate, EmptyTemplateFallsBackToNewlineJoin) {
    ChatTemplate ct("");
    EXPECT_EQ(ct.apply({{"user", "a"}, {"assistant", "b"}}, true), "a\nb\n");
}

// csrc/server/patch_minja.py: minja's `dict()` and `str.split(sep, maxsplit)`. DeepSeek-V4.1's
// chat template calls both; without them every V4.1 chat request returned HTTP 500
// "Object is not callable: null at row 99" (4x B200, 2026-12-15).
TEST(ChatTemplate, DictBuiltinCopiesMappingThenKeywords) {
    // The V4.1 template's row 99: a copy of a message with one more key.
    std::string tmpl =
        "{%- for m in messages -%}"
        "{%- set d = dict(m, content_blocks=[m.content, 'x']) -%}"
        "{{ d.role }}|{{ d.content }}|{{ d.content_blocks | join(',') }};"
        "{%- endfor -%}";
    ChatTemplate ct(tmpl);
    EXPECT_EQ(ct.apply({{"user", "hi"}}, false), "user|hi|hi,x;");
}

TEST(ChatTemplate, DictBuiltinTakesSplatPairsAndOverrides) {
    // `dict(d, **{k: v})` (V4.1's tool schema loop), a list of pairs, a later key
    // overriding an earlier one in place, and the empty call.
    std::string tmpl =
        "{%- set a = dict(**{'k': 1}) -%}"
        "{%- set b = dict(a, k=2, z=3) -%}"
        "{%- set c = dict([['p', 4], ['q', 5]]) -%}"
        "{{ a.k }} {{ b | tojson }} {{ c | tojson }} {{ dict() | length }}";
    ChatTemplate ct(tmpl);
    EXPECT_EQ(ct.apply({{"user", "hi"}}, false), "1 {\"k\": 2, \"z\": 3} {\"p\": 4, \"q\": 5} 0");
}

TEST(ChatTemplate, SplitTakesMaxsplit) {
    // V4.1 splits a tool name once on "::" (`name.split("::", 1)`).
    std::string tmpl =
        "{{ 'a::b::c'.split('::', 1) | tojson }} {{ 'a::b::c'.split('::') | length }} "
        "{{ 'abc'.split('::', 1) | tojson }} {{ 'a,b'.split(',', 0) | tojson }}";
    ChatTemplate ct(tmpl);
    EXPECT_EQ(ct.apply({{"user", "hi"}}, false),
              "[\"a\", \"b::c\"] 3 [\"abc\"] [\"a,b\"]");
}
