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
