// Gate for plan G1c: "channels split on a recorded Harmony
// stream." The three recorded streams below are verbatim text from
// openai/harmony's own docs/format.md (fetched 2026-11-19, `main` branch),
// not invented examples: the reasoning example (lines ~227-228 / 294-295),
// the tool-call example (~402) and the tool-output example (~418).

#include <gtest/gtest.h>

#include <string>

#include "csrc/server/harmony_stream.h"
#include "csrc/server/openai_schema.h"

using namespace tnd::server;

TEST(HarmonyStream, ReasoningThenFinalAnswer) {
  // "<|channel|>analysis<|message|>User asks: "What is 2 + 2?" Simple
  // arithmetic. Provide answer.<|end|>
  // <|start|>assistant<|channel|>final<|message|>2 + 2 = 4.<|return|>"
  const std::string text =
      "<|channel|>analysis<|message|>User asks: \"What is 2 + 2?\" Simple "
      "arithmetic. Provide answer.<|end|>"
      "<|start|>assistant<|channel|>final<|message|>2 + 2 = 4.<|return|>";

  HarmonyStreamSplitter splitter("assistant");
  auto msgs = splitter.split(text);

  ASSERT_EQ(msgs.size(), 2u);

  EXPECT_EQ(msgs[0].role, "assistant"); // header had none -> default role
  EXPECT_EQ(msgs[0].channel, "analysis");
  EXPECT_EQ(msgs[0].recipient, "");
  EXPECT_EQ(msgs[0].content,
            "User asks: \"What is 2 + 2?\" Simple arithmetic. Provide answer.");
  EXPECT_EQ(msgs[0].stop, "end");

  EXPECT_EQ(msgs[1].role, "assistant");
  EXPECT_EQ(msgs[1].channel, "final");
  EXPECT_EQ(msgs[1].content, "2 + 2 = 4.");
  EXPECT_EQ(msgs[1].stop, "return");
}

TEST(HarmonyStream, ContentTypeAfterTheChannelNameWithoutConstrain) {
  // The gpt-oss chat template's form for a call in the history.
  auto msgs = HarmonyStreamSplitter("assistant").split(
      "<|start|>assistant to=functions.get_weather<|channel|>commentary json"
      "<|message|>{\"city\":\"Paris\"}<|call|>");
  ASSERT_EQ(msgs.size(), 1u);
  EXPECT_EQ(msgs[0].role, "assistant");
  EXPECT_EQ(msgs[0].channel, "commentary");
  EXPECT_EQ(msgs[0].content_type, "json");
  EXPECT_EQ(msgs[0].recipient, "functions.get_weather");
  EXPECT_EQ(msgs[0].stop, "call");
}

TEST(HarmonyStream, ToolCallGoesToCommentaryWithRecipientAndType) {
  // "<|channel|>analysis<|message|>Need to use function get_weather.<|end|>
  // <|start|>assistant<|channel|>commentary to=functions.get_weather
  // <|constrain|>json<|message|>{"location":"San Francisco"}<|call|>"
  const std::string text =
      "<|channel|>analysis<|message|>Need to use function get_weather.<|end|>"
      "<|start|>assistant<|channel|>commentary to=functions.get_weather "
      "<|constrain|>json<|message|>{\"location\":\"San Francisco\"}<|call|>";

  HarmonyStreamSplitter splitter("assistant");
  auto msgs = splitter.split(text);

  ASSERT_EQ(msgs.size(), 2u);
  EXPECT_EQ(msgs[0].channel, "analysis");
  EXPECT_EQ(msgs[0].stop, "end");

  const auto &call = msgs[1];
  EXPECT_EQ(call.role, "assistant");
  EXPECT_EQ(call.channel, "commentary");
  EXPECT_EQ(call.recipient, "functions.get_weather");
  EXPECT_EQ(call.content_type, "json");
  EXPECT_EQ(call.content, "{\"location\":\"San Francisco\"}");
  EXPECT_EQ(call.stop, "call"); // a valid generation stop, per the ticket
}

TEST(HarmonyStream, ToolOutputHasNoChannelConstraint) {
  // "<|start|>functions.get_weather to=assistant<|channel|>commentary
  // <|message|>{ "temperature": 20, "sunny": true }<|end|>"
  const std::string text =
      "<|start|>functions.get_weather to=assistant<|channel|>commentary"
      "<|message|>{\"sunny\": true, \"temperature\": 20}<|end|>";

  HarmonyStreamSplitter splitter("assistant");
  auto msgs = splitter.split(text);

  ASSERT_EQ(msgs.size(), 1u);
  EXPECT_EQ(msgs[0].role, "functions.get_weather"); // the tool's own name
  EXPECT_EQ(msgs[0].recipient, "assistant");
  EXPECT_EQ(msgs[0].channel, "commentary");
  EXPECT_EQ(msgs[0].content, "{\"sunny\": true, \"temperature\": 20}");
  EXPECT_EQ(msgs[0].stop, "end"); // <|end|> ends the message, NOT the turn
}

TEST(HarmonyStream, EndDoesNotStopAndCompletedMessagesCountsOne) {
  // The ticket's own line: "<|end|> must not stop" generation. This checks
  // the splitter's half of that claim -- an `<|end|>`-terminated message is
  // complete (stop == "end"), distinct from a growing one (stop == "").
  // Whether token id 200007 itself halts the decode loop is Tokenizer's
  // concern (test_tokenizer_stop_set.cpp), not this splitter's.
  HarmonyStreamSplitter splitter("assistant");
  auto msgs =
      splitter.split("<|channel|>analysis<|message|>thinking<|end|>");
  ASSERT_EQ(msgs.size(), 1u);
  EXPECT_EQ(msgs[0].stop, "end");
}

TEST(HarmonyStream, GrowingMessageHasNoStopYet) {
  HarmonyStreamSplitter splitter("assistant");
  auto msgs = splitter.split("<|channel|>final<|message|>still generat");
  ASSERT_EQ(msgs.size(), 1u);
  EXPECT_EQ(msgs[0].channel, "final");
  EXPECT_EQ(msgs[0].content, "still generat");
  EXPECT_EQ(msgs[0].stop, "");
}

TEST(HarmonyStream, GrowingPrefixReparsesConsistently) {
  // The splitter is stateless: feeding a longer prefix of the same stream
  // must reproduce every already-closed message unchanged and extend only
  // the last one. This is the contract an incremental server caller relies
  // on (re-split on every new decoded chunk).
  const std::string whole =
      "<|channel|>analysis<|message|>step one<|end|>"
      "<|start|>assistant<|channel|>final<|message|>step two<|return|>";
  auto full = HarmonyStreamSplitter("assistant").split(whole);
  auto partial = HarmonyStreamSplitter("assistant").split(
      whole.substr(0, whole.find("<|return|>")));

  ASSERT_EQ(partial.size(), 2u);
  EXPECT_EQ(partial[0].content, full[0].content);
  EXPECT_EQ(partial[0].stop, full[0].stop);
  EXPECT_EQ(partial[1].content, "step two");
  EXPECT_EQ(partial[1].stop, ""); // not yet terminated in the shorter prefix
}

TEST(HarmonyStream, EmptyTextHasNoMessages) {
  EXPECT_TRUE(HarmonyStreamSplitter("assistant").split("").empty());
}

TEST(HarmonyStream, TextWithNoMessageMarkerHasNoMessages) {
  // A bare `<|start|>assistant` with nothing after it yet -- the header is
  // not even complete. Nothing to split out.
  EXPECT_TRUE(HarmonyStreamSplitter("assistant").split("<|start|>assistant").empty());
}


// ---- harmony_view: what the chat routes return (G1c step 3) -------------------------------------
// A gpt-oss turn as the server decodes it: the prompt ended at `<|start|>assistant`, so the reply
// starts at `<|channel|>`.
static const std::string kTurn =
    "<|channel|>analysis<|message|>User asks 2+2. Simple.<|end|>"
    "<|start|>assistant<|channel|>final<|message|>4<|return|>";

TEST(HarmonyView, AnalysisIsReasoningAndFinalIsContent) {
  const HarmonyView v = harmony_view(kTurn);
  EXPECT_EQ(v.reasoning, "User asks 2+2. Simple.");
  EXPECT_EQ(v.content, "4");
}

TEST(HarmonyView, BothChannelsOnlyGrowAsTheTurnStreamsIn) {
  // The streaming route sends the part of each channel past what it already sent; that is right
  // only if every prefix of the turn gives a prefix of the final strings.
  const HarmonyView whole = harmony_view(kTurn);
  std::string sent_r, sent_c;
  for (size_t n = 0; n <= kTurn.size(); ++n) {
    const HarmonyView v = harmony_view(kTurn.substr(0, n));
    ASSERT_EQ(whole.reasoning.compare(0, v.reasoning.size(), v.reasoning), 0) << n;
    ASSERT_EQ(whole.content.compare(0, v.content.size(), v.content), 0) << n;
    ASSERT_GE(v.reasoning.size(), sent_r.size()) << n;
    ASSERT_GE(v.content.size(), sent_c.size()) << n;
    sent_r = v.reasoning;
    sent_c = v.content;
  }
  EXPECT_EQ(sent_r, whole.reasoning);
  EXPECT_EQ(sent_c, whole.content);
}

TEST(HarmonyView, ChunkAndResponseCarryReasoningOnlyWhenThereIsSome) {
  ChatCompletionChunk plain = ChatCompletionChunk::delta("id", "m", "hi", 0);
  EXPECT_EQ(plain.to_json()["choices"][0]["delta"], nlohmann::json({{"content", "hi"}}));
  ChatCompletionChunk thinking = ChatCompletionChunk::delta("id", "m", "", 0);
  thinking.reasoning = "hmm";
  EXPECT_EQ(thinking.to_json()["choices"][0]["delta"], nlohmann::json({{"reasoning_content", "hmm"}}));
  const nlohmann::json full = full_chat_response("id", "m", "4", "stop", 3, 5, -1, "User asks 2+2.");
  EXPECT_EQ(full["choices"][0]["message"]["content"], "4");
  EXPECT_EQ(full["choices"][0]["message"]["reasoning_content"], "User asks 2+2.");
  EXPECT_FALSE(full_chat_response("id", "m", "4", "stop", 3, 5)["choices"][0]["message"].contains(
      "reasoning_content"));
}
