#include <gtest/gtest.h>

#include "csrc/server/openai_schema.h"

using namespace tnd::server;

TEST(Schema, ChatRequestParsesAndMapsSamplingParams) {
    auto req = ChatCompletionRequest::from_json(R"({
        "model":"m","messages":[{"role":"user","content":"hi"}],
        "stream":true,"temperature":0.7,"top_p":0.9,"max_tokens":16,
        "frequency_penalty":0.5,"stop":["</s>","\n\n"],"seed":42})");
    EXPECT_TRUE(req.stream);
    ASSERT_EQ(req.messages.size(), 1u);
    EXPECT_EQ(req.messages[0].role, "user");
    EXPECT_EQ(req.messages[0].content, "hi");
    auto sp = req.to_sampling_params();
    EXPECT_FLOAT_EQ(sp.temperature, 0.7f);
    EXPECT_FLOAT_EQ(sp.top_p, 0.9f);
    EXPECT_EQ(sp.max_new_tokens, 16);
    EXPECT_FLOAT_EQ(sp.frequency_penalty, 0.5f);
    EXPECT_EQ(sp.seed, 42);
    EXPECT_TRUE(sp.penalties_active());
    ASSERT_EQ(req.stop.size(), 2u);   // stop STRINGS retained for the detokenizer
    EXPECT_EQ(req.stop[0], "</s>");
    EXPECT_EQ(req.stop[1], "\n\n");
    // The output limit maps only when it is at least 1 (OutputLimitBelowOneIsRefused has every case).
    EXPECT_THROW(ChatCompletionRequest::from_json(R"({"model":"m","messages":[],"max_tokens":-5})"), std::exception);
    EXPECT_THROW(ChatCompletionRequest::from_json(R"({"model":"m","messages":[],"max_completion_tokens":0})"), std::exception);
    EXPECT_THROW(CompletionRequest::from_json(R"({"prompt":"x","max_tokens":2.5})"), std::exception);
    EXPECT_EQ(CompletionRequest::from_json(R"({"prompt":"x","max_tokens":16.0})").sampling.max_new_tokens, 16);
}

TEST(Schema, ChatRequestDefaultsWhenFieldsOmitted) {
    auto req = ChatCompletionRequest::from_json(
        R"({"model":"m","messages":[{"role":"user","content":"x"}]})");
    auto sp = req.to_sampling_params();
    EXPECT_FALSE(req.stream);
    EXPECT_FLOAT_EQ(sp.temperature, 1.0f);
    EXPECT_FLOAT_EQ(sp.top_p, 1.0f);
    EXPECT_EQ(sp.top_k, -1);
    EXPECT_EQ(sp.max_new_tokens, 128);
    EXPECT_EQ(sp.seed, -1);
    EXPECT_FALSE(sp.penalties_active());
    EXPECT_TRUE(req.stop.empty());
}

TEST(Schema, StopAcceptsBareString) {
    auto req = ChatCompletionRequest::from_json(
        R"({"model":"m","messages":[],"stop":"END"})");
    ASSERT_EQ(req.stop.size(), 1u);
    EXPECT_EQ(req.stop[0], "END");
}

TEST(Schema, MaxCompletionTokensWinsOverMaxTokens) {
    auto req = ChatCompletionRequest::from_json(
        R"({"model":"m","messages":[],"max_tokens":10,"max_completion_tokens":99})");
    EXPECT_EQ(req.to_sampling_params().max_new_tokens, 99);
}

TEST(Schema, StreamingChunkSerialization) {
    auto chunk = ChatCompletionChunk::delta("cmpl-1", "m", " world", /*index=*/0);
    auto j = chunk.to_json();
    EXPECT_EQ(j["object"], "chat.completion.chunk");
    EXPECT_EQ(j["choices"][0]["delta"]["content"], " world");
    EXPECT_TRUE(j["choices"][0]["finish_reason"].is_null());
}

TEST(Schema, FinalChunkHasFinishReasonAndEmptyDelta) {
    auto chunk = ChatCompletionChunk::final_("cmpl-1", "m", "stop", 0);
    auto j = chunk.to_json();
    EXPECT_EQ(j["choices"][0]["finish_reason"], "stop");
    EXPECT_TRUE(j["choices"][0]["delta"].empty());
}

TEST(Schema, ErrorShapeMatchesOpenAI) {
    auto j = error_json("bad", "invalid_request_error");
    EXPECT_EQ(j["error"]["message"], "bad");
    EXPECT_EQ(j["error"]["type"], "invalid_request_error");
}

TEST(Schema, ModelsListShape) {
    auto j = models_json("Qwen/Qwen2.5-1.5B-Instruct");
    EXPECT_EQ(j["object"], "list");
    ASSERT_EQ(j["data"].size(), 1u);
    EXPECT_EQ(j["data"][0]["id"], "Qwen/Qwen2.5-1.5B-Instruct");
    EXPECT_EQ(j["data"][0]["object"], "model");
    EXPECT_EQ(j["data"][0]["owned_by"], "tnd");
}

TEST(Schema, FullChatResponseShape) {
    auto j = full_chat_response("id1", "m", "hello there", "stop", 5, 2);
    EXPECT_EQ(j["object"], "chat.completion");
    EXPECT_EQ(j["choices"][0]["message"]["role"], "assistant");
    EXPECT_EQ(j["choices"][0]["message"]["content"], "hello there");
    EXPECT_EQ(j["choices"][0]["finish_reason"], "stop");
    EXPECT_EQ(j["usage"]["total_tokens"], 7);
}

TEST(Schema, CompletionRequestParsesPrompt) {
    auto req = CompletionRequest::from_json(
        R"({"model":"m","prompt":"once upon","max_tokens":8})");
    EXPECT_EQ(req.prompt, "once upon");
    EXPECT_EQ(req.to_sampling_params().max_new_tokens, 8);
    EXPECT_TRUE(req.to_sampling_params().skip_special_tokens);  // omitted: vLLM's default
    auto keep = CompletionRequest::from_json(
        R"({"prompt":"x","skip_special_tokens":false})");
    EXPECT_FALSE(keep.to_sampling_params().skip_special_tokens);
}

// A token-id prompt (OpenAI and vLLM accept both forms) reaches the engine as
// ids. Before this, it parsed to an empty prompt that was never answered.
TEST(Schema, CompletionRequestParsesTokenIdPrompt) {
    auto flat = CompletionRequest::from_json(R"({"prompt":[1000,1001,7]})");
    ASSERT_TRUE(flat.has_prompt_token_ids);
    EXPECT_EQ(flat.prompt_token_ids, (std::vector<int32_t>{1000, 1001, 7}));
    auto nested = CompletionRequest::from_json(R"({"prompt":[[5,6]]})");
    ASSERT_TRUE(nested.has_prompt_token_ids);
    EXPECT_EQ(nested.prompt_token_ids, (std::vector<int32_t>{5, 6}));
    EXPECT_FALSE(CompletionRequest::from_json(R"({"prompt":"x"})").has_prompt_token_ids);
}

TEST(Schema, CompletionRequestRefusesAMalformedPrompt) {
    for (const char* body : {R"({})", R"({"prompt":null})", R"({"prompt":[]})", R"({"prompt":5})",
                             R"({"prompt":[1,-2]})", R"({"prompt":[1,2.5]})", R"({"prompt":[1,"a"]})",
                             R"({"prompt":[1,4294967296]})", R"({"prompt":["a","b"]})",
                             R"({"prompt":[[1],[2]]})"})
        EXPECT_THROW(CompletionRequest::from_json(body), std::invalid_argument) << body;
}

// --- stream_options.include_usage -----------------------------------------
// The versus harness needs an authoritative token count; without this the only
// number available to a streaming client is the SSE chunk count, which
// under-counts every token whose bytes the detokenizer held back.

TEST(Schema, ChatRequestParsesIncludeUsage) {
    auto on = ChatCompletionRequest::from_json(R"({
        "model":"m","messages":[{"role":"user","content":"hi"}],
        "stream":true,"stream_options":{"include_usage":true}})");
    EXPECT_TRUE(on.include_usage);

    // Absent stream_options, absent flag, and an explicit false all mean off.
    auto off = ChatCompletionRequest::from_json(R"({
        "model":"m","messages":[{"role":"user","content":"hi"}],"stream":true})");
    EXPECT_FALSE(off.include_usage);
    auto empty = ChatCompletionRequest::from_json(R"({
        "model":"m","messages":[],"stream":true,"stream_options":{}})");
    EXPECT_FALSE(empty.include_usage);
    auto explicit_off = ChatCompletionRequest::from_json(R"({
        "model":"m","messages":[],"stream":true,
        "stream_options":{"include_usage":false}})");
    EXPECT_FALSE(explicit_off.include_usage);
}

TEST(Schema, CompletionRequestParsesIncludeUsage) {
    auto on = CompletionRequest::from_json(R"({
        "model":"m","prompt":"hi","stream":true,
        "stream_options":{"include_usage":true}})");
    EXPECT_TRUE(on.include_usage);
    auto off = CompletionRequest::from_json(
        R"({"model":"m","prompt":"hi","stream":true})");
    EXPECT_FALSE(off.include_usage);
}

// --- checkpoint sampling defaults ------------------------------------------
// The two-argument from_json supplies the value for every sampling field the
// body omits. What has to hold is that "omitted" and "sent at the protocol
// default" stay distinguishable — resolving after the parse cannot do that,
// which is why the defaults go in as the fallback instead.

namespace {
ServerSamplingParams checkpoint_defaults() {
    ServerSamplingParams d;
    d.temperature = 0.6f;
    d.top_p = 0.95f;
    d.top_k = 20;
    d.min_p = 0.05f;
    d.repetition_penalty = 1.1f;
    return d;
}
}  // namespace

TEST(SchemaDefaults, OmittedFieldsTakeTheCheckpointValue) {
    auto req = ChatCompletionRequest::from_json(
        R"({"model":"m","messages":[{"role":"user","content":"hi"}]})",
        checkpoint_defaults());
    auto sp = req.to_sampling_params();
    EXPECT_FLOAT_EQ(sp.temperature, 0.6f);
    EXPECT_FLOAT_EQ(sp.top_p, 0.95f);
    EXPECT_EQ(sp.top_k, 20);
    EXPECT_FLOAT_EQ(sp.min_p, 0.05f);
    EXPECT_FLOAT_EQ(sp.repetition_penalty, 1.1f);
}

TEST(SchemaDefaults, ExplicitValueWinsEvenAtTheProtocolDefault) {
    // The whole point of the design: 1.0 is the protocol constant, so a
    // resolver running after the parse would read this request as "omitted"
    // and serve the checkpoint's 0.6 instead.
    auto req = ChatCompletionRequest::from_json(
        R"({"model":"m","messages":[],"temperature":1.0})",
        checkpoint_defaults());
    EXPECT_FLOAT_EQ(req.to_sampling_params().temperature, 1.0f);
}

TEST(SchemaDefaults, ExplicitValueWinsAtAnyValue) {
    auto req = ChatCompletionRequest::from_json(
        R"({"model":"m","messages":[],"temperature":0.9})",
        checkpoint_defaults());
    EXPECT_FLOAT_EQ(req.to_sampling_params().temperature, 0.9f);
}

TEST(SchemaDefaults, FieldsResolveIndependently) {
    // Sending temperature does not shield the other four. This is what makes a
    // checkpoint repetition_penalty reach a request that asked for greedy.
    auto req = ChatCompletionRequest::from_json(
        R"({"model":"m","messages":[],"temperature":0.0})",
        checkpoint_defaults());
    auto sp = req.to_sampling_params();
    EXPECT_FLOAT_EQ(sp.temperature, 0.0f);
    EXPECT_FLOAT_EQ(sp.repetition_penalty, 1.1f);
    EXPECT_EQ(sp.top_k, 20);
}

TEST(SchemaDefaults, NullIsTreatedAsAbsent) {
    // `is_number()` rejects null, so an explicit null takes the checkpoint
    // value rather than a zero. Pinned deliberately: it is the behaviour a
    // client library that serializes unset fields as null will hit.
    auto req = ChatCompletionRequest::from_json(
        R"({"model":"m","messages":[],"temperature":null})",
        checkpoint_defaults());
    EXPECT_FLOAT_EQ(req.to_sampling_params().temperature, 0.6f);
}

TEST(SchemaDefaults, PenaltiesHFDoesNotSerializeKeepTheirLiterals) {
    // frequency_penalty / presence_penalty are not in generation_config.json,
    // so the defaults struct must not be able to move them.
    ServerSamplingParams d = checkpoint_defaults();
    d.frequency_penalty = 0.7f;
    d.presence_penalty = 0.7f;
    auto req = ChatCompletionRequest::from_json(
        R"({"model":"m","messages":[]})", d);
    auto sp = req.to_sampling_params();
    EXPECT_FLOAT_EQ(sp.frequency_penalty, 0.0f);
    EXPECT_FLOAT_EQ(sp.presence_penalty, 0.0f);
}

TEST(SchemaDefaults, CompletionsBehavesIdentically) {
    auto omitted = CompletionRequest::from_json(
        R"({"model":"m","prompt":"hi"})", checkpoint_defaults());
    EXPECT_FLOAT_EQ(omitted.to_sampling_params().temperature, 0.6f);
    EXPECT_EQ(omitted.to_sampling_params().top_k, 20);

    auto explicit_one = CompletionRequest::from_json(
        R"({"model":"m","prompt":"hi","temperature":1.0})",
        checkpoint_defaults());
    EXPECT_FLOAT_EQ(explicit_one.to_sampling_params().temperature, 1.0f);
}

TEST(SchemaDefaults, OneArgumentFormIsUnchanged) {
    auto chat = ChatCompletionRequest::from_json(
        R"({"model":"m","messages":[]})");
    auto sp = chat.to_sampling_params();
    EXPECT_FLOAT_EQ(sp.temperature, 1.0f);
    EXPECT_FLOAT_EQ(sp.top_p, 1.0f);
    EXPECT_EQ(sp.top_k, -1);
    EXPECT_FLOAT_EQ(sp.min_p, 0.0f);
    EXPECT_FLOAT_EQ(sp.repetition_penalty, 1.0f);

    auto comp = CompletionRequest::from_json(R"({"model":"m","prompt":"hi"})");
    EXPECT_FLOAT_EQ(comp.to_sampling_params().temperature, 1.0f);
}

// usage.prompt_tokens_details.cached_tokens appears only when the count is
// known (session-router plan row 3); unknown keeps the old three fields.
TEST(Schema, UsageReportsCachedTokensOnlyWhenKnown) {
    for (const auto& u : {usage_chunk_json("id", "m", "text_completion", 40, 2)["usage"],
                          full_chat_response("id", "m", "t", "stop", 40, 2)["usage"],
                          full_completion_response("id", "m", "t", "stop", 40, 2)["usage"]}) {
        EXPECT_FALSE(u.contains("prompt_tokens_details"));
        EXPECT_EQ(u.size(), 3u);
    }
    for (const auto& u : {usage_chunk_json("id", "m", "text_completion", 40, 2, 32)["usage"],
                          full_chat_response("id", "m", "t", "stop", 40, 2, 32)["usage"],
                          full_completion_response("id", "m", "t", "stop", 40, 2, 32)["usage"]}) {
        EXPECT_EQ(u["prompt_tokens_details"]["cached_tokens"], 32);
        EXPECT_EQ(u["total_tokens"], 42);
    }
    // Never more than the prompt.
    EXPECT_EQ(usage_chunk_json("id", "m", "x", 10, 1, 64)["usage"]["prompt_tokens_details"]["cached_tokens"], 10);
}

TEST(Schema, UsageChunkHasEmptyChoicesAndSummedTotal) {
    auto j = usage_chunk_json("id-1", "m", "chat.completion.chunk", 11, 7);
    EXPECT_EQ(j["object"], "chat.completion.chunk");
    // Empty choices is the part that trips clients: anything that skips
    // chunks with no delta content must read usage BEFORE that skip.
    ASSERT_TRUE(j["choices"].is_array());
    EXPECT_TRUE(j["choices"].empty());
    EXPECT_EQ(j["usage"]["prompt_tokens"], 11);
    EXPECT_EQ(j["usage"]["completion_tokens"], 7);
    EXPECT_EQ(j["usage"]["total_tokens"], 18);
}

// --- Structured output: response_format and structured_outputs ----
// The accepted shapes are vLLM's.

namespace {
GrammarSpec chat_grammar(const std::string& extra) {
    return ChatCompletionRequest::from_json(
        R"({"model":"m","messages":[{"role":"user","content":"x"}],)" + extra + "}").grammar;
}
GrammarSpec completion_grammar(const std::string& extra) {
    return CompletionRequest::from_json(R"({"model":"m","prompt":"x",)" + extra + "}").grammar;
}
using K = GrammarSpec::Kind;
}  // namespace

TEST(SchemaGrammar, NoFieldAndTextMeanNoConstraint) {
    EXPECT_FALSE(ChatCompletionRequest::from_json(
        R"({"model":"m","messages":[]})").grammar.active());
    EXPECT_FALSE(chat_grammar(R"("response_format":{"type":"text"})").active());
    EXPECT_FALSE(chat_grammar(R"("response_format":null)").active());
    EXPECT_FALSE(completion_grammar(R"("structured_outputs":null)").active());
}

TEST(SchemaGrammar, EachAcceptedShapeOnBothEndpoints) {
    for (auto parse : {&chat_grammar, &completion_grammar}) {
        GrammarSpec g = parse(R"("response_format":{"type":"json_object"})");
        EXPECT_EQ(g.kind, K::kJsonObject);

        g = parse(R"("response_format":{"type":"json_schema","json_schema":
            {"name":"n","strict":true,"description":"d",
             "schema":{"type":"object","properties":{"a":{"type":"integer"}}}}})");
        EXPECT_EQ(g.kind, K::kJsonSchema);
        EXPECT_EQ(nlohmann::json::parse(g.text)["properties"]["a"]["type"], "integer");

        g = parse(R"("structured_outputs":{"json":{"type":"object"}})");
        EXPECT_EQ(g.kind, K::kJsonSchema);
        EXPECT_EQ(nlohmann::json::parse(g.text)["type"], "object");

        g = parse(R"("structured_outputs":{"json":"{\"type\":\"string\"}"})");
        EXPECT_EQ(g.kind, K::kJsonSchema);
        EXPECT_EQ(g.text, R"({"type":"string"})");

        g = parse(R"("structured_outputs":{"regex":"a+b"})");
        EXPECT_EQ(g.kind, K::kRegex);
        EXPECT_EQ(g.text, "a+b");

        g = parse(R"("structured_outputs":{"grammar":"root ::= \"x\""})");
        EXPECT_EQ(g.kind, K::kEbnf);
        EXPECT_EQ(g.text, "root ::= \"x\"");

        g = parse(R"("structured_outputs":{"choice":["yes","no"]})");
        EXPECT_EQ(g.kind, K::kChoice);
        EXPECT_EQ(nlohmann::json::parse(g.text).size(), 2u);

        g = parse(R"("structured_outputs":{"json_object":true})");
        EXPECT_EQ(g.kind, K::kJsonObject);

        // vLLM: response_format "text" leaves structured_outputs standing.
        g = parse(R"("response_format":{"type":"text"},"structured_outputs":{"regex":"a"})");
        EXPECT_EQ(g.kind, K::kRegex);
    }
}

TEST(SchemaGrammar, EachMalformedShapeThrows) {
    const char* bad[] = {
        R"("response_format":"json_object")",
        R"("response_format":{})",
        R"("response_format":{"type":7})",
        R"("response_format":{"type":"yaml"})",
        R"("response_format":{"type":"structural_tag","format":{}})",
        R"("response_format":{"type":"json_schema"})",
        R"("response_format":{"type":"json_schema","json_schema":null})",
        R"("response_format":{"type":"json_schema","json_schema":"x"})",
        R"("response_format":{"type":"json_schema","json_schema":{"schema":{}}})",
        R"("response_format":{"type":"json_schema","json_schema":{"name":"n"}})",
        R"("response_format":{"type":"json_schema","json_schema":{"name":"n","schema":"s"}})",
        R"("response_format":{"type":"json_schema","json_schema":{"name":"n","schema":{},"strict":"y"}})",
        R"("structured_outputs":"json")",
        R"("structured_outputs":{})",
        R"("structured_outputs":{"json":7})",
        R"("structured_outputs":{"json":"{not json"})",
        R"("structured_outputs":{"regex":7})",
        R"("structured_outputs":{"grammar":["root"]})",
        R"("structured_outputs":{"choice":[]})",
        R"("structured_outputs":{"choice":["a",1]})",
        R"("structured_outputs":{"json_object":false})",
        R"("structured_outputs":{"regex":"a","choice":["a"]})",
        R"("structured_outputs":{"regex":"a","structural_tag":"{}"})",
        R"("structured_outputs":{"regex":"a","whitespace_pattern":" "})",
        R"("structured_outputs":{"json":{},"disable_any_whitespace":true})",
        R"("structured_outputs":{"json":{},"disable_additional_properties":true})",
        R"("response_format":{"type":"json_object"},"structured_outputs":{"regex":"a"})",
    };
    for (const char* b : bad) {
        EXPECT_THROW(chat_grammar(b), std::exception) << b;
        EXPECT_THROW(completion_grammar(b), std::exception) << b;
    }
}

// vLLM lays response_format over structured_outputs and then counts. The same
// kind in both is one constraint, and response_format's value is the one used.
TEST(SchemaGrammar, ResponseFormatReplacesTheSameKindInStructuredOutputs) {
    using K = GrammarSpec::Kind;
    GrammarSpec g = chat_grammar(
        R"("structured_outputs":{"json":{"type":"string"}},)"
        R"("response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object"}}})");
    EXPECT_EQ(g.kind, K::kJsonSchema);
    EXPECT_EQ(nlohmann::json::parse(g.text), nlohmann::json::parse(R"({"type":"object"})"));
    g = completion_grammar(
        R"("structured_outputs":{"json_object":true},"response_format":{"type":"json_object"})");
    EXPECT_EQ(g.kind, K::kJsonObject);
    // Different kinds are two constraints: 400.
    EXPECT_THROW(chat_grammar(R"("structured_outputs":{"json":{"type":"object"}},)"
                              R"("response_format":{"type":"json_object"})"),
                 std::exception);
}

// vLLM main removed guided_*: it ignores them and answers 200. So does TND.
TEST(SchemaGrammar, RemovedGuidedFieldsAreIgnored) {
    EXPECT_FALSE(chat_grammar(R"("guided_json":{"type":"object"})").active());
    EXPECT_FALSE(completion_grammar(R"("guided_regex":"a+")").active());
}

// The grammar is not a sampling setting: two requests that differ only in it
// share a cohort (ServeLoop::same_batch_sampling compares ServerSamplingParams).
TEST(SchemaGrammar, TheGrammarIsNotPartOfTheSamplingParams) {
    auto a = ChatCompletionRequest::from_json(R"({"model":"m","messages":[]})");
    auto b = ChatCompletionRequest::from_json(
        R"({"model":"m","messages":[],"response_format":{"type":"json_object"}})");
    EXPECT_FLOAT_EQ(a.sampling.temperature, b.sampling.temperature);
    EXPECT_EQ(a.sampling.max_new_tokens, b.sampling.max_new_tokens);
    EXPECT_TRUE(b.grammar.active());
}

// vLLM's request `priority`: an int32 integer, 0 when absent or null;
// a negative value is clamped to 0 (a client may only lower its own priority);
// anything else is refused (the handler answers 400 for a throw here).
TEST(Schema, RequestPriorityParsesOrRefuses) {
    const std::string chat = R"("model":"m","messages":[{"role":"user","content":"hi"}])";
    EXPECT_EQ(ChatCompletionRequest::from_json("{" + chat + "}").priority, 0);
    EXPECT_EQ(ChatCompletionRequest::from_json("{" + chat + R"(,"priority":null})").priority, 0);
    EXPECT_EQ(ChatCompletionRequest::from_json("{" + chat + R"(,"priority":-3})").priority, 0);
    EXPECT_EQ(CompletionRequest::from_json(R"({"prompt":"x","priority":-2147483648})").priority, 0);
    EXPECT_EQ(CompletionRequest::from_json(R"({"prompt":"x","priority":12})").priority, 12);
    EXPECT_EQ(CompletionRequest::from_json(R"({"prompt":"x","priority":2147483647})").priority,
              2147483647);
    EXPECT_THROW(ChatCompletionRequest::from_json("{" + chat + R"(,"priority":1.5})"),
                 std::exception);
    EXPECT_THROW(ChatCompletionRequest::from_json("{" + chat + R"(,"priority":"high"})"),
                 std::exception);
    EXPECT_THROW(CompletionRequest::from_json(R"({"prompt":"x","priority":2147483648})"),
                 std::exception);
    EXPECT_THROW(CompletionRequest::from_json(R"({"prompt":"x","priority":-2147483649})"),
                 std::exception);
    EXPECT_THROW(CompletionRequest::from_json(R"({"prompt":"x","priority":-1.5})"),
                 std::exception);
}

// The output limit is a whole number of at least 1 on both endpoints. 0 or less
// meant "no limit of the request's own" downstream, so `"max_tokens": -5` was
// served (2026-12-09). The handler answers 400 for a throw here.
TEST(Schema, OutputLimitBelowOneIsRefused) {
    const std::string chat = R"("model":"m","messages":[{"role":"user","content":"hi"}])";
    for (const char* k : {"max_tokens", "max_completion_tokens"}) {
        const std::string key = std::string(",\"") + k + "\":";
        for (const char* bad : {"-5", "0", "-0.5", "2.5", "-2147483649"}) {
            EXPECT_THROW(ChatCompletionRequest::from_json("{" + chat + key + bad + "}"),
                         std::exception) << k << "=" << bad;
            EXPECT_THROW(CompletionRequest::from_json("{\"prompt\":\"x\"" + key + bad + "}"),
                         std::exception) << k << "=" << bad;
        }
        EXPECT_EQ(ChatCompletionRequest::from_json("{" + chat + key + "1}").sampling.max_new_tokens, 1);
        EXPECT_EQ(ChatCompletionRequest::from_json("{" + chat + key + "16.0}").sampling.max_new_tokens, 16);
        EXPECT_EQ(CompletionRequest::from_json("{\"prompt\":\"x\"" + key + "4294967296}").sampling.max_new_tokens,
                  2147483647);
        // null stays "absent": the default applies.
        EXPECT_EQ(ChatCompletionRequest::from_json("{" + chat + key + "null}").sampling.max_new_tokens,
                  ChatCompletionRequest::from_json("{" + chat + "}").sampling.max_new_tokens);
    }
    // max_completion_tokens wins, so a max_tokens it hides is not read.
    EXPECT_EQ(ChatCompletionRequest::from_json("{" + chat + R"(,"max_tokens":-5,"max_completion_tokens":7})")
                  .sampling.max_new_tokens, 7);
}

// --- Nesting bounds on client JSON (review of PR #1052, 2026-11-28) ----------
// openai_schema.h: depth counts nested arrays and objects, the root included.

TEST(Schema, JsonNestingDepthCountsArraysAndObjectsOutsideStrings) {
    EXPECT_EQ(json_nesting_depth(""), 0u);
    EXPECT_EQ(json_nesting_depth("42"), 0u);
    EXPECT_EQ(json_nesting_depth(R"({"type":"string"})"), 1u);
    EXPECT_EQ(json_nesting_depth(R"({"items":{"type":"string"}})"), 2u);
    EXPECT_EQ(json_nesting_depth("[[1],[[2]],[]]"), 3u);
    EXPECT_EQ(json_nesting_depth(R"({"a":"[[[{{{","b":"x\"[[[y"})"), 1u)
        << "brackets inside a string, and after an escaped quote, do not count";
    EXPECT_EQ(json_nesting_depth(R"({"a":"\\"}[[)"), 2u)
        << "an escaped backslash ends with the string; what follows counts";
    EXPECT_EQ(json_nesting_depth("]]][["), 2u) << "a stray closer never goes below zero";
    const std::string deep(1000000, '[');
    EXPECT_EQ(json_nesting_depth(deep), 1000000u);
    EXPECT_EQ(json_nesting_depth(deep, 128), 129u) << "it stops once past the bound";
}

// A body past kMaxRequestJsonDepth is refused before json::parse, on both
// endpoints, so no recursive step after the parse ever sees it.
TEST(Schema, ARequestBodyNestedPastTheBoundIsRefusedBeforeItIsParsed) {
    // The body object is level 1, so k brackets inside it make k + 1.
    auto chat_with = [](size_t k) {
        return R"({"model":"m","messages":[],"x":)" + std::string(k, '[') +
               std::string(k, ']') + "}";
    };
    auto completion_with = [](size_t k) {
        return R"({"prompt":"p","x":)" + std::string(k, '[') + std::string(k, ']') + "}";
    };
    EXPECT_NO_THROW(ChatCompletionRequest::from_json(chat_with(kMaxRequestJsonDepth - 1)));
    EXPECT_NO_THROW(CompletionRequest::from_json(completion_with(kMaxRequestJsonDepth - 1)));
    EXPECT_THROW(ChatCompletionRequest::from_json(chat_with(kMaxRequestJsonDepth)),
                 std::invalid_argument);
    EXPECT_THROW(CompletionRequest::from_json(completion_with(kMaxRequestJsonDepth)),
                 std::invalid_argument);

    // Two million levels: nlohmann's dump() and copy recurse once per level, so
    // this body would overflow a worker's stack if it were ever parsed.
    const std::string huge = R"({"prompt":"p","x":)" + std::string(2000000, '[') + "}";
    try {
        CompletionRequest::from_json(huge);
        FAIL() << "a body two million levels deep was accepted";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("the request body nests JSON arrays and objects more "
                                             "than " + std::to_string(kMaxRequestJsonDepth)),
                  std::string::npos)
            << e.what();
    }
}

// An assistant tool call's `arguments` string is parsed as JSON too, then
// rendered by the chat template: the same bound applies to it.
TEST(Schema, AToolCallArgumentsStringNestedPastTheBoundIsRefused) {
    auto body_with = [](size_t k) {
        return R"({"model":"m","messages":[{"role":"assistant","content":null,"tool_calls":)"
               R"([{"id":"c","type":"function","function":{"name":"f","arguments":")" +
               std::string(k, '[') + std::string(k, ']') + R"("}}]}]})";
    };
    EXPECT_NO_THROW(ChatCompletionRequest::from_json(body_with(kMaxRequestJsonDepth)));
    EXPECT_THROW(ChatCompletionRequest::from_json(body_with(kMaxRequestJsonDepth + 1)),
                 std::invalid_argument);
}
