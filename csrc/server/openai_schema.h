#ifndef TND_SERVER_OPENAI_SCHEMA_H
#define TND_SERVER_OPENAI_SCHEMA_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace tnd {
namespace server {

// ---- Nesting bounds on client JSON (review of PR #1052, 2026-11-28) ---------
//
// Depth is the longest chain of nested JSON arrays and objects, the root
// included: `{"type":"string"}` is 1 deep, `{"items":{"type":"string"}}` is 2.
//
// kMaxSchemaJsonDepth: the deepest JSON schema GrammarCompilerService compiles.
// XGrammar's compile time grows faster than the square of this depth, and a
// compile holds one of a few compile slots (grammar_compiler.h) while it runs,
// so deep schemas stall every other grammar request. Measured on XGrammar v0.2.0 and Qwen2.5's 152,064-token
// vocabulary (session log 2026-11-28-grammar-nesting-bound): an array schema
// 65 deep compiles in 57 ms, 129 deep in 204 ms, 257 deep in 991 ms and 513 deep
// in 7.3 s; a trivial schema takes 31 ms. 64 is vLLM's own bound
// (MAX_STRUCTURED_OUTPUT_JSON_NESTING, vllm/sampling_params.py), counted the same
// way, so every schema vLLM compiles is compiled here. OpenAI documents 10
// levels of nesting for Structured Outputs. On XGrammar v0.2.9 (pinned since
// 2026-11-28) the 64-deep array schema compiles in 47.5 ms. Re-measured on v0.2.9
// 2026-11-29 (session log 2026-11-29-grammar-unsupported-keywords; a synthetic
// 152,064-token vocabulary, one thread, 4-core shared host): nested arrays 8 / 16
// / 32 / 64 / 128 / 256 / 500 deep compile in 25.5 / 16.5 / 19.5 / 29.4 / 111.7 /
// 738.1 / 5,542.7 ms, nested objects in 18.0 / 18.6 / 19.3 / 30.1 / 61.7 / 239.3
// / 1,455.8 ms. Rule: the bound is the deepest power of two whose slowest shape
// stays within 2x the cost of a trivial schema (about 30 ms against 16-25 ms);
// one doubling more costs 3.8x (111.7 ms), and it equals vLLM's bound.
inline constexpr size_t kMaxSchemaJsonDepth = 64;

// kMaxRequestJsonDepth: the deepest request body, and the deepest assistant
// tool-call `arguments` string, the server parses. nlohmann::json parses and
// destroys without recursion, but dump(), the copy constructor and the chat
// template renderer recurse once per level, so an unbounded body could overflow
// an HTTP worker's stack. Twice the schema bound: a request wraps at most 5
// levels around the schema it carries (tools[].function.parameters under a
// forced tool choice), so every schema the compiler accepts fits.
inline constexpr size_t kMaxRequestJsonDepth = 2 * kMaxSchemaJsonDepth;

// The depth of `text` as above, counted byte by byte outside JSON strings. Once
// the depth passes `stop_above` it stops and returns stop_above + 1. No
// allocation and no recursion, so it is safe on any input, and it runs before
// the parser. Malformed JSON still gets a number; the parser rejects it later.
size_t json_nesting_depth(std::string_view text, size_t stop_above = SIZE_MAX) noexcept;

// Decoupled from python/tnd/sampler.py SamplingParams — the forward bridge
// translates this into the Python object. Field names/defaults mirror
// SamplingParams (sampler.py:159-193).
struct ServerSamplingParams {
    float temperature = 1.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int   top_k = -1;                  // -1 => disabled
    float repetition_penalty = 1.0f;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    int   max_new_tokens = 128;        // per-request, NOT part of the cohort key
    int   min_tokens = 0;              // 0 => off; else EOS finish suppressed below this floor
    long  seed = -1;                   // -1 => unseeded; per-row, NOT part of cohort key
    int   logprobs = 0;                // 0 => off; else top-N logprobs
    bool  ignore_eos = false;          // bench-only — never retire on EOS (full-length decode)
    // Drop special tokens from the returned text. vLLM's field name and default
    // (true). The gpt-oss chat handler sets it false: it splits the reply on
    // Harmony's `<|channel|>` / `<|message|>` markers (harmony_view). On
    // /v1/completions a gpt-oss reply kept `<|channel|>analysis<|message|>`, and
    // the gpt-oss chat template raises on that text when a client sends it
    // back as an assistant turn.
    bool  skip_special_tokens = true;

    // Penalties active => the driver must supply per-request output-token history
    // to the forward callback (model_runner.py:195).
    bool penalties_active() const {
        return repetition_penalty != 1.0f || frequency_penalty != 0.0f ||
               presence_penalty != 0.0f;
    }

    // Why this request takes no draft on a server that runs speculative decoding, or
    // nullptr when it may draft.
    //
    // When `allow_non_greedy_verify` is false (raw-argmax verify only), a verify
    // row accepts against the main model's argmax without temperature scaling, so
    // only a greedy request with no penalty and no logprobs may draft.
    //
    // When `allow_non_greedy_verify` is true (lossless one-hot rejection sampling,
    // csrc/sampling/spec_verify.cu / python/tnd/speculative.py), any non-negative
    // temperature (with top_k, top_p, min_p) verifies exactly against the target
    // distribution without draft probability tensors; only penalties and logprobs
    // still run with K = 0.
    const char *no_draft_reason(bool allow_non_greedy_verify = false) const {
        if (allow_non_greedy_verify) {
            if (temperature < 0.0f) return "its temperature is negative";
        } else {
            if (temperature != 0.0f) return "its temperature is not 0";
        }
        if (penalties_active()) return "it has a repetition, frequency or presence penalty";
        if (logprobs != 0) return "it asks for logprobs";
        return nullptr;
    }
};

// Structured output: what the client asked the reply to be constrained by.
// Filled by from_json from `response_format` and from vLLM's
// `structured_outputs`. It is a member of the request, not of
// ServerSamplingParams, so the step's cohort test never compares it.
// The HTTP worker compiles it (grammar_compiler.h); kNone means no constraint.
struct GrammarSpec {
    enum class Kind {
        kNone,        // no constraint (absent, or response_format.type == "text")
        kJsonSchema,  // text = the JSON schema, serialized
        kJsonObject,  // any JSON object; text is empty
        kRegex,       // text = the pattern
        kEbnf,        // text = an EBNF grammar whose root rule is `root`
        kChoice,      // text = a JSON array of the allowed strings
    };
    Kind kind = Kind::kNone;
    std::string text;
    bool active() const { return kind != Kind::kNone; }
};

// `tool_choice`, after vLLM's defaulting (check_tool_usage in
// vllm/entrypoints/openai/chat_completion/protocol.py): absent means kAuto when
// the request has tools and kNone when it has none; "auto" without tools is
// kNone.
enum class ToolChoice { kNone, kAuto, kRequired, kNamed };

struct ChatMessage {
    std::string role;
    std::string content;
    // Tool fields. All empty for a plain message, and then the chat
    // template sees {role, content} exactly as before.
    // An assistant message's `tool_calls`, as sent, except that each
    // `function.arguments` JSON string is parsed to an object (the form chat
    // templates expect; vLLM `_postprocess_messages`). Null when absent or [].
    // ordered_json keeps the client's key order for the template.
    nlohmann::ordered_json tool_calls;
    std::string tool_call_id;   // a tool message: the call it answers
    std::string name;           // optional `name`

    bool has_tool_fields() const {
        return !tool_calls.is_null() || !tool_call_id.empty() || !name.empty();
    }
};

// POST /v1/chat/completions request.
struct ChatCompletionRequest {
    std::string model;
    std::vector<ChatMessage> messages;
    // The `messages` array as sent, for a renderer that reads more than
    // role/content (DeepSeek-V4: reasoning_content, tool_calls to refuse).
    // Moved out of the parsed body, not copied. Null when the body had none.
    nlohmann::json messages_json;
    // Chat-template controls, kept raw so the renderer can refuse a wrong type:
    // the `chat_template_kwargs` object and the top-level `reasoning_effort`
    // (null when absent). The DeepSeek-V4 renderer reads both; the Jinja
    // renderer passes chat_template_kwargs to the template as variables.
    nlohmann::json chat_template_kwargs;
    nlohmann::json reasoning_effort;
    // A non-empty `tools` array was sent. The Jinja and newline-join renderers
    // ignore it, as before; the DeepSeek-V4 renderer refuses it.
    bool tools_requested = false;
    bool stream = false;
    // stream_options.include_usage — emit a terminal usage-only chunk.
    bool include_usage = false;
    std::vector<std::string> stop;     // stop STRINGS; matched during detok (§4.6)
    ServerSamplingParams sampling;     // filled by from_json (except stop)
    GrammarSpec grammar;               // response_format / structured_outputs
    // vLLM's `priority`: lower runs first; 0 when absent. A value
    // that is not an int32 integer is refused (HTTP 400); a negative one is
    // clamped to 0, so a client can only lower its own priority. Carried in
    // tnd_request_ctx.priority to the scheduler.
    int priority = 0;

    // Tool definitions: the `tools` array as sent, key order kept.
    // Null when the body has no `tools` or an empty array.
    nlohmann::ordered_json tools;
    ToolChoice tool_choice = ToolChoice::kNone;
    std::string tool_choice_name;      // the function's name when kNamed
    // vLLM's default is true; only an explicit false keeps the first call alone.
    bool parallel_tool_calls = true;

    // True when the template must render the tools and the reply is parsed for
    // tool calls. `tool_choice: "none"` renders no tools.
    bool tools_active() const {
        return !tools.is_null() && tool_choice != ToolChoice::kNone;
    }

    // from_json throws on malformed JSON and on a malformed tool shape
    // (std::invalid_argument); the handler answers HTTP 400 for both.
    // The two-argument form supplies the value for every sampling field the body
    // omits — the checkpoint's own defaults. The one-argument form is the
    // protocol default, unchanged.
    static ChatCompletionRequest from_json(const std::string& body);
    static ChatCompletionRequest from_json(const std::string& body,
                                           const ServerSamplingParams& defaults);
    ServerSamplingParams to_sampling_params() const { return sampling; }
};

// POST /v1/completions request.
struct CompletionRequest {
    std::string model;
    std::string prompt;
    // A prompt sent as token ids ("prompt": [1, 2, 3] or [[1, 2, 3]], as in the
    // OpenAI and vLLM APIs). When set, the handler submits these ids and does
    // not tokenize `prompt`.
    std::vector<int32_t> prompt_token_ids;
    bool has_prompt_token_ids = false;
    bool stream = false;
    bool include_usage = false;
    std::vector<std::string> stop;
    ServerSamplingParams sampling;
    GrammarSpec grammar;               // response_format / structured_outputs
    int priority = 0;  // as ChatCompletionRequest::priority

    static CompletionRequest from_json(const std::string& body);
    static CompletionRequest from_json(const std::string& body,
                                       const ServerSamplingParams& defaults);
    ServerSamplingParams to_sampling_params() const { return sampling; }
};

// A single SSE chunk for chat streaming.
struct ChatCompletionChunk {
    std::string id;
    std::string model;
    std::string content;
    // gpt-oss (Harmony): the analysis channel's new text. Empty for every other model, and then
    // the delta is {"content": ...} exactly as before.
    std::string reasoning;
    int index = 0;
    bool is_final = false;
    std::string finish_reason;   // set when is_final
    // A streamed tool request only; a chunk that sets none of the
    // three serialises exactly as before.
    // `role` non-empty: the stream's first chunk, delta {"role", "content": ""}
    // (vLLM chat_completion_stream_generator, first_iteration).
    std::string role;
    // null, or the `delta.tool_calls` array from ToolStream. With it the delta
    // carries `content` too: the text, or null when there is none (vLLM's
    // Hermes parser builds DeltaMessage(content=content, tool_calls=...)).
    nlohmann::json tool_calls;
    // The final chunk's delta carries `content` / `tool_calls` when they are
    // set: what the end of the stream released (vLLM sends the last delta in
    // the chunk that has the finish_reason).

    static ChatCompletionChunk delta(std::string id, std::string model,
                                     std::string content, int index);
    static ChatCompletionChunk final_(std::string id, std::string model,
                                      std::string finish_reason, int index);
    nlohmann::json to_json() const;
};

// Response / control-plane JSON builders (shapes mirror examples/serve_embeddings.py).
// Terminal usage-only SSE chunk: OpenAI sends this with an EMPTY choices array,
// so a client that skips empty-delta chunks must read usage BEFORE that skip.
// cached_tokens >= 0 adds usage.prompt_tokens_details.cached_tokens (the
// prompt tokens the prefix cache served); -1 (unknown) leaves usage as it was.
nlohmann::json usage_chunk_json(const std::string& id, const std::string& model,
                                const std::string& object,
                                int prompt_tokens, int completion_tokens,
                                int cached_tokens = -1);
nlohmann::json error_json(const std::string& message, const std::string& type);
nlohmann::json models_json(const std::string& model_id);
nlohmann::json full_chat_response(const std::string& id, const std::string& model,
                                  const std::string& text,
                                  const std::string& finish_reason,
                                  int prompt_tokens, int completion_tokens,
                                  int cached_tokens = -1,
                                  const std::string& reasoning = "");
// A chat response that carries tool calls. `tool_calls` is the array from
// tool_calls_json (tool_calls.h) and must not be empty. `content` is JSON null
// when `text` is empty, as vLLM sends it.
nlohmann::ordered_json full_chat_tool_response(const std::string& id, const std::string& model,
                                               const std::string& text,
                                               const nlohmann::ordered_json& tool_calls,
                                               const std::string& finish_reason,
                                               int prompt_tokens, int completion_tokens,
                                               int cached_tokens = -1,
                                               const std::string& reasoning = "");
nlohmann::json full_completion_response(const std::string& id, const std::string& model,
                                        const std::string& text,
                                        const std::string& finish_reason,
                                        int prompt_tokens, int completion_tokens,
                                        int cached_tokens = -1);

}  // namespace server
}  // namespace tnd

#endif  // TND_SERVER_OPENAI_SCHEMA_H
