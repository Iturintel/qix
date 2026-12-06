#ifndef TND_SERVER_CHAT_TEMPLATE_H
#define TND_SERVER_CHAT_TEMPLATE_H

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "csrc/server/openai_schema.h"  // for ChatMessage

// Forward-declare minja's chat_template so the header stays free of the minja
// (and nlohmann::ordered_json) include. The concrete type is pulled in only by
// chat_template.cpp (pimpl).
namespace minja {
class chat_template;
}

namespace tnd {
namespace server {

// A chat request the renderer refuses: a message kind it does not render, or a
// control of the wrong type. The chat route answers HTTP 400 with the message.
// Any other exception from rendering keeps its HTTP 500 (a minja error).
class ChatRequestError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

// Where a reply's `<think>` reasoning block starts.
enum class ThinkStart {
    // The prompt opened the block: the reply is reasoning up to `</think>`
    // (DeepSeek-V4 thinking mode; a Jinja generation prompt that ends in
    // "<think>\n", as QwQ's and Qwen3-Thinking-2507's do).
    kOpened,
    // The reply opens the block itself with a leading `<think>` (Qwen3). A
    // reply that does not start with it is all answer: Qwen3 with
    // enable_thinking=false has the closed block in its prompt.
    kInReply,
};

// The prompt for one chat request, and whether its reply carries a reasoning
// block the route must split off: DeepSeek-V4 in thinking mode
// (dsv4_reply_view), or a Jinja template with a `<think>` block
// (think_reply_view).
struct RenderedChat {
    std::string prompt;
    bool reply_thinking = false;
    ThinkStart think_start = ThinkStart::kOpened;
};

// A thinking reply split into reasoning and answer, for a Jinja template (the
// DeepSeek-V4 format keeps dsv4_reply_view). Rules:
//  - kInReply: a reply that starts with `<think>` (after any whitespace) loses
//    it and is split as below; one that does not is all `content`, byte for
//    byte. While the reply so far is whitespace and a proper prefix of
//    `<think>` and `final` is false, nothing is shown.
//  - The reasoning runs to the first `</think>`; the answer is what follows.
//    No `</think>` yet: all of it is reasoning, less a trailing proper prefix
//    of `</think>` that is held back while `final` is false. A reply cut by
//    max_tokens before `</think>` is all reasoning (as dsv4_reply_view).
//  - Whitespace around the reasoning and before the answer is dropped, so
//    "<think>\n\n</think>\n\nHi" (Qwen3 with /no_think) is reasoning "" and
//    content "Hi". Trailing whitespace of the reasoning is held back until
//    `</think>` or `final`, so a streaming caller that sends only what grew
//    never takes a byte back.
struct ThinkReplyView {
    std::string reasoning;
    std::string content;
};
ThinkReplyView think_reply_view(const std::string& text, bool final, ThinkStart start);

// Whether Jinja replies are split at `<think>`/`</think>`. kAuto: yes when the
// template source holds "</think>" (Qwen3, QwQ, DeepSeek-R1 templates do;
// gpt-oss and Qwen2.5 do not). kThink and kNone are the operator's
// override (`--reasoning-parser`).
enum class ReasoningSplit { kAuto, kThink, kNone };

// Renders OpenAI chat messages into a single prompt string. Three formats,
// fixed at start-up by select_chat_format:
//  - kJinja: the checkpoint's Jinja chat template (minja).
//  - kNewlineJoin: no template; each message's content + "\n".
//  - kDeepseekV4: DeepSeek-V4's own format (dsv4_chat.h), for a checkpoint with
//    no template whose tokenizer holds V4's sentinel tokens.
class ChatTemplate {
public:
    enum class Format { kJinja, kNewlineJoin, kDeepseekV4 };

    // The DeepSeek-V4 renderer.
    static ChatTemplate deepseek_v4();

    // Empty `source` => newline-join fallback (no minja). bos/eos optional.
    explicit ChatTemplate(std::string source, std::string bos_token = "",
                          std::string eos_token = "");
    ~ChatTemplate();

    // Non-copyable (holds a unique_ptr); movable.
    ChatTemplate(const ChatTemplate&) = delete;
    ChatTemplate& operator=(const ChatTemplate&) = delete;
    ChatTemplate(ChatTemplate&&) noexcept;
    ChatTemplate& operator=(ChatTemplate&&) noexcept;

    // Jinja or newline join, exactly as before this renderer had a V4 format.
    // On a kDeepseekV4 template it renders role/content pairs with thinking off.
    std::string apply(const std::vector<ChatMessage>& messages,
                      bool add_generation_prompt) const;

    // The same, with the request's `tools` array (null for none), the way
    // Hugging Face's apply_chat_template passes it: the template sees `tools`
    // and full message objects (`tool_calls` with object arguments,
    // `tool_call_id`, `name`), and writes the tool prompt itself. No prompt
    // text for any model lives in this server.
    // With null `tools` and no message carrying a tool field this is the
    // two-argument form exactly: same inputs to minja, same options.
    // On the tool path minja's own generic tool prompt (its "polyfills" for a
    // template without tool support) is off. kDeepseekV4 does not take this
    // path: render() reads the whole request.
    // `extra_context` (null for none) is the request's chat_template_kwargs:
    // each key becomes a template variable.
    std::string apply(const std::vector<ChatMessage>& messages,
                      const nlohmann::ordered_json& tools,
                      bool add_generation_prompt,
                      const nlohmann::ordered_json& extra_context = nullptr) const;

    // The Jinja source, "" for the fallback and for kDeepseekV4.
    // detect_tool_format reads it.
    const std::string& source() const { return source_; }

    // The chat route's entry: the whole request, so a format can read the full
    // message objects and the request's thinking controls. kJinja and
    // kNewlineJoin return apply(req.messages, tools, true), where `tools` is
    // req.tools when req.tools_active() and null otherwise. Throws
    // ChatRequestError for a request the format refuses.
    // kJinja: the request's `chat_template_kwargs` object reaches the
    // template as extra variables, as vLLM passes it to apply_chat_template
    // (Qwen3's `enable_thinking`). A key the server sets itself (messages,
    // tools, add_generation_prompt, bos_token, eos_token) is refused.
    RenderedChat render(const ChatCompletionRequest& req) const;

    // Sets the Jinja think split (ReasoningSplit) and returns one sentence for
    // the start-up log: whether replies are split, and why. Called before the
    // server serves; kNewlineJoin never splits and kDeepseekV4 keeps its own
    // thinking controls.
    std::string set_reasoning_split(ReasoningSplit mode);
    bool think_split() const { return think_split_; }

    Format format() const { return format_; }
    static const char* format_name(Format f);

private:
    ChatTemplate() = default;
    std::string source_;
    Format format_ = Format::kNewlineJoin;
    bool empty_ = true;
    // Jinja replies carry a `<think>` block to split off (set_reasoning_split).
    bool think_split_ = false;
    std::unique_ptr<minja::chat_template> tmpl_;
};

// Pick the format for a checkpoint: a non-empty Jinja source wins; else V4 when
// `has_added_token` holds every token of dsv4_format_tokens(); else the
// newline join. `why` receives one sentence for the start-up log line.
ChatTemplate::Format select_chat_format(
    const std::string& jinja_source,
    const std::function<bool(const std::string&)>& has_added_token,
    std::string* why);

}  // namespace server
}  // namespace tnd

#endif  // TND_SERVER_CHAT_TEMPLATE_H
