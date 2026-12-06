#include "csrc/server/chat_template.h"

#include <algorithm>
#include <utility>

#include <minja/chat-template.hpp>
#include <nlohmann/json.hpp>

#include "csrc/server/dsv4_chat.h"

namespace tnd {
namespace server {

namespace {

const std::string kThinkOpen = "<think>";
const std::string kThinkClose = "</think>";

// Variables the renderer sets itself; chat_template_kwargs may not replace them.
const char* const kReservedTemplateVars[] = {"messages", "tools", "add_generation_prompt",
                                             "bos_token", "eos_token"};

bool is_space(char c) {
    return c == ' ' || c == '\n' || c == '\t' || c == '\r';
}

void trim_left(std::string& s) {
    size_t i = 0;
    while (i < s.size() && is_space(s[i])) ++i;
    s.erase(0, i);
}

void trim_right(std::string& s) {
    size_t n = s.size();
    while (n > 0 && is_space(s[n - 1])) --n;
    s.resize(n);
}

// The length of the longest suffix of s[from..) that is a proper prefix of
// `marker`.
size_t partial_suffix(const std::string& s, size_t from, const std::string& marker) {
    const size_t max = std::min(s.size() - from, marker.size() - 1);
    for (size_t n = max; n > 0; --n)
        if (s.compare(s.size() - n, n, marker, 0, n) == 0) return n;
    return 0;
}

// The generation prompt left a `<think>` block open: the prompt ends in
// "<think>" and whitespace.
bool prompt_opens_think(const std::string& prompt) {
    size_t n = prompt.size();
    while (n > 0 && is_space(prompt[n - 1])) --n;
    return n >= kThinkOpen.size() &&
           prompt.compare(n - kThinkOpen.size(), kThinkOpen.size(), kThinkOpen) == 0;
}

}  // namespace

ThinkReplyView think_reply_view(const std::string& text, bool final, ThinkStart start) {
    ThinkReplyView v;
    size_t from = 0;
    if (start == ThinkStart::kInReply) {
        // Leading whitespace may come before `<think>` (vLLM's Qwen3 parser
        // finds the tag anywhere; this one only after whitespace).
        size_t i = 0;
        while (i < text.size() && is_space(text[i])) ++i;
        const size_t rest = text.size() - i;
        if (text.compare(i, kThinkOpen.size(), kThinkOpen) == 0) {
            from = i + kThinkOpen.size();
        } else if (!final && rest < kThinkOpen.size() &&
                   kThinkOpen.compare(0, rest, text, i, rest) == 0) {
            return v;  // may still grow into `<think>`
        } else {
            v.content = text;  // no reasoning block: the reply is the answer
            return v;
        }
    }
    const size_t p = text.find(kThinkClose, from);
    if (p == std::string::npos) {
        // Mid-stream, a trailing proper prefix of </think> may still grow into
        // the marker, so it is held back. In the final view no byte follows,
        // so the tail is reasoning text and is kept.
        const size_t hold = final ? 0 : partial_suffix(text, from, kThinkClose);
        v.reasoning = text.substr(from, text.size() - hold - from);
    } else {
        v.reasoning = text.substr(from, p - from);
        v.content = text.substr(p + kThinkClose.size());
        trim_left(v.content);
    }
    trim_left(v.reasoning);
    trim_right(v.reasoning);
    return v;
}

ChatTemplate::ChatTemplate(std::string source, std::string bos_token,
                           std::string eos_token)
    : source_(std::move(source)),
      format_(source_.empty() ? Format::kNewlineJoin : Format::kJinja),
      empty_(source_.empty()) {
    if (!empty_) {
        tmpl_ = std::make_unique<minja::chat_template>(
            source_, std::move(bos_token), std::move(eos_token));
    }
    set_reasoning_split(ReasoningSplit::kAuto);
}

std::string ChatTemplate::set_reasoning_split(ReasoningSplit mode) {
    if (format_ == Format::kDeepseekV4) {
        think_split_ = false;
        return "DeepSeek-V4 format: thinking follows the request's own controls";
    }
    if (format_ == Format::kNewlineJoin) {
        think_split_ = false;
        return "no chat template: replies are not split";
    }
    switch (mode) {
        case ReasoningSplit::kThink:
            think_split_ = true;
            return "--reasoning-parser: <think>...</think> -> reasoning_content";
        case ReasoningSplit::kNone:
            think_split_ = false;
            return "--reasoning-parser none: replies are not split";
        case ReasoningSplit::kAuto:
            break;
    }
    think_split_ = source_.find(kThinkClose) != std::string::npos;
    return think_split_
               ? "the chat template holds </think>: <think>...</think> -> reasoning_content"
               : "the chat template holds no </think>: replies are not split";
}

ChatTemplate ChatTemplate::deepseek_v4() {
    ChatTemplate t;
    t.format_ = Format::kDeepseekV4;
    return t;
}

const char* ChatTemplate::format_name(Format f) {
    switch (f) {
        case Format::kJinja: return "jinja";
        case Format::kNewlineJoin: return "newline_join";
        case Format::kDeepseekV4: return "deepseek_v4";
    }
    return "unknown";
}

ChatTemplate::~ChatTemplate() = default;
ChatTemplate::ChatTemplate(ChatTemplate&&) noexcept = default;
ChatTemplate& ChatTemplate::operator=(ChatTemplate&&) noexcept = default;

std::string ChatTemplate::apply(const std::vector<ChatMessage>& messages,
                                bool add_generation_prompt) const {
    if (format_ == Format::kDeepseekV4) {
        // The reference encoder always ends a trailing user turn with the
        // generation prompt; add_generation_prompt has no counterpart there.
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& m : messages)
            arr.push_back({{"role", m.role}, {"content", m.content}});
        return dsv4_encode_messages(arr, Dsv4Options{});
    }
    return apply(messages, nlohmann::ordered_json(), add_generation_prompt);
}

std::string ChatTemplate::apply(const std::vector<ChatMessage>& messages,
                                const nlohmann::ordered_json& tools,
                                bool add_generation_prompt,
                                const nlohmann::ordered_json& extra_context) const {
    // Fallback: no template source — join message contents with trailing
    // newlines. {user:"a"},{assistant:"b"} => "a\nb\n".
    if (empty_) {
        std::string out;
        for (const auto& m : messages) {
            out += m.content;
            out += "\n";
        }
        return out;
    }

    bool tool_path = tools.is_array() && !tools.empty();
    nlohmann::ordered_json arr = nlohmann::ordered_json::array();
    for (const auto& m : messages) {
        nlohmann::ordered_json obj = nlohmann::ordered_json::object();
        obj["role"] = m.role;
        obj["content"] = m.content;
        if (m.has_tool_fields()) {
            tool_path = true;
            if (!m.name.empty()) obj["name"] = m.name;
            if (!m.tool_calls.is_null()) obj["tool_calls"] = m.tool_calls;
            if (!m.tool_call_id.empty()) obj["tool_call_id"] = m.tool_call_id;
        }
        arr.push_back(std::move(obj));
    }

    minja::chat_template_inputs inputs;
    inputs.messages = std::move(arr);
    inputs.add_generation_prompt = add_generation_prompt;
    inputs.extra_context = extra_context;

    // No tool field anywhere: the call this function always made.
    if (!tool_path) return tmpl_->apply(inputs);

    if (tools.is_array() && !tools.empty()) inputs.tools = tools;
    // minja can inject a generic tool prompt of its own into a template that
    // has no tool support. The model was not trained on that text and the
    // server has no parser for its answer, so those four are off: only the
    // checkpoint's template writes tool text.
    minja::chat_template_options opts;
    opts.polyfill_tools = false;
    opts.polyfill_tool_call_examples = false;
    opts.polyfill_tool_calls = false;
    opts.polyfill_tool_responses = false;
    return tmpl_->apply(inputs, opts);
}

RenderedChat ChatTemplate::render(const ChatCompletionRequest& req) const {
    RenderedChat out;
    if (format_ != Format::kDeepseekV4) {
        // chat_template_kwargs reach the template as variables (vLLM passes
        // them to apply_chat_template), so Qwen3 reads enable_thinking.
        nlohmann::ordered_json extra;
        const nlohmann::json& kw = req.chat_template_kwargs;
        if (!kw.is_null()) {
            if (!kw.is_object()) throw ChatRequestError("chat_template_kwargs must be an object");
            for (const char* k : kReservedTemplateVars)
                if (kw.contains(k))
                    throw ChatRequestError(std::string("chat_template_kwargs.") + k +
                                           " is set by the server and cannot be sent");
            if (!kw.empty() && !empty_) extra = nlohmann::ordered_json(kw);
        }
        // Tools reach the template only when they are active: `tool_choice`
        // "none" renders none. Without tools, tool messages and kwargs this is
        // the two-argument apply.
        out.prompt = apply(req.messages,
                           req.tools_active() ? req.tools : nlohmann::ordered_json(),
                           /*add_generation_prompt=*/true, extra);
        if (think_split_) {
            out.reply_thinking = true;
            out.think_start =
                prompt_opens_think(out.prompt) ? ThinkStart::kOpened : ThinkStart::kInReply;
        }
        return out;
    }
    const Dsv4Options opt = dsv4_options_from_request(req);
    // Request tools render only when active (`tool_choice` "none" renders
    // none), the same rule as the Jinja path above.
    out.prompt = dsv4_encode_messages(
        req.messages_json, opt, req.tools_active() ? req.tools : nlohmann::ordered_json());
    out.reply_thinking = opt.thinking;
    return out;
}

ChatTemplate::Format select_chat_format(
        const std::string& jinja_source,
        const std::function<bool(const std::string&)>& has_added_token,
        std::string* why) {
    auto say = [why](std::string s) {
        if (why != nullptr) *why = std::move(s);
    };
    if (!jinja_source.empty()) {
        say("the checkpoint ships a Jinja chat template");
        return ChatTemplate::Format::kJinja;
    }
    std::string missing;
    for (const auto& t : dsv4_format_tokens()) {
        if (!has_added_token || !has_added_token(t)) {
            if (!missing.empty()) missing += ' ';
            missing += t;
        }
    }
    if (missing.empty()) {
        say("no Jinja template; tokenizer.json has every DeepSeek-V4 format token "
            "(<｜begin▁of▁sentence｜> <｜end▁of▁sentence｜> <｜User｜> <｜Assistant｜> "
            "<think> </think>) as an added token");
        return ChatTemplate::Format::kDeepseekV4;
    }
    say("no Jinja template and no DeepSeek-V4 format tokens (missing: " + missing +
        "); message contents are joined with newlines");
    return ChatTemplate::Format::kNewlineJoin;
}

}  // namespace server
}  // namespace tnd
