#include "csrc/server/chat_template.h"

#include <utility>

#include <minja/chat-template.hpp>
#include <nlohmann/json.hpp>

#include "csrc/server/dsv4_chat.h"

namespace tnd {
namespace server {

ChatTemplate::ChatTemplate(std::string source, std::string bos_token,
                           std::string eos_token)
    : source_(std::move(source)),
      format_(source_.empty() ? Format::kNewlineJoin : Format::kJinja),
      empty_(source_.empty()) {
    if (!empty_) {
        tmpl_ = std::make_unique<minja::chat_template>(
            source_, std::move(bos_token), std::move(eos_token));
    }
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
                                bool add_generation_prompt) const {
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
        // Tools reach the template only when they are active: `tool_choice`
        // "none" renders none. Without tools and tool messages this is the
        // two-argument apply.
        out.prompt = apply(req.messages,
                           req.tools_active() ? req.tools : nlohmann::ordered_json(),
                           /*add_generation_prompt=*/true);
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
