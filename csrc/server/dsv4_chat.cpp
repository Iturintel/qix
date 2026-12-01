#include "csrc/server/dsv4_chat.h"

#include <algorithm>
#include <map>
#include <utility>

#include "csrc/server/chat_template.h"  // ChatRequestError
#include "csrc/server/openai_schema.h"  // ChatCompletionRequest

namespace tnd {
namespace server {

using nlohmann::json;
using ojson = nlohmann::ordered_json;

namespace {

// encoding_dsv4.py, "Special Tokens" and "Templates" sections, verbatim.
const char kBos[] = "<｜begin▁of▁sentence｜>";
const char kEos[] = "<｜end▁of▁sentence｜>";
const char kThinkStart[] = "<think>";
const char kThinkEnd[] = "</think>";
const char kUser[] = "<｜User｜>";
const char kAssistant[] = "<｜Assistant｜>";
const char kLatestReminder[] = "<｜latest_reminder｜>";
const char kReasoningEffortMax[] =
    "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n"
    "You MUST be very thorough in your thinking and comprehensively decompose the problem to "
    "resolve the root cause, rigorously stress-testing your logic against all potential paths, "
    "edge cases, and adversarial scenarios.\n"
    "Explicitly write out your entire deliberation process, documenting every intermediate step, "
    "considered alternative, and rejected hypothesis to ensure absolutely no assumption is left "
    "unchecked.\n\n";
const char kDsml[] = "｜DSML｜";
// TOOLS_TEMPLATE with dsml_token, thinking_start_token and thinking_end_token
// substituted; {tool_schemas} goes between the two halves.
const char kToolsBefore[] =
    "## Tools\n"
    "\n"
    "You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜tool_calls>\" block like the following:\n"
    "\n"
    "<｜DSML｜tool_calls>\n"
    "<｜DSML｜invoke name=\"$TOOL_NAME\">\n"
    "<｜DSML｜parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜parameter>\n"
    "...\n"
    "</｜DSML｜invoke>\n"
    "<｜DSML｜invoke name=\"$TOOL_NAME2\">\n"
    "...\n"
    "</｜DSML｜invoke>\n"
    "</｜DSML｜tool_calls>\n"
    "\n"
    "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n"
    "\n"
    "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n"
    "\n"
    "Otherwise, output directly after </think> with tool calls or final response.\n"
    "\n"
    "### Available Tool Schemas\n"
    "\n";
const char kToolsAfter[] =
    "\n"
    "\n"
    "You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
// tool_calls_template, tool_call_template, the parameter template and
// tool_output_template, split at their placeholders.
const char kCallsOpen[] = "<｜DSML｜tool_calls>";
const char kCallsClose[] = "</｜DSML｜tool_calls>";
const char kInvokeOpen[] = "<｜DSML｜invoke name=\"";
const char kInvokeClose[] = "</｜DSML｜invoke>";
const char kToolResultOpen[] = "<tool_result>";
const char kToolResultClose[] = "</tool_result>";

// One content block of a merged user turn: a text block, or a tool result
// (merge_tool_messages). `text` is already rendered: the text, or the tool
// result's content between <tool_result> tags.
struct Block {
    bool tool_result = false;
    std::string tool_use_id;  // tool_call_id of the tool message
    std::string text;
};

// One message after validation. `blocks` holds a user turn's blocks
// (merge_tool_messages turns every user message into content_blocks, merges
// adjacent user messages into one, and folds tool messages into them).
struct Msg {
    std::string role;
    std::string content;        // "" when the message had none
    bool content_null = true;   // content absent or null
    std::string reasoning;      // reasoning_content ("" when absent)
    std::vector<Block> blocks;
    // assistant: the rendered DSML block ("\n\n<｜DSML｜tool_calls>...") or
    // "", and each call's id in call order (sort_tool_results_by_call_order).
    std::string tool_calls_text;
    std::vector<std::string> call_ids;
    bool has_tool_calls = false;
    // tool: tool_call_id and the rendered tool_result block.
    Block tool_block;
    // system: the rendered tools block ("" when none).
    std::string tools_text;
};

[[noreturn]] void refuse(const std::string& why) {
    throw ChatRequestError("deepseek_v4 chat format: " + why);
}

// Python truthiness of a JSON value, for the reference's `if tools:` checks.
bool truthy(const json& v) {
    if (v.is_null()) return false;
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_string() || v.is_array() || v.is_object()) return !v.empty();
    if (v.is_number_integer()) return v.get<long long>() != 0;
    if (v.is_number()) return v.get<double>() != 0.0;
    return true;
}

// OpenAI content: a string, null, or a list of typed parts. The reference has
// no list content; text parts join with "\n\n" as vLLM's
// flatten_content_blocks does (plan decision 6). A non-text part is refused.
void read_content(const json& m, size_t i, Msg& out) {
    auto it = m.find("content");
    if (it == m.end() || it->is_null()) return;
    out.content_null = false;
    if (it->is_string()) {
        out.content = it->get<std::string>();
        return;
    }
    if (!it->is_array())
        refuse("message " + std::to_string(i) + ": content must be a string or a list of parts");
    bool first = true;
    for (const auto& part : *it) {
        const std::string type =
            part.is_object() ? part.value("type", std::string()) : std::string();
        if (type != "text" || !part.contains("text") || !part["text"].is_string())
            refuse("message " + std::to_string(i) + ": content part of type '" + type +
                   "' is not supported (only text parts are rendered)");
        if (!first) out.content += "\n\n";
        out.content += part["text"].get<std::string>();
        first = false;
    }
}

// json.dumps(value, ensure_ascii=False) of a JSON string: the reference's
// to_json(str).
std::string py_str(const std::string& v) {
    return ojson(v).dump(-1, ' ', false, ojson::error_handler_t::replace);
}

// encode_arguments_to_dsml for one call. `arguments` is the OpenAI JSON
// string. A string that is not JSON becomes {"arguments": <the string>}, as
// the reference's except branch does. JSON that is not an object is refused:
// the reference would raise on `.items()`.
std::string encode_arguments_to_dsml(const std::string& arguments, const std::string& at) {
    ojson args = ojson::parse(arguments, nullptr, /*allow_exceptions=*/false);
    if (args.is_discarded()) {
        args = ojson::object();
        args["arguments"] = arguments;
    }
    if (!args.is_object()) refuse(at + "tool call arguments must be a JSON object");
    std::string out;
    bool first = true;
    for (auto it = args.begin(); it != args.end(); ++it) {
        if (!first) out += "\n";
        first = false;
        const bool is_str = it.value().is_string();
        out += "<";
        out += kDsml;
        out += "parameter name=\"";
        out += it.key();
        out += "\" string=\"";
        out += is_str ? "true" : "false";
        out += "\">";
        out += is_str ? it.value().get<std::string>() : python_json_dumps(it.value());
        out += "</";
        out += kDsml;
        out += "parameter>";
    }
    return out;
}

// An assistant turn's `tool_calls`: the DSML block the reference renders
// (tool_calls_template around one tool_call_template per call), and the ids.
void read_tool_calls(const json& calls, const std::string& at, Msg& out) {
    if (!calls.is_array()) refuse(at + "tool_calls must be a list");
    std::string invokes;
    for (size_t c = 0; c < calls.size(); ++c) {
        const json& tc = calls[c];
        const json* fn = (tc.is_object() && tc.contains("function")) ? &tc["function"] : nullptr;
        if (fn == nullptr || !fn->is_object() || !fn->contains("name") ||
            !(*fn)["name"].is_string())
            refuse(at + "tool call " + std::to_string(c) + " needs function.name");
        if (!fn->contains("arguments") || !(*fn)["arguments"].is_string())
            refuse(at + "tool call " + std::to_string(c) +
                   ": function.arguments must be a JSON string");
        // sort_tool_results_by_call_order: tc.get("id") or function.get("id", "").
        std::string id;
        for (const json* holder : {&tc, fn}) {
            auto it = holder->find("id");
            if (it != holder->end() && it->is_string() && !it->get<std::string>().empty()) {
                id = it->get<std::string>();
                break;
            }
        }
        out.call_ids.push_back(id);
        if (c) invokes += "\n";
        invokes += kInvokeOpen;
        invokes += (*fn)["name"].get<std::string>();
        invokes += "\">\n";
        invokes += encode_arguments_to_dsml((*fn)["arguments"].get<std::string>(), at);
        invokes += "\n";
        invokes += kInvokeClose;
    }
    out.has_tool_calls = true;
    out.tool_calls_text = std::string("\n\n") + kCallsOpen + "\n" + invokes + "\n" + kCallsClose;
}

// A tool message's content as the reference renders it inside <tool_result>:
// a string as is; a list of parts with text parts kept and any other part
// written "[Unsupported TYPE]", joined with "\n\n"; null as Python's "None";
// absent as "". Other JSON types are refused (Python would print its repr).
std::string tool_result_text(const json& m, const std::string& at) {
    auto it = m.find("content");
    if (it == m.end()) return "";
    if (it->is_null()) return "None";
    if (it->is_string()) return it->get<std::string>();
    if (!it->is_array()) refuse(at + "content must be a string or a list of parts");
    std::string out;
    bool first = true;
    for (const auto& b : *it) {
        if (!b.is_object()) refuse(at + "a content part must be an object");
        if (!first) out += "\n\n";
        first = false;
        auto ty = b.find("type");
        if (ty != b.end() && ty->is_string() && ty->get<std::string>() == "text") {
            auto tx = b.find("text");
            if (tx == b.end()) continue;  // b.get("text", "")
            if (!tx->is_string()) refuse(at + "a text part's text must be a string");
            out += tx->get<std::string>();
        } else {
            // f"[Unsupported {b.get('type')}]": only a string or a missing type
            // prints the same in C++ as in Python.
            std::string type = "None";
            if (ty != b.end() && ty->is_string()) type = ty->get<std::string>();
            else if (ty != b.end() && !ty->is_null()) refuse(at + "a content part's type must be a string");
            out += "[Unsupported " + type + "]";
        }
    }
    return out;
}

Msg read_message(const json& m, size_t i) {
    if (!m.is_object()) refuse("message " + std::to_string(i) + " is not an object");
    auto rit = m.find("role");
    if (rit == m.end() || !rit->is_string())
        refuse("message " + std::to_string(i) + " has no role");
    Msg out;
    out.role = rit->get<std::string>();
    const std::string at = "message " + std::to_string(i) + " (" + out.role + "): ";

    if (out.role != "system" && out.role != "user" && out.role != "developer" &&
        out.role != "assistant" && out.role != "latest_reminder" && out.role != "tool")
        refuse(at + "unknown role");

    // Fields that change what the reference encoder writes and that this piece
    // does not render (plan decision 7). Fields the reference never reads
    // (name, refusal, ...) are ignored, as the reference ignores them.
    // Message-level `tools` is not an OpenAI field; request `tools` is
    // (dsv4_encode_messages' `tools`, v4-tool-calls plan decision 3).
    if (m.contains("tools") && truthy(m["tools"]))
        refuse(at + "a message-level 'tools' field is not supported; send the request's `tools`");
    for (const char* k : {"response_format", "content_blocks", "wo_eos"})
        if (m.contains(k) && truthy(m[k])) refuse(at + "field '" + k + "' is not supported");
    if (m.contains("task") && !m["task"].is_null())
        refuse(at + "field 'task' is not supported");

    if (out.role == "tool") {
        // merge_tool_messages: {"type": "tool_result", "tool_use_id":
        // msg.get("tool_call_id", ""), "content": msg.get("content", "")}.
        auto id = m.find("tool_call_id");
        if (id != m.end() && !id->is_null() && !id->is_string())
            refuse(at + "tool_call_id must be a string");
        out.tool_block.tool_result = true;
        if (id != m.end() && id->is_string()) out.tool_block.tool_use_id = id->get<std::string>();
        out.tool_block.text = kToolResultOpen + tool_result_text(m, at) + kToolResultClose;
        return out;
    }

    // The reference reads tool_calls on an assistant turn only.
    if (out.role == "assistant" && m.contains("tool_calls") && truthy(m["tool_calls"]))
        read_tool_calls(m["tool_calls"], at, out);

    read_content(m, i, out);

    // reasoning_content (the reference's name), else reasoning (vLLM's).
    for (const char* k : {"reasoning_content", "reasoning"}) {
        auto it = m.find(k);
        if (it == m.end() || it->is_null()) continue;
        if (!it->is_string()) refuse(at + "'" + k + "' must be a string");
        out.reasoning = it->get<std::string>();
        break;
    }

    if (out.role == "developer" && out.content.empty())
        refuse(at + "a developer message needs content");
    if (out.role == "latest_reminder" && out.content_null)
        refuse(at + "a latest_reminder message needs string content");
    return out;
}

bool is_user_like(const std::string& role) {
    return role == "user" || role == "developer";
}

// find_last_user_index
long last_user_index(const std::vector<Msg>& msgs) {
    for (long i = static_cast<long>(msgs.size()) - 1; i >= 0; --i)
        if (is_user_like(msgs[static_cast<size_t>(i)].role)) return i;
    return -1;
}

// render_message(index, messages, thinking_mode, drop_thinking, reasoning_effort)
std::string render_message(size_t index, const std::vector<Msg>& msgs,
                           const Dsv4Options& opt) {
    std::string prompt;
    const Msg& msg = msgs[index];
    const long last_user = last_user_index(msgs);
    const long idx = static_cast<long>(index);

    if (index == 0 && opt.thinking && opt.reasoning_effort == "max")
        prompt += kReasoningEffortMax;

    if (msg.role == "system") {
        prompt += msg.content;
        if (!msg.tools_text.empty()) {
            prompt += "\n\n";
            prompt += msg.tools_text;
        }
    } else if (msg.role == "developer") {
        prompt += kUser;
        prompt += msg.content;
    } else if (msg.role == "user") {
        prompt += kUser;
        for (size_t b = 0; b < msg.blocks.size(); ++b) {
            if (b) prompt += "\n\n";
            prompt += msg.blocks[b].text;
        }
    } else if (msg.role == "latest_reminder") {
        prompt += kLatestReminder;
        prompt += msg.content;
    } else {  // assistant
        std::string thinking_part;
        if (opt.thinking && (!opt.drop_thinking || idx > last_user))
            thinking_part = msg.reasoning + kThinkEnd;
        prompt += thinking_part;
        prompt += msg.content;
        prompt += msg.tool_calls_text;
        prompt += kEos;
    }

    // Transition tokens, by what follows.
    if (index + 1 < msgs.size() && msgs[index + 1].role != "assistant" &&
        msgs[index + 1].role != "latest_reminder")
        return prompt;
    if (is_user_like(msg.role)) {
        prompt += kAssistant;
        const bool open_think = opt.thinking && (!opt.drop_thinking || idx >= last_user);
        prompt += open_think ? kThinkStart : kThinkEnd;
    }
    return prompt;
}

// A suffix of `s` that is a proper prefix of `marker`, or 0.
size_t partial_suffix(const std::string& s, const std::string& marker) {
    const size_t max = std::min(s.size(), marker.size() - 1);
    for (size_t n = max; n > 0; --n)
        if (s.compare(s.size() - n, n, marker, 0, n) == 0) return n;
    return 0;
}

void erase_all(std::string& s, const std::string& what) {
    for (size_t p = s.find(what); p != std::string::npos; p = s.find(what, p))
        s.erase(p, what.size());
}

}  // namespace

const std::vector<std::string>& dsv4_format_tokens() {
    static const std::vector<std::string> kTokens = {kBos,  kEos,        kUser,
                                                     kAssistant, kThinkStart, kThinkEnd};
    return kTokens;
}

std::string dsv4_encode_messages(const json& messages, const Dsv4Options& opt,
                                 const ojson& tools) {
    if (!messages.is_array()) refuse("messages must be a list");

    std::vector<Msg> msgs;
    msgs.reserve(messages.size() + 1);
    for (size_t i = 0; i < messages.size(); ++i) msgs.push_back(read_message(messages[i], i));

    // Request tools attach to the first system message; one with null content
    // is put first when there is none (vllm/tokenizers/deepseek_v4.py).
    // render_tools: each tool's `function` object, json.dumps'ed, one per line.
    const bool has_tools = tools.is_array() && !tools.empty();
    if (has_tools) {
        std::string schemas;
        for (size_t t = 0; t < tools.size(); ++t) {
            const ojson& tool = tools[t];
            if (!tool.is_object() || !tool.contains("function"))
                refuse("tool " + std::to_string(t) + " has no function");
            if (t) schemas += "\n";
            schemas += python_json_dumps(tool["function"]);
        }
        auto sys = std::find_if(msgs.begin(), msgs.end(),
                                [](const Msg& m) { return m.role == "system"; });
        if (sys == msgs.end()) {
            Msg m;
            m.role = "system";
            sys = msgs.insert(msgs.begin(), std::move(m));
        }
        sys->tools_text = kToolsBefore + schemas + kToolsAfter;
    }

    // merge_tool_messages: a tool message becomes a tool_result block of the
    // user turn before it, or of a new user turn; a user message's text joins
    // the user turn before it.
    std::vector<Msg> merged;
    for (Msg& m : msgs) {
        if (m.role == "tool" || m.role == "user") {
            Block b = m.role == "tool" ? std::move(m.tool_block) : Block{false, "", m.content};
            if (!merged.empty() && merged.back().role == "user") {
                merged.back().blocks.push_back(std::move(b));
                continue;
            }
            Msg u;
            u.role = "user";
            u.blocks.push_back(std::move(b));
            merged.push_back(std::move(u));
            continue;
        }
        merged.push_back(std::move(m));
    }

    // sort_tool_results_by_call_order: within a user turn holding more than
    // one tool result, the results follow the order of the last assistant
    // turn's calls (stable; an unknown id sorts as 0). Text blocks stay put.
    std::map<std::string, size_t> order;
    for (Msg& m : merged) {
        if (m.role == "assistant" && m.has_tool_calls) {
            order.clear();
            for (size_t c = 0; c < m.call_ids.size(); ++c)
                if (!m.call_ids[c].empty()) order[m.call_ids[c]] = c;
        } else if (m.role == "user") {
            std::vector<Block> results;
            for (const Block& b : m.blocks)
                if (b.tool_result) results.push_back(b);
            if (results.size() > 1 && !order.empty()) {
                auto key = [&order](const Block& b) {
                    auto it = order.find(b.tool_use_id);
                    return it == order.end() ? size_t{0} : it->second;
                };
                std::stable_sort(results.begin(), results.end(),
                                 [&key](const Block& x, const Block& y) { return key(x) < key(y); });
                size_t k = 0;
                for (Block& b : m.blocks)
                    if (b.tool_result) b = results[k++];
            }
        }
    }

    // Any message with tools turns drop_thinking off (encode_messages'
    // effective_drop_thinking).
    Dsv4Options eff = opt;
    if (has_tools) eff.drop_thinking = false;

    // _drop_thinking_messages, in thinking mode with drop_thinking.
    std::vector<Msg> full;
    if (eff.thinking && eff.drop_thinking) {
        const long last_user = last_user_index(merged);
        for (size_t i = 0; i < merged.size(); ++i) {
            Msg& m = merged[i];
            if (m.role == "user" || m.role == "system" || m.role == "latest_reminder" ||
                static_cast<long>(i) >= last_user) {
                full.push_back(std::move(m));
            } else if (m.role == "assistant") {
                m.reasoning.clear();
                full.push_back(std::move(m));
            }
            // a developer turn before the last user turn is dropped
        }
    } else {
        full = std::move(merged);
    }

    std::string prompt = kBos;
    for (size_t i = 0; i < full.size(); ++i) prompt += render_message(i, full, eff);
    return prompt;
}

Dsv4Options dsv4_options_from_request(const ChatCompletionRequest& req) {
    Dsv4Options opt;
    const json& kw = req.chat_template_kwargs;
    if (!kw.is_null() && !kw.is_object()) refuse("chat_template_kwargs must be an object");

    // vLLM (vllm/tokenizers/deepseek_v4.py): thinking = bool(thinking) or
    // bool(enable_thinking). Its default with neither key is thinking ON; TND's
    // is chat (plan decision 3).
    bool has_thinking_kwarg = false;
    for (const char* k : {"thinking", "enable_thinking"}) {
        if (!kw.is_object() || !kw.contains(k)) continue;
        const json& v = kw[k];
        if (!v.is_null() && !v.is_boolean())
            refuse(std::string("chat_template_kwargs.") + k + " must be a boolean");
        has_thinking_kwarg = true;
        if (v.is_boolean() && v.get<bool>()) opt.thinking = true;
    }

    if (kw.is_object() && kw.contains("drop_thinking")) {
        if (!kw["drop_thinking"].is_boolean())
            refuse("chat_template_kwargs.drop_thinking must be a boolean");
        opt.drop_thinking = kw["drop_thinking"].get<bool>();
    }

    // reasoning_effort: top level wins over chat_template_kwargs. vLLM's
    // mapping; the reference encoder accepts only "max", "high" and None, and
    // only "max" changes its output.
    json effort = req.reasoning_effort;
    if (effort.is_null() && kw.is_object() && kw.contains("reasoning_effort"))
        effort = kw["reasoning_effort"];
    if (!effort.is_null()) {
        if (!effort.is_string()) refuse("reasoning_effort must be a string");
        const std::string e = effort.get<std::string>();
        if (e == "none") {
            opt.thinking = false;
        } else {
            if (!has_thinking_kwarg) opt.thinking = true;
            if (e == "max")
                opt.reasoning_effort = "max";
            else if (e != "low" && e != "minimal" && e != "medium")
                opt.reasoning_effort = "high";
        }
    }
    return opt;
}

Dsv4ReplyView dsv4_reply_view(const std::string& text, bool final) {
    Dsv4ReplyView v;
    const std::string end = kThinkEnd;
    const size_t p = text.find(end);
    if (p == std::string::npos) {
        // Mid-stream, a trailing proper prefix of </think> may still grow into
        // the marker, so it is held back. In the final view no byte follows,
        // so the tail is reasoning text and is kept.
        const size_t hold = final ? 0 : partial_suffix(text, end);
        v.reasoning = text.substr(0, text.size() - hold);
    } else {
        v.reasoning = text.substr(0, p);
        v.content = text.substr(p + end.size());
    }
    for (std::string* s : {&v.reasoning, &v.content}) {
        erase_all(*s, kEos);
        erase_all(*s, kBos);
    }
    return v;
}

// --- Parse half: DSML tool calls (encoding_dsv4.py parse_tool_calls) --------

namespace {

constexpr size_t npos = std::string::npos;

// The stop strings of the reference's parse_tool_calls, verbatim. Several have
// no closing ">": the reference reads it as part of the next separator.
const std::string kTcStart = std::string("<") + kDsml + "tool_calls";
const std::string kTcEnd = std::string("</") + kDsml + "tool_calls>";
const std::string kInvoke = std::string("<") + kDsml + "invoke";
const std::string kInvokeEnd = std::string("</") + kDsml + "invoke";
const std::string kParam = std::string("<") + kDsml + "parameter";
const std::string kParamEnd = std::string("/") + kDsml + "parameter";
// The separators the reference requires between those stops.
const std::string kSepInvoke = ">\n" + kInvoke;
const std::string kSepEnd = ">\n" + kTcEnd;
// The longest stop string, in bytes. Derived from the strings above.
const size_t kLongestStop = std::max({kTcStart.size(), kTcEnd.size(), kInvoke.size(),
                                      kInvokeEnd.size(), kParam.size(), kParamEnd.size()});

// The length of the longest suffix of t[from..) that is a proper prefix of
// `tag`.
size_t overlap(const std::string& t, size_t from, const std::string& tag) {
    const size_t avail = t.size() - from;
    for (size_t k = std::min(tag.size() - 1, avail); k > 0; --k)
        if (t.compare(t.size() - k, k, tag, 0, k) == 0) return k;
    return 0;
}

// _read_until_stop: the earliest of `stops` at or after `from`.
struct Stop {
    size_t pos = npos;   // npos: none found
    size_t which = 0;    // index into the stops
};
Stop read_until(const std::string& t, size_t from, std::initializer_list<const std::string*> stops) {
    Stop r;
    size_t k = 0;
    for (const std::string* s : stops) {
        const size_t p = t.find(*s, from);
        if (p != npos && p < r.pos) {
            r.pos = p;
            r.which = k;
        }
        ++k;
    }
    return r;
}

bool py_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

// re.findall(r'^\s*name="(.*?)">\n$', s, flags=re.DOTALL): `$` matches at the
// end or before one final "\n".
bool match_invoke_name(const std::string& s, std::string* name) {
    size_t i = 0;
    while (i < s.size() && py_space(s[i])) ++i;
    static const std::string kHead = "name=\"";
    if (s.compare(i, kHead.size(), kHead) != 0) return false;
    i += kHead.size();
    for (const char* tail : {"\">\n\n", "\">\n"}) {
        const std::string t = tail;
        if (s.size() >= i + t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0) {
            *name = s.substr(i, s.size() - t.size() - i);
            return true;
        }
    }
    return false;
}

// re.findall(r'^ name="(.*?)" string="(true|false)">(.*?)<$', s, re.DOTALL).
bool match_param(const std::string& s, std::string* name, bool* is_str, std::string* value) {
    static const std::string kHead = " name=\"";
    if (s.compare(0, kHead.size(), kHead) != 0) return false;
    // The value ends at a final "<", or at "<" before one final "\n".
    size_t vend;
    if (s.size() >= 2 && s.compare(s.size() - 2, 2, "<\n") == 0) vend = s.size() - 2;
    else if (!s.empty() && s.back() == '<') vend = s.size() - 1;
    else return false;
    static const std::string kTrue = "\" string=\"true\">";
    static const std::string kFalse = "\" string=\"false\">";
    // The name is lazy: the first attribute match that leaves room for the value.
    for (size_t k = kHead.size(); k < s.size(); ++k) {
        if (s[k] != '"') continue;
        for (const std::string* a : {&kTrue, &kFalse}) {
            if (k + a->size() <= vend && s.compare(k, a->size(), *a) == 0) {
                *name = s.substr(kHead.size(), k - kHead.size());
                *is_str = a == &kTrue;
                *value = s.substr(k + a->size(), vend - k - a->size());
                return true;
            }
        }
    }
    return false;
}

enum class Step { kNeedMore, kInvalid, kCall, kEnd };

// One invoke, from just after "<｜DSML｜invoke" (render: ` name="f">\n`, the
// parameters, then "</｜DSML｜invoke"). On kCall, `*end` is just after
// "</｜DSML｜invoke".
Step parse_invoke(const std::string& t, size_t i, bool final, ParsedToolCall* call, size_t* end) {
    const Step need = final ? Step::kInvalid : Step::kNeedMore;
    Stop r = read_until(t, i, {&kParam, &kInvokeEnd});
    if (r.pos == npos) return need;
    std::string name;
    if (!match_invoke_name(t.substr(i, r.pos - i), &name)) return Step::kInvalid;
    size_t j = r.pos + (r.which == 0 ? kParam.size() : kInvokeEnd.size());
    std::vector<std::string> keys;
    std::string args = "{";
    while (r.which == 0) {  // a parameter
        const Stop pe = read_until(t, j, {&kParamEnd});
        if (pe.pos == npos) return need;
        std::string key, value;
        bool is_str = false;
        if (!match_param(t.substr(j, pe.pos - j), &key, &is_str, &value)) return Step::kInvalid;
        if (std::find(keys.begin(), keys.end(), key) != keys.end()) return Step::kInvalid;
        keys.push_back(key);
        // decode_dsml_to_arguments: f"{to_json(key)}: {value}", the value
        // JSON-quoted when string="true".
        if (keys.size() > 1) args += ", ";
        args += py_str(key);
        args += ": ";
        if (is_str || !ojson::accept(value)) args += py_str(value);
        else args += value;
        j = pe.pos + kParamEnd.size();
        // Then exactly ">\n" up to the next parameter or the invoke's end.
        static const std::string kSepParam = ">\n" + kParam;
        static const std::string kSepInvokeEnd = ">\n" + kInvokeEnd;
        const std::string rest = t.substr(j, std::max(kSepParam.size(), kSepInvokeEnd.size()));
        if (rest.compare(0, kSepParam.size(), kSepParam) == 0) {
            r.which = 0;
            j += kSepParam.size();
        } else if (rest.compare(0, kSepInvokeEnd.size(), kSepInvokeEnd) == 0) {
            r.which = 1;
            j += kSepInvokeEnd.size();
        } else if (kSepParam.compare(0, rest.size(), rest) == 0 ||
                   kSepInvokeEnd.compare(0, rest.size(), rest) == 0) {
            return need;
        } else {
            return Step::kInvalid;
        }
    }
    args += "}";
    call->name = std::move(name);
    call->arguments = std::move(args);
    *end = j;
    return Step::kCall;
}

ToolParseEvent ev(ToolParseEvent::Kind kind, int index, std::string text) {
    ToolParseEvent e;
    e.kind = kind;
    e.index = index;
    e.text = std::move(text);
    return e;
}

class Dsv4ToolCallParser final : public ToolCallParser {
 public:
    std::vector<ToolParseEvent> feed(const std::string& t, bool final) override {
        std::vector<ToolParseEvent> out;
        for (;;) {
            if (state_ == kRaw) {
                text(out, t, pos_, t.size());
                pos_ = t.size();
                return out;
            }
            if (state_ == kDone) return out;
            if (state_ == kContent) {
                const size_t p = t.find(kTcStart, pos_);
                if (p == npos) {
                    // Hold back a tail that may start "\n\n<｜DSML｜tool_calls".
                    size_t hold = 0;
                    if (!final)
                        hold = std::max(overlap(t, pos_, "\n\n" + kTcStart), overlap(t, pos_, kTcStart));
                    text(out, t, pos_, t.size() - hold);
                    pos_ = t.size() - hold;
                    return out;
                }
                // The reference renders "\n\n" before the block; it is not content.
                size_t cut = p;
                if (p >= pos_ + 2 && t.compare(p - 2, 2, "\n\n") == 0) cut = p - 2;
                text(out, t, pos_, cut);
                block_ = cut;
                cursor_ = p + kTcStart.size();
                state_ = kBlock;
            }
            // kBlock. The block is parsed again from its loop head on every
            // feed that could change the answer. One that waited for a stop
            // string can change only when a stop string ends in the new text,
            // so it starts at most (longest stop - 1) bytes before it; when
            // none does, the parse is skipped, and a long argument costs no
            // rescan per chunk. A grammar error found later this way changes
            // no output: the text is held until then either way.
            if (waited_ > 0 && !final) {
                const size_t from = waited_ >= kLongestStop ? waited_ - kLongestStop + 1 : 0;
                bool any = false;
                for (const std::string* st : {&kInvoke, &kTcEnd, &kInvokeEnd, &kParam, &kParamEnd})
                    if (t.find(*st, from) != npos) {
                        any = true;
                        break;
                    }
                if (!any) {
                    waited_ = t.size();
                    return out;
                }
            }
            waited_ = 0;
            // At the loop head of parse_tool_calls: what follows must be
            // ">\n" and then an invoke or the block's end.
            const std::string rest = t.substr(cursor_, std::max(kSepInvoke.size(), kSepEnd.size()));
            Step step;
            size_t next = cursor_;
            ParsedToolCall call;
            if (rest.compare(0, kSepEnd.size(), kSepEnd) == 0) {
                step = Step::kEnd;
            } else if (rest.compare(0, kSepInvoke.size(), kSepInvoke) == 0) {
                step = parse_invoke(t, cursor_ + kSepInvoke.size(), final, &call, &next);
            } else if (rest.empty() && final) {
                // The reference's loop ends when the text does: a reply that
                // stops right after a complete invoke is valid.
                step = Step::kEnd;
            } else if (kSepInvoke.compare(0, rest.size(), rest) == 0 ||
                       kSepEnd.compare(0, rest.size(), rest) == 0) {
                step = final ? Step::kInvalid : Step::kNeedMore;
            } else {
                step = Step::kInvalid;
            }
            if (step == Step::kNeedMore) {
                waited_ = t.size();
                return out;
            }
            if (step == Step::kEnd) {
                state_ = kDone;  // what follows the block is dropped
                return out;
            }
            if (step == Step::kInvalid) {
                if (index_ == 0) {
                    // Nothing was reported: the block is content, from its "\n\n" on.
                    state_ = kRaw;
                    pos_ = block_;
                } else {
                    state_ = kDone;
                }
                continue;
            }
            out.push_back(ev(ToolParseEvent::kCallStart, index_, std::move(call.name)));
            out.push_back(ev(ToolParseEvent::kCallArgs, index_, std::move(call.arguments)));
            out.push_back(ev(ToolParseEvent::kCallEnd, index_, ""));
            ++index_;
            cursor_ = next;
        }
    }

 private:
    static void text(std::vector<ToolParseEvent>& out, const std::string& t, size_t from, size_t to) {
        if (to > from) out.push_back(ev(ToolParseEvent::kText, -1, t.substr(from, to - from)));
    }

    enum State { kContent, kBlock, kDone, kRaw };
    State state_ = kContent;
    size_t pos_ = 0;     // kContent/kRaw: text before this offset is sent
    size_t block_ = 0;   // where the block's "\n\n" (or marker) starts
    size_t cursor_ = 0;  // kBlock: the loop head of parse_tool_calls
    int index_ = 0;      // calls reported
    size_t waited_ = 0;  // kBlock: the text's size when the parse last waited, else 0
};

}  // namespace

std::unique_ptr<ToolCallParser> make_dsv4_tool_call_parser() {
    return std::make_unique<Dsv4ToolCallParser>();
}

ToolParseResult parse_dsv4_tool_calls(const std::string& text) {
    ToolParseResult r;
    Dsv4ToolCallParser p;
    for (ToolParseEvent& e : p.feed(text, /*final=*/true)) {
        if (e.kind == ToolParseEvent::kText) r.content += e.text;
        else if (e.kind == ToolParseEvent::kCallStart) r.calls.push_back({std::move(e.text), ""});
        else if (e.kind == ToolParseEvent::kCallArgs) r.calls.back().arguments = std::move(e.text);
    }
    return r;
}

bool dsv4_is_tool_markup(const std::string& special_text) {
    return special_text.find(kDsml) != npos;
}

}  // namespace server
}  // namespace tnd
