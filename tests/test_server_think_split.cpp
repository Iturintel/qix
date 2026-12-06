// a Jinja chat template with a `<think>` block (Qwen3).
//  - chat_template_kwargs reach the template (enable_thinking=false renders
//    the closed block into the prompt, as vLLM's apply_chat_template does).
//  - The reply's `<think>...</think>` goes to reasoning_content and the rest to
//    content, on the non-streaming and the streaming route.
// The engine is scripted (one decode piece per step), as in
// tests/test_server_dsv4_chat.cpp.

#include <gtest/gtest.h>

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "csrc/server/chat_template.h"
#include "csrc/server/grammar_compiler.h"
#include "csrc/server/http_server.h"
#include "csrc/server/openai_schema.h"
#include "csrc/server/serve_loop.h"
#include "csrc/server/tnd_httplib.h"
#include "csrc/tokenize/tokenizer.h"

using namespace tnd::server;
using nlohmann::json;

namespace {

// The parts of Qwen/Qwen3-30B-A3B's chat template (tokenizer_config.json) that
// decide the thinking prompt: the history's `</think>` handling and the
// generation prompt with `enable_thinking`.
const char kQwen3Template[] =
    "{%- for message in messages %}"
    "{%- set content = message.content %}"
    "{%- if message.role == 'assistant' and '</think>' in content %}"
    "{%- set content = content.split('</think>')[-1].lstrip('\\n') %}"
    "{%- endif %}"
    "{{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- if enable_thinking is defined and enable_thinking is false %}"
    "{{- '<think>\\n\\n</think>\\n\\n' }}"
    "{%- endif %}"
    "{%- endif %}";

// QwQ / Qwen3-Thinking-2507: the generation prompt opens the block itself.
const char kOpenedTemplate[] =
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content.split('</think>')[-1] + "
    "'<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>\\n' }}{%- endif %}";

// Qwen2.5-style: no think block anywhere.
const char kPlainTemplate[] =
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}";

// A Qwen3-style template with Hermes tool calls: tools in a system turn, the
// history's `</think>` handling and the plain generation prompt.
const char kQwen3ToolsTemplate[] =
    "{%- if tools %}<|im_start|>system\n<tools>"
    "{%- for tool in tools %}\n{{ tool | tojson }}{%- endfor %}\n</tools>\n"
    "Answer with <tool_call>{\"name\": NAME, \"arguments\": ARGS}</tool_call><|im_end|>\n"
    "{%- endif %}"
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content.split('</think>')[-1] + "
    "'<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}";

const char kWeatherTool[] =
    ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},"
    "\"required\":[\"city\"]}}}]";

constexpr int kFixtureVocab = 30522;  // tests/fixtures/tokenizer/tokenizer.json

ChatCompletionRequest parse(const std::string& body) {
    return ChatCompletionRequest::from_json(body);
}

const char kUserHi[] = R"("messages":[{"role":"user","content":"Hi"}])";

std::string body(const std::string& extra = "") {
    return std::string("{") + kUserHi + extra + "}";
}

// Feeds `text` one byte at a time, the way a stream sees it, and returns the
// concatenated deltas of each field, checking that no view ever takes back a
// byte it showed before. The last view is the final one.
ThinkReplyView streamed(const std::string& text, ThinkStart start) {
    ThinkReplyView sent;
    for (size_t n = 0; n <= text.size(); ++n) {
        const bool fin = n == text.size();
        ThinkReplyView v = think_reply_view(text.substr(0, n), fin, start);
        EXPECT_EQ(v.reasoning.compare(0, sent.reasoning.size(), sent.reasoning), 0)
            << "reasoning shrank at " << n << ": '" << sent.reasoning << "' -> '" << v.reasoning
            << "'";
        EXPECT_EQ(v.content.compare(0, sent.content.size(), sent.content), 0)
            << "content shrank at " << n << ": '" << sent.content << "' -> '" << v.content << "'";
        if (v.reasoning.size() > sent.reasoning.size()) sent.reasoning = v.reasoning;
        if (v.content.size() > sent.content.size()) sent.content = v.content;
    }
    return sent;
}

}  // namespace

// --- chat_template_kwargs reach the Jinja template ---------------------------

TEST(ThinkSplitTemplate, EnableThinkingFalseRendersTheClosedBlock) {
    ChatTemplate ct(kQwen3Template);
    const RenderedChat on = ct.render(parse(body()));
    EXPECT_EQ(on.prompt, "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
    const RenderedChat off =
        ct.render(parse(body(R"(,"chat_template_kwargs":{"enable_thinking":false})")));
    EXPECT_EQ(off.prompt,
              "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    const RenderedChat explicit_on =
        ct.render(parse(body(R"(,"chat_template_kwargs":{"enable_thinking":true})")));
    EXPECT_EQ(explicit_on.prompt, on.prompt);
    // The reply opens its own block (or has none): kInReply both times.
    EXPECT_TRUE(on.reply_thinking);
    EXPECT_EQ(on.think_start, ThinkStart::kInReply);
    EXPECT_TRUE(off.reply_thinking);
    EXPECT_EQ(off.think_start, ThinkStart::kInReply);
}

TEST(ThinkSplitTemplate, AnyKwargIsATemplateVariable) {
    ChatTemplate ct("{{ greeting }} {{ messages[0].content }}");
    EXPECT_EQ(ct.render(parse(body(R"(,"chat_template_kwargs":{"greeting":"Hello"})"))).prompt,
              "Hello Hi");
}

TEST(ThinkSplitTemplate, AKwargTheServerSetsOrANonObjectIsRefused) {
    ChatTemplate ct(kQwen3Template);
    for (const char* k : {"messages", "tools", "add_generation_prompt", "bos_token", "eos_token"})
        EXPECT_THROW(ct.render(parse(body(std::string(R"(,"chat_template_kwargs":{")") + k +
                                          R"(":1})"))),
                     ChatRequestError)
            << k;
    EXPECT_THROW(ct.render(parse(body(R"(,"chat_template_kwargs":[1])"))), ChatRequestError);
    // null and {} render as no kwargs.
    EXPECT_EQ(ct.render(parse(body(R"(,"chat_template_kwargs":null)"))).prompt,
              ct.render(parse(body())).prompt);
    EXPECT_EQ(ct.render(parse(body(R"(,"chat_template_kwargs":{})"))).prompt,
              ct.render(parse(body())).prompt);
}

TEST(ThinkSplitTemplate, TheSplitFollowsTheTemplateAndTheOverride) {
    ChatTemplate qwen3(kQwen3Template);
    EXPECT_TRUE(qwen3.think_split());
    ChatTemplate plain(kPlainTemplate);
    EXPECT_FALSE(plain.think_split());
    EXPECT_FALSE(plain.render(parse(body())).reply_thinking);

    plain.set_reasoning_split(ReasoningSplit::kThink);
    EXPECT_TRUE(plain.render(parse(body())).reply_thinking);
    qwen3.set_reasoning_split(ReasoningSplit::kNone);
    EXPECT_FALSE(qwen3.render(parse(body())).reply_thinking);
    qwen3.set_reasoning_split(ReasoningSplit::kAuto);
    EXPECT_TRUE(qwen3.render(parse(body())).reply_thinking);

    // No template and the DeepSeek-V4 format never take the Jinja split.
    ChatTemplate none("");
    none.set_reasoning_split(ReasoningSplit::kThink);
    EXPECT_FALSE(none.think_split());
    ChatTemplate v4 = ChatTemplate::deepseek_v4();
    v4.set_reasoning_split(ReasoningSplit::kThink);
    EXPECT_FALSE(v4.think_split());
}

TEST(ThinkSplitTemplate, AGenerationPromptThatOpensTheBlockIsKOpened) {
    ChatTemplate ct(kOpenedTemplate);
    const RenderedChat r = ct.render(parse(body()));
    EXPECT_TRUE(r.reply_thinking);
    EXPECT_EQ(r.think_start, ThinkStart::kOpened);
}

// --- think_reply_view --------------------------------------------------------

TEST(ThinkReplyView, AThinkingReplySplitsAtTheCloseTag) {
    const std::string reply = "<think>\nOkay, the user says hi.\n</think>\n\nHello!";
    const ThinkReplyView v = think_reply_view(reply, true, ThinkStart::kInReply);
    EXPECT_EQ(v.reasoning, "Okay, the user says hi.");
    EXPECT_EQ(v.content, "Hello!");
    const ThinkReplyView s = streamed(reply, ThinkStart::kInReply);
    EXPECT_EQ(s.reasoning, v.reasoning);
    EXPECT_EQ(s.content, v.content);
}

TEST(ThinkReplyView, TheEmptyNoThinkBlockGivesNoReasoning) {
    const std::string reply = "<think>\n\n</think>\n\nHello!";
    const ThinkReplyView v = think_reply_view(reply, true, ThinkStart::kInReply);
    EXPECT_EQ(v.reasoning, "");
    EXPECT_EQ(v.content, "Hello!");
    const ThinkReplyView s = streamed(reply, ThinkStart::kInReply);
    EXPECT_EQ(s.reasoning, "");
    EXPECT_EQ(s.content, "Hello!");
}

TEST(ThinkReplyView, AReplyWithoutTheBlockIsContentByteForByte) {
    // enable_thinking=false: the prompt held the closed block.
    const std::string reply = "  Hello <b>there</b>\n";
    const ThinkReplyView v = think_reply_view(reply, true, ThinkStart::kInReply);
    EXPECT_EQ(v.reasoning, "");
    EXPECT_EQ(v.content, reply);
    EXPECT_EQ(streamed(reply, ThinkStart::kInReply).content, reply);
    // A reply that only starts like `<think>` is held back, then released.
    EXPECT_EQ(think_reply_view("<thi", false, ThinkStart::kInReply).content, "");
    EXPECT_EQ(think_reply_view("<thi", true, ThinkStart::kInReply).content, "<thi");
    EXPECT_EQ(think_reply_view("<this", false, ThinkStart::kInReply).content, "<this");
}

TEST(ThinkReplyView, AReplyCutBeforeTheCloseTagIsReasoning) {
    // max_tokens ran out inside the block: like dsv4_reply_view, all reasoning.
    const ThinkReplyView mid = think_reply_view("<think>\nStill thinking </th", false,
                                                ThinkStart::kInReply);
    EXPECT_EQ(mid.reasoning, "Still thinking");  // "</th" held back, and the space
    EXPECT_EQ(mid.content, "");
    const ThinkReplyView fin = think_reply_view("<think>\nStill thinking </th", true,
                                                ThinkStart::kInReply);
    EXPECT_EQ(fin.reasoning, "Still thinking </th");
    EXPECT_EQ(fin.content, "");
}

TEST(ThinkReplyView, WhitespaceBeforeTheOpenTagIsSkipped) {
    const std::string reply = "\n<think>\nhm\n</think>\n\nHi";
    const ThinkReplyView v = think_reply_view(reply, true, ThinkStart::kInReply);
    EXPECT_EQ(v.reasoning, "hm");
    EXPECT_EQ(v.content, "Hi");
    const ThinkReplyView s = streamed(reply, ThinkStart::kInReply);
    EXPECT_EQ(s.reasoning, "hm");
    EXPECT_EQ(s.content, "Hi");
    // Whitespace then an answer is still content byte for byte.
    EXPECT_EQ(streamed("\n Hello", ThinkStart::kInReply).content, "\n Hello");
}

TEST(ThinkReplyView, AnOpenedPromptMakesTheReplyReasoningFirst) {
    const std::string reply = "The user greets me.\n</think>\n\nHi!";
    const ThinkReplyView v = think_reply_view(reply, true, ThinkStart::kOpened);
    EXPECT_EQ(v.reasoning, "The user greets me.");
    EXPECT_EQ(v.content, "Hi!");
    const ThinkReplyView s = streamed(reply, ThinkStart::kOpened);
    EXPECT_EQ(s.reasoning, v.reasoning);
    EXPECT_EQ(s.content, v.content);
}

// --- Through the chat route, with a scripted engine --------------------------

namespace {

constexpr int32_t kBase = 1000;

// Every request emits the scripted pieces in order, one token per step; token
// kBase + i decodes to pieces[i]. One token past the script carries the finish.
struct ScriptedForward {
    std::vector<std::string> pieces;
    std::map<uint64_t, int> produced;
    std::vector<std::vector<int32_t>> prompts;  // first-step ids, per request
    std::mutex mu;
    int32_t operator()(const tnd::BatchAssembler::AssembledBatch& b, const ServerSamplingParams&,
                       const std::vector<std::vector<int32_t>>*, const RowSampling*,
                       uint64_t* rid, int32_t* tok, bool* fin, int32_t*, int32_t*, int32_t*) {
        std::lock_guard<std::mutex> lk(mu);
        for (int i = 0; i < b.num_reqs; ++i) {
            rid[i] = b.req_ids[i];
            const int c = produced[b.req_ids[i]]++;
            if (c == 0)
                prompts.emplace_back(b.token_ids + b.query_start_loc[i],
                                     b.token_ids + b.query_start_loc[i + 1]);
            tok[i] = kBase + c;
            fin[i] = c >= static_cast<int>(pieces.size());
        }
        return b.num_reqs;
    }
};

std::string read_file(const std::string& path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// The test tokenizer; with `think_special`, `<think>` and `</think>` are added
// as special tokens.
std::string make_tokenizer_dir(bool think_special) {
    char tmpl[] = "/tmp/tnd_think_tok_XXXXXX";
    const char* d = ::mkdtemp(tmpl);
    if (d == nullptr) return "";
    json t = json::parse(read_file(std::string(TND_TEST_TOKENIZER_DIR) + "/tokenizer.json"));
    if (think_special) {
        int next = 0;
        for (const auto& [k, v] : t["model"]["vocab"].items()) next = std::max(next, v.get<int>() + 1);
        for (const auto& a : t["added_tokens"]) next = std::max(next, a["id"].get<int>() + 1);
        for (const char* s : {"<think>", "</think>"})
            t["added_tokens"].push_back({{"id", next++}, {"content", s}, {"single_word", false},
                                         {"lstrip", false}, {"rstrip", false},
                                         {"normalized", false}, {"special", true}});
    }
    std::ofstream(std::string(d) + "/tokenizer.json") << t.dump();
    return d;
}

class ThinkSplitHttp : public ::testing::Test {
protected:
    void start(std::vector<std::string> pieces, const char* source = kQwen3Template,
               bool think_special = false, bool with_grammar = false) {
        fwd_.pieces = std::move(pieces);
        dir_ = make_tokenizer_dir(think_special);
        ASSERT_FALSE(dir_.empty());
        tok_ = tnd::tokenize::Tokenizer::from_pretrained(dir_, 1);
        ASSERT_NE(tok_, nullptr);
        tmpl_.reset(new ChatTemplate(source));
        ServeConfig cfg;
        cfg.num_blocks = 256;
        cfg.block_size = 16;
        cfg.max_num_seqs = 4;
        cfg.max_num_tokens = 4096;
        if (with_grammar) {
            cfg.vocab_size = kFixtureVocab;
            cfg.logits_width = kFixtureVocab;
        }
        loop_.reset(new ServeLoop(cfg, std::ref(fwd_), [this](const std::vector<int32_t>& ids) {
            std::string out;
            for (int32_t id : ids) {
                const int i = id - kBase;
                if (i >= 0 && i < static_cast<int>(fwd_.pieces.size())) out += fwd_.pieces[i];
            }
            return out;
        }));
        loop_->start();
        server_.reset(new HttpServer(*loop_, *tmpl_, *tok_, "m", "127.0.0.1", 0));
        if (with_grammar) {
            // The scripted engine ignores the mask; the grammar only has to
            // compile so the request is served. The stop ids come from the
            // fixture directory (the copy above holds only tokenizer.json).
            auto fixture = tnd::tokenize::Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR);
            ASSERT_NE(fixture, nullptr);
            compiler_ = GrammarCompilerService::from_tokenizer_json(
                dir_ + "/tokenizer.json", cfg.vocab_size, fixture->stop_token_ids());
            server_->set_grammar_compiler(compiler_.get());
        }
        port_ = server_->prepare_and_bind();
        ASSERT_GT(port_, 0);
        thread_ = std::thread([this] { server_->listen_after_bind(); });
    }
    void TearDown() override {
        if (server_) {
            server_->stop();
            if (thread_.joinable()) thread_.join();
        }
        if (loop_) loop_->stop();
        server_.reset();
        loop_.reset();
        if (!dir_.empty()) {
            ::unlink((dir_ + "/tokenizer.json").c_str());
            ::rmdir(dir_.c_str());
        }
    }
    httplib::Result post(const std::string& b) {
        httplib::Client c("127.0.0.1", port_);
        c.set_read_timeout(20, 0);
        return c.Post("/v1/chat/completions", b, "application/json");
    }
    json message(const std::string& b) {
        auto r = post(b);
        EXPECT_TRUE(r);
        if (!r) return json();
        EXPECT_EQ(r->status, 200) << r->body;
        return json::parse(r->body)["choices"][0]["message"];
    }
    // The streamed reply's fields, concatenated over every chunk.
    std::pair<std::string, std::string> stream(const std::string& b) {
        std::string reasoning, content;
        auto r = post(b);
        EXPECT_TRUE(r);
        if (!r) return {};
        EXPECT_EQ(r->status, 200) << r->body;
        bool done = false;
        size_t pos = 0;
        for (size_t e; (e = r->body.find("\n\n", pos)) != std::string::npos; pos = e + 2) {
            const std::string frame = r->body.substr(pos, e - pos);
            if (frame == "data: [DONE]") {
                done = true;
                continue;
            }
            const json j = json::parse(frame.substr(6));
            if (j["choices"].empty()) continue;
            const json& d = j["choices"][0]["delta"];
            if (d.contains("reasoning_content"))
                reasoning += d["reasoning_content"].get<std::string>();
            if (d.contains("content") && d["content"].is_string())
                content += d["content"].get<std::string>();
            if (d.contains("tool_calls"))
                for (const json& tc : d["tool_calls"])
                    if (tc.contains("function") && tc["function"].contains("name"))
                        streamed_tool_names_ += tc["function"]["name"].get<std::string>();
        }
        EXPECT_TRUE(done) << r->body;
        return {reasoning, content};
    }

    ScriptedForward fwd_;
    std::string dir_;
    std::unique_ptr<tnd::tokenize::Tokenizer> tok_;
    std::unique_ptr<ChatTemplate> tmpl_;
    std::unique_ptr<GrammarCompilerService> compiler_;
    std::unique_ptr<ServeLoop> loop_;
    std::unique_ptr<HttpServer> server_;
    std::thread thread_;
    int port_ = 0;
    std::string streamed_tool_names_;  // tool-call names seen by stream()
};

// The reply Qwen3 writes in thinking mode, cut into pieces that split both tags.
const std::vector<std::string> kThinking = {"<think>", "\nOkay, the user", " says hi.\n</th",
                                            "ink>\n\n", "Hello", "!"};

}  // namespace

TEST_F(ThinkSplitHttp, AThinkingReplyGivesReasoningContentOnBothRoutes) {
    start(kThinking);
    const json msg = message(body(R"(,"max_tokens":32)"));
    EXPECT_EQ(msg["reasoning_content"], "Okay, the user says hi.");
    EXPECT_EQ(msg["content"], "Hello!");
    const auto [reasoning, content] = stream(body(R"(,"max_tokens":32,"stream":true)"));
    EXPECT_EQ(reasoning, "Okay, the user says hi.");
    EXPECT_EQ(content, "Hello!");
}

TEST_F(ThinkSplitHttp, EnableThinkingFalseReachesThePromptAndTheAnswerIsContent) {
    start({"Hello", "!"});
    const json msg =
        message(body(R"(,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false})"));
    EXPECT_EQ(msg["content"], "Hello!");
    EXPECT_FALSE(msg.contains("reasoning_content")) << msg;
    std::lock_guard<std::mutex> lk(fwd_.mu);
    ASSERT_EQ(fwd_.prompts.size(), 1u);
    EXPECT_EQ(fwd_.prompts[0],
              tok_->encode("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
                           "<think>\n\n</think>\n\n"));
}

TEST_F(ThinkSplitHttp, TheNoThinkEmptyBlockIsDroppedOnBothRoutes) {
    start({"<think>", "\n\n", "</think>", "\n\n", "Hello", "!"});
    const json msg = message(body(R"(,"max_tokens":32)"));
    EXPECT_EQ(msg["content"], "Hello!");
    EXPECT_FALSE(msg.contains("reasoning_content")) << msg;
    const auto [reasoning, content] = stream(body(R"(,"max_tokens":32,"stream":true)"));
    EXPECT_EQ(reasoning, "");
    EXPECT_EQ(content, "Hello!");
}

TEST_F(ThinkSplitHttp, AReplyCutBeforeTheCloseTagIsAllReasoning) {
    start({"<think>", "\nStill", " thinking </th"});
    const json msg = message(body(R"(,"max_tokens":32)"));
    EXPECT_EQ(msg["reasoning_content"], "Still thinking </th");
    EXPECT_EQ(msg["content"], "");
    const auto [reasoning, content] = stream(body(R"(,"max_tokens":32,"stream":true)"));
    EXPECT_EQ(reasoning, "Still thinking </th");
    EXPECT_EQ(content, "");
}

TEST_F(ThinkSplitHttp, ATemplateWithoutThinkKeepsTheReplyAsContent) {
    start(kThinking, kPlainTemplate);
    const json msg = message(body(R"(,"max_tokens":32)"));
    EXPECT_EQ(msg["content"], "<think>\nOkay, the user says hi.\n</think>\n\nHello!");
    EXPECT_FALSE(msg.contains("reasoning_content")) << msg;
}

TEST_F(ThinkSplitHttp, SpecialThinkTagsTurnTheSplitOff) {
    // A decode that skips special tokens would drop the tags the split reads.
    start(kThinking, kQwen3Template, /*think_special=*/true);
    EXPECT_TRUE(server_->think_tags_special());
    const json msg = message(body(R"(,"max_tokens":32)"));
    EXPECT_FALSE(msg.contains("reasoning_content")) << msg;
}

TEST_F(ThinkSplitHttp, AnOpenedPromptSplitsOnBothRoutes) {
    // QwQ / Qwen3-Thinking-2507: the prompt holds `<think>\n`, the reply only
    // closes it.
    start({"The user", " greets me.\n", "</think>", "\n\nHi!"}, kOpenedTemplate);
    const json msg = message(body(R"(,"max_tokens":32)"));
    EXPECT_EQ(msg["reasoning_content"], "The user greets me.");
    EXPECT_EQ(msg["content"], "Hi!");
    const auto [reasoning, content] = stream(body(R"(,"max_tokens":32,"stream":true)"));
    EXPECT_EQ(reasoning, "The user greets me.");
    EXPECT_EQ(content, "Hi!");
}

TEST_F(ThinkSplitHttp, AToolCallAfterTheCloseTagReachesTheHermesParser) {
    start({"<think>", "\nI should look it up.\n", "</think>\n\n", "<tool_call>\n",
           "{\"name\": \"get_weather\", ", "\"arguments\": {\"city\": \"Paris\"}}",
           "\n</tool_call>"},
          kQwen3ToolsTemplate);
    const json msg = message(body(std::string(kWeatherTool) + R"(,"max_tokens":32)"));
    EXPECT_EQ(msg["reasoning_content"], "I should look it up.");
    EXPECT_TRUE(msg["content"].is_null()) << msg;
    ASSERT_EQ(msg["tool_calls"].size(), 1u) << msg;
    EXPECT_EQ(msg["tool_calls"][0]["function"]["name"], "get_weather");
    EXPECT_EQ(msg["tool_calls"][0]["function"]["arguments"], "{\"city\": \"Paris\"}");
    const auto [reasoning, content] =
        stream(body(std::string(kWeatherTool) + R"(,"max_tokens":32,"stream":true)"));
    EXPECT_EQ(reasoning, "I should look it up.");
    EXPECT_EQ(content, "");
    EXPECT_EQ(streamed_tool_names_, "get_weather");
}

TEST_F(ThinkSplitHttp, AGrammarKeepsTheReplyInContentEvenWhenThePromptOpenedTheBlock) {
    // response_format constrains the reply from its first token, so it never
    // holds `</think>`: the JSON stays in content (no Jinja split), as it was
    // before the split existed.
    start({"{\"a\"", ": 1}"}, kOpenedTemplate, /*think_special=*/false, /*with_grammar=*/true);
    const std::string rf = R"(,"max_tokens":32,"response_format":{"type":"json_object"})";
    const json msg = message(body(rf));
    EXPECT_EQ(msg["content"], "{\"a\": 1}");
    EXPECT_FALSE(msg.contains("reasoning_content")) << msg;
    const auto [reasoning, content] = stream(body(rf + R"(,"stream":true)"));
    EXPECT_EQ(reasoning, "");
    EXPECT_EQ(content, "{\"a\": 1}");
}
