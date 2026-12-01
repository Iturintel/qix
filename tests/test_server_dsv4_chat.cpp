// DeepSeek-V4's chat format on the C++ server.
//
// 1. Parity: csrc/server/dsv4_chat.cpp renders every conversation of
//    tests/fixtures/server_dsv4_chat/expected.json to the exact string the
//    vendored Python encoder wrote (gen_expected.py regenerates the file).
//    String equality only: no real V4 tokenizer.json is in the repository.
// 2. HTTP: with a stand-in tokenizer that carries V4's format tokens, the
//    prompt that reaches the engine is the V4 rendering; without them the
//    newline join is unchanged; a tool message answers 400 and reaches nothing.

#include <gtest/gtest.h>

#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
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
#include "csrc/server/dsv4_chat.h"
#include "csrc/server/http_server.h"
#include "csrc/server/openai_schema.h"
#include "csrc/server/serve_loop.h"
#include "csrc/server/tnd_httplib.h"
#include "csrc/server/tool_calls.h"
#include "csrc/tokenize/tokenizer.h"

using namespace tnd::server;
using nlohmann::json;
using ojson = nlohmann::ordered_json;

namespace {

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream b;
    b << f.rdbuf();
    return b.str();
}

ChatCompletionRequest parse(const std::string& body) {
    return ChatCompletionRequest::from_json(body);
}

}  // namespace

TEST(Dsv4Chat, MatchesTheReferenceEncoder) {
    const std::string text = read_file(std::string(TND_TEST_DSV4_CHAT_DIR) + "/expected.json");
    ASSERT_FALSE(text.empty()) << "missing tests/fixtures/server_dsv4_chat/expected.json";
    // ordered_json: a tool schema must print in the order the client sent it.
    const ojson cases = ojson::parse(text);
    ASSERT_GE(cases.size(), 30u);
    size_t with_tools = 0;
    for (const auto& c : cases) {
        Dsv4Options opt;
        opt.thinking = c["thinking_mode"] == "thinking";
        opt.drop_thinking = c["drop_thinking"].get<bool>();
        if (c["reasoning_effort"].is_string())
            opt.reasoning_effort = c["reasoning_effort"].get<std::string>();
        const ojson tools = c.contains("tools") ? c["tools"] : ojson();
        with_tools += tools.is_array();
        EXPECT_EQ(dsv4_encode_messages(json::parse(c["messages"].dump()), opt, tools),
                  c["expected"].get<std::string>())
            << "case " << c["name"];
    }
    EXPECT_GE(with_tools, 7u);
}

// Tools, the parse half: the reference renders an assistant turn, the C++
// side reads it back the way the chat route does (split at </think>, parse,
// strip BOS/EOS from content) and gets what the reference parser gets.
TEST(Dsv4Chat, ParserRecoversWhatTheReferenceRendered) {
    const std::string text =
        read_file(std::string(TND_TEST_DSV4_CHAT_DIR) + "/parse_expected.json");
    ASSERT_FALSE(text.empty()) << "missing tests/fixtures/server_dsv4_chat/parse_expected.json";
    const json cases = json::parse(text);
    ASSERT_GE(cases.size(), 6u);
    const std::vector<std::string> bos_eos = {dsv4_format_tokens()[0], dsv4_format_tokens()[1]};
    for (const auto& c : cases) {
        SCOPED_TRACE(c["name"].get<std::string>());
        std::string answer = c["completion"].get<std::string>();
        std::string reasoning;
        if (c["thinking_mode"] == "thinking") {
            Dsv4ReplyView v = dsv4_reply_view(answer, /*final=*/true);
            answer = v.content;
            reasoning = v.reasoning;
        }
        ToolParseResult r = parse_tool_calls(ToolFormat::kDeepseekV4, answer);
        strip_special_texts(r.content, bos_eos, {});
        EXPECT_EQ(r.content, c["content"].get<std::string>());
        EXPECT_EQ(reasoning, c["reasoning_content"].get<std::string>());
        ASSERT_EQ(r.calls.size(), c["tool_calls"].size());
        for (size_t i = 0; i < r.calls.size(); ++i) {
            EXPECT_EQ(r.calls[i].name, c["tool_calls"][i]["name"].get<std::string>());
            EXPECT_EQ(r.calls[i].arguments, c["tool_calls"][i]["arguments"].get<std::string>());
            EXPECT_TRUE(json::accept(r.calls[i].arguments)) << r.calls[i].arguments;
        }
    }
}

TEST(Dsv4Chat, ParserEdgeCases) {
    const std::string open = "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"f\">\n";
    const std::string close = "</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    auto param = [](const std::string& k, const char* is_str, const std::string& v) {
        return "<｜DSML｜parameter name=\"" + k + "\" string=\"" + is_str + "\">" + v +
               "</｜DSML｜parameter>\n";
    };
    // A string="false" value that is not JSON is quoted (vLLM's fallback), so
    // `arguments` stays JSON; the reference would emit it verbatim.
    ToolParseResult r = parse_tool_calls(ToolFormat::kDeepseekV4,
                                         "x" + open + param("p", "false", "/tmp/a b") + close);
    ASSERT_EQ(r.calls.size(), 1u);
    EXPECT_EQ(r.content, "x");
    EXPECT_EQ(r.calls[0].arguments, "{\"p\": \"/tmp/a b\"}");
    // JSON that is valid is copied as written, spacing included.
    r = parse_tool_calls(ToolFormat::kDeepseekV4, open + param("n", "false", "[1,2]") + close);
    EXPECT_EQ(r.calls[0].arguments, "{\"n\": [1,2]}");
    // A duplicate parameter breaks the grammar: the block is content, "\n\n" included.
    const std::string dup = open + param("a", "true", "1") + param("a", "true", "2") + close;
    r = parse_tool_calls(ToolFormat::kDeepseekV4, "t" + dup);
    EXPECT_TRUE(r.calls.empty());
    EXPECT_EQ(r.content, "t" + dup);
    // Cut by max_tokens inside the block: no call, all content.
    r = parse_tool_calls(ToolFormat::kDeepseekV4, "t" + open + "<｜DSML｜param");
    EXPECT_TRUE(r.calls.empty());
    EXPECT_EQ(r.content, "t" + open + "<｜DSML｜param");
    // Cut right after a complete invoke: the reference's loop accepts it.
    r = parse_tool_calls(ToolFormat::kDeepseekV4, open + param("a", "true", "1") + "</｜DSML｜invoke");
    ASSERT_EQ(r.calls.size(), 1u);
    // Text after the block is dropped; a second call that breaks the grammar
    // after a good one is dropped too (the first cannot be taken back on a stream).
    r = parse_tool_calls(ToolFormat::kDeepseekV4,
                         open + "</｜DSML｜invoke>\n<｜DSML｜invoke name=\"g\">oops" + close + " tail");
    ASSERT_EQ(r.calls.size(), 1u);
    EXPECT_EQ(r.calls[0].arguments, "{}");
    EXPECT_EQ(r.content, "");
    // A missing string attribute is a grammar error (the reference's regex
    // requires it; vLLM reads it as "false").
    r = parse_tool_calls(ToolFormat::kDeepseekV4,
                         open + "<｜DSML｜parameter name=\"a\">1</｜DSML｜parameter>\n" + close);
    EXPECT_TRUE(r.calls.empty());
    // Text with no block, and text that only looks like the marker's start.
    r = parse_tool_calls(ToolFormat::kDeepseekV4, "a <｜DSML｜tool_call is not it\n\n");
    EXPECT_EQ(r.content, "a <｜DSML｜tool_call is not it\n\n");
    // The format follows the chat renderer, never the model's name.
    EXPECT_EQ(detect_tool_format(false, "", true), ToolFormat::kDeepseekV4);
    EXPECT_EQ(detect_tool_format(false, "", false), ToolFormat::kNone);
    EXPECT_STREQ(tool_format_name(ToolFormat::kDeepseekV4), "deepseek_v4");
    EXPECT_TRUE(dsv4_is_tool_markup("<｜DSML｜invoke"));
    EXPECT_FALSE(dsv4_is_tool_markup("<｜end▁of▁sentence｜>"));
}

TEST(Dsv4Chat, RefusesWhatItDoesNotRender) {
    Dsv4Options opt;
    // The renderer takes tool results and tool calls; what OpenAI cannot send,
    // or the reference cannot render, is still refused.
    const json msg_tools = json::parse(
        R"([{"role":"system","content":"s","tools":[{"type":"function","function":{"name":"f"}}]}])");
    EXPECT_THROW(dsv4_encode_messages(msg_tools, opt), ChatRequestError);
    for (const char* args : {R"({"a":1})", R"("[1,2]")", R"("\"s\"")"}) {
        const json calls = json::parse(
            std::string(R"([{"role":"user","content":"a"},{"role":"assistant","content":null,)"
                        R"("tool_calls":[{"id":"x","type":"function","function":{"name":"f",)"
                        R"("arguments":)") + args + "}}]}]");
        EXPECT_THROW(dsv4_encode_messages(calls, opt), ChatRequestError) << args;
    }
    const json bad_tool = json::parse(
        R"([{"role":"user","content":"a"},{"role":"tool","tool_call_id":"x","content":5}])");
    EXPECT_THROW(dsv4_encode_messages(bad_tool, opt), ChatRequestError);
    const json image = json::parse(
        R"([{"role":"user","content":[{"type":"image_url","image_url":{"url":"u"}}]}])");
    EXPECT_THROW(dsv4_encode_messages(image, opt), ChatRequestError);
    // Fields the reference never reads are ignored, as it ignores them.
    const json named = json::parse(
        R"([{"role":"user","content":"a","name":"n"},{"role":"assistant","content":"b","refusal":null,"tool_calls":[]}])");
    EXPECT_NO_THROW(dsv4_encode_messages(named, opt));
    // List content: text parts join with "\n\n" (plan decision 6).
    const json parts = json::parse(
        R"([{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}])");
    EXPECT_EQ(dsv4_encode_messages(parts, opt),
              "<｜begin▁of▁sentence｜><｜User｜>a\n\nb<｜Assistant｜></think>");
    // Request-level tools no longer stop the options step.
    EXPECT_NO_THROW(dsv4_options_from_request(parse(
        R"({"messages":[],"tools":[{"type":"function","function":{"name":"f"}}]})")));
}

TEST(Dsv4Chat, RequestControlsMapToTheEncoderOptions) {
    auto opts = [](const std::string& body) { return dsv4_options_from_request(parse(body)); };
    EXPECT_FALSE(opts(R"({"messages":[]})").thinking);  // default: chat (decision 3)
    EXPECT_TRUE(opts(R"({"chat_template_kwargs":{"thinking":true}})").thinking);
    EXPECT_TRUE(opts(R"({"chat_template_kwargs":{"enable_thinking":true}})").thinking);
    EXPECT_FALSE(opts(R"({"chat_template_kwargs":{"thinking":false}})").thinking);
    const Dsv4Options max = opts(R"({"reasoning_effort":"max"})");
    EXPECT_TRUE(max.thinking);
    EXPECT_EQ(max.reasoning_effort, "max");
    EXPECT_FALSE(opts(R"({"reasoning_effort":"none"})").thinking);
    EXPECT_FALSE(opts(R"({"reasoning_effort":"high","chat_template_kwargs":{"thinking":false}})")
                     .thinking);
    EXPECT_FALSE(opts(R"({"chat_template_kwargs":{"drop_thinking":false}})").drop_thinking);
    EXPECT_THROW(opts(R"({"chat_template_kwargs":{"thinking":"yes"}})"), ChatRequestError);
}

TEST(Dsv4Chat, ReplyViewSplitsAtThinkEndAndNeverTakesBack) {
    Dsv4ReplyView v = dsv4_reply_view("17*23 = 391</think>391<｜end▁of▁sentence｜>");
    EXPECT_EQ(v.reasoning, "17*23 = 391");
    EXPECT_EQ(v.content, "391");
    // Mid-stream: a trailing partial "</think>" is held back, nothing is content yet.
    v = dsv4_reply_view("thinking</thi");
    EXPECT_EQ(v.reasoning, "thinking");
    EXPECT_EQ(v.content, "");
    // Cut before </think>: all reasoning.
    v = dsv4_reply_view("still thinking");
    EXPECT_EQ(v.reasoning, "still thinking");
}

TEST(Dsv4Chat, FinalReplyViewKeepsATruncatedTail) {
    // max_tokens cut the reasoning at "a <": mid-stream the "<" waits, the
    // finished reply keeps it.
    EXPECT_EQ(dsv4_reply_view("a <").reasoning, "a ");
    Dsv4ReplyView v = dsv4_reply_view("a </thi", /*final=*/true);
    EXPECT_EQ(v.reasoning, "a </thi");
    EXPECT_EQ(v.content, "");
    v = dsv4_reply_view("r</think>ok", /*final=*/true);
    EXPECT_EQ(v.reasoning, "r");
    EXPECT_EQ(v.content, "ok");
}

TEST(Dsv4Chat, SelectionReadsTheTokenizerNotTheName) {
    std::string why;
    auto all = [](const std::string&) { return true; };
    auto none = [](const std::string&) { return false; };
    EXPECT_EQ(select_chat_format("{{x}}", all, &why), ChatTemplate::Format::kJinja);
    EXPECT_EQ(select_chat_format("", all, &why), ChatTemplate::Format::kDeepseekV4);
    EXPECT_EQ(select_chat_format("", none, &why), ChatTemplate::Format::kNewlineJoin);
    EXPECT_NE(why.find("missing"), std::string::npos);
}

namespace {

// Records the token ids of the first step: one request, one prompt row.
struct CaptureForward {
    std::mutex mu;
    std::vector<int32_t> first_step_ids;
    int steps = 0;
    int32_t operator()(const tnd::BatchAssembler::AssembledBatch& b,
                       const ServerSamplingParams&,
                       const std::vector<std::vector<int32_t>>*, const RowSampling*,
                       uint64_t* rid, int32_t* tok, bool* fin, int32_t*, int32_t*,
                       int32_t*) {
        std::lock_guard<std::mutex> lk(mu);
        if (steps++ == 0)
            first_step_ids.assign(b.token_ids, b.token_ids + b.num_tokens);
        for (int i = 0; i < b.num_reqs; ++i) {
            rid[i] = b.req_ids[i];
            tok[i] = 100;
            fin[i] = true;
        }
        return b.num_reqs;
    }
};

// A tokenizer directory: the in-repo fixture, plus (when `v4`) DeepSeek-V4's
// six format tokens appended to "added_tokens". Built at run time, so the
// repository holds no second 700 KB tokenizer.json.
std::string make_tokenizer_dir(bool v4) {
    char tmpl[] = "/tmp/tnd_dsv4_tok_XXXXXX";
    const char* d = ::mkdtemp(tmpl);
    if (d == nullptr) return "";
    json t = json::parse(read_file(std::string(TND_TEST_TOKENIZER_DIR) + "/tokenizer.json"));
    if (v4) {
        int next = 0;
        for (const auto& [k, v] : t["model"]["vocab"].items()) next = std::max(next, v.get<int>() + 1);
        for (const auto& a : t["added_tokens"]) next = std::max(next, a["id"].get<int>() + 1);
        for (const auto& s : dsv4_format_tokens())
            t["added_tokens"].push_back({{"id", next++}, {"content", s}, {"single_word", false},
                                         {"lstrip", false}, {"rstrip", false},
                                         {"normalized", false}, {"special", true}});
    }
    std::ofstream(std::string(d) + "/tokenizer.json") << t.dump();
    return d;
}

class Dsv4ChatHttp : public ::testing::Test {
protected:
    void start(bool v4) {
        dir_ = make_tokenizer_dir(v4);
        ASSERT_FALSE(dir_.empty());
        tok_ = tnd::tokenize::Tokenizer::from_pretrained(dir_, 1);
        ASSERT_NE(tok_, nullptr);
        const auto fmt = select_chat_format(
            tok_->chat_template(),
            [this](const std::string& s) { return tok_->has_added_token(s); }, nullptr);
        tmpl_.reset(fmt == ChatTemplate::Format::kDeepseekV4
                        ? new ChatTemplate(ChatTemplate::deepseek_v4())
                        : new ChatTemplate(tok_->chat_template()));
        ServeConfig cfg;
        cfg.num_blocks = 64;
        cfg.block_size = 16;
        cfg.max_num_seqs = 4;
        cfg.max_num_tokens = 1024;
        loop_.reset(new ServeLoop(cfg, std::ref(fwd_), [](const std::vector<int32_t>& ids) {
            return std::string(ids.size(), 'x');
        }));
        loop_->start();
        server_.reset(new HttpServer(*loop_, *tmpl_, *tok_, "m", "127.0.0.1", 0));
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
    httplib::Result post(const std::string& body) {
        httplib::Client c("127.0.0.1", port_);
        c.set_read_timeout(10, 0);
        return c.Post("/v1/chat/completions", body, "application/json");
    }

    CaptureForward fwd_;
    std::string dir_;
    std::unique_ptr<tnd::tokenize::Tokenizer> tok_;
    std::unique_ptr<ChatTemplate> tmpl_;
    std::unique_ptr<ServeLoop> loop_;
    std::unique_ptr<HttpServer> server_;
    std::thread thread_;
    int port_ = 0;
};

const char kBody[] =
    R"({"model":"m","max_tokens":1,"messages":[{"role":"system","content":"be brief"},)"
    R"({"role":"user","content":"what is 17 times 23"}]})";

}  // namespace

TEST_F(Dsv4ChatHttp, AV4TokenizerSendsTheEngineTheV4Prompt) {
    start(/*v4=*/true);
    ASSERT_EQ(tmpl_->format(), ChatTemplate::Format::kDeepseekV4);
    auto r = post(kBody);
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200) << r->body;
    const std::vector<int32_t> want = tok_->encode(
        "<｜begin▁of▁sentence｜>be brief<｜User｜>what is 17 times 23<｜Assistant｜></think>");
    std::lock_guard<std::mutex> lk(fwd_.mu);
    EXPECT_EQ(fwd_.first_step_ids, want);
    // The four role/sequence tokens are single ids in the prompt the engine saw.
    EXPECT_EQ(json::parse(r->body)["usage"]["prompt_tokens"].get<int>(),
              static_cast<int>(want.size()));
}

TEST_F(Dsv4ChatHttp, ATokenizerWithoutThemKeepsTheNewlineJoin) {
    start(/*v4=*/false);
    ASSERT_EQ(tmpl_->format(), ChatTemplate::Format::kNewlineJoin);
    auto r = post(kBody);
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200) << r->body;
    std::lock_guard<std::mutex> lk(fwd_.mu);
    EXPECT_EQ(fwd_.first_step_ids, tok_->encode("be brief\nwhat is 17 times 23\n"));
}

TEST_F(Dsv4ChatHttp, WhatTheV4RendererCannotRenderIs400AndReachesNothing) {
    start(/*v4=*/true);
    auto r = post(R"({"model":"m","messages":[{"role":"user","content":"a"},)"
                  R"({"role":"assistant","content":null,"tool_calls":[{"id":"c","type":"function",)"
                  R"("function":{"name":"f","arguments":"[1]"}}]}]})");
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 400);
    EXPECT_NE(r->body.find("JSON object"), std::string::npos) << r->body;
    std::lock_guard<std::mutex> lk(fwd_.mu);
    EXPECT_EQ(fwd_.steps, 0);
}

// --- Tool calls through the chat route, with a scripted engine ----

namespace {

constexpr int32_t kBase = 1000;

// Every request emits the scripted pieces in order, one token per step; token
// kBase + i decodes to pieces[i]. One token past the script, decoding to "",
// carries the finish.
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

class Dsv4ToolsHttp : public ::testing::Test {
protected:
    void start(std::vector<std::string> pieces) {
        fwd_.pieces = std::move(pieces);
        dir_ = make_tokenizer_dir(/*v4=*/true);
        ASSERT_FALSE(dir_.empty());
        tok_ = tnd::tokenize::Tokenizer::from_pretrained(dir_, 1);
        ASSERT_NE(tok_, nullptr);
        tmpl_.reset(new ChatTemplate(ChatTemplate::deepseek_v4()));
        ServeConfig cfg;
        cfg.num_blocks = 256;
        cfg.block_size = 16;
        cfg.max_num_seqs = 4;
        cfg.max_num_tokens = 4096;
        // Two decoders, as on a tokenizer that marks the DSML tags special:
        // the default one (skip_special_tokens) drops every piece that holds
        // DSML markup; the keep-special one returns every piece. A V4 tool
        // request must pick the second (http_server.cpp, tool_decode_specials_),
        // or its tool calls never reach the parser.
        auto decode = [this](const std::vector<int32_t>& ids, bool keep_special) {
            std::string out;
            for (int32_t id : ids) {
                const int i = id - kBase;
                if (i < 0 || i >= static_cast<int>(fwd_.pieces.size())) continue;
                if (!keep_special && fwd_.pieces[i].find("｜DSML｜") != std::string::npos)
                    continue;
                out += fwd_.pieces[i];
            }
            return out;
        };
        loop_.reset(new ServeLoop(cfg, std::ref(fwd_), [decode](const std::vector<int32_t>& ids) {
            return decode(ids, false);
        }));
        loop_->set_keep_special_decode(
            [decode](const std::vector<int32_t>& ids) { return decode(ids, true); });
        loop_->start();
        server_.reset(new HttpServer(*loop_, *tmpl_, *tok_, "m", "127.0.0.1", 0));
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
    httplib::Result post(const std::string& body) {
        httplib::Client c("127.0.0.1", port_);
        c.set_read_timeout(20, 0);
        return c.Post("/v1/chat/completions", body, "application/json");
    }
    // The `data:` frames of a streamed reply, before [DONE].
    std::vector<json> post_stream(const std::string& body) {
        std::vector<json> chunks;
        auto r = post(body);
        EXPECT_TRUE(r);
        if (!r) return chunks;
        EXPECT_EQ(r->status, 200) << r->body;
        bool done = false;
        size_t pos = 0;
        for (size_t e; (e = r->body.find("\n\n", pos)) != std::string::npos; pos = e + 2) {
            const std::string frame = r->body.substr(pos, e - pos);
            if (frame == "data: [DONE]") done = true;
            else chunks.push_back(json::parse(frame.substr(6)));
        }
        EXPECT_TRUE(done) << r->body;
        return chunks;
    }

    ScriptedForward fwd_;
    std::string dir_;
    std::unique_ptr<tnd::tokenize::Tokenizer> tok_;
    std::unique_ptr<ChatTemplate> tmpl_;
    std::unique_ptr<ServeLoop> loop_;
    std::unique_ptr<HttpServer> server_;
    std::thread thread_;
    int port_ = 0;
};

const char kV4Tools[] =
    R"([{"type":"function","function":{"name":"get_weather","description":"Weather.",)"
    R"("parameters":{"type":"object","properties":{"city":{"type":"string"},)"
    R"("days":{"type":"integer"}}}}}])";

std::string v4_body(const std::string& extra) {
    return std::string(R"({"model":"m","max_tokens":64,"messages":[{"role":"user",)"
                       R"("content":"Weather in Paris?"}],"tools":)") +
           kV4Tools + extra + "}";
}

// The reply as the model writes it, cut into decode pieces that split every
// marker: reasoning, </think>, a little text, then one DSML call.
const std::vector<std::string> kThinkingCall = {
    "Look it", " up.</th", "ink>Checking.\n", "\n<｜DSML｜tool_",
    "calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"city\" string=\"tr",
    "ue\">Paris</｜DSML｜parameter>\n<｜DSML｜parameter name=\"days\" string=\"false\">3",
    "</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>", "<｜end▁of▁sentence｜>"};

}  // namespace

// The ticket's done-criterion, non-streaming: the tools reach the prompt and a
// DSML reply comes back as an OpenAI tool call.
TEST_F(Dsv4ToolsHttp, ACallComesBackInTheOpenAiShapeAndTheToolsReachThePrompt) {
    start({"\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n",
           "<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>\n",
           "</｜DSML｜invoke>\n</｜DSML｜tool_calls>", "<｜end▁of▁sentence｜>"});
    auto r = post(v4_body(""));
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200) << r->body;
    const json j = json::parse(r->body);
    EXPECT_EQ(j["choices"][0]["finish_reason"], "tool_calls");
    const json& msg = j["choices"][0]["message"];
    EXPECT_TRUE(msg["content"].is_null()) << r->body;
    ASSERT_EQ(msg["tool_calls"].size(), 1u) << r->body;
    EXPECT_EQ(msg["tool_calls"][0]["type"], "function");
    EXPECT_EQ(msg["tool_calls"][0]["function"]["name"], "get_weather");
    EXPECT_EQ(msg["tool_calls"][0]["function"]["arguments"], "{\"city\": \"Paris\"}");
    // The engine saw the V4 rendering with the tools block.
    const std::string want = dsv4_encode_messages(
        json::parse(R"([{"role":"user","content":"Weather in Paris?"}])"), Dsv4Options{},
        ojson::parse(kV4Tools));
    EXPECT_NE(want.find("## Tools"), std::string::npos);
    std::lock_guard<std::mutex> lk(fwd_.mu);
    ASSERT_EQ(fwd_.prompts.size(), 1u);
    EXPECT_EQ(fwd_.prompts[0], tok_->encode(want));
}

// A tool result conversation renders (no 400) and a text answer keeps no EOS.
TEST_F(Dsv4ToolsHttp, AToolResultTurnRendersAndATextAnswerIsContent) {
    start({"It is ", "sunny.", "<｜end▁of▁sentence｜>"});
    auto r = post(std::string(R"({"model":"m","messages":[{"role":"user","content":"Weather?"},)"
                              R"({"role":"assistant","content":null,"tool_calls":[{"id":"c1",)"
                              R"("type":"function","function":{"name":"get_weather",)"
                              R"("arguments":"{\"city\": \"Paris\"}"}}]},)"
                              R"({"role":"tool","tool_call_id":"c1","content":"Sunny"}],"tools":)") +
                  kV4Tools + "}");
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200) << r->body;
    const json msg = json::parse(r->body)["choices"][0]["message"];
    EXPECT_EQ(msg["content"], "It is sunny.");
    EXPECT_FALSE(msg.contains("tool_calls"));
    EXPECT_EQ(json::parse(r->body)["choices"][0]["finish_reason"], "stop");
}

// Thinking + a call: reasoning_content, content and tool_calls on both routes,
// and the stream never sends a byte of a marker as content or reasoning.
TEST_F(Dsv4ToolsHttp, AThinkingReplyThatEndsInACallGivesTheSameFieldsOnBothRoutes) {
    start(kThinkingCall);
    const std::string think = R"(,"chat_template_kwargs":{"thinking":true})";
    auto r = post(v4_body(think));
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200) << r->body;
    const json j = json::parse(r->body);
    const json& msg = j["choices"][0]["message"];
    EXPECT_EQ(j["choices"][0]["finish_reason"], "tool_calls");
    EXPECT_EQ(msg["reasoning_content"], "Look it up.");
    EXPECT_EQ(msg["content"], "Checking.");
    ASSERT_EQ(msg["tool_calls"].size(), 1u) << r->body;
    const std::string args = msg["tool_calls"][0]["function"]["arguments"];
    EXPECT_EQ(args, "{\"city\": \"Paris\", \"days\": 3}");

    const std::vector<json> c = post_stream(v4_body(think + R"(,"stream":true)"));
    ASSERT_GE(c.size(), 3u);
    EXPECT_EQ(c[0]["choices"][0]["delta"], json({{"role", "assistant"}, {"content", ""}}));
    std::string reasoning, content, name, streamed_args;
    int calls = 0;
    for (size_t i = 1; i < c.size(); ++i) {
        const json& d = c[i]["choices"][0]["delta"];
        if (d.contains("reasoning_content")) reasoning += d["reasoning_content"].get<std::string>();
        if (d.contains("content") && d["content"].is_string()) {
            content += d["content"].get<std::string>();
            EXPECT_EQ(std::string("Checking.").compare(0, content.size(), content), 0)
                << "a marker byte was sent as content: " << content;
        }
        if (d.contains("tool_calls"))
            for (const json& e : d["tool_calls"]) {
                if (e.contains("id")) {
                    ++calls;
                    name = e["function"]["name"];
                } else {
                    streamed_args += e["function"]["arguments"].get<std::string>();
                }
            }
    }
    EXPECT_EQ(reasoning, "Look it up.");
    EXPECT_EQ(content, "Checking.");
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(name, "get_weather");
    EXPECT_EQ(streamed_args, args);
    EXPECT_EQ(c.back()["choices"][0]["finish_reason"], "tool_calls");
}

// Review of PR #1090 (2026-11-29): `response_format` on a DeepSeek-V4 request in
// thinking mode is a 400 that names thinking mode. The grammar would start at the
// first token, ahead of the reasoning the reply opens with, so the JSON would land
// in `reasoning_content` and `content` would be cut. A chat-mode request is not
// refused for this reason (this fixture has no grammar compiler, so it reaches the
// "not available" refusal instead).
TEST_F(Dsv4ToolsHttp, AResponseFormatInThinkingModeIsFourHundredNamingThinking) {
    start(kThinkingCall);
    const std::string rf = R"(,"response_format":{"type":"json_object"})";
    for (const std::string think : {std::string(R"(,"chat_template_kwargs":{"thinking":true})"),
                                    std::string(R"(,"reasoning_effort":"high")")}) {
        auto r = post(v4_body(think + rf));
        ASSERT_TRUE(r);
        EXPECT_EQ(r->status, 400) << r->body;
        const std::string msg = json::parse(r->body)["error"]["message"];
        EXPECT_NE(msg.find("thinking mode"), std::string::npos) << msg;
    }
    auto chat_mode = post(v4_body(rf));
    ASSERT_TRUE(chat_mode);
    const std::string msg = json::parse(chat_mode->body)["error"]["message"];
    EXPECT_EQ(msg.find("thinking mode"), std::string::npos) << msg;
    std::lock_guard<std::mutex> lk(fwd_.mu);
    EXPECT_TRUE(fwd_.prompts.empty()) << "a refused request must not reach the engine";
}
