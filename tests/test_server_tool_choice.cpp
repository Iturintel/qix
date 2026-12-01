// A forced tool choice on the C++ OpenAI server: `tool_choice`
// "required" and a named function.
//
// GPU-free. The HTTP tests run a real ServeLoop with a stub forward, a real
// HttpServer, the in-repo tokenizer fixture (a 30,522-token WordPiece
// vocabulary) and a GrammarCompilerService built from that fixture, as
// py_module.cpp builds it at start-up. The stub emits a scripted reply one
// token per step and records, for every step, whether the row's token mask
// allowed the scripted token: the reply is "conforming" by the engine's own
// mask, not by the test's opinion.
#include <gtest/gtest.h>

#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "csrc/server/tnd_httplib.h"
#include <nlohmann/json.hpp>

#include "csrc/sampling/grammar_state.h"
#include "csrc/server/chat_template.h"
#include "csrc/server/grammar_compiler.h"
#include "csrc/server/http_server.h"
#include "csrc/server/openai_schema.h"
#include "csrc/server/serve_loop.h"
#include "csrc/server/tool_calls.h"
#include "csrc/tokenize/tokenizer.h"

using namespace tnd::server;
using nlohmann::json;
using ojson = nlohmann::ordered_json;

namespace {

// A Hermes-style template: detect_tool_format reads the tags and the two keys.
const char kHermesTemplate[] =
    "{%- if tools %}<|im_start|>system\n<tools>"
    "{%- for tool in tools %}\n{{ tool | tojson }}{%- endfor %}\n</tools>\n"
    "Answer with <tool_call>{\"name\": NAME, \"arguments\": ARGS}</tool_call><|im_end|>\n"
    "{%- endif %}"
    "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n{%- endif %}";

// Two tools. Every name and key is one token of the fixture vocabulary.
const char kWeather[] =
    "{\"type\":\"function\",\"function\":{\"name\":\"weather\",\"parameters\":{\"type\":\"object\","
    "\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}";
const char kTime[] =
    "{\"type\":\"function\",\"function\":{\"name\":\"time\",\"parameters\":{\"type\":\"object\","
    "\"properties\":{\"zone\":{\"type\":\"string\"}},\"required\":[\"zone\"]}}}";

std::string two_tools() { return std::string(",\"tools\":[") + kWeather + "," + kTime + "]"; }
const char kRequired[] = ",\"tool_choice\":\"required\"";
const char kNamedWeather[] =
    ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"weather\"}}";

ChatCompletionRequest request(const std::string& extra) {
  return ChatCompletionRequest::from_json(
      "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]" + extra + "}");
}

}  // namespace

// --- The schema ---------------------------------------------------------------

// Named: the schema is the function's own `parameters`, key order kept; a tool
// with no parameters still constrains the arguments to a JSON object (vLLM
// _params_or_empty_object).
TEST(ForcedToolChoice, ANamedFunctionsSchemaIsItsParameters) {
  const auto r = request(two_tools() + kNamedWeather);
  ASSERT_TRUE(tool_choice_forced(r));
  EXPECT_EQ(forced_tool_schema(r).dump(),
            "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},"
            "\"required\":[\"city\"]}");
  const GrammarSpec g = forced_tool_grammar(r);
  EXPECT_EQ(g.kind, GrammarSpec::Kind::kJsonSchema);
  EXPECT_EQ(g.text, forced_tool_schema(r).dump());

  const auto bare = request(
      ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"ping\"}}],"
      "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"ping\"}}");
  EXPECT_EQ(forced_tool_schema(bare).dump(), "{\"type\":\"object\",\"properties\":{}}");
  EXPECT_FALSE(tool_choice_forced(request(two_tools())));  // auto
}

// Required with two tools: vLLM's _get_json_schema_from_tools, key for key.
TEST(ForcedToolChoice, RequiredListsEveryDeclaredToolAsOneAlternative) {
  const ojson s = forced_tool_schema(request(two_tools() + kRequired));
  const ojson want = ojson::parse(
      "{\"type\":\"array\",\"minItems\":1,\"items\":{\"type\":\"object\",\"anyOf\":["
      "{\"properties\":{\"name\":{\"type\":\"string\",\"enum\":[\"weather\"]},\"parameters\":"
      "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}},"
      "\"required\":[\"name\",\"parameters\"]},"
      "{\"properties\":{\"name\":{\"type\":\"string\",\"enum\":[\"time\"]},\"parameters\":"
      "{\"type\":\"object\",\"properties\":{\"zone\":{\"type\":\"string\"}},\"required\":[\"zone\"]}},"
      "\"required\":[\"name\",\"parameters\"]}]}}");
  EXPECT_EQ(s.dump(), want.dump());

  // parallel_tool_calls false is the only thing that adds maxItems.
  const ojson one = forced_tool_schema(
      request(two_tools() + kRequired + ",\"parallel_tool_calls\":false"));
  EXPECT_EQ(one["maxItems"], 1);
  EXPECT_FALSE(s.contains("maxItems"));

  // `$defs` move to the top; one name with two schemas is refused.
  const std::string with_defs =
      ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"a\",\"parameters\":{\"type\":"
      "\"object\",\"properties\":{\"p\":{\"$ref\":\"#/$defs/P\"}},\"$defs\":{\"P\":{\"type\":"
      "\"string\"}}}}},{\"type\":\"function\",\"function\":{\"name\":\"b\",\"parameters\":{\"type\":"
      "\"object\",\"$defs\":{\"P\":{\"type\":\"TYPE\"}}}}}]";
  auto defs_body = [&](const std::string& type) {
    std::string b = with_defs;
    b.replace(b.find("TYPE"), 4, type);
    return b + kRequired;
  };
  const ojson merged = forced_tool_schema(request(defs_body("string")));
  EXPECT_EQ(merged["$defs"].dump(), "{\"P\":{\"type\":\"string\"}}");
  EXPECT_FALSE(merged["items"]["anyOf"][0]["properties"]["parameters"].contains("$defs"));
  EXPECT_THROW(forced_tool_schema(request(defs_body("integer"))), std::invalid_argument);
}

// What check_tool_request still refuses: a forced choice on a Harmony model.
TEST(ForcedToolChoice, OnlyAHarmonyModelRefusesAForcedChoiceUpFront) {
  for (const char* choice : {kRequired, kNamedWeather}) {
    const auto r = request(two_tools() + choice);
    EXPECT_NO_THROW(check_tool_request(r, ToolFormat::kHermes));
    EXPECT_THROW(check_tool_request(r, ToolFormat::kHarmony), std::invalid_argument);
    EXPECT_THROW(check_tool_request(r, ToolFormat::kNone), std::invalid_argument);
  }
}

// Review of PR #1090: a client's response_format on a Harmony model is refused
// up front; the same request is served on a Hermes model, and a Harmony request
// with no constraint is not refused.
TEST(ForcedToolChoice, AHarmonyModelRefusesAResponseFormat) {
  const auto rf = request(",\"response_format\":{\"type\":\"json_object\"}");
  EXPECT_THROW(check_structured_output_request(rf, ToolFormat::kHarmony), std::invalid_argument);
  EXPECT_NO_THROW(check_structured_output_request(rf, ToolFormat::kHermes));
  EXPECT_NO_THROW(check_structured_output_request(request(""), ToolFormat::kHarmony));
}

// --- The reply: both routes ---------------------------------------------------

namespace {

struct Streamed {
  std::vector<ParsedToolCall> calls;
  std::vector<std::string> ids;
};

// Adds one delta to `out` the way an OpenAI client accumulates tool calls.
void accumulate(const json& tool_calls, Streamed* out) {
  if (tool_calls.is_null()) return;
  ASSERT_TRUE(tool_calls.is_array());
  ASSERT_FALSE(tool_calls.empty());
  for (const json& e : tool_calls) {
    const size_t i = e["index"].get<size_t>();
    if (e.contains("id")) {
      ASSERT_EQ(i, out->calls.size());
      EXPECT_EQ(e["type"], "function");
      out->ids.push_back(e["id"].get<std::string>());
      out->calls.push_back({e["function"]["name"].get<std::string>(),
                            e["function"]["arguments"].get<std::string>()});
    } else {
      ASSERT_LT(i, out->calls.size());
      EXPECT_FALSE(e["function"].contains("name"));
      out->calls[i].arguments += e["function"]["arguments"].get<std::string>();
    }
  }
}

// The ticket's given decision 3: the stream's fragments add up to the
// non-streaming arguments, with the reply split at every byte in turn and
// then one byte at a time.
void expect_stream_equals_whole(ToolChoice choice, const std::string& name, bool parallel,
                                const std::string& text) {
  ToolParseResult whole = parse_forced_tool_calls(choice, name, text);
  if (!parallel && whole.calls.size() > 1) whole.calls.resize(1);
  std::vector<std::vector<std::string>> splits;
  for (size_t k = 0; k <= text.size(); ++k) splits.push_back({text.substr(0, k), text.substr(k)});
  std::vector<std::string> bytes;
  for (char c : text) bytes.push_back(std::string(1, c));
  splits.push_back(bytes);
  for (size_t n = 0; n < splits.size(); ++n) {
    SCOPED_TRACE("split " + std::to_string(n) + " of " + text);
    ForcedToolStream fs(choice, name, parallel);
    Streamed got;
    for (const std::string& piece : splits[n]) {
      const ToolStreamDelta d = fs.push(piece, false);
      EXPECT_TRUE(d.content.empty());
      accumulate(d.tool_calls, &got);
    }
    accumulate(fs.push("", true).tool_calls, &got);
    ASSERT_EQ(got.calls.size(), whole.calls.size());
    for (size_t i = 0; i < whole.calls.size(); ++i) {
      EXPECT_EQ(got.calls[i].name, whole.calls[i].name);
      EXPECT_EQ(got.calls[i].arguments, whole.calls[i].arguments);  // byte for byte
      EXPECT_TRUE(std::regex_match(got.ids[i], std::regex("^chatcmpl-tool-[0-9a-f]{16}$")));
    }
    EXPECT_EQ(fs.calls_sent(), !whole.calls.empty());
  }
}

}  // namespace

TEST(ForcedToolChoice, TheReplyIsReadAsVllmReadsIt) {
  // Named: the arguments are the reply text as written; blank text is no call.
  ToolParseResult r = parse_forced_tool_calls(ToolChoice::kNamed, "weather", "{\"city\":  \"Paris\"}");
  ASSERT_EQ(r.calls.size(), 1u);
  EXPECT_EQ(r.calls[0].name, "weather");
  EXPECT_EQ(r.calls[0].arguments, "{\"city\":  \"Paris\"}");
  EXPECT_EQ(r.content, "");
  EXPECT_TRUE(parse_forced_tool_calls(ToolChoice::kNamed, "weather", " \n").calls.empty());

  // Required: one call per element, arguments re-printed as json.dumps does.
  r = parse_forced_tool_calls(
      ToolChoice::kRequired, "",
      "[{\"name\":\"weather\",\"parameters\":{\"city\":\"Paris\",\"n\":[1,2]}},"
      " {\"name\": \"time\", \"parameters\": {\"zone\": \"utc\"}}]");
  ASSERT_EQ(r.calls.size(), 2u);
  EXPECT_EQ(r.calls[0].name, "weather");
  EXPECT_EQ(r.calls[0].arguments, "{\"city\": \"Paris\", \"n\": [1, 2]}");
  EXPECT_EQ(r.calls[1].name, "time");
  EXPECT_EQ(r.calls[1].arguments, "{\"zone\": \"utc\"}");
  // Not a whole valid list (cut by max_tokens, or one bad element): no call.
  for (const char* bad : {"[{\"name\":\"weather\",\"parameters\":{\"city\":\"Par", "{\"name\":\"a\"}",
                          "[{\"name\":\"weather\",\"parameters\":{}},{\"name\":7}]", ""})
    EXPECT_TRUE(parse_forced_tool_calls(ToolChoice::kRequired, "", bad).calls.empty()) << bad;
}

TEST(ForcedToolChoice, EveryByteSplitOfAStreamGivesTheNonStreamingArguments) {
  expect_stream_equals_whole(ToolChoice::kNamed, "weather", true, "{\"city\": \"Par\\\"is\"}");
  const std::string two =
      "[{\"name\":\"weather\",\"parameters\":{\"city\":\"P}a]r\\\"is\",\"n\":[1,{\"a\":2}]}},\n"
      " {\"name\": \"time\", \"parameters\": {\"zone\": \"utc\"}}]";
  expect_stream_equals_whole(ToolChoice::kRequired, "", true, two);
  expect_stream_equals_whole(ToolChoice::kRequired, "", /*parallel=*/false, two);
  expect_stream_equals_whole(ToolChoice::kRequired, "", true, "[{\"name\":\"time\",\"parameters\":{}}]");
}

// --- HTTP ---------------------------------------------------------------------

namespace {

constexpr int kFixtureVocab = 30522;  // tests/fixtures/tokenizer/tokenizer.json
constexpr int kMaskWords = (kFixtureVocab + 31) / 32;

// The stub engine. Every request emits `script` (token ids) in order, one per
// step, then the lowest token its mask allows (after a complete reply that is
// a stop token) with the finish flag.
struct MaskedScript {
  std::vector<int32_t> script;
  std::mutex mu;
  std::map<uint64_t, int> produced;
  std::vector<int32_t> grammar_rows;  // per step
  int steps_with_all_ones_mask = 0;
  int scripted_tokens_the_mask_forbade = 0;
  std::vector<int32_t> finishing_tokens;

  int32_t operator()(const tnd::BatchAssembler::AssembledBatch& b, const ServerSamplingParams&,
                     const std::vector<std::vector<int32_t>>*, const RowSampling*, uint64_t* rid,
                     int32_t* tok, bool* fin, int32_t*, int32_t*, int32_t*) {
    std::lock_guard<std::mutex> lk(mu);
    grammar_rows.push_back(b.num_grammar_rows);
    for (int i = 0; i < b.num_reqs; ++i) {
      const uint32_t* m = b.logit_bitmasks + static_cast<size_t>(i) * kMaskWords;
      bool all_ones = true;
      int32_t lowest = -1;
      for (int w = 0; w < kMaskWords; ++w) {
        if (m[w] != 0xFFFFFFFFu) all_ones = false;
        if (lowest < 0 && m[w] != 0) lowest = w * 32 + __builtin_ctz(m[w]);
      }
      steps_with_all_ones_mask += all_ones;
      rid[i] = b.req_ids[i];
      const int c = produced[b.req_ids[i]]++;
      if (c < static_cast<int>(script.size())) {
        tok[i] = script[c];
        if (((m[tok[i] / 32] >> (tok[i] % 32)) & 1u) == 0) ++scripted_tokens_the_mask_forbade;
        fin[i] = false;
      } else {
        tok[i] = lowest < 0 ? 0 : lowest;
        finishing_tokens.push_back(tok[i]);
        fin[i] = true;
      }
    }
    return b.num_reqs;
  }
};

class ToolChoiceHttpTest : public ::testing::Test {
 protected:
  // `pieces` are tokens of the fixture vocabulary; joined, they are the reply.
  void start(const std::vector<std::string>& pieces, ServeConfig cfg = base_config()) {
    std::ifstream f(std::string(TND_TEST_TOKENIZER_DIR) + "/tokenizer.json");
    const json vocab = json::parse(f)["model"]["vocab"];
    id_to_text_.clear();
    for (const std::string& p : pieces) {
      ASSERT_TRUE(vocab.contains(p)) << p;
      const int32_t id = vocab[p].get<int32_t>();
      fwd_.script.push_back(id);
      id_to_text_[id] = p;
    }
    tok_ = tnd::tokenize::Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR);
    ASSERT_NE(tok_, nullptr);
    tmpl_.reset(new ChatTemplate(kHermesTemplate, "", ""));
    loop_.reset(new ServeLoop(cfg, std::ref(fwd_), [this](const std::vector<int32_t>& ids) {
      std::string out;  // the finishing stop token decodes to nothing
      for (int32_t id : ids) {
        auto it = id_to_text_.find(id);
        if (it != id_to_text_.end()) out += it->second;
      }
      return out;
    }));
    loop_->start();
    server_.reset(new HttpServer(*loop_, *tmpl_, *tok_, "test-model", "127.0.0.1", 0));
    compiler_ = GrammarCompilerService::from_tokenizer_json(
        std::string(TND_TEST_TOKENIZER_DIR) + "/tokenizer.json", cfg.vocab_size,
        tok_->stop_token_ids());
    server_->set_grammar_compiler(compiler_.get());
    port_ = server_->prepare_and_bind();
    ASSERT_GT(port_, 0);
    serve_thread_ = std::thread([this] { server_->listen_after_bind(); });
  }

  void TearDown() override {
    if (server_) {
      server_->stop();
      if (serve_thread_.joinable()) serve_thread_.join();
    }
    if (loop_) loop_->stop();
    server_.reset();
    loop_.reset();
  }

  static ServeConfig base_config() {
    ServeConfig cfg;
    cfg.num_blocks = 256;
    cfg.block_size = 16;
    cfg.max_num_seqs = 8;
    cfg.max_num_tokens = 4096;
    cfg.vocab_size = kFixtureVocab;
    cfg.logits_width = kFixtureVocab;
    return cfg;
  }

  httplib::Result post(const std::string& extra) {
    httplib::Client c("127.0.0.1", port_);
    c.set_read_timeout(20, 0);
    return c.Post("/v1/chat/completions",
                  "{\"model\":\"m\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\","
                  "\"content\":\"What is the weather in Paris?\"}]" + extra + "}",
                  "application/json");
  }

  // The JSON of each `data:` frame before `[DONE]`.
  std::vector<json> post_stream(const std::string& extra) {
    std::vector<json> chunks;
    auto r = post(extra + ",\"stream\":true");
    EXPECT_TRUE(r != nullptr);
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

  // Every step of every request so far carried one grammar row whose mask
  // forbade something, and the mask allowed each scripted token.
  void expect_every_step_was_masked() {
    std::lock_guard<std::mutex> lk(fwd_.mu);
    ASSERT_FALSE(fwd_.grammar_rows.empty());
    for (size_t i = 0; i < fwd_.grammar_rows.size(); ++i)
      EXPECT_EQ(fwd_.grammar_rows[i], 1) << "step " << i;
    EXPECT_EQ(fwd_.steps_with_all_ones_mask, 0);
    EXPECT_EQ(fwd_.scripted_tokens_the_mask_forbade, 0);
    // After the complete reply the mask allows only a stop token.
    for (int32_t t : fwd_.finishing_tokens)
      EXPECT_EQ(tok_->stop_token_ids().count(t), 1u) << t;
  }

  MaskedScript fwd_;
  std::map<int32_t, std::string> id_to_text_;
  std::unique_ptr<tnd::tokenize::Tokenizer> tok_;
  std::unique_ptr<ChatTemplate> tmpl_;
  std::unique_ptr<GrammarCompilerService> compiler_;
  std::unique_ptr<ServeLoop> loop_;
  std::unique_ptr<HttpServer> server_;
  std::thread serve_thread_;
  int port_ = 0;
};

// [{"name":"weather","parameters":{"city":"paris"}}]
const std::vector<std::string> kRequiredReply = {
    "[", "{", "\"", "name", "\"", ":", "\"", "weather", "\"", ",", "\"", "parameters", "\"", ":",
    "{", "\"", "city", "\"", ":", "\"", "paris", "\"", "}", "}", "]"};
// {"city":"paris"}
const std::vector<std::string> kNamedReply = {"{", "\"", "city", "\"", ":", "\"", "paris", "\"", "}"};

}  // namespace

// The ticket's done-criterion, "required": the request reaches the engine with
// a grammar, and both routes return the call in vLLM's shape.
TEST_F(ToolChoiceHttpTest, RequiredReturnsToolCallsOnBothRoutes) {
  start(kRequiredReply);
  auto r = post(two_tools() + kRequired);
  ASSERT_TRUE(r != nullptr);
  ASSERT_EQ(r->status, 200) << r->body;
  const json j = json::parse(r->body);
  const json& choice = j["choices"][0];
  EXPECT_EQ(choice["finish_reason"], "tool_calls");
  EXPECT_EQ(choice["message"]["role"], "assistant");
  EXPECT_EQ(choice["message"]["content"], "");  // vLLM: "" for a forced choice, not null
  ASSERT_EQ(choice["message"]["tool_calls"].size(), 1u);
  const json& call = choice["message"]["tool_calls"][0];
  EXPECT_EQ(call["type"], "function");
  EXPECT_TRUE(std::regex_match(call["id"].get<std::string>(),
                               std::regex("^chatcmpl-tool-[0-9a-f]{16}$")));
  EXPECT_EQ(call["function"]["name"], "weather");
  const std::string arguments = call["function"]["arguments"].get<std::string>();
  EXPECT_EQ(arguments, "{\"city\": \"paris\"}");  // json.dumps separators
  expect_every_step_was_masked();

  // The stream: the role chunk, one entry with the whole call, the finish.
  const std::vector<json> c = post_stream(two_tools() + kRequired);
  ASSERT_GE(c.size(), 3u);
  EXPECT_EQ(c[0]["choices"][0]["delta"], json({{"role", "assistant"}, {"content", ""}}));
  Streamed got;
  for (size_t i = 1; i < c.size(); ++i) {
    const json& d = c[i]["choices"][0]["delta"];
    EXPECT_TRUE(!d.contains("content") || d["content"].is_null() || d["content"] == "") << d;
    if (d.contains("tool_calls")) accumulate(d["tool_calls"], &got);
    if (i + 1 < c.size()) EXPECT_TRUE(c[i]["choices"][0]["finish_reason"].is_null());
  }
  ASSERT_EQ(got.calls.size(), 1u);
  EXPECT_EQ(got.calls[0].name, "weather");
  EXPECT_EQ(got.calls[0].arguments, arguments);  // equal to the non-streaming string
  EXPECT_EQ(c.back()["choices"][0]["finish_reason"], "tool_calls");
  expect_every_step_was_masked();
}

// A named function: the arguments are the reply as written, and the reason is
// the engine's "stop" (vLLM resolve_finish_reason), on both routes.
TEST_F(ToolChoiceHttpTest, ANamedFunctionReturnsItsCallAndStopOnBothRoutes) {
  start(kNamedReply);
  auto r = post(two_tools() + kNamedWeather);
  ASSERT_TRUE(r != nullptr);
  ASSERT_EQ(r->status, 200) << r->body;
  const json choice = json::parse(r->body)["choices"][0];
  EXPECT_EQ(choice["finish_reason"], "stop");
  EXPECT_EQ(choice["message"]["content"], "");
  ASSERT_EQ(choice["message"]["tool_calls"].size(), 1u);
  EXPECT_EQ(choice["message"]["tool_calls"][0]["type"], "function");
  EXPECT_EQ(choice["message"]["tool_calls"][0]["function"]["name"], "weather");
  const std::string arguments =
      choice["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>();
  EXPECT_EQ(arguments, "{\"city\":\"paris\"}");
  expect_every_step_was_masked();

  // The stream (vLLM extract_named_tool_call_streaming): the first entry has
  // id, type, name and the first fragment; later entries the fragment only.
  const std::vector<json> c = post_stream(two_tools() + kNamedWeather);
  ASSERT_GE(c.size(), 3u);
  EXPECT_EQ(c[0]["choices"][0]["delta"], json({{"role", "assistant"}, {"content", ""}}));
  const json& first = c[1]["choices"][0]["delta"]["tool_calls"][0];
  EXPECT_EQ(first["index"], 0);
  EXPECT_EQ(first["type"], "function");
  EXPECT_EQ(first["function"]["name"], "weather");
  EXPECT_TRUE(first["function"].contains("arguments"));
  Streamed got;
  for (size_t i = 1; i < c.size(); ++i) {
    const json& d = c[i]["choices"][0]["delta"];
    if (d.contains("tool_calls")) accumulate(d["tool_calls"], &got);
  }
  ASSERT_EQ(got.calls.size(), 1u);
  EXPECT_EQ(got.calls[0].arguments, arguments);
  EXPECT_EQ(c.back()["choices"][0]["finish_reason"], "stop");
  expect_every_step_was_masked();
}

// Every refusal of the grammar path applies: a server that runs speculative
// decoding answers 400 with that reason, for both values, and runs no step.
TEST_F(ToolChoiceHttpTest, UnderSpeculativeDecodingAForcedChoiceIs400) {
  ServeConfig cfg = base_config();
  cfg.num_spec_tokens = 2;
  start(kRequiredReply, cfg);
  for (const std::string& extra :
       {two_tools() + kRequired, two_tools() + kNamedWeather,
        two_tools() + kRequired + ",\"stream\":true"}) {
    auto r = post(extra);
    ASSERT_TRUE(r != nullptr) << extra;
    EXPECT_EQ(r->status, 400) << extra << " -> " << r->body;
    const json j = json::parse(r->body);
    EXPECT_EQ(j["error"]["type"], "invalid_request_error");
    const std::string msg = j["error"]["message"].get<std::string>();
    EXPECT_NE(msg.find("speculative decoding"), std::string::npos) << msg;
    EXPECT_NE(msg.find("tool_choice"), std::string::npos) << msg;
  }
  std::lock_guard<std::mutex> lk(fwd_.mu);
  EXPECT_TRUE(fwd_.grammar_rows.empty());
}

// A `parameters` schema XGrammar cannot compile is a 400 with the compiler's
// message; min_tokens > 0 is the grammar path's refusal, unchanged.
TEST_F(ToolChoiceHttpTest, ASchemaTheCompilerRejectsAndMinTokensAre400) {
  start(kNamedReply);
  auto r = post(",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"weather\","
                "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":"
                "\"no_such_type\"}}}}}]" + std::string(kNamedWeather));
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 400) << r->body;
  EXPECT_EQ(json::parse(r->body)["error"]["type"], "invalid_request_error");
  const std::string rejected = json::parse(r->body)["error"]["message"].get<std::string>();
  EXPECT_NE(rejected.find("no_such_type"), std::string::npos) << rejected;  // XGrammar's text

  r = post(two_tools() + kRequired + ",\"min_tokens\":2");
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 400) << r->body;
  EXPECT_NE(json::parse(r->body)["error"]["message"].get<std::string>().find("min_tokens"),
            std::string::npos);

  // ignore_eos would sample past the end of the grammar with no mask: 400 for
  // both values and both routes, before any compile or step.
  for (const std::string& extra :
       {two_tools() + kRequired + ",\"ignore_eos\":true",
        two_tools() + kNamedWeather + ",\"ignore_eos\":true",
        two_tools() + kRequired + ",\"ignore_eos\":true,\"stream\":true"}) {
    r = post(extra);
    ASSERT_TRUE(r != nullptr) << extra;
    EXPECT_EQ(r->status, 400) << extra << " -> " << r->body;
    const json j = json::parse(r->body);
    EXPECT_EQ(j["error"]["type"], "invalid_request_error");
    EXPECT_NE(j["error"]["message"].get<std::string>().find("ignore_eos"), std::string::npos);
  }
  std::lock_guard<std::mutex> lk(fwd_.mu);
  EXPECT_TRUE(fwd_.grammar_rows.empty());
}
