#ifndef TND_SERVER_GRAMMAR_COMPILER_H
#define TND_SERVER_GRAMMAR_COMPILER_H

// Structured output on the C++ server: one process-wide XGrammar
// compiler, built once at start-up from the model's tokenizer.json, that turns
// a request's GrammarSpec into the tnd::GrammarState the scheduler holds.
//
// Compiles run on HTTP worker threads (or on a helper thread when the request
// stated a deadline). The ServeLoop driver thread never calls into this file.
//

#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "csrc/server/openai_schema.h"

namespace tnd {
class GrammarState;
namespace server {

// XGrammar rejected the grammar: the request is wrong. The HTTP handler
// answers 400 invalid_request_error with what().
class GrammarCompileError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// The compile did not finish before the request's stated deadline. The grammar
// may be valid (other requests may have held every compile slot), so this is
// not the client's error: the HTTP handler answers 503 with Retry-After, as
// for every other missed deadline on this server.
class GrammarCompileTimeout : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// ---- Width bounds on a JSON schema (2026-11-28) ------------------------------
//
// XGrammar's compile time grows with the square of an object's OPTIONAL
// properties and adds up across objects; required properties cost about linearly.
// Measured on XGrammar v0.2.9, Qwen2.5's 152,064-token vocabulary, one thread
// (session log 2026-11-28-grammar-width-and-cache): one object with 100 optional
// string properties compiles in 180 ms, 200 in 485 ms, 300 in 1.0 s, 1,000 in
// 13.2 s; 1,500 required properties in 347 ms; 5,000 required in 2.1 to 6.2 s.
//
// kMaxSchemaOptionalWeight: the sum, over every object of the schema, of the
// square of its optional property count. 40,000 is one object with 200 optional
// properties (485 ms), or 16 objects with 50 each.
inline constexpr int64_t kMaxSchemaOptionalWeight = 200 * 200;
// kMaxSchemaProperties: properties summed over every object. 5,000 is OpenAI's
// documented Structured Outputs limit, so no schema OpenAI accepts is refused for
// its property count; at the bound, compile slots (below) keep it from blocking
// other requests.
inline constexpr int64_t kMaxSchemaProperties = 5000;

// What the width bounds count in one JSON-schema text. Every JSON object with a
// "properties" object counts as an object schema; a property is optional when
// its name is not in that object's "required" array. A property literally named
// "properties" can make the count high, never low.
struct SchemaWidth {
  int64_t properties = 0;
  int64_t optional_weight = 0;  // sum of optional^2 over objects
};
// Throws nlohmann::json::parse_error on malformed text. Iterative.
SchemaWidth schema_width(const std::string &json_schema_text);

// ---- Keywords the pinned XGrammar drops (2026-11-29) --------------------------
//
// XGrammar v0.2.9 compiles some JSON-schema keywords without an error and then
// does not enforce them: the grammar accepts a value the schema forbids. Each case
// below was compiled with the pinned XGrammar and a violating value was accepted
// (session log 2026-11-29-grammar-unsupported-keywords):
//   * `allOf` with two or more schemas (the grammar accepts any JSON value);
//   * `not`, `if`, `then`, `else`, `dependentRequired`, `dependentSchemas`;
//   * `multipleOf`, except on `"type":"integer"` with an integer value in
//     (0, 1024] and either no bound or both bounds at most 10,000 values apart;
//   * `uniqueItems: true`, `contains`, `minContains`, `maxContains`;
//   * a `$ref` that is not "#" and does not start with "#/" (any JSON value);
//   * on a string: a `format` outside XGrammar's 14 built-in formats, and
//     `minLength` / `maxLength` together with `pattern` or a `format`;
//   * `dependencies` (draft 7's name for `dependentRequired` and
//     `dependentSchemas`), `$dynamicRef`, `$recursiveRef`;
//   * a constraint beside `$ref` or beside the one `anyOf` / `oneOf` / `allOf`
//     (XGrammar follows that keyword and ignores the rest; a `type` the inner
//     schema already implies is redundant and allowed), and two composition
//     keywords in one schema;
//   * a constraint beside `enum` / `const` other than `type`, and an `enum` /
//     `const` value that is not of the declared `type`;
//   * a `required` name that `properties` does not list (XGrammar drops it, so
//     the reply need not carry the key);
//   * a number, string, array or object constraint on a schema with no `type`
//     and no `properties` / `additionalProperties` / `items` / `prefixItems`
//     (XGrammar then allows any JSON value);
//   * `oneOf` unless every pair of branches is provably disjoint: different
//     types, disjoint `const` / `enum` values (also on a required property, the
//     discriminator), or a required key the other closed branch cannot emit.
//     XGrammar enforces `oneOf` as `anyOf`;
//   * a local `$ref` that points at nothing in the schema (a missing key, an
//     array index past the end or too large to be one).
// A schema whose check runs past the check's work budget
// (kSchemaCheckWorkBudget, grammar_compiler.cpp) is refused as too costly to
// check.
// JSON Schema's annotations (title, description, default, examples, $comment,
// $defs, ...) and unknown keywords never constrain, so they are never refused.
// vLLM's XGrammar backend refuses the allOf, multipleOf, array, format and
// length cases (has_xgrammar_unsupported_json_features,
// vllm/v1/structured_output/backend_xgrammar.py, main 6cddaa4d, 2026-11-28). TND
// also refuses the rest, because TND has no second grammar backend to fall back to.
//
// Returns "" when the schema uses none of them, else one sentence that names the
// keyword and where it sits (a JSON pointer). Only schema positions are read: a
// property NAMED "not" is not the keyword. Every local `$ref` target is read
// too, wherever it sits (`#/components/schemas/X`), once. Iterative; throws
// nlohmann::json::parse_error on malformed text. It runs on the request thread
// before a compile slot, so its cost stays near linear in the schema: each
// node's generated types, `const` / `enum` set (and the hash of each value) and
// each `$ref` hop are worked out once, the common large `oneOf`s are proved in
// one pass, and a refusal's JSON pointer is built only when it is returned.
// Every hash, copy, canonicalisation, key comparison and `$ref` lookup is
// charged, by its bytes, to one work budget per call; past it the schema is
// refused. Measured: under 100 ms for each attack schema of the PR #1107
// verification (about 500 KB), with peak memory near the parsed schema's.
std::string unenforced_schema_keyword(const std::string &json_schema_text);

// How the process-wide XGrammar compiler is built. derive() sets every field at
// start-up from the host; no flag or variable sets one (CLAUDE.md, "Nothing is
// pinned"). The default-constructed value is the pre-2026-11-28 behaviour: one
// compile at a time, one thread, no cache cap.
struct GrammarCompilerOptions {
  // Compiles that may run at once. Each holds one slot for its whole compile.
  int compile_slots = 1;
  // XGrammar's max_threads: threads ONE compile may use for its token masks.
  int compile_threads = 1;
  // XGrammar's max_memory_bytes: the compiled-grammar cache's cap; -1 = none.
  int64_t cache_limit_bytes = -1;

  // vLLM's choices are the anchors (vllm/v1/structured_output): compiles may use
  // half the host's threads, at most 8 threads per compile, and a 512 MiB cache.
  // TND keeps at least 2 slots, so one slow compile never blocks every other.
  static GrammarCompilerOptions derive(unsigned hardware_threads);
  std::string describe() const;
};

class GrammarCompilerService;
// Tests only: holds `n` compile slots until destroyed, as running compiles do.
class CompileSlotsHold {
public:
  CompileSlotsHold(CompileSlotsHold &&other) noexcept;
  ~CompileSlotsHold();
  CompileSlotsHold(const CompileSlotsHold &) = delete;
  CompileSlotsHold &operator=(const CompileSlotsHold &) = delete;
  CompileSlotsHold &operator=(CompileSlotsHold &&) = delete;
  // Give the slots back before destruction.
  void release();

private:
  friend class GrammarCompilerService;
  struct Slots;
  CompileSlotsHold(std::shared_ptr<Slots> slots, int n);
  std::shared_ptr<Slots> slots_;
  int n_ = 0;
};

class GrammarCompilerService {
public:
  // Build from <tokenizer_json_path> the way xgrammar's
  // TokenizerInfo.from_huggingface and vLLM's _filter_special_tokens do
  // (vLLM main 46042d71, v1/structured_output/backend_xgrammar.py):
  //   * the vocabulary is model.vocab plus added_tokens, placed by id;
  //   * an added token marked special is blanked, so no grammar can emit it;
  //   * vocab_type and add_prefix_space come from
  //     xgrammar::TokenizerInfo::DetectMetadataFromHF(tokenizer.json).
  // vocab_size is the engine's vocab_size: the width, in bits, of one row of
  // the token mask (BatchAssembler). stop_ids are the ids that end a sequence
  // (tnd::tokenize::Tokenizer::stop_token_ids()); a grammar allows them only
  // where it is complete.
  // Throws std::runtime_error when the file cannot be read as a vocabulary,
  // when it names a token id >= vocab_size, or when stop_ids is empty.
  static std::unique_ptr<GrammarCompilerService>
  from_tokenizer_json(const std::string &tokenizer_json_path, int vocab_size,
                      const std::unordered_set<int32_t> &stop_ids,
                      const GrammarCompilerOptions &options = GrammarCompilerOptions::derive(
                          std::thread::hardware_concurrency()));

  // From an explicit vocabulary (tests). Token i is encoded_vocab[i], RAW.
  static std::unique_ptr<GrammarCompilerService>
  from_vocab(const std::vector<std::string> &encoded_vocab,
             const std::vector<int32_t> &stop_ids,
             const GrammarCompilerOptions &options = GrammarCompilerOptions{});

  ~GrammarCompilerService();
  GrammarCompilerService(const GrammarCompilerService &) = delete;
  GrammarCompilerService &operator=(const GrammarCompilerService &) = delete;

  // Compile spec (spec.active() must hold) into a fresh matcher.
  //
  // Up to options().compile_slots compiles run at once, each holding one slot.
  // XGrammar v0.2.9's compiler takes concurrent Compile* calls: its grammar
  // cache is a ThreadSafeLRUCache and its rule-level cache is sharded with a
  // mutex per shard (grammar_compiler.cc, grammar_functor.cc); vLLM compiles on
  // a thread pool against one compiler. A ThreadSanitizer run of concurrent
  // compiles reported no race (session log 2026-11-28-grammar-width-and-cache).
  //
  // A kJsonSchema spec nested deeper than kMaxSchemaJsonDepth (openai_schema.h),
  // or wider than kMaxSchemaProperties / kMaxSchemaOptionalWeight, throws
  // GrammarCompileError before a compile slot is taken: those bounds are what
  // keep one compile short (47.5 ms for the deepest shape measured at the depth
  // bound, 485 ms at the optional-weight bound, XGrammar v0.2.9, 152,064-token
  // vocabulary, one thread). Regex and EBNF specs carry no such bound. A
  // schema that uses a keyword XGrammar would drop (unenforced_schema_keyword)
  // throws GrammarCompileError at the same point.
  //
  // deadline_at_ns is the request's stated admission deadline on the now_ns()
  // clock (AdmissionDeadline::at_ns()), or 0 when it stated none.
  //   * 0: the compile runs on the calling thread and takes as long as it
  //     takes. There is no time budget; the depth and width bounds above are
  //     the bound. XGrammar v0.2.9's GrammarCompiler has no cancel and no
  //     timeout, so a budget could only stop the WAIT, not the compile: the
  //     compile would keep its slot until it ends either way.
  //   * a deadline already past: the call throws GrammarCompileTimeout at
  //     once and starts no thread.
  //   * otherwise: the compile runs on a helper thread and the caller waits
  //     until the deadline. Past it the call throws GrammarCompileTimeout.
  //     XGrammar has no cancel: a compile already running finishes on the
  //     helper (and lands in XGrammar's cache, so a retry finds it); one still
  //     waiting for a slot gives up at the deadline.
  // Throws GrammarCompileError for a grammar XGrammar rejects.
  std::shared_ptr<tnd::GrammarState> compile(const GrammarSpec &spec,
                                             uint64_t deadline_at_ns = 0);

  // One line for the start-up log: what was derived, and from what.
  const std::string &describe() const { return describe_; }
  int vocab_size() const { return vocab_size_; }
  const GrammarCompilerOptions &options() const { return options_; }
  // Bytes XGrammar's compiled-grammar cache holds now, and its cap (-1: none).
  int64_t cache_size_bytes() const;
  int64_t cache_limit_bytes() const;

  // Tests only: hold `n` compile slots (default: all of them), as compiles in
  // progress do, until the returned object is destroyed. No production caller.
  CompileSlotsHold hold_compile_slots_for_test(int n = -1);

private:
  struct Impl;
  explicit GrammarCompilerService(std::shared_ptr<Impl> impl, int vocab_size,
                                  std::string describe, GrammarCompilerOptions options);
  // shared: a helper thread that outlives its waiter keeps the compiler alive.
  std::shared_ptr<Impl> impl_;
  int vocab_size_ = 0;
  std::string describe_;
  GrammarCompilerOptions options_;
};

// The EBNF grammar that accepts exactly one of `choices` (vLLM's
// choice_as_grammar, v1/structured_output/utils.py).
std::string choice_as_grammar(const std::vector<std::string> &choices);

} // namespace server
} // namespace tnd

#endif // TND_SERVER_GRAMMAR_COMPILER_H
