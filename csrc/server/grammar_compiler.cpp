#include "csrc/server/grammar_compiler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <nlohmann/json.hpp>
#include <xgrammar/xgrammar.h>

#include "csrc/sampling/grammar_state.h"

namespace tnd {
namespace server {

namespace {

using nlohmann::json;

std::chrono::steady_clock::time_point to_time_point(uint64_t at_ns) {
  // now_ns() (engine_metrics_page.h) is steady_clock since its epoch.
  return std::chrono::steady_clock::time_point(
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::nanoseconds(at_ns)));
}

const char *vocab_type_name(xgrammar::VocabType t) {
  switch (t) {
  case xgrammar::VocabType::RAW:
    return "raw";
  case xgrammar::VocabType::BYTE_FALLBACK:
    return "byte_fallback";
  case xgrammar::VocabType::BYTE_LEVEL:
    return "byte_level";
  }
  return "unknown";
}

} // namespace

// A counting semaphore (C++17 has none): `free` slots, a waiter blocks until one
// is free or its deadline passes.
struct CompileSlotsHold::Slots {
  explicit Slots(int n) : total(n), free(n) {}
  void acquire() {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return free > 0; });
    --free;
  }
  bool acquire_until(std::chrono::steady_clock::time_point deadline) {
    std::unique_lock<std::mutex> lk(mu);
    if (!cv.wait_until(lk, deadline, [&] { return free > 0; }))
      return false;
    --free;
    return true;
  }
  void release(int n = 1) {
    {
      std::lock_guard<std::mutex> lk(mu);
      free += n;
    }
    cv.notify_all();
  }
  const int total;
  int free;
  std::mutex mu;
  std::condition_variable cv;
};

CompileSlotsHold::CompileSlotsHold(std::shared_ptr<Slots> slots, int n)
    : slots_(std::move(slots)), n_(n) {}
CompileSlotsHold::CompileSlotsHold(CompileSlotsHold &&o) noexcept
    : slots_(std::move(o.slots_)), n_(o.n_) {
  o.n_ = 0;
}
CompileSlotsHold::~CompileSlotsHold() { release(); }
void CompileSlotsHold::release() {
  if (slots_ && n_ > 0)
    slots_->release(n_);
  n_ = 0;
}

struct GrammarCompilerService::Impl {
  // cache_enabled = true, with the cap the options carry (derive(): 512 MiB).
  // compile_threads: XGrammar's own thread pool inside one compile.
  Impl(const xgrammar::TokenizerInfo &ti, const GrammarCompilerOptions &o)
      : slots(std::make_shared<CompileSlotsHold::Slots>(std::max(1, o.compile_slots))),
        compiler(ti, std::max(1, o.compile_threads), /*cache_enabled=*/true,
                 o.cache_limit_bytes) {}

  xgrammar::CompiledGrammar compile_locked(const GrammarSpec &spec) {
    switch (spec.kind) {
    case GrammarSpec::Kind::kJsonSchema:
      return compiler.CompileJSONSchema(spec.text);
    case GrammarSpec::Kind::kJsonObject:
      // vLLM's XGrammar backend compiles this schema for json_object, not the
      // built-in JSON grammar (which also accepts a bare number or array).
      return compiler.CompileJSONSchema("{\"type\": \"object\"}");
    case GrammarSpec::Kind::kRegex:
      return compiler.CompileRegex(spec.text);
    case GrammarSpec::Kind::kEbnf:
      return compiler.CompileGrammar(spec.text);
    case GrammarSpec::Kind::kChoice: {
      const json arr = json::parse(spec.text);
      std::vector<std::string> choices;
      for (const auto &e : arr)
        choices.push_back(e.get<std::string>());
      return compiler.CompileGrammar(choice_as_grammar(choices));
    }
    case GrammarSpec::Kind::kNone:
      break;
    }
    throw GrammarCompileError("no structured-output constraint to compile");
  }

  // Compile and build the matcher; the caller holds a slot.
  std::shared_ptr<tnd::GrammarState> build_locked(const GrammarSpec &spec) {
    try {
      return std::make_shared<tnd::GrammarState>(compile_locked(spec));
    } catch (const GrammarCompileError &) {
      throw;
    } catch (const std::exception &e) {
      throw GrammarCompileError(std::string("the structured-output constraint did not compile: ") +
                                e.what());
    }
  }

  std::shared_ptr<CompileSlotsHold::Slots> slots; // see compile()
  xgrammar::GrammarCompiler compiler;
};

GrammarCompilerService::GrammarCompilerService(std::shared_ptr<Impl> impl, int vocab_size,
                                               std::string describe,
                                               GrammarCompilerOptions options)
    : impl_(std::move(impl)), vocab_size_(vocab_size),
      describe_(std::move(describe) + "; " + options.describe()), options_(options) {}

int64_t GrammarCompilerService::cache_size_bytes() const {
  return impl_->compiler.GetCacheSizeBytes();
}
int64_t GrammarCompilerService::cache_limit_bytes() const {
  return impl_->compiler.CacheLimitBytes();
}

GrammarCompilerService::~GrammarCompilerService() = default;

std::unique_ptr<GrammarCompilerService>
GrammarCompilerService::from_vocab(const std::vector<std::string> &encoded_vocab,
                                   const std::vector<int32_t> &stop_ids,
                                   const GrammarCompilerOptions &options) {
  if (stop_ids.empty())
    throw std::runtime_error("structured output: the tokenizer has no stop token id");
  xgrammar::TokenizerInfo ti(encoded_vocab, xgrammar::VocabType::RAW,
                             static_cast<int>(encoded_vocab.size()), stop_ids);
  const int n = static_cast<int>(encoded_vocab.size());
  return std::unique_ptr<GrammarCompilerService>(new GrammarCompilerService(
      std::make_shared<Impl>(ti, options), n,
      "explicit vocabulary of " + std::to_string(n) + " tokens", options));
}

std::unique_ptr<GrammarCompilerService>
GrammarCompilerService::from_tokenizer_json(const std::string &path, int vocab_size,
                                            const std::unordered_set<int32_t> &stop_ids,
                                            const GrammarCompilerOptions &options) {
  if (vocab_size <= 0)
    throw std::runtime_error("structured output: the engine's vocab_size is not set");
  if (stop_ids.empty())
    throw std::runtime_error("structured output: the tokenizer has no stop token id");
  std::ifstream ifs(path);
  if (!ifs.is_open())
    throw std::runtime_error("structured output: could not open " + path);
  std::stringstream buf;
  buf << ifs.rdbuf();
  const std::string blob = buf.str();
  const json tj = json::parse(blob);

  // Hugging Face get_vocab(): the model's vocabulary, then the added tokens.
  std::vector<std::string> vocab(static_cast<size_t>(vocab_size));
  int64_t max_id = -1;
  size_t placed = 0;
  auto place = [&](int64_t id, const std::string &token) {
    if (id < 0)
      return;
    max_id = std::max(max_id, id);
    if (id < vocab_size) {
      vocab[static_cast<size_t>(id)] = token;
      ++placed;
    }
  };
  const auto model = tj.find("model");
  if (model == tj.end() || !model->is_object() || !model->contains("vocab"))
    throw std::runtime_error("structured output: " + path + " has no model.vocab");
  const json &mv = (*model)["vocab"];
  if (mv.is_object()) { // BPE, WordPiece, WordLevel: {token: id}
    for (auto it = mv.begin(); it != mv.end(); ++it)
      if (it.value().is_number_integer())
        place(it.value().get<int64_t>(), it.key());
  } else if (mv.is_array()) { // Unigram: [[piece, score], ...], id = position
    int64_t id = 0;
    for (const auto &e : mv) {
      if (e.is_array() && !e.empty() && e[0].is_string())
        place(id, e[0].get<std::string>());
      ++id;
    }
  } else {
    throw std::runtime_error("structured output: model.vocab in " + path +
                             " is neither an object nor an array");
  }
  size_t blanked = 0;
  if (auto at = tj.find("added_tokens"); at != tj.end() && at->is_array()) {
    for (const auto &t : *at) {
      if (!t.is_object() || !t.contains("id") || !t["id"].is_number_integer())
        continue;
      const int64_t id = t["id"].get<int64_t>();
      const bool special = t.value("special", false);
      // vLLM blanks every special token for its JSON compiler: an empty
      // string is a token no grammar can emit. Stop ids still end the output.
      place(id, special ? std::string() : t.value("content", std::string()));
      if (special && id >= 0 && id < vocab_size)
        ++blanked;
    }
  }
  if (placed == 0)
    throw std::runtime_error("structured output: " + path + " holds no token");
  if (max_id >= vocab_size)
    throw std::runtime_error(
        "structured output: " + path + " names token id " + std::to_string(max_id) +
        ", outside the engine's token mask of " + std::to_string(vocab_size) + " bits");

  // {"vocab_type": int, "add_prefix_space": bool}
  const json meta = json::parse(xgrammar::TokenizerInfo::DetectMetadataFromHF(blob));
  const auto vocab_type = static_cast<xgrammar::VocabType>(meta.at("vocab_type").get<int>());
  const bool add_prefix_space = meta.at("add_prefix_space").get<bool>();

  std::vector<int32_t> stops(stop_ids.begin(), stop_ids.end());
  std::sort(stops.begin(), stops.end());
  for (int32_t s : stops)
    if (s < 0 || s >= vocab_size)
      throw std::runtime_error("structured output: stop token id " + std::to_string(s) +
                               " is outside the engine's token mask of " +
                               std::to_string(vocab_size) + " bits");
  xgrammar::TokenizerInfo ti(vocab, vocab_type, vocab_size, stops, add_prefix_space);

  std::string d = "vocabulary " + std::to_string(vocab_size) + " tokens (the engine's mask width; " +
                  std::to_string(max_id + 1) + " ids in tokenizer.json, " +
                  std::to_string(blanked) + " special tokens blanked), type " +
                  vocab_type_name(vocab_type) + ", add_prefix_space " +
                  (add_prefix_space ? "true" : "false") + ", stop ids";
  for (int32_t s : stops)
    d += " " + std::to_string(s);
  return std::unique_ptr<GrammarCompilerService>(
      new GrammarCompilerService(std::make_shared<Impl>(ti, options), vocab_size, std::move(d),
                                 options));
}

std::shared_ptr<tnd::GrammarState> GrammarCompilerService::compile(const GrammarSpec &spec,
                                                                   uint64_t deadline_at_ns) {
  // Before a compile slot and before any helper thread: a schema past a bound is
  // refused without costing the next request its turn (openai_schema.h,
  // grammar_compiler.h).
  // Every JSON-schema path reaches here: response_format, structured_outputs
  // (object or string form) and the schema a forced tool choice builds.
  if (spec.kind == GrammarSpec::Kind::kJsonSchema) {
    if (json_nesting_depth(spec.text, kMaxSchemaJsonDepth) > kMaxSchemaJsonDepth)
      throw GrammarCompileError(
          "the JSON schema is nested too deeply: objects and arrays may nest at most " +
          std::to_string(kMaxSchemaJsonDepth) + " levels on this server");
    // Depth is bounded now, so the parse below cannot recurse deeply.
    SchemaWidth w;
    try {
      w = schema_width(spec.text);
    } catch (const std::exception &e) {
      throw GrammarCompileError(std::string("the JSON schema is not valid JSON: ") + e.what());
    }
    if (w.properties > kMaxSchemaProperties)
      throw GrammarCompileError("the JSON schema has " + std::to_string(w.properties) +
                                " object properties; this server compiles at most " +
                                std::to_string(kMaxSchemaProperties));
    if (w.optional_weight > kMaxSchemaOptionalWeight)
      throw GrammarCompileError(
          "the JSON schema has too many optional properties: the sum over its objects of "
          "(optional properties per object)^2 is " +
          std::to_string(w.optional_weight) + ", and this server compiles at most " +
          std::to_string(kMaxSchemaOptionalWeight) +
          " (one object with 200 optional properties); list more properties in `required`");
    // A keyword XGrammar would compile and then not enforce: refuse it rather
    // than answer 200 with output the schema forbids (grammar_compiler.h).
    const std::string dropped = unenforced_schema_keyword(spec.text);
    if (!dropped.empty())
      throw GrammarCompileError(dropped);
  }

  if (deadline_at_ns == 0) {
    impl_->slots->acquire();
    CompileSlotsHold held(impl_->slots, 1);
    return impl_->build_locked(spec);
  }

  const auto deadline = to_time_point(deadline_at_ns);
  if (std::chrono::steady_clock::now() >= deadline)
    throw GrammarCompileTimeout("the structured-output constraint was not compiled: this "
                                "request's stated deadline had already passed");

  // A stated deadline: the compile runs on a helper so this thread can stop
  // waiting at the deadline. The helper holds the Impl alive by itself.
  struct Job {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool lock_timed_out = false;
    std::shared_ptr<tnd::GrammarState> state;
    std::string error; // XGrammar rejected the grammar
  };
  auto job = std::make_shared<Job>();
  std::thread([impl = impl_, job, spec, deadline] {
    std::shared_ptr<tnd::GrammarState> state;
    std::string error;
    bool lock_timed_out = false;
    {
      if (!impl->slots->acquire_until(deadline)) {
        lock_timed_out = true;
      } else {
        CompileSlotsHold held(impl->slots, 1);
        try {
          state = impl->build_locked(spec);
        } catch (const std::exception &e) {
          error = e.what();
        }
      }
    }
    std::lock_guard<std::mutex> jl(job->mu);
    job->state = std::move(state);
    job->error = std::move(error);
    job->lock_timed_out = lock_timed_out;
    job->done = true;
    job->cv.notify_one();
  }).detach();

  std::unique_lock<std::mutex> jl(job->mu);
  if (!job->cv.wait_until(jl, deadline, [&] { return job->done; }))
    throw GrammarCompileTimeout("the structured-output constraint did not compile before this "
                                "request's stated deadline");
  if (job->lock_timed_out)
    throw GrammarCompileTimeout("the structured-output constraint did not compile before this "
                                "request's stated deadline: every compile slot was busy");
  if (!job->state)
    throw GrammarCompileError(job->error);
  return std::move(job->state);
}

CompileSlotsHold GrammarCompilerService::hold_compile_slots_for_test(int n) {
  if (n < 0 || n > impl_->slots->total)
    n = impl_->slots->total;
  for (int i = 0; i < n; ++i)
    impl_->slots->acquire();
  return CompileSlotsHold(impl_->slots, n);
}

SchemaWidth schema_width(const std::string &text) {
  SchemaWidth w;
  const json root = json::parse(text);
  std::vector<const json *> stack{&root};
  while (!stack.empty()) {
    const json *node = stack.back();
    stack.pop_back();
    if (node->is_array()) {
      for (const auto &e : *node)
        if (e.is_structured()) stack.push_back(&e);
      continue;
    }
    if (!node->is_object()) continue;
    const auto props = node->find("properties");
    if (props != node->end() && props->is_object()) {
      const int64_t n = static_cast<int64_t>(props->size());
      int64_t required = 0;
      const auto req = node->find("required");
      if (req != node->end() && req->is_array()) {
        // A hash set, not a list: a list made 25,000 distinct names cost 449 ms
        // here, before any width bound (PR #1107 verification 4).
        std::unordered_set<std::string_view> seen;
        for (const auto &r : *req)
          if (r.is_string() && props->contains(r.get_ref<const std::string &>()))
            seen.insert(r.get_ref<const std::string &>());
        required = static_cast<int64_t>(seen.size());
      }
      const int64_t optional = n - required;
      w.properties += n;
      w.optional_weight += optional * optional;
    }
    for (auto it = node->begin(); it != node->end(); ++it)
      if (it.value().is_structured()) stack.push_back(&it.value());
  }
  return w;
}

namespace {

// XGrammar v0.2.9 json_schema_converter.cc: kIntegerMultipleOfMax and
// kIntegerMultipleOfRangeWidthMax. Past either, it drops `multipleOf` with a log
// warning (ParseInteger), so these are XGrammar's limits, not tuning values.
constexpr double kXgrIntegerMultipleOfMax = 1024;
constexpr double kXgrIntegerMultipleOfRangeWidthMax = 10000;

// XGrammar v0.2.9's built-in string formats (JSONFormatToRegexPattern); vLLM's
// STRING_SUPPORTED_FORMATS lists the same 14.
bool builtin_string_format(const std::string &f) {
  static const char *const kFormats[] = {
      "email", "date", "time", "date-time", "duration", "ipv4", "ipv6", "hostname", "uuid",
      "uri", "uri-reference", "uri-template", "json-pointer", "relative-json-pointer"};
  for (const char *k : kFormats)
    if (f == k) return true;
  return false;
}

bool has_type(const json &schema, const char *type) {
  const auto t = schema.find("type");
  if (t == schema.end()) return false;
  if (t->is_string()) return t->get_ref<const std::string &>() == type;
  if (t->is_array())
    for (const auto &e : *t)
      if (e.is_string() && e.get_ref<const std::string &>() == type) return true;
  return false;
}

// True when XGrammar enforces this schema's `multipleOf` (see the header).
bool integer_multiple_of_enforced(const json &s) {
  const auto t = s.find("type");
  if (t == s.end() || !t->is_string() || t->get_ref<const std::string &>() != "integer")
    return false;
  const json &m = s["multipleOf"];
  if (!m.is_number()) return false;
  const double v = m.get<double>();
  if (!(v > 0) || v > kXgrIntegerMultipleOfMax || std::floor(v) != v) return false;
  auto num = [&](const char *k, double *out) {
    const auto it = s.find(k);
    if (it == s.end() || !it->is_number()) return false;
    *out = it->get<double>();
    return true;
  };
  double a = 0, b = 0, lo = -INFINITY, hi = INFINITY;
  bool has_lo = false, has_hi = false;
  if (num("minimum", &a)) { lo = std::max(lo, std::ceil(a)); has_lo = true; }
  if (num("exclusiveMinimum", &a)) { lo = std::max(lo, std::floor(a) + 1); has_lo = true; }
  if (num("maximum", &b)) { hi = std::min(hi, std::floor(b)); has_hi = true; }
  if (num("exclusiveMaximum", &b)) { hi = std::min(hi, std::ceil(b) - 1); has_hi = true; }
  if (!has_lo && !has_hi) return true;
  if (has_lo != has_hi) return false;
  return hi - lo + 1 <= kXgrIntegerMultipleOfRangeWidthMax;
}

std::string pointer_token(const std::string &key) {
  std::string out;
  for (char c : key) {
    if (c == '~') out += "~0";
    else if (c == '/') out += "~1";
    else out += c;
  }
  return out;
}

// Keywords that constrain a value. Anything else in a schema object (title,
// description, default, examples, $comment, $defs, discriminator, ...) is an
// annotation or an unknown keyword, which JSON Schema itself ignores.
bool validation_keyword(const std::string &k) {
  static const char *const kKeys[] = {
      "type", "enum", "const", "properties", "required", "additionalProperties",
      "patternProperties", "propertyNames", "minProperties", "maxProperties", "items",
      "prefixItems", "additionalItems", "minItems", "maxItems", "uniqueItems", "contains",
      "minContains", "maxContains", "unevaluatedItems", "unevaluatedProperties", "minimum",
      "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minLength", "maxLength",
      "pattern", "format", "dependencies", "dependentRequired", "dependentSchemas", "allOf",
      "anyOf", "oneOf", "not", "if", "then", "else", "$ref", "$dynamicRef", "$recursiveRef"};
  for (const char *x : kKeys)
    if (k == x) return true;
  return false;
}

// JSON types as bits. An integer-valued number is kInt; "number" is both bits.
enum : unsigned { kNull = 1, kBool = 2, kInt = 4, kFrac = 8, kStr = 16, kArr = 32, kObj = 64 };

unsigned value_type_bit(const json &v) {
  if (v.is_null()) return kNull;
  if (v.is_boolean()) return kBool;
  if (v.is_number_integer() || v.is_number_unsigned()) return kInt;
  if (v.is_number_float()) {
    const double d = v.get<double>();
    return std::isfinite(d) && std::floor(d) == d ? kInt : kFrac;
  }
  if (v.is_string()) return kStr;
  if (v.is_array()) return kArr;
  return kObj;
}

unsigned type_name_bits(const std::string &t) {
  if (t == "null") return kNull;
  if (t == "boolean") return kBool;
  if (t == "integer") return kInt;
  if (t == "number") return kInt | kFrac;
  if (t == "string") return kStr;
  if (t == "array") return kArr;
  if (t == "object") return kObj;
  return 0;
}

// The bits of a schema's "type" keyword; 0 when absent or unreadable.
unsigned declared_type_bits(const json &s) {
  const auto t = s.find("type");
  if (t == s.end()) return 0;
  if (t->is_string()) return type_name_bits(t->get<std::string>());
  unsigned bits = 0;
  if (t->is_array())
    for (const auto &e : *t)
      if (e.is_string()) bits |= type_name_bits(e.get<std::string>());
  return bits;
}

// The check's whole budget of work for one schema. Every place that hashes,
// copies, canonicalises or compares bytes, or resolves a `$ref`, charges it:
// the bytes it touches (a key, a `$ref` string, a canonical value, the shorter
// of two compared values), plus a fixed cost per node visited (kNodeCost), per
// memo lookup (kLookupCost), per node-based hash-map entry (kInsertCost) and per
// probe of the value table (kProbeCost). The fixed costs are set from
// measurement so that one unit is about 0.015 to 0.04 ns of check time on
// every path whose work can grow faster than the schema (pairs of `oneOf`
// branches, discriminator names times branches, values times passes). Past the
// budget the schema is refused (400: too costly to check).
// A SAFETY bound, not a tuning value: the check runs on the HTTP handler thread
// before a compile slot, so its time must stay bounded for any schema that
// passes the depth and width bounds. Measured on the dev host (x86_64, 4 cores,
// -O2, the check compiled alone; session log
// 2026-11-29-grammar-unsupported-keywords §3.4):
//   * the attack schemas that spend it (about 100-900 KB: names x branches,
//     values x passes, 5,000 closed objects) are refused in 37-80 ms;
//   * 1,000 closed objects told apart only by `required` spend 1,136 M units
//     (served, 17 ms), 2,000 `const` discriminators 29 M, a 214 KB `enum`
//     shared by 5,000 branches 48 M, a 32-hop `$ref` chain under 6,000 refs
//     25 M; 1,500 and 2,000 closed objects need 2,558 M and 4,549 M and are
//     refused, as under the budget before.
// Paths whose cost is linear in the schema spend far less than the budget per
// 500 KB (enum_many, 60,000 `enum` values: 155 M). Re-measured after PR #1107
// verification 5 (§3.5): closed objects 1,146 M / 2,582 M / 4,591 M (same
// answers), 60,000 short `enum` strings 205 M, a `string` branch beside 31,000
// `const`s 250 M (4,196 M before, when every pair was visited).
constexpr int64_t kSchemaCheckWorkBudget = 1500000000;
// Fixed costs, in budget units: a node visited; a memo lookup (a hash and a
// probe); an entry put in a node-based hash map (an allocation too); a probe of
// the open-addressing value table (a likely cache miss).
constexpr int64_t kNodeCost = 64;
constexpr int64_t kLookupCost = 512;
constexpr int64_t kInsertCost = 1024;
constexpr int64_t kProbeCost = 512;
// deref follows at most this many `$ref`s in a row, as its 32-iteration loop
// did before PR #1107 verification 4.
constexpr int kMaxRefHops = 31;

// Parses a JSON-pointer array index ("0", "17") without throwing. Returns false
// for anything but decimal digits, and for a value too large for an index.
bool parse_index(const std::string &tok, size_t *out) {
  if (tok.empty() || tok.size() > 18) return false;
  uint64_t v = 0;
  for (char ch : tok) {
    if (ch < '0' || ch > '9') return false;
    v = v * 10 + static_cast<uint64_t>(ch - '0');
  }
  *out = static_cast<size_t>(v);
  return true;
}

// A local `$ref` ("#" or "#/a/b"), or nullptr when it does not resolve: a
// missing key, an index past the array or not a number, a step into a scalar.
// Adds the work it did to *cost (each token's bytes times the depth of the
// key lookup).
const json *resolve_local_ref(const json &root, const std::string &ref, int64_t *cost) {
  *cost += kNodeCost;
  if (ref == "#") return &root;
  if (ref.rfind("#/", 0) != 0) return nullptr;
  const json *at = &root;
  size_t i = 2;
  std::string key;
  while (true) {
    const size_t slash = ref.find('/', i);
    const size_t end = slash == std::string::npos ? ref.size() : slash;
    key.clear();
    for (size_t j = i; j < end; ++j) {
      if (ref[j] == '~' && j + 1 < end && (ref[j + 1] == '0' || ref[j + 1] == '1')) {
        key += ref[j + 1] == '0' ? '~' : '/';
        ++j;
      } else {
        key += ref[j];
      }
    }
    if (at->is_object()) {
      int64_t levels = 1;
      for (size_t n = at->size(); n > 1; n >>= 1) ++levels;
      *cost += 16 + static_cast<int64_t>(key.size()) * levels;
      const auto it = at->find(key);
      if (it == at->end()) return nullptr;
      at = &*it;
    } else if (at->is_array()) {
      size_t idx = 0;
      if (!parse_index(key, &idx) || idx >= at->size()) return nullptr;
      at = &(*at)[idx];
    } else {
      return nullptr;
    }
    if (slash == std::string::npos) return at;
    i = slash + 1;
  }
}

bool is_ref_node(const json *s) {
  if (!s->is_object()) return false;
  const auto r = s->find("$ref");
  return r != s->end() && r->is_string();
}

// The canonical `const` / `enum` set of one schema node (node_values): values
// first .. first + count - 1 of SchemaCheck's value arena, sorted and
// de-duplicated. Two sets are the same set when they start at the same value;
// count kNone marks a node with no `const` / `enum`.
struct ValueSet {
  static constexpr uint32_t kNone = 0xffffffffu;
  uint32_t first = 0;
  uint32_t count = kNone;
  bool some() const { return count != kNone; }
};

// What the pair test reads from one `oneOf` branch's schema node. A branch that
// `$ref`s a definition is read once per definition (SchemaCheck::branches), so
// branches that share one cost one read; an inline branch is read once by its
// `oneOf`. Holds no container of its own (PR #1107 verification 5: one
// `std::unordered_map` per branch made 31,000 branches cost about 14 MB).
struct OneOfBranch {
  bool known = false;   // the branch resolves to a schema object
  bool closed = false;  // generates only objects, closed to `properties`
  uint8_t accepts = 0;  // accepted_type_bits: the types a value it validates can have
  unsigned bits = 0;    // generated_type_bits
  ValueSet values;      // its `const` / `enum` set
  const json *properties = nullptr; // an object, or nullptr
  // Its `required` names: SchemaCheck::required_pool[rq_first .. rq_first + rq_count).
  uint32_t rq_first = 0;
  uint32_t rq_count = 0;
  // The `const` / `enum` set of each listed property that has one:
  // SchemaCheck::property_sets[pv_first .. pv_first + pv_count), sorted by name.
  uint32_t pv_first = 0;
  uint32_t pv_count = 0;
};

// A set of schema nodes: open addressing, 8 bytes a slot, at most 3/4 full. The
// walk's visited sets (a std::unordered_set took about 40 bytes a node).
class NodeSet {
 public:
  bool insert(const json *p) {
    if ((used_ + 1) * 4 > slots_.size() * 3) grow();
    const size_t mask = slots_.size() - 1;
    for (size_t at = slot_of(p) & mask;; at = (at + 1) & mask) {
      if (slots_[at] == p) return false;
      if (slots_[at] == nullptr) {
        slots_[at] = p;
        ++used_;
        return true;
      }
    }
  }

 private:
  static size_t slot_of(const json *p) {
    return static_cast<size_t>((reinterpret_cast<uintptr_t>(p) * 0x9E3779B97F4A7C15ull) >> 32);
  }
  void grow() {
    std::vector<const json *> old(slots_.size() * 2, nullptr);
    old.swap(slots_);
    const size_t mask = slots_.size() - 1;
    for (const json *p : old) {
      if (p == nullptr) continue;
      size_t at = slot_of(p) & mask;
      while (slots_[at] != nullptr) at = (at + 1) & mask;
      slots_[at] = p;
    }
  }
  std::vector<const json *> slots_ = std::vector<const json *>(64, nullptr);
  size_t used_ = 0;
};

// State shared by every node of one unenforced_schema_keyword walk. Every memo
// is keyed by a node of the parsed schema (or a string inside it), so each holds
// at most one entry per node and its memory stays a small multiple of the
// schema.
struct SchemaCheck {
  explicit SchemaCheck(const json &r) : root(r) {}
  const json &root;
  int64_t work_left = kSchemaCheckWorkBudget;
  void spend(int64_t n) { work_left -= n; }
  bool spent() const { return work_left < 0; }
  // resolve_local_ref per `$ref` string: a long `$ref` is resolved once,
  // however many nodes carry it (verification 4, cause 2).
  std::unordered_map<std::string_view, const json *> refs;
  // Where a `$ref` node's chain ends and in how many hops; target nullptr when
  // it never ends (a cycle) or does not resolve. Every node of a chain is
  // memoised, so a chain is walked once (verification 4, cause 2).
  struct Hop {
    const json *target;
    int hops;
  };
  std::unordered_map<const json *, Hop> hops;
  // generated_type_bits per node with a composition keyword or an `enum`.
  // Without it a `$defs` DAG makes the walk exponential (22 levels of a two-way
  // `anyOf`: 11.8 s before, PR #1107 second review). A node with neither is
  // read in O(1), so it is not memoised.
  std::unordered_map<const json *, unsigned> type_bits;
  // accepted_type_bits per node with a composition keyword, for the same reason.
  std::unordered_map<const json *, unsigned> accept_bits;
  // The value arena: the canonical bytes of every `const` / `enum` value, one
  // after another. Value i is value_bytes[value_end[i - 1], value_end[i]) and
  // value_hash[i] is its hash. Each value is canonicalised and hashed once,
  // however many passes read it (5,000 branches over a 20,000-value `enum`:
  // 18.6 s before, PR #1107 verification; a 380 KB `const` rehashed per
  // required name: verification 4, cause 4). Packed, a short value costs about
  // its bytes plus 8 (a std::string and a cached hash vector per set cost 40 or
  // more, verification 5).
  std::string value_bytes;
  std::vector<uint32_t> value_end;
  std::vector<uint32_t> value_hash;
  std::string_view value(uint32_t i) const {
    const uint32_t from = i == 0 ? 0 : value_end[i - 1];
    return {value_bytes.data() + from, static_cast<size_t>(value_end[i] - from)};
  }
  // The `const` / `enum` set per schema node (node_values).
  std::unordered_map<const json *, ValueSet> sets;
  // OneOfBranch::pv_first and rq_first index these.
  std::vector<std::pair<std::string_view, ValueSet>> property_sets;
  std::vector<const std::string *> required_pool;
  // The `required` names of a node, as a hash set (the discriminator pass).
  std::unordered_map<const json *, std::unordered_set<std::string_view>> required;
  // read_branch per `$ref` target a branch reaches.
  std::unordered_map<const json *, OneOfBranch> branches;
};

// The values one pass has seen, by hash: an open-addressing table built per
// pass, 12 bytes a slot, at most 3/4 full, so it holds at most about 2.7 slots
// a value of that pass (a table kept across passes at 32 bytes a slot made an
// 80,000-value `enum` cost 8.4 MB, PR #1107 verification 5). find_or_add
// returns the branch of an earlier equal value, or -1 after adding this one.
// Charges its probes and compares to the budget.
class ValueOwners {
 public:
  long find_or_add(SchemaCheck &c, uint32_t value, uint32_t branch) {
    if ((used_ + 1) * 4 > slots_.size() * 3) grow(c);
    const uint32_t hash = c.value_hash[value];
    const std::string_view v = c.value(value);
    const size_t mask = slots_.size() - 1;
    for (size_t at = hash & mask;; at = (at + 1) & mask) {
      Entry &e = slots_[at];
      c.spend(kProbeCost);
      if (e.value == 0) {
        e = {hash, branch, value + 1};
        ++used_;
        return -1;
      }
      if (e.hash == hash) {
        const std::string_view w = c.value(e.value - 1);
        c.spend(16 + static_cast<int64_t>(std::min(w.size(), v.size())));
        if (w == v) return static_cast<long>(e.branch);
      }
    }
  }

 private:
  struct Entry {
    uint32_t hash = 0;
    uint32_t branch = 0;
    uint32_t value = 0; // the value's index + 1; 0 marks an empty slot
  };
  void grow(SchemaCheck &c) {
    std::vector<Entry> old(slots_.size() * 2);
    old.swap(slots_);
    c.spend(kProbeCost / 4 * static_cast<int64_t>(slots_.size()));
    const size_t mask = slots_.size() - 1;
    for (const Entry &e : old) {
      if (e.value == 0) continue;
      size_t at = e.hash & mask;
      while (slots_[at].value != 0) at = (at + 1) & mask;
      slots_[at] = e;
    }
  }
  std::vector<Entry> slots_ = std::vector<Entry>(64);
  size_t used_ = 0;
};

const json *resolve(SchemaCheck &c, const std::string &ref) {
  c.spend(static_cast<int64_t>(ref.size()) + kLookupCost);
  if (const auto m = c.refs.find(ref); m != c.refs.end()) return m->second;
  int64_t cost = kInsertCost;
  const json *r = resolve_local_ref(c.root, ref, &cost);
  c.spend(cost);
  c.refs.emplace(ref, r);
  return r;
}

// Follows local `$ref`s (at most kMaxRefHops hops). Returns nullptr past that or
// on a reference that does not resolve.
const json *deref(SchemaCheck &c, const json *s) {
  if (!is_ref_node(s)) return s;
  c.spend(kLookupCost);
  auto answer = [](const SchemaCheck::Hop &h) {
    return h.hops <= kMaxRefHops ? h.target : nullptr;
  };
  if (const auto m = c.hops.find(s); m != c.hops.end()) return answer(m->second);
  constexpr int kNever = 1 << 30;
  std::vector<const json *> chain;
  const json *cur = s;
  SchemaCheck::Hop base{nullptr, kNever};
  bool capped = false;
  while (true) {
    if (!is_ref_node(cur)) {
      base = {cur, 0};
      break;
    }
    if (const auto m = c.hops.find(cur); m != c.hops.end()) {
      base = m->second;
      break;
    }
    if (chain.size() > static_cast<size_t>(kMaxRefHops) + 1) {
      capped = true;
      break;
    }
    chain.push_back(cur);
    cur = resolve(c, (*cur)["$ref"].get_ref<const std::string &>());
    if (cur == nullptr) break; // does not resolve: no node of the chain ends
  }
  const int n = static_cast<int>(chain.size());
  for (int i = 0; i < n; ++i) {
    c.spend(kInsertCost);
    if (capped) {
      // Node i made n - i hops and found no end: past the limit for i <= 1.
      // A later node may still end within the limit; it gets its own walk.
      if (n - i > kMaxRefHops) c.hops.emplace(chain[i], SchemaCheck::Hop{nullptr, kNever});
    } else {
      const int h = base.hops >= kNever ? kNever : base.hops + (n - i);
      c.hops.emplace(chain[i], SchemaCheck::Hop{base.target, h});
    }
  }
  if (const auto m = c.hops.find(s); m != c.hops.end()) return answer(m->second);
  return nullptr;
}

// The JSON types a value XGrammar generates from this schema can have, or 0
// when not known. Follows the keyword precedence XGrammar applies. 0 is always
// the cautious answer (it makes the callers refuse more), so a node seen again
// on a `$ref` cycle, or past 32 levels, answers 0.
unsigned generated_type_bits(SchemaCheck &c, const json *s, int depth = 0) {
  if (depth > 32) return 0;
  c.spend(kLookupCost);
  const json *at = s;
  s = deref(c, s);
  if (s == nullptr || !s->is_object()) return 0;
  // A `$ref` target may be read through many `$ref`s, so it is memoised. So is
  // a node with a composition keyword (its branches), an `enum` or a `type`
  // array; any other node is read in O(1) and is not.
  const bool shared = s != at;
  if (shared)
    if (const auto m = c.type_bits.find(s); m != c.type_bits.end()) return m->second;
  const json *comp = nullptr;
  for (const char *k : {"anyOf", "oneOf", "allOf"}) {
    const auto it = s->find(k);
    if (it == s->end() || !it->is_array() || it->empty()) continue;
    comp = &*it;
    break;
  }
  if (comp == nullptr && !shared) {
    if (const auto k = s->find("const"); k != s->end()) return value_type_bit(*k);
    const auto e = s->find("enum");
    const auto t = s->find("type");
    if ((e == s->end() || !e->is_array() || e->empty()) && (t == s->end() || !t->is_array())) {
      if (const unsigned d = declared_type_bits(*s)) return d;
      if (s->contains("properties") || s->contains("additionalProperties")) return kObj;
      if (s->contains("items") || s->contains("prefixItems")) return kArr;
      return 0;
    }
  }
  if (!shared)
    if (const auto m = c.type_bits.find(s); m != c.type_bits.end()) return m->second;
  c.spend(kInsertCost);
  c.type_bits.emplace(s, 0u); // a cycle back to `s` reads 0
  unsigned bits = 0;
  if (comp != nullptr) {
    for (const auto &b : *comp) {
      const unsigned t = generated_type_bits(c, &b, depth + 1);
      if (t == 0) {
        bits = 0;
        break;
      }
      bits |= t;
    }
  } else if (const auto k = s->find("const"); k != s->end()) {
    bits = value_type_bit(*k);
  } else if (const auto e = s->find("enum"); e != s->end() && e->is_array() && !e->empty()) {
    c.spend(static_cast<int64_t>(e->size()));
    for (const auto &v : *e) bits |= value_type_bit(v);
  } else {
    if (const auto t = s->find("type"); t != s->end() && t->is_array())
      c.spend(static_cast<int64_t>(t->size()));
    if (const unsigned d = declared_type_bits(*s)) {
      bits = d;
    } else if (s->contains("properties") || s->contains("additionalProperties")) {
      bits = kObj;
    } else if (s->contains("items") || s->contains("prefixItems")) {
      bits = kArr;
    }
  }
  c.type_bits[s] = bits;
  return bits;
}

// The JSON types a value that VALIDATES against this schema can have, under
// JSON Schema rather than under XGrammar. It differs from generated_type_bits
// on a schema with no `type`: XGrammar generates an object from
// `{"properties":...}`, but JSON Schema accepts every non-object value there,
// because `properties` and `required` apply only to objects. So a node with no
// `type`, `const` or `enum` accepts every type its composition allows. The
// answer may be wider than the truth, never narrower: kAllTypes is always the
// cautious answer, so a `$ref` cycle, an unresolved `$ref` or a node past 32
// levels reads kAllTypes.
constexpr unsigned kAllTypes = kNull | kBool | kInt | kFrac | kStr | kArr | kObj;

unsigned accepted_type_bits(SchemaCheck &c, const json *s, int depth = 0) {
  if (depth > 32) return kAllTypes;
  c.spend(kLookupCost);
  s = deref(c, s);
  if (s == nullptr || !s->is_object()) return kAllTypes;
  if (const auto k = s->find("const"); k != s->end()) return value_type_bit(*k);
  unsigned bits = kAllTypes;
  if (const unsigned d = declared_type_bits(*s)) bits = d;
  if (const auto e = s->find("enum"); e != s->end() && e->is_array()) {
    c.spend(static_cast<int64_t>(e->size()));
    unsigned in = 0;
    for (const auto &v : *e) in |= value_type_bit(v);
    bits &= in;
  }
  bool comp = false;
  for (const char *k : {"anyOf", "oneOf", "allOf"})
    if (const auto it = s->find(k); it != s->end() && it->is_array() && !it->empty()) comp = true;
  if (!comp) return bits;
  // Every composition keyword present must hold, so their answers intersect.
  if (const auto m = c.accept_bits.find(s); m != c.accept_bits.end()) return m->second;
  c.spend(kInsertCost);
  c.accept_bits.emplace(s, kAllTypes); // a cycle back to `s` reads kAllTypes
  for (const char *k : {"anyOf", "oneOf", "allOf"}) {
    const auto it = s->find(k);
    if (it == s->end() || !it->is_array() || it->empty()) continue;
    const bool all = std::string_view(k) == "allOf";
    unsigned here = all ? kAllTypes : 0;
    for (const auto &b : *it) {
      const unsigned t = accepted_type_bits(c, &b, depth + 1);
      here = all ? (here & t) : (here | t);
      if (c.spent()) break;
    }
    bits &= here;
  }
  c.accept_bits[s] = bits;
  return bits;
}

// A value's identity under JSON Schema equality: two numbers are one value
// when they are equal as numbers (1 and 1.0), so a number is written by value.
// Keys of an object are sorted. A number's text is at most 25 bytes: an
// integral double inside the 64-bit range is written as that integer, any other
// double as "%.17g", which tells every two doubles apart. "%.0f" wrote 1e300 as
// 301 digits, so 80,000 such numbers cost 590 ms (PR #1107 verification 5).
void canonical_value(const json &v, std::string *out) {
  if (v.is_number()) {
    *out += 'n';
    if (v.is_number_unsigned()) {
      *out += std::to_string(v.get<uint64_t>());
    } else if (v.is_number_integer()) {
      *out += std::to_string(v.get<int64_t>());
    } else {
      const double d = v.get<double>();
      constexpr double k2p63 = 9223372036854775808.0; // 2^63 and 2^64 are exact doubles
      constexpr double k2p64 = 18446744073709551616.0;
      if (std::isfinite(d) && std::floor(d) == d && d >= -k2p63 && d < k2p63) {
        *out += std::to_string(static_cast<int64_t>(d)); // -0.0 is 0
      } else if (std::isfinite(d) && std::floor(d) == d && d >= 0 && d < k2p64) {
        *out += std::to_string(static_cast<uint64_t>(d));
      } else {
        // Outside the 64-bit range, or not integral: never all digits, so never
        // equal to an integer's text.
        char buf[40];
        std::snprintf(buf, sizeof buf, "%.17g", d);
        *out += buf;
      }
    }
  } else if (v.is_array()) {
    *out += '[';
    for (const auto &e : v) {
      canonical_value(e, out);
      *out += ',';
    }
    *out += ']';
  } else if (v.is_object()) {
    *out += '{';
    for (auto it = v.begin(); it != v.end(); ++it) { // std::map: sorted keys
      *out += json(it.key()).dump();
      *out += ':';
      canonical_value(it.value(), out);
      *out += ',';
    }
    *out += '}';
  } else {
    *out += v.dump();
  }
}

// The canonical `const` / `enum` set of schema node `g` (sorted,
// de-duplicated), or a set with count kNone when it has neither. Built once per
// node into the value arena and cached in c.sets, so a `const` is never copied
// and a value never canonicalised or hashed twice. Charges its canonical bytes
// plus kInsertCost a value.
ValueSet node_values(SchemaCheck &c, const json &g) {
  c.spend(kLookupCost);
  if (const auto m = c.sets.find(&g); m != c.sets.end()) return m->second;
  const json *one = nullptr, *many = nullptr;
  if (const auto k = g.find("const"); k != g.end()) {
    one = &*k;
  } else if (const auto e = g.find("enum"); e != g.end() && e->is_array()) {
    many = &*e;
  } else {
    return {};
  }
  const uint32_t first = static_cast<uint32_t>(c.value_end.size());
  const size_t base = c.value_bytes.size();
  // The arena's offsets are 32-bit: the budget charges every byte, so it ends
  // the check long before 4 GB.
  constexpr size_t kArenaMax = 0xF0000000u;
  auto add = [&](const json &x) {
    const size_t before = c.value_bytes.size();
    canonical_value(x, &c.value_bytes);
    if (c.value_bytes.size() > kArenaMax) c.work_left = -1;
    c.value_end.push_back(static_cast<uint32_t>(std::min(c.value_bytes.size(), kArenaMax)));
    c.spend(static_cast<int64_t>(c.value_bytes.size() - before) + kInsertCost);
  };
  if (one != nullptr) {
    add(*one);
  } else {
    for (const auto &x : *many) {
      add(x);
      if (c.spent()) break; // the caller sees the budget gone; the set is not read
    }
  }
  uint32_t count = static_cast<uint32_t>(c.value_end.size()) - first;
  if (count > 1 && !c.spent()) {
    // A sort compares about log2(n) pairs a value, each up to its length.
    int64_t levels = 1;
    for (size_t n = count; n > 1; n >>= 1) ++levels;
    c.spend(static_cast<int64_t>(c.value_bytes.size() - base) * levels);
    if (!c.spent()) {
      // Sort the new values in place: order their indices, then rewrite the
      // tail of the arena in that order, dropping repeats.
      const std::string old(c.value_bytes, base);
      const std::vector<uint32_t> old_end(c.value_end.begin() + first, c.value_end.end());
      auto old_value = [&](uint32_t k) {
        const size_t from = (k == 0 ? base : old_end[k - 1]) - base;
        return std::string_view(old).substr(from, old_end[k] - base - from);
      };
      std::vector<uint32_t> order(count);
      for (uint32_t k = 0; k < count; ++k) order[k] = k;
      std::sort(order.begin(), order.end(),
                [&](uint32_t x, uint32_t y) { return old_value(x) < old_value(y); });
      c.value_bytes.resize(base);
      c.value_end.resize(first);
      std::string_view last;
      for (size_t k = 0; k < order.size(); ++k) {
        const std::string_view v = old_value(order[k]);
        if (k > 0 && v == last) continue;
        c.value_bytes.append(v.data(), v.size());
        c.value_end.push_back(static_cast<uint32_t>(c.value_bytes.size()));
        last = v;
      }
      count = static_cast<uint32_t>(c.value_end.size()) - first;
    }
  }
  for (uint32_t k = first; k < first + count; ++k) {
    const std::string_view v = c.value(k);
    c.spend(static_cast<int64_t>(v.size()) + 8);
    c.value_hash.push_back(static_cast<uint32_t>(std::hash<std::string_view>{}(v)));
  }
  // A set cut short by the budget: keep value_hash in step with value_end.
  c.value_hash.resize(c.value_end.size(), 0);
  c.spend(kInsertCost);
  const ValueSet set{first, count};
  c.sets.emplace(&g, set);
  return set;
}

// The `required` names of node `g`, as a hash set built once.
const std::unordered_set<std::string_view> &required_names(SchemaCheck &c, const json &g) {
  c.spend(kLookupCost);
  const auto [at, fresh] = c.required.try_emplace(&g);
  if (fresh) {
    c.spend(kInsertCost);
    if (const auto rq = g.find("required"); rq != g.end() && rq->is_array())
      for (const auto &x : *rq)
        if (x.is_string()) {
          c.spend(static_cast<int64_t>(x.get_ref<const std::string &>().size()) + kInsertCost);
          at->second.insert(x.get_ref<const std::string &>());
        }
  }
  return at->second;
}

// Costs one comparison of the shorter length per step of one merge of two
// sorted sets. One cached set met twice (two branches that `$ref` one node)
// shares every value, at once.
bool sets_disjoint(SchemaCheck &c, ValueSet a, ValueSet b) {
  c.spend(16);
  if (a.first == b.first && a.count == b.count) return a.count == 0;
  for (uint32_t i = 0, j = 0; i < a.count && j < b.count;) {
    const std::string_view x = c.value(a.first + i), y = c.value(b.first + j);
    c.spend(32 + 2 * static_cast<int64_t>(std::min(x.size(), y.size())));
    if (c.spent()) return false;
    const int cmp = x.compare(y);
    if (cmp == 0) return false;
    if (cmp < 0) ++i;
    else ++j;
  }
  return true;
}

bool closed_object(const json &s) {
  if (s.contains("patternProperties") || s.contains("unevaluatedProperties")) return false;
  const auto ap = s.find("additionalProperties");
  return ap == s.end() || (ap->is_boolean() && !ap->get<bool>());
}

OneOfBranch read_branch(SchemaCheck &c, const json &branch) {
  const json *g = deref(c, &branch);
  if (g == nullptr || !g->is_object()) return {};
  // A `$ref` target may be shared by many branches: read it once.
  const bool shared = g != &branch;
  if (shared) {
    c.spend(kLookupCost);
    if (const auto m = c.branches.find(g); m != c.branches.end()) return m->second;
  }
  c.spend(kInsertCost);
  OneOfBranch b;
  b.known = true;
  b.bits = generated_type_bits(c, g);
  b.accepts = static_cast<uint8_t>(accepted_type_bits(c, g));
  b.values = node_values(c, *g);
  if (const auto p = g->find("properties"); p != g->end() && p->is_object()) {
    b.properties = &*p;
    // A std::map iterates its keys in order, so the run comes out sorted.
    b.pv_first = static_cast<uint32_t>(c.property_sets.size());
    for (auto it = p->begin(); it != p->end(); ++it) {
      c.spend(16);
      const json *d = deref(c, &it.value());
      if (d != nullptr && d->is_object())
        if (const ValueSet v = node_values(c, *d); v.some()) {
          c.spend(static_cast<int64_t>(it.key().size()) + kInsertCost);
          c.property_sets.emplace_back(it.key(), v);
        }
      if (c.spent()) return b;
    }
    b.pv_count = static_cast<uint32_t>(c.property_sets.size()) - b.pv_first;
  }
  if (const auto r = g->find("required"); r != g->end() && r->is_array()) {
    b.rq_first = static_cast<uint32_t>(c.required_pool.size());
    for (const auto &x : *r)
      if (x.is_string()) {
        c.spend(8);
        c.required_pool.push_back(&x.get_ref<const std::string &>());
      }
    b.rq_count = static_cast<uint32_t>(c.required_pool.size()) - b.rq_first;
  }
  b.closed = b.bits == kObj && closed_object(*g);
  if (shared) c.branches.emplace(g, b);
  return b;
}

// The `const` / `enum` set branch `b` gives property `name`, or none. A binary
// search of the branch's sorted run.
ValueSet property_set(SchemaCheck &c, const OneOfBranch &b, std::string_view name) {
  int64_t levels = 1;
  for (uint32_t n = b.pv_count; n > 1; n >>= 1) ++levels;
  c.spend(2 * kLookupCost + levels * (static_cast<int64_t>(name.size()) + 16));
  if (b.pv_count == 0) return {};
  const auto from = c.property_sets.begin() + b.pv_first, to = from + b.pv_count;
  const auto at = std::lower_bound(
      from, to, name, [](const auto &e, std::string_view n) { return e.first < n; });
  if (at != to && at->first == name) return at->second;
  return {};
}

// True when no value XGrammar generates from branch `i` can also satisfy branch
// `j`. XGrammar generates from one branch of a `oneOf` and never checks the
// others, so a value valid for two branches breaks the `oneOf`.
bool cannot_also_match(SchemaCheck &c, const OneOfBranch &i, const OneOfBranch &j) {
  c.spend(16);
  if (!i.known || !j.known) return false;
  // The types `i` generates against the types `j` accepts. A `j` with no `type`
  // accepts every type its keywords do not constrain (accepted_type_bits).
  if (i.bits != 0 && (i.bits & j.accepts) == 0) return true;
  if (i.values.some() && j.values.some() && sets_disjoint(c, i.values, j.values)) return true;
  // A discriminator: a property the value from `i` must carry, whose allowed
  // values do not meet the values `j` allows for it. It proves only objects
  // apart, so it holds only when `i` generates nothing but objects: a string
  // from `type: ["object","string"]` carries no property and can match `j`.
  if (i.bits == kObj && i.properties != nullptr && j.properties != nullptr)
    for (uint32_t k = 0; k < i.rq_count; ++k) {
      const std::string &r = *c.required_pool[i.rq_first + k];
      if (c.spent()) return false;
      const ValueSet a = property_set(c, i, r);
      if (!a.some()) continue;
      const ValueSet b = property_set(c, j, r);
      if (b.some() && sets_disjoint(c, a, b)) return true;
    }
  // Strict mode closes an object to its listed properties, so the value from a
  // closed `i` never carries a key `j` requires and `i` does not list.
  if (i.closed)
    for (uint32_t k = 0; k < j.rq_count; ++k) {
      const std::string &r = *c.required_pool[j.rq_first + k];
      // A std::map lookup: about log2(n) key comparisons.
      c.spend(4 * (static_cast<int64_t>(r.size()) + 16));
      if (c.spent()) return false;
      if (i.properties == nullptr || !i.properties->contains(r)) return true;
    }
  return false;
}

// One linear pass over the values each branch allows (`values_of` gives a
// branch's `const` / `enum` set, or a set with count kNone). Returns:
//   -1  every branch has a set and no value sits in two of them;
//   -3  some branch has no set, and no value sits in two of the sets;
//   >=0 the earlier branch of the first shared value (its pair goes to *other);
//       *after_gap says whether a branch with no set came before it;
//   -2  the budget ran out, or need_all and a branch has no set.
// Each value was hashed once, when its set was built. Two branches that share
// one set (one `$ref` target) meet at its first value.
template <typename ValuesOf>
long shared_value_branch(SchemaCheck &c, const json &branches, ValuesOf values_of, bool need_all,
                         size_t *other, bool *after_gap) {
  ValueOwners owner;
  c.spend(kInsertCost);
  bool gap = false;
  for (size_t i = 0; i < branches.size(); ++i) {
    c.spend(kLookupCost);
    if (c.spent()) return -2;
    const ValueSet vals = values_of(branches[i]);
    if (c.spent()) return -2;
    if (!vals.some()) {
      if (need_all) return -2;
      gap = true;
      continue;
    }
    for (uint32_t k = 0; k < vals.count; ++k) {
      const long e = owner.find_or_add(c, vals.first + k, static_cast<uint32_t>(i));
      if (e >= 0) {
        *other = i;
        if (after_gap) *after_gap = gap;
        return e;
      }
      if (c.spent()) return -2;
    }
  }
  return gap ? -3 : -1;
}

// "" when every pair of `oneOf` branches is provably disjoint, else the refusal
// text. The two common large shapes are proved in one linear pass: a `const` /
// `enum` per branch, and a discriminator (one property every branch requires,
// with a `const` / `enum` per branch). Anything else is tested pair by pair,
// within the check's work budget; the caller refuses when the budget is spent.
std::string oneof_overlap(SchemaCheck &c, const json &branches) {
  auto overlap = [](size_t i, size_t j) {
    return "`oneOf` whose branches " + std::to_string(i) + " and " + std::to_string(j) +
           " can accept the same value (the grammar enforces `oneOf` as `anyOf`; give the "
           "branches different types, a `const` discriminator or disjoint `required` keys)";
  };
  if (branches.size() < 2 || c.spent()) return {};
  // A `const` / `enum` on every branch. The pass reads every branch; the sets it
  // proves apart need no pair test below.
  size_t j = 0;
  bool after_gap = false;
  const long i = shared_value_branch(
      c, branches,
      [&](const json &b) -> ValueSet {
        const json *r = deref(c, &b);
        return r != nullptr && r->is_object() ? node_values(c, *r) : ValueSet{};
      },
      /*need_all=*/false, &j, &after_gap);
  if (i == -1) return {};
  if (i >= 0 && !after_gap) return overlap(static_cast<size_t>(i), j);
  // A discriminator: try each property the first branch requires.
  const json *first = deref(c, &branches[0]);
  if (!c.spent() && first != nullptr && first->is_object())
    if (const auto req = first->find("required"); req != first->end() && req->is_array()) {
      std::unordered_set<std::string_view> tried;
      for (const auto &name : *req) {
        if (!name.is_string()) continue;
        const std::string &d = name.get_ref<const std::string &>();
        c.spend(static_cast<int64_t>(d.size()) + kInsertCost);
        if (c.spent()) return {};
        if (!tried.insert(d).second) continue;
        size_t jj = 0;
        const long ii = shared_value_branch(
            c, branches,
            [&](const json &b) -> ValueSet {
              const json *r = deref(c, &b);
              if (r == nullptr || !r->is_object()) return {};
              // The discriminator tells objects apart only: a branch that can
              // generate a non-object (`type: ["object","string"]`) has no set,
              // so need_all ends the pass and the pairs are tested one by one.
              if (generated_type_bits(c, r) != kObj) return {};
              const auto p = r->find("properties");
              if (p == r->end() || !p->is_object()) return {};
              // A std::map lookup (about log2(n) key comparisons) and a hash lookup.
              c.spend(4 * (static_cast<int64_t>(d.size()) + 16) + kLookupCost);
              const auto pd = p->find(d);
              if (pd == p->end()) return {};
              if (required_names(c, *r).count(d) == 0) return {};
              const json *v = deref(c, &*pd);
              if (v == nullptr || !v->is_object()) return {};
              return node_values(c, *v);
            },
            /*need_all=*/true, &jj, nullptr);
        if (ii == -1) return {};
        if (c.spent()) return {};
      }
    }
  // Pair by pair, only the pairs the value pass left open: a pair where at
  // least one branch has no `const` / `enum` set. A pair of two sets is settled
  // by the pass. It proved every such pair apart (i == -3), or it found the pair
  // (i, j) that shares a value, which is then the answer unless a pair with a
  // set-less branch comes before it. So the loop costs (branches without a
  // set) x (all branches), not branches^2 (31,000 `const`s after one `string`
  // branch spent the whole budget before, PR #1107 verification 5).
  // Whether a branch has a set is read from `read`, not from the pass: the
  // pass stops at the first shared value, so it never reads the branches after
  // j, and a set branch there would count as set-less (a duplicate in the
  // middle of 16,000 `const`s cost i x (N - j) pair tests, verification 6).
  std::vector<OneOfBranch> read;
  read.reserve(branches.size());
  for (const auto &b : branches) {
    if (c.spent()) return {};
    read.push_back(read_branch(c, b));
  }
  std::vector<uint32_t> no_set;
  for (size_t a = 0; a < read.size(); ++a)
    if (!read[a].values.some()) no_set.push_back(static_cast<uint32_t>(a));
  const bool found = i >= 0;
  // 0: apart; 1: they can overlap; 2: the budget ran out.
  auto test = [&](size_t a, size_t b) {
    c.spend(8);
    if (c.spent()) return 2;
    const bool apart =
        cannot_also_match(c, read[a], read[b]) && cannot_also_match(c, read[b], read[a]);
    if (c.spent()) return 2;
    return apart ? 0 : 1;
  };
  for (size_t a = 0; a < read.size(); ++a) {
    if (!read[a].values.some()) {
      for (size_t b = a + 1; b < read.size(); ++b)
        if (const int r = test(a, b)) return r == 1 ? overlap(a, b) : std::string();
      continue;
    }
    for (auto b = std::upper_bound(no_set.begin(), no_set.end(), static_cast<uint32_t>(a));
         b != no_set.end(); ++b) {
      if (found && a == static_cast<size_t>(i) && *b > j) break;
      if (const int r = test(a, *b)) return r == 1 ? overlap(a, *b) : std::string();
    }
    if (found && a == static_cast<size_t>(i)) return overlap(a, j);
  }
  return {};
}

// The first keyword of one schema object that XGrammar would drop, or "".
std::string unenforced_here(SchemaCheck &c, const json &s, bool implied_string) {
  // Reading the keys below costs about this much a key.
  c.spend(kNodeCost * static_cast<int64_t>(s.size()));
  if (const auto a = s.find("allOf"); a != s.end() && a->is_array() && a->size() >= 2)
    return "`allOf` with " + std::to_string(a->size()) +
           " schemas (the grammar would accept any JSON value)";
  for (const char *k : {"not", "if", "then", "else", "dependentRequired", "dependentSchemas"})
    if (s.contains(k)) return std::string("`") + k + "`";
  if (s.contains("multipleOf") && !integer_multiple_of_enforced(s))
    return "`multipleOf` (enforced only on \"type\":\"integer\" with an integer multipleOf up "
           "to 1024 and either no bound or both bounds at most 10000 values apart)";
  if (const auto u = s.find("uniqueItems"); u != s.end() && !(u->is_boolean() && !u->get<bool>()))
    return "`uniqueItems`";
  for (const char *k : {"contains", "minContains", "maxContains"})
    if (s.contains(k)) return std::string("`") + k + "`";
  if (const auto r = s.find("$ref"); r != s.end() && r->is_string()) {
    const std::string &ref = r->get_ref<const std::string &>();
    if (ref != "#" && ref.rfind("#/", 0) != 0)
      return "`$ref` to \"" + ref + "\", outside this schema (the grammar would accept any JSON value)";
    if (resolve(c, ref) == nullptr)
      return "`$ref` to \"" + ref +
             "\", which points at nothing in this schema (a missing key, or an array index "
             "past the end)";
  }
  if (implied_string || has_type(s, "string")) {
    const auto f = s.find("format");
    if (f != s.end() && f->is_string() && !builtin_string_format(f->get<std::string>()))
      return "`format` \"" + f->get<std::string>() + "\" (not one of the built-in formats)";
    if ((s.contains("pattern") || f != s.end()) &&
        (s.contains("minLength") || s.contains("maxLength")))
      return std::string(s.contains("maxLength") ? "`maxLength`" : "`minLength`") +
             " together with `" + (s.contains("pattern") ? "pattern" : "format") + "`";
  }
  // The rest was found by the same probe on the pinned wheel (session log
  // 2026-11-29-grammar-unsupported-keywords, §3.1, second table).
  for (const char *k : {"dependencies", "$dynamicRef", "$recursiveRef"})
    if (s.contains(k)) return std::string("`") + k + "`";
  // XGrammar follows `$ref`, else the one composition keyword, and ignores every
  // other constraint beside it. A `type` the inner schema already implies is
  // redundant, so it is allowed (TND's own forced-tool schema has one).
  const char *head = nullptr;
  int compositions = 0;
  for (const char *k : {"anyOf", "oneOf", "allOf"})
    if (s.contains(k)) {
      if (compositions++ > 0)
        return std::string("`") + head + "` together with `" + k + "` (the grammar keeps one)";
      head = k;
    }
  if (const auto r = s.find("$ref"); r != s.end() && r->is_string()) head = "$ref";
  if (head != nullptr) {
    const unsigned inner = generated_type_bits(c, &s);
    for (auto it = s.begin(); it != s.end(); ++it) {
      if (it.key() == head || !validation_keyword(it.key())) continue;
      if (it.key() == "type" && inner != 0 && (inner & ~declared_type_bits(s)) == 0) continue;
      return "`" + it.key() + "` beside `" + head + "` (the grammar follows `" + head +
             "` and ignores `" + it.key() + "`)";
    }
  }
  // `enum` / `const` win over every sibling except a `type` all their values meet.
  const bool has_enum = s.contains("enum"), has_const = s.contains("const");
  if (has_enum && has_const) return "`enum` together with `const` (the grammar keeps one)";
  if (has_enum || has_const) {
    const char *vk = has_enum ? "enum" : "const";
    for (auto it = s.begin(); it != s.end(); ++it)
      if (validation_keyword(it.key()) && it.key() != vk && it.key() != "type")
        return "`" + it.key() + "` beside `" + vk + "` (the grammar keeps only the `" + vk +
               "` values)";
    if (const unsigned declared = declared_type_bits(s)) {
      // The values, read in place (a `const` is not copied).
      const json &vals = has_enum ? s["enum"] : s["const"];
      auto wrong = [&](const json &v) {
        return "`" + std::string(vk) + "` value " + v.dump() +
               ", which is not of the declared `type` (the grammar would emit it)";
      };
      if (has_const) {
        if ((value_type_bit(vals) & declared) == 0) return wrong(vals);
      } else if (vals.is_array()) {
        c.spend(static_cast<int64_t>(vals.size()));
        for (const auto &v : vals)
          if ((value_type_bit(v) & declared) == 0) return wrong(v);
      }
    }
  }
  // A `required` name `properties` does not list: XGrammar drops it. When
  // `additionalProperties` allows the key the reply may carry it, but nothing
  // makes the reply carry it (checked on the pinned wheel, PR #1107 review).
  if (const auto req = s.find("required"); req != s.end() && req->is_array()) {
    const auto props = s.find("properties");
    for (const auto &r : *req) {
      if (!r.is_string()) continue;
      const std::string &name = r.get_ref<const std::string &>();
      // A std::map lookup: about log2(n) key comparisons.
      c.spend(4 * (static_cast<int64_t>(name.size()) + 16));
      if (c.spent()) return {};
      if (props == s.end() || !props->is_object() || !props->contains(name))
        return "`required` name \"" + name +
               "\", which `properties` does not list (the grammar does not enforce it)";
    }
  }
  // With no `type` (and no keyword that makes the schema an object or an array)
  // XGrammar allows any JSON value and ignores the type-specific constraints.
  if (!implied_string && !s.contains("type") && head == nullptr && !has_enum && !has_const &&
      !s.contains("properties") && !s.contains("additionalProperties") && !s.contains("items") &&
      !s.contains("prefixItems"))
    for (const char *k :
         {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minLength", "maxLength",
          "pattern", "format", "minItems", "maxItems", "minProperties", "maxProperties",
          "patternProperties", "propertyNames", "unevaluatedProperties", "unevaluatedItems"})
      if (s.contains(k))
        return std::string("`") + k + "` on a schema with no `type` (the grammar would allow any "
                                      "JSON value there)";
  // XGrammar enforces `oneOf` as `anyOf`: a value two branches accept breaks it.
  // Served only when every pair of branches is provably disjoint.
  if (const auto o = s.find("oneOf"); o != s.end() && o->is_array())
    if (std::string why = oneof_overlap(c, *o); !why.empty()) return why;
  return {};
}

} // namespace

std::string unenforced_schema_keyword(const std::string &text) {
  const json root = json::parse(text);
  SchemaCheck check{root};
  // One entry per node the walk visits: how to spell its JSON pointer, built
  // only for a refusal. Before, each stack item carried its whole path string,
  // so every child of a deep node with long keys copied it (a 500 KB schema
  // could need about 18 GB, PR #1107 verification 4, cause 1).
  // 24 bytes a node: the int32 indexes would need a schema of 2^31 nodes to
  // overflow, far past any request body.
  struct Step {
    // The property name under `keyword`; with no keyword, a `$ref` target's
    // `$ref` (its pointer is the ref itself); nullptr for the root and indexes.
    const std::string *name;
    const char *keyword; // the keyword the node sits under, or nullptr
    int32_t parent;      // index in `trail`, or -1 for the root
    int32_t index;       // the array index under `keyword`, or -1
  };
  struct Item {
    const json *node;
    Step step;
    bool implied_string;
  };
  std::vector<Step> trail;
  auto path_of = [&](int32_t at) {
    std::vector<std::string> parts;
    std::string base;
    for (; at >= 0; at = trail[at].parent) {
      const Step &st = trail[at];
      if (st.keyword == nullptr && st.name != nullptr) {
        base = st.name->substr(1);
        break;
      }
      std::string part;
      if (st.keyword != nullptr) part = std::string("/") + st.keyword;
      if (st.keyword != nullptr && st.name != nullptr) part += "/" + pointer_token(*st.name);
      if (st.index >= 0) part += "/" + std::to_string(st.index);
      parts.push_back(std::move(part));
    }
    for (auto p = parts.rbegin(); p != parts.rend(); ++p) base += *p;
    return base.empty() ? std::string("/") : base;
  };
  auto too_costly = [&](int32_t at) {
    return "the JSON schema is too costly to check: this server checks every schema for "
           "keywords its grammar engine (XGrammar) does not enforce, and this schema used up the "
           "check budget at \"" +
           path_of(at) +
           "\". Make the schema smaller; a large `oneOf` is cheapest to check with a `const` / "
           "`enum` discriminator property that every branch requires, or written as `anyOf`";
  };
  std::vector<Item> stack{{&root, {nullptr, nullptr, -1, -1}, false}};
  // Each node is checked once per context. A `$ref` target is pushed too, so a
  // keyword in a container the walk does not know (`#/components/schemas/X`,
  // `#/x`) is still checked; XGrammar follows a local `$ref` to any path.
  NodeSet visited[2];
  while (!stack.empty()) {
    const Item it = stack.back();
    stack.pop_back();
    const json &s = *it.node;
    check.spend(kNodeCost);
    if (!s.is_object()) continue; // `true`, `false`: nothing to drop
    if (!visited[it.implied_string ? 1 : 0].insert(&s)) continue;
    const int32_t here = static_cast<int32_t>(trail.size());
    trail.push_back(it.step);
    const std::string what = unenforced_here(check, s, it.implied_string);
    if (check.spent()) return too_costly(here);
    if (!what.empty())
      return "the JSON schema uses " + what + " at \"" + path_of(here) +
             "\", which this server's grammar engine (XGrammar) does not enforce: the reply "
             "could break the schema there. Rewrite that part of the schema without it";
    // Only objects are pushed: `true`, `false` and other values drop nothing.
    auto push = [&](const json &child, Step step, bool implied) {
      check.spend(16);
      if (child.is_object()) stack.push_back({&child, step, implied});
    };
    if (const auto r = s.find("$ref"); r != s.end() && r->is_string()) {
      const std::string &ref = r->get_ref<const std::string &>();
      if (const json *target = resolve(check, ref))
        push(*target, {&ref, nullptr, here, -1}, it.implied_string);
    }
    // Where JSON Schema puts sub-schemas. `const`, `enum`, `default`, `examples`
    // and the like hold data, so they are not walked.
    for (const char *k : {"properties", "patternProperties", "$defs", "definitions",
                          "dependentSchemas"}) {
      const auto m = s.find(k);
      if (m == s.end() || !m->is_object()) continue;
      for (auto e = m->begin(); e != m->end(); ++e)
        push(e.value(), {&e.key(), k, here, -1}, false);
    }
    for (const char *k : {"items", "additionalProperties", "unevaluatedProperties",
                          "propertyNames", "additionalItems", "unevaluatedItems", "contains",
                          "not", "if", "then", "else"}) {
      const auto v = s.find(k);
      if (v == s.end()) continue;
      const bool names = std::string(k) == "propertyNames";
      if (v->is_object()) {
        push(*v, {nullptr, k, here, -1}, names);
      } else if (v->is_array()) { // the old array form of `items`
        for (size_t i = 0; i < v->size(); ++i)
          push((*v)[i], {nullptr, k, here, static_cast<int32_t>(i)}, names);
      }
    }
    for (const char *k : {"allOf", "anyOf", "oneOf", "prefixItems"}) {
      const auto v = s.find(k);
      if (v == s.end() || !v->is_array()) continue;
      for (size_t i = 0; i < v->size(); ++i)
        push((*v)[i], {nullptr, k, here, static_cast<int32_t>(i)}, it.implied_string);
    }
    if (check.spent()) return too_costly(here);
  }
  return {};
}

GrammarCompilerOptions GrammarCompilerOptions::derive(unsigned hardware_threads) {
  GrammarCompilerOptions o;
  const int hw = hardware_threads == 0 ? 1 : static_cast<int>(hardware_threads);
  // Compiles may use half the host's threads (vLLM sizes its compile pool so),
  // never fewer than 2, so a second compile always has a slot.
  const int budget = std::max(2, hw / 2);
  // 8 threads per compile is vLLM's max_threads; slots get what is left, at
  // least 2. Measured here: 4 threads cut a 1,009 ms compile to 412 ms and a
  // 347 ms one to 135 ms (session log 2026-11-28-grammar-width-and-cache).
  o.compile_slots = budget < 16 ? 2 : budget / 8;
  o.compile_threads = std::max(1, std::min(8, budget / o.compile_slots));
  // vLLM's default (VLLM_XGRAMMAR_CACHE_MB = 512, "enough for roughly 1000 JSON
  // schemas"). Measured here: a 25-property schema holds 1.0 MB of cache, 1,500
  // required properties 26.3 MB, 5,000 required properties 106.7 MB.
  o.cache_limit_bytes = int64_t{512} << 20;
  return o;
}

std::string GrammarCompilerOptions::describe() const {
  std::string d = std::to_string(compile_slots) + " compile slot" +
                  (compile_slots == 1 ? "" : "s") + " of " + std::to_string(compile_threads) +
                  " thread" + (compile_threads == 1 ? "" : "s") + ", cache cap ";
  d += cache_limit_bytes < 0 ? std::string("none")
                             : std::to_string(cache_limit_bytes >> 20) + " MiB";
  return d;
}

std::string choice_as_grammar(const std::vector<std::string> &choices) {
  // vLLM escape_ebnf_string: backslash, quote, LF, CR, TAB by name; every
  // other C0 control and DEL as \uXXXX.
  std::string g = "root ::= ";
  bool first = true;
  for (const std::string &c : choices) {
    if (!first)
      g += " | ";
    first = false;
    g += '"';
    for (unsigned char ch : c) {
      switch (ch) {
      case '\\':
        g += "\\\\";
        break;
      case '"':
        g += "\\\"";
        break;
      case '\n':
        g += "\\n";
        break;
      case '\r':
        g += "\\r";
        break;
      case '\t':
        g += "\\t";
        break;
      default:
        if (ch < 0x20 || ch == 0x7F) {
          char u[8];
          std::snprintf(u, sizeof(u), "\\u%04x", ch);
          g += u;
        } else {
          g += static_cast<char>(ch);
        }
      }
    }
    g += '"';
  }
  return g;
}

} // namespace server
} // namespace tnd
