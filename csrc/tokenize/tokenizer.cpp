#include "tokenizer.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "tokenizers_cpp.h"
#include "tokenizers_c.h"
#include <nlohmann/json.hpp>

namespace tnd {
namespace tokenize {

namespace {

// "bos_token" / "eos_token" may be either a plain string or an object of the
// form {"content": "...", ...}. Returns the token string, or empty if absent.
std::string extract_token_string(const nlohmann::json &cfg, const char *key) {
  auto it = cfg.find(key);
  if (it == cfg.end() || it->is_null())
    return "";
  if (it->is_string())
    return it->get<std::string>();
  if (it->is_object()) {
    auto cit = it->find("content");
    if (cit != it->end() && cit->is_string())
      return cit->get<std::string>();
  }
  return "";
}

// Mirrors python/tnd/generation_config.py's `_coerce_eos_ids`: a scalar or a
// list, non-negative integers only. `is_number_integer()` already rejects a
// JSON bool (nlohmann stores it as its own type, not an integer), a float, a
// string and a null -- none of those says where a sequence ends.
std::vector<int32_t> coerce_eos_ids(const nlohmann::json &value) {
  std::vector<int32_t> out;
  if (value.is_null())
    return out;
  std::vector<nlohmann::json> items;
  if (value.is_array()) {
    for (const auto &v : value)
      items.push_back(v);
  } else {
    items.push_back(value);
  }
  for (const auto &item : items) {
    if (item.is_number_integer()) {
      int64_t v = item.get<int64_t>();
      if (v >= 0)
        out.push_back(static_cast<int32_t>(v));
    }
  }
  return out;
}

} // namespace

std::string sanitize_tokenizer_blob(const std::string &blob) {
  try {
    auto parsed =
        nlohmann::json::parse(blob, nullptr, /*allow_exceptions=*/false);
    if (parsed.is_discarded() || !parsed.is_object()) {
      return blob;
    }

    std::vector<std::string> removed;

    auto erase_model_key_if_present =
        [&](nlohmann::json &obj, const std::string &key, bool condition) {
          if (condition && obj.contains(key)) {
            obj.erase(key);
            removed.push_back("model." + key);
          }
        };

    if (parsed.contains("model") && parsed["model"].is_object()) {
      auto &model = parsed["model"];
      erase_model_key_if_present(model, "ignore_merges", true);
      erase_model_key_if_present(model, "byte_fallback", true);
      erase_model_key_if_present(model, "dropout",
                                 model.contains("dropout") &&
                                     model["dropout"].is_null());

      // BPE merges format bridge (tokenizers >= 0.20 -> 0.13.3). The modern
      // HF format stores each merge as a JSON pair array ["a", "b"]; the
      // vendored 0.13.3 crate deserializes "merges" as Vec<String> and splits
      // each entry on a single space, expecting exactly two parts. GLM-4-9B
      // (THUDM/glm-4-9b-chat-hf) ships the pair-array form, so serde fails BPE
      // deserialization and reports "data did not match any variant of untagged
      // enum ModelWrapper" deep inside the merges array. Rewrite each pair to
      // the space-joined string form the old crate expects. Semantically
      // identical; only the on-wire encoding changes.
      if (model.contains("merges") && model["merges"].is_array() &&
          !model["merges"].empty() && model["merges"][0].is_array()) {
        nlohmann::json rewritten = nlohmann::json::array();
        bool ok = true;
        for (const auto &merge : model["merges"]) {
          if (merge.is_array() && merge.size() == 2 && merge[0].is_string() &&
              merge[1].is_string()) {
            rewritten.push_back(merge[0].get<std::string>() + " " +
                                merge[1].get<std::string>());
          } else if (merge.is_string()) {
            rewritten.push_back(merge);
          } else {
            // Unexpected shape -- abandon the rewrite and let the original
            // blob flow through the untouched error path.
            ok = false;
            break;
          }
        }
        if (ok) {
          model["merges"] = std::move(rewritten);
          removed.push_back("model.merges[pair->string]");
        }
      }
    }

    if (parsed.contains("ignore_merges")) {
      parsed.erase("ignore_merges");
      removed.push_back("ignore_merges");
    }

    if (removed.empty()) {
      return blob;
    }

    std::ostringstream msg;
    msg << "tokenizer.json sanitized for tokenizers 0.13.3 compatibility: "
           "changed: ";
    for (size_t i = 0; i < removed.size(); ++i) {
      if (i)
        msg << ", ";
      msg << removed[i];
    }
    std::cerr << msg.str() << '\n';

    return parsed.dump();
  } catch (...) {
    return blob;
  }
}

std::vector<int32_t> template_prefix_ids(const std::string &tokenizer_json) {
  nlohmann::json tj =
      nlohmann::json::parse(tokenizer_json, nullptr, /*allow_exceptions=*/false);
  if (tj.is_discarded() || !tj.is_object())
    return {};
  auto pit = tj.find("post_processor");
  if (pit == tj.end() || !pit->is_object())
    return {};

  // Llama 3 wraps the template in {"type": "Sequence", "processors": [...]}.
  const nlohmann::json *tmpl = nullptr;
  auto is_template = [](const nlohmann::json &n) {
    auto t = n.find("type");
    return t != n.end() && t->is_string() && *t == "TemplateProcessing";
  };
  if (is_template(*pit)) {
    tmpl = &*pit;
  } else if (auto procs = pit->find("processors");
             procs != pit->end() && procs->is_array()) {
    for (const auto &p : *procs)
      if (p.is_object() && is_template(p)) {
        tmpl = &p;
        break;
      }
  }
  if (tmpl == nullptr)
    return {};

  auto single = tmpl->find("single");
  auto specials = tmpl->find("special_tokens");
  if (single == tmpl->end() || !single->is_array() ||
      specials == tmpl->end() || !specials->is_object())
    return {};

  std::vector<int32_t> out;
  for (const auto &piece : *single) {
    if (!piece.is_object())
      return {};
    if (piece.contains("Sequence"))
      return out;  // only the tokens before "$A"
    auto st = piece.find("SpecialToken");
    if (st == piece.end() || !st->is_object())
      return {};
    auto name = st->find("id");
    if (name == st->end() || !name->is_string())
      return {};
    auto entry = specials->find(name->get<std::string>());
    if (entry == specials->end() || !entry->is_object())
      return {};
    auto ids = entry->find("ids");
    if (ids == entry->end() || !ids->is_array())
      return {};
    for (const auto &id : *ids) {
      if (!id.is_number_integer() || id.get<int64_t>() < 0 ||
          id.get<int64_t>() > INT32_MAX)
        return {};
      out.push_back(static_cast<int32_t>(id.get<int64_t>()));
    }
  }
  return {};  // a template with no "$A" is not a prompt template
}

std::vector<int32_t> resolve_prompt_prefix(std::vector<int32_t> template_prefix,
                                           std::optional<bool> add_bos_token,
                                           std::optional<int32_t> bos_token_id) {
  if (!add_bos_token.has_value() || !bos_token_id.has_value())
    return template_prefix;
  const int32_t bos = *bos_token_id;
  if (!*add_bos_token) {
    template_prefix.erase(
        std::remove(template_prefix.begin(), template_prefix.end(), bos),
        template_prefix.end());
    return template_prefix;
  }
  if (template_prefix.empty())
    template_prefix.push_back(bos);
  return template_prefix;
}

Tokenizer::Tokenizer(std::unique_ptr<tokenizers::Tokenizer> inner,
                     std::optional<int32_t> eos_token_id,
                     std::optional<int32_t> pad_token_id)
    : eos_token_id_(eos_token_id), pad_token_id_(pad_token_id) {
  slots_.push_back(std::make_unique<Slot>());
  slots_.back()->inner = std::move(inner);
}

Tokenizer::~Tokenizer() {
#if defined(TOKENIZERS_C_HAS_DECODE_STREAM)
  if (stream_handle_ != nullptr)
    tokenizers_free(stream_handle_);
#endif
}

namespace {
std::atomic<uint64_t> g_stream_invalid_prefix{0};
std::atomic<uint64_t> g_stream_forced{0};
std::atomic<uint64_t> g_stream_max_pending{0};
} // namespace

DecodeStream::~DecodeStream() {
#if defined(TOKENIZERS_C_HAS_DECODE_STREAM)
  if (state_ != nullptr) {
    uint64_t invalid = 0, forced = 0, pending = 0;
    tokenizers_decode_stream_counters(state_, &invalid, &forced, &pending);
    if (invalid != 0)
      g_stream_invalid_prefix.fetch_add(invalid, std::memory_order_relaxed);
    if (forced != 0)
      g_stream_forced.fetch_add(forced, std::memory_order_relaxed);
    uint64_t seen = g_stream_max_pending.load(std::memory_order_relaxed);
    while (pending > seen &&
           !g_stream_max_pending.compare_exchange_weak(
               seen, pending, std::memory_order_relaxed)) {
    }
    tokenizers_decode_stream_free(state_);
  }
#endif
}

uint64_t Tokenizer::decode_stream_invalid_prefix_total() {
  return g_stream_invalid_prefix.load(std::memory_order_relaxed);
}
uint64_t Tokenizer::decode_stream_forced_total() {
  return g_stream_forced.load(std::memory_order_relaxed);
}
uint64_t Tokenizer::decode_stream_max_pending() {
  return g_stream_max_pending.load(std::memory_order_relaxed);
}

std::unique_ptr<DecodeStream>
Tokenizer::new_decode_stream(bool skip_special_tokens) const {
#if defined(TOKENIZERS_C_HAS_DECODE_STREAM)
  if (stream_handle_ == nullptr)
    return nullptr;
  void *state = tokenizers_decode_stream_new();
  if (state == nullptr)
    return nullptr;
  return std::unique_ptr<DecodeStream>(
      new DecodeStream(state, skip_special_tokens));
#else
  (void)skip_special_tokens;
  return nullptr;
#endif
}

bool Tokenizer::decode_stream_step(DecodeStream &s, int32_t id,
                                   std::string *out) const {
#if defined(TOKENIZERS_C_HAS_DECODE_STREAM)
  if (s.skip_special_tokens_ && !special_token_ids_.empty() &&
      special_token_ids_.count(id) != 0)
    return false;
  const char *data = nullptr;
  size_t len = 0;
  if (tokenizers_decode_stream_step(stream_handle_, s.state_,
                                    static_cast<uint32_t>(id), &data,
                                    &len) == 0 ||
      len == 0)
    return false;
  out->append(data, len);
  return true;
#else
  (void)s;
  (void)id;
  (void)out;
  return false;
#endif
}

bool Tokenizer::decode_stream_flush(DecodeStream &s, std::string *out) const {
#if defined(TOKENIZERS_C_HAS_DECODE_STREAM)
  const char *data = nullptr;
  size_t len = 0;
  if (tokenizers_decode_stream_flush(stream_handle_, s.state_, &data, &len) ==
          0 ||
      len == 0)
    return false;
  out->append(data, len);
  return true;
#else
  (void)s;
  (void)out;
  return false;
#endif
}

std::unique_ptr<Tokenizer> Tokenizer::from_pretrained(const std::string &path) {
  // TND_TOKENIZER_POOL: independent tokenizer instances (see the pool note in
  // tokenizer.h). Default 4: slot 0 decodes, 3 slots encode. With 1, every
  // HTTP worker's encode and the driver's per-token decode share one lock, and
  // a burst of long prompts stalled the step loop for 2-4 s at the start of a
  // DeepSeek-V4 contract cell (c128 / c256, ~17 ms per 13.9k-token encode).
  // Clamped to [1, 64]. An unparsable value keeps the default.
  int pool = 4;
  if (const char *env = std::getenv("TND_TOKENIZER_POOL")) {
    char *end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end != env && *end == '\0' && v > 0)
      pool = static_cast<int>(std::min<long>(v, 64));
  }
  return from_pretrained(path, pool);
}

std::unique_ptr<Tokenizer> Tokenizer::from_pretrained(const std::string &path,
                                                      int pool_size) {
  if (pool_size < 1)
    throw std::invalid_argument("tokenizer pool_size must be >= 1");
  // Attempt to read tokenizer.json
  std::string json_path = path + "/tokenizer.json";
  std::ifstream ifs(json_path);
  if (!ifs.is_open()) {
    throw std::runtime_error("Could not open " + json_path);
  }

  std::stringstream buffer;
  buffer << ifs.rdbuf();
  std::string blob = buffer.str();

  const std::string sanitized = sanitize_tokenizer_blob(blob);
  auto tok = std::make_unique<Tokenizer>(
      tokenizers::Tokenizer::FromBlobJSON(sanitized));
  // Every instance is built from the same blob, so all of them encode and
  // decode identically.
  for (int i = 1; i < pool_size; ++i) {
    tok->slots_.push_back(std::make_unique<Slot>());
    tok->slots_.back()->inner = tokenizers::Tokenizer::FromBlobJSON(sanitized);
  }
#if defined(TOKENIZERS_C_HAS_DECODE_STREAM)
  // The streaming-decode instance, from the same blob (see stream_handle_).
  tok->stream_handle_ =
      tokenizers_new_from_str(sanitized.data(), sanitized.size());
#endif

  // Parse special-token ids from tokenizer.json "added_tokens" (special==true).
  // The vendored tokenizers-cpp Decode() cannot skip special tokens, so we
  // remember which ids are special and strip them ourselves in decode().
  try {
    nlohmann::json tj = nlohmann::json::parse(blob);
    if (auto it = tj.find("added_tokens"); it != tj.end() && it->is_array()) {
      for (const auto &at : *it) {
        auto sit = at.find("special");
        bool is_special =
            (sit != at.end() && sit->is_boolean() && sit->get<bool>());
        auto iit = at.find("id");
        if (is_special && iit != at.end() && iit->is_number_integer()) {
          tok->special_token_ids_.insert(iit->get<int32_t>());
          auto cit = at.find("content");
          if (cit != at.end() && cit->is_string())
            tok->special_token_texts_.push_back(cit->get<std::string>());
        }
        auto cit = at.find("content");
        if (cit != at.end() && cit->is_string()) {
          tok->added_token_contents_.insert(cit->get<std::string>());
        }
      }
    }
  } catch (...) {
    // Leave special_token_ids_ empty; decode() will not strip anything.
  }

  // Optionally parse tokenizer_config.json for chat_template, bos/eos tokens,
  // and add_bos_token. Missing/malformed config must not throw.
  std::optional<bool> cfg_add_bos;
  std::string cfg_path = path + "/tokenizer_config.json";
  std::ifstream cfg_ifs(cfg_path);
  if (cfg_ifs.is_open()) {
    try {
      std::stringstream cfg_buf;
      cfg_buf << cfg_ifs.rdbuf();
      nlohmann::json cfg = nlohmann::json::parse(cfg_buf.str());

      if (auto it = cfg.find("chat_template");
          it != cfg.end() && it->is_string()) {
        tok->chat_template_ = it->get<std::string>();
      }

      if (auto it = cfg.find("add_bos_token");
          it != cfg.end() && it->is_boolean()) {
        tok->add_bos_token_ = it->get<bool>();
        cfg_add_bos = it->get<bool>();
      }

      // Resolve bos/eos token strings to ids: only accept the id when the
      // token string encodes to exactly one token, else leave nullopt.
      auto resolve = [&](const char *key) -> std::optional<int32_t> {
        std::string s = extract_token_string(cfg, key);
        if (s.empty())
          return std::nullopt;
        std::vector<int32_t> ids = tok->decode_slot().inner->Encode(s);
        if (ids.size() == 1)
          return ids[0];
        return std::nullopt;
      };

      tok->bos_token_id_ = resolve("bos_token");
      if (auto eos = resolve("eos_token"); eos.has_value()) {
        tok->eos_token_id_ = eos;
      }
    } catch (...) {
      // Leave chat_template_ empty and ids at their defaults.
    }
  }

  // /v1/completions prompts start with these ids, as Hugging Face's
  // tokenizer(text) does. Without them Llama-3.2-1B on 1x RTX 5090 (develop
  // 141c840, 2026-12-16) matched HF greedy output on 1 of 8 prompts; with
  // <|begin_of_text|> written into the prompt by hand, on 3 of 4.
  tok->prompt_prefix_ids_ = resolve_prompt_prefix(
      template_prefix_ids(blob), cfg_add_bos, tok->bos_token_id_);

  // Current Hugging Face checkpoints ship the template as its own file
  // (gpt-oss has no "chat_template" key in tokenizer_config.json at all).
  // transformers loads this file over the config field, so the file wins here
  // too. Without it the server fell back to joining message contents: on
  // 2026-11-20 "What is 17*23?" reached gpt-oss as 7 prompt tokens, not 74.
  std::ifstream tmpl_ifs(path + "/chat_template.jinja");
  if (tmpl_ifs.is_open()) {
    std::stringstream tmpl_buf;
    tmpl_buf << tmpl_ifs.rdbuf();
    if (!tmpl_buf.str().empty()) {
      tok->chat_template_ = tmpl_buf.str();
    }
  }

  try {
    tok->harmony_ = tok->decode_slot().inner->Encode("<|channel|>").size() == 1;
  } catch (...) {
    tok->harmony_ = false;
  }

  if (tok->eos_token_id_.has_value()) {
    tok->stop_token_ids_.insert(*tok->eos_token_id_);
  }

  // Optionally parse generation_config.json's "eos_token_id" (scalar or
  // list) into the stop set. Missing/malformed must not throw, same
  // contract as tokenizer_config.json above. A model with one stop id (the
  // common case) gets nothing new here: resolve("eos_token") already put it
  // in the set.
  std::string gen_cfg_path = path + "/generation_config.json";
  std::ifstream gen_ifs(gen_cfg_path);
  if (gen_ifs.is_open()) {
    try {
      std::stringstream gen_buf;
      gen_buf << gen_ifs.rdbuf();
      nlohmann::json gen_cfg = nlohmann::json::parse(gen_buf.str());
      if (auto it = gen_cfg.find("eos_token_id"); it != gen_cfg.end()) {
        for (int32_t id : coerce_eos_ids(*it)) {
          tok->stop_token_ids_.insert(id);
        }
      }
    } catch (...) {
      // Leave stop_token_ids_ at whatever tokenizer_config.json gave it.
    }
  }

  // A stop set wider than the one eos token is the generation_config path
  // (gpt-oss: <|return|>, <|endoftext|>, <|call|>); say which ids end a turn,
  // once per load, so a server log shows why a request stopped where it did.
  if (tok->stop_token_ids_.size() > 1) {
    std::ostringstream msg;
    msg << "[TND-ENGAGE][core] tokenizer stop set INIT: "
        << tok->stop_token_ids_.size()
        << " ids from tokenizer_config + generation_config.json:";
    std::vector<int32_t> ids(tok->stop_token_ids_.begin(), tok->stop_token_ids_.end());
    std::sort(ids.begin(), ids.end());
    for (int32_t id : ids) msg << ' ' << id;
    std::cerr << msg.str() << '\n';
  }

  return tok;
}

Tokenizer::Slot &Tokenizer::lock_encode_slot(std::unique_lock<std::mutex> &lk) {
  const size_t n = slots_.size();
  if (n == 1) {
    lk = std::unique_lock<std::mutex>(slots_[0]->mu);
    return *slots_[0];
  }
  // Slots 1..n-1 serve encode(). Take any free one; if all are busy, wait on
  // one picked round-robin so waiting threads spread across the slots.
  const size_t lanes = n - 1;
  const size_t start = next_encode_.fetch_add(1, std::memory_order_relaxed);
  for (size_t k = 0; k < lanes; ++k) {
    Slot &s = *slots_[1 + (start + k) % lanes];
    std::unique_lock<std::mutex> attempt(s.mu, std::try_to_lock);
    if (attempt.owns_lock()) {
      lk = std::move(attempt);
      return s;
    }
  }
  Slot &s = *slots_[1 + start % lanes];
  lk = std::unique_lock<std::mutex>(s.mu);
  return s;
}

std::vector<int32_t> Tokenizer::encode(const std::string &text) {
  // The HTTP front end calls encode() from many worker threads concurrently;
  // each call holds one slot's mutex for its whole Encode (see tokenizer.h).
  std::unique_lock<std::mutex> lk;
  Slot &slot = lock_encode_slot(lk);
  return slot.inner->Encode(text);
}

std::vector<int32_t> Tokenizer::encode_prompt(const std::string &text) {
  std::vector<int32_t> ids = encode(text);
  const auto &pre = prompt_prefix_ids_;
  if (pre.empty() ||
      (ids.size() >= pre.size() && std::equal(pre.begin(), pre.end(), ids.begin())))
    return ids;
  ids.insert(ids.begin(), pre.begin(), pre.end());
  return ids;
}

std::string Tokenizer::decode_locked(const Slot &slot,
                                     const std::vector<int32_t> &ids,
                                     bool skip_special_tokens) const {
  // The vendored tokenizers-cpp Decode() takes only the id list. When the
  // caller asks to skip special tokens, filter them out of the id list first.
  if (skip_special_tokens && !special_token_ids_.empty()) {
    std::vector<int32_t> filtered;
    filtered.reserve(ids.size());
    for (int32_t id : ids) {
      if (special_token_ids_.find(id) == special_token_ids_.end()) {
        filtered.push_back(id);
      }
    }
    return slot.inner->Decode(filtered);
  }
  return slot.inner->Decode(ids);
}

std::string Tokenizer::decode(const std::vector<int32_t> &ids,
                              bool skip_special_tokens) const {
  // Decode runs on slot 0, which encode() never takes once the pool has more
  // than one slot (see tokenizer.h).
  Slot &slot = decode_slot();
  std::lock_guard<std::mutex> guard(slot.mu);
  return decode_locked(slot, ids, skip_special_tokens);
}

std::string
Tokenizer::decode_incremental(const std::vector<int32_t> &prev_tokens,
                              const std::vector<int32_t> &new_tokens) {
  if (new_tokens.empty())
    return "";

  // Take slot 0's lock once for both Decode calls. std::mutex is not
  // recursive, so call the unlocked decode_locked() helper rather than the
  // public decode() (which would re-lock and deadlock).
  Slot &slot = decode_slot();
  std::lock_guard<std::mutex> guard(slot.mu);

  // Decode prev_tokens
  std::string prev_str =
      decode_locked(slot, prev_tokens, /*skip_special_tokens=*/false);

  // Decode prev_tokens + new_tokens
  std::vector<int32_t> combined = prev_tokens;
  combined.insert(combined.end(), new_tokens.begin(), new_tokens.end());
  std::string combined_str =
      decode_locked(slot, combined, /*skip_special_tokens=*/false);

  if (combined_str.size() >= prev_str.size()) {
    return combined_str.substr(prev_str.size());
  }
  return combined_str; // fallback
}

} // namespace tokenize
} // namespace tnd
