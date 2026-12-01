#include "tokenizer.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "tokenizers_cpp.h"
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

Tokenizer::Tokenizer(std::unique_ptr<tokenizers::Tokenizer> inner,
                     std::optional<int32_t> eos_token_id,
                     std::optional<int32_t> pad_token_id)
    : eos_token_id_(eos_token_id), pad_token_id_(pad_token_id) {
  slots_.push_back(std::make_unique<Slot>());
  slots_.back()->inner = std::move(inner);
}

Tokenizer::~Tokenizer() = default;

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
