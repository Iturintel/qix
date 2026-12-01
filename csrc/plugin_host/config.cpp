// config.cpp -- the one plugin config file.
//
//   {"version": 1,
//    "plugins": [{"name": "acme", "path": "/opt/tnd/plugins/libtnd-plugin-acme.so",
//                 "enabled": true, "kinds": ["model_source", "kernels"],
//                 "config": {"key_dir": "/etc/acme/keys"}}],
//    "prefer": {"allocator": "acme.vmm"}}
//
// Every error is fatal for the whole file. The file may configure a MODEL_SOURCE,
// and a model source that fails must stop start-up (it fails closed), so an unreadable
// or malformed file cannot fall back to the builtin.
#include <fstream>
#include <set>
#include <sstream>

#include <nlohmann/json.hpp>

#include "csrc/plugin_host/host_internal.h"

namespace tnd::plugin_host {
namespace {

using json = nlohmann::json;

bool only_keys(const json &obj, std::initializer_list<const char *> allowed, const std::string &where,
               std::string *why) {
  for (auto it = obj.begin(); it != obj.end(); ++it) {
    bool ok = false;
    for (const char *k : allowed) ok = ok || it.key() == k;
    if (!ok) {
      *why = "unknown key \"" + it.key() + "\" in " + where;
      return false;
    }
  }
  return true;
}

}  // namespace

bool read_config(const std::string &path, PluginConfig *out, std::string *why) {
  std::ifstream f(path);
  if (!f) {
    *why = "cannot read " + path;
    return false;
  }
  std::stringstream ss;
  ss << f.rdbuf();
  // Refuse a key that appears twice in one object. nlohmann keeps the last value,
  // so a file could list model_source in a first "kinds" that a second one hides.
  std::vector<std::set<std::string>> keys_at_depth;
  std::string duplicate;
  json::parser_callback_t on_event = [&](int, json::parse_event_t ev, json &parsed) {
    if (ev == json::parse_event_t::object_start) keys_at_depth.emplace_back();
    else if (ev == json::parse_event_t::object_end && !keys_at_depth.empty()) keys_at_depth.pop_back();
    else if (ev == json::parse_event_t::key && !keys_at_depth.empty() &&
             !keys_at_depth.back().insert(parsed.get<std::string>()).second && duplicate.empty())
      duplicate = parsed.get<std::string>();
    return true;
  };
  json doc = json::parse(ss.str(), on_event, /*allow_exceptions=*/false);
  if (!duplicate.empty()) {
    *why = path + " has the key \"" + duplicate + "\" twice in one object";
    return false;
  }
  if (doc.is_discarded() || !doc.is_object()) {
    *why = path + " is not a JSON object";
    return false;
  }
  if (!only_keys(doc, {"version", "plugins", "prefer"}, "the top level", why)) return false;
  if (!doc.contains("version") || !doc["version"].is_number_integer() || doc["version"] != 1) {
    *why = "\"version\" must be 1";
    return false;
  }
  if (!doc.contains("plugins") || !doc["plugins"].is_array()) {
    *why = "\"plugins\" must be an array";
    return false;
  }
  PluginConfig cfg;
  for (size_t i = 0; i < doc["plugins"].size(); ++i) {
    const json &p = doc["plugins"][i];
    const std::string where = "plugins[" + std::to_string(i) + "]";
    if (!p.is_object()) {
      *why = where + " is not an object";
      return false;
    }
    if (!only_keys(p, {"name", "path", "enabled", "kinds", "config"}, where, why)) return false;
    PluginEntry e;
    if (!p.contains("name") || !p["name"].is_string() || p["name"].get<std::string>().empty()) {
      *why = where + ".name must be a non-empty string";
      return false;
    }
    e.name = p["name"];
    if (!p.contains("path") || !p["path"].is_string()) {
      *why = where + ".path must be a string";
      return false;
    }
    e.path = p["path"];
    if (p.contains("enabled")) {
      if (!p["enabled"].is_boolean()) {
        *why = where + ".enabled must be true or false";
        return false;
      }
      e.enabled = p["enabled"];
    }
    if (!p.contains("kinds") || !p["kinds"].is_array() || p["kinds"].empty()) {
      *why = where + ".kinds is required: the kinds this plugin provides, e.g. [\"model_source\"]";
      return false;
    }
    for (const json &k : p["kinds"]) {
      const uint32_t id = k.is_string() ? kind_from_name(k.get<std::string>()) : 0;
      if (id == 0) {
        *why = where + ".kinds has an unknown kind " + k.dump();
        return false;
      }
      e.kinds.push_back(id);
    }
    if (p.contains("config")) {
      if (!p["config"].is_object()) {
        *why = where + ".config must be an object of strings";
        return false;
      }
      for (auto it = p["config"].begin(); it != p["config"].end(); ++it) {
        if (!it.value().is_string()) {
          *why = where + ".config." + it.key() + " must be a string";
          return false;
        }
        e.config[it.key()] = it.value().get<std::string>();
      }
    }
    for (const PluginEntry &other : cfg.plugins)
      if (other.name == e.name) {
        *why = where + ".name \"" + e.name + "\" is used twice; each entry needs its own name";
        return false;
      }
    cfg.plugins.push_back(std::move(e));
  }
  if (doc.contains("prefer")) {
    if (!doc["prefer"].is_object()) {
      *why = "\"prefer\" must be an object of kind -> provider name";
      return false;
    }
    for (auto it = doc["prefer"].begin(); it != doc["prefer"].end(); ++it) {
      const uint32_t id = kind_from_name(it.key());
      if (id == 0 || !it.value().is_string()) {
        *why = "prefer." + it.key() + ": unknown kind or a provider name that is not a string";
        return false;
      }
      cfg.prefer[id] = it.value().get<std::string>();
    }
  }
  *out = std::move(cfg);
  return true;
}

}  // namespace tnd::plugin_host
