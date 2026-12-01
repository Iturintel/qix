// host_internal.h -- types shared by the plugin host's translation units.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "tnd/plugin/plugin.h"

namespace tnd::plugin_host {

// ---- builtins.cpp ---------------------------------------------------------
struct KindInfo {
  uint32_t kind;
  const char *name;        // config spelling: "model_source"
  uint32_t version;        // TND_KIND_<X>_VERSION
  uint32_t table_size;     // sizeof the v1.0 (or v0) call table
  bool exclusive;          // at most one provider may be selected
  const char *builtin;     // "builtin.model_source"
  const char *builtin_what;  // where the builtin lives today
  bool wired;              // the engine calls a provider of this kind
};
// Index kind-1 for kinds 1..16.
const KindInfo &kind_info(uint32_t kind);
// 0 when `name` is not a kind.
uint32_t kind_from_name(const std::string &name);
constexpr uint32_t kFirstKind = TND_KIND_TUNING;
constexpr uint32_t kLastKind = TND_KIND_KV_TIER;
bool role_hosts(uint32_t role, uint32_t kind);

// ---- config.cpp -----------------------------------------------------------
struct PluginEntry {
  std::string name;
  std::string path;
  bool enabled = true;
  std::vector<uint32_t> kinds;                  // declared, required, non-empty
  std::map<std::string, std::string> config;    // returned by host_api.config_get
};
struct PluginConfig {
  std::vector<PluginEntry> plugins;
  std::map<uint32_t, std::string> prefer;       // kind -> provider name
};
// Parse the file at `path`. False with `why` set on any error: unreadable file,
// invalid JSON, an unknown key, a missing or empty `kinds`, an unknown kind.
bool read_config(const std::string &path, PluginConfig *out, std::string *why);

// ---- hygiene.cpp ----------------------------------------------------------
// Loading hygiene (D39 line 44; plugin-seams §3.13 options A+B). Not a security
// mechanism: it refuses paths an accident or a shared directory could change.
// Empty string: the path may be loaded, and *resolved holds the real path (every
// symlink resolved) the loader must open. Otherwise the reason it may not.
std::string hygiene_check(const std::string &path, std::string *resolved);
// The owner and mode half of hygiene_check, for a file the host reads rather than
// maps: the plugin config file. It resolves every symlink of `path`
// (a relative path resolves against the working directory), then requires the
// real file and each real parent directory to be owned by root or by the server's
// user, with no group or world write. Empty string: *resolved holds the real path
// the caller must open. Otherwise the reason.
std::string real_path_check(const std::string &path, std::string *resolved);
// real_path_check with the server's user passed in. real_path_check calls it with
// geteuid(); nothing else in the host calls it. It exists so a test that does not
// run as root can reach the owner rule: a file cannot be given to another user
// without root, but the test can name a server uid that is not the file's owner
// (tests/test_plugin_host.cpp, TheOwnerRuleRefusesAFileOfAnotherUser).
std::string real_path_check_for_uid(const std::string &path, uint32_t server_uid,
                                    std::string *resolved);
// The root a MODEL_SOURCE provider returned. Empty string: `root`
// exists and is a directory, and *canonical holds its real path (every symlink
// and every "." and ".." resolved). Otherwise the reason. It checks no owner and
// no mode: the provider owns the root's contents.
std::string model_root_check(const std::string &root, std::string *canonical);

}  // namespace tnd::plugin_host
