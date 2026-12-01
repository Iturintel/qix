#pragma once

// Find and read a checkpoint's config.json for `tnd-serve`, without Python.
//
// Order: a local directory's config.json; the Hugging Face hub cache
// ($HF_HUB_CACHE, else $HF_HOME/hub, else ~/.cache/huggingface/hub) at the
// requested revision; else one HTTPS GET of <endpoint>/<repo>/resolve/<rev>/
// config.json through `curl` (skipped under HF_HUB_OFFLINE=1). The token, when
// one is set, goes to curl on stdin, never on its command line.

#include <optional>
#include <string>

#include <nlohmann/json.hpp>

namespace tnd::serve_auto {

struct ConfigRead {
  std::optional<nlohmann::json> config;
  std::string source;  // where it came from, or why it could not be read
};

// `model`: a local directory or an HF repo id. `revision`: "" means main.
ConfigRead read_model_config(const std::string &model, const std::string &revision);

// The hub cache path of `repo`'s config.json at `revision`, or "" when it is
// not cached. Exposed for tests.
std::string cached_config_path(const std::string &hub_dir, const std::string &repo,
                               const std::string &revision);

// The hub cache directory the environment names.
std::string hub_cache_dir();

}  // namespace tnd::serve_auto
