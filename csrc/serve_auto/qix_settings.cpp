#include "csrc/serve_auto/qix_settings.h"

#include <pwd.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>

namespace tnd::serve_auto {

const std::vector<std::pair<std::string, std::string>> kQixCacheEnv = {
    {"TND_STARTUP_CACHE_DIR", "startup"},       // python/tnd/startup_cache.py
    {"FLASHINFER_WORKSPACE_BASE", "flashinfer"},  // FlashInfer, CuTe-DSL and autotune caches
    {"TRITON_CACHE_DIR", "triton"},             // Triton's compiled kernels
    {"TORCHINDUCTOR_CACHE_DIR", "inductor"},    // torch.compile (Inductor)
    {"TND_CUDA_HOME_CACHE", "cuda-home"},       // scripts/deb/tnd-cuda-env
};

std::optional<std::vector<std::string>> shell_split(const std::string &s, std::string *error) {
  std::vector<std::string> out;
  std::string cur;
  bool in_word = false;
  for (size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
      if (in_word) out.push_back(cur);
      cur.clear();
      in_word = false;
      continue;
    }
    in_word = true;
    if (c == '\\') {
      if (i + 1 >= s.size()) {
        if (error) *error = "a backslash ends the text (no escaped character)";
        return std::nullopt;
      }
      cur += s[++i];
    } else if (c == '\'') {
      const size_t end = s.find('\'', i + 1);
      if (end == std::string::npos) {
        if (error) *error = "a single quote is not closed";
        return std::nullopt;
      }
      cur += s.substr(i + 1, end - i - 1);
      i = end;
    } else if (c == '"') {
      size_t j = i + 1;
      for (; j < s.size() && s[j] != '"'; ++j) {
        if (s[j] == '\\' && j + 1 < s.size() && (s[j + 1] == '"' || s[j + 1] == '\\')) ++j;
        cur += s[j];
      }
      if (j >= s.size()) {
        if (error) *error = "a double quote is not closed";
        return std::nullopt;
      }
      i = j;
    } else {
      cur += c;
    }
  }
  if (in_word) out.push_back(cur);
  return out;
}

namespace {

std::string env_str(const std::function<const char *(const char *)> &getenv_fn, const char *name) {
  const char *v = getenv_fn(name);
  return (v && *v) ? std::string(v) : std::string();
}

// The value of the last `--flag V` / `--flag=V` in `argv`, or nullopt.
std::optional<std::string> last_value(const std::vector<std::string> &argv, const std::string &flag) {
  std::optional<std::string> out;
  for (size_t i = 0; i < argv.size(); ++i) {
    if (argv[i] == flag && i + 1 < argv.size()) out = argv[i + 1];
    else if (argv[i].rfind(flag + "=", 0) == 0) out = argv[i].substr(flag.size() + 1);
  }
  return out;
}

// `argv` without any `--flag V` / `--flag=V`.
std::vector<std::string> without(const std::vector<std::string> &argv, const std::string &flag) {
  std::vector<std::string> out;
  for (size_t i = 0; i < argv.size(); ++i) {
    if (argv[i] == flag) {
      ++i;
      continue;
    }
    if (argv[i].rfind(flag + "=", 0) == 0) continue;
    out.push_back(argv[i]);
  }
  return out;
}

// Digits only, as in the Python resolver: strtol alone would take " 80" and "+80".
bool valid_port(const std::string &s) {
  if (s.empty() || !std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c); })) return false;
  char *end = nullptr;
  errno = 0;
  const long v = std::strtol(s.c_str(), &end, 10);
  return !s.empty() && *end == '\0' && errno == 0 && v >= 1 && v <= 65535;
}

std::string join(const std::vector<std::string> &v) {
  std::string out;
  for (const auto &s : v) out += (out.empty() ? "" : " ") + s;
  return out;
}

}  // namespace

std::string default_qix_cache_dir(const std::function<const char *(const char *)> &getenv_fn) {
  if (const std::string xdg = env_str(getenv_fn, "XDG_CACHE_HOME"); !xdg.empty()) return xdg + "/qix";
  std::string home = env_str(getenv_fn, "HOME");
  if (home.empty()) {
    const struct passwd *pw = ::getpwuid(::getuid());
    home = (pw && pw->pw_dir) ? pw->pw_dir : "/root";
  }
  return home + "/.cache/qix";
}

QixSettings resolve_qix_settings(const std::vector<std::string> &argv,
                                 const std::function<const char *(const char *)> &getenv_fn) {
  QixSettings r;
  std::vector<std::string> extra;
  if (const std::string raw = env_str(getenv_fn, "QIX_ARGS"); !raw.empty()) {
    std::string why;
    const auto split = shell_split(raw, &why);
    if (!split) {
      r.error = "QIX_ARGS cannot be split: " + why;
      return r;
    }
    extra = *split;
  }
  // QIX_ARGS first, then the command line: argparse keeps the last occurrence, so the command line wins.
  std::vector<std::string> combined = extra;
  combined.insert(combined.end(), argv.begin(), argv.end());

  std::vector<std::string> from_vars;
  struct Spec {
    const char *name, *flag, *var, *fallback;
  };
  for (const Spec &s : {Spec{"model", "--model", "QIX_MODEL", ""}, Spec{"host", "--host", "QIX_HOST", "127.0.0.1"},
                        Spec{"port", "--port", "QIX_PORT", "8000"}}) {
    QixSetting row{s.name, "", ""};
    if (const auto v = last_value(argv, s.flag)) {
      row = {s.name, *v, "flag"};
    } else if (const auto w = last_value(extra, s.flag)) {
      row = {s.name, *w, "env QIX_ARGS"};
    } else if (const std::string e = env_str(getenv_fn, s.var); !e.empty()) {
      if (std::string(s.flag) == "--port" && !valid_port(e)) {
        r.error = std::string(s.var) + " must be a port number from 1 to 65535 (got '" + e + "')";
        return r;
      }
      row = {s.name, e, std::string("env ") + s.var};
      from_vars.push_back(s.flag);
      from_vars.push_back(e);
    } else {
      row = {s.name, s.fallback, "default"};
    }
    r.table.push_back(row);
  }

  QixSetting cache{"cache-dir", default_qix_cache_dir(getenv_fn), "default"};
  if (const auto v = last_value(argv, "--cache-dir")) cache = {"cache-dir", *v, "flag"};
  else if (const auto w = last_value(extra, "--cache-dir")) cache = {"cache-dir", *w, "env QIX_ARGS"};
  else if (const std::string e = env_str(getenv_fn, "QIX_CACHE_DIR"); !e.empty())
    cache = {"cache-dir", e, "env QIX_CACHE_DIR"};
  r.table.push_back(cache);
  r.cache_dir = cache.value;
  for (const auto &[var, sub] : kQixCacheEnv)
    if (env_str(getenv_fn, var.c_str()).empty()) r.env[var] = r.cache_dir + "/" + sub;
  // Every process started gets the resolved directory, so a rank that resolves again agrees.
  r.env["QIX_CACHE_DIR"] = r.cache_dir;

  r.table.push_back(extra.empty() ? QixSetting{"extra args", "", "default"}
                                  : QixSetting{"extra args", join(extra), "env QIX_ARGS"});

  r.argv = from_vars;
  const auto rest = without(combined, "--cache-dir");
  r.argv.insert(r.argv.end(), rest.begin(), rest.end());
  return r;
}

std::vector<std::string> qix_settings_lines(const QixSettings &s,
                                            const std::function<const char *(const char *)> &getenv_fn) {
  std::vector<std::string> out;
  for (const auto &row : s.table) {
    const std::string value = row.value.empty() ? "none" : row.value;
    out.push_back("settings: " + row.name + " = " + value + " (" + row.source + ")");
  }
  for (const auto &[var, value] : s.env)
    if (var != "QIX_CACHE_DIR") out.push_back("settings: " + var + " = " + value + " (from cache-dir)");
  out.push_back(std::string("settings: HF_TOKEN ") +
                (env_str(getenv_fn, "HF_TOKEN").empty() ? "not set" : "set (value not printed)") +
                "; passed through unchanged");
  const std::string hf_home = env_str(getenv_fn, "HF_HOME");
  out.push_back("settings: HF_HOME = " + (hf_home.empty() ? std::string("not set (~/.cache/huggingface)") : hf_home) +
                "; passed through unchanged");
  return out;
}

}  // namespace tnd::serve_auto
