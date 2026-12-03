#pragma once

// The QIX_ settings: one set of environment variables that `tnd-serve` / `qix-serve`,
// `python -m tnd.serve` and `tnd-serve-launch` read (docs/user/configuration.md). `tnd-serve` resolves them
// first, before the plan, so the dry run, the one-process exec and every rank of a group see the
// same result. `python -m tnd.serve` run without `tnd-serve` resolves them the same way
// (python/tnd/qix_settings.py); the two are tested against the same cases.
//
//   QIX_MODEL      --model, when no flag gives it
//   QIX_HOST       --host, when no flag gives it (default 127.0.0.1: loopback only)
//   QIX_PORT       --port, when no flag gives it (default 8000)
//   QIX_CACHE_DIR  --cache-dir, when no flag gives it (default ${XDG_CACHE_HOME:-~/.cache}/qix): the
//                  parent of the startup/, flashinfer/, triton/, inductor/ and cuda-home/ caches (each
//                  only when its own variable is unset). Every process started gets QIX_CACHE_DIR
//                  set to the resolved directory.
//   QIX_ARGS       more flags, split like a POSIX shell (shlex), never by a shell expansion, placed BEFORE the command line so a flag
//                  on the command line wins (the last occurrence wins, as in argparse)
//
// A flag always wins over the environment. QIX_ARGS counts as the environment, so
// `QIX_ARGS="--port 9000"` and `QIX_PORT=9001` give 9000 (a flag beats the dedicated variable
// only when it comes from the command line or QIX_ARGS; the dedicated variable applies when
// neither names the flag). HF_TOKEN and HF_HOME are not read here; every process inherits them.

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace tnd::serve_auto {

// Split `s` the way a POSIX shell splits words (and Python's shlex.split): whitespace separates;
// '...' is literal; "..." keeps everything but \" and \\, which lose the backslash; a backslash
// outside quotes keeps the next character. No expansion, no comments. Returns nullopt and sets
// `error` on an unclosed quote or a trailing backslash.
std::optional<std::vector<std::string>> shell_split(const std::string &s, std::string *error);

struct QixSetting {
  std::string name;    // model | host | port | cache-dir | extra args
  std::string value;   // "" when unset
  std::string source;  // flag | env QIX_ARGS | env QIX_<NAME> | default
};

struct QixSettings {
  // The tnd.serve argv to use: the flags the dedicated variables supply, then QIX_ARGS, then the
  // command line, with every --cache-dir removed (tnd.serve has no such flag).
  std::vector<std::string> argv;
  std::vector<QixSetting> table;  // model, host, port, cache-dir, extra args, in that order
  std::string cache_dir;          // resolved; never empty (the default is default_qix_cache_dir())
  // The variables to set on every process started: QIX_CACHE_DIR (always, the resolved value) and
  // the cache variables the environment leaves unset.
  std::map<std::string, std::string> env;
  std::string error;  // non-empty: refuse the launch (exit 2)
};

// ${XDG_CACHE_HOME:-$HOME/.cache}/qix (the passwd home when HOME is unset).
std::string default_qix_cache_dir(const std::function<const char *(const char *)> &getenv_fn);

// The variables QIX_CACHE_DIR / --cache-dir fills, and the subdirectory each gets.
extern const std::vector<std::pair<std::string, std::string>> kQixCacheEnv;

QixSettings resolve_qix_settings(const std::vector<std::string> &argv,
                                 const std::function<const char *(const char *)> &getenv_fn);

// The start-up log lines: one per setting, then HF_TOKEN (never its value) and HF_HOME.
std::vector<std::string> qix_settings_lines(const QixSettings &s,
                                            const std::function<const char *(const char *)> &getenv_fn);

}  // namespace tnd::serve_auto
