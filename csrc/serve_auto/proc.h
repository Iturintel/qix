#pragma once

// Process helpers for `tnd-serve`: PATH lookup, spawning with a modified
// environment, and running a short command to capture its output.

#include <map>
#include <optional>
#include <string>
#include <vector>

#include <sys/types.h>

namespace tnd::serve_auto {

// Absolute path of `name` on $PATH (or `name` itself when it contains '/' and
// is executable), else "".
std::string which(const std::string &name);

// The environment of this process with `set` applied, as "K=V" strings.
std::vector<std::string> merged_env(const std::map<std::string, std::string> &set);

// fork + exec `argv` in its own process group with `env`. The child's stdout
// and stderr go to `out_fd` (-1: inherit). Returns the pid, or -1 with errno.
pid_t spawn(const std::vector<std::string> &argv, const std::vector<std::string> &env, int out_fd);

// Replace this process with `argv` under `env`. Returns only on failure.
void exec_replace(const std::vector<std::string> &argv, const std::vector<std::string> &env);

// Run `argv`, write `stdin_text` to it, and return its stdout when it exits 0
// within `timeout_s`. nullopt on a start failure, a non-zero exit or a timeout.
std::optional<std::string> run_capture(const std::vector<std::string> &argv,
                                       const std::string &stdin_text, int timeout_s);

}  // namespace tnd::serve_auto
