#include "csrc/serve_auto/proc.h"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <sstream>

extern char **environ;

namespace tnd::serve_auto {

namespace {

bool executable(const std::string &p) {
  struct stat st {};
  return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode) && ::access(p.c_str(), X_OK) == 0;
}

// Pointer arrays for execve, built before fork (the child may only make
// async-signal-safe calls).
struct CArgs {
  explicit CArgs(const std::vector<std::string> &v) {
    for (const auto &s : v) ptrs.push_back(const_cast<char *>(s.c_str()));
    ptrs.push_back(nullptr);
  }
  std::vector<char *> ptrs;
};

}  // namespace

std::string which(const std::string &name) {
  if (name.empty()) return "";
  if (name.find('/') != std::string::npos) return executable(name) ? name : "";
  const char *path = std::getenv("PATH");
  std::stringstream ss(path ? path : "/usr/local/bin:/usr/bin:/bin");
  std::string dir;
  while (std::getline(ss, dir, ':')) {
    if (dir.empty()) continue;
    const std::string cand = dir + "/" + name;
    if (executable(cand)) return cand;
  }
  return "";
}

std::vector<std::string> merged_env(const std::map<std::string, std::string> &set) {
  std::vector<std::string> out;
  for (char **e = environ; e && *e; ++e) {
    const std::string kv = *e;
    const auto eq = kv.find('=');
    if (eq != std::string::npos && set.count(kv.substr(0, eq))) continue;
    out.push_back(kv);
  }
  for (const auto &[k, v] : set) out.push_back(k + "=" + v);
  return out;
}

pid_t spawn(const std::vector<std::string> &argv, const std::vector<std::string> &env, int out_fd) {
  if (argv.empty()) {
    errno = EINVAL;
    return -1;
  }
  const std::string path = which(argv[0]);
  if (path.empty()) {
    errno = ENOENT;
    return -1;
  }
  CArgs a(argv), e(env);
  const pid_t pid = ::fork();
  if (pid < 0) return -1;
  if (pid == 0) {
    ::setpgid(0, 0);
    if (out_fd >= 0) {
      ::dup2(out_fd, STDOUT_FILENO);
      ::dup2(out_fd, STDERR_FILENO);
    }
    ::signal(SIGINT, SIG_DFL);
    ::signal(SIGTERM, SIG_DFL);
    ::execve(path.c_str(), a.ptrs.data(), e.ptrs.data());
    ::_exit(127);
  }
  ::setpgid(pid, pid);  // also from the parent: no race with an early kill(-pid)
  return pid;
}

void exec_replace(const std::vector<std::string> &argv, const std::vector<std::string> &env) {
  if (argv.empty()) return;
  const std::string path = which(argv[0]);
  if (path.empty()) {
    errno = ENOENT;
    return;
  }
  CArgs a(argv), e(env);
  ::execve(path.c_str(), a.ptrs.data(), e.ptrs.data());
}

std::optional<std::string> run_capture(const std::vector<std::string> &argv,
                                       const std::string &stdin_text, int timeout_s) {
  const std::string path = argv.empty() ? "" : which(argv[0]);
  if (path.empty()) return std::nullopt;
  int in[2], out[2];
  if (::pipe(in) != 0) return std::nullopt;
  if (::pipe(out) != 0) {
    ::close(in[0]);
    ::close(in[1]);
    return std::nullopt;
  }
  CArgs a(argv);
  const pid_t pid = ::fork();
  if (pid < 0) {
    for (int fd : {in[0], in[1], out[0], out[1]}) ::close(fd);
    return std::nullopt;
  }
  if (pid == 0) {
    ::dup2(in[0], STDIN_FILENO);
    ::dup2(out[1], STDOUT_FILENO);
    const int devnull = ::open("/dev/null", O_WRONLY);
    if (devnull >= 0) ::dup2(devnull, STDERR_FILENO);
    for (int fd : {in[0], in[1], out[0], out[1]}) ::close(fd);
    ::execve(path.c_str(), a.ptrs.data(), environ);
    ::_exit(127);
  }
  ::close(in[0]);
  ::close(out[1]);
  // The input is a header line, far below the pipe buffer: one write cannot block.
  if (!stdin_text.empty()) {
    ssize_t n = ::write(in[1], stdin_text.data(), stdin_text.size());
    (void)n;
  }
  ::close(in[1]);

  std::string data;
  bool timed_out = false;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
  char buf[8192];
  while (true) {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                          deadline - std::chrono::steady_clock::now())
                          .count();
    if (left <= 0) {
      timed_out = true;
      break;
    }
    pollfd p{out[0], POLLIN, 0};
    const int r = ::poll(&p, 1, static_cast<int>(left));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) {
      timed_out = (r == 0);
      break;
    }
    const ssize_t n = ::read(out[0], buf, sizeof(buf));
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    data.append(buf, static_cast<size_t>(n));
  }
  ::close(out[0]);
  if (timed_out) ::kill(pid, SIGKILL);
  int status = 0;
  while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
  }
  if (timed_out || !WIFEXITED(status) || WEXITSTATUS(status) != 0) return std::nullopt;
  return data;
}

}  // namespace tnd::serve_auto
