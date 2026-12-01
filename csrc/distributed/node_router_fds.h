#pragma once
// Open-file limits for the processes that hold sockets: tnd-node-router, tnd-serve (its children
// inherit the limit) and the C++ HTTP server inside each tnd.serve copy. Header-only, so each of
// those three targets uses it without a new link dependency.
//
// Why: an in-flight request through the router holds two sockets, the client's and the one to
// the copy. At a soft limit of 1,024, 512 sessions need ~1,024 descriptors, and socket() starts
// failing with EMFILE. cpp-httplib reports that as Error::Connection, the same error a dead copy
// gives, and the router marked live copies DOWN (autobench run 20261122021257, 4x B300, c512:
// 4,451 DOWN/UP events, 88 % of requests answered 502, 7.26M TPM against 11.69M at c256).

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <string>

#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <sys/syslimits.h> // OPEN_MAX: macOS refuses a soft limit above it
#endif

namespace tnd {
namespace distributed {

// tnd-node-router's worker pool when --http-threads is not given (NodeRouterConfig::http_threads).
// Each stream holds one worker, so this bounds the requests the router runs at once.
constexpr int kNodeRouterHttpThreads = 2048;

struct OpenFiles {
  uint64_t before = 0; // soft limit at start
  uint64_t soft = 0;   // soft limit now
  uint64_t hard = 0;   // hard limit (UINT64_MAX: unlimited)
  std::string error;   // why the raise failed, empty on success
};

// Raises RLIMIT_NOFILE's soft limit to the hard limit. Never lowers it, never touches the hard
// limit (raising it needs privilege). Returns what the process now has.
inline OpenFiles raise_open_files_to_hard() {
  OpenFiles out;
  struct rlimit rl {};
  if (::getrlimit(RLIMIT_NOFILE, &rl) != 0) {
    out.error = std::string("getrlimit: ") + std::strerror(errno);
    return out;
  }
  const auto as_u64 = [](rlim_t v) {
    return v == RLIM_INFINITY ? UINT64_MAX : static_cast<uint64_t>(v);
  };
  out.before = as_u64(rl.rlim_cur);
  out.hard = as_u64(rl.rlim_max);
  rlim_t target = rl.rlim_max;
#if defined(__APPLE__)
  if (target == RLIM_INFINITY || target > static_cast<rlim_t>(OPEN_MAX))
    target = static_cast<rlim_t>(OPEN_MAX);
#endif
  if (rl.rlim_cur != RLIM_INFINITY && (rl.rlim_cur < target || target == RLIM_INFINITY)) {
    struct rlimit want = rl;
    want.rlim_cur = target;
    if (::setrlimit(RLIMIT_NOFILE, &want) != 0)
      out.error = std::string("setrlimit: ") + std::strerror(errno);
  }
  if (::getrlimit(RLIMIT_NOFILE, &rl) == 0)
    out.soft = as_u64(rl.rlim_cur);
  return out;
}

// The `auto-config: open files` line, and a warning when the hard limit is below what
// `requests` in-flight requests need. Each request holds `sockets_per_request` descriptors
// (router: 2, a copy's HTTP server: 1); `headroom` covers the rest of the process's descriptors
// (listen socket, stdio, probe sockets). `*warning` is empty when the limit is enough.
inline std::string open_files_line(const OpenFiles &f, int64_t requests, int sockets_per_request,
                                   int64_t headroom, std::string *warning) {
  const auto num = [](uint64_t v) {
    return v == UINT64_MAX ? std::string("unlimited") : std::to_string(v);
  };
  const int64_t need = requests * sockets_per_request + headroom;
  const char *what = sockets_per_request >= 2
                         ? "each in-flight request holds a client and an upstream socket"
                         : "each in-flight request holds one client socket";
  std::string line = "auto-config: open files = " + num(f.soft) + " (hard " + num(f.hard) +
                     ") -- " + what + "; " + std::to_string(requests) + " sessions need ~" +
                     std::to_string(need);
  if (f.before != f.soft)
    line += " (raised from " + num(f.before) + ")";
  if (!f.error.empty())
    line += " (" + f.error + ")";
  if (warning) {
    warning->clear();
    if (f.soft != UINT64_MAX && f.soft < static_cast<uint64_t>(need))
      *warning = "WARNING: open files " + num(f.soft) + " (hard " + num(f.hard) + ") is below the " +
                 std::to_string(need) + " that " + std::to_string(requests) +
                 " in-flight requests need; past ~" +
                 std::to_string((static_cast<int64_t>(f.soft) - headroom) /
                                (sockets_per_request > 0 ? sockets_per_request : 1)) +
                 " concurrent requests socket() fails with EMFILE. Raise the hard limit "
                 "(systemd LimitNOFILE=, docker --ulimit nofile=, ulimit -Hn)";
  }
  return line;
}

// An errno that says this process, not the peer, ran out of something to open a socket with.
inline bool local_socket_errno(int e) {
  return e == EMFILE || e == ENFILE || e == ENOBUFS || e == ENOMEM;
}

// True when this process cannot open a socket right now (descriptor table or kernel buffers
// exhausted). One socket() and close(): a few microseconds. `*err` gets the errno.
inline bool local_socket_exhausted(int *err = nullptr) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd >= 0) {
    ::close(fd);
    return false;
  }
  const int e = errno;
  if (err)
    *err = e;
  return local_socket_errno(e);
}

} // namespace distributed
} // namespace tnd
