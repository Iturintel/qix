// rank_id_rendezvous.cpp -- see rank_id_rendezvous.h.
#include "csrc/distributed/rank_id_rendezvous.h"

#include "csrc/distributed/rank_bind.h"

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <thread>

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

namespace tnd::distributed {

namespace {

using clk = std::chrono::steady_clock;

std::string head(const RankIdRendezvous &r, int32_t rank) {
  return std::string(r.tag) + " bootstrap rank " + std::to_string(rank) + ": ";
}

[[noreturn]] void throw_errno(const RankIdRendezvous &r, const std::string &what,
                              int32_t rank) {
  const int e = errno;
  throw std::runtime_error(head(r, rank) + what + " failed: " + std::strerror(e));
}

std::string seconds(std::chrono::milliseconds ms) {
  return std::to_string(ms.count() / 1000) + "s";
}

// A stalled peer must not hang rank 0 mid-handshake: the socket's send and
// receive deadlines are what is left of the rendezvous budget.
void set_sock_timeout(int fd, int64_t ms) {
  timeval tv{};
  tv.tv_sec = static_cast<time_t>(ms / 1000);
  tv.tv_usec = static_cast<suseconds_t>((ms % 1000) * 1000);
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

// Full-buffer IO on blocking sockets. Returns bytes moved; short of `n` means
// the peer closed early or the socket deadline passed.
size_t read_full(int fd, void *buf, size_t n) {
  size_t got = 0;
  while (got < n) {
    const ssize_t k = ::recv(fd, static_cast<char *>(buf) + got, n - got, 0);
    if (k == 0) break;
    if (k < 0) {
      if (errno == EINTR) continue;
      return 0;
    }
    got += static_cast<size_t>(k);
  }
  return got;
}

size_t write_full(int fd, const void *buf, size_t n) {
  size_t put = 0;
  while (put < n) {
    const ssize_t k =
        ::send(fd, static_cast<const char *>(buf) + put, n - put, MSG_NOSIGNAL);
    if (k < 0) {
      if (errno == EINTR) continue;
      return 0;
    }
    put += static_cast<size_t>(k);
  }
  return put;
}

}  // namespace

void serve_rank_id(const RankIdRendezvous &r, const void *id, size_t id_bytes,
                   int32_t world, int32_t rank, const std::string &addr,
                   int32_t port) {
  // One provider lookup for this rendezvous. With no provider a peer pays two
  // not-taken branches (accepted, close_fd).
  ChannelHook hook(r.channel, rank);
  const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (lfd < 0) throw_errno(r, "socket", rank);
  int one = 1;
  ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  // The address the peers dial, not every interface (rank_bind.h).
  std::string bound;
  if (bind_rank_listener(lfd, addr, port, r.listener_name, &bound) < 0) {
    const int e = errno;
    ::close(lfd);
    errno = e;
    throw_errno(r, "bind " + bound + ":" + std::to_string(port), rank);
  }
  if (::listen(lfd, world - 1) < 0) {
    const int e = errno;
    ::close(lfd);
    errno = e;
    throw_errno(r, "listen", rank);
  }
  const auto deadline = clk::now() + r.budget;
  int32_t refused = 0;
  const auto timed_out = [&](int32_t i) {
    ::close(lfd);
    std::string msg = std::string(r.tag) +
                      " bootstrap rank 0: timed out waiting for peer " +
                      std::to_string(i) + "/" + std::to_string(world - 1) +
                      " to connect within " + seconds(r.budget);
    if (refused > 0) {
      msg += "; the channel_security provider refused " +
             std::to_string(refused) +
             " connection(s) (fail closed; its reasons are in the lines above)";
    }
    throw std::runtime_error(msg);
  };
  for (int32_t i = 1; i < world;) {
    const int64_t left_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - clk::now())
            .count();
    if (left_ms <= 0) timed_out(i);
    pollfd pfd{lfd, POLLIN, 0};
    const int pr = ::poll(&pfd, 1, static_cast<int>(left_ms));
    if (pr < 0) {
      if (errno == EINTR) continue;
      const int e = errno;
      ::close(lfd);
      errno = e;
      throw_errno(r, "poll", rank);
    }
    if (pr == 0) timed_out(i);
    int cfd = ::accept(lfd, nullptr, nullptr);
    if (cfd < 0) {
      if (errno == EINTR) continue;
      const int e = errno;
      ::close(lfd);
      errno = e;
      throw_errno(r, "accept", rank);
    }
    set_sock_timeout(cfd, left_ms);
    // Before the first byte. A refused peer is dropped and does not count:
    // rank 0 waits, inside the same budget, for the peers it still needs.
    if (!hook.accepted(&cfd)) {
      ++refused;
      continue;
    }
    int32_t peer = -1;
    if (read_full(cfd, &peer, sizeof(peer)) != sizeof(peer) || peer <= 0 ||
        peer >= world) {
      hook.close_fd(cfd);
      ::close(lfd);
      throw std::runtime_error(
          std::string(r.tag) +
          " bootstrap rank 0: bad peer handshake (peer rank unreadable or out "
          "of range)");
    }
    if (write_full(cfd, id, id_bytes) != id_bytes) {
      const int e = errno;
      hook.close_fd(cfd);
      ::close(lfd);
      errno = e;
      throw_errno(r, "send ncclUniqueId", rank);
    }
    hook.close_fd(cfd);
    ++i;
  }
  ::close(lfd);
}

void fetch_rank_id(const RankIdRendezvous &r, void *id, size_t id_bytes,
                   const std::string &host, int32_t port, int32_t rank) {
  const auto deadline = clk::now() + r.budget;
  const std::string port_str = std::to_string(port);
  ChannelHook hook(r.channel, rank);
  for (;;) {
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo *res = nullptr;
    if (::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) == 0) {
      int fd = -1;
      for (addrinfo *ai = res; ai != nullptr && fd < 0; ai = ai->ai_next) {
        fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        if (::connect(fd, ai->ai_addr, ai->ai_addrlen) < 0) {
          ::close(fd);
          fd = -1;
        }
      }
      ::freeaddrinfo(res);
      if (fd >= 0) {
        // Before the first byte. A refusal is a verdict, so the rank's
        // start-up fails here instead of retrying.
        if (!hook.connected(&fd, 0)) {
          throw std::runtime_error(
              head(r, rank) +
              "the channel_security provider refused the connection to the "
              "rank-0 rendezvous at " + host + ":" + port_str +
              " (fail closed, no retry; the provider's reason is in the line "
              "above)");
        }
        if (write_full(fd, &rank, sizeof(rank)) != sizeof(rank) ||
            read_full(fd, id, id_bytes) != id_bytes) {
          hook.close_fd(fd);
          throw std::runtime_error(
              std::string(r.tag) +
              " bootstrap: truncated ncclUniqueId exchange with rank 0");
        }
        hook.close_fd(fd);
        return;
      }
    }
    if (clk::now() > deadline) {
      throw std::runtime_error(
          head(r, rank) + "could not reach rank-0 rendezvous at " + host + ":" +
          port_str + " within " + seconds(r.budget) + " (check " + r.port_hint +
          " and that all ranks launched)");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
}

}  // namespace tnd::distributed
