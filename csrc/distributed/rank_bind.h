// rank_bind.h -- the address a rank-0 listener binds.
//
// Rank 0 serves four TCP listeners to its peers: the TP batch channel
// (MASTER_PORT+4), the TP NCCL bootstrap (+3), the EP convoy (+2) and the EP
// NCCL bootstrap (+1). The peers dial MASTER_ADDR. Every one of them bound
// INADDR_ANY, so a single-node run with MASTER_ADDR=127.0.0.1 still listened
// on every interface of the host.
//
// `bind_rank_listener` binds the address the peers dial instead:
//   - MASTER_ADDR empty or unset -> 127.0.0.1, the default every caller uses.
//   - MASTER_ADDR "0.0.0.0"      -> every interface, as before. The operator
//                                   asked for it by name.
//   - a numeric IPv4              -> that address.
//   - a host name                 -> the address `rank_pick_ipv4` picks from
//                                   the name's IPv4 addresses (below).
//
// BIND AND DIAL USE ONE RULE (third review of PR #1030, 2026-11-27). A host
// name can have more than one IPv4 address: two /etc/hosts lines, or two DNS
// A records whose order differs per host. `rank_pick_ipv4` picks one address
// from the set, and the pick does not depend on the resolver's order:
//   - a loopback name (localhost, 127.x) -> the first address;
//   - any other name -> the numerically lowest non-loopback address.
// Rank 0 binds the pick. The two dialers that connect to one address, the
// convoy (`ConvoyCoordinator::resolve_endpoint_`) and the TP batch channel
// (`TpBatchChannel::resolve_endpoint_`), dial the pick through
// `rank_dial_ipv4`. The two NCCL bootstraps try every address in turn
// (rank_id_rendezvous.cpp fetch_rank_id), so they reach the bound one. Both picks run
// once per process, at start-up. When the name has more than one
// non-loopback address, rank 0 prints the one it bound.
//
// One case keeps the old INADDR_ANY bind, and prints why:
//   - EADDRNOTAVAIL: MASTER_ADDR is not an address of this host (a cloud
//     public IP that NAT maps onto a private interface). Peers reach rank 0
//     through the NAT, so only the INADDR_ANY bind works.
//
// Two cases changed on 2026-11-26 (a review rule: "a MASTER_ADDR that does
// not resolve stops startup; only EADDRNOTAVAIL falls back"):
//   - a name that does not resolve fails the bind with errno EDESTADDRREQ and
//     a line that names MASTER_ADDR. Every caller throws on a failed bind, so
//     start-up stops. It used to listen on every interface.
//   - a name that is not a loopback name but resolves to a loopback address on
//     rank 0 (Debian maps the host name to 127.0.1.1 in /etc/hosts). The lowest
//     non-loopback IPv4 address of the name is bound when it has one. When
//     every address is loopback the bind fails like the unresolved case
//     (errno EDESTADDRREQ) and the line names the three settings that work.
//     It used to listen on every interface (develop), then on that loopback
//     address with a warning (first fix of 2026-11-26). The loopback bind let
//     a multi-host group start and time out 180 s later: peers on another
//     host resolve the name to the real address and get connection refused.
//     Rank 0 cannot tell whether its peers are on this host, so it stops.
//
// This is a default, not a security mechanism: security in the open engine is
// hooks only.
// Header-only, POSIX: tests/test_distributed_rank_bind.cpp.

#ifndef TND_DISTRIBUTED_RANK_BIND_H
#define TND_DISTRIBUTED_RANK_BIND_H

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace tnd::distributed {

// True when `name` names the loopback interface by itself, before resolution.
inline bool rank_addr_names_loopback(const std::string &name) {
  return name.empty() || name == "localhost" || name.rfind("127.", 0) == 0;
}

// What `rank_bind_ipv4` decided for one MASTER_ADDR.
enum class RankBindTarget {
  kAddress,     // *out holds the address to bind
  kAny,         // the operator wrote 0.0.0.0: bind every interface
  kUnresolved,  // no IPv4 address a peer can dial: start-up must stop
};

// A resolver: append the IPv4 addresses of `name` to `*out` in the resolver's
// order and return 0, or return a getaddrinfo error code. The default asks
// getaddrinfo. A test passes its own, so the host-name branch runs without a
// hosts-file entry.
using RankResolver = int (*)(const char *name, std::vector<in_addr> *out);

inline int rank_resolve_getaddrinfo(const char *name, std::vector<in_addr> *out) {
  addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo *res = nullptr;
  const int gai = ::getaddrinfo(name, nullptr, &hints, &res);
  if (gai != 0)
    return gai;
  for (const addrinfo *p = res; p != nullptr; p = p->ai_next)
    if (p->ai_family == AF_INET && p->ai_addr != nullptr)
      out->push_back(reinterpret_cast<const sockaddr_in *>(p->ai_addr)->sin_addr);
  if (res != nullptr)
    ::freeaddrinfo(res);
  return 0;
}

inline bool rank_addr_is_loopback(const in_addr &a) {
  return (ntohl(a.s_addr) >> 24) == 127;
}

// Pick one address of `name` from `addrs`, the same on every host that
// resolves the same set in any order. A loopback name takes the first address.
// Any other name takes the numerically lowest non-loopback address, and
// `*candidates` (optional) receives how many distinct non-loopback addresses
// the name has. Returns false when a non-loopback name has no non-loopback
// address (or `addrs` is empty); `*out` is then unchanged.
inline bool rank_pick_ipv4(const std::string &name, const std::vector<in_addr> &addrs,
                           in_addr *out, int *candidates = nullptr) {
  if (candidates != nullptr)
    *candidates = 0;
  if (addrs.empty())
    return false;
  if (rank_addr_names_loopback(name)) {
    *out = addrs.front();
    return true;
  }
  bool found = false;
  uint32_t lowest = 0;
  std::vector<uint32_t> seen;
  for (const in_addr &a : addrs) {
    if (rank_addr_is_loopback(a))
      continue;
    const uint32_t h = ntohl(a.s_addr);
    bool dup = false;
    for (uint32_t s : seen)
      dup = dup || s == h;
    if (!dup)
      seen.push_back(h);
    if (!found || h < lowest)
      lowest = h;
    found = true;
  }
  if (!found)
    return false;
  out->s_addr = htonl(lowest);
  if (candidates != nullptr)
    *candidates = static_cast<int>(seen.size());
  return true;
}

// The address a peer dials for `name`, from a getaddrinfo result list: the
// pick rank 0 binds (rank_pick_ipv4). When the name has no pick on this host
// (a non-loopback name that resolves only to loopback here), it is the first
// address, as before. Returns false when the list holds no AF_INET address.
// Runs once per process, when the dialer resolves its endpoint.
inline bool rank_dial_ipv4(const std::string &name, const addrinfo *res, sockaddr_in *out) {
  std::vector<in_addr> addrs;
  const sockaddr_in *first = nullptr;
  for (const addrinfo *p = res; p != nullptr; p = p->ai_next) {
    if (p->ai_family != AF_INET || p->ai_addr == nullptr)
      continue;
    const sockaddr_in *sin = reinterpret_cast<const sockaddr_in *>(p->ai_addr);
    if (first == nullptr)
      first = sin;
    addrs.push_back(sin->sin_addr);
  }
  if (first == nullptr)
    return false;
  *out = *first;  // family and port; the address when there is no pick
  rank_pick_ipv4(name, addrs, &out->sin_addr);
  return true;
}

// Resolve `master_addr` to the IPv4 address rank 0 binds, in network order.
// `*note` receives the reason when the result is kUnresolved. When the result
// is kAddress and the name has more than one non-loopback address, `*note`
// names the address picked; it is empty otherwise.
inline RankBindTarget rank_bind_ipv4(const std::string &master_addr, in_addr *out,
                                     std::string *note,
                                     RankResolver resolve = rank_resolve_getaddrinfo) {
  const std::string name = master_addr.empty() ? "127.0.0.1" : master_addr;
  if (name == "0.0.0.0")
    return RankBindTarget::kAny;
  if (inet_pton(AF_INET, name.c_str(), out) == 1)
    return RankBindTarget::kAddress;
  std::vector<in_addr> addrs;
  const int gai = resolve(name.c_str(), &addrs);
  if (gai != 0 || addrs.empty()) {
    *note = "MASTER_ADDR '" + name + "' does not resolve to an IPv4 address on this host" +
            (gai != 0 ? std::string(" (") + ::gai_strerror(gai) + ")" : std::string());
    return RankBindTarget::kUnresolved;
  }
  // The same pick the convoy and TP-batch dialers make (rank_dial_ipv4).
  int candidates = 0;
  if (rank_pick_ipv4(name, addrs, out, &candidates)) {
    if (candidates > 1) {
      char pick[INET_ADDRSTRLEN] = {0};
      inet_ntop(AF_INET, out, pick, sizeof(pick));
      *note = "MASTER_ADDR '" + name + "' has " + std::to_string(candidates) +
              " non-loopback IPv4 addresses; rank 0 listens on the lowest, " + pick +
              ". Write an address in MASTER_ADDR to choose another";
    }
    return RankBindTarget::kAddress;
  }
  char buf[INET_ADDRSTRLEN] = {0};
  inet_ntop(AF_INET, &addrs.front(), buf, sizeof(buf));
  *note = "MASTER_ADDR '" + name + "' resolves only to the loopback address " + buf +
          " on this host (a host name mapped in /etc/hosts), so peers on other "
          "hosts cannot reach it. For a single-node run set MASTER_ADDR=127.0.0.1";
  return RankBindTarget::kUnresolved;
}

// Bind `fd` (an AF_INET stream socket) to MASTER_ADDR:port. Returns ::bind's
// result. errno is ::bind's, or EDESTADDRREQ when MASTER_ADDR did not resolve
// or resolved only to loopback under a non-loopback name (no socket call was
// made; the line on stderr names the cause).
// `*bound` (optional) receives the address bound or attempted, for the log
// line and the caller's error message. `who` names the listener in each line.
inline int bind_rank_listener(int fd, const std::string &master_addr,
                              int32_t port, const char *who,
                              std::string *bound = nullptr) {
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  std::string note;
  const RankBindTarget target = rank_bind_ipv4(master_addr, &addr.sin_addr, &note);
  if (target == RankBindTarget::kUnresolved) {
    std::fprintf(stderr,
                 "[tnd] %s: cannot listen on port %d: %s. Set MASTER_ADDR to an "
                 "address of this host, or to 0.0.0.0 to listen on every "
                 "interface.\n",
                 who, static_cast<int>(port), note.c_str());
    if (bound != nullptr)
      *bound = master_addr;
    errno = EDESTADDRREQ;
    return -1;
  }
  if (target == RankBindTarget::kAddress) {
    if (!note.empty())
      std::fprintf(stderr, "[tnd] %s: %s.\n", who, note.c_str());
    char buf[INET_ADDRSTRLEN] = {0};
    inet_ntop(AF_INET, &addr.sin_addr, buf, sizeof(buf));
    if (bound != nullptr)
      *bound = buf;
    if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0)
      return 0;
    if (errno != EADDRNOTAVAIL)
      return -1;
    // The one fallback: MASTER_ADDR is not an address of this host.
    std::fprintf(stderr,
                 "[tnd] %s: listening on every interface (0.0.0.0:%d): "
                 "MASTER_ADDR '%s' is not an address of this host. Set "
                 "MASTER_ADDR to an address of this host to bind one "
                 "interface.\n",
                 who, static_cast<int>(port), master_addr.c_str());
  }
  // The explicit 0.0.0.0 request is silent; the EADDRNOTAVAIL fallback said so.
  addr.sin_addr.s_addr = htonl(INADDR_ANY);
  if (bound != nullptr)
    *bound = "0.0.0.0";
  return ::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr));
}

} // namespace tnd::distributed

#endif // TND_DISTRIBUTED_RANK_BIND_H
