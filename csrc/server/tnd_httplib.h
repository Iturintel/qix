// tnd_httplib.h -- the one include of cpp-httplib in TND.
//
// Include this, never <httplib.h>, and link the `tnd_httplib` CMake target,
// which defines what the header needs (CMakeLists.txt).
//
// cpp-httplib v0.18.3 waits on sockets with select() unless
// CPPHTTPLIB_USE_POLL is defined, and select() cannot take a descriptor
// numbered 1,024 (FD_SETSIZE) or above. The header then gives up on that
// socket: a client connect fails at once with "Could not establish connection"
// (wait_until_socket_is_ready), a server closes the connection before it reads
// a request (keep_alive -> select_read), and a stream's is_writable() says the
// client is gone. tnd-node-router holds two sockets per stream, so at c512 it
// passes descriptor 1,024; on 4x B300 that failed 6-13 of 512 streams with 502
// "no copy accepted the request".
//
// The same version sets SO_REUSEPORT on every listening socket it opens
// (httplib::default_socket_options, on Linux and macOS). Two processes that
// both set it can listen on one port, and the kernel then splits new
// connections between them. On 2x RTX 5070 Ti (2026-12-18) a stale
// tnd-node-router whose copies were dead kept 127.0.0.1:8000, a new tnd-serve
// bound the same port, and about half the requests reached the stale router
// and got 502. So a TND server binds through tnd::http::bind_server below:
// SO_REUSEADDR only, so a port in use fails the bind with "Address already in
// use", and a restart still rebinds a port whose old connections sit in
// TIME_WAIT.
//
// tests/test_httplib_poll_guard.py checks that no other file includes
// <httplib.h>, that no CMake target takes httplib's directory outside
// `tnd_httplib`, and that no engine source binds an httplib server except
// through bind_server.

#ifndef TND_SERVER_TND_HTTPLIB_H
#define TND_SERVER_TND_HTTPLIB_H

#ifndef CPPHTTPLIB_USE_POLL
#error "cpp-httplib without CPPHTTPLIB_USE_POLL refuses every socket numbered 1,024 or above: link the tnd_httplib CMake target"
#endif

#include <httplib.h>

#include <cerrno>
#include <cstring>
#include <string>

namespace tnd {
namespace http {

// The options of every TND listening socket: SO_REUSEADDR, and never
// SO_REUSEPORT. SO_REUSEADDR lets a restart bind a port whose last
// connections are still in TIME_WAIT; it does not let a second socket listen
// on a port another socket listens on.
inline void listen_socket_options(socket_t sock) {
  int one = 1;
  ::setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char *>(&one),
               sizeof(one));
}

// Why host:port did not bind. httplib's bind gives no errno, so this binds a
// probe socket with the same options and reports its error.
inline std::string bind_failure_reason(const std::string &host, int port) {
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE;
  addrinfo *res = nullptr;
  const std::string service = std::to_string(port);
  const int gai = ::getaddrinfo(host.c_str(), service.c_str(), &hints, &res);
  if (gai != 0)
    return std::string("cannot resolve the host: ") + ::gai_strerror(gai);
  std::string why = "no address of the host could be bound";
  for (addrinfo *ai = res; ai != nullptr; ai = ai->ai_next) {
    const int fd = static_cast<int>(::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol));
    if (fd < 0) {
      why = std::strerror(errno);
      continue;
    }
    listen_socket_options(fd);
    const int rc = ::bind(fd, ai->ai_addr, static_cast<socklen_t>(ai->ai_addrlen));
    const int err = errno;
    ::close(fd);
    if (rc == 0) {
      why = "it binds now, so the port was freed after the failed bind";
      break;
    }
    why = std::strerror(err);
    if (err == EADDRINUSE)
      why += " -- another process already listens on port " + service +
             " (find it with: ss -ltnp 'sport = :" + service + "')";
    break;
  }
  ::freeaddrinfo(res);
  return why;
}

// Binds `srv` to host:port with listen_socket_options; port 0 takes a free
// port. Returns the bound port. On failure returns -1 and sets *error to
// "cannot bind <host>:<port>: <reason>".
inline int bind_server(httplib::Server &srv, const std::string &host, int port,
                       std::string *error) {
  srv.set_socket_options(listen_socket_options);
  const int bound = port == 0 ? srv.bind_to_any_port(host)
                              : (srv.bind_to_port(host, port) ? port : -1);
  if (bound < 0 && error != nullptr)
    *error = "cannot bind " + host + ":" + std::to_string(port) + ": " +
             bind_failure_reason(host, port);
  return bound;
}

} // namespace http
} // namespace tnd

#endif  // TND_SERVER_TND_HTTPLIB_H
