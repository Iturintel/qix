// raw_http: send bytes exactly as written to 127.0.0.1:<port> and read one
// response, with a deadline. httplib::Client always adds Content-Length to a
// POST, so a test of what the server does with a request that LACKS it has to
// write the request itself.
#pragma once

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <string>

namespace tnd_test {

struct RawResponse {
  bool complete = false; // headers and the whole Content-Length body arrived
  int status = 0;
  std::string head;
  std::string body;
  double elapsed_ms = 0;
};

// Sends `request` and reads until one complete response (status line, headers,
// Content-Length bytes of body) has arrived or `timeout_ms` has passed. The
// socket stays open while reading, as curl's does, so a server that waits for
// EOF before answering shows up as a timeout.
inline RawResponse raw_http(int port, const std::string &request, int timeout_ms) {
  RawResponse out;
  const auto t0 = std::chrono::steady_clock::now();
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0)
    return out;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return out;
  }
  size_t sent = 0;
  while (sent < request.size()) {
    const ssize_t n = ::send(fd, request.data() + sent, request.size() - sent, 0);
    if (n <= 0)
      break;
    sent += static_cast<size_t>(n);
  }
  std::string buf;
  size_t want = std::string::npos; // total bytes once the head is parsed
  while (true) {
    const auto now = std::chrono::steady_clock::now();
    const int left = timeout_ms - static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now - t0).count());
    if (left <= 0)
      break;
    pollfd p{fd, POLLIN, 0};
    if (::poll(&p, 1, left) <= 0)
      break;
    char tmp[4096];
    const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0)
      break;
    buf.append(tmp, static_cast<size_t>(n));
    if (want == std::string::npos) {
      const size_t end = buf.find("\r\n\r\n");
      if (end == std::string::npos)
        continue;
      out.head = buf.substr(0, end);
      size_t len = 0;
      for (const char *key : {"Content-Length: ", "content-length: "}) {
        const size_t k = out.head.find(key);
        if (k != std::string::npos) {
          len = std::strtoul(out.head.c_str() + k + std::string(key).size(), nullptr, 10);
          break;
        }
      }
      want = end + 4 + len;
      if (out.head.size() > 12)
        out.status = std::atoi(out.head.c_str() + 9); // "HTTP/1.1 200 ..."
    }
    if (buf.size() >= want) {
      const size_t body_at = out.head.size() + 4;
      out.body = buf.substr(body_at, want - body_at);
      out.complete = true;
      break;
    }
  }
  ::close(fd);
  out.elapsed_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0).count();
  return out;
}

} // namespace tnd_test
