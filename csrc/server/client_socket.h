// The client socket of the connection an HTTP worker is serving, shared by the
// engine and the node router.
//
// cpp-httplib 0.18.3 gives a handler no way to ask whether its client is still
// connected; only a chunked content provider can, through
// DataSink::is_writable. process_and_close_socket is the library's virtual seam
// for a connection (its SSLServer overrides it the same way), so the server
// below records the socket on the worker's thread and the handler peeks at it.
// Both servers use it: a request whose client hung up must free its slot, not
// wait for the copy.
#ifndef TND_SERVER_CLIENT_SOCKET_H
#define TND_SERVER_CLIENT_SOCKET_H

#include "csrc/server/tnd_httplib.h"

#include <string>

// How often a path with nothing to send checks that its client is still
// connected. Also the granularity at which a freed descriptor is noticed.
inline constexpr int kClientCheckMs = 200;

// The socket of the connection this HTTP worker thread is serving;
// INVALID_SOCKET on any other thread.
inline thread_local socket_t t_client_sock = INVALID_SOCKET;

// httplib::Server whose worker threads know their client's socket. The body is
// Server's own, between the two writes of t_client_sock.
class ClientSocketServer final : public httplib::Server {
  bool process_and_close_socket(socket_t sock) override {
    std::string remote_addr, local_addr;
    int remote_port = 0, local_port = 0;
    httplib::detail::get_remote_ip_and_port(sock, remote_addr, remote_port);
    httplib::detail::get_local_ip_and_port(sock, local_addr, local_port);
    t_client_sock = sock;
    const bool ret = httplib::detail::process_server_socket(
        svr_sock_, sock, keep_alive_max_count_, keep_alive_timeout_sec_,
        read_timeout_sec_, read_timeout_usec_, write_timeout_sec_,
        write_timeout_usec_,
        [&](httplib::Stream &strm, bool close_connection,
            bool &connection_closed) {
          return process_request(strm, remote_addr, remote_port, local_addr,
                                 local_port, close_connection,
                                 connection_closed, nullptr);
        });
    t_client_sock = INVALID_SOCKET;
    httplib::detail::shutdown_socket(sock);
    httplib::detail::close_socket(sock);
    return ret;
  }
};

// One non-blocking peek at this worker's client socket: the same
// is_socket_alive the streaming path reaches through DataSink::is_writable.
inline bool client_connected() {
  return t_client_sock == INVALID_SOCKET ||
         httplib::detail::is_socket_alive(t_client_sock);
}

#endif // TND_SERVER_CLIENT_SOCKET_H
