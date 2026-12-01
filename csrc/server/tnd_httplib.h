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
// tests/test_httplib_poll_guard.py checks that no other file includes
// <httplib.h> and that no CMake target takes httplib's directory outside
// `tnd_httplib`.

#ifndef TND_SERVER_TND_HTTPLIB_H
#define TND_SERVER_TND_HTTPLIB_H

#ifndef CPPHTTPLIB_USE_POLL
#error "cpp-httplib without CPPHTTPLIB_USE_POLL refuses every socket numbered 1,024 or above: link the tnd_httplib CMake target"
#endif

#include <httplib.h>

#endif  // TND_SERVER_TND_HTTPLIB_H
