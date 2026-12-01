// A POST with no Content-Length and no Transfer-Encoding has an empty body.
//
// HTTP/1.1 (RFC 9112 §6.3, rule 7) says a request message with neither header
// has a body of length 0. cpp-httplib v0.18.3 does not follow it:
// `detail::expect_content` is true for every POST, PUT, PATCH and DELETE, and
// `detail::read_content` then calls `read_content_without_length`, which reads
// until the client closes the connection. A client that sends a bare
// `curl -X POST host/tnd/reset_prefix_cache` keeps its side open waiting for the
// answer, so neither side moves until a timeout. On 2026-11-12 this cost a server
// restart on a rented B200. uvicorn (SGLang, vLLM) answers the same request at once.
//
// `default_missing_length_to_empty_body` installs a pre-routing handler that adds
// `Content-Length: 0` to such a request before httplib reads its body. The body
// read then returns at once with an empty body, and the route runs as usual.
//
// The handler receives `const Request &`, but `Server::routing` holds the request
// as a non-const `Request &` (a local of `Server::process_request`), so writing
// through `const_cast` is defined behaviour. The handler never answers a request
// itself: it always returns `Unhandled`.
#pragma once

#include "csrc/server/tnd_httplib.h"

namespace tnd {
namespace server {

inline bool request_lacks_body_length(const httplib::Request &req) {
  return httplib::detail::expect_content(req) &&
         !req.has_header("Content-Length") &&
         !httplib::detail::is_chunked_transfer_encoding(req.headers);
}

inline void default_missing_length_to_empty_body(httplib::Server &srv) {
  srv.set_pre_routing_handler(
      [](const httplib::Request &req, httplib::Response &) {
        if (request_lacks_body_length(req))
          const_cast<httplib::Request &>(req).set_header("Content-Length", "0");
        return httplib::Server::HandlerResponse::Unhandled;
      });
}

} // namespace server
} // namespace tnd
