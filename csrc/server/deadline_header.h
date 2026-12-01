// The request deadline header, shared by the engine and the router.
//
// One parser, one contract: the engine answers 400 to a malformed value, so the
// router MUST NOT silently drop it. The router reuses this parser to bound its
// hold queue and forwards a rejected value unchanged, so the copy rejects it
// exactly as it would have without the router in front.
#ifndef TND_SERVER_DEADLINE_HEADER_H
#define TND_SERVER_DEADLINE_HEADER_H

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "csrc/server/tnd_httplib.h"

// The request header in which a client states how long it will wait to be
// admitted, in milliseconds from the moment the handler starts.
inline constexpr const char *kDeadlineHeader = "X-Request-Deadline-Ms";

// The header's value in ms; 0 when the header is absent. Throws when the value
// is not a positive integer of at most 12 digits (12 digits of ms is 31 years
// and keeps the nanosecond arithmetic far from overflow).
inline uint64_t parse_deadline_ms(const httplib::Request &req) {
  if (!req.has_header(kDeadlineHeader))
    return 0;
  const std::string v = req.get_header_value(kDeadlineHeader);
  const bool digits = !v.empty() && v.size() <= 12 &&
                      std::all_of(v.begin(), v.end(),
                                  [](char c) { return c >= '0' && c <= '9'; });
  const uint64_t ms = digits ? std::strtoull(v.c_str(), nullptr, 10) : 0;
  if (ms == 0)
    throw std::invalid_argument(std::string(kDeadlineHeader) +
                                " must be a positive integer of "
                                "milliseconds (at most 12 digits), got '" +
                                v + "'");
  return ms;
}

#endif // TND_SERVER_DEADLINE_HEADER_H
