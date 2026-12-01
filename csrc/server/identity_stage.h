#pragma once

// The identity stage of ADMISSION (include/tnd/plugin/admission.h), shared by
// every HTTP front end that has a route table: the rank's server
// (csrc/server/http_server.cpp) and the node router
// (csrc/distributed/node_router.cpp). One call site per process, one rule.
//
// This file holds the call and the refusal answer only. It holds no check of
// its own: the provider decides, the host answers what the provider said.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "csrc/plugin_host/plugin_host.h"
#include "csrc/server/tnd_httplib.h"
#include "tnd/plugin/admission.h"
#include "tnd/plugin/events.h"
#include "tnd/plugin/request.h"

namespace tnd {
namespace server {

// One row of a route table: the path, its method (TND_HTTP_*) and its route
// class (TND_ROUTE_*). The identity stage sees the method and the class.
struct IdentityRoute {
  const char *path;
  uint32_t method;
  uint32_t route_class;
};

// The HTTP status for a refusing verdict when the provider names none
// (admission.h).
inline int identity_refusal_status(uint32_t verdict) {
  return verdict == TND_ADMIT_REJECT ? 403 : 503;
}

// The error body every TND front end answers with
// (openai_schema.cpp error_json; repeated here so the node router, which does
// not link the OpenAI layer, answers with the same bytes).
inline std::string identity_error_body(const std::string &message, const std::string &type) {
  return nlohmann::json{{"error", {{"message", message}, {"type", type}}}}.dump();
}

// Ask the identity provider about one request. Returns true to go on. On a
// refusal it writes the response and returns false. `model` is null on the
// first call of an inference route and on every other route. A call that does
// not return TND_OK fails closed: 500 and one log line.
//
// DEGRADE. A DEGRADE verdict with TND_DEGRADE_MAX_TOKENS lowers
// `*max_tokens_cap` to the verdict's cap (0 in `*max_tokens_cap` means no cap
// yet); the inference handler then lowers the request's max_tokens to it. A cap
// of 0 is not applied: a provider that wants no tokens returns REJECT. The
// PRIORITY and SLO_CLASS bits are not acted on in v1.0. The scheduler does read
// the context's priority since, but the handler sets it from the
// request body, never from a verdict; nothing reads slo_class yet.
//
// HOLD. A v1.0 engine has no hold path, so HOLD is answered like the
// queue refusal: 503 and Retry-After. The value is the provider's
// retry_after_ms when it is not 0. Otherwise it is the time from now to
// hold_until_ns (CLOCK_MONOTONIC, the steady clock), in whole seconds rounded
// up; a hold_until_ns already passed gives "Retry-After: 0". With both fields 0
// the provider named no time and no header is sent.
inline bool identity_stage_admits(const tnd_admission_v1 *prov, void *pctx, const IdentityRoute &r,
                                  const httplib::Request &req, httplib::Response &res,
                                  tnd_request_ctx *rctx, const std::string *model,
                                  uint32_t *verdict_out, uint32_t *max_tokens_cap = nullptr) {
  std::vector<tnd_http_header> hs;
  hs.reserve(req.headers.size());
  for (const auto &h : req.headers)
    hs.push_back({h.first.data(), h.second.data(), static_cast<uint32_t>(h.first.size()),
                  static_cast<uint32_t>(h.second.size())});
  const std::string peer = req.remote_addr + ":" + std::to_string(req.remote_port);
  tnd_http_req hr{};
  hr.struct_size = sizeof(hr);
  hr.header_stride = sizeof(tnd_http_header); // providers step `headers` by this
  hr.method = r.method;
  hr.route_class = r.route_class;
  hr.n_headers = static_cast<uint32_t>(hs.size());
  hr.path = req.path.data();
  hr.path_len = static_cast<uint32_t>(req.path.size());
  hr.headers = hs.data();
  hr.peer_addr = peer.data();
  hr.peer_addr_len = static_cast<uint32_t>(peer.size());
  if (model != nullptr) {
    hr.model = model->data();
    hr.model_len = static_cast<uint32_t>(model->size());
  }
  tnd_admit_verdict v{};
  v.struct_size = sizeof(v);
  // A table with no admit call is broken, and identity fails closed.
  // Plugin host plan P14: count the call before making it. This function runs
  // only with an identity provider loaded, on an HTTP thread, never on the
  // driver step path; a missing `admit` makes no call and counts none.
  tnd_status st = TND_E_INTERNAL;
  if (prov->admit) {
    tnd_ph_count_call(TND_KIND_ADMISSION);
    st = prov->admit(pctx, &hr, rctx, &v);
  }
  if (st != TND_OK) {
    std::fprintf(stderr, "[TND-ADMISSION] identity provider returned status %d on %s; "
                         "answered 500 (fail closed)\n", static_cast<int>(st), r.path);
    res.status = 500;
    res.set_content(identity_error_body("admission failed", "server_error"), "application/json");
    if (verdict_out) *verdict_out = TND_ADMIT_REJECT;
    return false;
  }
  if (verdict_out) *verdict_out = v.verdict;
  if (v.verdict == TND_ADMIT_DEGRADE && max_tokens_cap != nullptr &&
      (v.degrade_mask & TND_DEGRADE_MAX_TOKENS) != 0 && v.max_tokens_cap != 0 &&
      (*max_tokens_cap == 0 || v.max_tokens_cap < *max_tokens_cap))
    *max_tokens_cap = v.max_tokens_cap;
  if (v.verdict <= TND_ADMIT_DEGRADE) return true;
  // A security event names the refused route. The response is a
  // refusal either way, so a full fail-closed queue changes nothing here.
  (void)tnd_ph_event_post(TND_EV_SEC_ADMIT_REJECT, 0, rctx ? rctx->tenant_id : 0, r.path,
                          std::strlen(r.path));
  v.reason[sizeof(v.reason) - 1] = '\0';
  res.status =
      v.http_status != 0 ? static_cast<int>(v.http_status) : identity_refusal_status(v.verdict);
  if (v.verdict != TND_ADMIT_REJECT) {
    if (v.retry_after_ms > 0) {
      res.set_header("Retry-After", std::to_string((v.retry_after_ms + 999) / 1000));
    } else if (v.verdict == TND_ADMIT_HOLD && v.hold_until_ns != 0) {
      const uint64_t now = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now().time_since_epoch())
              .count());
      const uint64_t left_ns = v.hold_until_ns > now ? v.hold_until_ns - now : 0;
      res.set_header("Retry-After", std::to_string((left_ns + 999999999ull) / 1000000000ull));
    }
  }
  // Extra headers, "Name: value\r\n"..., as the provider wrote them.
  const size_t hl = v.headers_len < sizeof(v.headers) ? v.headers_len : sizeof(v.headers);
  std::string extra(v.headers, hl);
  for (size_t at = 0; at < extra.size();) {
    size_t eol = extra.find("\r\n", at);
    if (eol == std::string::npos) eol = extra.size();
    const size_t colon = extra.find(':', at);
    if (colon != std::string::npos && colon < eol) {
      size_t vs = colon + 1;
      while (vs < eol && extra[vs] == ' ') ++vs;
      res.set_header(extra.substr(at, colon - at), extra.substr(vs, eol - vs));
    }
    at = eol + 2;
  }
  res.set_content(identity_error_body(v.reason[0] ? v.reason : "request refused",
                                      v.verdict == TND_ADMIT_REJECT ? "permission_error"
                                                                    : "service_unavailable"),
                  "application/json");
  return false;
}

} // namespace server
} // namespace tnd
