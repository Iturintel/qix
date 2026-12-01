// sleep_control.cpp -- see sleep_control.h.
#include "csrc/server/sleep_control.h"

#include <arpa/inet.h>
#include <netinet/in.h>

#include <cstring>
#include <ctime>
#include <utility>

namespace tnd {
namespace server {

const char *sleep_state_name(SleepState s) {
  switch (s) {
  case SleepState::kAwake: return "awake";
  case SleepState::kDraining: return "draining";
  case SleepState::kQuiesced: return "quiesced";
  case SleepState::kSleeping: return "sleeping";
  case SleepState::kWaking: return "waking";
  }
  return "unknown";
}

bool is_loopback_peer(const std::string &peer) {
  in_addr a4{};
  if (inet_pton(AF_INET, peer.c_str(), &a4) == 1)
    return (ntohl(a4.s_addr) >> 24) == 127u; // 127.0.0.0/8
  in6_addr a6{};
  if (inet_pton(AF_INET6, peer.c_str(), &a6) != 1)
    return false; // not an address (empty, a name): not loopback
  if (IN6_IS_ADDR_LOOPBACK(&a6))
    return true; // ::1
  // ::ffff:127.0.0.0/104: an IPv4-mapped 127.x.y.z (bytes 10-11 are 0xff, byte 12 is 127).
  return IN6_IS_ADDR_V4MAPPED(&a6) && a6.s6_addr[12] == 127;
}

std::string sleep_peer_refusal(const std::string &peer, bool allow_remote,
                               const std::string &relay_header) {
  if (allow_remote)
    return {};
  if (!is_loopback_peer(peer))
    return "the sleep routes answer only loopback peers (127.0.0.0/8, ::1); this request came from " +
           (peer.empty() ? std::string("an unknown address") : peer) +
           ". To allow remote peers, start the server with --sleep-remote.";
  if (!relay_header.empty())
    return "the sleep routes refuse relayed requests: this request carries a " + relay_header +
           " header, so a proxy forwarded it, and a proxy on this host is a loopback peer. To "
           "allow relayed and remote callers, start the server with --sleep-remote; otherwise "
           "stop the proxy from forwarding /sleep, /wake_up and /is_sleeping.";
  return {};
}

namespace {
double since_s(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
SleepResult result(int http, const char *status, std::string error = {}, int level = 0) {
  SleepResult r;
  r.http_status = http;
  r.status = status;
  r.error = std::move(error);
  r.level = level;
  return r;
}
} // namespace

void SleepControl::set_loop_hooks(std::function<bool()> begin_quiesce,
                                  std::function<bool(std::chrono::milliseconds)> wait_quiet,
                                  std::function<void()> reopen,
                                  std::function<void()> drop_prefix) {
  std::lock_guard<std::mutex> lk(mu_);
  hooks_.begin_quiesce = std::move(begin_quiesce);
  hooks_.wait_quiet = std::move(wait_quiet);
  hooks_.reopen = std::move(reopen);
  hooks_.drop_prefix = std::move(drop_prefix);
}

void SleepControl::set_memory_hooks(std::function<std::string(int)> release,
                                    std::function<std::string(int)> restore) {
  std::lock_guard<std::mutex> lk(mu_);
  hooks_.release = std::move(release);
  hooks_.restore = std::move(restore);
}

void SleepControl::set_unavailable(std::string reason) {
  std::lock_guard<std::mutex> lk(mu_);
  hooks_.release = nullptr;
  hooks_.restore = nullptr;
  unavailable_ = std::move(reason);
}

bool SleepControl::available() const {
  std::lock_guard<std::mutex> lk(mu_);
  return hooks_.release && hooks_.restore && hooks_.begin_quiesce;
}

std::string SleepControl::unavailable_reason() const {
  std::lock_guard<std::mutex> lk(mu_);
  return unavailable_;
}

uint64_t SleepControl::retry_after_ms() const {
  const uint64_t w = last_wake_ms_.load(std::memory_order_relaxed);
  return w > 1000 ? w : 1000;
}

SleepResult SleepControl::unavailable_locked() const {
  return result(501, "unavailable", unavailable_);
}

SleepResult SleepControl::quiesce_locked(std::chrono::milliseconds cap) {
  state_.store(SleepState::kDraining, std::memory_order_release);
  if (!hooks_.begin_quiesce()) {
    state_.store(SleepState::kAwake, std::memory_order_release);
    return result(409, "awake",
                  "the rank cannot stop taking requests now (EP convoy, or a shutdown drain "
                  "is under way); it stays awake");
  }
  if (!hooks_.wait_quiet(cap)) {
    hooks_.reopen();
    state_.store(SleepState::kAwake, std::memory_order_release);
    return result(409, "awake",
                  "in-flight requests did not finish within " + std::to_string(cap.count()) +
                      " ms (the graceful drain's cap); the rank stays awake and serves them");
  }
  state_.store(SleepState::kQuiesced, std::memory_order_release);
  return result(200, "quiesced");
}

SleepResult SleepControl::release_locked(int level) {
  if (hooks_.drop_prefix)
    hooks_.drop_prefix();
  const std::string err = hooks_.release(level);
  if (!err.empty()) {
    // Put back what the release took, then serve again. If that fails too, the
    // rank stays asleep and refuses requests: it cannot serve without weights.
    const std::string back = hooks_.restore(level);
    if (back.empty()) {
      hooks_.reopen();
      state_.store(SleepState::kAwake, std::memory_order_release);
      return result(500, "awake", "release at level " + std::to_string(level) +
                                      " failed and was undone: " + err);
    }
    level_.store(level, std::memory_order_release);
    state_.store(SleepState::kSleeping, std::memory_order_release);
    return result(500, "sleeping", "release failed (" + err + ") and the undo failed (" + back +
                                       "); the rank refuses requests until a wake succeeds",
                  level);
  }
  level_.store(level, std::memory_order_release);
  state_.store(SleepState::kSleeping, std::memory_order_release);
  return result(200, "sleeping", {}, level);
}

SleepResult SleepControl::sleep(int level, std::chrono::milliseconds cap) {
  const auto t0 = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lk(mu_);
  const SleepState s = state();
  if (s == SleepState::kSleeping)
    return result(200, "already_sleeping", {}, level_.load());
  if (level != 1 && level != 2)
    return result(400, sleep_state_name(s), "level must be 1 or 2, got " + std::to_string(level));
  if (!hooks_.release || !hooks_.restore || !hooks_.begin_quiesce)
    return unavailable_locked();
  if (s == SleepState::kAwake) {
    SleepResult q = quiesce_locked(cap);
    if (q.http_status != 200)
      return q;
  }
  SleepResult r = release_locked(level);
  r.seconds = since_s(t0);
  return r;
}

SleepResult SleepControl::quiesce(std::chrono::milliseconds cap) {
  std::lock_guard<std::mutex> lk(mu_);
  const SleepState s = state();
  if (s != SleepState::kAwake)
    return result(200, sleep_state_name(s), {}, level_.load());
  if (!hooks_.begin_quiesce)
    return unavailable_locked();
  return quiesce_locked(cap);
}

SleepResult SleepControl::release_gpu_memory(int level) {
  std::lock_guard<std::mutex> lk(mu_);
  const SleepState s = state();
  if (s == SleepState::kSleeping)
    return result(200, "already_sleeping", {}, level_.load());
  if (s != SleepState::kQuiesced)
    return result(409, sleep_state_name(s), "quiesce first: the rank still takes requests");
  if (!hooks_.release || !hooks_.restore)
    return unavailable_locked();
  return release_locked(level);
}

SleepResult SleepControl::wake() {
  const auto t0 = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lk(mu_);
  const SleepState s = state();
  if (s == SleepState::kAwake)
    return result(200, "already_awake");
  if (s == SleepState::kQuiesced) {
    // Nothing was released: take requests again.
    hooks_.reopen();
    state_.store(SleepState::kAwake, std::memory_order_release);
    return result(200, "awake");
  }
  const int level = level_.load();
  state_.store(SleepState::kWaking, std::memory_order_release);
  const std::string err = hooks_.restore(level);
  if (!err.empty()) {
    state_.store(SleepState::kSleeping, std::memory_order_release);
    return result(500, "sleeping", "restore at level " + std::to_string(level) + " failed: " + err,
                  level);
  }
  hooks_.reopen();
  const double secs = since_s(t0);
  last_wake_ms_.store(static_cast<uint64_t>(secs * 1000.0 + 0.5), std::memory_order_relaxed);
  level_.store(0, std::memory_order_release);
  state_.store(SleepState::kAwake, std::memory_order_release);
  SleepResult r = result(200, "awake", {}, level);
  r.seconds = secs;
  return r;
}

// ---- The version-0 lifecycle table ----------------------------------------
namespace {
std::mutex g_life_mu;
SleepControl *g_life = nullptr;
std::string g_life_model;

// The registered SleepControl for `model`, or nullptr with `why` set: nothing
// registered -> TND_E_UNSUPPORTED, whatever `model` is (the header's contract);
// registered, but `model` names another model -> TND_E_INVALID.
SleepControl *lifecycle_target(const char *model, tnd_status *why) {
  std::lock_guard<std::mutex> lk(g_life_mu);
  if (g_life == nullptr) {
    *why = TND_E_UNSUPPORTED;
    return nullptr;
  }
  if (model != nullptr && g_life_model != model) {
    *why = TND_E_INVALID;
    return nullptr;
  }
  return g_life;
}

tnd_status to_status(const SleepResult &r) {
  switch (r.http_status) {
  case 200: return TND_OK;
  case 400: return TND_E_INVALID;
  case 501: return TND_E_UNSUPPORTED;
  case 409: return TND_E_DENIED;
  default: return TND_E_INTERNAL;
  }
}

uint64_t monotonic_ns() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}

tnd_status life_quiesce(const char *model, uint64_t deadline_ns) {
  tnd_status why = TND_OK;
  SleepControl *sc = lifecycle_target(model, &why);
  if (sc == nullptr)
    return why;
  const uint64_t now = monotonic_ns();
  const auto cap = std::chrono::milliseconds(deadline_ns > now ? (deadline_ns - now) / 1000000ull : 0);
  return to_status(sc->quiesce(cap));
}

tnd_status life_release(const char *model) {
  tnd_status why = TND_OK;
  SleepControl *sc = lifecycle_target(model, &why);
  if (sc == nullptr)
    return why;
  // v0 carries no level: level 1 (weights kept on the host), vLLM's default.
  return to_status(sc->release_gpu_memory(1));
}

tnd_status life_restore(const char *model) {
  tnd_status why = TND_OK;
  SleepControl *sc = lifecycle_target(model, &why);
  if (sc == nullptr)
    return why;
  return to_status(sc->wake());
}

const tnd_lifecycle_v0 kLifecycle = {sizeof(tnd_lifecycle_v0), TND_LIFECYCLE_VERSION,
                                     &life_quiesce, &life_release, &life_restore};
} // namespace

const tnd_lifecycle_v0 *engine_lifecycle_v0() { return &kLifecycle; }

void register_lifecycle(SleepControl *sc, std::string model_id) {
  std::lock_guard<std::mutex> lk(g_life_mu);
  g_life = sc;
  g_life_model = std::move(model_id);
}

void unregister_lifecycle(SleepControl *sc) {
  std::lock_guard<std::mutex> lk(g_life_mu);
  if (g_life == sc) {
    g_life = nullptr;
    g_life_model.clear();
  }
}

} // namespace server
} // namespace tnd
