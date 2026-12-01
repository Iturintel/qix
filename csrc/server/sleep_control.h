// sleep_control.h -- put a serving rank to sleep and wake it (D46 §6 item 2).
//
// Plan
//
// SleepControl is the state machine behind POST /sleep, POST /wake_up and
// GET /is_sleeping (http_server.cpp) and behind the version-0 lifecycle table
// (include/tnd/plugin/tnd_plugin.h, tnd_lifecycle_v0). It owns no engine state.
// The owner hands it six hooks:
//
//   begin_quiesce  refuse new requests (the graceful drain's refusal, reused);
//                  false when the rank cannot (EP convoy, shutting down)
//   wait_quiet     the in-flight responses finished and the driver parked,
//                  within the cap; false otherwise
//   reopen         take new requests again (the reverse of begin_quiesce)
//   drop_prefix    drop every cached prefix (no request holds a block now)
//   release        free GPU memory at a level; "" on success, else the reason
//   restore        undo `release` at the level it ran with; "" or the reason
//
// The hooks run on the caller's thread (an HTTP worker or a plugin's thread),
// never on the driver thread. One transition runs at a time (mu_).
//
// States:
//   awake      serving
//   draining   refusing new requests, waiting for the open ones
//   quiesced   drained and parked, GPU memory still held (lifecycle quiesce)
//   sleeping   GPU memory released at level_ (1: weights on the host, KV
//              dropped; 2: weights and KV dropped)
//   waking     restoring weights and KV
//
// Zero cost while unused: nothing here runs per step. The inference handlers
// read state() only on the refusal path (the loop already refused).
#ifndef TND_SERVER_SLEEP_CONTROL_H
#define TND_SERVER_SLEEP_CONTROL_H

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>

#include "include/tnd/plugin/tnd_plugin.h"

namespace tnd {
namespace server {

enum class SleepState : int {
  kAwake = 0,
  kDraining = 1,
  kQuiesced = 2,
  kSleeping = 3,
  kWaking = 4,
};

const char *sleep_state_name(SleepState s);

// The sleep routes' peer check (owner decision 2026-11-27, plan §6): true when
// `peer` is a loopback address -- 127.0.0.0/8, ::1, or ::ffff:127.0.0.0/104
// written as ::ffff:127.x.y.z. `peer` is the socket's remote address as
// cpp-httplib prints it (inet_ntop text), never a header. This is a peer check
// like a bind address, not authentication.
bool is_loopback_peer(const std::string &peer);
// "" when a request from `peer` may use /sleep, /wake_up or /is_sleeping; else
// the reason for its 403. `allow_remote` is the operator's opt-in
// (`tnd.serve --sleep-remote`, default off). `relay_header` names the proxy
// header the request carries (Forwarded, X-Forwarded-For or X-Real-IP), or is
// empty: a reverse proxy on the same host is a loopback peer, so a loopback
// request that a proxy relayed is refused too (#1090 finding on #1076). Only the
// header's presence counts; its value is never read or trusted.
std::string sleep_peer_refusal(const std::string &peer, bool allow_remote,
                               const std::string &relay_header = {});

struct SleepHooks {
  std::function<bool()> begin_quiesce;
  std::function<bool(std::chrono::milliseconds)> wait_quiet;
  std::function<void()> reopen;
  std::function<void()> drop_prefix;
  std::function<std::string(int level)> release;
  std::function<std::string(int level)> restore;
};

// The answer of one call. http_status is what the route returns: 200 for a
// transition or a no-op, 400 for a bad level, 409 when the rank cannot do it
// now, 500 when a release or restore failed, 501 when the server offers no
// sleep. `status` is a short word for the body; `error` is the reason.
struct SleepResult {
  int http_status = 200;
  std::string status;
  std::string error;
  int level = 0;
  double seconds = 0.0;
};

class SleepControl {
public:
  SleepControl() = default;
  SleepControl(const SleepControl &) = delete;
  SleepControl &operator=(const SleepControl &) = delete;

  // The four queue and loop hooks. Set once, before the server takes traffic.
  void set_loop_hooks(std::function<bool()> begin_quiesce,
                      std::function<bool(std::chrono::milliseconds)> wait_quiet,
                      std::function<void()> reopen, std::function<void()> drop_prefix);
  // The memory hooks (Python, through py_module.cpp). Unset: every sleep
  // answers 501 with `unavailable_reason`.
  void set_memory_hooks(std::function<std::string(int)> release,
                        std::function<std::string(int)> restore);
  void set_unavailable(std::string reason);

  // POST /sleep: quiesce within `cap`, drop the prefix cache, release at
  // `level` (1 or 2). Asleep already: 200 "already_sleeping", nothing runs.
  SleepResult sleep(int level, std::chrono::milliseconds cap);
  // POST /wake_up: restore at the level slept with and take requests again.
  // Awake already: 200 "already_awake", nothing runs.
  SleepResult wake();

  // The lifecycle table's halves (tnd_lifecycle_v0): quiesce stops at
  // `quiesced`, release_gpu_memory goes on to `sleeping` at level 1 (the v0
  // call carries no level), restore is wake().
  SleepResult quiesce(std::chrono::milliseconds cap);
  SleepResult release_gpu_memory(int level);

  SleepState state() const { return state_.load(std::memory_order_acquire); }
  // True in every state but awake: an inference request is refused.
  bool refusing() const { return state() != SleepState::kAwake; }
  int level() const { return level_.load(std::memory_order_acquire); }
  // Retry-After for a request refused while not awake: the last measured wake,
  // in ms; before any wake, 1,000 ms (one second is the smallest non-zero value
  // the header carries; the header's unit, not a tuned number).
  uint64_t retry_after_ms() const;
  bool available() const;
  std::string unavailable_reason() const;

private:
  SleepResult quiesce_locked(std::chrono::milliseconds cap);
  SleepResult release_locked(int level);
  SleepResult unavailable_locked() const;

  mutable std::mutex mu_; // one transition at a time; guards the hooks too
  SleepHooks hooks_;
  std::string unavailable_ = "this server offers no sleep: no memory hooks were registered";
  std::atomic<SleepState> state_{SleepState::kAwake};
  std::atomic<int> level_{0};
  std::atomic<uint64_t> last_wake_ms_{0};
};

// The engine's version-0 lifecycle table (tnd_plugin.h), backed by the
// SleepControl registered here. A plugin host hands it out as
// tnd_host_api.lifecycle. With nothing registered every call returns
// TND_E_UNSUPPORTED, whatever `model` is. With a SleepControl registered,
// `model` must be NULL or the served model's id (one model per process in
// v1.0); another id returns TND_E_INVALID. quiesce's deadline_ns is
// CLOCK_MONOTONIC.
const tnd_lifecycle_v0 *engine_lifecycle_v0();
void register_lifecycle(SleepControl *sc, std::string model_id);
void unregister_lifecycle(SleepControl *sc);

} // namespace server
} // namespace tnd

#endif // TND_SERVER_SLEEP_CONTROL_H
