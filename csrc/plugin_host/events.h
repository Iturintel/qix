// events.h -- the EVENTS builtin: the engine side of include/tnd/plugin/events.h
// (R-13; ABI decisions A29, A31 and A33).
//
// Two queues, one provider. Each class uses exactly one of them
// (TND_EV_CLASS_QUEUE), so one writer order and one `seq` order exist per class.
//
//   - The lossy ring. One producer, the driver thread; OPERATIONS events only. A
//     full ring drops the record and counts it for its class. It never grows.
//   - The no-loss queue. It is four shares, one per class: SECURITY, ADMIN, USAGE
//     and FAULT. Each share is a fixed array sized once from the running config
//     (`size`). A class counts only against its own share. No share ever grows,
//     and the driver thread writes to none of them: this file gives the driver
//     thread no ring, spill or other buffer toward the no-loss queue.
//
// What a full share does:
//   SECURITY, ADMIN  TND_EV_OVERFLOW_BLOCK: the writer waits for a pump.
//                    TND_EV_OVERFLOW_FAIL_CLOSED: the record is refused.
//   FAULT            the record is refused under both settings; a FAULT writer
//                    never waits.
//   USAGE            a request takes its place at admission (`usage_reserve`), on
//                    the HTTP thread. With no place left the reserve waits
//                    (BLOCK) or is refused (FAIL_CLOSED), and the request is
//                    answered 503. `usage_write` then puts the record into the
//                    place the request already holds: it cannot fail or wait.
// A refused record takes a `seq` of its class and adds one to `dropped(class)`,
// so the consumer sees a gap and the drop count that `drain` carries.
//
// A record holds its place in its share until `drain` has returned with it.
//
// `pump` runs on the provider's thread (tnd_host_api.events_pump) and hands both
// queues to `drain`, each class in `seq` order.
//
// With no provider, or a provider not subscribed to a class, a write of that
// class returns at the first branch and touches no queue (`writes()` stays 0),
// no share or ring for the class is allocated, and `usage_reserve` takes no
// place.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "tnd/plugin/admission.h"
#include "tnd/plugin/events.h"

namespace tnd {
namespace plugin_host {

// The values of the running config that size every EVENTS allocation. The caller
// is the process that owns the queues' writers (the HTTP server of a rank).
struct EventsSizing {
  uint32_t http_threads = 0;       // HTTP and admin threads of the running server
  uint32_t row_cap = 0;            // rows of one step (max_num_seqs)
  uint32_t waiting_queue_cap = 0;  // the most requests that can wait for a row
  uint32_t admit_cap_per_step = 0; // the most requests one step can take in
  uint32_t fault_sources = 0;      // ranks + GPUs the supervisor or watchdog reports on
};

class EventBus {
public:
  static EventBus &get();

  // The selected EVENTS provider; null detaches. Called at load and at test reset
  // only. It empties every share, starts every class at seq 0 with no drops, and
  // gives the SECURITY and ADMIN shares their load-time size
  // (`load_time_share`), so a record posted before `size` runs has room. The
  // USAGE and FAULT shares and the lossy ring stay empty until `size`. A writer
  // blocked in `post` or `usage_reserve` returns when the provider detaches.
  void attach(const tnd_events_v1 *prov, void *ctx);
  // The SECURITY and the ADMIN share before `size` runs: one record for each
  // thread the machine runs at once (std::thread::hardware_concurrency, at least
  // one). It is the share's own rule, one record per writer thread, applied to
  // the only thread count known at load. UNMEASURED.
  static size_t load_time_share();
  bool on(uint32_t cls) const {
    return (mask_.load(std::memory_order_relaxed) & TND_EV_SUBSCRIBE(cls)) != 0;
  }

  // Size every queue from the running config and print the result once to
  // stderr. Returns at its first branch, printing nothing, with no provider.
  //   period    = tnd_events_drain_period_used(drain_period_steps,
  //               waiting_queue_cap, admit_cap_per_step). 0 detaches the provider.
  //   lossy     = (admit_cap_per_step + 4 x row_cap) x period: admitted +
  //               2 x scheduled + preempted + finished without being placed.
  //   SECURITY  = http_threads.            ADMIN = http_threads.
  //   USAGE     = (row_cap + waiting_queue_cap) + admit_cap_per_step x period.
  //   FAULT     = 2 x fault_sources.
  // A share or ring is allocated only for a subscribed class. A share never gets
  // smaller than the records it already holds. Every formula is derived, not
  // measured (events.h of the ABI): whether a provider that pumps on time fills
  // a share is UNMEASURED.
  void size(const EventsSizing &s);
  // The drain period `size` used; 1 before `size` runs.
  uint32_t drain_period() const { return period_; }
  // The capacity of one class's share (0 for a class with no share), and of the
  // lossy ring.
  size_t share_capacity(uint32_t cls);
  size_t lossy_capacity() const { return lossy_.slots.size(); }
  // Test hook: set one share's capacity. 0 makes every write to it fail.
  void set_share_capacity(uint32_t cls, size_t n);

  // Driver thread only, OPERATIONS only: a record of any other class is not
  // written (TND_EV_CLASS_ON_DRIVER_THREAD). `ts_ns` is stamped once per step by
  // the caller.
  void op(uint32_t kind, uint64_t req_id, uint64_t tenant_id, uint64_t ts_ns, const void *payload,
          size_t n);
  // SECURITY, ADMIN and FAULT records, from any thread but the driver thread.
  // True: the record is queued, or no provider subscribed to its class. False:
  // the record is refused (see the table above; a share of 0 refuses without
  // waiting), or its class does not belong here (OPERATIONS, USAGE, a reserved or
  // unknown id). A refused record of a class of this queue takes its `seq` and
  // adds one to `dropped(class)`. The caller fails the action the record
  // describes, when one is left to fail.
  bool post(uint32_t kind, uint64_t req_id, uint64_t tenant_id, const void *payload, size_t n);

  // The USAGE place of one request (ABI events.h, "Usage"). HTTP thread, at
  // admission, before any stage's `admit`.
  enum class Place { kNone, kHeld, kRefused };
  // kNone: no provider subscribed to USAGE; nothing was taken and nothing is
  // owed. kHeld: the request holds one place; it ends with exactly one of
  // `usage_give_back` or `usage_write`. kRefused: the share is full and the
  // provider fails closed (or the share is 0); the request is answered 503.
  Place usage_reserve();
  // The request never entered the waiting queue: its place is free at once and
  // no record is written.
  void usage_give_back();
  // The request entered the waiting queue: write its one TND_EV_USAGE_RECORD
  // into the place it holds. Cannot fail and cannot wait. The place is free when
  // `drain` has delivered the record.
  void usage_write(uint64_t req_id, uint64_t tenant_id, const tnd_usage *usage);

  // The provider's thread: hand at most max_events to drain, each record
  // sizeof(tnd_event) apart. max_events == 0 means no bound: the call delivers
  // every record queued when it starts. Returns how many it delivered.
  size_t pump(size_t max_events);

  // A FAULT record lost in a full fault hand-off (FaultWatch): no record exists,
  // so none is written, but the loss takes one `seq` of FAULT and adds one to
  // `dropped(FAULT)` (ABI events.h, "seq"). The watchdog calls it; no other
  // class is accepted. No-op with no FAULT subscriber.
  void lose_fault();

  uint64_t writes() const { return writes_.load(std::memory_order_relaxed); }
  uint64_t dropped(uint32_t cls) const { return dropped_[cls].load(std::memory_order_relaxed); }

private:
  tnd_event make(uint32_t kind, uint64_t req_id, uint64_t tenant_id, uint64_t ts_ns,
                 const void *payload, size_t n);
  struct Ring {  // single producer, single consumer
    std::vector<tnd_event> slots;
    std::atomic<size_t> head{0}, tail{0};  // tail written by producer, head by consumer
    bool push(const tnd_event &e);
    bool pop(tnd_event *e);
    size_t size() const {
      return tail.load(std::memory_order_acquire) - head.load(std::memory_order_relaxed);
    }
  };
  // One class's part of the no-loss queue; every field is guarded by mu_.
  // `held` counts places in use: records queued, records a running `drain` has
  // not returned yet, and (USAGE) places reserved for requests still running.
  // held <= cap always, so `slots` (cap entries) always has room for a write.
  struct Share {
    std::vector<tnd_event> slots;
    size_t cap = 0, head = 0, queued = 0, held = 0;
    void resize(size_t n);
    void push(const tnd_event &e);
    tnd_event pop();
  };
  Share *share_of(uint32_t cls);

  const tnd_events_v1 *prov_ = nullptr;
  void *ctx_ = nullptr;
  uint32_t period_ = 1;
  std::atomic<uint32_t> mask_{0};
  std::atomic<uint64_t> seq_[TND_EV_N_CLASSES] = {};
  std::atomic<uint64_t> dropped_[TND_EV_N_CLASSES] = {};
  std::atomic<uint64_t> writes_{0};
  Ring lossy_;
  std::mutex mu_;
  std::condition_variable room_;
  Share shares_[TND_EV_N_CLASSES];
  std::mutex pump_mu_;            // one pump at a time
  std::vector<tnd_event> batch_;  // pump only, under pump_mu_
};

// The driver-side fault hand-off and the watchdog thread that empties it (ABI
// events.h, "Faults" and "A driver-side hand-off"). The driver thread never
// writes FAULT: when it sees a failure (a forward or an EP convoy that failed)
// it records the fact in a slot with `report`, and the watchdog writes the
// TND_EV_FAULT_REPORT record into the FAULT share with EventBus::post.
//
// The four rules of a driver-side hand-off:
//   - Capacity: one pending slot per fault source of the running layout,
//     passed by the owner (ServeLoop::kFaultSources), logged once at start.
//   - Allocated once in the constructor; never grows.
//   - Full (the slot still holds a failure the watchdog has not written):
//     `report` neither waits on the provider, nor allocates, nor overwrites. It
//     returns false and the failure is lost. Every caller has already stopped
//     taking new work (accepting_ is false), so the engine takes none until the
//     watchdog has emptied the slot.
//   - A lost failure is counted in the slot's `lost`, which only `report`
//     writes. Before each record and on each pass the watchdog turns the losses
//     it has not yet seen into FAULT `seq` gaps and drops (EventBus::lose_fault).
//
// `report` takes mu_, which the watchdog holds only to copy and clear the
// slots, never while it posts. The thread waits on a condition variable: with
// no failure it does no work and polls nothing.
//
// Built only when a provider subscribes to FAULT; otherwise no thread and no
// slot exist and the driver's failure paths do no event work.
class FaultWatch {
public:
  FaultWatch(EventBus &bus, uint32_t sources);
  // One last pass, so a failure reported just before shutdown is written, then
  // the watchdog thread is joined.
  ~FaultWatch();
  FaultWatch(const FaultWatch &) = delete;
  FaultWatch &operator=(const FaultWatch &) = delete;

  // Driver thread. Records one failure of `source` (0..sources-1). False: the
  // slot was full or `source` is out of range; the failure is lost and counted.
  bool report(uint32_t source);
  uint32_t sources() const { return static_cast<uint32_t>(slots_.size()); }

private:
  struct Slot {
    bool pending = false;  // a failure the watchdog has not written yet
    uint64_t lost = 0;     // failures that found the slot full; `report` only
    uint64_t seen = 0;     // the watchdog's copy of `lost` already accounted
  };
  void run();
  void pass();  // the watchdog: account losses, write pending records

  EventBus &bus_;
  std::vector<Slot> slots_;
  uint64_t lost_out_of_range_ = 0;  // `report` with a bad source; under mu_
  uint64_t seen_out_of_range_ = 0;
  std::mutex mu_;
  std::condition_variable cv_;
  bool work_ = false;
  bool stop_ = false;
  std::thread thread_;
};

} // namespace plugin_host
} // namespace tnd
