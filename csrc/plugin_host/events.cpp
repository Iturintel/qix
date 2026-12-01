// events.cpp -- the EVENTS builtin. See events.h.
#include "csrc/plugin_host/events.h"

#include "csrc/plugin_host/plugin_host.h"

#include <time.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <thread>

namespace tnd {
namespace plugin_host {

namespace {
uint64_t mono_ns() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}
// The classes of the no-loss queue, in the order `pump` hands them to `drain`.
const uint32_t kShareClasses[] = {TND_EV_SECURITY, TND_EV_ADMIN, TND_EV_USAGE, TND_EV_FAULT};
} // namespace

EventBus &EventBus::get() {
  static EventBus bus;
  return bus;
}

size_t EventBus::load_time_share() {
  const size_t threads = std::thread::hardware_concurrency();
  return threads > 0 ? threads : 1;
}

void EventBus::Share::resize(size_t n) {
  // Never below the places in use: a record already taken keeps its place.
  const size_t want = std::max(n, held);
  std::vector<tnd_event> next(want);
  for (size_t i = 0; i < queued; ++i) next[i] = slots[(head + i) % cap];
  slots.swap(next);
  cap = want;
  head = 0;
}

void EventBus::Share::push(const tnd_event &e) {
  slots[(head + queued) % cap] = e;
  ++queued;
}

tnd_event EventBus::Share::pop() {
  const tnd_event e = slots[head];
  head = (head + 1) % cap;
  --queued;
  return e;
}

EventBus::Share *EventBus::share_of(uint32_t cls) {
  return cls < TND_EV_N_CLASSES && TND_EV_CLASS_QUEUE(cls) == TND_EV_QUEUE_NO_LOSS ? &shares_[cls]
                                                                                   : nullptr;
}

void EventBus::attach(const tnd_events_v1 *prov, void *ctx) {
  const bool live = prov != nullptr && prov->drain != nullptr;
  {
    // pump_mu_ first: a drain in flight ends before the provider changes.
    std::lock_guard<std::mutex> one(pump_mu_);
    std::lock_guard<std::mutex> lk(mu_);
    prov_ = prov;
    ctx_ = ctx;
    period_ = 1;
    const uint32_t mask = live ? prov->subscribe_mask : 0u;
    mask_.store(mask, std::memory_order_relaxed);
    for (uint32_t c = 0; c < TND_EV_N_CLASSES; ++c) {
      shares_[c] = Share{};
      seq_[c].store(0, std::memory_order_relaxed);
      dropped_[c].store(0, std::memory_order_relaxed);
    }
    for (uint32_t c : {static_cast<uint32_t>(TND_EV_SECURITY), static_cast<uint32_t>(TND_EV_ADMIN)})
      if ((mask & TND_EV_SUBSCRIBE(c)) != 0) shares_[c].resize(load_time_share());
    lossy_.slots.clear();
    lossy_.head = lossy_.tail = 0;
  }
  room_.notify_all();  // a writer blocked on the old provider returns
}

void EventBus::size(const EventsSizing &s) {
  if (prov_ == nullptr || mask_.load(std::memory_order_relaxed) == 0) return;
  const uint32_t asked = prov_->drain_period_steps;
  const uint32_t used = tnd_events_drain_period_used(asked, s.waiting_queue_cap, s.admit_cap_per_step);
  if (used == 0) {
    // The loader refuses such a provider at load; this is the same rule for a
    // table that reached the bus another way. Nothing is sized from a period of 0.
    std::fprintf(stderr, "[TND-EVENTS] provider refused: drain_period_steps is 0, and the period "
                         "is at least 1 step; no event is written\n");
    attach(nullptr, nullptr);
    return;
  }
  size_t caps[TND_EV_N_CLASSES] = {};
  caps[TND_EV_SECURITY] = s.http_threads;
  caps[TND_EV_ADMIN] = s.http_threads;
  caps[TND_EV_USAGE] = (static_cast<size_t>(s.row_cap) + s.waiting_queue_cap) +
                       static_cast<size_t>(s.admit_cap_per_step) * used;
  caps[TND_EV_FAULT] = 2 * static_cast<size_t>(s.fault_sources);
  const size_t lossy = on(TND_EV_OPERATIONS)
                           ? (static_cast<size_t>(s.admit_cap_per_step) + 4 * static_cast<size_t>(s.row_cap)) * used
                           : 0;
  {
    std::lock_guard<std::mutex> one(pump_mu_);
    std::lock_guard<std::mutex> lk(mu_);
    period_ = used;
    for (uint32_t c : kShareClasses) {
      if (!on(c)) caps[c] = 0;
      shares_[c].resize(caps[c]);
      caps[c] = shares_[c].cap;
    }
    lossy_.slots.assign(lossy, tnd_event{});
    lossy_.head = lossy_.tail = 0;
  }
  room_.notify_all();
  std::fprintf(stderr,
               "[TND-EVENTS] drain period asked %u steps, used %u (cap ceil(waiting %u / admit %u), "
               "UNMEASURED); lossy ring %zu records = (admit %u + 4 x rows %u) x period; no-loss "
               "shares: SECURITY %zu, ADMIN %zu (one per HTTP thread, %u), USAGE %zu = (rows %u + "
               "waiting %u) + admit %u x period, FAULT %zu = 2 x %u ranks and GPUs; a class with no "
               "subscriber has 0; derived, UNMEASURED\n",
               asked, used, s.waiting_queue_cap, s.admit_cap_per_step, lossy, s.admit_cap_per_step,
               s.row_cap, caps[TND_EV_SECURITY], caps[TND_EV_ADMIN], s.http_threads,
               caps[TND_EV_USAGE], s.row_cap, s.waiting_queue_cap, s.admit_cap_per_step,
               caps[TND_EV_FAULT], s.fault_sources);
}

size_t EventBus::share_capacity(uint32_t cls) {
  std::lock_guard<std::mutex> lk(mu_);
  const Share *sh = share_of(cls);
  return sh != nullptr ? sh->cap : 0;
}

void EventBus::set_share_capacity(uint32_t cls, size_t n) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    Share *sh = share_of(cls);
    if (sh == nullptr) return;
    sh->resize(n);
  }
  room_.notify_all();  // more room, or a share of 0 that ends every wait
}

bool EventBus::Ring::push(const tnd_event &e) {
  const size_t cap = slots.size();
  const size_t t = tail.load(std::memory_order_relaxed);
  if (cap == 0 || t - head.load(std::memory_order_acquire) >= cap) return false;
  slots[t % cap] = e;
  tail.store(t + 1, std::memory_order_release);
  return true;
}

bool EventBus::Ring::pop(tnd_event *e) {
  const size_t cap = slots.size();
  const size_t h = head.load(std::memory_order_relaxed);
  if (cap == 0 || h == tail.load(std::memory_order_acquire)) return false;
  *e = slots[h % cap];
  head.store(h + 1, std::memory_order_release);
  return true;
}

tnd_event EventBus::make(uint32_t kind, uint64_t req_id, uint64_t tenant_id, uint64_t ts_ns,
                         const void *payload, size_t n) {
  tnd_event e{};
  const uint32_t cls = TND_EV_CLASS(kind);
  e.kind = kind;
  e.seq = seq_[cls < TND_EV_N_CLASSES ? cls : 0].fetch_add(1, std::memory_order_relaxed);
  e.req_id = req_id;
  e.tenant_id = tenant_id;
  e.ts_ns = ts_ns;
  if (payload != nullptr && n > 0) std::memcpy(e.payload, payload, std::min<size_t>(n, sizeof e.payload));
  return e;
}

void EventBus::op(uint32_t kind, uint64_t req_id, uint64_t tenant_id, uint64_t ts_ns,
                  const void *payload, size_t n) {
  const uint32_t cls = TND_EV_CLASS(kind);
  if (cls >= TND_EV_N_CLASSES || !on(cls)) return;
  // The driver thread writes the lossy ring's class and no other.
  if (!TND_EV_CLASS_ON_DRIVER_THREAD(cls)) return;
  writes_.fetch_add(1, std::memory_order_relaxed);
  if (!lossy_.push(make(kind, req_id, tenant_id, ts_ns, payload, n)))
    dropped_[cls].fetch_add(1, std::memory_order_relaxed);
}

bool EventBus::post(uint32_t kind, uint64_t req_id, uint64_t tenant_id, const void *payload,
                    size_t n) {
  const uint32_t cls = TND_EV_CLASS(kind);
  if (cls >= TND_EV_N_CLASSES || !on(cls)) return true;
  // A class has one queue and one way in: OPERATIONS goes through `op`, USAGE
  // through the place its request holds. Neither is written here.
  if (cls == TND_EV_USAGE || share_of(cls) == nullptr) return false;
  writes_.fetch_add(1, std::memory_order_relaxed);
  std::unique_lock<std::mutex> lk(mu_);
  Share &sh = shares_[cls];
  if (sh.held >= sh.cap) {
    // A share of 0 holds nothing, so no pump can ever make room: never wait on
    // it. A FAULT writer never waits at all (the supervisor and the watchdog
    // must keep running when the provider has stopped pumping).
    if (cls != TND_EV_FAULT && prov_ != nullptr && prov_->no_loss_overflow == TND_EV_OVERFLOW_BLOCK &&
        sh.cap > 0)
      room_.wait(lk, [this, cls, &sh] { return sh.held < sh.cap || sh.cap == 0 || !on(cls); });
    if (!on(cls)) return true;  // the provider detached while this writer waited
    if (sh.held >= sh.cap) {
      // Refused. The record takes its seq and counts as dropped, so the consumer
      // sees a gap and the drop count that `drain` carries.
      seq_[cls].fetch_add(1, std::memory_order_relaxed);
      dropped_[cls].fetch_add(1, std::memory_order_relaxed);
      return false;
    }
  }
  ++sh.held;
  sh.push(make(kind, req_id, tenant_id, mono_ns(), payload, n));
  return true;
}

EventBus::Place EventBus::usage_reserve() {
  if (!on(TND_EV_USAGE)) return Place::kNone;
  std::unique_lock<std::mutex> lk(mu_);
  Share &sh = shares_[TND_EV_USAGE];
  if (sh.held >= sh.cap) {
    if (prov_ != nullptr && prov_->no_loss_overflow == TND_EV_OVERFLOW_BLOCK && sh.cap > 0)
      room_.wait(lk, [this, &sh] { return sh.held < sh.cap || sh.cap == 0 || !on(TND_EV_USAGE); });
    if (!on(TND_EV_USAGE)) return Place::kNone;  // detached while waiting: nothing is owed
    // No record exists yet, so nothing is lost: no seq is used and no drop is
    // counted. Admission is the action that fails.
    if (sh.held >= sh.cap) return Place::kRefused;
  }
  ++sh.held;
  return Place::kHeld;
}

void EventBus::usage_give_back() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    Share &sh = shares_[TND_EV_USAGE];
    if (sh.held <= sh.queued) return;  // no reserved place is open (the provider changed)
    --sh.held;
  }
  room_.notify_all();
}

void EventBus::usage_write(uint64_t req_id, uint64_t tenant_id, const tnd_usage *usage) {
  if (!on(TND_EV_USAGE)) return;
  writes_.fetch_add(1, std::memory_order_relaxed);
  std::lock_guard<std::mutex> lk(mu_);
  Share &sh = shares_[TND_EV_USAGE];
  if (sh.held <= sh.queued) {
    // The request holds no place: the provider changed after it reserved one.
    // The record cannot be queued, so it is counted as lost.
    seq_[TND_EV_USAGE].fetch_add(1, std::memory_order_relaxed);
    dropped_[TND_EV_USAGE].fetch_add(1, std::memory_order_relaxed);
    return;
  }
  sh.push(make(TND_EV_USAGE_RECORD, req_id, tenant_id, mono_ns(), usage,
               usage != nullptr ? sizeof(tnd_usage) : 0));
}

void EventBus::lose_fault() {
  if (!on(TND_EV_FAULT)) return;
  seq_[TND_EV_FAULT].fetch_add(1, std::memory_order_relaxed);
  dropped_[TND_EV_FAULT].fetch_add(1, std::memory_order_relaxed);
}

size_t EventBus::pump(size_t max_events) {
  std::lock_guard<std::mutex> one(pump_mu_);
  if (prov_ == nullptr || prov_->drain == nullptr) return 0;
  // max_events == 0 means no bound (tnd_plugin.h, events_pump): the call delivers
  // every record queued when it starts. The counts are taken once, so a writer
  // that keeps writing cannot hold the provider's thread in this call. The batch
  // is bounded by the queues: the four shares plus the lossy ring.
  const bool all = max_events == 0;
  batch_.clear();
  size_t taken[TND_EV_N_CLASSES] = {};
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (uint32_t c : kShareClasses) {
      Share &sh = shares_[c];
      const size_t take = all ? sh.queued : std::min(max_events - batch_.size(), sh.queued);
      for (size_t i = 0; i < take; ++i) batch_.push_back(sh.pop());
      taken[c] = take;
    }
  }
  tnd_event e;
  size_t lossy_left = all ? lossy_.size() : max_events - batch_.size();
  while (lossy_left > 0 && lossy_.pop(&e)) {
    batch_.push_back(e);
    --lossy_left;
  }
  if (batch_.empty()) return 0;
  uint64_t dropped[TND_EV_N_CLASSES];
  for (size_t c = 0; c < TND_EV_N_CLASSES; ++c) dropped[c] = dropped_[c].load(std::memory_order_relaxed);
  // Plan P14 of the plugin host: count the provider call before making it. This
  // runs on the provider's own thread and only with a provider attached.
  tnd_ph_count_call(TND_KIND_EVENTS);
  // The stride is this build's sizeof(tnd_event); the provider steps by it
  // (tnd_event_at), so a later, wider record still reads.
  prov_->drain(ctx_, batch_.data(), batch_.size(), static_cast<uint32_t>(sizeof(tnd_event)), dropped,
               TND_EV_N_CLASSES);
  {
    // A place is free once drain has returned with its record.
    std::lock_guard<std::mutex> lk(mu_);
    for (uint32_t c : kShareClasses) shares_[c].held -= std::min(taken[c], shares_[c].held);
  }
  room_.notify_all();
  return batch_.size();
}

FaultWatch::FaultWatch(EventBus &bus, uint32_t sources) : bus_(bus), slots_(sources) {
  std::fprintf(stderr,
               "[TND-EVENTS] fault hand-off: %u slot(s), one per fault source of this process; "
               "a watchdog thread writes the FAULT records\n",
               sources);
  thread_ = std::thread(&FaultWatch::run, this);
}

FaultWatch::~FaultWatch() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

bool FaultWatch::report(uint32_t source) {
  bool kept = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (source >= slots_.size()) {
      ++lost_out_of_range_;
    } else if (slots_[source].pending) {
      ++slots_[source].lost;  // full: fail closed, never overwrite
    } else {
      slots_[source].pending = true;
      kept = true;
    }
    work_ = true;
  }
  cv_.notify_one();
  return kept;
}

void FaultWatch::run() {
  for (;;) {
    bool stopping = false;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [this] { return work_ || stop_; });
      work_ = false;
      stopping = stop_;
    }
    pass();
    if (stopping) return;
  }
}

void FaultWatch::pass() {
  // Copy and clear under the lock; post outside it, so `report` never waits on
  // a post. A FAULT post itself never waits (EventBus::post).
  uint64_t lost = 0;
  size_t records = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (Slot &s : slots_) {
      lost += s.lost - s.seen;
      s.seen = s.lost;
      if (s.pending) {
        ++records;
        s.pending = false;
      }
    }
    lost += lost_out_of_range_ - seen_out_of_range_;
    seen_out_of_range_ = lost_out_of_range_;
  }
  // Losses first: they happened while the slot held the failure written below
  // or one written before it.
  for (uint64_t i = 0; i < lost; ++i) bus_.lose_fault();
  // The payload is zero: the 56-byte fault record of D39 section 3.3 has no
  // struct in the v1.0 headers (events.h, TND_EV_FAULT_REPORT).
  for (size_t i = 0; i < records; ++i) (void)bus_.post(TND_EV_FAULT_REPORT, 0, 0, nullptr, 0);
}

} // namespace plugin_host
} // namespace tnd
