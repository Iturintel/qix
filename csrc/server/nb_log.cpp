#include "csrc/server/nb_log.h"

#include <chrono>

namespace tnd {
namespace server {

// The consumer holds its own shared_ptr to this, so a detached consumer stuck in the sink never
// touches freed memory after the NonBlockingLog is gone.
struct NonBlockingLog::State {
  Sink sink;
  std::vector<std::string> slots;
  std::atomic<size_t> head{0}; // next slot the consumer reads
  std::atomic<size_t> tail{0}; // next slot the producer writes
  std::atomic<bool> stop{false};
  std::atomic<bool> done{false};
  unsigned poll_ms = 100;
  std::shared_ptr<std::atomic<uint64_t>> dropped;
};

NonBlockingLog::NonBlockingLog(Sink sink, size_t capacity, unsigned poll_ms)
    : st_(std::make_shared<State>()), dropped_(std::make_shared<std::atomic<uint64_t>>(0)) {
  st_->sink = std::move(sink);
  st_->slots.resize(capacity < 2 ? 2 : capacity);
  st_->poll_ms = poll_ms == 0 ? 1 : poll_ms;
  st_->dropped = dropped_;
  std::shared_ptr<State> st = st_;
  worker_ = std::thread([st] {
    const size_t n = st->slots.size();
    for (;;) {
      bool any = false;
      for (;;) {
        const size_t h = st->head.load(std::memory_order_relaxed);
        if (h == st->tail.load(std::memory_order_acquire))
          break;
        std::string line = std::move(st->slots[h % n]);
        st->head.store(h + 1, std::memory_order_release); // free the slot before the (slow) sink call
        st->sink(line);
        any = true;
      }
      if (st->stop.load(std::memory_order_acquire) && !any &&
          st->head.load(std::memory_order_relaxed) == st->tail.load(std::memory_order_acquire))
        break;
      std::this_thread::sleep_for(std::chrono::milliseconds(st->poll_ms));
    }
    st->done.store(true, std::memory_order_release);
  });
}

NonBlockingLog::~NonBlockingLog() {
  st_->stop.store(true, std::memory_order_release);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kShutdownWaitMs);
  while (!st_->done.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  if (st_->done.load(std::memory_order_acquire))
    worker_.join();
  else
    worker_.detach(); // the sink is stuck; the process is shutting down anyway
}

bool NonBlockingLog::push(std::string line) {
  const size_t n = st_->slots.size();
  const size_t t = st_->tail.load(std::memory_order_relaxed);
  if (t - st_->head.load(std::memory_order_acquire) >= n) {
    dropped_->fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  st_->slots[t % n] = std::move(line);
  st_->tail.store(t + 1, std::memory_order_release);
  return true;
}

} // namespace server
} // namespace tnd
