// A log hand-off that cannot block its caller.
//
// The ServeLoop driver thread produces responses, so it must never wait on stderr: if the process that
// reads our stderr stops draining the pipe, a write blocks once the 64 KiB pipe buffer is full. The
// driver pushes each line here instead. push() is wait-free: it writes into a fixed ring and returns.
// A separate thread takes lines out and calls the sink, and that thread is the only one a stuck sink
// can stop. A full ring drops the new line and counts it; it never waits.
//
// One producer thread, one consumer thread (the one this class owns).
#ifndef TND_SERVER_NB_LOG_H
#define TND_SERVER_NB_LOG_H

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace tnd {
namespace server {

class NonBlockingLog {
public:
  using Sink = std::function<void(const std::string &)>;
  // `capacity` slots; the consumer wakes every `poll_ms` milliseconds.
  explicit NonBlockingLog(Sink sink, size_t capacity = 64, unsigned poll_ms = 100);
  // Stops the consumer. A sink that never returns cannot hang the destructor: it waits up to
  // `shutdown_wait_ms`, then detaches the consumer and returns.
  ~NonBlockingLog();
  NonBlockingLog(const NonBlockingLog &) = delete;
  NonBlockingLog &operator=(const NonBlockingLog &) = delete;

  // Never blocks. Returns false (and counts a drop) when the ring is full.
  bool push(std::string line);
  uint64_t dropped() const { return dropped_->load(std::memory_order_relaxed); }

  static constexpr unsigned kShutdownWaitMs = 1000;

private:
  struct State; // shared with the consumer thread, which may outlive this object if the sink is stuck
  std::shared_ptr<State> st_;
  std::shared_ptr<std::atomic<uint64_t>> dropped_;
  std::thread worker_;
};

} // namespace server
} // namespace tnd

#endif // TND_SERVER_NB_LOG_H
