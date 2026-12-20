#ifndef TND_SERVER_SINK_H
#define TND_SERVER_SINK_H
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>
namespace tnd { namespace server {
// Why a request that stated an admission deadline (X-Request-Deadline-Ms) got
// no answer from the model. The driver fills it and hands it to the sink just
// before on_finish; the HTTP layer renders it as a 503 with Retry-After.
struct QueueRefusal {
  uint64_t deadline_ms = 0;     // the budget the client stated
  uint64_t waited_ms = 0;       // from the handler's start to the refusal
  uint64_t requests_ahead = 0;  // never-placed requests submitted before it
  uint64_t retry_after_ms = 0;  // see ServeLoop::expire_deadlines
  // Non-zero when ServeLoop::submit refused because the waiting requests fill
  // the KV pool; it is the number of requests then waiting. deadline_ms is then 0
  // unless the request stated one.
  uint64_t queue_cap = 0;
  // With queue_cap: the KV blocks the waiting requests need, this request's
  // own need, and the pool (GPU blocks + host tier slots) they were measured
  // against (ServeLoop::submit).
  uint64_t blocks_waiting = 0;
  uint64_t blocks_needed = 0;
  uint64_t blocks_held = 0;
};
// What a finished request's sink holds: the driver's last three calls
// (on_prompt_cache, on_usage, on_finish) and on_refused, read in one piece.
struct SinkFinal {
  std::string finish_reason;      // on_finish's argument
  uint64_t completion_tokens = 0; // on_usage's argument
  int64_t cached_tokens = -1;     // on_prompt_cache's argument; -1: never placed
  bool refused = false;           // on_refused ran
};
class RequestSink {
public:
  virtual ~RequestSink() = default;
  // The request waited past its stated deadline and was never placed. Called
  // at most once, just before on_finish(req_id, "queue_timeout").
  virtual void on_refused(uint64_t /*req_id*/, const QueueRefusal& /*r*/) {}
  virtual void on_delta(uint64_t req_id, const std::string& text) = 0;
  virtual void on_finish(uint64_t req_id, const std::string& finish_reason) = 0;
  // Authoritative count of tokens GENERATED for this request, reported by the
  // driver just before on_finish. This is NOT the number of on_delta calls:
  // the incremental detokenizer suppresses a delta whose bytes do not yet form
  // a stable UTF-8 prefix, so deltas <= tokens and the gap is content-
  // dependent. Anything that reports token counts must use this.
  virtual void on_usage(uint64_t /*req_id*/, uint64_t /*completion_tokens*/) {}
  // Prompt tokens served from the prefix cache: the request's
  // num_computed_tokens the first time the scheduler placed it (after the
  // prefix-cache fast-forward). Reported just before on_usage, and only for a
  // request the scheduler placed. Feeds usage.prompt_tokens_details.cached_tokens.
  virtual void on_prompt_cache(uint64_t /*req_id*/, uint64_t /*cached_tokens*/) {}
  virtual bool cancelled() const { return false; }
};
// Test/non-streaming accumulator.
class CollectingSink : public RequestSink {
public:
  std::vector<std::string> deltas; std::string finish_reason; bool done = false;
  uint64_t completion_tokens = 0;
  int64_t cached_tokens = -1; // -1: never placed, so unknown
  bool refused = false;       // on_refused ran; `refusal` says why
  QueueRefusal refusal;
  void on_refused(uint64_t, const QueueRefusal& r) override {
    std::lock_guard<std::mutex> lk(mu_);
    refused = true;
    refusal = r;
  }
  void on_usage(uint64_t, uint64_t n) override {
    std::lock_guard<std::mutex> lk(mu_);
    completion_tokens = n;
  }
  void on_prompt_cache(uint64_t, uint64_t n) override {
    std::lock_guard<std::mutex> lk(mu_);
    cached_tokens = static_cast<int64_t>(n);
  }
  void on_delta(uint64_t, const std::string& t) override {
    std::lock_guard<std::mutex> lk(mu_);
    deltas.push_back(t);
    cv_.notify_all();
  }
  void on_finish(uint64_t, const std::string& fr) override {
    std::lock_guard<std::mutex> lk(mu_);
    finish_reason = fr; done = true;
    cv_.notify_all();
  }
  // Block until on_finish has run, then return the concatenated text. Used by
  // the non-streaming HTTP path (the driver thread calls on_delta/on_finish).
  std::string wait_text() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [this] { return done; });
    std::string out;
    for (const auto& d : deltas) out += d;
    return out;
  }
  // A wait for on_finish that gives up after `wait`: true once on_finish has
  // run. The non-streaming HTTP path calls it in a loop and checks between
  // calls that its client is still connected, then calls wait_text().
  bool wait_done_for(std::chrono::milliseconds wait) {
    std::unique_lock<std::mutex> lk(mu_);
    return cv_.wait_for(lk, wait, [this] { return done; });
  }
  // The finished request's numbers. Call it only once wait_done_for has
  // returned true: on_finish is the driver's last call on a sink, so nothing
  // changes them afterwards. The copy is taken under the sink's mutex.
  SinkFinal final_state() {
    std::lock_guard<std::mutex> lk(mu_);
    return {finish_reason, completion_tokens, cached_tokens, refused};
  }
private:
  std::mutex mu_;
  std::condition_variable cv_;
};
// Streaming SSE sink. Thread-safe producer/consumer queue: the driver thread
// pushes deltas via on_delta / signals end via on_finish; the HTTP
// content-provider thread drains via next() until done.
class SseSink : public RequestSink {
public:
  void on_usage(uint64_t, uint64_t n) override {
    std::lock_guard<std::mutex> lk(mu_);
    completion_tokens_ = n;
  }
  // Valid once next() has reported done=true.
  uint64_t completion_tokens() {
    std::lock_guard<std::mutex> lk(mu_);
    return completion_tokens_;
  }
  void on_prompt_cache(uint64_t, uint64_t n) override {
    std::lock_guard<std::mutex> lk(mu_);
    cached_tokens_ = static_cast<int64_t>(n);
  }
  // Valid once next() has reported done=true; -1 when the request was never
  // placed by the scheduler.
  int64_t cached_tokens() {
    std::lock_guard<std::mutex> lk(mu_);
    return cached_tokens_;
  }
  void on_delta(uint64_t, const std::string& t) override {
    std::lock_guard<std::mutex> lk(mu_);
    pending_.push_back(t);
    cv_.notify_all();
  }
  void on_finish(uint64_t, const std::string& fr) override {
    std::lock_guard<std::mutex> lk(mu_);
    finished_ = true;
    finish_reason_ = fr;
    cv_.notify_all();
  }
  // Blocking drain. Returns true and sets out_delta when a text delta is
  // available; when the stream has finished and the queue is empty, sets
  // done=true, finish_reason, and returns false (no further deltas). A finished
  // sink with queued deltas keeps returning the deltas first, then the final
  // done=false call.
  bool next(std::string& out_delta, bool& done, std::string& finish_reason) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [this] { return !pending_.empty() || finished_; });
    if (!pending_.empty()) {
      out_delta = std::move(pending_.front());
      pending_.pop_front();
      done = false;
      return true;
    }
    // finished_ && pending_.empty()
    done = true;
    finish_reason = finish_reason_;
    return false;
  }
  void on_refused(uint64_t, const QueueRefusal& r) override {
    std::lock_guard<std::mutex> lk(mu_);
    refused_ = true;
    refusal_ = r;
  }
  // True when on_refused ran; `out` then holds its argument.
  bool refusal(QueueRefusal& out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (refused_) out = refusal_;
    return refused_;
  }
  // Wait up to `wait` for the first event and consume nothing: 1 = a delta is
  // queued, 0 = finished with none queued, -1 = nothing yet. A streaming
  // request that stated a deadline holds its response headers on this, so a
  // deadline that passes can still be answered with a 503 status.
  int peek_for(std::chrono::milliseconds wait) {
    std::unique_lock<std::mutex> lk(mu_);
    if (!cv_.wait_for(lk, wait, [this] { return !pending_.empty() || finished_; }))
      return -1;
    return pending_.empty() ? 0 : 1;
  }
  // next() that gives up after `wait`: 1 = a delta, 0 = finished (as next()
  // returning false), -1 = nothing yet. The HTTP provider uses the -1 to check
  // that its client is still connected while the request is queued or in
  // prefill, when no delta comes for a long time.
  int next_for(std::string& out_delta, bool& done, std::string& finish_reason,
               std::chrono::milliseconds wait) {
    {
      std::unique_lock<std::mutex> lk(mu_);
      if (!cv_.wait_for(lk, wait, [this] { return !pending_.empty() || finished_; })) {
        done = false;
        return -1;
      }
    }
    return next(out_delta, done, finish_reason) ? 1 : 0;
  }
  // Wait up to `wait` for on_finish and consume nothing: true once it has run.
  // Unlike peek_for, a queued delta does not end the wait.
  bool wait_done_for(std::chrono::milliseconds wait) {
    std::unique_lock<std::mutex> lk(mu_);
    return cv_.wait_for(lk, wait, [this] { return finished_; });
  }
  // The finished request's numbers; see CollectingSink::final_state.
  SinkFinal final_state() {
    std::lock_guard<std::mutex> lk(mu_);
    return {finish_reason_, completion_tokens_, cached_tokens_, refused_};
  }
private:
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::string> pending_;
  bool finished_ = false;
  std::string finish_reason_;
  uint64_t completion_tokens_ = 0;
  int64_t cached_tokens_ = -1;
  bool refused_ = false;
  QueueRefusal refusal_;
};
}} // namespace
#endif
