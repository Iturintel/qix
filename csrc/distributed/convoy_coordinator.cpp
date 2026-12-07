// ConvoyCoordinator implementation — see convoy_coordinator.h for the design
// contract. Host-only C++17 + POSIX sockets; no torch, no CUDA, no NCCL.

#include "csrc/distributed/convoy_coordinator.h"
#include "csrc/distributed/rank_bind.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace tnd {

namespace {

// ---------------------------------------------------------------------------
// Wire frames (native byte order — single-node deployment, plan §6.3).
// ---------------------------------------------------------------------------
constexpr uint32_t kConvoyMagic = 0x544E4331;  // "TNC1"
// Version 2 carries the row shape (ConvoyReport::shape, the response's
// group_multi_rows, kFlagHasSingle). A v1 peer would send zero there and read
// back a max it never agreed to, so versions never mix.
// Version 3 adds the agreed stop: report shape bit 30 (`leaving`) and response
// flag bit 3 (`group stop`). A v2 peer would read bit 30 as part of its row
// count, so versions still never mix (every rank runs one binary).
// Version 4 adds aligned admission: shape bit 28 (`wants_admit`)
// and bit 29 (`continues`), response flag bit 4 (`admit release`). The row
// count shrinks to bits 0-27; a v3 peer would read the new bits as rows.
// Version 5 adds the graph planner's answer (the C++ graph
// planner): the report grows to 40 B with max_ctx, the response to 56 B with
// plan_version, route, npieces and piece_rows. A v4 peer's version field is
// refused, whatever its frame length.
// Version 6 (the prompt-row bound) fills the two reserved
// words: the report's prompt_rows (this rank's memory bound on prompt rows,
// 0 = none) and the response's group_prompt_rows (the smallest bound over the
// ranks). The frame sizes stay 40 B and 56 B. A v5 peer sends 0 there and
// would never read the answer, so versions never mix.
// Version 7 adds the lockstep route: the
// report's shape splits its row count into n_multi_rows (bits 0-13) and
// n_context_rows (bits 14-27); the response carries the group's largest context
// count in the word v5 reserved (@50) and rank 0's route in flags bits 5-6. A v6
// peer would read the context bits as rows, so versions never mix.
// Version 7 also carries the heartbeat link (the EP
// liveness rule): ConvoyBeat / ConvoyBeatAck on a second connection per rank, and the
// reason, bound and wait on an error response. v7 is not on develop yet, so
// both land in one wire change.
constexpr uint32_t kConvoyVersion = 7;
constexpr uint32_t kBeatMagic = 0x544E4842;  // "TNHB"

struct ConvoyReport {
  uint32_t magic;
  uint32_t version;
  int64_t step_id;
  int32_t rank;
  int32_t T_r;
  int32_t n_prefill_rows;
  uint32_t shape;  // bits 0-13 n_multi_rows, bits 14-27 n_context_rows (v7),
                   // bit28 wants_admit, bit29 continues, bit30 leaving,
                   // bit31 has_single
  int32_t max_ctx;   // v5: this rank's deepest context this step
  int32_t prompt_rows;  // v6: this rank's memory bound on prompt rows (0 = none)
};
struct ConvoyResponse {
  uint32_t magic;
  uint32_t version;
  int64_t step_id;
  int32_t T_group;
  uint32_t flags;
  uint32_t error_code;
  int32_t group_multi_rows;
  // v5: rank 0's graph planner's answer (graphs::ConvoyPieces)
  uint32_t plan_version;
  uint8_t route;
  uint8_t npieces;
  uint16_t piece_rows[graphs::kConvoyPieces];
  uint16_t group_context_rows;  // v7: max over ranks of n_context_rows
  int32_t group_prompt_rows;  // v6: min over ranks of prompt_rows > 0 (0 = none)
};
// The heartbeat link's frames (see the header's wire section).
struct ConvoyBeat {
  uint32_t magic;       // kBeatMagic
  uint32_t version;
  int64_t step_id;      // the last step this rank's rendezvous completed (-1: none)
  int32_t rank;
  int32_t busy_ms;      // since that rendezvous returned (or the link opened)
  int32_t compile_ms;   // of busy_ms, with a compile in flight
  uint32_t progress;    // the low 32 bits of convoy_progress (its change counts)
  int32_t seed_ms;      // this rank's measured start-up warm (0 = none)
  int32_t beat_gap_ms;  // the longest gap between two beats this rank sent
};
struct ConvoyBeatAck {
  uint32_t magic;       // kBeatMagic
  uint32_t version;
  int64_t step_id;      // the newest step the coordinator completed (-1: none)
};
static_assert(sizeof(ConvoyBeat) == 40, "a beat is read like a report");
static_assert(sizeof(ConvoyBeatAck) == 16, "wire frame drift");
static_assert(sizeof(ConvoyReport) == 40, "wire frame drift");
static_assert(sizeof(ConvoyResponse) == 56, "wire frame drift");
static_assert(offsetof(ConvoyReport, max_ctx) == 32, "wire frame drift");
static_assert(offsetof(ConvoyResponse, plan_version) == 32, "wire frame drift");
static_assert(offsetof(ConvoyResponse, route) == 36, "wire frame drift");
static_assert(offsetof(ConvoyResponse, npieces) == 37, "wire frame drift");
static_assert(offsetof(ConvoyResponse, piece_rows) == 38, "wire frame drift");
static_assert(offsetof(ConvoyReport, prompt_rows) == 36, "wire frame drift");
static_assert(offsetof(ConvoyResponse, group_prompt_rows) == 52, "wire frame drift");
static_assert(offsetof(ConvoyResponse, group_context_rows) == 50, "wire frame drift");

constexpr uint32_t kFlagHasPrefill = 1u << 0;
constexpr uint32_t kFlagGroupIdle = 1u << 1;
constexpr uint32_t kFlagHasSingle = 1u << 2;
constexpr uint32_t kFlagGroupStop = 1u << 3;
constexpr uint32_t kFlagAdmitRelease = 1u << 4;
// v7: the lockstep route (kLockstepRoute*), two bits.
constexpr uint32_t kFlagRouteShift = 5;
constexpr uint32_t kFlagRouteMask = 3u << kFlagRouteShift;
constexpr uint32_t kShapeHasSingle = 1u << 31;
constexpr uint32_t kShapeLeaving = 1u << 30;
constexpr uint32_t kShapeContinues = 1u << 29;
constexpr uint32_t kShapeWantsAdmit = 1u << 28;
// v7: bits 0-13 the multi-token forwards, bits 14-27 the context forwards.
constexpr uint32_t kShapeCountMax = (1u << 14) - 1;  // 16,383
constexpr uint32_t kShapeMultiMask = kShapeCountMax;
constexpr uint32_t kShapeCtxShift = 14;
constexpr uint32_t kShapeCtxMask = kShapeCountMax << kShapeCtxShift;
uint32_t shape_count(int32_t n) {
  return static_cast<uint32_t>(std::min<int64_t>(std::max<int32_t>(n, 0), kShapeCountMax));
}
constexpr uint32_t kFlagError = 1u << 31;

[[noreturn]] void throw_errno(const char *what, int32_t rank) {
  throw std::runtime_error(std::string("tnd_convoy rank ") +
                           std::to_string(rank) + ": " + what +
                           " failed: " + std::strerror(errno));
}

// Full-buffer IO on blocking sockets. Returns bytes moved; short of n means
// the peer closed early or the SO_RCVTIMEO fired (EAGAIN/EWOULDBLOCK).
size_t read_full(int fd, void *buf, size_t n) {
  size_t got = 0;
  while (got < n) {
    const ssize_t r = ::recv(fd, static_cast<char *>(buf) + got, n - got, 0);
    if (r == 0) break;
    if (r < 0) {
      if (errno == EINTR) continue;
      return got;
    }
    got += static_cast<size_t>(r);
  }
  return got;
}

size_t write_full(int fd, const void *buf, size_t n) {
  size_t put = 0;
  while (put < n) {
#ifdef MSG_NOSIGNAL
    const int flags = MSG_NOSIGNAL;
#else
    const int flags = 0;  // macOS: SO_NOSIGPIPE is set on the socket instead
#endif
    const ssize_t r =
        ::send(fd, static_cast<const char *>(buf) + put, n - put, flags);
    if (r < 0) {
      if (errno == EINTR) continue;
      return put;
    }
    put += static_cast<size_t>(r);
  }
  return put;
}

void set_no_sigpipe(int fd) {
#if defined(SO_NOSIGPIPE)
  int one = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#else
  (void)fd;
#endif
}

// Force an accepted socket back to blocking mode. The listen socket is
// O_NONBLOCK (drain-until-EAGAIN accept loop) and on BSD/macOS the accepted
// fd INHERITS file-status flags (Linux does not propagate them) — without
// this, the server's report read gets an instant EAGAIN and a live rank is
// misread as a dead peer (the host-rig heisenbug, root-caused 2026-07-24).
void set_blocking(int fd) {
  const int fl = ::fcntl(fd, F_GETFL, 0);
  if (fl >= 0 && (fl & O_NONBLOCK)) ::fcntl(fd, F_SETFL, fl & ~O_NONBLOCK);
}

void set_recv_timeout(int fd, int32_t ms) {
  timeval tv{};
  tv.tv_sec = ms / 1000;
  tv.tv_usec = (ms % 1000) * 1000;
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
}

using clk = std::chrono::steady_clock;

int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             clk::now().time_since_epoch())
      .count();
}

int64_t ms_between(clk::time_point a, clk::time_point b) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count();
}

int32_t clamp_i32(int64_t v) {
  return static_cast<int32_t>(std::min<int64_t>(
      std::max<int64_t>(v, 0), std::numeric_limits<int32_t>::max()));
}

// The process-wide compile clock (convoy_compile_begin / _end / _ns).
std::mutex g_compile_mu;
int32_t g_compile_in_flight = 0;
int64_t g_compile_total_ns = 0;
int64_t g_compile_since_ns = 0;
// The progress ticks (convoy_progress_tick / convoy_progress).
std::atomic<uint64_t> g_progress_ticks{0};
// The step this process's last rendezvous completed (convoy_last_step).
std::atomic<int64_t> g_last_step{-1};

// The first AF_INET address of addr:port. The beat thread resolves on its own
// (the driver thread's cached endpoint is not shared across threads).
bool resolve_sin(const std::string &addr, int32_t port, sockaddr_in *out) {
  addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo *res = nullptr;
  const std::string port_str = std::to_string(port);
  if (::getaddrinfo(addr.c_str(), port_str.c_str(), &hints, &res) != 0 || res == nullptr)
    return false;
  *out = *reinterpret_cast<sockaddr_in *>(res->ai_addr);
  ::freeaddrinfo(res);
  return true;
}

// What an error response's reason code means, for the throw every rank makes.
std::string failure_text(uint32_t reason, int64_t waited_ms, int64_t bound_ms,
                         int32_t startup_ms) {
  switch (static_cast<ConvoyWait>(reason)) {
  case ConvoyWait::kNoLink:
    return "never connected to the convoy within the start-up budget of " +
           std::to_string(startup_ms) + " ms";
  case ConvoyWait::kClosed:
    return "closed its convoy connection (its process exited)";
  case ConvoyWait::kSilent:
    return "sent no heartbeat for " + std::to_string(waited_ms) +
           " ms (its silence window is " + std::to_string(bound_ms) +
           " ms: the process is alive but stopped)";
  case ConvoyWait::kDesync:
    return "is at another step (>1 edge desync)";
  case ConvoyWait::kBusyPastBound:
    return "was alive and making progress but busy in one step for " +
           std::to_string(waited_ms) + " ms, past the busy cap of " +
           std::to_string(bound_ms) + " ms";
  case ConvoyWait::kStalled:
    return "was alive but the round did not move for " + std::to_string(waited_ms) +
           " ms (no report arrived, and neither this rank nor any other the round "
           "waits for made progress), past the stall bound of " +
           std::to_string(bound_ms) +
           " ms (the longer of the start-up budget and 2 x the longer of the "
           "start-up warm and the slowest step)";
  case ConvoyWait::kWait:
    break;
  }
  return "did not report (dead or >1 edge desync)";
}

// One in-flight rendezvous round on the coordinator: the parked client fds +
// the running aggregates. A round completes when every rank reported; it
// fails when a missing rank's liveness verdict says so (convoy_wait_verdict)
// or on a parked peer's EOF/junk.
struct Round {
  int64_t step_id = 0;
  std::vector<char> have;         // [world]
  std::vector<int> fds;           // parked client fds, parallel to ranks
  std::vector<int32_t> ranks;     // reporting rank per parked fd
  int32_t n_reports = 0;
  int32_t t_max = 0;
  bool any_prefill = false;
  int32_t multi_max = 0;
  int32_t context_max = 0;    // v7: the most context forwards of any rank
  bool any_single = false;
  bool any_leaving = false;  // v3: some rank's driver is stopping
  int32_t n_wants = 0;        // v4: ranks with waiting requests
  bool any_continues = false; // v4: some rank reads again next step
  int32_t ctx_max = 0;        // v5: the deepest context of any rank
  int32_t prompt_min = 0;     // v6: the smallest prompt_rows > 0 (0 = none)
  clk::time_point started;    // the first report
  clk::time_point last_report;  // the newest report: a rank finished its step
  int64_t next_log_ms = 0;    // the wait at which the next progress line prints
  bool waited_live = false;   // a progress line printed: counted in the stats
  int32_t waited_rank = -1;   // the live rank that line named
};

// A connection the coordinator accepted whose first frame (a report, or a
// link's first beat; both 40 B) is still arriving.
struct PendingFrame {
  int fd = -1;
  ConvoyReport frame{};
  size_t got = 0;
  clk::time_point accepted;
  // The hook that accepted it (ChannelHook::accepted_with_tag): with a
  // provider, the one whose channel the dialler named, and the one that closes
  // it. nullptr: a provider is loaded and the dialler's 4-byte channel tag is
  // still arriving (`tag`, `tag_got`); no provider has run on the socket yet.
  distributed::ChannelHook *hook = nullptr;
  uint32_t tag = 0;
  size_t tag_got = 0;
};

// Read what has arrived of `p`'s first frame without blocking. Returns 1 when
// the frame is whole, 0 when more is to come, -1 when the peer closed or the
// socket failed.
int read_first_frame(PendingFrame &p) {
  while (p.got < sizeof(p.frame)) {
    const ssize_t r = ::recv(p.fd, reinterpret_cast<char *>(&p.frame) + p.got,
                             sizeof(p.frame) - p.got, MSG_DONTWAIT);
    if (r == 0)
      return -1;
    if (r < 0) {
      if (errno == EINTR) continue;
      return (errno == EAGAIN || errno == EWOULDBLOCK) ? 0 : -1;
    }
    p.got += static_cast<size_t>(r);
  }
  return 1;
}

// The coordinator's view of one rank's heartbeat link.
struct Link {
  int fd = -1;
  bool known = false;         // ever connected
  bool closed = false;        // connected, then closed
  clk::time_point last_beat{};
  int64_t gap_max_ms = 0;     // the longest gap measured between two beats
  ConvoyBeat beat{};
  // When this rank last made progress, as rank 0 saw it: its beat's progress
  // count or step changed (or the link opened).
  clk::time_point progress_at{};
};

} // namespace

// ---------------------------------------------------------------------------
// Liveness rules (pure) and the compile clock
// ---------------------------------------------------------------------------

const char *convoy_wait_name(ConvoyWait w) {
  switch (w) {
  case ConvoyWait::kWait: return "wait";
  case ConvoyWait::kNoLink: return "no_link";
  case ConvoyWait::kClosed: return "closed";
  case ConvoyWait::kSilent: return "silent";
  case ConvoyWait::kDesync: return "desync";
  case ConvoyWait::kBusyPastBound: return "busy_past_cap";
  case ConvoyWait::kStalled: return "stalled";
  }
  return "?";
}

ConvoyWait convoy_wait_verdict(const ConvoyWaitFacts &f) {
  if (f.link_closed)
    return ConvoyWait::kClosed;
  if (!f.link_known)
    return f.round_age_ms > f.startup_budget_ms ? ConvoyWait::kNoLink
                                                : ConvoyWait::kWait;
  if (f.silent_ms > f.silence_window_ms)
    return ConvoyWait::kSilent;
  // A rank cannot have completed the round that still waits for it. A beat
  // that names an EARLIER step than round_step - 1 is only late: a beat goes
  // out every kConvoyBeatMs, and fast rounds complete several in between.
  if (f.rank_step >= f.round_step)
    return ConvoyWait::kDesync;
  // A wedge: nobody the round waits for moved. The first rule (busy time
  // outside the rank's OWN compiles past 2 x the warm seed) charged a rank
  // blocked in an MoE exchange with its peers' compiles, and aborted a live
  // group at 21.9 s.
  if (f.group_idle_ms > f.bound_ms)
    return ConvoyWait::kStalled;
  const int64_t busy = f.rank_step < 0 ? f.round_age_ms : f.busy_ms;
  if (busy > f.cap_ms)
    return ConvoyWait::kBusyPastBound;
  return ConvoyWait::kWait;
}

int64_t convoy_stall_bound_ms(int64_t seed_ms, int64_t slowest_step_ms,
                              int64_t startup_budget_ms) {
  const int64_t base = seed_ms > 0 ? seed_ms : startup_budget_ms;
  return std::max<int64_t>(startup_budget_ms,
                           kConvoyLivenessMargin * std::max<int64_t>(base, slowest_step_ms));
}

int64_t convoy_busy_cap_ms(int64_t cap_ms, int64_t stall_bound_ms) {
  return std::max<int64_t>(cap_ms, stall_bound_ms);
}

int64_t convoy_silence_window_ms(int64_t beat_ms, int64_t largest_gap_ms) {
  return kConvoyLivenessMargin * std::max<int64_t>(beat_ms, largest_gap_ms);
}

int64_t convoy_unanswered_ms(ConvoyAckWatch &w, int64_t now_ns,
                             int64_t unacked_since_ns, int64_t last_sent_ns,
                             int64_t beat_ns) {
  const int64_t prev = w.last_wake_ns;
  w.last_wake_ns = now_ns;
  // No beat waits for an answer (or the beat thread wrote after this clock
  // read: nothing to count yet).
  if (unacked_since_ns <= 0 || unacked_since_ns > now_ns) {
    w.since_ns = 0;
    w.counted_ns = 0;
    return 0;
  }
  if (unacked_since_ns != w.since_ns) {  // a new beat waits: count it afresh
    w.since_ns = unacked_since_ns;
    w.counted_ns = 0;
  }
  // This wake counts the part of [previous wake, now] after the beat went out,
  // and at most one beat period: anything longer was a stop of this process.
  const int64_t from = std::max(prev, unacked_since_ns);
  w.counted_ns += std::min(std::max<int64_t>(now_ns - from, 0), beat_ns);
  // Only while later beats kept going out (the beat thread reads the acks).
  const int64_t sent_span =
      std::max<int64_t>(last_sent_ns - unacked_since_ns, 0) + beat_ns;
  return std::min(w.counted_ns, sent_span) / 1000000;
}

void convoy_progress_tick() { g_progress_ticks.fetch_add(1, std::memory_order_relaxed); }

uint64_t convoy_progress() {
  return g_progress_ticks.load(std::memory_order_relaxed) +
         static_cast<uint64_t>(convoy_compile_ns() / 1000000);
}

void convoy_compile_begin() {
  convoy_progress_tick();
  std::lock_guard<std::mutex> lk(g_compile_mu);
  if (g_compile_in_flight++ == 0)
    g_compile_since_ns = now_ns();
}

void convoy_compile_end() {
  convoy_progress_tick();
  std::lock_guard<std::mutex> lk(g_compile_mu);
  if (g_compile_in_flight <= 0)
    return;  // an end without a begin (a hook installed mid-compile)
  if (--g_compile_in_flight == 0)
    g_compile_total_ns += now_ns() - g_compile_since_ns;
}

int64_t convoy_compile_ns(int32_t *in_flight) {
  std::lock_guard<std::mutex> lk(g_compile_mu);
  if (in_flight != nullptr)
    *in_flight = g_compile_in_flight;
  return g_compile_total_ns +
         (g_compile_in_flight > 0 ? now_ns() - g_compile_since_ns : 0);
}

int64_t convoy_last_step() { return g_last_step.load(std::memory_order_relaxed); }

ConvoyCoordinator::ConvoyCoordinator(ConvoyConfig cfg)
    : cfg_(std::move(cfg)),
      hook_(distributed::RankChannel::kEpConvoy, cfg_.rank),
      beat_hook_(distributed::RankChannel::kEpHeartbeat, cfg_.rank) {
  if (cfg_.world_size < 1 || cfg_.rank < 0 || cfg_.rank >= cfg_.world_size) {
    throw std::runtime_error(
        "tnd_convoy: invalid (world_size=" + std::to_string(cfg_.world_size) +
        ", rank=" + std::to_string(cfg_.rank) + ")");
  }
  if (cfg_.timeout_ms < 100) {
    throw std::runtime_error("tnd_convoy: timeout_ms " +
                             std::to_string(cfg_.timeout_ms) +
                             " too small (< 100ms) — would abort on jitter");
  }
  // Bucket list: ascending, positive, deduped (decode-only quantization set).
  auto &b = cfg_.graph_buckets;
  b.erase(std::remove_if(b.begin(), b.end(),
                         [](int32_t v) { return v <= 0; }),
          b.end());
  std::sort(b.begin(), b.end());
  b.erase(std::unique(b.begin(), b.end()), b.end());
  if (b.empty()) {
    throw std::runtime_error("tnd_convoy: empty graph bucket list");
  }

  resolved_addr_ = cfg_.master_addr;
  if (resolved_addr_.empty()) {
    const char *addr = std::getenv("MASTER_ADDR");
    resolved_addr_ =
        (addr && addr[0] != '\0') ? std::string(addr) : std::string("127.0.0.1");
  }
  resolved_port_ = cfg_.port;
  if (resolved_port_ == 0) {
    const char *own = std::getenv("TND_EP_CONVOY_PORT");
    if (own && own[0] != '\0') {
      resolved_port_ = std::atoi(own);
    } else {
      const char *master = std::getenv("MASTER_PORT");
      resolved_port_ = (master && master[0] != '\0') ? std::atoi(master) + 2
                                                     : 29502;
    }
  }
  if (resolved_port_ < 1 || resolved_port_ > 65535) {
    throw std::runtime_error(
        "tnd_convoy: port " + std::to_string(resolved_port_) +
        " out of range (TND_EP_CONVOY_PORT / MASTER_PORT+2)");
  }

  if (cfg_.rank == 0) {
    // Bind + listen in the ctor so a port collision fails the process at
    // startup, not at the first step edge (loud, composition rule 6).
    const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) throw_errno("socket", cfg_.rank);
    int one = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    // The address the peers dial, not every interface (rank_bind.h).
    std::string bound;
    if (distributed::bind_rank_listener(lfd, resolved_addr_, resolved_port_, "tnd_convoy rank-0 coordinator", &bound) < 0) {
      ::close(lfd);
      throw_errno(
          ("bind " + bound + ":" + std::to_string(resolved_port_)).c_str(), cfg_.rank);
    }
    // Backlog: one in-flight connection per rank, plus reconnect slack.
    if (::listen(lfd, 2 * cfg_.world_size + 8) < 0) {
      ::close(lfd);
      throw_errno("listen", cfg_.rank);
    }
    // Nonblocking: the acceptor drains every pending connection per poll tick
    // and must see EAGAIN instead of blocking on an empty queue.
    {
      const int fl = ::fcntl(lfd, F_GETFL, 0);
      if (fl < 0 || ::fcntl(lfd, F_SETFL, fl | O_NONBLOCK) < 0) {
        ::close(lfd);
        throw_errno("fcntl(O_NONBLOCK)", cfg_.rank);
      }
    }
    listen_fd_ = lfd;
    server_thread_ = std::thread(&ConvoyCoordinator::server_main_, this);
  }
  // Every rank, rank 0 included (over loopback): the heartbeat link. Busy time
  // before the first rendezvous counts from here.
  last_return_ns_.store(now_ns(), std::memory_order_relaxed);
  compile_ns_at_return_.store(convoy_compile_ns(), std::memory_order_relaxed);
  beat_thread_ = std::thread(&ConvoyCoordinator::beat_main_, this);
  std::fprintf(stderr,
               "[TND-ENGAGE][core] tnd_convoy rank %d/%d: coordinator "
               "%s:%d (MASTER_ADDR/MASTER_PORT env, +2 port; "
               "TND_EP_CONVOY_PORT overrides; start-up budget %dms, idle %dms; "
               "a heartbeat every %dms; a busy rank is waited for while a rank "
               "the round waits for makes progress, up to %dms; no progress "
               "fails the round past max(the start-up budget, %dx the longer of "
               "the start-up warm and the slowest step))\n",
               cfg_.rank, cfg_.world_size, resolved_addr_.c_str(),
               resolved_port_, cfg_.timeout_ms, cfg_.idle_poll_ms, kConvoyBeatMs,
               cfg_.busy_cap_ms, kConvoyLivenessMargin);
  std::fflush(stderr);
}

bool ConvoyCoordinator::enable_lockstep_route(int32_t static_max_tokens) {
  if (cfg_.rank != 0)
    return false;  // only rank 0's coordinator answers a round
  if (route_owner_ == nullptr) {
    route_owner_ = std::make_unique<LockstepRoutePrice>(static_max_tokens);
    route_price_.store(route_owner_.get(), std::memory_order_release);
  }
  return true;
}

ConvoyCoordinator::~ConvoyCoordinator() {
  // The beat thread first: its link closes as a process exit would close it.
  beat_stop_.store(true, std::memory_order_release);
  if (beat_thread_.joinable()) beat_thread_.join();
  // Signal first (the acceptor exits at its next 50ms sweep tick), then close
  // the listen fd, then join. Parked clients see EOF and abort their round —
  // correct during teardown (the group is going down together anyway).
  server_stop_.store(true, std::memory_order_release);
  if (listen_fd_ >= 0) {
    ::shutdown(listen_fd_, SHUT_RDWR);
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  if (server_thread_.joinable()) server_thread_.join();
}

// ---------------------------------------------------------------------------
// Client side
// ---------------------------------------------------------------------------

void ConvoyCoordinator::resolve_endpoint_() {
  if (server_sin_valid_) return;
  addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo *res = nullptr;
  const std::string port_str = std::to_string(resolved_port_);
  const int rc =
      ::getaddrinfo(resolved_addr_.c_str(), port_str.c_str(), &hints, &res);
  if (rc != 0 || res == nullptr) {
    throw std::runtime_error("tnd_convoy rank " + std::to_string(cfg_.rank) +
                             ": cannot resolve coordinator " + resolved_addr_ +
                             ":" + port_str + " (" +
                             (rc != 0 ? gai_strerror(rc) : "no AF_INET result") +
                             ")");
  }
  // The address rank 0 binds for this name, not the resolver's first one: a
  // name with two addresses must give the bind and the dial the same answer
  // (rank_bind.h, rank_pick_ipv4). Once per process.
  const bool have_addr = distributed::rank_dial_ipv4(resolved_addr_, res, &server_sin_);
  ::freeaddrinfo(res);
  if (!have_addr) {
    throw std::runtime_error("tnd_convoy rank " + std::to_string(cfg_.rank) + ": cannot resolve coordinator " +
                             resolved_addr_ + " (no AF_INET result)");
  }
  server_sin_valid_ = true;
}

ConvoyState ConvoyCoordinator::rendezvous(int64_t step_id, int32_t T_r,
                                          int32_t n_prefill_rows_r,
                                          int32_t n_multi_rows_r,
                                          bool has_single_r,
                                          bool leaving_r, bool wants_admit_r,
                                          bool continues_r, int32_t max_ctx_r,
                                          int32_t prompt_rows_r,
                                          int32_t n_context_rows_r) {
  if (T_r < 0 || n_prefill_rows_r < 0 || n_multi_rows_r < 0 || max_ctx_r < 0 ||
      prompt_rows_r < 0 || n_context_rows_r < 0 ||
      n_context_rows_r > n_multi_rows_r ||
      static_cast<uint32_t>(n_multi_rows_r) > kShapeMultiMask) {
    throw std::runtime_error("tnd_convoy rank " + std::to_string(cfg_.rank) +
                             ": bad report (T_r=" + std::to_string(T_r) +
                             ", n_prefill_rows=" +
                             std::to_string(n_prefill_rows_r) +
                             ", n_multi_rows=" +
                             std::to_string(n_multi_rows_r) +
                             ", n_context_rows=" +
                             std::to_string(n_context_rows_r) + ")");
  }
  if (expected_step_ >= 0 && step_id != expected_step_) {
    throw std::runtime_error(
        "tnd_convoy rank " + std::to_string(cfg_.rank) + ": step_id " +
        std::to_string(step_id) + " skips expected " +
        std::to_string(expected_step_) +
        " — every rank must rendezvous every edge (LOCKSTEP convoy bug)");
  }
  resolve_endpoint_();

  const auto deadline =
      clk::now() + std::chrono::milliseconds(cfg_.timeout_ms);
  const std::string port_str = std::to_string(resolved_port_);

  // Connect with retry (rank 0 may start later than this rank under any
  // launcher — the fetch_unique_id pattern from ep_nccl.cpp).
  int fd = -1;
  for (;;) {
    fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd >= 0) {
      set_no_sigpipe(fd);
      if (::connect(fd, reinterpret_cast<sockaddr *>(&server_sin_),
                    sizeof(server_sin_)) < 0) {
        ::close(fd);
        fd = -1;
      }
    }
    if (fd >= 0) break;
    if (clk::now() > deadline) {
      throw std::runtime_error(
          "tnd_convoy rank " + std::to_string(cfg_.rank) + " step " +
          std::to_string(step_id) +
          ": could not reach the convoy coordinator at " + resolved_addr_ +
          ":" + port_str + " within " + std::to_string(cfg_.timeout_ms) +
          "ms (check MASTER_ADDR/TND_EP_CONVOY_PORT and that all " +
          std::to_string(cfg_.world_size) + " ranks launched)");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }

  // CHANNEL_SECURITY: before the first byte. A refusal is a verdict,
  // so this does not go back into the retry loop above; the rank's step fails.
  // The listener also takes heartbeat links, so with a provider this first
  // names the channel (channel_hook.h, connected_tagged).
  if (!hook_.connected_tagged(&fd, 0)) {
    throw std::runtime_error(
        "tnd_convoy rank " + std::to_string(cfg_.rank) + " step " +
        std::to_string(step_id) +
        ": the channel_security provider refused the connection to the convoy "
        "coordinator at " + resolved_addr_ + ":" + port_str +
        " (fail closed, no retry; the provider's reason is in the line above)");
  }

  // The coordinator's error frame, naming the missing rank, is the primary
  // loud-abort signal (rule 6). This rank waits for the answer while its own
  // heartbeat link says the coordinator is alive (wait_answer_); the receive
  // timeout only bounds the read of a frame poll() already saw arrive.
  set_recv_timeout(fd, 2 * cfg_.timeout_ms);

  ConvoyReport req{};
  req.magic = kConvoyMagic;
  req.version = kConvoyVersion;
  req.step_id = step_id;
  req.rank = cfg_.rank;
  req.T_r = T_r;
  req.n_prefill_rows = n_prefill_rows_r;
  req.shape = shape_count(n_multi_rows_r) |
              (shape_count(n_context_rows_r) << kShapeCtxShift) |
              (has_single_r ? kShapeHasSingle : 0u) |
              (leaving_r ? kShapeLeaving : 0u) |
              (wants_admit_r ? kShapeWantsAdmit : 0u) |
              (continues_r ? kShapeContinues : 0u);
  req.max_ctx = max_ctx_r;
  req.prompt_rows = prompt_rows_r;

  ConvoyResponse resp{};
  bool io_ok = write_full(fd, &req, sizeof(req)) == sizeof(req);
  if (io_ok) {
    try {
      wait_answer_(fd, step_id, clk::now());
    } catch (...) {
      hook_.close_fd(fd);
      throw;
    }
    io_ok = read_full(fd, &resp, sizeof(resp)) == sizeof(resp);
  }
  hook_.close_fd(fd);
  if (!io_ok) {
    throw std::runtime_error(
        "tnd_convoy rank " + std::to_string(cfg_.rank) + " step " +
        std::to_string(step_id) +
        ": rendezvous exchange with the coordinator failed (timeout or "
        "coordinator died mid-round — the group aborts loudly, composition "
        "rule 6)");
  }
  if (resp.magic != kConvoyMagic || resp.version != kConvoyVersion ||
      resp.step_id != step_id) {
    throw std::runtime_error(
        "tnd_convoy rank " + std::to_string(cfg_.rank) + " step " +
        std::to_string(step_id) +
        ": protocol violation from the coordinator (magic/version/step echo "
        "mismatch)");
  }
  if (resp.flags & kFlagError) {
    const int64_t missing = static_cast<int64_t>(resp.error_code) - 1;
    // Error frames carry the reason in T_group, the bound in group_multi_rows
    // and the wait in group_prompt_rows (see the header's wire section).
    throw std::runtime_error(
        "tnd_convoy rank " + std::to_string(cfg_.rank) + " step " +
        std::to_string(step_id) + ": convoy round FAILED — rank " +
        (resp.error_code > 0 ? std::to_string(missing)
                             : std::string("<unknown>")) +
        " " +
        failure_text(static_cast<uint32_t>(std::max<int32_t>(resp.T_group, 0)),
                     resp.group_prompt_rows, resp.group_multi_rows,
                     cfg_.timeout_ms) +
        " (the group aborts loudly, composition rule 6)");
  }
  expected_step_ = step_id + 1;
  // The beat reports busy time from here, and the compile log names the step.
  last_step_.store(step_id, std::memory_order_relaxed);
  compile_ns_at_return_.store(convoy_compile_ns(), std::memory_order_relaxed);
  last_return_ns_.store(now_ns(), std::memory_order_relaxed);
  g_last_step.store(step_id, std::memory_order_relaxed);
  ConvoyState st;
  st.step_id = step_id;
  st.T_group = resp.T_group;
  st.group_has_prefill = (resp.flags & kFlagHasPrefill) != 0;
  st.group_idle = (resp.flags & kFlagGroupIdle) != 0;
  st.group_has_single = (resp.flags & kFlagHasSingle) != 0;
  st.group_multi_rows = resp.group_multi_rows;
  st.group_stop = (resp.flags & kFlagGroupStop) != 0;
  st.admit_release = (resp.flags & kFlagAdmitRelease) != 0;
  st.plan.version = resp.plan_version;
  st.plan.route = resp.route;
  st.plan.npieces = std::min<uint8_t>(resp.npieces, graphs::kConvoyPieces);
  for (int j = 0; j < graphs::kConvoyPieces; ++j)
    st.plan.rows[j] = resp.piece_rows[j];
  st.group_prompt_rows = std::max<int32_t>(0, resp.group_prompt_rows);
  st.group_context_rows = resp.group_context_rows;
  st.lockstep_route =
      static_cast<uint8_t>((resp.flags & kFlagRouteMask) >> kFlagRouteShift);
  return st;
}

void ConvoyCoordinator::wait_answer_(int fd, int64_t step_id, clk::time_point t0) {
  ConvoyAckWatch watch;
  watch.last_wake_ns = now_ns();
  const int64_t beat_ns = static_cast<int64_t>(kConvoyBeatMs) * 1000000;
  for (;;) {
    pollfd p{fd, POLLIN, 0};
    const int rc = ::poll(&p, 1, kConvoyBeatMs);
    if (rc > 0)
      return;  // the answer, or EOF: read_full tells them apart
    if (rc < 0 && errno != EINTR)
      return;  // read_full reports the failure
    const int st = link_state_.load(std::memory_order_acquire);
    const std::string where = "tnd_convoy rank " + std::to_string(cfg_.rank) +
                              " step " + std::to_string(step_id) + ": ";
    if (st == 2)
      throw std::runtime_error(
          where + "the coordinator closed this rank's heartbeat link while the "
                  "round was open (rank 0's process exited; the group aborts "
                  "loudly, composition rule 6)");
    if (st == 1) {
      // Silent only when one beat stayed unanswered for the window, counted
      // in time this process ran (convoy_unanswered_ms). The first version
      // took the newest send minus the newest ack. After a stop of this
      // process it paired a send made after the stop with an ack from before
      // it, and aborted a live group.
      const int64_t since = unacked_since_ns_.load(std::memory_order_acquire);
      const int64_t sent = last_sent_ns_.load(std::memory_order_acquire);
      const int64_t unanswered_ms =
          convoy_unanswered_ms(watch, now_ns(), since, sent, beat_ns);
      const int64_t window = convoy_silence_window_ms(
          kConvoyBeatMs, ack_gap_max_ns_.load(std::memory_order_acquire) / 1000000);
      if (unanswered_ms > window)
        throw std::runtime_error(
            where + "the coordinator answered no heartbeat for " +
            std::to_string(unanswered_ms) + " ms (window " +
            std::to_string(window) +
            " ms: rank 0 is alive but stopped; the group aborts loudly, "
            "composition rule 6)");
      continue;
    }
    // No link yet: the start-up budget, as before liveness existed.
    if (ms_between(t0, clk::now()) > 2 * static_cast<int64_t>(cfg_.timeout_ms))
      throw std::runtime_error(
          where + "no answer from the coordinator within " +
          std::to_string(2 * static_cast<int64_t>(cfg_.timeout_ms)) +
          " ms and no heartbeat link (the group aborts loudly, composition "
          "rule 6)");
  }
}

void ConvoyCoordinator::beat_main_() {
  const int64_t beat_ns = static_cast<int64_t>(kConvoyBeatMs) * 1000000;
  sockaddr_in sin{};
  bool have_sin = false;
  int fd = -1;
  char buf[4 * sizeof(ConvoyBeatAck)];
  size_t have = 0;
  int64_t next_beat = now_ns();
  int64_t last_send = 0;          // 0: no beat sent on this link yet
  int64_t send_gap_max_ns = 0;    // the longest gap between two beats sent
  while (!beat_stop_.load(std::memory_order_acquire)) {
    if (link_state_.load(std::memory_order_acquire) == 2) {
      // The coordinator closed the link: the group is going down. Never
      // reconnect; the open round, if any, fails on it (wait_answer_).
      std::this_thread::sleep_for(std::chrono::milliseconds(kConvoyBeatMs));
      continue;
    }
    if (fd < 0) {
      if (!have_sin)
        have_sin = resolve_sin(resolved_addr_, resolved_port_, &sin);
      if (have_sin) {
        fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd >= 0) {
          set_no_sigpipe(fd);
          if (::connect(fd, reinterpret_cast<sockaddr *>(&sin), sizeof(sin)) < 0) {
            ::close(fd);
            fd = -1;
          } else if (!beat_hook_.connected_tagged(&fd, 0)) {
            // CHANNEL_SECURITY, channel TND_CH_EP_HEARTBEAT: a
            // refusal is a verdict, not a transient error (the hook closed the
            // socket and logged why). The link is closed for good, so the open
            // round fails loudly on it (wait_answer_), as a refused round
            // socket fails its step. With a provider, the 4-byte channel tag
            // goes first (channel_hook.h); with none, nothing is added.
            link_state_.store(2, std::memory_order_release);
            continue;
          }
        }
      }
      if (fd < 0) {
        // Rank 0 may start later under any launcher (the round's own retry).
        std::this_thread::sleep_for(std::chrono::milliseconds(kConvoyBeatMs));
        continue;
      }
      int one = 1;
      ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
      const int64_t t = now_ns();
      last_ack_ns_.store(t, std::memory_order_release);
      last_sent_ns_.store(t, std::memory_order_release);
      unacked_since_ns_.store(0, std::memory_order_release);
      link_state_.store(1, std::memory_order_release);
      next_beat = t;
    }
    int64_t t = now_ns();
    if (t >= next_beat) {
      ConvoyBeat b{};
      b.magic = kBeatMagic;
      b.version = kConvoyVersion;
      b.step_id = last_step_.load(std::memory_order_relaxed);
      b.rank = cfg_.rank;
      b.busy_ms = clamp_i32((t - last_return_ns_.load(std::memory_order_relaxed)) / 1000000);
      const int64_t cns = convoy_compile_ns();
      b.compile_ms = clamp_i32(
          (cns - compile_ns_at_return_.load(std::memory_order_relaxed)) / 1000000);
      b.progress = static_cast<uint32_t>(cfg_.progress ? cfg_.progress() : convoy_progress());
      b.seed_ms = clamp_i32(seed_ms_.load(std::memory_order_relaxed));
      // A stall of this process (a CPU quota's throttle) shows here first;
      // the coordinator widens this rank's silence window by it.
      if (last_send > 0)
        send_gap_max_ns = std::max(send_gap_max_ns, t - last_send);
      b.beat_gap_ms = clamp_i32(send_gap_max_ns / 1000000);
      if (write_full(fd, &b, sizeof(b)) != sizeof(b)) {
        beat_hook_.close_fd(fd);
        fd = -1;
        link_state_.store(2, std::memory_order_release);
        continue;
      }
      beats_sent_.fetch_add(1, std::memory_order_relaxed);
      // The first beat since the newest ack starts the unanswered count. A
      // reader that pairs it with a stale last send only counts less
      // (convoy_unanswered_ms caps by the span of sends).
      if (unacked_since_ns_.load(std::memory_order_relaxed) == 0)
        unacked_since_ns_.store(t, std::memory_order_release);
      last_sent_ns_.store(t, std::memory_order_release);
      last_send = t;
      next_beat = t + beat_ns;
    }
    t = now_ns();
    const int wait_ms = static_cast<int>(
        std::max<int64_t>(1, (next_beat - t + 999999) / 1000000));
    pollfd p{fd, POLLIN, 0};
    const int rc = ::poll(&p, 1, wait_ms);
    if (rc <= 0)
      continue;
    const ssize_t r = ::recv(fd, buf + have, sizeof(buf) - have, 0);
    if (r < 0 && errno == EINTR)
      continue;
    if (r <= 0) {
      beat_hook_.close_fd(fd);
      fd = -1;
      link_state_.store(2, std::memory_order_release);
      continue;
    }
    have += static_cast<size_t>(r);
    while (have >= sizeof(ConvoyBeatAck)) {
      ConvoyBeatAck ack{};
      std::memcpy(&ack, buf, sizeof(ack));
      std::memmove(buf, buf + sizeof(ack), have - sizeof(ack));
      have -= sizeof(ack);
      if (ack.magic != kBeatMagic)
        continue;  // never sent; ignored rather than trusted
      const int64_t a = now_ns();
      const int64_t gap = a - last_ack_ns_.load(std::memory_order_relaxed);
      if (gap > ack_gap_max_ns_.load(std::memory_order_relaxed))
        ack_gap_max_ns_.store(gap, std::memory_order_release);
      last_ack_ns_.store(a, std::memory_order_release);
      unacked_since_ns_.store(0, std::memory_order_release);  // answered
    }
  }
  if (fd >= 0)
    beat_hook_.close_fd(fd);
}

ConvoyLivenessStats ConvoyCoordinator::liveness_stats() const {
  ConvoyLivenessStats s;
  s.rounds_waited = st_rounds_waited_.load(std::memory_order_acquire);
  s.longest_wait_ms = st_longest_wait_ms_.load(std::memory_order_acquire);
  s.longest_wait_rank = st_longest_wait_rank_.load(std::memory_order_acquire);
  s.longest_wait_step = st_longest_wait_step_.load(std::memory_order_acquire);
  s.seed_ms = st_seed_ms_.load(std::memory_order_acquire);
  s.slowest_step_ms = st_slowest_step_ms_.load(std::memory_order_acquire);
  s.bound_ms = convoy_stall_bound_ms(s.seed_ms, s.slowest_step_ms, cfg_.timeout_ms);
  s.cap_ms = convoy_busy_cap_ms(cfg_.busy_cap_ms, s.bound_ms);
  s.links_open = st_links_open_.load(std::memory_order_acquire);
  return s;
}

std::string ConvoyCoordinator::liveness_summary() const {
  char line[512];
  if (cfg_.rank == 0) {
    const ConvoyLivenessStats s = liveness_stats();
    std::snprintf(line, sizeof(line),
                  "EP convoy liveness rank 0: %lld round(s) waited on a live rank "
                  "past 2x the slowest step; longest wait %lld ms (rank %d, step "
                  "%lld); stall bound %lld ms = max(start-up budget %d ms, %d x "
                  "max(warm seed %lld ms%s, slowest step %lld ms)); busy cap %lld "
                  "ms; %d of %d heartbeat links open",
                  static_cast<long long>(s.rounds_waited),
                  static_cast<long long>(s.longest_wait_ms), s.longest_wait_rank,
                  static_cast<long long>(s.longest_wait_step),
                  static_cast<long long>(s.bound_ms), cfg_.timeout_ms,
                  kConvoyLivenessMargin, static_cast<long long>(s.seed_ms),
                  s.seed_ms > 0 ? "" : ", none: the start-up budget stands in",
                  static_cast<long long>(s.slowest_step_ms),
                  static_cast<long long>(s.cap_ms), s.links_open, cfg_.world_size);
  } else {
    std::snprintf(line, sizeof(line),
                  "EP convoy liveness rank %d: %lld heartbeat(s) sent, longest "
                  "gap between two acks %lld ms, link %s",
                  cfg_.rank, static_cast<long long>(beats_sent_.load()),
                  static_cast<long long>(ack_gap_max_ns_.load() / 1000000),
                  link_state_.load() == 1 ? "up"
                  : link_state_.load() == 2 ? "closed by the coordinator"
                                            : "never connected");
  }
  return line;
}

// ---------------------------------------------------------------------------
// Server side (rank 0)
// ---------------------------------------------------------------------------

void ConvoyCoordinator::server_main_() {
  const int32_t world = cfg_.world_size;
  // Capture the listen fd once: the dtor sets the member to -1 during
  // teardown, and poll() silently IGNORES negative fds (so reading the member
  // each tick would spin forever). The stop flag is the reliable exit signal
  // — closing a polled fd does not wake poll() on all platforms (macOS).
  const int lfd = listen_fd_;
  std::map<int64_t, Round> rounds;
  std::set<int64_t> dead_rounds;  // failed/completed steps (bounded window)
  // v3: the step at which the group agreed to stop (-1: still running). A
  // report for a later step gets the stop at once instead of a 30 s wait.
  int64_t stopped_at = -1;
  // v4 aligned admission: rounds the oldest held turn has waited
  // (convoy_align_release). Rounds complete in step order, so one counter
  // serves the whole group.
  int32_t align_hold_age = 0;
  // Liveness: one heartbeat link per
  // rank, the largest warm seed any rank reported, and the slowest step: the
  // longest gap between two completed rounds.
  std::vector<Link> links(static_cast<size_t>(world));
  int64_t seed_max_ms = 0;
  int64_t slowest_ms = 0;
  int64_t last_completed_step = -1;
  clk::time_point last_complete{};
  bool have_last_complete = false;
  // The longest gap between two passes of this loop: a stall of rank 0's own
  // process (a CPU quota's throttle) delays every beat it reads by as much.
  int64_t loop_gap_max_ms = 0;
  clk::time_point last_loop = clk::now();
  // Accepted connections whose first frame has not fully arrived. A peer
  // stopped between its connect and its send waits here; this loop never
  // blocks on it, because every parked rank needs this loop's acks to know
  // rank 0 is alive (wait_answer_).
  std::vector<PendingFrame> pending;
  auto count_open_links = [&] {
    int32_t n = 0;
    for (const Link &l : links) n += (l.fd >= 0) ? 1 : 0;
    st_links_open_.store(n, std::memory_order_release);
  };
  // A round that printed a wait line ends (completed or failed): keep the
  // longest such wait for the exit line.
  auto note_wait_end = [&](const Round &r, int32_t rank, clk::time_point t) {
    if (!r.waited_live)
      return;
    const int64_t w = ms_between(r.started, t);
    if (w > st_longest_wait_ms_.load(std::memory_order_relaxed)) {
      st_longest_wait_ms_.store(w, std::memory_order_release);
      st_longest_wait_rank_.store(rank >= 0 ? rank : r.waited_rank,
                                  std::memory_order_release);
      st_longest_wait_step_.store(r.step_id, std::memory_order_release);
    }
  };

  auto respond_all = [&](Round &r, uint32_t flags, int32_t T_group,
                         uint32_t error_code, int32_t group_multi_rows = 0,
                         const graphs::ConvoyPieces *plan = nullptr,
                         int32_t group_prompt_rows = 0,
                         int32_t group_context_rows = 0) {
    ConvoyResponse resp{};
    resp.magic = kConvoyMagic;
    resp.version = kConvoyVersion;
    resp.step_id = r.step_id;
    resp.T_group = T_group;
    resp.flags = flags;
    resp.error_code = error_code;
    resp.group_multi_rows = group_multi_rows;
    resp.group_prompt_rows = group_prompt_rows;
    resp.group_context_rows = static_cast<uint16_t>(
        std::min<int32_t>(std::max<int32_t>(group_context_rows, 0), 0xFFFF));
    if (plan != nullptr) {
      resp.plan_version = plan->version;
      resp.route = plan->route;
      resp.npieces = plan->npieces;
      for (int j = 0; j < graphs::kConvoyPieces; ++j)
        resp.piece_rows[j] = plan->rows[j];
    }
    for (int cfd : r.fds) {
      if (cfd < 0) continue;  // already torn down by the parked-fd sweep
      write_full(cfd, &resp, sizeof(resp));
      hook_.close_fd(cfd);
    }
    r.fds.clear();
  };

  // Fail a round loudly: name the missing rank, the reason, the wait and the
  // bound to every parked client, and log server-side. The group dies here,
  // never silently (rule 6). The error frame carries the reason in T_group,
  // the bound in group_multi_rows and the wait in group_prompt_rows.
  auto fail_round = [&](std::map<int64_t, Round>::iterator it,
                        int32_t missing_rank, ConvoyWait reason,
                        const std::string &why, int64_t waited_ms = 0,
                        int64_t bound_ms = 0) {
    Round &r = it->second;
    std::fprintf(stderr,
                 "tnd_convoy coordinator: step %lld FAILED — rank %d %s "
                 "[%s]; aborting %zu parked rank(s) (composition rule 6)\n",
                 static_cast<long long>(r.step_id), missing_rank, why.c_str(),
                 reason == ConvoyWait::kWait ? "shutdown" : convoy_wait_name(reason),
                 r.fds.size());
    std::fflush(stderr);
    note_wait_end(r, missing_rank, clk::now());
    respond_all(r, kFlagError, static_cast<int32_t>(reason),
                static_cast<uint32_t>(missing_rank + 1), clamp_i32(bound_ms),
                nullptr, clamp_i32(waited_ms));
    dead_rounds.insert(r.step_id);
    if (dead_rounds.size() > 64) dead_rounds.erase(dead_rounds.begin());
    rounds.erase(it);
  };

  // One beat on rank m's link: keep it, measure the gap, answer it.
  auto take_beat = [&](int32_t m, const ConvoyBeat &b, clk::time_point t) {
    Link &l = links[static_cast<size_t>(m)];
    if (l.known && !l.closed) {
      l.gap_max_ms = std::max(l.gap_max_ms, ms_between(l.last_beat, t));
      // Progress: the count moved (a compile, a tick) or a round completed.
      if (b.progress != l.beat.progress || b.step_id != l.beat.step_id)
        l.progress_at = t;
    }
    l.last_beat = t;
    l.beat = b;
    if (b.seed_ms > seed_max_ms) {
      seed_max_ms = b.seed_ms;
      st_seed_ms_.store(seed_max_ms, std::memory_order_release);
    }
    ConvoyBeatAck ack{};
    ack.magic = kBeatMagic;
    ack.version = kConvoyVersion;
    ack.step_id = last_completed_step;
    write_full(l.fd, &ack, sizeof(ack));
  };
  auto close_link = [&](int32_t m) {
    Link &l = links[static_cast<size_t>(m)];
    if (l.fd >= 0)
      beat_hook_.close_fd(l.fd);
    l.fd = -1;
    l.closed = true;
    count_open_links();
    std::fprintf(stderr,
                 "tnd_convoy coordinator: rank %d closed its heartbeat link (its "
                 "process exited or left the convoy); a round that waits for it "
                 "fails now\n",
                 m);
    std::fflush(stderr);
  };

  // The liveness facts about missing rank m for round r (convoy_wait_verdict).
  // `group_at`: the newest progress of any rank the round waits for.
  auto facts_for = [&](int32_t m, const Round &r, clk::time_point t,
                       int64_t bound, int64_t cap, clk::time_point group_at) {
    const Link &l = links[static_cast<size_t>(m)];
    ConvoyWaitFacts f;
    f.round_step = r.step_id;
    f.round_age_ms = ms_between(r.started, t);
    f.link_known = l.known;
    f.link_closed = l.closed;
    f.startup_budget_ms = cfg_.timeout_ms;
    f.bound_ms = bound;
    f.cap_ms = cap;
    f.group_idle_ms = std::max<int64_t>(ms_between(group_at, t), 0);
    if (l.known && !l.closed) {
      f.silent_ms = ms_between(l.last_beat, t);
      // Every stall measured on this link widens it: the gaps between beats
      // as they arrived, as the rank sent them, and between passes of this
      // loop.
      f.silence_window_ms = convoy_silence_window_ms(
          kConvoyBeatMs, std::max<int64_t>({l.gap_max_ms, l.beat.beat_gap_ms,
                                            loop_gap_max_ms}));
      f.rank_step = l.beat.step_id;
      // The beat measured busy time when it was sent; it grew since.
      f.busy_ms = l.beat.busy_ms + f.silent_ms;
      f.compile_ms = l.beat.compile_ms;
      f.idle_ms = std::max<int64_t>(ms_between(l.progress_at, t), 0);
    }
    return f;
  };
  auto verdict_text = [&](ConvoyWait v, const ConvoyWaitFacts &f, int32_t m) {
    switch (v) {
    case ConvoyWait::kNoLink:
      return "never connected within the start-up budget of " +
             std::to_string(f.startup_budget_ms) + " ms";
    case ConvoyWait::kClosed:
      return std::string("closed its convoy connection (its process exited)");
    case ConvoyWait::kSilent:
      return "sent no heartbeat for " + std::to_string(f.silent_ms) +
             " ms (silence window " + std::to_string(f.silence_window_ms) +
             " ms = 2 x the longest stall measured on its link)";
    case ConvoyWait::kDesync:
      return "is at step " + std::to_string(f.rank_step) +
             " (>1 edge desync: it cannot report step " +
             std::to_string(f.round_step) + " next)";
    case ConvoyWait::kBusyPastBound:
      return "was alive and making progress but busy in the step after " +
             std::to_string(f.rank_step) + " for " + std::to_string(f.busy_ms) +
             " ms, " + std::to_string(f.compile_ms) +
             " ms of it compiling, past the busy cap of " + std::to_string(f.cap_ms) +
             " ms";
    case ConvoyWait::kStalled:
      return "was alive but made no progress for " + std::to_string(f.idle_ms) +
             " ms in the step after " + std::to_string(f.rank_step) + " (busy " +
             std::to_string(f.busy_ms) + " ms, " + std::to_string(f.compile_ms) +
             " ms of it compiling), and the round did not move (no report, no "
             "progress by a rank it waits for) for " + std::to_string(f.group_idle_ms) +
             " ms, past the stall bound of " + std::to_string(f.bound_ms) +
             " ms (max(start-up budget " + std::to_string(f.startup_budget_ms) +
             " ms, 2 x max(warm seed " + std::to_string(seed_max_ms) +
             " ms, slowest step " + std::to_string(slowest_ms) + " ms)))";
    case ConvoyWait::kWait:
      break;
    }
    (void)m;
    return std::string("is alive");
  };

  while (!server_stop_.load(std::memory_order_acquire)) {
    // fd set: listen socket + every parked client (a parked client going
    // readable means EOF or protocol junk — its round can never complete).
    std::vector<pollfd> pfds;
    pfds.reserve(2 * world + 1);
    pfds.push_back({lfd, POLLIN, 0});
    std::vector<std::pair<int64_t, size_t>> parked;  // (step, fd index in round)
    for (auto &kv : rounds) {
      for (size_t i = 0; i < kv.second.fds.size(); ++i) {
        pfds.push_back({kv.second.fds[i], POLLIN, 0});
        parked.emplace_back(kv.first, i);
      }
    }
    // Then every open heartbeat link (its beats; EOF = the process exited).
    const size_t link0 = pfds.size();
    std::vector<int32_t> link_rank;
    for (int32_t m = 0; m < world; ++m) {
      if (links[static_cast<size_t>(m)].fd >= 0) {
        pfds.push_back({links[static_cast<size_t>(m)].fd, POLLIN, 0});
        link_rank.push_back(m);
      }
    }
    // Then every connection whose first frame is still arriving.
    const size_t pending0 = pfds.size();
    const size_t n_pending = pending.size();
    for (const PendingFrame &p : pending)
      pfds.push_back({p.fd, POLLIN, 0});

    const int rc = ::poll(pfds.data(), pfds.size(), kConvoyBeatMs /* sweep tick */);
    if (rc < 0) {
      if (errno == EINTR) continue;
      break;  // listen fd closed during teardown (EBADF) — exit the thread
    }

    const auto now = clk::now();
    loop_gap_max_ms = std::max(loop_gap_max_ms, ms_between(last_loop, now));
    last_loop = now;

    // Listen socket errored/closed (teardown path): exit the acceptor.
    if (pfds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) break;

    // 1. New connections. Each peer sends one 40 B frame as soon as it
    //    connects: a report, or its heartbeat link's first beat. The frame is
    //    read without blocking. A peer stopped between its connect and its
    //    send waits in `pending`; reading it inline (the first version, with a
    //    receive timeout of up to 5 s) stopped this loop, so it acked no beat
    //    and every parked rank read rank 0 as stopped.
    std::vector<PendingFrame> ready;  // whole first frames
    // Read what has arrived of `p`'s channel tag (provider only), then of its
    // first frame, without blocking. The tag read once blocked this loop for
    // up to 5 s, so a client that connected and sent nothing stopped every
    // heartbeat ack and each rank's silence window (2 x 50 ms beats) aborted
    // the group. Returns as read_first_frame; -2 when the provider or the tag
    // dropped the peer (the hook closed the socket and logged why).
    auto advance = [&](PendingFrame &p) -> int {
      if (p.hook == nullptr) {
        const int t = distributed::ChannelHook::read_tag_some(p.fd, &p.tag, &p.tag_got);
        if (t <= 0) return t;
        p.hook = hook_.accepted_with_tag(&p.fd, &beat_hook_, p.tag);
        if (p.hook == nullptr) return -2;
      }
      return read_first_frame(p);
    };
    // 1a. Connections from earlier passes (those polled in this one).
    {
      size_t keep = 0;
      for (size_t pi = 0; pi < pending.size(); ++pi) {
        PendingFrame &p = pending[pi];
        int state = 0;
        if (pi < n_pending && pfds[pending0 + pi].revents != 0)
          state = advance(p);
        // One deadline for the tag and the frame: one dialler sends them back
        // to back, and neither read holds this loop, so the deadline only
        // bounds how long a silent socket stays open.
        if (state == 0 && ms_between(p.accepted, now) > cfg_.timeout_ms) {
          if (p.hook == nullptr)
            std::fprintf(stderr,
                         "tnd_convoy coordinator: a connection sent %zu of its "
                         "%zu B channel tag in %d ms — dropping it; a round "
                         "that waits for its rank names it missing\n",
                         p.tag_got, sizeof(p.tag), cfg_.timeout_ms);
          else
            std::fprintf(stderr,
                         "tnd_convoy coordinator: a connection sent %zu of its "
                         "first %zu B in %d ms — dropping it; a round that waits "
                         "for its rank names it missing\n",
                         p.got, sizeof(p.frame), cfg_.timeout_ms);
          std::fflush(stderr);
          state = -1;
        }
        if (state > 0)
          ready.push_back(p);
        else if (state == -1)
          // A peer that died before its frame: as before. Untagged: no
          // provider session exists, so `hook_` closes it.
          (p.hook != nullptr ? p.hook : &hook_)->close_fd(p.fd);
        else if (state < 0) {
          // -2: the hook closed it and logged why.
        } else
          pending[keep++] = p;
      }
      pending.resize(keep);
    }
    // 1b. New connections. The listen socket is nonblocking: drain until
    //     EAGAIN.
    if (pfds[0].revents & POLLIN) {
      for (;;) {
        int cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd < 0) {
          if (errno == EINTR) continue;
          break;  // EAGAIN: queue drained; EBADF: teardown closes the fd
        }
        set_no_sigpipe(cfd);
        // CHANNEL_SECURITY: before the first byte. This listener
        // takes reports (TND_CH_EP_CONVOY) and heartbeat links
        // (TND_CH_EP_HEARTBEAT). With a provider the dialler's 4-byte tag
        // names the channel, and the hook of that channel calls on_accept
        // once the tag is whole (`advance`); the tag is read without
        // blocking, so a peer that sends nothing waits in `pending`. The
        // provider's own on_accept handshake still runs inline. With no
        // provider: one branch, nothing read, `hook_` for both. A refused
        // peer is dropped (the hook closed it); a round that waits for its
        // rank names it missing.
        PendingFrame p;
        p.fd = cfd;
        p.accepted = now;
        p.hook = hook_.has_provider() ? nullptr : &hook_;
        const int state = advance(p);
        if (state > 0)
          ready.push_back(p);
        else if (state == 0)
          pending.push_back(p);  // polled from the next pass on
        else if (state == -1)
          (p.hook != nullptr ? p.hook : &hook_)->close_fd(p.fd);
      }
    }
    // 1c. Every whole first frame: register a link, or park a report in its
    //     round.
    for (const PendingFrame &rf : ready) {
      {
        const int cfd = rf.fd;
        const ConvoyReport &req = rf.frame;
        distributed::ChannelHook &h = *rf.hook;
        set_blocking(cfd);  // macOS/BSD inherit O_NONBLOCK from the listener
        set_recv_timeout(cfd, std::min(cfg_.timeout_ms, 5000));
        // With a provider, the tag named the channel before the provider ran:
        // a first frame of the other channel is dropped, so a session never
        // sits in the wrong hook. With none, `h` is `hook_` and this is false.
        if (h.has_provider() && ((&h == &beat_hook_) != (req.magic == kBeatMagic))) {
          std::fprintf(stderr,
                       "tnd_convoy coordinator: a connection named channel %s "
                       "and sent a %s — dropping it\n",
                       distributed::rank_channel_name(h.channel()),
                       req.magic == kBeatMagic ? "heartbeat" : "report");
          std::fflush(stderr);
          h.close_fd(cfd);
          continue;
        }
        if (req.magic == kBeatMagic) {
          // A rank's heartbeat link: its first beat, same size as a report.
          ConvoyBeat b{};
          std::memcpy(&b, &req, sizeof(b));
          if (b.version != kConvoyVersion || b.rank < 0 || b.rank >= world) {
            std::fprintf(stderr,
                         "tnd_convoy coordinator: bad heartbeat link (ver %u rank "
                         "%d) — dropping it\n",
                         b.version, b.rank);
            std::fflush(stderr);
            h.close_fd(cfd);
            continue;
          }
          Link &l = links[static_cast<size_t>(b.rank)];
          if (l.fd >= 0) {
            std::fprintf(stderr,
                         "tnd_convoy coordinator: DUPLICATE heartbeat link for "
                         "rank %d — convoy membership corrupted; keeping the "
                         "first\n",
                         b.rank);
            std::fflush(stderr);
            h.close_fd(cfd);
            continue;
          }
          const bool reopened = l.closed;
          l.fd = cfd;
          l.closed = false;
          l.gap_max_ms = 0;
          l.last_beat = now;  // the first gap is measured from here
          l.progress_at = now;  // and the first stall
          take_beat(b.rank, b, now);
          l.known = true;
          count_open_links();
          if (reopened) {
            std::fprintf(stderr,
                         "tnd_convoy coordinator: rank %d opened a new heartbeat "
                         "link after its last one closed\n",
                         b.rank);
            std::fflush(stderr);
          }
          continue;
        }
        if (req.magic != kConvoyMagic || req.version != kConvoyVersion ||
            req.rank < 0 || req.rank >= world || req.T_r < 0 ||
            req.n_prefill_rows < 0 || req.max_ctx < 0 || req.prompt_rows < 0) {
          std::fprintf(stderr,
                       "tnd_convoy coordinator: bad report frame (magic %08x "
                       "ver %u rank %d T_r %d prefill %d) — dropping peer\n",
                       req.magic, req.version, req.rank, req.T_r,
                       req.n_prefill_rows);
          std::fflush(stderr);
          h.close_fd(cfd);
          continue;
        }
        if (stopped_at >= 0 && req.step_id > stopped_at) {
          // The group already stopped: answer with the stop, not a round that
          // can only end at the deadline.
          ConvoyResponse resp{};
          resp.magic = kConvoyMagic;
          resp.version = kConvoyVersion;
          resp.step_id = req.step_id;
          resp.flags = kFlagGroupStop | kFlagGroupIdle;
          write_full(cfd, &resp, sizeof(resp));
          h.close_fd(cfd);
          continue;
        }
        if (dead_rounds.count(req.step_id)) {
          // Late arrival for a step the group already aborted: fail it fast
          // so this rank aborts instead of hanging.
          ConvoyResponse resp{};
          resp.magic = kConvoyMagic;
          resp.version = kConvoyVersion;
          resp.step_id = req.step_id;
          resp.flags = kFlagError;
          resp.error_code = static_cast<uint32_t>(req.rank + 1);
          write_full(cfd, &resp, sizeof(resp));
          h.close_fd(cfd);
          continue;
        }
        Round &r = rounds[req.step_id];
        if (r.have.empty()) {
          r.step_id = req.step_id;
          r.have.assign(world, 0);
          r.started = now;
          // The first wait line prints at 2x the slowest step, at least 1 s
          // (a log threshold only: it decides nothing).
          r.next_log_ms = std::max<int64_t>(kConvoyLivenessMargin * slowest_ms, 1000);
        }
        if (r.have[req.rank]) {
          // Two processes claim one rank: respond error to the duplicate and
          // keep the original report (the group aborts on the loud log).
          std::fprintf(stderr,
                       "tnd_convoy coordinator: DUPLICATE rank %d at step "
                       "%lld — convoy membership corrupted\n",
                       req.rank, static_cast<long long>(req.step_id));
          std::fflush(stderr);
          ConvoyResponse resp{};
          resp.magic = kConvoyMagic;
          resp.version = kConvoyVersion;
          resp.step_id = req.step_id;
          resp.flags = kFlagError;
          resp.error_code = static_cast<uint32_t>(req.rank + 1);
          write_full(cfd, &resp, sizeof(resp));
          h.close_fd(cfd);
          continue;
        }
        r.have[req.rank] = 1;
        r.last_report = now;
        r.fds.push_back(cfd);
        r.ranks.push_back(req.rank);
        ++r.n_reports;
        r.t_max = std::max(r.t_max, req.T_r);
        r.any_prefill = r.any_prefill || (req.n_prefill_rows > 0);
        r.multi_max = std::max(
            r.multi_max, static_cast<int32_t>(req.shape & kShapeMultiMask));
        r.context_max = std::max(
            r.context_max,
            static_cast<int32_t>((req.shape & kShapeCtxMask) >> kShapeCtxShift));
        r.any_single = r.any_single || (req.shape & kShapeHasSingle) != 0;
        r.any_leaving = r.any_leaving || (req.shape & kShapeLeaving) != 0;
        if (req.shape & kShapeWantsAdmit) ++r.n_wants;
        r.any_continues =
            r.any_continues || (req.shape & kShapeContinues) != 0;
        r.ctx_max = std::max(r.ctx_max, req.max_ctx);
        r.prompt_min = convoy_prompt_min(r.prompt_min, req.prompt_rows);

        if (r.n_reports == world && r.any_leaving) {
          // v3 agreed stop: a rank's driver is stopping, so every rank stops on
          // this same step, with nothing to run. A rank that DIES never sends
          // `leaving`; its round fails on its closed link, naming it.
          std::fprintf(stderr,
                       "tnd_convoy coordinator: group stop at step %lld (a "
                       "rank is leaving); every rank stops on this step\n",
                       static_cast<long long>(r.step_id));
          std::fflush(stderr);
          respond_all(r, kFlagGroupStop | kFlagGroupIdle, 0, 0, 0);
          stopped_at = r.step_id;
          dead_rounds.insert(r.step_id);
          if (dead_rounds.size() > 64) dead_rounds.erase(dead_rounds.begin());
          rounds.erase(req.step_id);
        } else if (r.n_reports == world) {
          // Round complete: the ONE place ConvoyState is computed (plan §6.1).
          uint32_t flags = 0;
          int32_t T_group = r.t_max;
          if (r.t_max <= 0) {
            T_group = 0;
            // v4: a rank holding a turn (aligned admission) keeps the group
            // awake. The round releases it (convoy_align_release: t_max == 0)
            // and every rank must re-edge at once to run it, not sleep.
            // With the hold off nothing is held: every rank now reports
            // wants_admit, and the off path keeps its pre-v4 idle rule.
            if (r.n_wants == 0 || cfg_.align_hold_max <= 0)
              flags |= kFlagGroupIdle;
          } else {
            if (r.any_prefill) flags |= kFlagHasPrefill;
            if (r.any_single) flags |= kFlagHasSingle;
            // Bucket-quantize T_group whenever a capture bucket covers t_max
            // — on decode-only rounds this keeps the whole group on captured
            // graphs (plan §6.1). On PREFILL rounds it is load-bearing for a
            // different reason (lockstep-M hole, r2 gate FATAL 2026-07-23,
            // run-20260723-212419 step 1343 / run-20260723-205250 step
            // 231529): the assembler's prefill-shaped pad rows are what force
            // every rank off the CUDA-graph path (the runner's use_graph gate
            // keys on num_prefills == 0), but a rank that reported
            // T_r == t_max with ZERO local prefill rows gets a zero pad
            // deficit -> num_prefills == 0 -> use_graph fires -> the graph
            // replay re-pads T to the next capture bucket and that rank
            // dispatches bucket*top_k while eager ranks dispatch
            // T_group*top_k (route_plan.cu M-agreement trap). With T_group
            // itself a bucket, the boundary rank either replays its graph AT
            // T_group (bucket == T_group, M consistent) or pads with
            // prefill-shaped rows and runs eager at exactly T_group. Above
            // the largest bucket the loop leaves T_group == t_max (raw max).
            // M stays consistent there: a decode-only rank's T_r is its row
            // count, so it can never sit at t_max > max_num_seqs (the bucket
            // list always ends at max_num_seqs), and every rank has either a
            // positive deficit or a local prefill row and runs eager.
            // That holds with the pad flag off. Under pad mode (DeepSeek-V4
            // MTP, csrc/server/ep_row_shape.h) a rank of pairs only reports
            // T_r = 2 x its rows and prefill-class rows, so it can sit at
            // t_max above every bucket with no deficit and no local prefill
            // row (num_prefills == 0). Its model must still run the group's
            // one forward at T_group; that is the MTP convoy step's job
            // (E3b), not this rule's.
            // A positive deficit ADDS a pad row to the rank's real rows: a
            // rank holding max_num_seqs real rows has max_num_seqs + 1 (4x
            // B300 EP4 c512, 2026-11-23: three ranks aborted at 129 rows). The
            // batch holds those rows past max_num_seqs
            // (BatchAssembler::max_rows, the convoy pad-row
            // capacity rule), so the rank keeps every request row; no bucket
            // cap can help, since this T_group is above every bucket by design.
            for (int32_t b : cfg_.graph_buckets) {
              if (b >= r.t_max) {
                T_group = b;
                break;
              }
            }
          }
          if (convoy_align_release(cfg_.align_hold_max, world, r.n_wants,
                                   r.any_continues, r.t_max,
                                   align_hold_age))
            flags |= kFlagAdmitRelease;
          // v5: rank 0's planner answers decode-only rounds (one seqlock
          // read of its published table); every rank gets the same answer.
          const int32_t multi = r.t_max > 0 ? r.multi_max : 0;
          const graphs::ConvoyPieces plan = convoy_round_plan(
              planner_.load(std::memory_order_acquire), T_group,
              r.any_prefill, multi, r.ctx_max, cfg_.plan_max_pieces);
          // v7: the lockstep route, priced on rank 0 (lockstep_route.h). One
          // answer, written into the one response every rank reads.
          const int32_t context = r.t_max > 0 ? r.context_max : 0;
          LockstepRoutePrice *price = route_price_.load(std::memory_order_acquire);
          if (price != nullptr && T_group > 0) {
            const uint8_t route = price->choose(convoy_lockstep_shape(
                T_group, multi, context, r.any_single, r.any_prefill));
            flags |= (static_cast<uint32_t>(route) << kFlagRouteShift) & kFlagRouteMask;
          }
          respond_all(r, flags, T_group, 0, multi, &plan, r.prompt_min, context);
          // Liveness: the slowest step is the longest gap between two
          // completed rounds (the group's step time, as rank 0 sees it).
          if (have_last_complete) {
            slowest_ms = std::max(slowest_ms, ms_between(last_complete, now));
            st_slowest_step_ms_.store(slowest_ms, std::memory_order_release);
          }
          last_complete = now;
          have_last_complete = true;
          last_completed_step = std::max(last_completed_step, r.step_id);
          note_wait_end(r, -1, now);
          dead_rounds.insert(r.step_id);
          if (dead_rounds.size() > 64) dead_rounds.erase(dead_rounds.begin());
          rounds.erase(req.step_id);
        }
      }
    }

    // 2. Parked clients that went readable: EOF or protocol junk mid-wait —
    //    the round can never complete, so fail it naming that rank. Clients
    //    send exactly one frame then wait, so ANY bytes here are a violation.
    for (size_t pi = 0; pi < parked.size(); ++pi) {
      const pollfd &pfd = pfds[1 + pi];
      if (pfd.revents == 0) continue;
      auto it = rounds.find(parked[pi].first);
      if (it == rounds.end()) continue;  // round completed in section 1
      Round &r = it->second;
      const int32_t gone = r.ranks[parked[pi].second];
      hook_.close_fd(pfd.fd);
      r.fds[parked[pi].second] = -1;
      fail_round(it, gone, ConvoyWait::kClosed,
                 "disconnected mid-round (its process exited)");
      break;  // pfds/parked indices are stale after the erase; rebuild
    }

    // 2b. Heartbeat links: take every beat; EOF closes the link, and the
    //     sweep below fails at once any round that waits for that rank.
    for (size_t li = 0; li < link_rank.size(); ++li) {
      const pollfd &pfd = pfds[link0 + li];
      if (pfd.revents == 0) continue;
      const int32_t m = link_rank[li];
      if (links[static_cast<size_t>(m)].fd != pfd.fd) continue;  // replaced
      ConvoyBeat b{};
      if (read_full(pfd.fd, &b, sizeof(b)) != sizeof(b) || b.magic != kBeatMagic ||
          b.rank != m) {
        close_link(m);
        continue;
      }
      take_beat(m, b, clk::now());
    }

    // 3. Liveness sweep (convoy_wait_verdict): each incomplete round asks
    //    about each missing rank, lowest first. The first verdict that is not
    //    `wait` fails the round, naming that rank and the reason; a stall
    //    names the missing rank that went longest without progress. Otherwise
    //    the round waits, and says so in a line at 2x the slowest step and
    //    at each doubling after it.
    const auto t_sweep = clk::now();
    const int64_t bound = convoy_stall_bound_ms(seed_max_ms, slowest_ms, cfg_.timeout_ms);
    const int64_t cap = convoy_busy_cap_ms(cfg_.busy_cap_ms, bound);
    for (auto it = rounds.begin(); it != rounds.end();) {
      Round &r = it->second;
      // The round's newest progress: the newest report (a rank finished its
      // step; a rank blocked on it in an exchange is released) or the newest
      // progress of a rank the round still waits for (a rank blocked in an
      // exchange waits on exactly those peers).
      clk::time_point group_at = r.last_report;
      for (int32_t m = 0; m < world; ++m) {
        const Link &l = links[static_cast<size_t>(m)];
        if (r.have[static_cast<size_t>(m)] || !l.known || l.closed) continue;
        group_at = std::max(group_at, l.progress_at);
      }
      int32_t fail_rank = -1, live_rank = -1, stall_rank = -1;
      ConvoyWait fail_v = ConvoyWait::kWait;
      ConvoyWaitFacts fail_f, live_f, stall_f;
      for (int32_t m = 0; m < world; ++m) {
        if (r.have[static_cast<size_t>(m)]) continue;
        const ConvoyWaitFacts f = facts_for(m, r, t_sweep, bound, cap, group_at);
        const ConvoyWait v = convoy_wait_verdict(f);
        if (v == ConvoyWait::kStalled) {
          if (stall_rank < 0 || f.idle_ms > stall_f.idle_ms) {
            stall_rank = m;
            stall_f = f;
          }
          continue;
        }
        if (v != ConvoyWait::kWait) {
          fail_rank = m;
          fail_v = v;
          fail_f = f;
          break;
        }
        if (live_rank < 0) {
          live_rank = m;
          live_f = f;
        }
      }
      if (fail_rank < 0 && stall_rank >= 0) {
        fail_rank = stall_rank;
        fail_v = ConvoyWait::kStalled;
        fail_f = stall_f;
      }
      if (fail_rank >= 0) {
        const int64_t waited =
            fail_v == ConvoyWait::kSilent ? fail_f.silent_ms
            : fail_v == ConvoyWait::kStalled ? fail_f.group_idle_ms
            : fail_v == ConvoyWait::kBusyPastBound
                ? (fail_f.rank_step < 0 ? fail_f.round_age_ms : fail_f.busy_ms)
                : fail_f.round_age_ms;
        const int64_t shown_bound = fail_v == ConvoyWait::kSilent ? fail_f.silence_window_ms
                                    : fail_v == ConvoyWait::kBusyPastBound ? fail_f.cap_ms
                                                                           : fail_f.bound_ms;
        fail_round(it++, fail_rank, fail_v, verdict_text(fail_v, fail_f, fail_rank),
                   waited, shown_bound);
        continue;
      }
      const int64_t age = ms_between(r.started, t_sweep);
      if (live_rank >= 0 && age >= r.next_log_ms) {
        if (!r.waited_live) {
          r.waited_live = true;
          st_rounds_waited_.fetch_add(1, std::memory_order_relaxed);
        }
        r.waited_rank = live_rank;
        const Link &l = links[static_cast<size_t>(live_rank)];
        std::fprintf(stderr,
                     "tnd_convoy coordinator: step %lld waits %lld ms on rank %d: "
                     "%s, busy in the step after %lld for %lld ms (%lld ms "
                     "compiling), its last progress %lld ms ago, the last progress "
                     "of any rank the round waits for %lld ms ago; the round fails "
                     "past %lld ms with no progress (max(start-up budget %d ms, 2 x "
                     "max(warm seed %lld ms, slowest step %lld ms))) or %lld ms busy\n",
                     static_cast<long long>(r.step_id), static_cast<long long>(age),
                     live_rank, l.known ? "alive (heartbeats arrive)" : "not connected yet",
                     static_cast<long long>(live_f.rank_step),
                     static_cast<long long>(live_f.busy_ms),
                     static_cast<long long>(live_f.compile_ms),
                     static_cast<long long>(live_f.idle_ms),
                     static_cast<long long>(live_f.group_idle_ms),
                     static_cast<long long>(bound), cfg_.timeout_ms,
                     static_cast<long long>(seed_max_ms),
                     static_cast<long long>(slowest_ms), static_cast<long long>(cap));
        std::fflush(stderr);
        r.next_log_ms = kConvoyLivenessMargin * age;
      }
      ++it;
    }
  }

  // Teardown: fail every still-parked round so no rank hangs on a dead
  // coordinator, then close the heartbeat links.
  for (auto it = rounds.begin(); it != rounds.end();) {
    int32_t missing = 0;
    while (missing < world && it->second.have[missing]) ++missing;
    fail_round(it++, missing, ConvoyWait::kWait, "coordinator shutting down");
  }
  for (Link &l : links) {
    if (l.fd >= 0)
      beat_hook_.close_fd(l.fd);
    l.fd = -1;
  }
  for (const PendingFrame &p : pending)
    (p.hook != nullptr ? p.hook : &hook_)->close_fd(p.fd);
  st_links_open_.store(0, std::memory_order_release);
}

// ---------------------------------------------------------------------------
// Env bridge
// ---------------------------------------------------------------------------

int32_t convoy_prompt_min(int32_t acc, int32_t rows) {
  if (rows <= 0)
    return acc;
  return acc > 0 ? std::min(acc, rows) : rows;
}

graphs::ConvoyPieces convoy_round_plan(const graphs::GraphPlanner *planner,
                                       int32_t T_group, bool any_prefill,
                                       int32_t multi_max, int32_t group_max_ctx,
                                       int32_t max_pieces) {
  graphs::ConvoyPieces p;
  if (T_group > 0 && !any_prefill && multi_max == 0 && planner != nullptr &&
      T_group <= 0xFFFF)
    p = planner->convoy_answer(group_max_ctx, T_group, max_pieces);
  if (p.version == 0) {
    // No plan: one piece of T_group rows, the one-bucket rule every rank
    // keeps on its own. Informational; a rank reads plan_version 0 as "none".
    p = graphs::ConvoyPieces{};
    p.route = graphs::kCover;
    p.npieces = T_group > 0 ? 1 : 0;
    p.rows[0] = static_cast<uint16_t>(
        std::min<int32_t>(std::max<int32_t>(T_group, 0), 0xFFFF));
  }
  return p;
}

bool convoy_align_release(int32_t hold_max, int32_t world, int32_t n_wants,
                          bool any_continues, int32_t t_max,
                          int32_t &hold_age) {
  if (hold_max <= 0) {
    hold_age = 0;
    return true;  // off: admit as soon as a request waits (pre-v4 behavior)
  }
  if (n_wants <= 0) {
    // Nothing waits. A busy group closes the gate, so a turn that lands
    // before the next schedule is held and reported. An idle group opens it:
    // a turn that lands then has no one to wait for.
    hold_age = 0;
    return t_max <= 0;
  }
  ++hold_age;
  const bool release = t_max <= 0            // the GPUs are idle
                       || n_wants >= world   // every rank has a turn
                       || any_continues      // a rank reads next step anyway
                       || hold_age >= hold_max;  // the oldest turn waited N
  if (release) hold_age = 0;
  return release;
}

namespace {

// The convoy's coordinator host is this host: no address (the convoy then
// uses 127.0.0.1), an IPv4 loopback, "localhost" or "::1". tnd-serve's EP
// launch passes 127.0.0.1 (csrc/serve_auto/launch.cpp rank_commands). Any
// other address is read as a group across hosts, even when it names this
// host: the rule stays off there rather than guess.
bool convoy_addr_is_local(const std::string &addr) {
  return addr.empty() || addr == "localhost" || addr == "::1" ||
         addr.rfind("127.", 0) == 0;
}

std::string align_state(int32_t hold) {
  return hold > 0 ? "on, hold <= " + std::to_string(hold) + " rounds"
                  : std::string("off");
}

}  // namespace

ConvoyAlignChoice convoy_align_choice(int32_t world, const std::string &master_addr,
                                      int32_t tp_world, const char *override_env) {
  ConvoyAlignChoice c;
  // The convoy aligned-prefill A/B, §7.2.
  const std::string measured =
      "measured on 4x B200 EP4, DeepSeek-V4-Flash agent sessions: N=8 vs off, "
      "mean ITL -9.4%, TPM/GPU +10.1%, TTFT p50 +0.04 s "
      "(convoy aligned-prefill A/B; one run, shortened prompts)";
  if (world < 2) {
    c.reason = "one rank: no peer to read new turns with, a hold only delays them";
  } else if (tp_world > 1) {
    c.reason = "EP+TP hybrid (TND_TP_WORLD_SIZE=" + std::to_string(tp_world) +
               "): UNMEASURED";
  } else if (!convoy_addr_is_local(master_addr)) {
    c.reason = "EP across hosts (MASTER_ADDR " + master_addr + "): UNMEASURED";
  } else {
    c.auto_hold_max = kConvoyAlignHoldMeasured;
    c.reason = "EP" + std::to_string(world) + " convoy on one host; " + measured;
    if (world != 4)
      c.reason += "; EP" + std::to_string(world) +
                  " takes the EP4 value, UNMEASURED at this world size";
  }
  c.hold_max = c.auto_hold_max;
  if (override_env != nullptr && override_env[0] != '\0') {
    char *end = nullptr;
    errno = 0;
    const long v = std::strtol(override_env, &end, 10);
    if (end == override_env || *end != '\0' || errno != 0 || v < 0 ||
        v > (1L << 20)) {
      throw std::runtime_error(
          "tnd_convoy env: TND_EP_CONVOY_ALIGN_PREFILL must be an integer >= 0 "
          "(0 = off, N = hold at most N rounds), got '" +
          std::string(override_env) + "'");
    }
    c.overridden = true;
    c.hold_max = static_cast<int32_t>(v);
  }
  c.log_line = "auto-config: aligned admission = " + align_state(c.hold_max) + " -- ";
  if (c.overridden)
    c.log_line += "override TND_EP_CONVOY_ALIGN_PREFILL=" + std::string(override_env) +
                  " (auto-config: " + align_state(c.auto_hold_max) + ", " + c.reason +
                  ")";
  else
    c.log_line += c.reason;
  return c;
}

ConvoyPrefillCapChoice convoy_prefill_cap_choice(int32_t world,
                                                 const char *override_env) {
  ConvoyPrefillCapChoice c;
  // Node A/B on 4x B300 EP4, 2026-11-24: -17.6 % is q_mt4, -4.5 % is lg4 c128.
  const std::string rule =
      world < 2
          ? std::string("off: one rank, no peer waits on its prompt")
          : "off -- measured on 4x B300, DeepSeek-V4-Flash, EP4: a cap derived from the "
            "step-time fit against none cost -17.6 % and -4.5 % out tok/s on two agent "
            "workloads at the same ITL p50; "
            "TND_EP_CONVOY_PREFILL_CAP=N caps each prompt row at N tokens per step, for an "
            "A/B only";
  if (override_env != nullptr && override_env[0] != '\0') {
    char *end = nullptr;
    errno = 0;
    const long v = std::strtol(override_env, &end, 10);
    if (end == override_env || *end != '\0' || errno != 0 || v < 0 ||
        v > (1L << 30)) {
      throw std::runtime_error(
          "tnd_convoy env: TND_EP_CONVOY_PREFILL_CAP must be an integer >= 0 "
          "(0 = off, N = N tokens per prefill row per step), got '" +
          std::string(override_env) + "'");
    }
    c.overridden = true;
    c.fixed = static_cast<int32_t>(v);
    c.log_line = "auto-config: EP convoy prompt cap = " +
                 (v > 0 ? std::to_string(v) + " tokens per prompt row per step"
                        : std::string("off")) +
                 " -- override TND_EP_CONVOY_PREFILL_CAP=" + std::string(override_env) +
                 " (auto-config: " + rule + ")";
    return c;
  }
  c.log_line = "auto-config: EP convoy prompt cap = " + rule;
  return c;
}

bool convoy_env_present() {
  const char *e = std::getenv("TND_EP_WORLD_SIZE");
  if (e == nullptr || e[0] == '\0') return false;
  // A world of 1 has no peer to rendezvous with. Until 2026-11-10 "1" attached the convoy
  // anyway: one B200 served 279.4 out tok/s at c64 with it against 290.7 without
  // (review-2026-11-10-autoconfig-optimality, D4). TND_EP_WORLD1=1 keeps it, for the tests
  // and rigs that drive the convoy path in one process on purpose.
  if (std::strcmp(e, "1") == 0) {
    const char *keep = std::getenv("TND_EP_WORLD1");
    return keep != nullptr && std::strcmp(keep, "1") == 0;
  }
  return true;
}

int32_t convoy_bucket_cap(int32_t max_num_seqs, int32_t max_num_tokens,
                          int32_t num_spec_tokens) {
  // A decode row holds num_spec_tokens + 1 tokens: one without speculation, two for
  // DeepSeek-V4's MTP pairs (a verify row or a padded row, K = 1), so a rank of such
  // rows reports T_r up to (K + 1) x max_num_seqs. A bucket past max_num_tokens could
  // never be assembled (BatchAssembler refuses T_group above it). Never below
  // max_num_seqs, which the list always keeps.
  if (num_spec_tokens <= 0) return max_num_seqs;
  int64_t cap = static_cast<int64_t>(num_spec_tokens + 1) * max_num_seqs;
  if (max_num_tokens > 0) cap = std::min<int64_t>(cap, max_num_tokens);
  return static_cast<int32_t>(std::max<int64_t>(cap, max_num_seqs));
}

ConvoyConfig convoy_config_from_env(int32_t max_num_seqs, int32_t max_num_tokens,
                                    int32_t num_spec_tokens) {
  ConvoyConfig cfg;
  const char *world = std::getenv("TND_EP_WORLD_SIZE");
  cfg.world_size = world ? std::atoi(world) : 1;
  const char *rank = std::getenv("TND_EP_RANK");
  cfg.rank = rank ? std::atoi(rank) : 0;
  if (cfg.world_size < 1 || cfg.rank < 0 || cfg.rank >= cfg.world_size) {
    throw std::runtime_error(
        "tnd_convoy env: invalid TND_EP_WORLD_SIZE/TND_EP_RANK (" +
        std::to_string(cfg.world_size) + "/" + std::to_string(cfg.rank) +
        ") — refusing to start a partial convoy (composition rule 6)");
  }
  const char *to = std::getenv("TND_EP_CONVOY_TIMEOUT_MS");
  if (to && to[0] != '\0') cfg.timeout_ms = std::atoi(to);
  const char *idle = std::getenv("TND_EP_CONVOY_IDLE_MS");
  if (idle && idle[0] != '\0') cfg.idle_poll_ms = std::atoi(idle);
  // Aligned admission: auto-config decides it from the group's
  // shape, which every rank reads from the same launcher environment;
  // TND_EP_CONVOY_ALIGN_PREFILL overrides it for A/B runs.
  {
    const char *addr = std::getenv("MASTER_ADDR");
    const char *tp = std::getenv("TND_TP_WORLD_SIZE");
    const int32_t tp_world = (tp && tp[0] != '\0') ? std::atoi(tp) : 1;
    const ConvoyAlignChoice align = convoy_align_choice(
        cfg.world_size, addr ? std::string(addr) : std::string(), tp_world,
        std::getenv("TND_EP_CONVOY_ALIGN_PREFILL"));
    cfg.align_hold_max = align.hold_max;
    cfg.align_log = align.log_line;
  }

  // Bucket list: TND_EP_CONVOY_BUCKETS, else kConvoyGraphBuckets. tnd-serve
  // writes TND_EP_CONVOY_BUCKETS before it builds the server: the buckets every
  // decode graph family captured on every rank (tnd.serve.export_convoy_buckets).
  // The default is the ladder the runner captures under the convoy
  // (tnd.cuda_graph._CONVOY_BUCKETS). Then the CUDAGraphRunner discipline: drop
  // buckets above the cap and make sure max_num_seqs itself is present. The cap
  // is max_num_seqs without speculation. With K drafted tokens it is
  // min((K + 1) x max_num_seqs, max_num_tokens) (convoy_bucket_cap): under
  // DeepSeek-V4 MTP every decode row is a pair, a rank of pairs reports up to
  // 2 x max_num_seqs tokens, and tnd-serve exports the token widths 2 x Bb of
  // the verify graphs it captured (E4 of). The
  // pushed max_num_seqs keeps a decode-only round of 1-token rows at most
  // max_num_seqs rows, the assembler's decode-pad limit, whatever K is.
  cfg.graph_buckets.clear();
  const char *bl = std::getenv("TND_EP_CONVOY_BUCKETS");
  if (bl && bl[0] != '\0') {
    std::string s(bl);
    size_t pos = 0;
    while (pos <= s.size()) {
      const size_t comma = s.find(',', pos);
      const std::string tok = s.substr(
          pos, comma == std::string::npos ? std::string::npos : comma - pos);
      if (!tok.empty()) {
        const int v = std::atoi(tok.c_str());
        if (v <= 0) {
          throw std::runtime_error("tnd_convoy env: bad bucket '" + tok +
                                   "' in TND_EP_CONVOY_BUCKETS");
        }
        cfg.graph_buckets.push_back(v);
      }
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
  } else {
    cfg.graph_buckets = kConvoyGraphBuckets;
  }
  if (max_num_seqs > 0) {
    const int32_t cap =
        convoy_bucket_cap(max_num_seqs, max_num_tokens, num_spec_tokens);
    cfg.graph_buckets.erase(
        std::remove_if(cfg.graph_buckets.begin(), cfg.graph_buckets.end(),
                       [&](int32_t b) { return b > cap; }),
        cfg.graph_buckets.end());
    if (std::find(cfg.graph_buckets.begin(), cfg.graph_buckets.end(),
                  max_num_seqs) == cfg.graph_buckets.end()) {
      cfg.graph_buckets.push_back(max_num_seqs);
    }
  }
  std::sort(cfg.graph_buckets.begin(), cfg.graph_buckets.end());
  return cfg;
}

} // namespace tnd
