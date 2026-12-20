// TpBatchChannel implementation — see tp_batch_channel.h for the design
// contract. Host-only C++17 + POSIX sockets; no torch, no CUDA, no NCCL.
// Transport cloned from csrc/distributed/convoy_coordinator.cpp.

#include "csrc/distributed/tp_batch_channel.h"
#include "csrc/distributed/rank_bind.h"

#include <algorithm>
#include <climits>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace tnd {

namespace {

// ---------------------------------------------------------------------------
// Wire frames (native byte order — single-node deployment).
// ---------------------------------------------------------------------------
constexpr uint32_t kTpMagic = 0x544E5442;  // "TNTB"
// 2: frames carry the forward inputs publish() needs; requests carry a report.
// 3: frames carry each row's request slot after req_indices.
constexpr uint32_t kTpVersion = 3;

constexpr uint32_t kKindBatch = 0;
constexpr uint32_t kKindBarrier = 1;
constexpr uint32_t kFlagError = 1u << 31;

// A junk length must never turn into an absurd allocation. Real payloads are
// KBs (decode) to ~100 KB (8k prefill chunk) — 64 MB is decades of headroom.
constexpr uint32_t kMaxPayloadBytes = 64u << 20;

struct TpRequest {
  uint32_t magic;
  uint32_t version;
  int64_t id;
  int32_t rank;
  uint32_t kind;
  uint32_t reserved0;
  int32_t reserved1;
};
struct TpResponse {
  uint32_t magic;
  uint32_t version;
  int64_t id;
  uint32_t kind;
  uint32_t flags;
  uint32_t payload_len;
  uint32_t error_code;
};
static_assert(sizeof(TpRequest) == 32, "wire frame drift");
static_assert(sizeof(TpResponse) == 32, "wire frame drift");

[[noreturn]] void throw_errno(const char *what, int32_t rank) {
  throw std::runtime_error(std::string("tnd_tp_batch rank ") +
                           std::to_string(rank) + ": " + what +
                           " failed: " + std::strerror(errno));
}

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

// The listen socket is O_NONBLOCK (drain-until-EAGAIN accept loop) and on
// BSD/macOS the accepted fd INHERITS file-status flags — without this the
// inline request read gets an instant EAGAIN and a live rank is misread as a
// dead peer (the convoy host-rig heisenbug, root-caused 2026-07-24).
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

// ---------------------------------------------------------------------------
// Frame (de)serialization. Native byte order, length-prefixed arrays. Every
// read is bounds-checked and throws loudly: the peer is our own process, but a
// truncated/garbled payload must never become an out-of-bounds read or a
// multi-GB allocation.
// ---------------------------------------------------------------------------

void put_i32(std::vector<uint8_t> &b, int32_t v) {
  const auto *p = reinterpret_cast<const uint8_t *>(&v);
  b.insert(b.end(), p, p + sizeof(v));
}
void put_u64(std::vector<uint8_t> &b, uint64_t v) {
  const auto *p = reinterpret_cast<const uint8_t *>(&v);
  b.insert(b.end(), p, p + sizeof(v));
}
void put_vec_i32(std::vector<uint8_t> &b, const std::vector<int32_t> &v) {
  put_i32(b, static_cast<int32_t>(v.size()));
  const auto *p = reinterpret_cast<const uint8_t *>(v.data());
  b.insert(b.end(), p, p + v.size() * sizeof(int32_t));
}
template <typename T>
void put_vec64(std::vector<uint8_t> &b, const std::vector<T> &v) {
  static_assert(sizeof(T) == 8, "64-bit elements only");
  put_i32(b, static_cast<int32_t>(v.size()));
  const auto *p = reinterpret_cast<const uint8_t *>(v.data());
  b.insert(b.end(), p, p + v.size() * sizeof(T));
}
void put_vec_f32(std::vector<uint8_t> &b, const std::vector<float> &v) {
  static_assert(sizeof(float) == 4, "32-bit float only");
  put_i32(b, static_cast<int32_t>(v.size()));
  const auto *p = reinterpret_cast<const uint8_t *>(v.data());
  b.insert(b.end(), p, p + v.size() * sizeof(float));
}
void put_bytes(std::vector<uint8_t> &b, const std::vector<uint8_t> &v) {
  put_i32(b, static_cast<int32_t>(v.size()));
  b.insert(b.end(), v.begin(), v.end());
}

struct Reader {
  const uint8_t *p;
  const uint8_t *end;

  void need(size_t n) const {
    if (static_cast<size_t>(end - p) < n) {
      throw std::runtime_error(
          "tnd_tp_batch: truncated frame payload (want " + std::to_string(n) +
          " bytes, " + std::to_string(end - p) + " left)");
    }
  }
  int32_t i32() {
    need(sizeof(int32_t));
    int32_t v;
    std::memcpy(&v, p, sizeof(v));
    p += sizeof(v);
    return v;
  }
  uint64_t u64() {
    need(sizeof(uint64_t));
    uint64_t v;
    std::memcpy(&v, p, sizeof(v));
    p += sizeof(v);
    return v;
  }
  int32_t count() {
    const int32_t n = i32();
    if (n < 0) {
      throw std::runtime_error("tnd_tp_batch: negative array length " +
                               std::to_string(n) + " in frame payload");
    }
    return n;
  }
  std::vector<float> vec_f32() {
    const int32_t n = count();
    need(static_cast<size_t>(n) * sizeof(float));
    std::vector<float> v(static_cast<size_t>(n));
    std::memcpy(v.data(), p, v.size() * sizeof(float));
    p += v.size() * sizeof(float);
    return v;
  }
  std::vector<int32_t> vec_i32() {
    const int32_t n = count();
    need(static_cast<size_t>(n) * sizeof(int32_t));
    std::vector<int32_t> v(static_cast<size_t>(n));
    std::memcpy(v.data(), p, v.size() * sizeof(int32_t));
    p += v.size() * sizeof(int32_t);
    return v;
  }
  template <typename T>
  std::vector<T> vec64() {
    static_assert(sizeof(T) == 8, "64-bit elements only");
    const int32_t n = count();
    need(static_cast<size_t>(n) * sizeof(T));
    std::vector<T> v(static_cast<size_t>(n));
    std::memcpy(v.data(), p, v.size() * sizeof(T));
    p += v.size() * sizeof(T);
    return v;
  }
  std::vector<uint8_t> bytes() {
    const int32_t n = count();
    need(static_cast<size_t>(n));
    std::vector<uint8_t> v(p, p + n);
    p += n;
    return v;
  }
};

std::vector<uint8_t> serialize(const TpBatchFrame &f) {
  std::vector<uint8_t> b;
  b.reserve(64 + 4 * (f.token_ids.size() + f.positions.size() +
                      f.slot_mapping.size() + f.block_table.size()));
  put_i32(b, f.num_reqs);
  put_i32(b, f.num_tokens);
  put_i32(b, f.num_decodes);
  put_i32(b, f.num_prefills);
  put_i32(b, f.max_seq_len);
  put_vec_i32(b, f.token_ids);
  put_vec_i32(b, f.positions);
  put_vec_i32(b, f.slot_mapping);
  put_vec_i32(b, f.block_table);
  put_vec_i32(b, f.seq_lens);
  put_vec_i32(b, f.query_start_loc);
  put_vec_i32(b, f.sample_indices);
  put_i32(b, static_cast<int32_t>(f.admissions.size()));
  for (const TpAdmission &a : f.admissions) {
    put_u64(b, a.req_id);
    put_vec_i32(b, a.prompt_tokens);
    put_i32(b, a.max_output);
    put_i32(b, a.task);
    put_i32(b, a.num_spec_tokens);
    put_u64(b, a.extra_key_lo);
    put_u64(b, a.extra_key_hi);
    put_bytes(b, a.params);
  }
  put_i32(b, static_cast<int32_t>(f.finished.size()));
  for (uint64_t rid : f.finished) put_u64(b, rid);
  put_i32(b, f.control);
  put_i32(b, f.block_table_cols);
  put_vec64(b, f.req_ids);
  put_vec_i32(b, f.req_indices);
  put_vec_i32(b, f.req_slot);
  put_i32(b, f.has_seeds ? 1 : 0);
  put_vec64(b, f.seeds);
  put_i32(b, f.has_row_sampling ? 1 : 0);
  put_i32(b, f.sampling_uniform ? 1 : 0);
  put_vec_f32(b, f.temperature);
  put_vec_f32(b, f.top_p);
  put_vec_i32(b, f.top_k);
  put_vec_f32(b, f.min_p);
  put_bytes(b, f.ignore_eos);
  put_i32(b, f.has_bitmask ? 1 : 0);
  put_i32(b, f.bitmask_words);
  put_bytes(b, f.params);
  return b;
}

TpBatchFrame deserialize(const std::vector<uint8_t> &b) {
  Reader r{b.data(), b.data() + b.size()};
  TpBatchFrame f;
  f.num_reqs = r.i32();
  f.num_tokens = r.i32();
  f.num_decodes = r.i32();
  f.num_prefills = r.i32();
  f.max_seq_len = r.i32();
  f.token_ids = r.vec_i32();
  f.positions = r.vec_i32();
  f.slot_mapping = r.vec_i32();
  f.block_table = r.vec_i32();
  f.seq_lens = r.vec_i32();
  f.query_start_loc = r.vec_i32();
  f.sample_indices = r.vec_i32();
  const int32_t n_adm = r.count();
  f.admissions.resize(static_cast<size_t>(n_adm));
  for (TpAdmission &a : f.admissions) {
    a.req_id = r.u64();
    a.prompt_tokens = r.vec_i32();
    a.max_output = r.i32();
    a.task = r.i32();
    a.num_spec_tokens = r.i32();
    a.extra_key_lo = r.u64();
    a.extra_key_hi = r.u64();
    a.params = r.bytes();
  }
  const int32_t n_fin = r.count();
  f.finished.resize(static_cast<size_t>(n_fin));
  for (uint64_t &rid : f.finished) rid = r.u64();
  f.control = r.i32();
  f.block_table_cols = r.i32();
  f.req_ids = r.vec64<uint64_t>();
  f.req_indices = r.vec_i32();
  f.req_slot = r.vec_i32();
  f.has_seeds = r.i32() != 0;
  f.seeds = r.vec64<int64_t>();
  f.has_row_sampling = r.i32() != 0;
  f.sampling_uniform = r.i32() != 0;
  f.temperature = r.vec_f32();
  f.top_p = r.vec_f32();
  f.top_k = r.vec_i32();
  f.min_p = r.vec_f32();
  f.ignore_eos = r.bytes();
  f.has_bitmask = r.i32() != 0;
  f.bitmask_words = r.i32();
  f.params = r.bytes();
  return f;
}

} // namespace

// ---------------------------------------------------------------------------
// Drift report
// ---------------------------------------------------------------------------

std::string tp_frame_mismatch(const TpBatchFrame &a, const TpBatchFrame &b) {
  auto scal = [](const char *n, int64_t x, int64_t y) {
    return x == y ? std::string()
                  : std::string(n) + " local=" + std::to_string(x) +
                        " rank0=" + std::to_string(y);
  };
  auto vec = [&](const char *n, const std::vector<int32_t> &x,
                 const std::vector<int32_t> &y) {
    if (x.size() != y.size()) {
      return scal((std::string(n) + ".size").c_str(),
                  static_cast<int64_t>(x.size()),
                  static_cast<int64_t>(y.size()));
    }
    for (size_t i = 0; i < x.size(); ++i) {
      if (x[i] != y[i]) {
        return std::string(n) + "[" + std::to_string(i) +
               "] local=" + std::to_string(x[i]) +
               " rank0=" + std::to_string(y[i]);
      }
    }
    return std::string();
  };

  std::string d;
  if (!(d = scal("num_reqs", a.num_reqs, b.num_reqs)).empty()) return d;
  if (!(d = scal("num_tokens", a.num_tokens, b.num_tokens)).empty()) return d;
  if (!(d = scal("num_decodes", a.num_decodes, b.num_decodes)).empty()) return d;
  if (!(d = scal("num_prefills", a.num_prefills, b.num_prefills)).empty())
    return d;
  if (!(d = scal("max_seq_len", a.max_seq_len, b.max_seq_len)).empty()) return d;
  if (!(d = vec("token_ids", a.token_ids, b.token_ids)).empty()) return d;
  if (!(d = vec("positions", a.positions, b.positions)).empty()) return d;
  if (!(d = vec("slot_mapping", a.slot_mapping, b.slot_mapping)).empty())
    return d;
  if (!(d = vec("block_table", a.block_table, b.block_table)).empty()) return d;
  if (!(d = vec("seq_lens", a.seq_lens, b.seq_lens)).empty()) return d;
  if (!(d = vec("query_start_loc", a.query_start_loc, b.query_start_loc))
           .empty())
    return d;
  if (!(d = vec("sample_indices", a.sample_indices, b.sample_indices)).empty())
    return d;

  // Admission/finish events ride the same admission stream on every rank, so
  // count + id is the whole signal; a per-token diff there buys nothing.
  if (!(d = scal("admissions.size", static_cast<int64_t>(a.admissions.size()),
                 static_cast<int64_t>(b.admissions.size())))
           .empty())
    return d;
  for (size_t i = 0; i < a.admissions.size(); ++i) {
    if (a.admissions[i].req_id != b.admissions[i].req_id) {
      return "admissions[" + std::to_string(i) +
             "].req_id local=" + std::to_string(a.admissions[i].req_id) +
             " rank0=" + std::to_string(b.admissions[i].req_id);
    }
  }
  if (!(d = scal("finished.size", static_cast<int64_t>(a.finished.size()),
                 static_cast<int64_t>(b.finished.size())))
           .empty())
    return d;
  for (size_t i = 0; i < a.finished.size(); ++i) {
    if (a.finished[i] != b.finished[i]) {
      return "finished[" + std::to_string(i) +
             "] local=" + std::to_string(a.finished[i]) +
             " rank0=" + std::to_string(b.finished[i]);
    }
  }
  return std::string();
}

// ---------------------------------------------------------------------------
// Construction / teardown
// ---------------------------------------------------------------------------

TpBatchChannel::TpBatchChannel(TpBatchChannelConfig cfg)
    : cfg_(std::move(cfg)), hook_(distributed::RankChannel::kTpBatch, cfg_.rank) {
  if (cfg_.world_size < 1 || cfg_.rank < 0 || cfg_.rank >= cfg_.world_size) {
    throw std::runtime_error(
        "tnd_tp_batch: invalid (world_size=" + std::to_string(cfg_.world_size) +
        ", rank=" + std::to_string(cfg_.rank) + ")");
  }
  if (cfg_.timeout_ms < 100) {
    throw std::runtime_error("tnd_tp_batch: timeout_ms " +
                             std::to_string(cfg_.timeout_ms) +
                             " too small (< 100ms) — would abort on jitter");
  }
  if (cfg_.follow_wait_ms < 0) {
    throw std::runtime_error("tnd_tp_batch: follow_wait_ms " +
                             std::to_string(cfg_.follow_wait_ms) +
                             " is negative (0 means no deadline)");
  }

  resolved_addr_ = cfg_.master_addr;
  if (resolved_addr_.empty()) {
    const char *addr = std::getenv("MASTER_ADDR");
    resolved_addr_ =
        (addr && addr[0] != '\0') ? std::string(addr) : std::string("127.0.0.1");
  }
  resolved_port_ = cfg_.port;
  if (resolved_port_ == 0) {
    const char *own = std::getenv("TND_TP_BATCH_PORT");
    if (own && own[0] != '\0') {
      resolved_port_ = std::atoi(own);
    } else {
      const char *master = std::getenv("MASTER_PORT");
      resolved_port_ =
          (master && master[0] != '\0') ? std::atoi(master) + 4 : 29504;
    }
  }
  if (resolved_port_ < 1 || resolved_port_ > 65535) {
    throw std::runtime_error(
        "tnd_tp_batch: port " + std::to_string(resolved_port_) +
        " out of range (TND_TP_BATCH_PORT / MASTER_PORT+4)");
  }

  if (cfg_.rank == 0) {
    // Bind + listen in the ctor so a port collision fails the process at
    // startup, not at the first step edge.
    const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) throw_errno("socket", cfg_.rank);
    int one = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    // The address the peers dial, not every interface (rank_bind.h).
    std::string bound;
    if (distributed::bind_rank_listener(lfd, resolved_addr_, resolved_port_, "tnd_tp_batch rank-0 control plane", &bound) < 0) {
      ::close(lfd);
      throw_errno(
          ("bind " + bound + ":" + std::to_string(resolved_port_)).c_str(), cfg_.rank);
    }
    // Backlog: peers connect between exchanges (rank 0 serves inline, only
    // while it is blocked in an exchange), so the queue must hold one
    // connection per peer plus reconnect slack.
    if (::listen(lfd, 2 * cfg_.world_size + 8) < 0) {
      ::close(lfd);
      throw_errno("listen", cfg_.rank);
    }
    {
      const int fl = ::fcntl(lfd, F_GETFL, 0);
      if (fl < 0 || ::fcntl(lfd, F_SETFL, fl | O_NONBLOCK) < 0) {
        ::close(lfd);
        throw_errno("fcntl(O_NONBLOCK)", cfg_.rank);
      }
    }
    listen_fd_ = lfd;
  }
  std::fprintf(stderr,
               "[TND-ENGAGE][core] tnd_tp_batch rank %d/%d: rank-0 control "
               "plane %s:%d (MASTER_ADDR/MASTER_PORT env, +4 port; "
               "TND_TP_BATCH_PORT overrides; timeout %dms, follow wait %dms "
               "(0 = none), assert_equal %d)\n",
               cfg_.rank, cfg_.world_size, resolved_addr_.c_str(),
               resolved_port_, cfg_.timeout_ms, cfg_.follow_wait_ms,
               cfg_.assert_equal ? 1 : 0);
  std::fflush(stderr);
}

TpBatchChannel::~TpBatchChannel() {
  for (const Parked &p : parked_) {
    if (p.fd >= 0) hook_.close_fd(p.fd);
  }
  parked_.clear();
  if (listen_fd_ >= 0) {
    ::shutdown(listen_fd_, SHUT_RDWR);
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
}

// ---------------------------------------------------------------------------
// Public surface
// ---------------------------------------------------------------------------

TpBatchFrame TpBatchChannel::broadcast(int64_t step_id,
                                       const TpBatchFrame &local) {
  if (cfg_.rank == 0) {
    serve_round_(kKindBatch, step_id, serialize(local), cfg_.timeout_ms);
    return local;  // rank 0 IS the authority
  }
  const TpBatchFrame authoritative =
      deserialize(fetch_round_(kKindBatch, step_id, 0, 2 * cfg_.timeout_ms));

  // The determinism question, measured: compare before overwriting. Cost is a
  // few KB of int compares — noise next to the TCP round trip we just paid.
  ++compare_count_;
  const std::string diff = tp_frame_mismatch(local, authoritative);
  if (!diff.empty()) {
    ++mismatch_count_;
    last_mismatch_ = diff;
    if (cfg_.assert_equal) {
      throw std::runtime_error(
          "tnd_tp_batch rank " + std::to_string(cfg_.rank) + " step " +
          std::to_string(step_id) +
          ": local assembly DIFFERS from rank 0's broadcast at " + diff +
          " (TND_TP_ASSERT_EQUAL is set — cross-process scheduler determinism "
          "does not hold here; rank 0 stays authoritative if you unset it)");
    }
  }
  return authoritative;
}

void TpBatchChannel::barrier(int64_t tag, int32_t deadline_ms) {
  if (deadline_ms < 0) {
    throw std::runtime_error("tnd_tp_batch rank " + std::to_string(cfg_.rank) +
                             ": barrier deadline_ms " +
                             std::to_string(deadline_ms) +
                             " is negative (0 = timeout_ms)");
  }
  const int32_t round_ms = deadline_ms > 0 ? deadline_ms : cfg_.timeout_ms;
  if (cfg_.rank == 0) {
    serve_round_(kKindBarrier, tag, {}, round_ms);
    return;
  }
  // The follower may arrive before rank 0 listens, so it retries the connect
  // for the whole round, then waits 2x for the answer: rank 0's own deadline
  // fires first and names the missing rank (fetch_round_'s backstop comment).
  // 2 * round_ms in int64 so a long startup deadline cannot overflow.
  const int64_t wait_ms = std::min<int64_t>(2LL * round_ms, INT32_MAX);
  fetch_round_(kKindBarrier, tag, 0, static_cast<int32_t>(wait_ms), round_ms);
}

std::vector<int32_t> TpBatchChannel::publish(int64_t step_id,
                                             const TpBatchFrame &frame,
                                             int32_t deadline_ms) {
  if (cfg_.rank != 0) {
    throw std::runtime_error("tnd_tp_batch rank " + std::to_string(cfg_.rank) +
                             ": publish() is rank 0's call; ranks > 0 follow()");
  }
  return serve_round_(kKindBatch, step_id, serialize(frame),
                      deadline_ms > 0 ? deadline_ms : cfg_.timeout_ms);
}

TpBatchFrame TpBatchChannel::follow(int64_t step_id, int32_t report) {
  if (cfg_.rank == 0) {
    throw std::runtime_error(
        "tnd_tp_batch rank 0: follow() is a follower's call; rank 0 publishes");
  }
  return deserialize(
      fetch_round_(kKindBatch, step_id, report, cfg_.follow_wait_ms));
}

// ---------------------------------------------------------------------------
// Rank 0: inline serve
// ---------------------------------------------------------------------------

std::vector<int32_t> TpBatchChannel::serve_round_(
    uint32_t kind, int64_t id, const std::vector<uint8_t> &payload,
    int32_t timeout_ms) {
  const int32_t world = cfg_.world_size;
  std::vector<char> acked(static_cast<size_t>(world), 0);
  acked[0] = 1;  // rank 0 is the publisher, it never fetches from itself
  int32_t n_acked = 1;
  std::vector<int32_t> reports(static_cast<size_t>(world), 0);
  const auto deadline = clk::now() + std::chrono::milliseconds(timeout_ms);

  // Peers that arrived for THIS round, held until every rank has arrived: the
  // response is released only on completion, which is what makes barrier() a
  // barrier and keeps a fast rank from racing into the next round's
  // collectives. Rank 0 is blocked here either way.
  std::vector<Parked> serving;

  auto respond = [&](const Parked &p, uint32_t flags, uint32_t error_code) {
    TpResponse resp{};
    resp.magic = kTpMagic;
    resp.version = kTpVersion;
    resp.id = p.id;
    resp.kind = p.kind;
    resp.flags = flags;
    resp.payload_len =
        (flags & kFlagError) ? 0u : static_cast<uint32_t>(payload.size());
    resp.error_code = error_code;
    if (write_full(p.fd, &resp, sizeof(resp)) == sizeof(resp) &&
        resp.payload_len > 0) {
      write_full(p.fd, payload.data(), payload.size());
    }
    hook_.close_fd(p.fd);
  };

  // Loud abort: name the offending rank to every parked peer (so the whole
  // group dies, not just rank 0), then throw naming it here too.
  auto fail = [&](int32_t bad_rank, const char *why) {
    for (const Parked &p : serving) {
      respond(p, kFlagError, static_cast<uint32_t>(bad_rank + 1));
    }
    for (const Parked &p : parked_) {
      respond(p, kFlagError, static_cast<uint32_t>(bad_rank + 1));
    }
    serving.clear();
    parked_.clear();
    throw std::runtime_error(
        std::string("tnd_tp_batch rank 0 ") +
        (kind == kKindBarrier ? "barrier " : "step ") + std::to_string(id) +
        ": broadcast round FAILED — rank " + std::to_string(bad_rank) + " " +
        why + " within " + std::to_string(timeout_ms) +
        "ms (the group aborts loudly, plan composition rule 5)");
  };

  for (;;) {
    // 1. Collect every parked peer whose request is THIS round. Peers that ran
    //    ahead (a later step) stay parked until their round comes up.
    for (size_t i = 0; i < parked_.size();) {
      const Parked p = parked_[i];
      if (p.kind != kind || p.id != id) {
        ++i;
        continue;
      }
      parked_.erase(parked_.begin() + static_cast<long>(i));
      if (acked[static_cast<size_t>(p.rank)]) {
        hook_.close_fd(p.fd);
        fail(p.rank, "reported TWICE (two processes claim one rank)");
      }
      serving.push_back(p);
      acked[static_cast<size_t>(p.rank)] = 1;
      reports[static_cast<size_t>(p.rank)] = p.report;
      ++n_acked;
    }
    if (n_acked == world) {
      for (const Parked &p : serving) respond(p, 0, 0);
      return reports;
    }

    // 2. Wait for the stragglers: the listen socket plus every parked fd (a
    //    parked peer going readable means EOF or protocol junk — it sent its
    //    one frame already, so any further bytes mean it died).
    std::vector<pollfd> pfds;
    pfds.reserve(parked_.size() + 1);
    pfds.push_back({listen_fd_, POLLIN, 0});
    for (const Parked &p : parked_) pfds.push_back({p.fd, POLLIN, 0});

    const auto now = clk::now();
    const int64_t left_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
            .count();
    if (left_ms <= 0) {
      int32_t missing = 1;
      while (missing < world && acked[static_cast<size_t>(missing)]) ++missing;
      fail(missing < world ? missing : 0,
           "did not fetch the broadcast before the round deadline");
    }
    const int rc = ::poll(pfds.data(), pfds.size(),
                          static_cast<int>(std::min<int64_t>(left_ms, 50)));
    if (rc < 0) {
      if (errno == EINTR) continue;
      throw_errno("poll", cfg_.rank);
    }

    // 2a. New connections: read the 32 B request inline (peers send it
    //     immediately on connect) and park it.
    if (pfds[0].revents & POLLIN) {
      for (;;) {
        int cfd = ::accept(listen_fd_, nullptr, nullptr);
        if (cfd < 0) {
          if (errno == EINTR) continue;
          break;  // EAGAIN: queue drained
        }
        set_no_sigpipe(cfd);
        set_blocking(cfd);  // macOS/BSD inherit O_NONBLOCK from the listener
        set_recv_timeout(cfd, std::min(cfg_.timeout_ms, 5000));
        // CHANNEL_SECURITY: before the first byte. A refused peer is
        // dropped, as a bad frame is below; the round deadline names its rank.
        if (!hook_.accepted(&cfd)) continue;
        TpRequest req{};
        if (read_full(cfd, &req, sizeof(req)) != sizeof(req)) {
          hook_.close_fd(cfd);  // peer died before requesting — the deadline names it
          continue;
        }
        if (req.magic != kTpMagic || req.version != kTpVersion ||
            req.rank <= 0 || req.rank >= world ||
            (req.kind != kKindBatch && req.kind != kKindBarrier)) {
          std::fprintf(stderr,
                       "tnd_tp_batch rank 0: bad request frame (magic %08x ver "
                       "%u rank %d kind %u) — dropping peer\n",
                       req.magic, req.version, req.rank, req.kind);
          std::fflush(stderr);
          hook_.close_fd(cfd);
          continue;
        }
        parked_.push_back(Parked{cfd, req.kind, req.id, req.rank, req.reserved1});
      }
    }

    // 2b. A parked peer went readable: EOF or junk — it can never complete
    //     its round, so fail loudly naming it now instead of at the deadline.
    for (size_t pi = 1; pi < pfds.size(); ++pi) {
      if (pfds[pi].revents == 0) continue;
      const size_t idx = pi - 1;
      if (idx >= parked_.size()) break;  // list grew in 2a; re-poll
      const Parked p = parked_[idx];
      parked_.erase(parked_.begin() + static_cast<long>(idx));
      hook_.close_fd(p.fd);
      fail(p.rank, "disconnected mid-round");
    }
  }
}

// ---------------------------------------------------------------------------
// Rank r>0: fetch
// ---------------------------------------------------------------------------

void TpBatchChannel::resolve_endpoint_() {
  if (server_sin_valid_) return;
  addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo *res = nullptr;
  const std::string port_str = std::to_string(resolved_port_);
  const int rc =
      ::getaddrinfo(resolved_addr_.c_str(), port_str.c_str(), &hints, &res);
  if (rc != 0 || res == nullptr) {
    throw std::runtime_error("tnd_tp_batch rank " + std::to_string(cfg_.rank) +
                             ": cannot resolve rank 0 at " + resolved_addr_ +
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
    throw std::runtime_error("tnd_tp_batch rank " + std::to_string(cfg_.rank) + ": cannot resolve rank 0 at " +
                             resolved_addr_ + " (no AF_INET result)");
  }
  server_sin_valid_ = true;
}

std::vector<uint8_t> TpBatchChannel::fetch_round_(uint32_t kind, int64_t id,
                                                  int32_t report,
                                                  int32_t wait_ms,
                                                  int32_t connect_ms) {
  resolve_endpoint_();
  const std::string what =
      std::string(kind == kKindBarrier ? "barrier " : "step ") +
      std::to_string(id);
  const int32_t reach_ms = connect_ms > 0 ? connect_ms : cfg_.timeout_ms;
  const auto deadline = clk::now() + std::chrono::milliseconds(reach_ms);

  // Connect with retry — rank 0 may start later than this rank under any
  // launcher (the ep_nccl.cpp:fetch_unique_id pattern).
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
          "tnd_tp_batch rank " + std::to_string(cfg_.rank) + " " + what +
          ": could not reach rank 0 at " + resolved_addr_ + ":" +
          std::to_string(resolved_port_) + " within " +
          std::to_string(reach_ms) +
          "ms (check MASTER_ADDR/TND_TP_BATCH_PORT and that all " +
          std::to_string(cfg_.world_size) + " ranks launched)");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }

  // CHANNEL_SECURITY: before the first byte. A refusal is a verdict,
  // so this does not go back into the retry loop above; the rank's step fails.
  if (!hook_.connected(&fd, 0)) {
    throw std::runtime_error(
        "tnd_tp_batch rank " + std::to_string(cfg_.rank) + " " + what +
        ": the channel_security provider refused the connection to rank 0 at " +
        resolved_addr_ + ":" + std::to_string(resolved_port_) +
        " (fail closed, no retry; the provider's reason is in the line above)");
  }

  // broadcast() and barrier() wait 2x the round timeout, so rank 0's round
  // deadline always fires first: the named error frame is the primary
  // loud-abort signal, this is the backstop for a dead rank 0. follow() may
  // wait without a deadline; a dead rank 0 then shows as a reset connection.
  if (wait_ms > 0) set_recv_timeout(fd, wait_ms);

  TpRequest req{};
  req.magic = kTpMagic;
  req.version = kTpVersion;
  req.id = id;
  req.rank = cfg_.rank;
  req.kind = kind;
  req.reserved1 = report;

  TpResponse resp{};
  bool io_ok = write_full(fd, &req, sizeof(req)) == sizeof(req) &&
               read_full(fd, &resp, sizeof(resp)) == sizeof(resp);
  std::vector<uint8_t> payload;
  if (io_ok && !(resp.flags & kFlagError) && resp.payload_len > 0) {
    if (resp.payload_len > kMaxPayloadBytes) {
      hook_.close_fd(fd);
      throw std::runtime_error("tnd_tp_batch rank " +
                               std::to_string(cfg_.rank) + " " + what +
                               ": absurd payload_len " +
                               std::to_string(resp.payload_len) +
                               " from rank 0 (protocol violation)");
    }
    payload.resize(resp.payload_len);
    io_ok = read_full(fd, payload.data(), payload.size()) == payload.size();
  }
  hook_.close_fd(fd);

  if (!io_ok) {
    throw std::runtime_error(
        "tnd_tp_batch rank " + std::to_string(cfg_.rank) + " " + what +
        ": exchange with rank 0 failed (timeout, or rank 0 died mid-round — "
        "the group aborts loudly, plan composition rule 5)");
  }
  if (resp.magic != kTpMagic || resp.version != kTpVersion ||
      resp.id != id || resp.kind != kind) {
    throw std::runtime_error(
        "tnd_tp_batch rank " + std::to_string(cfg_.rank) + " " + what +
        ": protocol violation from rank 0 (magic/version/id/kind echo "
        "mismatch)");
  }
  if (resp.flags & kFlagError) {
    throw std::runtime_error(
        "tnd_tp_batch rank " + std::to_string(cfg_.rank) + " " + what +
        ": broadcast round FAILED — rank " +
        (resp.error_code > 0
             ? std::to_string(static_cast<int64_t>(resp.error_code) - 1)
             : std::string("<unknown>")) +
        " did not fetch before rank 0's round deadline (dead or desynced; "
        "the group aborts loudly, plan composition rule 5)");
  }
  return payload;
}

// ---------------------------------------------------------------------------
// Env bridge
// ---------------------------------------------------------------------------

bool tp_batch_env_present() {
  const char *e = std::getenv("TND_TP_WORLD_SIZE");
  return e != nullptr && e[0] != '\0';
}

TpBatchChannelConfig tp_batch_config_from_env() {
  TpBatchChannelConfig cfg;
  const char *world = std::getenv("TND_TP_WORLD_SIZE");
  cfg.world_size = world ? std::atoi(world) : 1;
  const char *rank = std::getenv("TND_TP_RANK");
  cfg.rank = rank ? std::atoi(rank) : 0;
  if (cfg.world_size < 1 || cfg.rank < 0 || cfg.rank >= cfg.world_size) {
    throw std::runtime_error(
        "tnd_tp_batch env: invalid TND_TP_WORLD_SIZE/TND_TP_RANK (" +
        std::to_string(cfg.world_size) + "/" + std::to_string(cfg.rank) +
        ") — refusing to start a partial TP group (plan composition rule 5)");
  }
  const char *to = std::getenv("TND_TP_BATCH_TIMEOUT_MS");
  if (to && to[0] != '\0') cfg.timeout_ms = std::atoi(to);
  const char *fw = std::getenv("TND_TP_FOLLOW_WAIT_MS");
  if (fw && fw[0] != '\0') cfg.follow_wait_ms = std::atoi(fw);
  if (cfg.follow_wait_ms < 0) {
    throw std::runtime_error("tnd_tp_batch env: TND_TP_FOLLOW_WAIT_MS=" +
                             std::string(fw) +
                             " is negative (0 means no deadline)");
  }
  const char *ae = std::getenv("TND_TP_ASSERT_EQUAL");
  cfg.assert_equal = ae && ae[0] != '\0' && ae[0] != '0';
  return cfg;
}

} // namespace tnd
