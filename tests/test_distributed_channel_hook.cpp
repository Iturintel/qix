// The CHANNEL_SECURITY call sites of the rank sockets.
//
// Two ranks of one channel run in this process. Rank 1 reaches rank 0 through
// `Recorder`, a TCP relay that keeps every byte of each direction, so a test
// reads what went on the wire.
//
//   * No provider: the bytes of a TP barrier, a TP publish/follow and a convoy
//     round are the bytes recorded on the commit before the hook existed
//     (the kGolden* constants). This is the gate "with the builtin the sockets
//     behave byte for byte as today".
//   * A passing provider (tests/plugins/fixture_plugin.c, FX_CHAN): the same
//     bytes, and exactly one on_connect per connect and one on_accept per
//     accept, each with the channel id, the local rank and the peer rank the
//     header defines, and one close per session.
//   * A refusing provider: the connect side throws without retrying and no byte
//     is sent; the accept side drops the peer, sends nothing and keeps
//     listening. A provider that asks for the per-frame seal is refused too.
//
// The NCCL id rendezvous of tp_nccl.cpp and ep_nccl.cpp lives in
// rank_id_rendezvous.cpp (libtnd_paged_core), so the RankId* tests below run
// its accept and connect sites on a host. The two NCCL files themselves are
// one call each into it, and no host build compiles them.
#include <gtest/gtest.h>
#include <dlfcn.h>
#include <sys/stat.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include "csrc/distributed/channel_hook.h"
#include "csrc/distributed/convoy_coordinator.h"
#include "csrc/distributed/rank_id_rendezvous.h"
#include "csrc/distributed/tp_batch_channel.h"
#include "csrc/plugin_host/plugin_host.h"

namespace {

using clk = std::chrono::steady_clock;

int listen_loopback(int32_t *port) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  EXPECT_GE(fd, 0);
  int one = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(static_cast<uint16_t>(*port));
  EXPECT_EQ(::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)), 0);
  socklen_t len = sizeof(addr);
  EXPECT_EQ(::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len), 0);
  *port = ntohs(addr.sin_port);
  EXPECT_EQ(::listen(fd, 16), 0);
  return fd;
}

int32_t free_port() {
  int32_t port = 0;
  ::close(listen_loopback(&port));
  return port;
}

// One relayed connection: what the dialling rank sent, and what rank 0 sent.
struct Flow {
  std::vector<uint8_t> to_rank0;
  std::vector<uint8_t> from_rank0;
};

// A TCP relay on loopback. Each connection it accepts is relayed to
// `upstream_port` on its own thread, and recorded when it ends. Connections are
// relayed side by side because a convoy rank holds its heartbeat link (PR #1036)
// open while it dials its rounds: one connection at a time stalled every round
// behind that link.
class Recorder {
 public:
  explicit Recorder(int32_t upstream_port) : upstream_(upstream_port) {
    lfd_ = listen_loopback(&port_);
    thread_ = std::thread([this] { run(); });
  }
  ~Recorder() {
    stop_.store(true);
    thread_.join();
    for (std::thread &t : relays_) t.join();
    ::close(lfd_);
  }
  int32_t port() const { return port_; }
  std::vector<Flow> flows() {
    std::lock_guard<std::mutex> lk(mu_);
    return flows_;
  }
  // Wait until `n` connections were relayed to their end.
  bool wait_flows(size_t n, int ms = 5000) {
    const auto until = clk::now() + std::chrono::milliseconds(ms);
    while (clk::now() < until) {
      if (flows().size() >= n) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return false;
  }

 private:
  void run() {
    while (!stop_.load()) {
      pollfd p{lfd_, POLLIN, 0};
      if (::poll(&p, 1, 20) <= 0) continue;
      const int c = ::accept(lfd_, nullptr, nullptr);
      if (c < 0) continue;
      relays_.emplace_back([this, c] { relay(c); });
    }
  }
  void relay(int c) {
    Flow f;
    const int u = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(upstream_));
    bool c_open = true, u_open = ::connect(u, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0;
    if (!u_open) c_open = false;
    uint8_t buf[65536];
    while ((c_open || u_open) && !stop_.load()) {
      pollfd p[2] = {{c, static_cast<short>(c_open ? POLLIN : 0), 0},
                     {u, static_cast<short>(u_open ? POLLIN : 0), 0}};
      if (::poll(p, 2, 20) <= 0) continue;
      if (c_open && (p[0].revents & (POLLIN | POLLHUP | POLLERR))) {
        const ssize_t n = ::read(c, buf, sizeof(buf));
        if (n > 0) {
          f.to_rank0.insert(f.to_rank0.end(), buf, buf + n);
          if (::send(u, buf, static_cast<size_t>(n), MSG_NOSIGNAL) != n) u_open = c_open = false;
        } else {
          c_open = false;
          ::shutdown(u, SHUT_WR);
          // A dialler that left without sending a byte gets no answer: rank 0
          // may not even be accepting. End the relay here.
          if (f.to_rank0.empty()) u_open = false;
        }
      }
      if (u_open && (p[1].revents & (POLLIN | POLLHUP | POLLERR))) {
        const ssize_t n = ::read(u, buf, sizeof(buf));
        if (n > 0) {
          f.from_rank0.insert(f.from_rank0.end(), buf, buf + n);
          if (::send(c, buf, static_cast<size_t>(n), MSG_NOSIGNAL) != n) u_open = c_open = false;
        } else {
          u_open = false;
          ::shutdown(c, SHUT_WR);
        }
      }
    }
    ::close(c);
    ::close(u);
    std::lock_guard<std::mutex> lk(mu_);
    flows_.push_back(std::move(f));
  }

  int32_t upstream_;
  int32_t port_ = 0;
  int lfd_ = -1;
  std::atomic<bool> stop_{false};
  std::mutex mu_;
  std::vector<Flow> flows_;
  std::thread thread_;
  std::vector<std::thread> relays_;  // only the accept thread touches it until ~Recorder
};

// FNV-1a 64 over the byte count and the bytes, so a change of length shows too.
uint64_t digest(const std::vector<uint8_t> &b) {
  uint64_t h = 1469598103934665603ULL;
  auto mix = [&h](uint8_t x) {
    h ^= x;
    h *= 1099511628211ULL;
  };
  for (int i = 0; i < 8; ++i) mix(static_cast<uint8_t>(b.size() >> (8 * i)));
  for (uint8_t x : b) mix(x);
  return h;
}

struct Wire {
  size_t to_len = 0, from_len = 0;
  uint64_t to = 0, from = 0;
  bool operator==(const Wire &o) const {
    return to_len == o.to_len && from_len == o.from_len && to == o.to && from == o.from;
  }
};
Wire wire_of(const Flow &f) {
  return {f.to_rank0.size(), f.from_rank0.size(), digest(f.to_rank0), digest(f.from_rank0)};
}
std::ostream &operator<<(std::ostream &os, const Wire &w) {
  return os << "{" << w.to_len << ", " << w.from_len << ", 0x" << std::hex << w.to << "ULL, 0x"
            << w.from << "ULL}" << std::dec;
}

// The bytes on the wire at 8ca1b470a, the commit before the hook: recorded by
// running these exchanges on that build (x86_64, little endian). A change here
// is a wire-format change, which this ticket must not make.
// kGoldenConvoyRound was re-recorded on 9d3f13d13 (2026-11-29), the commit before
// the heartbeat channel: PR #1036 changed the convoy frames (version 7), so the
// 8ca1b470a value no longer held. Recorded three times, the same each time.
const Wire kGoldenTpBarrier = {32, 32, 0xa9f31fe1e502d6bULL, 0x155bae5dc381f4baULL};
const Wire kGoldenTpPublish = {32, 244, 0xd00a4f33b688688bULL, 0xaf3b534016ceb45fULL};
const Wire kGoldenConvoyRound = {40, 56, 0x1f16c422d4093b4eULL, 0x31569088e808c7f0ULL};

tnd::TpBatchChannelConfig tp_cfg(int32_t rank, int32_t port, int32_t timeout_ms = 30000) {
  tnd::TpBatchChannelConfig cfg;
  cfg.world_size = 2;
  cfg.rank = rank;
  cfg.master_addr = "127.0.0.1";
  cfg.port = port;
  cfg.timeout_ms = timeout_ms;
  return cfg;
}

tnd::TpBatchFrame step_frame() {
  tnd::TpBatchFrame f;
  f.num_reqs = 2;
  f.num_tokens = 3;
  f.num_decodes = 1;
  f.num_prefills = 1;
  f.max_seq_len = 9;
  f.token_ids = {11, 22, 33};
  f.positions = {8, 0, 1};
  f.slot_mapping = {40, 41, 42};
  f.block_table = {1, 2, 3, 4};
  f.seq_lens = {9, 2};
  f.query_start_loc = {0, 1, 3};
  f.sample_indices = {0, 2};
  f.finished = {77};
  return f;
}

tnd::ConvoyConfig convoy_cfg(int32_t rank, int32_t port, int32_t timeout_ms = 30000) {
  tnd::ConvoyConfig cfg;
  cfg.world_size = 2;
  cfg.rank = rank;
  cfg.master_addr = "127.0.0.1";
  cfg.port = port;
  cfg.timeout_ms = timeout_ms;
  return cfg;
}

// A TP barrier and a TP publish/follow between rank 0 and rank 1; returns the
// two relayed connections of rank 1, in order.
std::vector<Flow> tp_exchange() {
  const int32_t port = free_port();
  tnd::TpBatchChannel rank0(tp_cfg(0, port));
  Recorder rec(port);
  tnd::TpBatchChannel rank1(tp_cfg(1, rec.port()));
  std::string err;
  std::thread peer([&] {
    try {
      rank1.barrier(7);
      rank1.follow(3, 5);
    } catch (const std::exception &e) {
      err = e.what();
    }
  });
  rank0.barrier(7);
  const std::vector<int32_t> reports = rank0.publish(3, step_frame());
  peer.join();
  EXPECT_EQ(err, "");
  EXPECT_EQ(reports.size(), 2u);
  if (reports.size() == 2) EXPECT_EQ(reports[1], 5);
  EXPECT_TRUE(rec.wait_flows(2));
  return rec.flows();
}

// One convoy round of two ranks; returns rank 1's relayed connection.
std::vector<Flow> convoy_exchange() {
  const int32_t port = free_port();
  tnd::ConvoyCoordinator rank0(convoy_cfg(0, port));
  Recorder rec(port);
  tnd::ConvoyCoordinator rank1(convoy_cfg(1, rec.port()));
  std::string err;
  std::thread peer([&] {
    try {
      rank1.rendezvous(0, 5, 0);
    } catch (const std::exception &e) {
      err = e.what();
    }
  });
  const tnd::ConvoyState st = rank0.rendezvous(0, 3, 0);
  peer.join();
  EXPECT_EQ(err, "");
  EXPECT_EQ(st.T_group, 8);  // max(3, 5) rounded up to the graph bucket
  EXPECT_TRUE(rec.wait_flows(1));
  return rec.flows();
}

// A library the test keeps mapped, so its counters outlive the host's dlclose.
struct Held {
  explicit Held(const std::string &path) : h(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {}
  ~Held() {
    if (h) dlclose(h);
  }
  void *h;
};

// tests/plugins/fixture_plugin.c, FX_CHAN.
enum { kConnects, kAccepts, kCloses, kFrames, kBadCtx, kConnectChannel, kConnectLocal,
       kConnectPeer, kAcceptChannel, kAcceptLocal, kAcceptPeer,
       kConnectBy, kAcceptBy = kConnectBy + 8 };  // calls by channel id 0..7
constexpr int kRefuseConnect = 1, kRefuseAccept = 2, kSealConnect = 4;
constexpr int kOnlyHeartbeat = 8;  // the refuse bits apply to channel 6 only
constexpr int kChConvoy = 3, kChHeartbeat = 6;  // TND_CH_EP_CONVOY, TND_CH_EP_HEARTBEAT

class ChannelHookTest : public ::testing::Test {
 protected:
  void SetUp() override {
    tnd_ph_reset_for_test();
    unsetenv("TND_PLUGIN_CONFIG");
  }
  void TearDown() override { tnd_ph_reset_for_test(); }

  // Load the counting provider as a rank would, in `mode`.
  void load_provider(int mode) {
    const std::string so = std::string(TND_TEST_PLUGIN_DIR) + "/libtnd_fx_chan.so";
    held_ = std::make_unique<Held>(so);
    ASSERT_NE(held_->h, nullptr) << dlerror();
    get_ = reinterpret_cast<long (*)(int)>(dlsym(held_->h, "fx_chan_get"));
    auto set = reinterpret_cast<void (*)(int)>(dlsym(held_->h, "fx_chan_set_mode"));
    ASSERT_NE(get_, nullptr);
    ASSERT_NE(set, nullptr);
    set(mode);
    const std::string dir = std::string(TND_TEST_PLUGIN_DIR) + "/chan-" + std::to_string(::getpid());
    ::mkdir(dir.c_str(), 0700);
    const std::string cfg = dir + "/plugins.json";
    std::ofstream(cfg) << "{\"version\":1,\"plugins\":[{\"name\":\"fx\",\"path\":\"" << so
                       << "\",\"kinds\":[\"channel_security\"]}]}";
    char why[512] = {0};
    ASSERT_EQ(tnd_ph_load(TND_PH_ROLE_RANK, cfg.c_str(), why, sizeof why), TND_PH_OK) << why;
    ASSERT_NE(tnd_ph_provider(TND_KIND_CHANNEL_SECURITY_ID, nullptr), nullptr);
  }
  long got(int which) const { return get_(which); }

  static constexpr uint32_t TND_KIND_CHANNEL_SECURITY_ID = 14;  // tnd_plugin.h
  std::unique_ptr<Held> held_;
  long (*get_)(int) = nullptr;
};

TEST_F(ChannelHookTest, NoProviderLeavesTheWireBytesAsTheyWere) {
  ASSERT_EQ(tnd_ph_provider(TND_KIND_CHANNEL_SECURITY_ID, nullptr), nullptr);
  const std::vector<Flow> tp = tp_exchange();
  ASSERT_EQ(tp.size(), 2u);
  EXPECT_EQ(wire_of(tp[0]), kGoldenTpBarrier) << wire_of(tp[0]);
  EXPECT_EQ(wire_of(tp[1]), kGoldenTpPublish) << wire_of(tp[1]);
  const std::vector<Flow> convoy = convoy_exchange();
  ASSERT_EQ(convoy.size(), 1u);
  EXPECT_EQ(wire_of(convoy[0]), kGoldenConvoyRound) << wire_of(convoy[0]);
  // The builtin makes no provider call and opens no library.
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_DLOPENS), 0u);
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_PROVIDER_CALLS), 0u);
  EXPECT_FALSE(tnd::distributed::ChannelHook(tnd::distributed::RankChannel::kTpBatch, 0)
                   .has_provider());
}

TEST_F(ChannelHookTest, AProviderSeesOneCallPerConnectAndPerAccept) {
  load_provider(0);
  // TP batch: two connections (a barrier, a publish). Rank 1 dials rank 0.
  const uint64_t calls0 = tnd_ph_calls(TND_KIND_CHANNEL_SECURITY_ID);
  const uint64_t sum0 = tnd_ph_counter(TND_PH_COUNT_PROVIDER_CALLS);
  const std::vector<Flow> tp = tp_exchange();
  ASSERT_EQ(tp.size(), 2u);
  EXPECT_EQ(got(kConnects), 2);
  EXPECT_EQ(got(kAccepts), 2);
  EXPECT_EQ(got(kConnectChannel), 1);  // TND_CH_TP_BATCH
  EXPECT_EQ(got(kConnectLocal), 1);
  EXPECT_EQ(got(kConnectPeer), 0);
  EXPECT_EQ(got(kAcceptChannel), 1);
  EXPECT_EQ(got(kAcceptLocal), 0);
  EXPECT_EQ(got(kAcceptPeer), -1);  // not known at accept
  EXPECT_EQ(got(kCloses), 4);       // one per session: 2 dialled, 2 accepted
  EXPECT_EQ(got(kFrames), 0);       // no per-frame call in this build
  EXPECT_EQ(got(kBadCtx), 0);
  // Host plan P14: the engine counted every call it made into the provider, so the
  // host's count equals the fixture's own (2 connects + 2 accepts + 4 closes = 8).
  EXPECT_EQ(tnd_ph_calls(TND_KIND_CHANNEL_SECURITY_ID) - calls0,
            static_cast<uint64_t>(got(kConnects) + got(kAccepts) + got(kCloses)));
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_PROVIDER_CALLS) - sum0, 8u);
  // A provider that passes changes no byte.
  EXPECT_EQ(wire_of(tp[0]), kGoldenTpBarrier) << wire_of(tp[0]);
  EXPECT_EQ(wire_of(tp[1]), kGoldenTpPublish) << wire_of(tp[1]);

  // Convoy: both ranks dial rank 0's coordinator once per round. Each rank also
  // keeps a heartbeat link, which is channel 6 (TheHeartbeatCallsTheProvider...).
  load_provider(0);
  const uint64_t calls1 = tnd_ph_calls(TND_KIND_CHANNEL_SECURITY_ID);
  const std::vector<Flow> convoy = convoy_exchange();
  ASSERT_EQ(convoy.size(), 1u);
  EXPECT_EQ(got(kConnectBy + 3), 2);  // TND_CH_EP_CONVOY
  EXPECT_EQ(got(kAcceptBy + 3), 2);
  EXPECT_EQ(got(kConnectBy + 6), 2);  // TND_CH_EP_HEARTBEAT, one link per rank
  EXPECT_EQ(got(kAcceptBy + 6), 2);
  EXPECT_EQ(got(kConnects), 4);
  EXPECT_EQ(got(kAccepts), 4);
  EXPECT_EQ(got(kConnectPeer), 0);
  EXPECT_EQ(got(kAcceptLocal), 0);
  EXPECT_EQ(got(kAcceptPeer), -1);
  EXPECT_EQ(got(kCloses), 8);  // both ranks are gone: every session ended
  EXPECT_EQ(got(kFrames), 0);
  EXPECT_EQ(got(kBadCtx), 0);
  EXPECT_EQ(tnd_ph_calls(TND_KIND_CHANNEL_SECURITY_ID) - calls1,
            static_cast<uint64_t>(got(kConnects) + got(kAccepts) + got(kCloses)));
  // The convoy listener also takes heartbeat links, so with a provider the round
  // names its channel in 4 bytes first (channel_security.h); the frame after
  // them is the old frame, byte for byte.
  ASSERT_GE(convoy[0].to_rank0.size(), 4u);
  uint32_t tag = 0;
  std::memcpy(&tag, convoy[0].to_rank0.data(), sizeof(tag));
  EXPECT_EQ(tag, tnd::distributed::kChannelTagBase | 3u);
  Flow untagged = convoy[0];
  untagged.to_rank0.erase(untagged.to_rank0.begin(), untagged.to_rank0.begin() + 4);
  EXPECT_EQ(wire_of(untagged), kGoldenConvoyRound) << wire_of(untagged);
}

TEST_F(ChannelHookTest, ARefusedConnectFailsClosedWithoutARetry) {
  load_provider(kRefuseConnect);
  const int32_t port = free_port();
  tnd::TpBatchChannel rank0(tp_cfg(0, port));
  Recorder rec(port);
  tnd::TpBatchChannel rank1(tp_cfg(1, rec.port()));
  const auto t0 = clk::now();
  try {
    rank1.barrier(7);
    FAIL() << "a refused connect returned";
  } catch (const std::exception &e) {
    EXPECT_NE(std::string(e.what()).find("channel_security"), std::string::npos) << e.what();
  }
  // No retry until the 30 s round budget: the refusal ends the call at once.
  EXPECT_LT(std::chrono::duration_cast<std::chrono::milliseconds>(clk::now() - t0).count(), 5000);
  EXPECT_EQ(got(kConnects), 1);
  EXPECT_EQ(got(kCloses), 0);  // a refusing provider keeps no session
  ASSERT_TRUE(rec.wait_flows(1));
  EXPECT_EQ(rec.flows()[0].to_rank0.size(), 0u);  // not one byte was sent

  // The convoy's connect side fails the same way.
  load_provider(kRefuseConnect);
  // A bare listener stands in for rank 0: connect(2) succeeds from its backlog.
  int32_t cport = 0;
  const int lfd = listen_loopback(&cport);
  tnd::ConvoyCoordinator c1(convoy_cfg(1, cport));
  try {
    c1.rendezvous(0, 1, 0);
    FAIL() << "a refused convoy connect returned";
  } catch (const std::exception &e) {
    EXPECT_NE(std::string(e.what()).find("channel_security"), std::string::npos) << e.what();
  }
  // The round's connect, once. (c1's heartbeat link is refused too, on its own
  // channel 6, so the totals are not checked here.)
  EXPECT_EQ(got(kConnectBy + 3), 1);  // TND_CH_EP_CONVOY
  ::close(lfd);
}

TEST_F(ChannelHookTest, ARefusedAcceptDropsThePeerAndSendsNothing) {
  load_provider(kRefuseAccept);
  const int32_t port = free_port();
  tnd::TpBatchChannel rank0(tp_cfg(0, port, 400));
  Recorder rec(port);
  tnd::TpBatchChannel rank1(tp_cfg(1, rec.port(), 400));
  std::string peer_err;
  std::thread peer([&] {
    try {
      rank1.barrier(7);
    } catch (const std::exception &e) {
      peer_err = e.what();
    }
  });
  std::string err;
  try {
    rank0.barrier(7);
  } catch (const std::exception &e) {
    err = e.what();
  }
  peer.join();
  // Rank 0 kept listening; its round deadline names the rank that never got in.
  EXPECT_NE(err.find("rank 1"), std::string::npos) << err;
  EXPECT_NE(peer_err, "");
  EXPECT_EQ(got(kAccepts), 1);
  EXPECT_EQ(got(kCloses), 1);  // rank 1's own outgoing session
  ASSERT_TRUE(rec.wait_flows(1));
  EXPECT_EQ(rec.flows()[0].from_rank0.size(), 0u);  // rank 0 answered with no byte
}

TEST_F(ChannelHookTest, AProviderThatAsksForTheSealIsRefused) {
  load_provider(kSealConnect);
  const int32_t port = free_port();
  tnd::TpBatchChannel rank0(tp_cfg(0, port));
  Recorder rec(port);
  tnd::TpBatchChannel rank1(tp_cfg(1, rec.port()));
  EXPECT_THROW(rank1.barrier(7), std::runtime_error);
  EXPECT_EQ(got(kConnects), 1);
  EXPECT_EQ(got(kCloses), 1);  // the session it set is ended
  EXPECT_EQ(got(kFrames), 0);
  ASSERT_TRUE(rec.wait_flows(1));
  EXPECT_EQ(rec.flows()[0].to_rank0.size(), 0u);  // no plain frame on a channel it wanted sealed
}

// ---- the NCCL id rendezvous (tp_nccl.cpp, ep_nccl.cpp) ----------------------

struct RankIdRun {
  std::string serve_err, fetch_err;
  std::vector<uint8_t> fetched;
  std::vector<Flow> flows;
  int64_t serve_ms = 0, fetch_ms = 0;
};

// Rank 0 serves a 128-byte id; rank 1 fetches it through the Recorder.
RankIdRun rank_id_exchange(tnd::distributed::RankChannel ch, int budget_ms) {
  using namespace tnd::distributed;
  const RankIdRendezvous r{ch, ch == RankChannel::kTpNcclBoot ? "tnd_tp" : "tnd_ep", "test id rendezvous",
                           "MASTER_ADDR", std::chrono::milliseconds(budget_ms)};
  std::vector<uint8_t> id(128);
  for (size_t i = 0; i < id.size(); ++i) id[i] = static_cast<uint8_t>(0x40 + i);
  RankIdRun out;
  out.fetched.assign(128, 0);
  const int32_t port = free_port();
  std::thread rank0([&] {
    const auto t0 = clk::now();
    try {
      serve_rank_id(r, id.data(), id.size(), 2, 0, "127.0.0.1", port);
    } catch (const std::exception &e) {
      out.serve_err = e.what();
    }
    out.serve_ms = std::chrono::duration_cast<std::chrono::milliseconds>(clk::now() - t0).count();
  });
  // The peer retries until rank 0 listens; the Recorder dials rank 0 per flow.
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  Recorder rec(port);
  const auto t0 = clk::now();
  try {
    fetch_rank_id(r, out.fetched.data(), out.fetched.size(), "127.0.0.1", rec.port(), 1);
  } catch (const std::exception &e) {
    out.fetch_err = e.what();
  }
  out.fetch_ms = std::chrono::duration_cast<std::chrono::milliseconds>(clk::now() - t0).count();
  rank0.join();
  rec.wait_flows(1);
  out.flows = rec.flows();
  return out;
}

TEST_F(ChannelHookTest, RankIdRendezvousWireIsTheRankThenTheId) {
  // No provider: the peer sends its rank (int32) and gets the 128 id bytes.
  for (auto ch : {tnd::distributed::RankChannel::kTpNcclBoot, tnd::distributed::RankChannel::kEpNcclBoot}) {
    const RankIdRun run = rank_id_exchange(ch, 5000);
    ASSERT_EQ(run.serve_err, "");
    ASSERT_EQ(run.fetch_err, "");
    ASSERT_EQ(run.flows.size(), 1u);
    const int32_t one = 1;
    const auto &up = run.flows[0].to_rank0;
    const auto &down = run.flows[0].from_rank0;
    ASSERT_EQ(up.size(), sizeof one);
    EXPECT_EQ(std::memcmp(up.data(), &one, sizeof one), 0);
    ASSERT_EQ(down.size(), 128u);
    for (size_t i = 0; i < down.size(); ++i) ASSERT_EQ(static_cast<uint8_t>(down[i]), 0x40 + i);
    EXPECT_EQ(run.fetched[0], 0x40);
    EXPECT_EQ(run.fetched[127], 0x40 + 127);
  }
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_PROVIDER_CALLS), 0u);
}

TEST_F(ChannelHookTest, RankIdRendezvousCallsTheProviderOncePerSide) {
  const struct { tnd::distributed::RankChannel ch; long id; } cases[] = {
      {tnd::distributed::RankChannel::kTpNcclBoot, 2},   // TND_CH_TP_NCCL_BOOT
      {tnd::distributed::RankChannel::kEpNcclBoot, 4}};  // TND_CH_EP_NCCL_BOOT
  for (const auto &c : cases) {
    load_provider(0);
    const RankIdRun run = rank_id_exchange(c.ch, 5000);
    ASSERT_EQ(run.serve_err, "");
    ASSERT_EQ(run.fetch_err, "");
    EXPECT_EQ(got(kConnects), 1);
    EXPECT_EQ(got(kAccepts), 1);
    EXPECT_EQ(got(kConnectChannel), c.id);
    EXPECT_EQ(got(kConnectLocal), 1);
    EXPECT_EQ(got(kConnectPeer), 0);
    EXPECT_EQ(got(kAcceptChannel), c.id);
    EXPECT_EQ(got(kAcceptLocal), 0);
    EXPECT_EQ(got(kAcceptPeer), -1);
    EXPECT_EQ(got(kCloses), 2);
    EXPECT_EQ(got(kFrames), 0);
    EXPECT_EQ(run.fetched[127], 0x40 + 127);
  }
}

TEST_F(ChannelHookTest, RankIdRendezvousARefusedAcceptEndsAtTheBudgetNotNever) {
  // The hang this pins: rank 0 used to return to an accept(2) with no deadline
  // in tp_nccl.cpp after the provider refused the only peer.
  load_provider(kRefuseAccept);
  const RankIdRun run = rank_id_exchange(tnd::distributed::RankChannel::kTpNcclBoot, 600);
  EXPECT_NE(run.serve_err.find("timed out waiting for peer 1/1"), std::string::npos) << run.serve_err;
  EXPECT_NE(run.serve_err.find("refused 1 connection"), std::string::npos) << run.serve_err;
  EXPECT_LT(run.serve_ms, 5000);
  EXPECT_NE(run.fetch_err.find("truncated"), std::string::npos) << run.fetch_err;
  EXPECT_EQ(got(kAccepts), 1);
  ASSERT_EQ(run.flows.size(), 1u);
  EXPECT_EQ(run.flows[0].from_rank0.size(), 0u);  // rank 0 sent no id byte
}

TEST_F(ChannelHookTest, RankIdRendezvousARefusedConnectFailsAtOnce) {
  load_provider(kRefuseConnect);
  const RankIdRun run = rank_id_exchange(tnd::distributed::RankChannel::kEpNcclBoot, 600);
  EXPECT_NE(run.fetch_err.find("channel_security provider refused"), std::string::npos) << run.fetch_err;
  EXPECT_LT(run.fetch_ms, 500);  // no retry until the budget
  EXPECT_EQ(got(kConnects), 1);
  // Rank 0 saw the peer connect and close with no rank: it fails start-up, as
  // it did before the hook for any peer that died mid-handshake.
  EXPECT_NE(run.serve_err.find("bad peer handshake"), std::string::npos) << run.serve_err;
  for (const Flow &f : run.flows) EXPECT_EQ(f.to_rank0.size(), 0u);
}

// ---- the convoy heartbeat (PR #1036, D46 step 2b) ---------------------------

// Wait for `pred`, up to `ms`.
template <typename F>
bool eventually(F pred, int ms = 5000) {
  const auto until = clk::now() + std::chrono::milliseconds(ms);
  while (clk::now() < until) {
    if (pred()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return pred();
}

uint32_t first_u32(const std::vector<uint8_t> &b) {
  uint32_t v = 0;
  if (b.size() >= sizeof(v)) std::memcpy(&v, b.data(), sizeof(v));
  return v;
}

constexpr uint32_t kBeatMagicOnWire = 0x544E4842;  // "TNHB", convoy_coordinator.cpp

// Rank 1's heartbeat link alone, relayed: open it, let it beat, close it.
Flow heartbeat_link_flow() {
  const int32_t port = free_port();
  tnd::ConvoyCoordinator rank0(convoy_cfg(0, port));
  Recorder rec(port);
  {
    tnd::ConvoyCoordinator rank1(convoy_cfg(1, rec.port()));
    EXPECT_TRUE(eventually([&] { return rank1.beat_link_up(); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(3 * tnd::kConvoyBeatMs));
  }  // rank 1's destructor closes its link
  EXPECT_TRUE(rec.wait_flows(1));
  const std::vector<Flow> flows = rec.flows();
  return flows.empty() ? Flow{} : flows[0];
}

TEST_F(ChannelHookTest, NoProviderTheHeartbeatLinkSendsBeatsOnly) {
  ASSERT_EQ(tnd_ph_provider(TND_KIND_CHANNEL_SECURITY_ID, nullptr), nullptr);
  const Flow f = heartbeat_link_flow();
  // The first bytes are a beat, not a channel tag; whole 40 B beats up and
  // 16 B acks down, as before the hook.
  ASSERT_GE(f.to_rank0.size(), 40u);
  EXPECT_EQ(first_u32(f.to_rank0), kBeatMagicOnWire);
  EXPECT_EQ(f.to_rank0.size() % 40, 0u);
  EXPECT_EQ(f.from_rank0.size() % 16, 0u);
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_PROVIDER_CALLS), 0u);
  EXPECT_FALSE(tnd::distributed::ChannelHook(tnd::distributed::RankChannel::kEpHeartbeat, 1)
                   .has_provider());
}

TEST_F(ChannelHookTest, TheHeartbeatCallsTheProviderWithItsOwnChannel) {
  load_provider(0);
  const uint64_t calls0 = tnd_ph_calls(TND_KIND_CHANNEL_SECURITY_ID);
  const int32_t port = free_port();
  {
    tnd::ConvoyCoordinator rank0(convoy_cfg(0, port));
    tnd::ConvoyCoordinator rank1(convoy_cfg(1, port));
    // Both ranks' links (rank 0's over loopback): one connect and one accept
    // each, all on TND_CH_EP_HEARTBEAT, and rank 0 registered both links.
    ASSERT_TRUE(eventually([&] {
      return rank0.liveness_stats().links_open == 2 && got(kAcceptBy + kChHeartbeat) == 2;
    }));
    EXPECT_EQ(got(kConnectBy + kChHeartbeat), 2);
    EXPECT_EQ(got(kConnectBy + kChConvoy), 0);
    EXPECT_EQ(got(kAcceptBy + kChConvoy), 0);
    EXPECT_EQ(got(kAcceptLocal), 0);
    EXPECT_EQ(got(kAcceptPeer), -1);
    // Beats keep going on the links and call nothing more.
    std::this_thread::sleep_for(std::chrono::milliseconds(4 * tnd::kConvoyBeatMs));
    EXPECT_EQ(got(kConnects), 2);
    EXPECT_EQ(got(kAccepts), 2);
    // A round still names TND_CH_EP_CONVOY on both sides.
    std::string err;
    std::thread peer([&] {
      try {
        rank1.rendezvous(0, 5, 0);
      } catch (const std::exception &e) {
        err = e.what();
      }
    });
    const tnd::ConvoyState st = rank0.rendezvous(0, 3, 0);
    peer.join();
    EXPECT_EQ(err, "");
    EXPECT_EQ(st.T_group, 8);
    EXPECT_EQ(got(kConnectBy + kChConvoy), 2);
    EXPECT_EQ(got(kAcceptBy + kChConvoy), 2);
    EXPECT_EQ(got(kConnectBy + kChHeartbeat), 2);
    EXPECT_EQ(got(kAcceptBy + kChHeartbeat), 2);
  }
  // One close per session: 4 heartbeat ends and 4 round ends.
  EXPECT_EQ(got(kCloses), 8);
  EXPECT_EQ(got(kFrames), 0);
  EXPECT_EQ(got(kBadCtx), 0);
  EXPECT_EQ(tnd_ph_calls(TND_KIND_CHANNEL_SECURITY_ID) - calls0,
            static_cast<uint64_t>(got(kConnects) + got(kAccepts) + got(kCloses)));
}

TEST_F(ChannelHookTest, WithAProviderTheHeartbeatNamesItsChannelFirst) {
  load_provider(0);
  const Flow f = heartbeat_link_flow();
  // 4 plain bytes name the channel (channel_security.h), then the beats as before.
  ASSERT_GE(f.to_rank0.size(), 44u);
  EXPECT_EQ(first_u32(f.to_rank0), tnd::distributed::kChannelTagBase | kChHeartbeat);
  const std::vector<uint8_t> beats(f.to_rank0.begin() + 4, f.to_rank0.end());
  EXPECT_EQ(first_u32(beats), kBeatMagicOnWire);
  EXPECT_EQ(beats.size() % 40, 0u);
}

TEST_F(ChannelHookTest, ARefusedHeartbeatConnectClosesTheLinkAndFailsTheRound) {
  load_provider(kRefuseConnect | kOnlyHeartbeat);
  const int32_t port = free_port();
  tnd::ConvoyCoordinator rank0(convoy_cfg(0, port));
  tnd::ConvoyCoordinator rank1(convoy_cfg(1, port));
  ASSERT_TRUE(eventually([&] { return got(kConnectBy + kChHeartbeat) >= 2; }));
  // No retry: each rank's beat thread called on_connect once and stopped.
  std::this_thread::sleep_for(std::chrono::milliseconds(4 * tnd::kConvoyBeatMs));
  EXPECT_EQ(got(kConnectBy + kChHeartbeat), 2);
  EXPECT_FALSE(rank1.beat_link_up());
  EXPECT_EQ(rank0.liveness_stats().links_open, 0);  // no beat reached rank 0
  // A refusing provider keeps no session on the dialling side. Rank 0 read the
  // tag and accepted (only connects are refused here), then read EOF: its
  // sessions are the only ones ended.
  EXPECT_TRUE(eventually([&] { return got(kCloses) == got(kAcceptBy + kChHeartbeat); }));
  // The open round fails loudly on the closed link, as a refused round socket does.
  const auto t0 = clk::now();
  try {
    rank1.rendezvous(0, 1, 0);
    FAIL() << "a round with a refused heartbeat link returned";
  } catch (const std::exception &e) {
    EXPECT_NE(std::string(e.what()).find("heartbeat link"), std::string::npos) << e.what();
  }
  EXPECT_LT(std::chrono::duration_cast<std::chrono::milliseconds>(clk::now() - t0).count(), 5000);
}

TEST_F(ChannelHookTest, ARefusedHeartbeatAcceptDropsTheLink) {
  load_provider(kRefuseAccept | kOnlyHeartbeat);
  const int32_t port = free_port();
  tnd::ConvoyCoordinator rank0(convoy_cfg(0, port));
  tnd::ConvoyCoordinator rank1(convoy_cfg(1, port));
  ASSERT_TRUE(eventually([&] { return got(kAcceptBy + kChHeartbeat) >= 2; }));
  // Rank 0 dropped both links before their first beat, and each dialler saw
  // its link close for good (it does not reconnect).
  ASSERT_TRUE(eventually([&] { return !rank1.beat_link_up() && !rank0.beat_link_up(); }));
  std::this_thread::sleep_for(std::chrono::milliseconds(4 * tnd::kConvoyBeatMs));
  EXPECT_EQ(rank0.liveness_stats().links_open, 0);
  EXPECT_EQ(got(kAcceptBy + kChHeartbeat), 2);
  EXPECT_EQ(got(kConnectBy + kChHeartbeat), 2);
  EXPECT_EQ(got(kAcceptBy + kChConvoy), 0);
}

TEST_F(ChannelHookTest, ASilentClientDoesNotStopTheHeartbeatAcks) {
  // With a provider, rank 0's server loop once read each new connection's
  // channel tag inline, for up to min(timeout_ms, 5000) ms. A client that
  // connected and sent nothing stopped every ack for that long, so a rank
  // waiting on a round read rank 0 as stopped after its silence window
  // (2 x kConvoyBeatMs) and the group aborted.
  load_provider(0);
  const int32_t port = free_port();
  tnd::ConvoyCoordinator rank0(convoy_cfg(0, port));
  tnd::ConvoyCoordinator rank1(convoy_cfg(1, port));
  ASSERT_TRUE(eventually([&] { return rank0.liveness_stats().links_open == 2; }));
  const int silent = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(silent, 0);
  sockaddr_in sin{};
  sin.sin_family = AF_INET;
  sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  sin.sin_port = htons(static_cast<uint16_t>(port));
  ASSERT_EQ(::connect(silent, reinterpret_cast<sockaddr *>(&sin), sizeof(sin)), 0);
  // Let rank 0 accept it, then hold it silent past both ranks' windows.
  std::this_thread::sleep_for(std::chrono::milliseconds(4 * tnd::kConvoyBeatMs));
  std::string err;
  std::thread peer([&] {
    try {
      rank1.rendezvous(0, 5, 0);
    } catch (const std::exception &e) {
      err = e.what();
    }
  });
  std::string err0;
  tnd::ConvoyState st{};
  try {
    st = rank0.rendezvous(0, 3, 0);
  } catch (const std::exception &e) {
    err0 = e.what();
  }
  peer.join();
  EXPECT_EQ(err, "");
  EXPECT_EQ(err0, "");
  EXPECT_EQ(st.T_group, 8);
  EXPECT_TRUE(rank1.beat_link_up());
  EXPECT_EQ(rank0.liveness_stats().links_open, 2);
  // The silent socket named no channel, so no provider ran on it.
  EXPECT_EQ(got(kAccepts), 4);  // 2 heartbeat links + 2 round sockets
  ::close(silent);
}

}  // namespace
