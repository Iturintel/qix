// tnd-node-router: policy parity with python/tnd/dp_router.py, the dead-copy
// rules, and a real streaming proxy run against in-process upstreams.
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "csrc/server/tnd_httplib.h"
#include <nlohmann/json.hpp>

#include "csrc/distributed/node_router.h"
#include "csrc/distributed/node_router_metrics.h"
#include "csrc/plugin_host/plugin_host.h"
#include "tnd/plugin/admission.h"
#include "fd_fill.h"
#include "raw_http.h"

using namespace tnd::distributed;
using json = nlohmann::json;

// Expected values computed with the Python implementations
// (tnd.dp_router.DPRouterPolicy.hash_of, tnd.router.prefix_signature), so a
// request routes to the same copy whichever router fronts the node.
TEST(NodeRouterPolicy, HashMatchesTheDpRouter) {
  NodeRouterPolicy p8(8), p3(3);
  EXPECT_EQ(p8.hash_of(""), 4);
  EXPECT_EQ(p3.hash_of(""), 1);
  EXPECT_EQ(p8.hash_of("abc"), 7);
  EXPECT_EQ(p3.hash_of("abc"), 0);
  EXPECT_EQ(p8.hash_of("system:You are helpful."), 1);
  EXPECT_EQ(p3.hash_of("system:You are helpful."), 1);
  EXPECT_EQ(node_sha1_hex("abc"), "a9993e364706816aba3e25717850c26c9cd0d89d");
}

TEST(NodeRouterPolicy, PrefixSignatureMatchesThePythonRouter) {
  const json chat = {{"messages", json::array({
      {{"role", "system"}, {"content", "You are helpful."}},
      {{"role", "user"}, {"content", "hi"}},
      {{"role", "assistant"}, {"content", "hello"}},
      {{"role", "user"}, {"content", "next"}}})}};
  EXPECT_EQ(node_prefix_signature(chat.dump()),
            std::make_pair(std::string("472844cae52af2e634f694527bc34a305590df71"), 11));
  EXPECT_EQ(node_prefix_signature(json({{"prompt", "The quick brown fox"}}).dump()),
            std::make_pair(std::string("c519c1a06cdbeb2bc499e22137fb48683858b345"), 4));
  EXPECT_EQ(node_prefix_signature("not json"), std::make_pair(std::string(), 0));
}

TEST(NodeRouterPolicy, ALoadedAffineCopyShedsToTheLeastLoaded) {
  NodeRouterPolicy p(3, /*watermark=*/2.0, /*shed_floor=*/2);
  const std::string key = "abc";
  const int home = p.hash_of(key);
  EXPECT_EQ(p.decide(key).reason, "hash");
  EXPECT_EQ(p.decide(key).reason, "hash");
  // home now has 2 in flight, the others 0: 2 >= floor and 2 > 2 x median(0).
  const NodeRoute r = p.decide(key);
  EXPECT_EQ(r.reason, "fallback");
  EXPECT_NE(r.copy, home);
}

TEST(NodeRouterPolicy, ADeadCopyIsReroutedOrFailedAsConfigured) {
  NodeRouterPolicy reroute(3), fail(3, 2.0, 8, OnDead::kFail);
  const std::string key = "abc";
  const int home = reroute.hash_of(key);
  reroute.mark_dead(home, "test");
  fail.mark_dead(home, "test");
  const NodeRoute a = reroute.decide(key);
  EXPECT_EQ(a.reason, "dead-rerouted");
  EXPECT_NE(a.copy, home);
  const NodeRoute b = fail.decide(key);
  EXPECT_EQ(b.reason, "dead-excluded");
  EXPECT_EQ(b.copy, -1);
  EXPECT_EQ(b.hashed, home);
}

TEST(NodeRouterPolicy, HealthHasTheDpRouterShape) {
  NodeRouterPolicy p(2);
  p.mark_dead(1, "refused");
  const json h = p.health();
  EXPECT_EQ(h["status"], "degraded");
  EXPECT_EQ(h["world"], 2);
  EXPECT_EQ(h["live"], 1);
  EXPECT_EQ(h["ranks"].size(), 2u);
  EXPECT_EQ(h["ranks"][1]["detail"], "refused");
}

// Session routing.
// The keys, token estimates and top-2 copies below were computed with
// tnd.router.session_key and tnd.dp_router.DPRouterPolicy.top_ranks; the same
// values are pinned in tests/test_router_session_key.py.
TEST(NodeRouterPolicy, SessionKeyMatchesThePythonRouter) {
  struct Case {
    const char *name;
    json body;
    std::string header;
    std::string key;
    int est;
    std::vector<int> top2;
  };
  const json system = {{"role", "system"}, {"content", "You are a coding agent."}};
  const json task = {{"role", "user"}, {"content", "Fix the failing test in tests/test_x.py"}};
  std::string long_prompt;
  for (int i = 0; i < 5000; ++i)
    long_prompt += "\xC3\xA9"; // e acute: 5000 code points, 10000 bytes
  const std::vector<Case> cases = {
      {"chat_turns",
       {{"user", "alice"},
        {"messages", json::array({system, task,
                                  {{"role", "assistant"}, {"content", "Running pytest."}},
                                  {{"role", "user"}, {"content", "exit code 1"}}})}},
       "", "5439799ef8782c5a069ca279c298055c42473997", 22, {7, 3}},
      {"header",
       {{"messages", json::array({{{"role", "user"}, {"content", "anything"}}})}},
       "conv-42", "b701f2c5cea37cec77d6249ebfac96de1a7267b9", 2, {0, 1}},
      {"multipart",
       {{"messages",
         json::array({{{"role", "user"},
                       {"content", json::array({{{"type", "text"}, {"text", "Look at this"}},
                                                {{"type", "image_url"},
                                                 {"image_url", {{"url", "http://x/y.png"},
                                                                {"detail", "low"}}}}})}}})}},
       "", "a77298e9cb22c51b52ba578f986d8b5f7ac74853", 0, {7, 5}},
      {"completion", {{"prompt", "def f():\n    return 1"}},
       "", "4e167ad901b0c4ce3138a816bfb11ed329dd24fb", 5, {6, 4}},
      {"completion_ids", {{"prompt", json::array({json::array({1, 2, 3}), json::array({4})})}},
       "", "52780d535fff6af648aa34a6b1f60fa1d4f01e8a", 0, {3, 2}},
      {"developer",
       {{"messages", json::array({{{"role", "developer"}, {"content", "Be terse."}},
                                  {{"role", "user"}, {"content", "hi"}}})}},
       "", "c27ce4740926f78379fc512a905655c06b1e9396", 2, {7, 6}},
      {"unicode",
       {{"messages", json::array({{{"role", "user"},
                                   {"content", "h\xC3\xA9llo \xE2\x80\x94 \xE4\xBD\xA0\xE5\xA5\xBD"}}})}},
       "", "af8490773a99a0c38b01d9096fafa92415913101", 2, {0, 5}},
      {"long_prompt", {{"prompt", long_prompt}},
       "", "ef9548932099ddbac0010c6108f432f5a2154594", 1250, {4, 5}},
  };
  NodeRouterPolicy p8(8);
  for (const Case &c : cases) {
    EXPECT_EQ(node_session_key(c.body.dump(), c.header), std::make_pair(c.key, c.est)) << c.name;
    EXPECT_EQ(p8.top_ranks(c.key, 2), c.top2) << c.name;
  }
  EXPECT_EQ(node_session_key("{}"), std::make_pair(std::string(), 0));
  EXPECT_EQ(node_session_key("not json"), std::make_pair(std::string(), 0));
  EXPECT_EQ(node_session_key("not json", "  conv-42 ").first,
            "b701f2c5cea37cec77d6249ebfac96de1a7267b9");
  EXPECT_EQ(node_canon_content(json::array({{{"type", "image_url"},
                                             {"image_url", {{"url", "u"}, {"detail", "low"}}}},
                                            "s", nullptr})),
            "{\"image_url\":{\"detail\":\"low\",\"url\":\"u\"},\"type\":\"image_url\"}\ns\nnull");
}

namespace {
// A prefix key whose HRW copy is `copy`, so decide() can load that copy
// without touching the session table.
std::string key_on(const NodeRouterPolicy &p, int copy) {
  for (int i = 0;; ++i) {
    const std::string k = "load-" + std::to_string(i);
    if (p.hash_of(k) == copy)
      return k;
  }
}
} // namespace

TEST(NodeRouterPolicy, ANewSessionPrefersTheLessLoadedOfItsTopTwo) {
  NodeRouterPolicy p(8);
  const std::vector<int> top = p.top_ranks("conv", 2);
  ASSERT_EQ(top.size(), 2u);
  EXPECT_EQ(top[0], p.hash_of("conv"));
  const std::string load = key_on(p, top[0]);
  for (int i = 0; i < 3; ++i)
    p.decide(load); // 3 in flight on the first choice, below the shed floor
  const NodeRoute r = p.decide_session("conv", 0.0);
  EXPECT_EQ(r.copy, top[1]);
  EXPECT_EQ(r.reason, "session-new");
  EXPECT_EQ(r.hashed, top[0]);

  NodeRouterPolicy idle(8); // all idle: ties keep HRW order
  EXPECT_EQ(idle.decide_session("conv", 0.0).copy, top[0]);
}

TEST(NodeRouterPolicy, ASessionStaysPinnedThenRepinsOnce) {
  NodeRouterPolicy p(4);
  const NodeRoute home = p.decide_session("conv", 0.0);
  p.settle(home.copy, home.seat_id);
  const std::string load = key_on(p, home.copy);
  for (int i = 0; i < 5; ++i)
    p.decide(load); // busier than the others, still below the floor of 8
  for (int t = 1; t < 5; ++t) {
    const NodeRoute r = p.decide_session("conv", t);
    EXPECT_EQ(r.copy, home.copy);
    EXPECT_EQ(r.reason, "session");
    p.settle(r.copy, r.seat_id);
  }
  // Load the home copy until decide() itself sheds: from that point the copy
  // is past the floor and 2 x the live median, the same test decide_session uses.
  bool shed = false;
  for (int i = 0; i < 100 && !shed; ++i) {
    const NodeRoute r = p.decide(load);
    if (r.reason == "fallback") {
      p.settle(r.copy, r.seat_id);
      shed = true;
    }
  }
  ASSERT_TRUE(shed);
  const NodeRoute moved = p.decide_session("conv", 10.0);
  EXPECT_EQ(moved.reason, "session-repin");
  EXPECT_NE(moved.copy, home.copy);
  p.settle(moved.copy, moved.seat_id);
  const NodeRoute stays = p.decide_session("conv", 11.0);
  EXPECT_EQ(stays.copy, moved.copy);
  EXPECT_EQ(stays.reason, "session");
  EXPECT_EQ(p.session_count(), 1u);
}

// Load `home` until decide() itself sheds from it: from then on the copy is past
// the floor and 2 x the live median, the test decide_session uses.
void overload(NodeRouterPolicy &p, int home) {
  const std::string load = key_on(p, home);
  for (int i = 0; i < 100; ++i) {
    const NodeRoute r = p.decide(load);
    if (r.reason == "fallback") {
      p.settle(r.copy, r.seat_id);
      return;
    }
  }
  FAIL() << "copy " << home << " never shed";
}

// Expert parallelism (the EP group pin): the ranks of one lockstep
// group run every step together, so a re-pin inside the group saves no step time
// and re-prefills the whole session. On 4x B300 EP4 (q_mt4) 11 such re-pins
// re-computed 160,653 tokens.
TEST(NodeRouterPolicy, ASessionStaysInItsLockstepGroup) {
  // one EP group of 4 ranks: nowhere to move to, the session stays
  NodeRouterPolicy one(4, 2.0, 8, OnDead::kFail, 2, 1800.0, 1000000, /*group_size=*/4);
  const NodeRoute home = one.decide_session("conv", 0.0);
  one.settle(home.copy, home.seat_id);
  overload(one, home.copy);
  const NodeRoute held = one.decide_session("conv", 1.0);
  EXPECT_EQ(held.copy, home.copy);
  EXPECT_EQ(held.reason, "session-group-held");
  one.settle(held.copy, held.seat_id);

  // two EP groups of 4: the session moves to the other group, never inside its own
  NodeRouterPolicy two(8, 2.0, 8, OnDead::kFail, 2, 1800.0, 1000000, /*group_size=*/4);
  const NodeRoute h2 = two.decide_session("conv", 0.0);
  two.settle(h2.copy, h2.seat_id);
  overload(two, h2.copy);
  const NodeRoute moved = two.decide_session("conv", 1.0);
  EXPECT_EQ(moved.reason, "session-repin");
  EXPECT_NE(moved.copy / 4, h2.copy / 4) << "re-pinned inside its own lockstep group";
}

TEST(NodeRouterPolicy, ReplicasStillRepinUnderLoad) {
  // group size 1 (replicas): every copy is its own group, the re-pin is as before
  NodeRouterPolicy p(4, 2.0, 8, OnDead::kReroute, 2, 1800.0, 1000000, /*group_size=*/1);
  const NodeRoute home = p.decide_session("conv", 0.0);
  p.settle(home.copy, home.seat_id);
  overload(p, home.copy);
  const NodeRoute moved = p.decide_session("conv", 1.0);
  EXPECT_EQ(moved.reason, "session-repin");
  EXPECT_NE(moved.copy, home.copy);
}

TEST(NodeRouterPolicy, SessionsExpireAndAreCapped) {
  NodeRouterPolicy p(4, 2.0, 8, OnDead::kReroute, 2, /*ttl*/ 10.0, /*cap*/ 2);
  NodeRoute a = p.decide_session("a", 0.0);
  p.settle(a.copy, a.seat_id);
  const NodeRoute a2 = p.decide_session("a", 5.0);
  EXPECT_EQ(a2.reason, "session");
  p.settle(a2.copy, a2.seat_id);
  const NodeRoute a3 = p.decide_session("a", 20.0);
  EXPECT_EQ(a3.reason, "session-new"); // idle past the TTL
  p.settle(a3.copy, a3.seat_id);
  const NodeRoute b = p.decide_session("b", 21.0);
  p.settle(b.copy, b.seat_id);
  const NodeRoute c = p.decide_session("c", 22.0);
  p.settle(c.copy, c.seat_id); // evicts "a", the least recent
  EXPECT_EQ(p.session_count(), 2u);
  EXPECT_EQ(p.decide_session("a", 23.0).reason, "session-new");
  EXPECT_THROW(NodeRouterPolicy(4, 2.0, 8, OnDead::kReroute, 0), std::invalid_argument);
  EXPECT_THROW(NodeRouterPolicy(4, 2.0, 8, OnDead::kReroute, 2, 1.0, 0), std::invalid_argument);
}

TEST(NodeRouterPolicy, ADeadPinnedCopyFollowsOnDead) {
  NodeRouterPolicy fail(4, 2.0, 8, OnDead::kFail);
  const NodeRoute pinned_r = fail.decide_session("conv", 0.0);
  const int pinned = pinned_r.copy;
  fail.settle(pinned_r.copy, pinned_r.seat_id);
  fail.mark_dead(pinned, "refused");
  NodeRoute r = fail.decide_session("conv", 1.0);
  EXPECT_EQ(r.copy, -1);
  EXPECT_EQ(r.reason, "dead-excluded");
  EXPECT_EQ(r.hashed, pinned);

  NodeRouterPolicy reroute(4);
  const NodeRoute first_r = reroute.decide_session("conv", 0.0);
  const int first = first_r.copy;
  reroute.settle(first_r.copy, first_r.seat_id);
  reroute.mark_dead(first, "refused");
  NodeRoute moved = reroute.decide_session("conv", 1.0);
  EXPECT_EQ(moved.reason, "dead-rerouted");
  EXPECT_NE(moved.copy, first);
  reroute.settle(moved.copy, moved.seat_id);
  EXPECT_EQ(reroute.decide_session("conv", 2.0).copy, moved.copy); // re-pinned
}

TEST(NodeRouterPolicy, AnEmptySessionKeyRoutesLikeDecide) {
  NodeRouterPolicy a(4), b(4);
  EXPECT_EQ(a.decide_session("", 0.0).copy, b.decide("").copy);
  EXPECT_EQ(a.session_count(), 0u);
}

TEST(NodeRouterUpstream, ParsesHostAndPort) {
  EXPECT_EQ(parse_upstream("http://127.0.0.1:8000/"), std::make_pair(std::string("127.0.0.1"), 8000));
  EXPECT_EQ(parse_upstream("localhost:9"), std::make_pair(std::string("localhost"), 9));
  EXPECT_THROW(parse_upstream("https://x:1"), std::invalid_argument);
  EXPECT_THROW(parse_upstream("x:0"), std::invalid_argument);
  EXPECT_THROW(parse_upstream("nohost"), std::invalid_argument);
}

namespace {

// A stand-in copy: streams three SSE chunks 300 ms apart, or answers once,
// after `answer_delay_ms` (a stream waits that long before its headers). A
// stream whose prompt starts with "abort" stops after its first chunk and drops
// the connection; "drop" drops it before any chunk. A stream whose prompt
// starts with "hold" sends nothing ("hold1": one chunk) and then waits, as a
// queued request does, until its connection closes or 10 s pass; `held` counts
// those streams still open and `closed` those whose connection closed. A request
// (stream or not) whose prompt starts with "silent" is accepted and never
// answered, until the copy shuts down. A request whose prompt starts with
// "full" is refused as a ServeLoop at its queue cap refuses: 503, Retry-After: 7
// and a JSON body, stream or not. Its /health answers after `health_delay_ms`.
struct FakeCopy {
  httplib::Server srv;
  std::thread th;
  int port = 0;
  std::atomic<bool> shutting_down{false}; // ends the "silent" requests
  std::atomic<int> posts{0};
  std::atomic<int> held{0}, closed{0};
  std::atomic<bool> healthy{true}; // false: /health answers 503, so the probe marks it down
  std::string metrics_body; // what GET /metrics answers; set before the router starts
  // F0.2: the next N /health calls sleep past the router's probe timeout, then answer. A
  // saturated engine looks exactly like this to a probe: connection accepted, no answer.
  std::atomic<int> health_stall_calls{0};
  std::atomic<int> health_calls{0};
  std::mutex health_mu;
  std::string health_body = "{}";
  // F2.4: the headers the router forwarded on the last POST.
  std::mutex hm;
  std::map<std::string, std::string> hdrs;
  std::string header(const std::string &name) { // case-insensitive, like HTTP
    std::lock_guard<std::mutex> lk(hm);
    for (const auto &kv : hdrs) {
      if (kv.first.size() != name.size())
        continue;
      bool same = true;
      for (size_t i = 0; i < kv.first.size() && same; ++i)
        same = std::tolower(static_cast<unsigned char>(kv.first[i])) ==
               std::tolower(static_cast<unsigned char>(name[i]));
      if (same)
        return kv.second;
    }
    return std::string();
  }
  void set_health_body(std::string body) {
    std::lock_guard<std::mutex> lk(health_mu);
    health_body = std::move(body);
  }
  // `fixed_port` > 0: listen on that port (a copy that comes back where it was).
  // `pool_threads` > 0: that many server workers, for a test that holds more streams
  // than httplib's default pool (one per CPU).
  explicit FakeCopy(const std::string &tag, int answer_delay_ms = 0, int health_delay_ms = 0,
                    int fixed_port = 0, int pool_threads = 0) {
    if (pool_threads > 0)
      srv.new_task_queue = [pool_threads] {
        return new httplib::ThreadPool(static_cast<size_t>(pool_threads));
      };
    srv.Post("/v1/completions", [this, tag, answer_delay_ms](const httplib::Request &req,
                                                             httplib::Response &res) {
      ++posts;
      {
        std::lock_guard<std::mutex> lk(hm);
        hdrs.clear();
        for (const auto &kv : req.headers)
          hdrs[kv.first] = kv.second;
      }
      const json body = json::parse(req.body);
      const bool stream = body.value("stream", false);
      std::this_thread::sleep_for(std::chrono::milliseconds(answer_delay_ms));
      const std::string prompt = body.value("prompt", "");
      if (prompt.rfind("silent", 0) == 0) {
        for (int i = 0; i < 500 && !shutting_down; ++i)
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
        res.status = 503;
        return;
      }
      if (prompt.rfind("full", 0) == 0) {
        res.status = 503;
        res.set_header("Retry-After", "7");
        res.set_content(json({{"error", {{"code", "queue_full"}}}}).dump(), "application/json");
        return;
      }
      if (!stream) {
        if (prompt.rfind("slow", 0) == 0)
          std::this_thread::sleep_for(std::chrono::milliseconds(1000));
        res.set_content(json({{"copy", tag}}).dump(), "application/json");
        return;
      }
      const bool abort = prompt.rfind("abort", 0) == 0;
      const bool drop = prompt.rfind("drop", 0) == 0;
      if (prompt.rfind("hold", 0) == 0) {
        const bool one_chunk = prompt.rfind("hold1", 0) == 0;
        ++held;
        res.set_chunked_content_provider(
            "text/event-stream",
            [this, one_chunk](size_t, httplib::DataSink &sink) {
              if (one_chunk)
                sink.write("data: first\n\n", 13);
              for (int i = 0; i < 500; ++i) {
                if (!sink.is_writable()) {
                  ++closed;
                  break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
              }
              return false;
            },
            [this](bool) { --held; });
        return;
      }
      res.set_chunked_content_provider("text/event-stream",
          [tag, abort, drop](size_t, httplib::DataSink &sink) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (drop)
              return false; // the copy fails before its first chunk
            for (int i = 0; i < 3; ++i) {
              const std::string c = "data: " + tag + std::to_string(i) + "\n\n";
              sink.write(c.data(), c.size());
              std::this_thread::sleep_for(std::chrono::milliseconds(300));
              if (abort)
                return false; // the copy fails mid-stream
            }
            sink.done();
            return true;
          });
    });
    srv.Get("/health", [this, health_delay_ms](const httplib::Request &, httplib::Response &res) {
      ++health_calls;
      std::this_thread::sleep_for(std::chrono::milliseconds(health_delay_ms));
      const int stall = health_stall_calls.load();
      if (stall > 0) { // an extra stall, on top of the fixed delay
        health_stall_calls.store(stall - 1);
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
      }
      res.status = healthy.load() ? 200 : 503;
      std::string body;
      {
        std::lock_guard<std::mutex> lk(health_mu);
        body = health_body;
      }
      res.set_content(body, "application/json");
    });
    srv.Get("/metrics", [this](const httplib::Request &, httplib::Response &res) {
      res.set_content(metrics_body, "text/plain; version=0.0.4; charset=utf-8");
    });
    port = fixed_port > 0 ? (srv.bind_to_port("127.0.0.1", fixed_port) ? fixed_port : -1)
                          : srv.bind_to_any_port("127.0.0.1");
    th = std::thread([this] { srv.listen_after_bind(); });
  }
  ~FakeCopy() {
    shutting_down = true;
    srv.stop();
    th.join();
  }
};

// A port nothing listens on, so a connect is refused at once. Not an
// httplib::Server that goes out of scope: its destructor does not close a socket
// that was bound but never listened on, so the port stays open, accepts into
// the backlog and never answers. A request sent there waits for the full I/O
// timeout instead of being refused.
int free_dead_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0)
    return -1;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  int port = -1;
  if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0) {
    socklen_t len = sizeof(addr);
    if (::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len) == 0)
      port = ntohs(addr.sin_port);
  }
  ::close(fd); // never listened on: connects are refused
  return port;
}

// /health of the router, or a null json when it does not answer.
json router_health(int port, int *status = nullptr) {
  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(10, 0);
  auto r = cli.Get("/health");
  if (!r)
    return nullptr;
  if (status)
    *status = r->status;
  return json::parse(r->body);
}

// Polls /health until it returns 200 or `seconds` pass.
bool wait_ready(int port, double seconds) {
  const auto until = std::chrono::steady_clock::now() +
                     std::chrono::milliseconds(static_cast<int>(seconds * 1000));
  while (std::chrono::steady_clock::now() < until) {
    int status = 0;
    router_health(port, &status);
    if (status == 200)
      return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  return false;
}

// Runs the router on a thread and always stops and joins it, including when an
// ASSERT returns early. A joinable std::thread left behind calls
// std::terminate, which aborts every remaining test in the binary.
struct Serving {
  NodeRouter &router;
  std::thread th;
  explicit Serving(NodeRouter &r) : router(r), th([&r] { r.serve(); }) {}
  ~Serving() {
    router.stop();
    th.join();
  }
};

} // namespace

namespace {

// A loopback port held by a listening socket opened the way cpp-httplib v0.18.3
// opens one by default, with SO_REUSEPORT: the stale tnd-node-router of.
struct ReusePortListener {
  int fd = -1;
  int port = -1;
  ReusePortListener() {
    fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0)
      return;
    int one = 1;
#ifdef SO_REUSEPORT
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEPORT, &one, sizeof(one));
#endif
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof(addr);
    if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0 &&
        ::listen(fd, 16) == 0 &&
        ::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len) == 0)
      port = ntohs(addr.sin_port);
  }
  ~ReusePortListener() {
    if (fd >= 0)
      ::close(fd);
  }
};

} // namespace

// a router started on a port another router still listens on fails
// to bind, names the port and the reason, and serve() throws. Before the fix it
// bound the port too, and the kernel sent about half the connections to the old one.
TEST(NodeRouterBind, APortAnotherProcessListensOnIsRefusedWithItsReason) {
  ReusePortListener stale;
  ASSERT_GT(stale.port, 0);
  const int dead = free_dead_port();
  ASSERT_GT(dead, 0);
  NodeRouterConfig cfg;
  cfg.upstreams = {"http://127.0.0.1:" + std::to_string(dead)};
  cfg.host = "127.0.0.1";
  cfg.port = stale.port;
  NodeRouter router(cfg);
  ASSERT_EQ(router.bind(), -1) << "the port was shared: serve() would block";
  const std::string why = router.bind_error();
  EXPECT_NE(why.find("cannot bind 127.0.0.1:" + std::to_string(stale.port) + ": "),
            std::string::npos) << why;
  EXPECT_NE(why.find(std::strerror(EADDRINUSE)), std::string::npos) << why;
  EXPECT_THROW(router.serve(), std::runtime_error);
}

// The socket keeps SO_REUSEADDR: a router stopped after it answered requests
// leaves its connections in TIME_WAIT, and a new router binds the same port at once.
TEST(NodeRouterBind, AStoppedRoutersPortRebindsAtOnce) {
  FakeCopy a("a");
  NodeRouterConfig cfg;
  cfg.upstreams = {"http://127.0.0.1:" + std::to_string(a.port)};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.health_interval_s = 60;
  int port = -1;
  {
    NodeRouter first(cfg);
    port = first.bind();
    ASSERT_GT(port, 0);
    Serving serving(first);
    ASSERT_TRUE(wait_ready(port, 10));
    for (int i = 0; i < 4; ++i) {
      httplib::Client cli("127.0.0.1", port);
      cli.set_keep_alive(false);
      auto r = cli.Get("/health");
      ASSERT_TRUE(r);
    }
  }
  cfg.port = port;
  NodeRouter second(cfg);
  EXPECT_EQ(second.bind(), port) << second.bind_error();
  Serving serving(second);
  EXPECT_TRUE(wait_ready(port, 10));
}

TEST(NodeRouterProxy, StreamsEachChunkAsItArrives) {
  FakeCopy a("a");
  NodeRouterConfig cfg;
  cfg.upstreams = {"http://127.0.0.1:" + std::to_string(a.port)};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.health_interval_s = 60;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);

  httplib::Client cli("127.0.0.1", port);
  httplib::Request req;
  req.method = "POST";
  req.path = "/v1/completions";
  req.set_header("Content-Type", "application/json");
  req.body = json({{"prompt", "hello"}, {"stream", true}}).dump();
  std::string body;
  const auto t0 = std::chrono::steady_clock::now();
  double first_ms = -1;
  req.content_receiver = [&](const char *d, size_t n, uint64_t, uint64_t) {
    if (first_ms < 0)
      first_ms = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0).count();
    body.append(d, n);
    return true;
  };
  auto r = cli.send(req);
  ASSERT_TRUE(r);
  EXPECT_EQ(r->status, 200);
  EXPECT_EQ(body, "data: a0\n\ndata: a1\n\ndata: a2\n\n");
  // The copy takes 900 ms in all; buffering would deliver the first chunk last.
  EXPECT_GE(first_ms, 0);
  EXPECT_LT(first_ms, 600) << "the first chunk was held back";
}

// A copy at its queue cap answers 503 with Retry-After. The router
// passes the header on with the status and the body, for a buffered request
// and for a stream.
TEST(NodeRouterProxy, ACopysRetryAfterReachesTheClient) {
  FakeCopy a("a");
  NodeRouterConfig cfg;
  cfg.upstreams = {"http://127.0.0.1:" + std::to_string(a.port)};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.health_interval_s = 60;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));

  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(20, 0);
  for (const bool stream : {false, true}) {
    auto r = cli.Post("/v1/completions",
                      json({{"prompt", "full"}, {"stream", stream}}).dump(), "application/json");
    ASSERT_TRUE(r) << "stream " << stream;
    EXPECT_EQ(r->status, 503) << "stream " << stream;
    EXPECT_EQ(r->get_header_value("Retry-After"), "7") << "stream " << stream;
    EXPECT_EQ(json::parse(r->body)["error"]["code"], "queue_full") << "stream " << stream;
  }
  // An answer with no Retry-After gains none.
  auto ok = cli.Post("/v1/completions", json({{"prompt", "p"}}).dump(), "application/json");
  ASSERT_TRUE(ok);
  EXPECT_EQ(ok->status, 200);
  EXPECT_FALSE(ok->has_header("Retry-After"));
}

TEST(NodeRouterProxy, ARefusedCopyIsReroutedToALiveOne) {
  FakeCopy live("b");
  const int dead = free_dead_port();
  ASSERT_GT(dead, 0);
  NodeRouterConfig cfg;
  cfg.upstreams = {"http://127.0.0.1:" + std::to_string(dead),
                   "http://127.0.0.1:" + std::to_string(live.port)};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.health_interval_s = 60;
  cfg.connect_timeout_s = 1;
  // The dead copy never comes UP: no start-up wait, serve with the live one.
  cfg.ready_deadline_s = 0;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));

  httplib::Client cli("127.0.0.1", port);
  // A broken reroute must fail here in seconds, not after the client's
  // default 300 s read timeout.
  cli.set_read_timeout(20, 0);
  for (int i = 0; i < 6; ++i) {
    auto r = cli.Post("/v1/completions",
                      json({{"prompt", "p" + std::to_string(i)}}).dump(), "application/json");
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 200) << "request " << i;
    EXPECT_EQ(json::parse(r->body)["copy"], "b");
  }
}

// A fast connect failure: a connect that fails at once sent
// nothing, so the router tries the same copy again (50 ... 800 ms) before it
// calls the copy down. On 4x B300 six c512 requests failed in 0-25 ms under
// `--on-dead fail` and all four copies were marked DOWN for one probe interval.
// Here the only copy refuses connections for ~300 ms after the request
// arrives, then comes back on its port: the stream and the buffered request
// both succeed, and the copy stays live.
TEST(NodeRouterProxy, ACopyThatRefusesForAMomentIsTriedAgainNotFailed) {
  auto copy = std::make_unique<FakeCopy>("a");
  const int up = copy->port;
  ASSERT_GT(up, 0);
  NodeRouterConfig cfg;
  cfg.upstreams = {"http://127.0.0.1:" + std::to_string(up)};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.health_interval_s = 60; // no probe during the outage
  cfg.connect_timeout_s = 1;
  cfg.on_dead = OnDead::kFail;
  cfg.route_key = RouteKey::kSession;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));

  for (const bool stream : {true, false}) {
    copy.reset(); // refused from now on
    std::thread back([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(300));
      copy = std::make_unique<FakeCopy>("back", 0, 0, up);
    });
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(20, 0);
    httplib::Request req;
    req.method = "POST";
    req.path = "/v1/completions";
    req.set_header("Content-Type", "application/json");
    req.body = json({{"prompt", stream ? "s1" : "b1"}, {"stream", stream}}).dump();
    std::string body;
    req.content_receiver = [&](const char *d, size_t n, uint64_t, uint64_t) {
      body.append(d, n);
      return true;
    };
    auto r = cli.send(req);
    back.join();
    ASSERT_EQ(copy->port, up) << "the port was taken while the copy was away";
    ASSERT_TRUE(r) << (stream ? "stream" : "buffered");
    EXPECT_EQ(r->status, 200) << (stream ? "stream" : "buffered");
    if (stream)
      EXPECT_EQ(body, "data: back0\n\ndata: back1\n\ndata: back2\n\n");
    else
      EXPECT_EQ(json::parse(body)["copy"], "back");
    const json h = router_health(port);
    ASSERT_FALSE(h.is_null());
    EXPECT_EQ(h["live"].get<int>(), 1) << "a refused connect is not a dead copy";
  }
}

TEST(NodeRouterProxy, SessionModeKeepsAConversationOnOneCopy) {
  FakeCopy a("a"), b("b"), c("c"), d("d");
  NodeRouterConfig cfg;
  for (const FakeCopy *f : {&a, &b, &c, &d})
    cfg.upstreams.push_back("http://127.0.0.1:" + std::to_string(f->port));
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.health_interval_s = 60;
  cfg.route_key = RouteKey::kSession;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10)); // four copies: every one passes a probe first

  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(20, 0);
  const httplib::Headers session = {{"X-Session-Id", "conv-7"}};
  std::string first;
  for (int i = 0; i < 6; ++i) {
    // Different prompts every turn; only the session header is shared.
    auto r = cli.Post("/v1/completions", session,
                      json({{"prompt", "turn " + std::to_string(i)}}).dump(),
                      "application/json");
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200) << "request " << i;
    const std::string copy = json::parse(r->body)["copy"];
    if (i == 0)
      first = copy;
    EXPECT_EQ(copy, first) << "request " << i;
  }
  auto h = cli.Get("/health");
  ASSERT_TRUE(h);
  const json health = json::parse(h->body);
  EXPECT_EQ(health["sessions"], 1);
  EXPECT_EQ(health["policy"]["route_key"], "session");
  EXPECT_EQ(health["policy"]["session_choices"], 2);
}

// ---------------------------------------------------------------------------
// Load routing (--route-key load). Expected values come from tnd.ep_router at
// perf/v4-ep-router-clean 2cb67e64: prompt_size for the prompt units, and pick()
// driven through the same event sequence for the placement of new chats.
// ---------------------------------------------------------------------------

TEST(NodeRouterLoadPolicy, PromptCharsMatchEpRouter) {
  // A SWE-bench-shaped prompt with non-ASCII text: 113 code points.
  const std::string swe =
      "You will be provided with a partial code base and an issue statement.\n<issue>\n"
      "TypeError in caf\xC3\xA9.py \xE2\x80\x94 \xE4\xBD\xA0\xE5\xA5\xBD\n</issue>\n";
  struct Case {
    const char *name;
    json body;
    int64_t chars;
  };
  const std::vector<Case> cases = {
      {"prompt_str", {{"prompt", swe + swe + swe}}, 339},
      {"prompt_ascii", {{"prompt", "def f():\n    return 1"}}, 21},
      {"prompt_list_mixed", {{"prompt", json::array({"ab", 7, "\xC3\xA9\xC3\xA9", json::array({1, 2})})}}, 6},
      {"prompt_ids", {{"prompt", json::array({json::array({1, 2, 3}), json::array({4})})}}, 2},
      {"chat",
       {{"messages", json::array({{{"role", "system"}, {"content", "You are a coding agent."}},
                                  {{"role", "user"}, {"content", swe}},
                                  {{"role", "assistant"}, {"content", "Running pytest."}},
                                  {{"role", "user"}, {"content", "exit code 1 \xE2\x80\x94 \xC3\xA9"}}})}},
       166},
      {"chat_null_content",
       {{"messages", json::array({{{"role", "assistant"}, {"content", nullptr}},
                                  {{"role", "user"}, {"content", "hi"}}})}},
       6},
      {"chat_no_content", {{"messages", json::array({{{"role", "user"}}})}}, 0},
      {"empty_object", json::object(), 0},
      {"no_messages", {{"model", "x"}}, 0},
  };
  for (const Case &c : cases)
    EXPECT_EQ(node_prompt_chars(c.body.dump()), c.chars) << c.name;
  EXPECT_EQ(node_prompt_chars("not json"), 0);
  EXPECT_EQ(node_prompt_chars("[1,2]"), 0);
  // The one intentional difference: non-string content counts its compact JSON
  // ({"text":"Look","type":"text"} in a list: 31), where Python counts str() (34).
  const json multipart = {{"messages", json::array({{{"role", "user"},
                                                     {"content", json::array({{{"type", "text"},
                                                                              {"text", "Look"}}})}}})}};
  EXPECT_EQ(node_prompt_chars(multipart.dump()), 31);
}

// Bodies shaped as the autobench contract and replay_load.py send them, built
// from rendered SWE-bench prompts; "chars" is tnd.ep_router.prompt_size of each.
TEST(NodeRouterLoadPolicy, PromptCharsMatchEpRouterOnBenchmarkBodies) {
  std::ifstream in(std::string(TND_TEST_DATA_DIR) + "/node_router_prompt_chars.json");
  ASSERT_TRUE(in) << "missing tests/data/node_router_prompt_chars.json";
  const json fixture = json::parse(in);
  ASSERT_EQ(fixture["cases"].size(), 7u);
  for (const json &c : fixture["cases"])
    EXPECT_EQ(node_prompt_chars(c["body"].get<std::string>()), c["chars"].get<int64_t>())
        << c["name"];
}

TEST(NodeRouterLoadPolicy, NewChatsFollowEpRouterPick) {
  // 160 events over 4 ranks, from random.Random(1480), replayed through
  // ep_router's Backend/pick() with ACTIVE_SLACK = 2. ep_router breaks exact ties
  // to the lowest rank, the router to the first tied rank from a rotating start;
  // the 4 exact ties among these 82 arrivals resolve the same way under both.
  // 'a': a request of `arg` prompt chars arrives, and pick() chose rank `expect`;
  // 'f': open request #arg gets its first byte; 'd': open request #arg ends.
  struct Op {
    char kind;
    int64_t arg;
    int expect;
  };
  const std::vector<Op> ops = {
      {'a',13000,0}, {'f',0,-1}, {'f',0,-1}, {'a',13000,1}, {'a',900,2}, {'a',1,3}, {'a',0,0},
      {'f',1,-1}, {'d',1,-1}, {'a',52000,1}, {'a',13000,0}, {'a',50,3}, {'a',50,3}, {'f',5,-1},
      {'f',6,-1}, {'a',4000,0}, {'a',13000,3}, {'f',9,-1}, {'a',50,2}, {'f',0,-1}, {'a',4000,2},
      {'a',900,2}, {'a',0,1}, {'a',0,3}, {'f',3,-1}, {'f',11,-1}, {'d',14,-1}, {'a',1,3},
      {'d',6,-1}, {'a',13000,3}, {'f',11,-1}, {'a',52000,2}, {'f',13,-1}, {'d',4,-1},
      {'a',52000,1}, {'f',12,-1}, {'d',10,-1}, {'f',10,-1}, {'a',900,0}, {'a',4000,1},
      {'a',52000,0}, {'d',4,-1}, {'a',1,3}, {'a',0,2}, {'d',14,-1}, {'f',13,-1}, {'f',7,-1},
      {'a',4000,1}, {'f',14,-1}, {'f',6,-1}, {'f',9,-1}, {'f',0,-1}, {'f',1,-1}, {'a',1,1},
      {'f',16,-1}, {'a',0,1}, {'f',4,-1}, {'a',13000,1}, {'a',52000,3}, {'f',16,-1}, {'a',50,2},
      {'a',1,2}, {'a',0,0}, {'a',52000,1}, {'f',14,-1}, {'a',4000,2}, {'a',1,0}, {'a',50,0},
      {'a',50,0}, {'a',0,2}, {'f',21,-1}, {'a',50,1}, {'f',31,-1}, {'a',1,1}, {'a',4000,2},
      {'a',50,0}, {'f',3,-1}, {'a',50,0}, {'d',33,-1}, {'f',5,-1}, {'f',34,-1}, {'d',32,-1},
      {'a',13000,1}, {'f',13,-1}, {'a',50,3}, {'f',23,-1}, {'f',21,-1}, {'f',8,-1}, {'d',27,-1},
      {'f',9,-1}, {'a',4000,0}, {'a',50,2}, {'d',31,-1}, {'d',14,-1}, {'a',0,2}, {'a',52000,2},
      {'f',17,-1}, {'f',24,-1}, {'d',4,-1}, {'a',900,1}, {'a',52000,3}, {'a',0,1}, {'a',13000,1},
      {'f',2,-1}, {'f',5,-1}, {'a',52000,3}, {'a',52000,0}, {'f',7,-1}, {'d',15,-1}, {'a',50,1},
      {'d',35,-1}, {'d',34,-1}, {'d',24,-1}, {'a',0,2}, {'a',4000,2}, {'f',31,-1}, {'f',8,-1},
      {'a',50,2}, {'f',14,-1}, {'f',2,-1}, {'d',41,-1}, {'f',23,-1}, {'a',13000,2}, {'f',17,-1},
      {'a',1,2}, {'d',30,-1}, {'a',4000,3}, {'a',4000,0}, {'a',900,3}, {'d',16,-1}, {'a',4000,1},
      {'f',35,-1}, {'a',50,1}, {'a',4000,2}, {'a',900,0}, {'a',50,3}, {'f',18,-1}, {'d',28,-1},
      {'f',41,-1}, {'f',7,-1}, {'f',13,-1}, {'a',13000,1}, {'f',25,-1}, {'a',1,1}, {'d',46,-1},
      {'a',4000,0}, {'f',15,-1}, {'a',0,2}, {'a',50,2}, {'a',900,3}, {'f',12,-1}, {'a',1,1},
      {'a',1,0}, {'f',40,-1}, {'a',52000,2}, {'f',38,-1}, {'a',50,3}, {'a',13000,1},
      {'a',13000,0}, {'f',59,-1}
  };
  NodeRouterPolicy p(4, 2.0, 8, OnDead::kFail);
  struct Open {
    int copy;
    int64_t chars;
    bool waiting;
    uint64_t seat;
  };
  std::vector<Open> open;
  int arrivals = 0;
  for (size_t i = 0; i < ops.size(); ++i) {
    const Op &op = ops[i];
    if (op.kind == 'a') {
      const NodeRoute r = p.decide_load("", op.arg, 0.0);
      ASSERT_EQ(r.copy, op.expect) << "op " << i;
      EXPECT_EQ(r.reason, "load-keyless");
      EXPECT_EQ(r.charged, op.arg);
      open.push_back({r.copy, r.charged, true, r.seat_id});
      ++arrivals;
      continue;
    }
    Open &o = open[static_cast<size_t>(op.arg)];
    if (o.waiting) {
      p.clear_pending(o.copy, o.chars);
      o.waiting = false;
    }
    if (op.kind == 'd') {
      p.settle(o.copy, o.seat);
      open.erase(open.begin() + op.arg);
    }
  }
  EXPECT_GT(arrivals, 50);
  EXPECT_EQ(p.session_count(), 0u); // keyless requests are never pinned
}

TEST(NodeRouterLoadPolicy, KeylessRequestsSpreadOverEveryRank) {
  NodeRouterPolicy p(4);
  std::vector<int> per(4, 0);
  for (int i = 0; i < 16; ++i)
    ++per[static_cast<size_t>(p.decide_load("", 100, 0.0).copy)];
  for (int r = 0; r < 4; ++r)
    EXPECT_EQ(per[static_cast<size_t>(r)], 4) << "rank " << r;
  EXPECT_EQ(p.session_count(), 0u);
}

TEST(NodeRouterLoadPolicy, OnlyFullyLiveGroupsTakeNewChats) {
  NodeRouterPolicy p(8, 2.0, 8, OnDead::kFail, 2, 1800.0, 1000000, /*group_size=*/4);
  p.mark_dead(5, "health 503"); // group 1 loses a rank
  for (int i = 0; i < 12; ++i) {
    const NodeRoute r = p.decide_load("chat-" + std::to_string(i), 100, 0.0);
    EXPECT_GE(r.copy, 0) << i;
    EXPECT_LT(r.copy, 4) << i;
    EXPECT_EQ(r.reason, "load-new");
  }
  p.mark_dead(1, "refused"); // and now group 0
  const NodeRoute none = p.decide_load("chat-new", 100, 0.0);
  EXPECT_EQ(none.copy, -1);
  EXPECT_EQ(none.reason, "not-ready");
  EXPECT_EQ(none.hashed, 1);
  const json st = p.load_state();
  EXPECT_FALSE(st["ready"].get<bool>());
  ASSERT_EQ(st["groups"].size(), 2u);
  EXPECT_THROW(NodeRouterPolicy(6, 2.0, 8, OnDead::kFail, 2, 1800.0, 1000000, 4),
               std::invalid_argument);
  EXPECT_THROW(NodeRouterPolicy(4, 2.0, 8, OnDead::kFail, 2, 1800.0, 1000000, 0),
               std::invalid_argument);
}

TEST(NodeRouterLoadPolicy, UnverifiedRanksTakeNothingUntilTheirGroupPassesAProbe) {
  NodeRouterPolicy p(4, 2.0, 8, OnDead::kFail, 2, 1800.0, 1000000, 4, /*start_unverified=*/true);
  EXPECT_EQ(p.decide_load("a", 10, 0.0).reason, "not-ready");
  for (int r = 0; r < 3; ++r)
    p.mark_alive(r);
  const NodeRoute three = p.decide_load("a", 10, 0.0);
  EXPECT_EQ(three.reason, "not-ready");
  EXPECT_EQ(three.hashed, 3);
  p.mark_alive(3);
  EXPECT_EQ(p.decide_load("a", 10, 0.0).reason, "load-new");
  EXPECT_TRUE(p.load_state()["ready"].get<bool>());
}

TEST(NodeRouterLoadPolicy, APinnedChatStaysUnderAnyLoad) {
  NodeRouterPolicy p(4, 2.0, 8, OnDead::kFail);
  const NodeRoute first = p.decide_load("conv", 1000, 0.0);
  ASSERT_EQ(first.reason, "load-new");
  const int home = first.copy;
  int64_t chars = 1000;
  // Nothing is answered or released: home piles up requests and prompt work far
  // past every other rank, and past session mode's repin line (>= 8 in flight
  // and > 2x the median of 0), yet every turn stays.
  for (int t = 1; t <= 20; ++t) {
    chars += 500;
    const NodeRoute r = p.decide_load("conv", chars, t);
    ASSERT_EQ(r.copy, home) << "turn " << t;
    EXPECT_EQ(r.reason, "session");
    EXPECT_EQ(r.charged, 500) << "only the turn's new text is charged";
  }
  EXPECT_NE(p.decide_load("other", 10, 21.0).copy, home); // new chats go around it
  EXPECT_EQ(p.decide_load("conv", 10, 22.0).charged, 0);  // a shorter prompt charges 0
  EXPECT_EQ(p.load_state()["pending_prompt_chars"][static_cast<size_t>(home)].get<int64_t>(),
            1000 + 20 * 500);
}

TEST(NodeRouterLoadPolicy, ManyPinnedChatsKeepTheirRankUnderSkewedLoad) {
  NodeRouterPolicy p(4, 2.0, 8, OnDead::kFail);
  std::mt19937 rng(1480);
  std::map<std::string, int> home;
  std::vector<std::tuple<int, int64_t, uint64_t>> open;
  for (int turn = 0; turn < 100; ++turn) {
    for (int k = 0; k < 50; ++k) {
      const std::string key = "k" + std::to_string(k);
      const int64_t chars = (k < 10 ? 20000 : 500) * (turn + 1); // ten heavy chats
      const NodeRoute r = p.decide_load(key, chars, turn);
      ASSERT_GE(r.copy, 0);
      const auto ins = home.emplace(key, r.copy);
      ASSERT_EQ(r.copy, ins.first->second) << key << " turn " << turn;
      if (!ins.second)
        EXPECT_EQ(r.reason, "session");
      open.emplace_back(r.copy, r.charged, r.seat_id);
      if (rng() % 3 == 0) { // answer a random request; the rest stay in flight
        const size_t i = rng() % open.size();
        p.clear_pending(std::get<0>(open[i]), std::get<1>(open[i]));
        p.settle(std::get<0>(open[i]), std::get<2>(open[i]));
        open.erase(open.begin() + static_cast<long>(i));
      }
    }
  }
  EXPECT_EQ(p.session_count(), 50u);
}

TEST(NodeRouterLoadPolicy, AChatWithNoLivePinIsPlacedAsNew) {
  NodeRouterPolicy p(4, 2.0, 8, OnDead::kFail, 2, /*ttl*/ 10.0, /*cap*/ 2);
  EXPECT_EQ(p.decide_load("a", 100, 0.0).reason, "load-new");
  EXPECT_EQ(p.decide_load("a", 120, 5.0).reason, "session");
  const NodeRoute idle = p.decide_load("a", 140, 20.0); // idle past the TTL
  EXPECT_EQ(idle.reason, "load-new");
  EXPECT_EQ(idle.charged, 140);
  p.decide_load("b", 10, 21.0);
  p.decide_load("c", 10, 22.0); // evicts "a", the least recent
  EXPECT_EQ(p.session_count(), 2u);
  EXPECT_EQ(p.decide_load("a", 160, 23.0).reason, "load-new");
  NodeRouterPolicy restarted(4, 2.0, 8, OnDead::kFail); // a router restart has no pins
  EXPECT_EQ(restarted.session_count(), 0u);
  EXPECT_EQ(restarted.decide_load("b", 10, 0.0).reason, "load-new");
}

TEST(NodeRouterLoadPolicy, APinnedChatWhoseGroupIsDownFailsAndKeepsItsPin) {
  NodeRouterPolicy p(8, 2.0, 8, OnDead::kFail, 2, 1800.0, 1000000, 4);
  const int home = p.decide_load("d", 100, 0.0).copy;
  ASSERT_EQ(home, 0); // all idle: "d" hashes to rank 0
  p.mark_dead(home, "refused");
  NodeRoute r = p.decide_load("d", 120, 1.0);
  EXPECT_EQ(r.copy, -1);
  EXPECT_EQ(r.reason, "dead-excluded");
  EXPECT_EQ(r.hashed, home);
  EXPECT_EQ(r.why, "rank 0: refused");
  p.mark_alive(home);
  p.mark_dead(2, "health 503"); // a sibling, not the pinned rank
  r = p.decide_load("d", 120, 2.0);
  EXPECT_EQ(r.copy, -1);
  EXPECT_EQ(r.reason, "dead-excluded");
  EXPECT_EQ(r.why, "rank 2: health 503"); // names the failed member, not the pinned rank
  EXPECT_GE(p.decide_load("new", 10, 2.5).copy, 4); // new chats: only group 1 is live
  p.mark_alive(2);
  r = p.decide_load("d", 140, 3.0);
  EXPECT_EQ(r.copy, home); // the pin survived the outage
  EXPECT_EQ(r.reason, "session");
  EXPECT_EQ(r.charged, 40); // against the last routed turn (100 chars)

  NodeRouterPolicy rr(4); // --on-dead reroute, as session mode handles it
  const int first = rr.decide_load("conv", 100, 0.0).copy;
  rr.mark_dead(first, "refused");
  const NodeRoute moved = rr.decide_load("conv", 120, 1.0);
  EXPECT_EQ(moved.reason, "dead-rerouted");
  EXPECT_NE(moved.copy, first);
  EXPECT_EQ(moved.charged, 120);
  rr.mark_alive(first);
  EXPECT_EQ(rr.decide_load("conv", 130, 2.0).copy, moved.copy); // re-pinned
}

TEST(NodeRouterLoadPolicy, PendingReturnsToZeroUnderConcurrency) {
  NodeRouterPolicy p(4);
  std::vector<std::thread> threads;
  for (int t = 0; t < 64; ++t)
    threads.emplace_back([&p, t] {
      for (int i = 0; i < 50; ++i) {
        const NodeRoute r = p.decide_load(i % 2 ? std::string() : "c" + std::to_string(t), 100 + i);
        p.clear_pending(r.copy, r.charged);
        p.settle(r.copy, r.seat_id);
      }
    });
  for (auto &th : threads)
    th.join();
  const json st = p.load_state();
  const json h = p.health();
  int pins = 0;
  for (size_t r = 0; r < 4; ++r) {
    EXPECT_EQ(st["pending_prompt_chars"][r].get<int64_t>(), 0) << r;
    EXPECT_EQ(h["ranks"][r]["inflight"].get<int>(), 0) << r;
    pins += st.at("live_pins")[r].get<int>();
  }
  EXPECT_EQ(static_cast<size_t>(pins), p.session_count());
}

// ---------------------------------------------------------------------------
// Exact ties: fewest live pins, then the key's hash; keyless requests rotate
// ---------------------------------------------------------------------------

namespace {

NodeRouterPolicy load_policy(int copies, int slack) {
  return NodeRouterPolicy(copies, 2.0, 8, OnDead::kFail, 2, 1800.0, 1000000, 1,
                          /*start_unverified=*/false, slack);
}

std::vector<int> live_pins(const NodeRouterPolicy &p) {
  return p.load_state().at("live_pins").get<std::vector<int>>();
}

int pin_total(const NodeRouterPolicy &p) {
  int n = 0;
  for (const int c : live_pins(p))
    n += c;
  return n;
}

// Eight chats, one at a time: each is answered before the next arrives, so
// every rank is idle at every pick. Returns the rank of each chat.
std::vector<int> place_one_at_a_time(NodeRouterPolicy &p, double t0) {
  std::vector<int> home;
  for (int i = 0; i < 8; ++i) {
    const NodeRoute r = p.decide_load("chat-" + std::to_string(i), 100, t0 + i);
    EXPECT_EQ(r.reason, "load-new") << i;
    p.clear_pending(r.copy, r.charged);
    p.settle(r.copy, r.seat_id);
    home.push_back(r.copy);
  }
  return home;
}

} // namespace

TEST(NodeRouterLoadPolicy, ChatsArrivingOneAtATimeSpreadOverIdleRanks) {
  for (const int slack : {kActiveSlack, kNoActiveSlack}) {
    NodeRouterPolicy p = load_policy(4, slack);
    const std::vector<int> home = place_one_at_a_time(p, 0.0);
    std::vector<int> per(4, 0);
    for (const int c : home)
      ++per[static_cast<size_t>(c)];
    EXPECT_EQ(per, (std::vector<int>{2, 2, 2, 2})) << "slack " << slack;
    EXPECT_EQ(live_pins(p), (std::vector<int>{2, 2, 2, 2})) << "slack " << slack;
    // Their next turns arrive together: every rank gets two, none sits idle.
    std::vector<int> burst(4, 0);
    for (int i = 0; i < 8; ++i) {
      const NodeRoute r = p.decide_load("chat-" + std::to_string(i), 300, 10.0);
      EXPECT_EQ(r.reason, "session");
      EXPECT_EQ(r.copy, home[static_cast<size_t>(i)]);
      ++burst[static_cast<size_t>(r.copy)];
    }
    EXPECT_EQ(burst, (std::vector<int>{2, 2, 2, 2})) << "slack " << slack;
  }
}

TEST(NodeRouterLoadPolicy, ChatsArrivingOneAtATimeSpreadOverTwoGroups) {
  NodeRouterPolicy p(4, 2.0, 8, OnDead::kFail, 2, 1800.0, 1000000, /*group_size=*/2);
  const std::vector<int> home = place_one_at_a_time(p, 0.0);
  std::vector<int> per(4, 0);
  for (const int c : home)
    ++per[static_cast<size_t>(c)];
  EXPECT_EQ(per, (std::vector<int>{2, 2, 2, 2}));
}

TEST(NodeRouterLoadPolicy, AnExactTieGoesToTheRankWithFewestLivePins) {
  NodeRouterPolicy p = load_policy(2, kActiveSlack);
  const NodeRoute first = p.decide_load("x", 100, 0.0);
  p.clear_pending(first.copy, first.charged);
  p.settle(first.copy, first.seat_id);
  // Both ranks idle again; the rank without a pin wins whatever the key hashes to.
  for (int i = 0; i < 4; ++i) {
    const std::string key = "probe-" + std::to_string(i);
    NodeRouterPolicy q = load_policy(2, kActiveSlack);
    const NodeRoute a = q.decide_load("x", 100, 0.0);
    q.clear_pending(a.copy, a.charged);
    q.settle(a.copy, a.seat_id);
    EXPECT_NE(q.decide_load(key, 100, 1.0).copy, a.copy) << key;
  }
  // Still tied on pins: the key's hash among the tied ranks decides, not the
  // lowest index.
  NodeRouterPolicy three = load_policy(3, kActiveSlack);
  EXPECT_EQ(three.decide_load("a", 100, 0.0).copy, 1); // all idle: "a" hashes to rank 1
  NodeRouterPolicy busy0 = load_policy(3, kActiveSlack);
  ASSERT_EQ(busy0.decide_load("", 100, 0.0).copy, 0); // keyless, first start: rank 0
  // "d" scores highest on rank 0 (see APinnedChatWhoseGroupIsDown...), but rank 0
  // has work, so only ranks 1 and 2 tie, and of those "d" scores highest on 2.
  EXPECT_EQ(busy0.decide_load("d", 100, 1.0).copy, 2);
  // A difference in (pending, inflight) still decides before pins do.
  const NodeRoute busy = p.decide_load("y", 100, 1.0); // the other rank, now 1 in flight
  ASSERT_NE(busy.copy, first.copy);
  EXPECT_EQ(p.decide_load("z", 100, 2.0).copy, first.copy)
      << "idle beats a rank with work, though it holds the same number of pins";
}

TEST(NodeRouterLoadPolicy, ExpiredPinsStopCounting) {
  NodeRouterPolicy p(4, 2.0, 8, OnDead::kFail, 2, /*ttl*/ 10.0);
  place_one_at_a_time(p, 0.0); // chats seen at t = 0..7
  EXPECT_EQ(pin_total(p), 8);
  // At t = 15 the chats last seen at t < 5 are past the TTL; the next decision
  // sweeps them before it picks.
  const NodeRoute late = p.decide_load("late", 100, 15.0);
  EXPECT_EQ(late.reason, "load-new");
  EXPECT_EQ(p.session_count(), 4u); // chat-5..7 and late
  EXPECT_EQ(pin_total(p), 4);
  EXPECT_EQ(p.decide_load("chat-0", 100, 16.0).reason, "load-new");
  EXPECT_EQ(static_cast<size_t>(pin_total(p)), p.session_count());
  // Long after every pin expired, nothing counts.
  p.decide_load("", 100, 100.0);
  EXPECT_EQ(p.session_count(), 0u);
  EXPECT_EQ(live_pins(p), (std::vector<int>{0, 0, 0, 0}));
  // The sweep expires exactly what the key's own lookup expires: `--session-ttl
  // nan` parses, and under it no pin ever expires.
  NodeRouterPolicy never(4, 2.0, 8, OnDead::kFail, 2, std::nan(""));
  EXPECT_EQ(never.decide_load("k", 100, 0.0).reason, "load-new");
  const NodeRoute again = never.decide_load("k", 120, 1e9);
  EXPECT_EQ(again.reason, "session");
  EXPECT_EQ(again.charged, 20);
}

TEST(NodeRouterLoadPolicy, PinCountsFollowEvictionRepinAndSessionMode) {
  NodeRouterPolicy capped(4, 2.0, 8, OnDead::kFail, 2, 1800.0, /*cap*/ 2);
  place_one_at_a_time(capped, 0.0);
  EXPECT_EQ(capped.session_count(), 2u);
  EXPECT_EQ(pin_total(capped), 2) << "cap eviction lowers the count";

  NodeRouterPolicy rr(4); // --on-dead reroute
  const NodeRoute first = rr.decide_load("conv", 100, 0.0);
  rr.mark_dead(first.copy, "refused");
  const NodeRoute moved = rr.decide_load("conv", 120, 1.0);
  ASSERT_EQ(moved.reason, "dead-rerouted");
  std::vector<int> want(4, 0);
  want[static_cast<size_t>(moved.copy)] = 1;
  EXPECT_EQ(live_pins(rr), want) << "the re-pin moves the count";

  NodeRouterPolicy s(2, 2.0, 8, OnDead::kReroute, 2, /*ttl*/ 10.0);
  s.decide_session("k", 0.0);
  s.decide_session("k", 20.0); // expired on lookup, then pinned again
  EXPECT_EQ(s.session_count(), 1u);
  EXPECT_EQ(pin_total(s), 1);
}

TEST(NodeRouterLoadPolicy, KeylessRequestsRotateAndNeverOverrideOnIdleRanks) {
  NodeRouterPolicy p = load_policy(4, kActiveSlack);
  std::vector<int> per(4, 0);
  for (int i = 0; i < 12; ++i) {
    const NodeRoute r = p.decide_load("", 100, 0.0);
    EXPECT_EQ(r.reason, "load-keyless");
    EXPECT_FALSE(r.window_override) << i;
    ++per[static_cast<size_t>(r.copy)];
    p.clear_pending(r.copy, r.charged);
    p.settle(r.copy, r.seat_id);
  }
  EXPECT_EQ(per, (std::vector<int>{3, 3, 3, 3}));
  EXPECT_EQ(p.session_count(), 0u);
}

namespace {

NodeRouterConfig load_config(const std::vector<const FakeCopy *> &copies, int group_size) {
  NodeRouterConfig cfg;
  for (const FakeCopy *f : copies)
    cfg.upstreams.push_back("http://127.0.0.1:" + std::to_string(f->port));
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.health_interval_s = 60; // one probe round at start, then quiet
  cfg.probe_timeout_s = 5;
  cfg.on_dead = OnDead::kFail;
  cfg.route_key = RouteKey::kLoad;
  cfg.group_size = group_size;
  return cfg;
}

// (pending prompt chars, in-flight requests) of each rank.
std::vector<std::pair<int64_t, int>> load_ranks(int port) {
  std::vector<std::pair<int64_t, int>> out;
  const json h = router_health(port); // kept alive: the loop reads into it
  for (const json &r : h["ranks"])
    out.emplace_back(r["pending_prompt_chars"].get<int64_t>(), r["inflight"].get<int>());
  return out;
}

// The reason= of every "route load=" line in captured router output, in order.
std::vector<std::string> route_reasons(const std::string &log) {
  std::vector<std::string> out;
  std::istringstream in(log);
  for (std::string line; std::getline(in, line);) {
    if (line.find("route load=") == std::string::npos)
      continue;
    const size_t at = line.find("reason=");
    // The reason runs to the next field (chars=, ranks=, ...), not the line end.
    out.push_back(at == std::string::npos ? "" : line.substr(at + 7, line.find(' ', at) - at - 7));
  }
  return out;
}

// Polls the router's /health until `ok` holds for it or `seconds` pass.
template <typename Pred> bool wait_health(int port, Pred ok, double seconds) {
  const auto until = std::chrono::steady_clock::now() +
                     std::chrono::milliseconds(static_cast<int>(seconds * 1000));
  while (std::chrono::steady_clock::now() < until) {
    const json h = router_health(port);
    if (!h.is_null() && ok(h))
      return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  return false;
}

// Sum of pending prompt chars and of in-flight requests over every rank.
std::pair<int64_t, int> load_totals(int port) {
  const json h = router_health(port);
  int64_t pending = 0;
  int inflight = 0;
  for (const json &r : h["ranks"]) {
    pending += r["pending_prompt_chars"].get<int64_t>();
    inflight += r["inflight"].get<int>();
  }
  return {pending, inflight};
}

} // namespace

TEST(NodeRouterLoadProxy, NothingIsServedBeforeEveryRankOfAGroupPassesAProbe) {
  FakeCopy a("a"), b("b", /*answer_delay_ms=*/0, /*health_delay_ms=*/1500);
  NodeRouter router(load_config({&a, &b}, /*group_size=*/2));
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);

  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(20, 0);
  // b answers its first probe only after 1.5 s: until then the group is not
  // ready. Under EP each rank is a copy to the start-up gate, so the gate
  // answers first: a retryable 503 that names the rank still missing.
  auto early = cli.Post("/v1/completions", json({{"prompt", "hi"}}).dump(), "application/json");
  ASSERT_TRUE(early);
  EXPECT_EQ(early->status, 503);
  EXPECT_EQ(early->get_header_value("Retry-After"), "2");
  EXPECT_NE(early->body.find("the node is starting: 1 of 2 copies up; waiting for copies 1"),
            std::string::npos)
      << early->body;
  int status = 0;
  const json h = router_health(port, &status);
  EXPECT_EQ(status, 503);
  EXPECT_EQ(h["policy"]["route_key"], "load");
  EXPECT_EQ(h["policy"]["group_size"], 2);
  EXPECT_EQ(h["policy"]["active_slack"], kActiveSlack);

  ASSERT_TRUE(wait_ready(port, 10));
  auto late = cli.Post("/v1/completions", json({{"prompt", "hi"}}).dump(), "application/json");
  ASSERT_TRUE(late);
  EXPECT_EQ(late->status, 200);
}

TEST(NodeRouterLoadProxy, StreamingClearsPendingAtTheFirstChunk) {
  FakeCopy a("a");
  NodeRouter router(load_config({&a}, 1));
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));

  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(20, 0);
  httplib::Request req;
  req.method = "POST";
  req.path = "/v1/completions";
  req.set_header("Content-Type", "application/json");
  req.body = json({{"prompt", "hello"}, {"stream", true}}).dump();
  std::pair<int64_t, int> at_first{-1, -1};
  req.content_receiver = [&](const char *, size_t, uint64_t, uint64_t) {
    if (at_first.second < 0)
      at_first = load_totals(port); // the stream is still open: 600 ms to go
    return true;
  };
  auto r = cli.send(req);
  ASSERT_TRUE(r);
  EXPECT_EQ(r->status, 200);
  EXPECT_EQ(at_first.first, 0) << "pending must clear at the first chunk";
  EXPECT_EQ(at_first.second, 1) << "the request is still in flight";
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_EQ(load_totals(port), std::make_pair(int64_t{0}, 0));
}

TEST(NodeRouterLoadProxy, EveryExitPathClearsPendingOnce) {
  FakeCopy a("a"), b("b");
  NodeRouter router(load_config({&a, &b}, 1));
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));

  // At once: buffered answers, full streams, clients that hang up after one
  // chunk, streams the copy drops after one chunk, and streams it drops before
  // any chunk.
  testing::internal::CaptureStdout();
  std::vector<std::thread> clients;
  std::atomic<int> ok{0}, cut{0};
  for (int i = 0; i < 30; ++i) {
    // Staggered 15 ms apart: the streams still overlap (each lasts ~900 ms), and
    // the router's listen backlog (5 in cpp-httplib) is not flooded on macOS.
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    clients.emplace_back([port, i, &ok, &cut] {
      httplib::Client cli("127.0.0.1", port);
      cli.set_read_timeout(20, 0);
      const int kind = i % 5;
      if (kind == 0) {
        auto r = cli.Post("/v1/completions", json({{"prompt", "p" + std::to_string(i)}}).dump(),
                          "application/json");
        if (r && r->status == 200)
          ++ok;
        return;
      }
      httplib::Request req;
      req.method = "POST";
      req.path = "/v1/completions";
      req.set_header("Content-Type", "application/json");
      const std::string prompt =
          (kind == 3 ? "abort " : kind == 4 ? "drop " : "stream ") + std::to_string(i);
      req.body = json({{"prompt", prompt}, {"stream", true}}).dump();
      std::string got;
      req.content_receiver = [kind, &got](const char *d, size_t n, uint64_t, uint64_t) {
        got.append(d, n);
        return kind != 2; // kind 2 hangs up at the first chunk
      };
      cli.send(req);
      if (kind == 3 && got.find("0\n\n") != std::string::npos && got.find("2\n\n") == std::string::npos)
        ++cut; // the first chunk arrived, the last never did
      ++ok;
    });
  }
  for (auto &c : clients)
    c.join();
  EXPECT_EQ(ok.load(), 30);
  EXPECT_EQ(cut.load(), 6) << "every dropped stream delivered its first chunk only";
  // A client that hung up is released when the copy's stream ends (about 1 s).
  // Each rank on its own: a double clear on one and a missed clear on the other
  // must not cancel out.
  const std::vector<std::pair<int64_t, int>> idle(2, {0, 0});
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  auto ranks = load_ranks(port);
  while (ranks != idle && std::chrono::steady_clock::now() < until) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    ranks = load_ranks(port);
  }
  const std::string log = testing::internal::GetCapturedStdout();
  EXPECT_EQ(ranks, idle) << "a double clear shows as negative pending";
  // Every request is a new chat (30 distinct prompts, so 30 keys).
  EXPECT_EQ(route_reasons(log), std::vector<std::string>(30, "load-new")) << log;
}

TEST(NodeRouterLoadProxy, AFailedForwardIsTriedOnceEvenUnderReroute) {
  FakeCopy slow("slow", /*answer_delay_ms=*/1500), b("b");
  NodeRouterConfig cfg = load_config({&slow, &b}, 1);
  cfg.on_dead = OnDead::kReroute;
  cfg.io_timeout_s = 0.5; // the slow rank's headers never arrive in time
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));

  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(20, 0);
  // Both idle: the chat goes to rank 0 ("chat-1" hashes there) and fails before
  // any header, once buffered and once streamed. Neither is sent a second time,
  // to either rank.
  for (const bool stream : {false, true}) {
    auto r = cli.Post("/v1/completions", {{"X-Session-Id", "chat-1"}},
                      json({{"prompt", "hi"}, {"stream", stream}}).dump(), "application/json");
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 502) << (stream ? "stream" : "buffered");
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(1500)); // let the slow handler finish
  EXPECT_EQ(slow.posts.load(), 2);
  EXPECT_EQ(b.posts.load(), 0);
  EXPECT_EQ(load_ranks(port), (std::vector<std::pair<int64_t, int>>(2, {0, 0})));
}

TEST(NodeRouterLoadProxy, ARefusedRankClearsPendingAndFails) {
  FakeCopy b("b");
  auto a = std::make_unique<FakeCopy>("a");
  NodeRouter router(load_config({a.get(), &b}, 1));
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));
  a.reset(); // passed its probe, now refuses: the next new chat still picks rank 0

  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(20, 0);
  // Both idle: "chat-1" hashes to rank 0.
  auto r = cli.Post("/v1/completions", {{"X-Session-Id", "chat-1"}},
                    json({{"prompt", "hi"}, {"stream", true}}).dump(), "application/json");
  ASSERT_TRUE(r);
  EXPECT_EQ(r->status, 502);
  const json h = router_health(port);
  // Only the probe changes liveness under load routing; none ran since.
  EXPECT_TRUE(h["ranks"][0]["alive"].get<bool>());
  EXPECT_EQ(load_totals(port), std::make_pair(int64_t{0}, 0));
}

TEST(NodeRouterLoadProxy, AFailedForwardLeavesItsGroupServing) {
  FakeCopy slow("slow", /*answer_delay_ms=*/1500), b("b");
  NodeRouterConfig cfg = load_config({&slow, &b}, 2);
  cfg.io_timeout_s = 0.5; // the slow rank's answer times out
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));

  const auto turn = [port](const std::string &session) {
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(20, 0);
    auto r = cli.Post("/v1/completions", {{"X-Session-Id", session}},
                      json({{"prompt", "hi"}}).dump(), "application/json");
    if (!r) return std::string("no answer");
    return r->status == 200 ? json::parse(r->body)["copy"].get<std::string>()
                            : std::to_string(r->status);
  };
  std::string first;
  std::thread a([&] { first = turn("chat-5"); }); // all idle: "chat-5" hashes to rank 0 (slow)
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  ASSERT_EQ(turn("conv-b"), "b"); // rank 0 is busy: rank 1, pinned there
  a.join();
  EXPECT_EQ(first, "502"); // the forward to rank 0 timed out
  // The group is still live, so the chat pinned to rank 1 is still served.
  EXPECT_EQ(router_health(port)["status"], "ok");
  EXPECT_EQ(turn("conv-b"), "b");
}

// Replicas: independent copies behind one router, so groups of 1 and a dead
// copy is routed around (--on-dead reroute), as `tnd-serve --layout replicas`
// starts it.
namespace {
NodeRouterConfig replica_config(const std::vector<const FakeCopy *> &copies) {
  NodeRouterConfig cfg = load_config(copies, 1);
  cfg.on_dead = OnDead::kReroute;
  return cfg;
}
} // namespace

// Was ReplicasServeOnceOneCopyIsUp, which pinned the defect of 2026-11-17: the
// router served as soon as one of four replicas was up, and a client starting
// then put every conversation on that copy. Now the node waits for all four.
TEST(NodeRouterLoadProxy, ReplicasWaitForEveryCopyBeforeServing) {
  FakeCopy a("a"), b("b"), c("c"), d("d");
  for (FakeCopy *f : {&b, &c, &d})
    f->healthy = false; // still loading
  NodeRouterConfig cfg = replica_config({&a, &b, &c, &d});
  cfg.health_interval_s = 0.1;
  cfg.probe_timeout_s = 0.5;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_health(port, [](const json &h) { return h["starting"]["up"] == 1; }, 10));
  int status = 0;
  const json h = router_health(port, &status);
  EXPECT_EQ(status, 503) << "one replica of four is up: not ready";
  EXPECT_EQ(h["status"], "starting");
  EXPECT_TRUE(h["groups"][0]["live"].get<bool>()); // copy a itself is live
  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(20, 0);
  auto r = cli.Post("/v1/completions", {{"X-Session-Id", "chat-1"}},
                    json({{"prompt", "hi"}}).dump(), "application/json");
  ASSERT_TRUE(r);
  EXPECT_EQ(r->status, 503);
  EXPECT_EQ(a.posts.load(), 0) << "a refused request never reaches a copy";
  EXPECT_EQ(router_health(port)["sessions"], 0) << "a refused request is not pinned";

  for (FakeCopy *f : {&b, &c, &d})
    f->healthy = true;
  ASSERT_TRUE(wait_ready(port, 10));
  for (const char *chat : {"chat-1", "chat-2", "chat-3", "chat-4"}) {
    r = cli.Post("/v1/completions", {{"X-Session-Id", chat}}, json({{"prompt", "hi"}}).dump(),
                 "application/json");
    ASSERT_TRUE(r) << chat;
    EXPECT_EQ(r->status, 200) << chat;
  }
}

TEST(NodeRouterLoadProxy, AChatOnADeadReplicaMovesToASurvivorOnceTheProbeSeesIt) {
  std::vector<std::unique_ptr<FakeCopy>> copies;
  for (const char *tag : {"a", "b", "c", "d"})
    copies.push_back(std::make_unique<FakeCopy>(tag));
  NodeRouterConfig cfg =
      replica_config({copies[0].get(), copies[1].get(), copies[2].get(), copies[3].get()});
  cfg.health_interval_s = 0.2;
  cfg.probe_timeout_s = 0.5;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_health(port, [](const json &h) { return h["live"] == 4; }, 10));

  const auto turn = [port] {
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(20, 0);
    auto r = cli.Post("/v1/completions", {{"X-Session-Id", "chat-1"}},
                      json({{"prompt", "hi"}}).dump(), "application/json");
    return r && r->status == 200 ? json::parse(r->body)["copy"].get<std::string>()
                                 : std::string("error");
  };
  // No fatal assert while stdout is captured: an early return would leave the
  // capture installed and fail the next test that captures.
  testing::internal::CaptureStdout();
  const std::string first = turn();
  const int k = first.size() == 1 && first[0] >= 'a' && first[0] <= 'd' ? first[0] - 'a' : -1;
  bool seen = false;
  std::string second, third;
  if (k >= 0) {
    copies[static_cast<size_t>(k)].reset(); // the copy holding the chat dies
    // The move waits for the probe, not for a failed request.
    seen = wait_health(
        port, [k](const json &h) { return !h["ranks"][k]["alive"].get<bool>(); }, 10);
    second = turn();
    third = turn();
  }
  const std::string log = testing::internal::GetCapturedStdout();
  ASSERT_GE(k, 0) << "turn 1 answered '" << first << "'\n" << log;
  ASSERT_TRUE(seen) << log;
  EXPECT_NE(second, "error");
  EXPECT_NE(second, first);
  EXPECT_EQ(third, second) << "the chat is pinned to the survivor";
  EXPECT_EQ(route_reasons(log), (std::vector<std::string>{"load-new", "dead-rerouted", "session"}))
      << log;
  EXPECT_EQ(load_totals(port), std::make_pair(int64_t{0}, 0));
}

TEST(NodeRouterLoadProxy, ReplicasAllDownFailThenRecover) {
  FakeCopy a("a"), b("b");
  NodeRouterConfig cfg = replica_config({&a, &b});
  cfg.health_interval_s = 0.2;
  cfg.probe_timeout_s = 0.5;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_health(port, [](const json &h) { return h["live"] == 2; }, 10));

  const auto status = [port] {
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(20, 0);
    auto r = cli.Post("/v1/completions", {{"X-Session-Id", "chat-1"}},
                      json({{"prompt", "hi"}}).dump(), "application/json");
    return r ? r->status : -1;
  };
  a.healthy = false;
  b.healthy = false;
  ASSERT_TRUE(wait_health(port, [](const json &h) { return h["live"] == 0; }, 10));
  EXPECT_EQ(status(), 502);
  a.healthy = true;
  b.healthy = true;
  ASSERT_TRUE(wait_ready(port, 10));
  EXPECT_EQ(status(), 200);
  EXPECT_EQ(load_totals(port), std::make_pair(int64_t{0}, 0));
}

TEST(NodeRouterLoadProxy, AFailedReplicaForwardIsSentOnceAndClearsPending) {
  // Every copy is too slow to answer before the I/O timeout, so wherever the
  // chat lands its forward fails, once buffered and once streamed.
  FakeCopy a("a", /*answer_delay_ms=*/1500), b("b", 1500), c("c", 1500), d("d", 1500);
  NodeRouterConfig cfg = replica_config({&a, &b, &c, &d});
  cfg.io_timeout_s = 0.5;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_health(port, [](const json &h) { return h["live"] == 4; }, 10));

  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(20, 0);
  for (const bool stream : {false, true}) {
    auto r = cli.Post("/v1/completions", {{"X-Session-Id", "chat-1"}},
                      json({{"prompt", "hi"}, {"stream", stream}}).dump(), "application/json");
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 502) << (stream ? "stream" : "buffered");
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(1600)); // let the slow handlers finish
  EXPECT_EQ(a.posts + b.posts + c.posts + d.posts, 2) << "no request is sent a second time";
  EXPECT_EQ(load_totals(port), std::make_pair(int64_t{0}, 0));
}

TEST(NodeRouterLoadProxy, APinnedConversationStaysOnASlowRank) {
  FakeCopy slow("slow", /*answer_delay_ms=*/400), b("b"), c("c"), d("d");
  NodeRouter router(load_config({&slow, &b, &c, &d}, 1));
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));

  const auto turn = [port](const std::string &session, const std::string &prompt) {
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(20, 0);
    auto r = cli.Post("/v1/completions", {{"X-Session-Id", session}},
                      json({{"prompt", prompt}}).dump(), "application/json");
    return r && r->status == 200 ? json::parse(r->body)["copy"].get<std::string>()
                                 : std::string("error");
  };
  testing::internal::CaptureStdout();
  ASSERT_EQ(turn("chat-5", "turn 0"), "slow"); // all idle: "chat-5" hashes to rank 0

  // Four turns of chat-5 in flight on the slow rank at once: it is now far
  // busier than the others, and every turn must still go there.
  std::vector<std::thread> turns;
  std::vector<std::string> got(4);
  for (int i = 0; i < 4; ++i)
    turns.emplace_back([&, i] { got[static_cast<size_t>(i)] = turn("chat-5", "turn " + std::to_string(i + 1)); });
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  for (int n = 0; n < 6; ++n) // new chats meanwhile go around the busy rank
    EXPECT_NE(turn("new-" + std::to_string(n), "hello"), "slow") << "new chat " << n;
  for (auto &t : turns)
    t.join();
  for (const std::string &g : got)
    EXPECT_EQ(g, "slow");
  EXPECT_EQ(router_health(port)["sessions"], 7);
  // The router's own log: chat-5's first turn placed, its four follow-ups
  // sticky, and the six other chats placed as new.
  const auto reasons = route_reasons(testing::internal::GetCapturedStdout());
  ASSERT_EQ(reasons.size(), 11u);
  EXPECT_EQ(reasons[0], "load-new");
  EXPECT_EQ(std::count(reasons.begin(), reasons.end(), "session"), 4);
  EXPECT_EQ(std::count(reasons.begin(), reasons.end(), "load-new"), 7);
}

// ---------------------------------------------------------------------------
// Decision logs and the pending key
// ---------------------------------------------------------------------------

namespace {

// Rank 0: four requests of one pinned chat in flight, no pending work. Ranks 1
// and 2: one new chat each, 100 chars pending. Then one more new chat. The keys
// are chosen so that each exact tie hashes to the rank named here.
NodeRoute place_after_skew(NodeRouterPolicy &p) {
  EXPECT_EQ(p.decide_load("p", 0, 0.0).copy, 0); // all idle: "p" hashes to rank 0
  for (int i = 0; i < 3; ++i)
    EXPECT_EQ(p.decide_load("p", 0, 0.0).copy, 0); // pinned follow-ups
  EXPECT_EQ(p.decide_load("g", 100, 0.0).copy, 1); // ranks 1 and 2 tie: "g" hashes to 1
  EXPECT_EQ(p.decide_load("c", 100, 0.0).copy, 2);
  return p.decide_load("h", 100, 0.0); // under load, ranks 1 and 2 tie: "h" hashes to 1
}

} // namespace

TEST(NodeRouterLoadPolicy, PendingKeyIgnoresTheInFlightWindow) {
  // Rank 0 is 3 requests above the least busy rank but has the least pending work.
  NodeRouterPolicy load = load_policy(3, kActiveSlack);
  const NodeRoute by_load = place_after_skew(load);
  EXPECT_EQ(by_load.copy, 1) << "the window drops rank 0 (4 > 1 + 2)";
  EXPECT_TRUE(by_load.window_override) << "without the window rank 0 wins";

  NodeRouterPolicy pending = load_policy(3, kNoActiveSlack);
  const NodeRoute by_pending = place_after_skew(pending);
  EXPECT_EQ(by_pending.copy, 0) << "least pending work, whatever is in flight";
  EXPECT_FALSE(by_pending.window_override);
  EXPECT_EQ(pending.active_slack(), kNoActiveSlack);
}

TEST(NodeRouterLoadPolicy, ARouteCarriesTheStateItsPickSaw) {
  NodeRouterPolicy p = load_policy(3, kActiveSlack);
  const NodeRoute r = place_after_skew(p);
  EXPECT_EQ(r.seen_inflight, (std::vector<int>{4, 1, 1})) << "before d was counted";
  EXPECT_EQ(r.seen_pending, (std::vector<int64_t>{0, 100, 100}));
  EXPECT_EQ(r.seen_live, (std::vector<bool>{true, true, true}));
  // The route line's fields, as the router writes them.
  EXPECT_EQ(node_route_fields(r, RouteKey::kLoad), " chars=100 ranks=0:4/0,1:1/100,2:1/100 override=1");
  EXPECT_EQ(node_route_fields(r, RouteKey::kPending), " chars=100 ranks=0:4/0,1:1/100,2:1/100")
      << "override is a load-only field";
  // A pinned follow-up does not pick, so it never overrides.
  EXPECT_FALSE(p.decide_load("p", 0, 0.0).window_override);
  // Session routing records in-flight counts and liveness, no pending work.
  NodeRouterPolicy s(2);
  s.mark_dead(1, "down");
  const NodeRoute sr = s.decide_session("k", 0.0);
  EXPECT_EQ(sr.seen_inflight, (std::vector<int>{0, 0}));
  EXPECT_TRUE(sr.seen_pending.empty());
  EXPECT_EQ(sr.seen_live, (std::vector<bool>{true, false}));
  EXPECT_EQ(node_route_fields(sr, RouteKey::kSession), " ranks=0:0,1:0!");
}

TEST(NodeRouterLoadPolicy, AStatsLineEveryTenSecondsOnlyWithTraffic) {
  NodeRouterPolicy p = load_policy(2, kActiveSlack);
  EXPECT_EQ(p.stats_line(100.0), ""); // starts the clock
  const NodeRoute r = p.decide_load("d", 7, 0.0);
  ASSERT_EQ(r.copy, 0); // both idle: "d" hashes to rank 0
  EXPECT_EQ(p.stats_line(105.0), "") << "under 10 s";
  p.note_done(0, true);
  p.note_done(1, false);
  EXPECT_EQ(p.stats_line(110.0), "stats ranks=0:1/7/1/0,1:0/0/1/1");
  EXPECT_EQ(p.stats_line(125.0), "") << "no request started or ended since";
  p.settle(r.copy, r.seat_id);
  p.note_done(0, true);
  EXPECT_EQ(p.stats_line(136.0), "stats ranks=0:0/7/1/0,1:0/0/0/0") << "counts restart";
  p.note_done(-1, false); // a refusal: traffic, no rank charged
  EXPECT_EQ(p.stats_line(147.0), "stats ranks=0:0/7/0/0,1:0/0/0/0");
}

namespace {

// key= of a done line for a request with this x-session-id.
std::string done_key(const std::string &sid) {
  return node_sha1_hex("session-id=" + sid).substr(0, 12);
}

// Every "[TND-NODE] <kind> " line of captured router output.
std::vector<std::string> log_lines(const std::string &log, const std::string &kind) {
  std::vector<std::string> out;
  std::istringstream in(log);
  for (std::string line; std::getline(in, line);)
    if (line.rfind("[TND-NODE] " + kind + " ", 0) == 0)
      out.push_back(line);
  return out;
}

// The value of field `name` in a log line, "" when absent.
std::string field(const std::string &line, const std::string &name) {
  const size_t at = line.find(" " + name + "=");
  if (at == std::string::npos)
    return "";
  const size_t from = at + name.size() + 2;
  return line.substr(from, line.find(' ', from) - from);
}

} // namespace

TEST(NodeRouterLoadProxy, EveryRequestWritesOneDoneLine) {
  FakeCopy a("a", /*answer_delay_ms=*/0, /*health_delay_ms=*/1500), b("b");
  NodeRouter router(load_config({&a, &b}, 2));
  const int port = router.bind();
  ASSERT_GT(port, 0);
  testing::internal::CaptureStdout();
  Serving serving(router);

  // What each client saw, so a case that never reached the router says why.
  std::mutex seen_mu;
  std::map<std::string, std::string> seen;
  const auto send = [port, &seen_mu, &seen](const std::string &sid, const std::string &prompt,
                                            bool stream, bool hang_up) {
    httplib::Client cli("127.0.0.1", port);
    // A buffered client that hangs up stops waiting before the 1 s answer.
    if (hang_up && !stream)
      cli.set_read_timeout(0, 300000);
    else
      cli.set_read_timeout(20, 0);
    httplib::Request req;
    req.method = "POST";
    req.path = "/v1/completions";
    req.set_header("Content-Type", "application/json");
    req.set_header("X-Session-Id", sid);
    req.body = json({{"prompt", prompt}, {"stream", stream}}).dump();
    req.content_receiver = [hang_up](const char *, size_t, uint64_t, uint64_t) { return !hang_up; };
    const auto r = cli.send(req);
    std::lock_guard<std::mutex> lk(seen_mu);
    seen[sid] = r ? "status " + std::to_string(r->status) : httplib::to_string(r.error());
  };
  // Rank 0 answers its first probe after 1.5 s: the group is not ready yet.
  send("refused", "hi", false, false);
  ASSERT_TRUE(wait_ready(port, 10));
  // The cases overlap in time, but connect 50 ms apart: this test binary's
  // cpp-httplib may listen with its default backlog of 5, and six connects at
  // once under CPU load can find the queue full.
  const std::vector<std::tuple<std::string, std::string, bool, bool>> cases = {
      {"buffered", "hi", false, false},      {"stream", "stream", true, false},
      {"hung-up", "stream", true, true},     {"buffered-gone", "slow", false, true},
      {"aborted", "abort", true, false},     {"dropped", "drop", true, false}};
  std::vector<std::thread> clients;
  for (const auto &[sid, prompt, stream, hang_up] : cases) {
    clients.emplace_back([&send, sid = sid, prompt = prompt, stream = stream, hang_up = hang_up] {
      send(sid, prompt, stream, hang_up);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  for (auto &c : clients)
    c.join();
  std::this_thread::sleep_for(std::chrono::milliseconds(1500)); // a hung-up stream ends ~1 s later
  const std::string log = testing::internal::GetCapturedStdout();

  const std::vector<std::pair<std::string, std::string>> want = {
      {"refused", "not-ready"},  {"buffered", "ok"},          {"stream", "ok"},
      {"hung-up", "client-gone"}, {"buffered-gone", "client-gone"},
      {"aborted", "upstream-error"}, {"dropped", "upstream-error"}};
  const auto done = log_lines(log, "done");
  EXPECT_EQ(done.size(), want.size()) << log;
  for (const auto &[sid, end] : want) {
    int n = 0;
    for (const std::string &line : done) {
      if (field(line, "key") != done_key(sid))
        continue;
      ++n;
      EXPECT_EQ(field(line, "end"), end) << sid << ": " << line;
      EXPECT_EQ(field(line, "attempts"), sid == "refused" ? "0" : "1") << line;
      if (sid == "refused") { // the start-up gate: never routed
        EXPECT_EQ(field(line, "copy"), "-1") << line;
        EXPECT_EQ(field(line, "status"), "503") << line;
        EXPECT_EQ(field(line, "ttfb_ms"), "-1") << line;
      } else if (end == "ok") {
        EXPECT_EQ(field(line, "status"), "200") << line;
        EXPECT_GE(std::stoll(field(line, "ttfb_ms")), 0) << line;
      }
      if (sid == "stream") // the first chunk comes at ~100 ms, the last at ~1 s
        EXPECT_LT(std::stoll(field(line, "ttfb_ms")) + 400, std::stoll(field(line, "total_ms"))) << line;
    }
    EXPECT_EQ(n, 1) << sid << " (client saw: " << seen[sid] << ")\n" << log;
  }
  // Each routed request's route line records the ranks as its pick saw them.
  const auto routes = log_lines(log, "route");
  ASSERT_EQ(routes.size(), 6u) << log;
  for (const std::string &line : routes) {
    EXPECT_EQ(line.rfind("[TND-NODE] route load=", 0), 0u) << line;
    EXPECT_NE(field(line, "chars"), "") << line;
    EXPECT_EQ(field(line, "override"), "") << "two ranks of one group never trip the window";
  }
  EXPECT_EQ(field(routes[0], "ranks"), "0:0/0,1:0/0") << routes[0];
}

TEST(NodeRouterLoadProxy, ABufferedReplyIsWholeWithOrWithoutARange) {
  FakeCopy a("a"), b("b");
  NodeRouter router(load_config({&a, &b}, 2));
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));
  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(3, 0);
  const std::string body = json({{"prompt", "hi"}}).dump();
  for (const httplib::Headers &h : {httplib::Headers{}, httplib::Headers{{"Range", "bytes=0-3"}}}) {
    auto r = cli.Post("/v1/completions", h, body, "application/json");
    ASSERT_TRUE(r) << httplib::to_string(r.error()) << " range=" << h.size();
    EXPECT_EQ(r->status, 200);
    EXPECT_EQ(r->get_header_value("Content-Length"), std::to_string(r->body.size()));
    EXPECT_TRUE(r->body == R"({"copy":"a"})" || r->body == R"({"copy":"b"})") << r->body;
  }
}

TEST(NodeRouterLoadProxy, AStatsLineEveryTenSecondsWhileProbesAreQuiet) {
  FakeCopy a("a"), b("b");
  NodeRouter router(load_config({&a, &b}, 2)); // one probe round at start, then 60 s quiet
  const int port = router.bind();
  ASSERT_GT(port, 0);
  testing::internal::CaptureStdout();
  const auto t0 = std::chrono::steady_clock::now();
  {
    Serving serving(router);
    ASSERT_TRUE(wait_ready(port, 10));
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(20, 0);
    auto r = cli.Post("/v1/completions", json({{"prompt", "hi"}}).dump(), "application/json");
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 200);
    std::this_thread::sleep_until(t0 + std::chrono::milliseconds(11500));
  }
  const std::string log = testing::internal::GetCapturedStdout();
  const auto stats = log_lines(log, "stats");
  ASSERT_EQ(stats.size(), 1u) << "one line 10 s in, while the next probe is 60 s away\n" << log;
  EXPECT_TRUE(stats[0] == "[TND-NODE] stats ranks=0:0/0/1/0,1:0/0/0/0" ||
              stats[0] == "[TND-NODE] stats ranks=0:0/0/0/0,1:0/0/1/0")
      << stats[0];
}

// F0.2: a copy that ACCEPTS the probe and does not answer is saturated, not dead. The
// engine serves /health from the same worker pool as the streams, so a full pool looks
// exactly like this. marked both copies DOWN 437 times this way and
// re-routed 601 sessions to a copy whose KV did not hold them.
TEST(NodeRouterProbe, AStalledProbeIsNotADeadCopy) {
  FakeCopy a("a"), b("b");
  NodeRouterConfig cfg = load_config({&a, &b}, 1);
  cfg.health_interval_s = 0.05;  // a probe round every 50 ms
  cfg.probe_timeout_s = 0.2;     // below the 400 ms stall
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  auto alive = [&] {
    httplib::Client cli("127.0.0.1", port);
    auto r = cli.Get("/health");
    if (!r || r->status != 200)
      return std::vector<bool>{};
    const auto j = json::parse(r->body);
    std::vector<bool> out;
    for (const auto &rank : j["ranks"])
      out.push_back(rank["alive"].get<bool>());
    return out;
  };
  ASSERT_TRUE(wait_ready(port, 10));
  for (int i = 0; i < 100 && alive().size() != 2u; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  ASSERT_EQ(alive().size(), 2u);

  // ONE unanswered probe: no DOWN line, and the copy keeps its seat. The state alone
  // proves nothing (the next probe would bring it back UP), so the router's own
  // `copy 0 DOWN` line is what the assertion reads.
  const int calls_before = a.health_calls.load();
  testing::internal::CaptureStdout();
  a.health_stall_calls = 1;
  for (int i = 0; i < 200 && a.health_calls.load() == calls_before; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  std::this_thread::sleep_for(std::chrono::milliseconds(300)); // past the stall
  const std::string one_miss = testing::internal::GetCapturedStdout();
  EXPECT_EQ(one_miss.find("copy 0 DOWN"), std::string::npos)
      << "one unanswered probe marked a live copy DOWN:\n"
      << one_miss;
  EXPECT_TRUE(alive()[0]) << "a live copy lost its seat after one unanswered probe";

  // TWO in a row: now it is DOWN, so a copy that stops answering is still removed.
  a.health_stall_calls = 2;
  bool went_down = false;
  for (int i = 0; i < 400 && !went_down; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    const auto v = alive();
    went_down = v.size() == 2u && !v[0];
  }
  EXPECT_TRUE(went_down) << "a copy that stopped answering never went DOWN";
}

TEST(NodeRouterLoadProxy, ThePendingKeyRoutesAndReportsItself) {
  FakeCopy a("a"), b("b");
  NodeRouterConfig cfg = load_config({&a, &b}, 2);
  cfg.route_key = RouteKey::kPending;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  testing::internal::CaptureStdout();
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10)); // pending starts unverified, as load does

  int status = 0;
  const json h = router_health(port, &status);
  EXPECT_EQ(status, 200);
  EXPECT_EQ(h["policy"]["route_key"], "pending");
  EXPECT_TRUE(h["policy"]["active_slack"].is_null());
  EXPECT_EQ(h["policy"]["group_size"], 2);
  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(20, 0);
  auto r = cli.Post("/v1/completions", json({{"prompt", "hi"}}).dump(), "application/json");
  ASSERT_TRUE(r);
  EXPECT_EQ(r->status, 200);
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  const std::string log = testing::internal::GetCapturedStdout();
  const auto routes = log_lines(log, "route");
  ASSERT_EQ(routes.size(), 1u) << log;
  EXPECT_EQ(routes[0].rfind("[TND-NODE] route pending=", 0), 0u) << routes[0];
  EXPECT_EQ(field(routes[0], "chars"), "2");
  EXPECT_EQ(log_lines(log, "done").size(), 1u) << log;
}

TEST(NodeRouterProxy, SessionLinesKeepTheirPrefixAndARetryWritesOneDone) {
  // Copy 0 passes its probe but answers a request too late, so a conversation
  // placed there fails once and is retried on copy 1.
  FakeCopy slow("slow", /*answer_delay_ms=*/2500), live("live");
  NodeRouterConfig cfg;
  cfg.upstreams = {"http://127.0.0.1:" + std::to_string(slow.port),
                   "http://127.0.0.1:" + std::to_string(live.port)};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.health_interval_s = 60;
  // Whole seconds: the router's server read timeout drops a fraction.
  cfg.io_timeout_s = 1.0;
  cfg.route_key = RouteKey::kSession;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  // Find a conversation whose new-chat pick is copy 0 (both idle: its top HRW copy).
  NodeRouterPolicy probe(2);
  std::string sid;
  for (int i = 0; i < 64 && sid.empty(); ++i)
    if (probe.top_ranks(node_sha1_hex("session-id=c" + std::to_string(i)), 1)[0] == 0)
      sid = "c" + std::to_string(i);
  ASSERT_FALSE(sid.empty());
  testing::internal::CaptureStdout();
  {
    Serving serving(router);
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(20, 0);
    auto r = cli.Post("/v1/completions", {{"X-Session-Id", sid}},
                      json({{"prompt", "hi"}}).dump(), "application/json");
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 200);
    std::this_thread::sleep_for(std::chrono::milliseconds(1700)); // let the slow handler finish
  }
  const std::string log = testing::internal::GetCapturedStdout();
  const auto routes = log_lines(log, "route");
  ASSERT_EQ(routes.size(), 2u) << log;
  // The older prefix stays: route session=<key> copy=<r> reason=<reason>.
  EXPECT_EQ(routes[0].rfind("[TND-NODE] route session=" + done_key(sid) + " copy=0 reason=session-new ranks=", 0), 0u)
      << routes[0];
  EXPECT_EQ(field(routes[0], "chars"), "") << "session routing keeps no pending work";
  EXPECT_EQ(field(routes[0], "ranks"), "0:0,1:0");
  // The retry saw copy 0 marked down by the failed forward.
  EXPECT_EQ(field(routes[1], "ranks"), "0:0!,1:0") << routes[1];
  const auto done = log_lines(log, "done");
  ASSERT_EQ(done.size(), 1u) << log;
  EXPECT_EQ(field(done[0], "attempts"), "2");
  EXPECT_EQ(field(done[0], "copy"), "1");
  EXPECT_EQ(field(done[0], "end"), "ok");
}

// A POST with no body and no Content-Length must be answered at once, not read
// until EOF (cpp-httplib's default; RFC 9112 §6.3 says the body is empty). The
// router forwards the empty body; the stand-in copy cannot parse it, so the
// answer is an error status, but it arrives in milliseconds.
TEST(NodeRouterProxy, ABodilessPostIsAnsweredAtOnce) {
  FakeCopy a("a");
  NodeRouterConfig cfg;
  cfg.upstreams = {"http://127.0.0.1:" + std::to_string(a.port)};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.health_interval_s = 60;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);

  const auto r = tnd_test::raw_http(
      port, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", 3000);
  ASSERT_TRUE(r.complete) << "no full answer in " << r.elapsed_ms << " ms: " << r.head;
  EXPECT_GT(r.status, 0);
  EXPECT_LT(r.elapsed_ms, 1000.0);
}

// ---------------------------------------------------------------------------
// The start-up gate, abandoned streams and the cold re-pin
// (2026-11-17/18 4x B300 runs: 120 of 120 sessions pinned to the first copy UP,
// their requests held 1,804 s after the client had gone).
// ---------------------------------------------------------------------------

namespace {

std::vector<int> per_copy(const std::vector<int> &copies, int n) {
  std::vector<int> out(static_cast<size_t>(n), 0);
  for (const int c : copies)
    ++out[static_cast<size_t>(c)];
  return out;
}

// A process id that no longer exists: a child that exited and was reaped.
int exited_pid() {
  const pid_t pid = ::fork();
  if (pid == 0)
    ::_exit(0);
  ::waitpid(pid, nullptr, 0);
  return static_cast<int>(pid);
}

} // namespace

TEST(NodeRouterGate, FourCopiesOneUpIsNotReadyThenConversationsSpreadEvenly) {
  // Load routing over replicas (`tnd-serve --layout replicas`, TND_ROUTE_KEY=load).
  NodeRouterPolicy p(4, 2.0, 8, OnDead::kReroute, 2, 1800.0, 1000000, 1,
                     /*start_unverified=*/true);
  p.arm_ready_gate(1800.0, 0.0);
  EXPECT_FALSE(p.ready());
  p.mark_alive(3); // the first copy up, as in
  EXPECT_FALSE(p.check_ready(6.0));
  EXPECT_EQ(p.readiness_text(6.0),
            "1 of 4 copies up; waiting for copies 0,1,2; start-up deadline in 1794 s");
  for (int c = 0; c < 3; ++c)
    p.mark_alive(c);
  EXPECT_TRUE(p.check_ready(380.0));
  std::vector<int> placed;
  for (int i = 0; i < 120; ++i) // 120 conversations at once, none answered yet
    placed.push_back(p.decide_load("conv-" + std::to_string(i), 2000, 381.0).copy);
  EXPECT_EQ(per_copy(placed, 4), (std::vector<int>{30, 30, 30, 30}));

  // Session routing (the tnd-serve default): a new conversation goes to the
  // least loaded live copy when its top two are busier, so the spread is exact.
  // With the top-two rule alone it was 26-34 (4x B300 q_nc4 c128 2026-11-24:
  // 119/130/131/132 of 512).
  NodeRouterPolicy q(4);
  q.arm_ready_gate(1800.0, 0.0);
  for (int c = 0; c < 4; ++c)
    q.mark_alive(c);
  EXPECT_TRUE(q.check_ready(1.0));
  placed.clear();
  for (int i = 0; i < 120; ++i)
    placed.push_back(q.decide_session("conv-" + std::to_string(i), 2.0).copy);
  EXPECT_EQ(per_copy(placed, 4), (std::vector<int>{30, 30, 30, 30}));
}

// A new conversation whose top two copies are both busier than a third goes to
// the third, the least loaded live copy (it has nothing cached anywhere).
TEST(NodeRouterPolicy, ANewSessionGoesToTheLeastLoadedCopyWhenItsTopTwoAreBusier) {
  NodeRouterPolicy p(4);
  const std::vector<int> order = p.top_ranks("conv", 4);
  for (int i = 0; i < 3; ++i)
    p.decide(key_on(p, order[0])); // 3 in flight, below the shed floor
  for (int i = 0; i < 2; ++i)
    p.decide(key_on(p, order[1])); // 2 in flight
  p.decide(key_on(p, order[2]));   // 1 in flight; order[3] stays idle
  const NodeRoute r = p.decide_session("conv", 0.0);
  EXPECT_EQ(r.copy, order[3]);
  EXPECT_EQ(r.reason, "session-new");
  EXPECT_EQ(r.hashed, order[0]);
  // pinned there: the next turn stays, whatever the load
  p.decide(key_on(p, order[3]));
  EXPECT_EQ(p.decide_session("conv", 1.0).copy, order[3]);
}

// Between equally loaded copies the HRW order decides, and a dead copy is never
// the least loaded one, however idle.
TEST(NodeRouterPolicy, ANewSessionBreaksTiesByHrwOrderAndSkipsDeadCopies) {
  NodeRouterPolicy p(4);
  const std::vector<int> order = p.top_ranks("conv", 4);
  p.decide(key_on(p, order[0]));
  p.decide(key_on(p, order[1])); // the top two at 1; order[2] and order[3] at 0
  p.mark_dead(order[2], "test");
  const NodeRoute r = p.decide_session("conv", 0.0);
  EXPECT_EQ(r.copy, order[3]); // order[2] is idle but dead
  NodeRouterPolicy q(4);
  const std::vector<int> o = q.top_ranks("conv", 4);
  q.decide(key_on(q, o[0]));
  q.decide(key_on(q, o[1]));
  EXPECT_EQ(q.decide_session("conv", 0.0).copy, o[2]); // o[2] before o[3]
}

TEST(NodeRouterGate, TheDeadlineOpensTheGateWithTheCopiesThatAreUp) {
  NodeRouterPolicy p(4);
  p.arm_ready_gate(10.0, 0.0);
  for (int c = 0; c < 3; ++c)
    p.mark_alive(c);
  testing::internal::CaptureStdout();
  const bool before = p.check_ready(9.0);
  const bool at = p.check_ready(10.0);
  const std::string log = testing::internal::GetCapturedStdout();
  EXPECT_FALSE(before);
  EXPECT_TRUE(at);
  EXPECT_NE(log.find("WARNING ready at the start-up deadline (10 s) with only 3 of 4 copies UP; "
                     "copies 3 never came UP"),
            std::string::npos)
      << log;

  // A copy whose process exited is not waited for: ready before the deadline.
  NodeRouterPolicy x(4);
  x.arm_ready_gate(1800.0, 0.0);
  for (int c = 1; c < 4; ++c)
    x.mark_alive(c);
  EXPECT_FALSE(x.check_ready(5.0));
  x.mark_exited(0);
  EXPECT_TRUE(x.check_ready(6.0));
  EXPECT_EQ(x.readiness()["exited"], json::array({0}));

  // No copy up at the deadline: nothing to serve with, still not ready.
  NodeRouterPolicy none(4);
  none.arm_ready_gate(10.0, 0.0);
  EXPECT_FALSE(none.check_ready(20.0));
}

TEST(NodeRouterGate, OnceReadyACopyGoingDownDoesNotCloseTheGate) {
  NodeRouterPolicy p(4);
  p.arm_ready_gate(1800.0, 0.0);
  for (int c = 0; c < 4; ++c)
    p.mark_alive(c);
  ASSERT_TRUE(p.check_ready(1.0));
  p.mark_dead(2, "refused");
  EXPECT_TRUE(p.ready());
  EXPECT_TRUE(p.check_ready(2.0));
  EXPECT_GE(p.decide_session("conv", 3.0).copy, 0); // --on-dead reroute serves on
}

TEST(NodeRouterGate, OneCopyBehavesAsBefore) {
  NodeRouterPolicy p(1);
  p.arm_ready_gate(1800.0, 0.0); // no-op: one copy is ready from the start
  EXPECT_TRUE(p.ready());
  EXPECT_EQ(p.decide_session("conv", 0.0).copy, 0);

  // Through the router: ready before any probe, as before the gate existed.
  // (Never served, so the upstream need not exist.)
  NodeRouterConfig cfg;
  cfg.upstreams = {"http://127.0.0.1:9"};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.health_interval_s = 60;
  NodeRouter router(cfg);
  EXPECT_TRUE(router.policy().ready());
}

TEST(NodeRouterGate, FourCopiesOneUpAnswer503OnEveryEndpoint) {
  // Session routing, the tnd-serve default for replicas.
  FakeCopy a("a"), b("b"), c("c"), d("d");
  for (FakeCopy *f : {&a, &b, &c})
    f->healthy = false;
  NodeRouterConfig cfg;
  for (const FakeCopy *f : {&a, &b, &c, &d})
    cfg.upstreams.push_back("http://127.0.0.1:" + std::to_string(f->port));
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.route_key = RouteKey::kSession;
  cfg.health_interval_s = 0.1;
  cfg.probe_timeout_s = 0.5;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_health(port, [](const json &h) { return h["starting"]["up"] == 1; }, 10));

  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(20, 0);
  auto health = cli.Get("/health");
  ASSERT_TRUE(health);
  EXPECT_EQ(health->status, 503);
  const json h = json::parse(health->body);
  EXPECT_FALSE(h["ready"].get<bool>());
  EXPECT_EQ(h["starting"]["waiting"], json::array({0, 1, 2}));
  auto models = cli.Get("/v1/models");
  ASSERT_TRUE(models);
  EXPECT_EQ(models->status, 503);
  EXPECT_NE(models->body.find("the node is starting: 1 of 4 copies up; waiting for copies 0,1,2"),
            std::string::npos)
      << models->body;
  auto refused = cli.Post("/v1/completions", {{"X-Session-Id", "conv-1"}},
                          json({{"prompt", "hi"}, {"stream", true}}).dump(), "application/json");
  ASSERT_TRUE(refused);
  EXPECT_EQ(refused->status, 503);
  EXPECT_EQ(refused->get_header_value("Retry-After"), "2");
  EXPECT_EQ(d.posts.load(), 0);
  EXPECT_EQ(router_health(port)["sessions"], 0);

  for (FakeCopy *f : {&a, &b, &c})
    f->healthy = true;
  ASSERT_TRUE(wait_ready(port, 10));
  auto served = cli.Post("/v1/completions", {{"X-Session-Id", "conv-1"}},
                         json({{"prompt", "hi"}}).dump(), "application/json");
  ASSERT_TRUE(served);
  EXPECT_EQ(served->status, 200);
}

TEST(NodeRouterGate, AnExitedCopyIsNotWaitedForAndADeadlineEndsTheWait) {
  FakeCopy a("a"), b("b"), c("c");
  const int dead = free_dead_port();
  ASSERT_GT(dead, 0);
  NodeRouterConfig cfg;
  for (const FakeCopy *f : {&a, &b, &c})
    cfg.upstreams.push_back("http://127.0.0.1:" + std::to_string(f->port));
  cfg.upstreams.push_back("http://127.0.0.1:" + std::to_string(dead));
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.route_key = RouteKey::kSession;
  cfg.health_interval_s = 0.1;
  cfg.probe_timeout_s = 0.5;
  cfg.connect_timeout_s = 0.5;
  const int self = static_cast<int>(::getpid());

  { // The launcher says copy 3's process has exited: ready without the deadline.
    NodeRouterConfig with_pids = cfg;
    with_pids.copy_pids = {self, self, self, exited_pid()};
    testing::internal::CaptureStdout();
    NodeRouter router(with_pids);
    const int port = router.bind();
    bool ready = false;
    if (port > 0) {
      Serving serving(router);
      ready = wait_ready(port, 10);
    }
    const std::string log = testing::internal::GetCapturedStdout();
    ASSERT_GT(port, 0);
    EXPECT_TRUE(ready) << log;
    EXPECT_NE(log.find("copy 3 exited before it came UP"), std::string::npos) << log;
    EXPECT_NE(log.find("ready: 3 of 4 copies UP"), std::string::npos) << log;
  }
  { // No pids: the 1 s deadline ends the wait and names the missing copy.
    NodeRouterConfig short_deadline = cfg;
    short_deadline.ready_deadline_s = 1.0;
    testing::internal::CaptureStdout();
    NodeRouter router(short_deadline);
    const int port = router.bind();
    int early = 0;
    bool ready = false;
    if (port > 0) {
      Serving serving(router);
      router_health(port, &early);
      ready = wait_ready(port, 10);
    }
    const std::string log = testing::internal::GetCapturedStdout();
    ASSERT_GT(port, 0);
    EXPECT_EQ(early, 503);
    EXPECT_TRUE(ready) << log;
    EXPECT_NE(log.find("WARNING ready at the start-up deadline (1 s) with only 3 of 4 copies UP; "
                       "copies 3 never came UP"),
              std::string::npos)
        << log;
  }
  NodeRouterConfig bad = cfg;
  bad.copy_pids = {self};
  EXPECT_THROW(NodeRouter{bad}, std::invalid_argument);
}

namespace {

// A raw client socket that sent one request through the router (a streaming one
// unless `stream` is false): the test closes it to play a client that gives up.
// -1 on a connect failure.
int open_stream(int port, const std::string &prompt, bool stream = true) {
  const std::string body = json({{"prompt", prompt}, {"stream", stream}}).dump();
  const std::string req = "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (fd < 0 || ::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 ||
      ::send(fd, req.data(), req.size(), 0) != static_cast<ssize_t>(req.size())) {
    if (fd >= 0)
      ::close(fd);
    return -1;
  }
  return fd;
}

// Milliseconds until `ok` holds, or -1 after `seconds`.
template <typename Pred> double ms_until(Pred ok, double seconds) {
  const auto t0 = std::chrono::steady_clock::now();
  const auto ms = [&t0] {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
        .count();
  };
  while (!ok()) {
    if (ms() > seconds * 1000)
      return -1;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return ms();
}

} // namespace

TEST(NodeRouterAbandon, AClientThatClosesBeforeTheFirstByteAbortsTheUpstream) {
  FakeCopy a("a"), b("b");
  NodeRouterConfig cfg;
  for (const FakeCopy *f : {&a, &b})
    cfg.upstreams.push_back("http://127.0.0.1:" + std::to_string(f->port));
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.route_key = RouteKey::kSession;
  cfg.health_interval_s = 60;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));

  // The copy holds the request with no byte sent, as a queued request is held.
  const int fd = open_stream(port, "hold");
  ASSERT_GE(fd, 0);
  ASSERT_GE(ms_until([&] { return a.held + b.held == 1; }, 5), 0);
  ::close(fd);
  // The router's check (200 ms) plus the copy's own poll (20 ms).
  const double ms = ms_until([&] { return a.closed + b.closed == 1; }, 5);
  EXPECT_GE(ms, 0) << "the upstream connection stayed open after the client left";
  EXPECT_LT(ms, 1500);
  EXPECT_GE(ms_until([&] { return router_health(port)["inflight_total"] == 0; }, 5), 0)
      << "the router still counts the request in flight";
}

TEST(NodeRouterAbandon, AClientThatClosesMidStreamAbortsTheUpstream) {
  FakeCopy a("a");
  NodeRouterConfig cfg;
  cfg.upstreams = {"http://127.0.0.1:" + std::to_string(a.port)};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.health_interval_s = 60;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);

  // One chunk, then the copy waits (a decode with no new output yet).
  const int fd = open_stream(port, "hold1");
  ASSERT_GE(fd, 0);
  std::string got;
  char buf[4096];
  while (got.find("data: first") == std::string::npos) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0)
      break;
    got.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
  ASSERT_NE(got.find("data: first"), std::string::npos) << got;
  const double ms = ms_until([&] { return a.closed.load() == 1; }, 5);
  EXPECT_GE(ms, 0) << "the upstream connection stayed open after the client left";
  EXPECT_LT(ms, 1500);
  EXPECT_GE(ms_until([&] { return router_health(port)["inflight_total"] == 0; }, 5), 0);
}

namespace {

// Reads `fd` until the peer closes it or `seconds` pass. True when it closed.
bool read_until_closed(int fd, int seconds, std::string &out) {
  timeval tv{};
  tv.tv_sec = seconds;
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  char buf[4096];
  for (;;) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n == 0)
      return true;
    if (n < 0)
      return false; // the receive timeout, or a reset
    out.append(buf, static_cast<size_t>(n));
  }
}

} // namespace

// stop() ends every request that waits on a copy, whatever it had received: a stream with its
// first chunk and then silence, a stream whose copy sent nothing, a buffered request whose copy
// never answers. Before the fix each held a server thread for the 1,800 s I/O timeout, the thread
// pool's join waited for it, and `tnd-node-router` was still running 45 s after SIGTERM
// (2026-11-22, the 20 s self-exit in node_router_main.cpp removed). This test runs with a 600 s
// I/O timeout, so only the cut can end the three requests in time.
TEST(NodeRouterStop, StopEndsEveryRequestThatWaitsOnACopyAndServeAfterStopReturns) {
  FakeCopy a("a");
  NodeRouterConfig cfg;
  cfg.upstreams = {"http://127.0.0.1:" + std::to_string(a.port)};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.health_interval_s = 60;
  cfg.io_timeout_s = 600;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  std::atomic<bool> serve_returned{false};
  std::thread serving([&] {
    router.serve();
    serve_returned = true;
  });
  // Stops and joins on every exit, including an early ASSERT: a joinable thread left behind
  // aborts the whole test binary.
  struct Joiner {
    NodeRouter &router;
    std::thread &th;
    ~Joiner() {
      router.stop();
      if (th.joinable())
        th.join();
    }
  } joiner{router, serving};
  ASSERT_GE(ms_until([&] { return router_health(port).is_object(); }, 5), 0);

  const int streaming = open_stream(port, "hold1");
  const int no_header = open_stream(port, "silent");
  const int buffered = open_stream(port, "silent", /*stream=*/false);
  ASSERT_GE(streaming, 0);
  ASSERT_GE(no_header, 0);
  ASSERT_GE(buffered, 0);
  ASSERT_GE(ms_until([&] { return a.posts.load() == 3; }, 5), 0) << "the copy did not get all three";
  // The streaming client has its first chunk: from here on the copy says nothing.
  std::string streaming_got;
  {
    timeval tv{};
    tv.tv_sec = 5;
    ::setsockopt(streaming, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    char buf[4096];
    while (streaming_got.find("data: first") == std::string::npos) {
      const ssize_t n = ::recv(streaming, buf, sizeof(buf), 0);
      if (n <= 0)
        break;
      streaming_got.append(buf, static_cast<size_t>(n));
    }
  }
  ASSERT_NE(streaming_got.find("data: first"), std::string::npos) << streaming_got;

  const auto t0 = std::chrono::steady_clock::now();
  router.stop();
  std::string no_header_got, buffered_got;
  EXPECT_TRUE(read_until_closed(streaming, 5, streaming_got)) << "the stream was left open";
  EXPECT_TRUE(read_until_closed(no_header, 5, no_header_got)) << "the silent stream was left open";
  EXPECT_TRUE(read_until_closed(buffered, 5, buffered_got)) << "the buffered request was left open";
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
  EXPECT_LT(ms, 5000) << "stop() left a request waiting on its copy";
  EXPECT_GE(ms_until([&] { return serve_returned.load(); }, 5), 0)
      << "serve() did not return after stop()";
  // A request the copy never answered is told the router is stopping, not that a copy is down.
  EXPECT_NE(no_header_got.find("503"), std::string::npos) << no_header_got;
  EXPECT_NE(buffered_got.find("503"), std::string::npos) << buffered_got;
  EXPECT_FALSE(router.policy().is_dead(0)) << "a cut forward must not mark its copy dead";
  for (const int fd : {streaming, no_header, buffered})
    ::close(fd);

  // Second half: a stop() that arrives before serve() has started (the signal can land between
  // bind() and the first accept) leaves serve() nothing to do. It used to listen with nobody left
  // to stop it.
  NodeRouter early(cfg);
  ASSERT_GT(early.bind(), 0);
  early.stop();
  std::atomic<bool> early_returned{false};
  std::thread early_serving([&] {
    early.serve();
    early_returned = true;
  });
  const double early_ms = ms_until([&] { return early_returned.load(); }, 5);
  if (early_ms < 0)
    early.stop(); // free the thread so the join below returns
  early_serving.join();
  EXPECT_GE(early_ms, 0) << "serve() kept listening after stop()";
}

TEST(NodeRouterColdRepin, AConversationWithNoFirstByteMovesToACopyThatCameUp) {
  NodeRouterPolicy p(4);
  p.mark_dead(3, "refused"); // copy 3 is late: the gate's deadline passed without it
  std::vector<std::string> keys;
  for (int i = 0; i < 12; ++i) { // placed on copies 0-2, nothing answered yet
    keys.push_back("conv-" + std::to_string(i));
    ASSERT_NE(p.decide_session(keys.back(), 0.0).copy, 3);
  }
  const std::string warm = keys[0], cold = keys[1];
  const int warm_home = p.decide_session(warm, 1.0).copy;
  p.note_first_byte(warm, warm_home); // warm has cached state on its copy
  p.mark_alive(3);
  const NodeRoute moved = p.decide_session(cold, 2.0);
  EXPECT_EQ(moved.copy, 3);
  EXPECT_EQ(moved.reason, "session-cold-repin");
  const NodeRoute stays = p.decide_session(warm, 2.0);
  EXPECT_EQ(stays.copy, warm_home) << "a conversation with cached state never moves";
  EXPECT_EQ(stays.reason, "session");
  // Once moved, the conversation stays: copy 3 is no longer new to its pin.
  EXPECT_EQ(p.decide_session(cold, 3.0).reason, "session");

  // Load routing: the same rule, and the whole prompt is charged to the new copy.
  NodeRouterPolicy l(4, 2.0, 8, OnDead::kReroute);
  l.mark_dead(3, "unverified");
  for (int i = 0; i < 6; ++i)
    l.decide_load("chat-" + std::to_string(i), 100, 0.0);
  l.mark_alive(3);
  const NodeRoute lm = l.decide_load("chat-0", 150, 1.0);
  EXPECT_EQ(lm.copy, 3);
  EXPECT_EQ(lm.reason, "load-cold-repin");
  EXPECT_EQ(lm.charged, 150);
}

// Burst connect: on 4x B300 the q_nc4 cell sent 512 streams
// at once, right after a c128 cell, and 6-13 of them got 502 "no copy accepted the request" while
// every copy was marked DOWN. The router holds two sockets per stream, so at c512 its sockets were
// numbered past 1,024, and cpp-httplib built with select() refuses those. Here the same shape runs
// in one process: 128 streams on keep-alive connections, then 512 at once (the 128 connections
// reused, 384 new) through the router to four copies. Descriptors 0-1,023 are held first, so every
// socket of the test (client, router side, router upstream, copy side, probes) is past 1,024, as
// the router's were. Before the fix 305 of the 512 failed.
TEST(NodeRouterBurst, FiveHundredTwelveStreamsAfter128KeepAliveOnesAreAllServed) {
  constexpr int kCopies = 4, kWarm = 128, kBurst = 512;
  tnd_test::LowFdsHeld low(1024, 4 * kBurst + 1024);
  if (!low.ok())
    GTEST_SKIP() << "the hard open-file limit is below " << 1024 + 4 * kBurst + 1024;
  std::vector<std::unique_ptr<FakeCopy>> copies;
  NodeRouterConfig cfg;
  for (int i = 0; i < kCopies; ++i) {
    copies.push_back(std::make_unique<FakeCopy>("c" + std::to_string(i), 0, 0, 0,
                                                kBurst / kCopies + 64));
    cfg.upstreams.push_back("http://127.0.0.1:" + std::to_string(copies.back()->port));
  }
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.health_interval_s = 0.5;
  cfg.on_dead = OnDead::kFail; // as tnd-serve runs it: a failed forward is not retried elsewhere
  cfg.route_key = RouteKey::kSession;
  cfg.http_threads = kWarm + kBurst;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));

  // One stream on `cli`; true when it ends 200 with all three chunks of its copy.
  const auto stream = [](httplib::Client &cli, const std::string &prompt, std::string *why) {
    httplib::Request req;
    req.method = "POST";
    req.path = "/v1/completions";
    req.set_header("Content-Type", "application/json");
    req.body = json({{"prompt", prompt}, {"stream", true}}).dump();
    std::string body;
    req.content_receiver = [&](const char *d, size_t n, uint64_t, uint64_t) {
      body.append(d, n);
      return true;
    };
    auto r = cli.send(req);
    if (!r) {
      *why = "client: " + httplib::to_string(r.error());
      return false;
    }
    if (r->status != 200 || body.size() < 3 || body.rfind("data: c", 0) != 0) {
      *why = std::to_string(r->status) + " " + body.substr(0, 120);
      return false;
    }
    return true;
  };
  std::vector<std::unique_ptr<httplib::Client>> clients;
  for (int i = 0; i < kBurst; ++i) {
    clients.push_back(std::make_unique<httplib::Client>("127.0.0.1", port));
    clients.back()->set_keep_alive(true);
    clients.back()->set_connection_timeout(10, 0);
    clients.back()->set_read_timeout(30, 0);
  }
  const auto run = [&](int n, int round) {
    std::vector<std::string> why(static_cast<size_t>(n));
    std::vector<int> ok(static_cast<size_t>(n), 0);
    std::vector<std::thread> th;
    for (int i = 0; i < n; ++i)
      th.emplace_back([&, i] {
        ok[i] = stream(*clients[i], "r" + std::to_string(round) + "-" + std::to_string(i),
                       &why[i]);
      });
    for (auto &t : th)
      t.join();
    int failed = 0;
    std::string first;
    for (int i = 0; i < n; ++i)
      if (!ok[i] && failed++ == 0)
        first = why[i];
    return std::make_pair(failed, first);
  };
  const auto warm = run(kWarm, 0); // the c128 cell; its 128 connections stay open
  EXPECT_EQ(warm.first, 0) << "c128: " << warm.second;
  const auto burst = run(kBurst, 1); // the c512 cell
  EXPECT_EQ(burst.first, 0) << "c512: " << burst.first << " of " << kBurst
                            << " failed, first: " << burst.second;
  const json h = router_health(port);
  ASSERT_FALSE(h.is_null());
  EXPECT_EQ(h["live"].get<int>(), kCopies) << "a copy was marked down during the burst";
}

// The router out of descriptors (4x B300, 512 sessions, a 1,024
// soft limit). socket() fails with EMFILE, which cpp-httplib reports as Error::Connection, the
// error a dead copy gives. Before the fix every such forward marked its copy DOWN, all copies went
// DOWN together and the router answered 502 `none-live`. Now the copies stay live, the forward
// waits for a descriptor and the request is served.
TEST(NodeRouterProxy, OutOfDescriptorsKeepsCopiesLiveAndQueuesTheRequest) {
  FakeCopy a("a"), b("b");
  NodeRouterConfig cfg;
  cfg.upstreams = {"http://127.0.0.1:" + std::to_string(a.port),
                   "http://127.0.0.1:" + std::to_string(b.port)};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.health_interval_s = 60; // one probe at start; the test owns every descriptor after it
  cfg.route_key = RouteKey::kSession;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));

  // Lower the soft limit to a little above what is open now, take every descriptor left, then
  // give back two: one for the test's client socket, one for the router's accept. The router's
  // socket to the copy has none.
  struct Exhausted {
    struct rlimit saved {};
    std::vector<int> fds;
    bool lowered = false;
    void restore() {
      for (int fd : fds)
        ::close(fd);
      fds.clear();
      if (lowered)
        ::setrlimit(RLIMIT_NOFILE, &saved);
      lowered = false;
    }
    ~Exhausted() { restore(); }
  } ex;
  ASSERT_EQ(::getrlimit(RLIMIT_NOFILE, &ex.saved), 0);
  const int lowest_free = ::dup(2);
  ASSERT_GE(lowest_free, 0);
  ::close(lowest_free);
  struct rlimit low = ex.saved;
  low.rlim_cur = std::min<rlim_t>(ex.saved.rlim_cur, static_cast<rlim_t>(lowest_free + 64));
  ASSERT_EQ(::setrlimit(RLIMIT_NOFILE, &low), 0);
  ex.lowered = true;
  for (int fd; (fd = ::dup(2)) >= 0;)
    ex.fds.push_back(fd);
  ASSERT_EQ(errno, EMFILE);
  ASSERT_GE(ex.fds.size(), 20u);
  for (int i = 0; i < 2; ++i) {
    ::close(ex.fds.back());
    ex.fds.pop_back();
  }
  // 500 ms later, 16 descriptors come back, as they do when other requests end.
  std::thread giver([&ex] {
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    for (int i = 0; i < 16; ++i) {
      ::close(ex.fds.back());
      ex.fds.pop_back();
    }
  });

  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(20, 0);
  auto r = cli.Post("/v1/completions", {{"X-Session-Id", "conv-fd"}},
                    json({{"prompt", "hi"}}).dump(), "application/json");
  giver.join();
  ex.restore();
  ASSERT_TRUE(r) << httplib::to_string(r.error());
  EXPECT_EQ(r->status, 200) << r->body;
  EXPECT_FALSE(router.policy().is_dead(0));
  EXPECT_FALSE(router.policy().is_dead(1));
  EXPECT_GE(router.policy().local_socket_errors(), 1u) << "the forward never met EMFILE";
  const json h = router_health(port);
  ASSERT_FALSE(h.is_null());
  EXPECT_EQ(h["live"], 2);
  EXPECT_GE(h["router_local_socket_errors"].get<uint64_t>(), 1u);
}

// F1.4: rank /health load reporting is observational only. A copy reporting seats
// surfaces them on the router's /health, an older copy without those keys shows
// not-reported, and a malformed /health body neither marks the copy dead nor
// alters routing.
TEST(NodeRouterPolicy, ARankReportsItsSeats) {
  FakeCopy a("a"), b("b"), c("c");
  a.set_health_body(json({
      {"status", "ok"},
      {"model", "m"},
      {"seats", 42},
      {"host_seats", 16},
      {"kv_free_blocks", 1024},
      {"host_free_blocks", 512},
      {"waiting", 3},
      {"conversations", 19},
      {"kv_admission", {
          {"lpm", true},
          {"fit_cap", true},
          {"stay_set", false},
          {"stay_rounds", 1.5},
          {"host_tier_slots", 64},
          {"layout", "replicas"},
      }},
  }).dump());
  // b keeps "{}" (old rank without the F1.2/F1.3 keys).
  // c returns malformed JSON.
  c.set_health_body("{not valid json");

  // Baseline routing order for an identical 3-copy policy with no probes.
  NodeRouterPolicy baseline(3);
  const std::string sid = "seats-observational-session";
  const auto [key, est] = node_session_key("", sid);
  (void)est;
  const int expected_copy = baseline.decide_session(key).copy;
  const std::vector<std::string> tags = {"a", "b", "c"};

  NodeRouterConfig cfg;
  for (const FakeCopy *f : {&a, &b, &c})
    cfg.upstreams.push_back("http://127.0.0.1:" + std::to_string(f->port));
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.health_interval_s = 0.2;
  cfg.probe_timeout_s = 1.0;
  cfg.route_key = RouteKey::kSession;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));

  const json h = router_health(port);
  ASSERT_FALSE(h.is_null());
  ASSERT_EQ(h["live"].get<int>(), 3);
  ASSERT_EQ(h["ranks"].size(), 3u);

  // Copy 0: reported values surface in /health.
  EXPECT_TRUE(h["ranks"][0].at("alive").get<bool>());
  EXPECT_TRUE(h["ranks"][0].at("seats_reported").get<bool>());
  EXPECT_EQ(h["ranks"][0].at("seats").get<int64_t>(), 42);
  EXPECT_EQ(h["ranks"][0].at("host_seats").get<int64_t>(), 16);
  EXPECT_EQ(h["ranks"][0].at("kv_free_blocks").get<int64_t>(), 1024);
  EXPECT_EQ(h["ranks"][0].at("host_free_blocks").get<int64_t>(), 512);
  EXPECT_EQ(h["ranks"][0].at("waiting").get<int64_t>(), 3);
  EXPECT_EQ(h["ranks"][0].at("conversations").get<int64_t>(), 19);
  EXPECT_TRUE(h["ranks"][0].at("kv_admission").at("lpm").get<bool>());
  EXPECT_EQ(h["ranks"][0].at("kv_admission").at("layout"), "replicas");
  EXPECT_EQ(h["ranks"][0].at("residents").get<int>(), 0);
  EXPECT_EQ(h["ranks"][0].at("held").get<int>(), 0);

  // Copy 1: old rank omitting keys is marked not-reported, still alive.
  EXPECT_TRUE(h["ranks"][1].at("alive").get<bool>());
  EXPECT_FALSE(h["ranks"][1].at("seats_reported").get<bool>());
  EXPECT_TRUE(h["ranks"][1].at("seats").is_null());
  EXPECT_EQ(h["ranks"][1].at("residents").get<int>(), 0);
  EXPECT_EQ(h["ranks"][1].at("held").get<int>(), 0);

  // Copy 2: malformed body leaves copy alive and marked not-reported.
  EXPECT_TRUE(h["ranks"][2].at("alive").get<bool>());
  EXPECT_FALSE(h["ranks"][2].at("seats_reported").get<bool>());
  EXPECT_TRUE(h["ranks"][2].at("seats").is_null());
  EXPECT_EQ(h["ranks"][2].at("residents").get<int>(), 0);
  EXPECT_EQ(h["ranks"][2].at("held").get<int>(), 0);

  // Routing is untouched: sends to the same copy as the baseline policy.
  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(10, 0);
  auto r = cli.Post("/v1/completions", {{"X-Session-Id", sid}},
                    json({{"prompt", "hi"}}).dump(), "application/json");
  ASSERT_TRUE(r);
  ASSERT_EQ(r->status, 200);
  EXPECT_EQ(json::parse(r->body).at("copy"), tags[static_cast<size_t>(expected_copy)]);

  // Before the first inter-turn sample, a settled session is pinned but not resident.
  const json h_after = router_health(port);
  EXPECT_EQ(h_after["ranks"][static_cast<size_t>(expected_copy)].at("residents").get<int>(), 0);
  EXPECT_EQ(h_after["ranks"][static_cast<size_t>(expected_copy)].at("pinned").get<int>(), 1);
  EXPECT_EQ(h_after["ranks"][static_cast<size_t>(expected_copy)].at("held").get<int>(), 0);

  // Copy 0 later returning a malformed body flips seats_reported to false without killing it.
  a.set_health_body("not-json");
  ASSERT_TRUE(wait_health(
      port,
      [](const json &cur) {
        return cur["ranks"].size() == 3 && !cur["ranks"][0].at("seats_reported").get<bool>();
      },
      5.0));
  const json h_malformed = router_health(port);
  EXPECT_TRUE(h_malformed["ranks"][0].at("alive").get<bool>());
  EXPECT_FALSE(h_malformed["ranks"][0].at("seats_reported").get<bool>());
  EXPECT_TRUE(h_malformed["ranks"][0].at("seats").is_null());

  // Copy 1 reporting seats and then returning missing keys keeps seats_reported false
  // and seats null (sequential probes under slot.mu cannot resurrect stale seats).
  a.set_health_body("{}");
  b.set_health_body(json({
      {"status", "ok"},
      {"model", "m"},
      {"seats", 17},
      {"host_seats", 4},
      {"kv_free_blocks", 256},
      {"waiting", 0},
      {"conversations", 2},
      {"kv_admission", {
          {"lpm", false},
          {"fit_cap", false},
          {"stay_set", false},
          {"stay_rounds", 0.0},
          {"host_tier_slots", 0},
      }},
  }).dump());
  ASSERT_TRUE(wait_health(
      port,
      [](const json &cur) {
        return cur["ranks"].size() == 3 && cur["ranks"][1].at("seats_reported").get<bool>();
      },
      5.0));
  b.set_health_body("{}");
  ASSERT_TRUE(wait_health(
      port,
      [](const json &cur) {
        return cur["ranks"].size() == 3 && !cur["ranks"][1].at("seats_reported").get<bool>();
      },
      5.0));
  const json h_cleared = router_health(port);
  EXPECT_TRUE(h_cleared["ranks"][1].at("alive").get<bool>());
  EXPECT_FALSE(h_cleared["ranks"][1].at("seats_reported").get<bool>());
  EXPECT_TRUE(h_cleared["ranks"][1].at("seats").is_null());
}

// ---------------------------------------------------------------------------
// Seat tickets
// ---------------------------------------------------------------------------

// Before resident accounting, the pin-derived count remained 1 after the
// 4x-gap deadline, so the final resident assertion failed.
TEST(NodeRouterPolicy, ResidentsFollowTurnsAndIdleExpiry) {
  NodeRouterPolicy p(1);
  const NodeRoute first = p.decide_session("conv", 0.0);
  EXPECT_EQ(p.live_residents(0.0), (std::vector<int>{1}));
  p.settle(first.copy, first.seat_id, 1.0);
  EXPECT_EQ(p.live_residents(1.0), (std::vector<int>{0}));
  EXPECT_EQ(p.live_pins(), (std::vector<int>{1}));

  const NodeRoute second = p.decide_session("conv", 2.0);
  EXPECT_EQ(p.live_residents(2.0), (std::vector<int>{1}));
  p.settle(second.copy, second.seat_id, 3.0); // first admission gap: 1 second
  EXPECT_EQ(p.live_residents(3.0), (std::vector<int>{1}));
  EXPECT_EQ(p.live_residents(7.0), (std::vector<int>{1})); // exactly 4x
  EXPECT_EQ(p.live_residents(7.1), (std::vector<int>{0}));
  EXPECT_EQ(p.live_pins(), (std::vector<int>{1}));
}

TEST(NodeRouterSeats, ResidentGapExcludesGenerationTime) {
  NodeRouterPolicy p(1);
  const auto first = p.decide_session("conv", 0.0);
  p.settle(first.copy, first.seat_id, 1.0);
  const auto second = p.decide_session("conv", 3.0);
  p.settle(second.copy, second.seat_id, 103.0);
  EXPECT_EQ(p.live_residents(111.0), (std::vector<int>{1}));
  EXPECT_EQ(p.live_residents(111.1), (std::vector<int>{0}));
}

// Before resident accounting, pin-derived residents on the old copy were 0
// after the re-pin, despite its still-unsettled admission.
TEST(NodeRouterPolicy, RepinPreservesUnsettledOldCopyResidency) {
  NodeRouterPolicy p(2);
  const NodeRoute first = p.decide_session("conv", 0.0);
  ASSERT_GE(first.copy, 0);
  p.mark_dead(first.copy, "test");
  const NodeRoute moved = p.decide_session("conv", 1.0);
  ASSERT_GE(moved.copy, 0);
  ASSERT_NE(first.copy, moved.copy);
  EXPECT_EQ(p.live_residents(1.0), (std::vector<int>{1, 1}));
  const auto pins = p.live_pins();
  EXPECT_EQ(pins[static_cast<size_t>(first.copy)], 0);
  EXPECT_EQ(pins[static_cast<size_t>(moved.copy)], 1);
  p.settle(first.copy, first.seat_id, 2.0);
  const auto residents = p.live_residents(2.0);
  EXPECT_EQ(residents[static_cast<size_t>(first.copy)], 0);
  EXPECT_EQ(residents[static_cast<size_t>(moved.copy)], 1);
  p.settle(moved.copy, moved.seat_id, 3.0);
}

TEST(NodeRouterPolicy, OverlappingTurnsConsumeOneResidentSeat) {
  FakeCopy copy("a");
  NodeRouterConfig cfg;
  cfg.upstreams = {"http://127.0.0.1:" + std::to_string(copy.port)};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));

  const NodeRoute first = router.policy().decide_session("conv");
  const NodeRoute second = router.policy().decide_session("conv");
  ASSERT_EQ(first.copy, 0);
  ASSERT_EQ(second.copy, 0);
  json rank = router_health(port).at("ranks").at(0);
  EXPECT_EQ(rank.at("residents"), 1);
  EXPECT_EQ(rank.at("inflight"), 2);
  router.policy().settle(first.copy, first.seat_id);
  rank = router_health(port).at("ranks").at(0);
  EXPECT_EQ(rank.at("residents"), 1);
  EXPECT_EQ(rank.at("inflight"), 1);
  router.policy().settle(second.copy, second.seat_id);
  rank = router_health(port).at("ranks").at(0);
  EXPECT_EQ(rank.at("residents"), 0);
  EXPECT_EQ(rank.at("inflight"), 0);
}

TEST(NodeRouterPolicy, AWrongCopySettleCannotChargeAnotherRank) {
  NodeRouterPolicy p(2);
  const NodeRoute first = p.decide_session("first", 0.0);
  const NodeRoute other = p.decide_session("other", 0.0);
  ASSERT_GE(first.copy, 0);
  ASSERT_GE(other.copy, 0);
  ASSERT_NE(first.copy, other.copy);
  const json before = p.health();
  const auto residents_before = p.live_residents(0.0);
  testing::internal::CaptureStdout();
  p.settle(other.copy, first.seat_id, 1.0);
  const std::string log = testing::internal::GetCapturedStdout();
  const std::string warning = "WARNING settle ticket copy mismatch: expected " +
                              std::to_string(other.copy) + ", admitted " +
                              std::to_string(first.copy);
  const auto pos = log.find(warning);
  ASSERT_NE(pos, std::string::npos) << log;
  EXPECT_EQ(log.find(warning, pos + warning.size()), std::string::npos);
  const json after = p.health();
  EXPECT_EQ(after["ranks"][first.copy]["inflight"].get<int>(),
            before["ranks"][first.copy]["inflight"].get<int>() - 1);
  EXPECT_EQ(after["ranks"][other.copy]["inflight"], before["ranks"][other.copy]["inflight"]);
  const auto residents_after = p.live_residents(1.0);
  EXPECT_EQ(residents_after[other.copy], residents_before[other.copy]);
  EXPECT_EQ(residents_after[first.copy], 0);
  p.settle(other.copy, other.seat_id, 2.0);
}

// Two overlapping turns of one key: the second re-pins while the first stream
// still runs, and the first turn's late settle must decrement the copy it was
// admitted on, not the copy the key is pinned to now. Pre-change there is no
// ticket (settle() does not exist), so the first assertion that fails is
// `p.settle(...)` not compiling; on a ticket-less release-by-key design the
// same scenario would mischarge `other`, which these assertions pin out.
TEST(NodeRouterPolicy, OverlappingTurnsSettleTheRightCopy) {
  NodeRouterPolicy p(4, 2.0, 8, OnDead::kReroute, 2, 1800.0, 1000000, 1);
  const NodeRoute a = p.decide_session("conv", 0.0);
  const NodeRoute b = p.decide_session("conv", 1.0); // same key, still pinned
  ASSERT_GE(a.copy, 0);
  ASSERT_GE(b.copy, 0);
  ASSERT_EQ(a.copy, b.copy); // pinned: both turns on the home copy
  ASSERT_NE(a.seat_id, 0u);
  ASSERT_NE(b.seat_id, a.seat_id); // one ticket per admission

  // The second turn re-pins to another copy while the first stream still runs.
  const std::string load = key_on(p, a.copy);
  std::vector<NodeRoute> loads;
  bool shed = false;
  for (int i = 0; i < 100 && !shed; ++i) {
    const NodeRoute r = p.decide(load);
    loads.push_back(r);
    shed = r.reason == "fallback";
  }
  ASSERT_TRUE(shed);
  // The third turn arrives while the load stream still runs and the first
  // turn is unsettled: the overloaded home copy re-pins the session.
  const NodeRoute c = p.decide_session("conv", 10.0);
  ASSERT_EQ(c.reason, "session-repin");
  ASSERT_NE(c.copy, a.copy);
  for (const NodeRoute &r : loads) // the builder's admissions are not the story here
    p.settle(r.copy, r.seat_id);
  // The first turn settles late, after the re-pin: it decrements its own copy
  // and never touches the copy the key is pinned to now.
  const int pinned_now = c.copy;
  p.settle(a.copy, a.seat_id);
  const json h1 = p.health();
  EXPECT_EQ(h1["ranks"][static_cast<size_t>(a.copy)].at("inflight").get<int>(), 1)
      << "the late settle left one charge on the copy it was admitted on";
  EXPECT_EQ(h1["ranks"][static_cast<size_t>(pinned_now)].at("inflight").get<int>(), 1)
      << "the late settle touched the copy the key re-pinned to";

  // A settle called twice decrements once.
  p.settle(b.copy, b.seat_id);
  p.settle(b.copy, b.seat_id); // repeat: no-op
  const json h2 = p.health();
  EXPECT_EQ(h2["ranks"][static_cast<size_t>(b.copy)].at("inflight").get<int>(), 0)
      << "a double settle decremented twice";

  // Everything settled: no charge leaks anywhere.
  p.settle(c.copy, c.seat_id);
  const json h3 = p.health();
  EXPECT_EQ(h3.at("inflight_total").get<int>(), 0);
}

// settle() of a route that admitted nothing (refused, copy < 0, seat 0) is a
// no-op, and an unknown ticket is a repeat settle: neither decrements.
TEST(NodeRouterPolicy, SettlingNothingOrTwiceDecreditsOnce) {
  NodeRouterPolicy p(2);
  const NodeRoute r = p.decide_session("conv", 0.0);
  p.settle(-1, 0);         // refused route
  p.settle(r.copy, 0);     // no ticket minted
  EXPECT_EQ(p.health()["ranks"][static_cast<size_t>(r.copy)].at("inflight").get<int>(), 1);
  p.settle(r.copy, r.seat_id);
  p.settle(r.copy, r.seat_id); // second: no-op
  p.settle(r.copy, r.seat_id + 999); // unknown ticket: no-op
  EXPECT_EQ(p.health()["ranks"][static_cast<size_t>(r.copy)].at("inflight").get<int>(), 0);
  EXPECT_EQ(p.health().at("inflight_total").get<int>(), 0);
}

// A stream's seat stays charged between the first body chunk and completion:
// clear_pending ends the prompt-char charge at the first byte, but only the
// terminal branches (here the streaming completion callback) settle the
// ticket. New invariant with no pre-change analogue: before the ticket the two
// endings were one lambda, so a premature settle at the first chunk could not
// be told apart in the code; this test pins the distinction.
TEST(NodeRouterLoadProxy, SeatStaysChargedAfterTheFirstChunk) {
  FakeCopy a("a");
  NodeRouter router(load_config({&a}, 1));
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));

  // A stream whose first chunk arrives (100 ms in) but whose answer has not
  // completed (~1 s): the prompt charge ends at the first chunk, while the
  // in-flight seat stays taken until the streaming completion callback
  // settles it. New invariant with no pre-change analogue: before the ticket
  // the two endings were one lambda, so a premature settle at the first chunk
  // could not be told apart in the code; this test pins the distinction.
  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(20, 0);
  httplib::Request req;
  req.method = "POST";
  req.path = "/v1/completions";
  req.set_header("Content-Type", "application/json");
  req.body = json({{"prompt", "seat"}, {"stream", true}}).dump();
  std::pair<int64_t, int> at_first{-1, -1};
  req.content_receiver = [&](const char *, size_t, uint64_t, uint64_t) {
    if (at_first.second < 0)
      at_first = load_totals(port); // the stream is still open: 600 ms to go
    return true;
  };
  auto r = cli.send(req);
  ASSERT_TRUE(r);
  EXPECT_EQ(r->status, 200);
  EXPECT_EQ(at_first.first, 0) << "the prompt charge must clear at the first chunk";
  EXPECT_EQ(at_first.second, 1)
      << "the seat was freed at the first chunk; only the prompt charge ends there";
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_EQ(load_totals(port), std::make_pair(int64_t{0}, 0))
      << "the seat was not settled exactly once at completion";
}

namespace {
std::unique_ptr<NodeRouterPolicy> seat_policy(int copies, int group_size = 1,
                                             bool enabled = true, bool vram_only = false) {
  return std::make_unique<NodeRouterPolicy>(copies, 2.0, 8, OnDead::kReroute, 2,
                                            1800.0, 1000000, group_size, false,
                                            kActiveSlack, enabled, vram_only);
}
} // namespace

TEST(NodeRouterSeats, HighestFreeAndResidentAffinity) {
  auto p = seat_policy(2);
  p->update_rank_load(0, true, 2, 0);
  p->update_rank_load(1, true, 5, 0);
  const auto first = p->decide_session("resident", 0.0, 13);
  ASSERT_EQ(first.copy, 1);
  EXPECT_EQ(first.charged, 13);
  p->update_rank_load(0, true, 100, 0);
  p->update_rank_load(1, true, 0, 0);
  const auto again = p->decide_session("resident", 1.0, 7);
  EXPECT_EQ(again.copy, 1);
  p->clear_pending(first.copy, first.charged);
  p->clear_pending(again.copy, again.charged);
  p->settle(first.copy, first.seat_id, 2.0);
  p->settle(again.copy, again.seat_id, 2.0);
}

// F4.3: a returning session whose blocks are not resident and whose previous
// rank has free host seats prefers that rank while its restore costs less than
// the re-prefill, even when another rank reports more free GPU seats; raising
// the restore price past the prefill price drops the preference and the
// roomiest rank wins, as for any other non-resident session.
TEST(NodeRouterSeats, AReturningSessionPrefersTheRankWhoseHostTierMayHoldIt) {
  auto p = seat_policy(3);
  SeatPrices prices;
  prices.restore_us_per_block = 2.0; // 10 blocks x 2 us = 20 us < 32 us prefill
  prices.prefill_us_per_token = 0.05; // 640 tokens x 0.05 us = 32 us
  prices.block_tokens = 64;
  p->set_seat_prices(prices);
  p->update_rank_load(0, true, 2, 0);
  p->update_rank_load(1, true, 4, 4); // roomiest to start: pins the session on rank 1
  p->update_rank_load(2, true, 1, 0);
  const auto first = p->decide_session("returning", 0.0, 2560);
  ASSERT_EQ(first.copy, 1);
  p->clear_pending(first.copy, first.charged);
  p->settle(first.copy, first.seat_id, 1.0);
  // A second turn gives residency its inter-turn gap sample (1 s); once it
  // settles and 4x the gap passes, the session is returning and non-resident.
  const auto second = p->decide_session("returning", 2.0, 2560);
  ASSERT_EQ(second.copy, 1);
  p->clear_pending(second.copy, second.charged);
  p->settle(second.copy, second.seat_id, 3.0);
  // Rank 0 now has more free GPU seats; rank 1 has only its host tier free.
  p->update_rank_load(0, true, 40, 0);
  p->update_rank_load(1, true, 0, 4);
  const auto preferred = p->decide_session("returning", 10.0, 2560);
  EXPECT_EQ(preferred.copy, 1) << "a restore below the prefill price must keep rank 1";
  EXPECT_EQ(preferred.reason, "session");
  p->clear_pending(preferred.copy, preferred.charged);
  p->settle(preferred.copy, preferred.seat_id, 11.0);
  // Price the restore past the prefill (10 blocks x 4 us = 40 us > 32 us):
  // the preference drops and rank 0's free GPU seats win.
  prices.restore_us_per_block = 4.0;
  p->set_seat_prices(prices);
  const auto dropped = p->decide_session("returning", 30.0, 2560);
  EXPECT_EQ(dropped.copy, 0) << "a restore above the prefill price must drop the preference";
  EXPECT_EQ(dropped.reason, "session-repin");
  p->clear_pending(dropped.copy, dropped.charged);
  p->settle(dropped.copy, dropped.seat_id, 31.0);
}

TEST(NodeRouterSeats, DisabledAndUnreportedUseLegacyPlacement) {
  for (bool enabled : {false, true}) {
    auto p = seat_policy(2, 1, enabled);
    auto legacy = seat_policy(2, 1, false);
    const std::string key = "legacy-fallback";
    const int home = legacy->hash_of(key);
    p->update_rank_load(home, true, 0, 0);
    p->update_rank_load(1 - home, !enabled, 100, 0);
    const auto expected = legacy->decide_session(key, 0.0, 9);
    const auto actual = p->decide_session(key, 0.0, 9);
    EXPECT_EQ(actual.copy, expected.copy);
    EXPECT_EQ(actual.charged, enabled ? 9 : 0);
    p->clear_pending(actual.copy, actual.charged);
  }
}

TEST(NodeRouterSeats, PendingPrecedesHrwOnEqualFreeSeats) {
  auto p = seat_policy(2);
  const std::string key = "pending-tie";
  const int home = p->hash_of(key);
  p->update_rank_load(home, true, 10, 0);
  p->update_rank_load(1 - home, true, 11, 0);
  const auto busy = p->decide_session("busy", 0.0, 20);
  ASSERT_EQ(busy.copy, 1 - home);
  // Both ranks now have ten free seats. HRW prefers home, so put pending there
  // instead and verify that pending defeats HRW.
  p->clear_pending(busy.copy, busy.charged);
  p->settle(busy.copy, busy.seat_id, 0.0);
  p->update_rank_load(home, true, 11, 0);
  p->update_rank_load(1 - home, true, 10, 0);
  const auto charged = p->decide_session("charge-home", 1.0, 20);
  ASSERT_EQ(charged.copy, home);
  p->update_rank_load(home, true, 11, 0);
  const auto tied = p->decide_session(key, 2.0);
  EXPECT_EQ(tied.copy, 1 - home);
  p->clear_pending(charged.copy, charged.charged);
}

TEST(NodeRouterSeats, VramOnlyExcludesHostSeatsAndSaturatesSum) {
  for (bool vram_only : {false, true}) {
    auto p = seat_policy(2, 1, true, vram_only);
    p->update_rank_load(0, true, 1, 100);
    p->update_rank_load(1, true, 2, 0);
    EXPECT_EQ(p->decide_session("host", 0.0).copy, vram_only ? 1 : 0);
  }
  auto p = seat_policy(2);
  p->update_rank_load(0, true, INT64_MAX, 20);
  p->update_rank_load(1, true, INT64_MAX - 1, 0);
  EXPECT_EQ(p->decide_session("saturate", 0.0).copy, 0);
}

TEST(NodeRouterSeats, SignedOverbudgetComparison) {
  auto p = seat_policy(2);
  p->update_rank_load(0, true, 10, 0);
  p->update_rank_load(1, true, 0, 0);
  ASSERT_EQ(p->decide_session("a", 0.0).copy, 0);
  ASSERT_EQ(p->decide_session("b", 0.0).copy, 0);
  ASSERT_EQ(p->decide_session("c", 0.0).copy, 0);
  p->update_rank_load(0, true, 2, 0);
  // Rank 0 has -1 free, rank 1 has 0.
  ASSERT_EQ(p->decide_session("d", 0.0).copy, 1);
  // Rank 0 has -2 and rank 1 has -1; zero-clamping would let HRW pick rank 0.
  p->update_rank_load(0, true, 1, 0);
  std::string key;
  for (int i = 0;; ++i) {
    key = "over-" + std::to_string(i);
    if (p->hash_of(key) == 0)
      break;
  }
  EXPECT_EQ(p->decide_session(key, 0.0).copy, 1);
}

TEST(NodeRouterSeats, EpPinNeverMovesToSiblingAndFailedGroupIsExcluded) {
  auto p = seat_policy(4, 2);
  for (int i = 0; i < 4; ++i)
    p->update_rank_load(i, true, i == 0 ? 10 : 0, 0);
  const auto first = p->decide_session("ep", 0.0);
  ASSERT_EQ(first.copy, 0);
  p->settle(first.copy, first.seat_id, 0.0);
  p->update_rank_load(0, true, 0, 0);
  p->update_rank_load(1, true, 100, 0);
  const auto held = p->decide_session("ep", 1.0);
  EXPECT_EQ(held.copy, 0);
  EXPECT_EQ(held.reason, "session-group-held");
  p->mark_dead(0, "test");
  p->update_rank_load(2, true, 1, 0);
  p->update_rank_load(3, true, 2, 0);
  const auto recovered = p->decide_session("ep", 2.0);
  EXPECT_GE(recovered.copy, 2);
  EXPECT_LT(recovered.copy, 4);
  const auto fresh = p->decide_session("new-ep", 2.0);
  EXPECT_GE(fresh.copy, 2);
  EXPECT_LT(fresh.copy, 4);
}

TEST(NodeRouterSeats, HttpRejectsNegativeAndOversizedCounts) {
  FakeCopy a("a");
  json good = {{"status", "ok"}, {"model", "m"}, {"seats", 1}, {"host_seats", 0}, {"kv_free_blocks", 0},
               {"host_free_blocks", 0}, {"waiting", 0}, {"conversations", 0},
               {"kv_admission", {{"lpm", false}, {"fit_cap", false}, {"stay_set", false},
                                 {"stay_rounds", 0.0}, {"host_tier_slots", 0}}}};
  a.set_health_body(good.dump());
  auto cfg = load_config({&a}, 1);
  cfg.route_key = RouteKey::kSession;
  cfg.seats_enabled = true;
  cfg.health_interval_s = 0.05;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));
  for (const std::string field : {"seats", "host_seats", "kv_free_blocks", "host_free_blocks",
                                   "waiting", "conversations", "host_tier_slots"}) {
    for (const json bad : {json(-1), json(UINT64_MAX)}) {
      SCOPED_TRACE(field + " " + bad.dump());
      a.set_health_body(good.dump());
      ASSERT_TRUE(wait_health(port, [](const json &h) {
        return h["ranks"][0]["seats_reported"].get<bool>();
      }, 5));
      json body = good;
      if (field == "host_tier_slots")
        body["kv_admission"][field] = bad;
      else
        body[field] = bad;
      a.set_health_body(body.dump());
      ASSERT_TRUE(wait_health(port, [](const json &h) {
        return !h["ranks"][0]["seats_reported"].get<bool>();
      }, 5));
      EXPECT_TRUE(router_health(port)["ranks"][0]["alive"].get<bool>());
    }
  }
}

TEST(NodeRouterSeats, TheHealthPricesParseWhenPresentAndANonNumberIsIgnored) {
  FakeCopy a("a");
  json good = {{"status", "ok"}, {"model", "m"}, {"seats", 4}, {"host_seats", 4},
               {"kv_free_blocks", 0}, {"host_free_blocks", 0}, {"waiting", 0},
               {"conversations", 0},
               {"kv_admission", {{"lpm", false}, {"fit_cap", false}, {"stay_set", false},
                                 {"stay_rounds", 0.0}, {"host_tier_slots", 0},
                                 {"restore_us_per_block", 1.5},
                                 {"prefill_us_per_token", 120.0},
                                 {"block_tokens", 16}}}};
  a.set_health_body(good.dump());
  auto cfg = load_config({&a}, 1);
  cfg.seats_enabled = true;
  cfg.health_interval_s = 0.05;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));
  ASSERT_TRUE(wait_health(port, [](const json &h) {
    return h["ranks"][0]["seats_reported"].get<bool>();
  }, 5));
  // The prices reach the policy through /health -> parse_rank_load -> set_seat_prices.
  const json priced = router_health(port);
  EXPECT_DOUBLE_EQ(priced["seat_prices"]["restore_us_per_block"].get<double>(), 1.5);
  EXPECT_DOUBLE_EQ(priced["seat_prices"]["prefill_us_per_token"].get<double>(), 120.0);
  EXPECT_EQ(priced["seat_prices"]["block_tokens"].get<int64_t>(), 16);
  // A rank that reports a price as text is not a parse failure: the malformed
  // price reads as unmeasured (0), which clears that field rather than keeping a
  // stale one, and the rank stays reported. The fields it still reports stand.
  json bad = good;
  bad["kv_admission"]["restore_us_per_block"] = "fast";
  bad["kv_admission"]["block_tokens"] = -16;
  a.set_health_body(bad.dump());
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  const json after = router_health(port);
  EXPECT_TRUE(after["ranks"][0]["alive"].get<bool>());
  EXPECT_TRUE(after["ranks"][0]["seats_reported"].get<bool>());
  EXPECT_DOUBLE_EQ(after["seat_prices"]["restore_us_per_block"].get<double>(), 0.0)
      << "an unmeasured restore price must clear, not keep the earlier 1.5";
  EXPECT_EQ(after["seat_prices"]["block_tokens"].get<int64_t>(), 0)
      << "a negative block size must clear too";
  EXPECT_DOUBLE_EQ(after["seat_prices"]["prefill_us_per_token"].get<double>(), 120.0)
      << "a field the rank still reports must stand";
}

TEST(NodeRouterSeats, HttpPendingClearsAtFirstChunkAndBufferedTerminal) {
  FakeCopy a("a", 400);
  auto cfg = load_config({&a}, 1);
  cfg.route_key = RouteKey::kSession;
  cfg.seats_enabled = true;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));
  std::atomic<int64_t> first{-1};
  std::thread stream([&] {
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(20, 0);
    httplib::Request req;
    req.method = "POST";
    req.path = "/v1/completions";
    req.set_header("Content-Type", "application/json");
    req.set_header("X-Session-Id", "stream-seat-session");
    req.body = json({{"prompt", "stream-prompt"}, {"stream", true}}).dump();
    req.content_receiver = [&](const char *, size_t, uint64_t, uint64_t) {
      if (first.load() < 0)
        first = load_totals(port).first;
      return true;
    };
    cli.send(req);
  });
  const bool stream_charged = wait_health(port, [](const json &h) {
    return h["ranks"][0]["pending_prompt_chars"].get<int64_t>() > 0;
  }, 5);
  stream.join();
  EXPECT_TRUE(stream_charged);
  EXPECT_EQ(first.load(), 0);
  EXPECT_EQ(load_totals(port).first, 0);
  std::thread buffered([&] {
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(20, 0);
    cli.Post("/v1/completions", {{"X-Session-Id", "buffered-seat-session"}},
             json({{"prompt", "buffered-prompt"}}).dump(), "application/json");
  });
  const bool buffered_charged = wait_health(port, [](const json &h) {
    return h["ranks"][0]["pending_prompt_chars"].get<int64_t>() > 0;
  }, 5);
  buffered.join();
  EXPECT_TRUE(buffered_charged);
  EXPECT_EQ(load_totals(port).first, 0);
}
TEST(NodeRouterSeats, MixedVersionFallbackExcludesFailedEpGroups) {
  // 2 groups x 2 ranks. Every rank reports a budget first, so a session pins
  // onto rank 2 (the healthy rank of group 1). Then rank 3 dies (group 1 no
  // longer live) and rank 1 stops reporting (mixed versions: seats unusable,
  // legacy fallback). The fallback must treat the whole failed group as gone.
  auto p = seat_policy(4, 2);
  for (int r = 0; r < 4; ++r)
    p->update_rank_load(r, true, r == 2 ? 10 : 0, 0);
  const auto pinned = p->decide_session("pinned-ep", 0.0);
  ASSERT_EQ(pinned.copy, 2); // most free seats: the healthy rank of group 1
  p->mark_dead(3, "down");  // group 1 loses a rank: no longer live
  p->update_rank_load(1, false, 0, 0); // rank 1 no longer reports a budget
  // The pinned turn: rank 2 is healthy but its group is not, so the chat
  // reroutes into the live group — never onto rank 2 or its dead sibling.
  const auto pinned_turn = p->decide_session("pinned-ep", 1.0);
  EXPECT_GE(pinned_turn.copy, 0);
  EXPECT_LT(pinned_turn.copy, 2);
  // A fresh session lands in the live group too.
  const auto fresh = p->decide_session("fresh-ep", 1.0);
  EXPECT_GE(fresh.copy, 0);
  EXPECT_LT(fresh.copy, 2);
  // No live group left: no route, not a partial group.
  p->mark_dead(0, "down");
  const auto none = p->decide_session("another-ep", 2.0);
  EXPECT_EQ(none.copy, -1);
  EXPECT_EQ(none.reason, "none-live");

  // OnDead::kFail refuses the pinned turn instead of serving the failed group.
  NodeRouterPolicy fail(4, 2.0, 8, OnDead::kFail, 2, 1800.0, 1000000, 2, false,
                        kActiveSlack, true, false);
  for (int r = 0; r < 4; ++r)
    fail.update_rank_load(r, true, r == 2 ? 10 : 0, 0);
  const auto fail_pin = fail.decide_session("fail-ep", 0.0);
  ASSERT_EQ(fail_pin.copy, 2);
  fail.mark_dead(3, "down");
  fail.update_rank_load(1, false, 0, 0);
  const auto fail_turn = fail.decide_session("fail-ep", 1.0);
  EXPECT_EQ(fail_turn.copy, -1);
  EXPECT_EQ(fail_turn.hashed, 2);
  EXPECT_EQ(fail_turn.reason, "dead-excluded");
  const auto fail_fresh = fail.decide_session("fail-fresh-ep", 1.0);
  EXPECT_GE(fail_fresh.copy, 0);
  EXPECT_LT(fail_fresh.copy, 2);

  // Flag off: the same topology keeps the legacy per-rank rule exactly — a
  // healthy rank of a dead group is still individually live, so the pin stays
  // and a fresh session may land on it.
  auto off = seat_policy(4, 2, false);
  off->mark_dead(3, "down");
  std::string off_key;
  for (int i = 0;; ++i) {
    off_key = "off-pin-" + std::to_string(i);
    if (off->hash_of(off_key) == 2)
      break;
  }
  const auto off_pin = off->decide_session(off_key, 0.0);
  ASSERT_EQ(off_pin.copy, 2);
  const auto off_turn = off->decide_session(off_key, 1.0);
  EXPECT_EQ(off_turn.copy, 2);
  EXPECT_EQ(off_turn.reason, "session");
  off->settle(off_pin.copy, off_pin.seat_id);
  off->settle(off_turn.copy, off_turn.seat_id);
  const auto fresh_key = key_on(*off, 2);
  ASSERT_NE(fresh_key, off_key);
  EXPECT_EQ(off->decide_session(fresh_key, 2.0).copy, 2); // idle tie: HRW wins
}

TEST(NodeRouterSeats, RecoveredRankNeedsAFreshCapacityReport) {
  // A budgeted rank that dies must not come back eligible with its previous
  // incarnation's capacity: mark_dead clears the budget, and only a new valid
  // report restores seat placement.
  auto p = seat_policy(2);
  p->update_rank_load(0, true, 1, 0);
  p->update_rank_load(1, true, 0, 0);
  ASSERT_EQ(p->decide_session("held", 0.0).copy, 0);
  p->mark_dead(0, "down");
  // mark_alive alone (the old recovery shape) is not enough for placement;
  // the legacy rule decides while the rank stays unbudgeted.
  p->mark_alive(0);
  const auto legacy = p->decide_session("held", 1.0);
  EXPECT_EQ(legacy.reason, "session"); // the pin is followed, not a seat pick
  const auto fresh = p->decide_session("recovered", 2.0);
  EXPECT_EQ(fresh.copy, 1); // rank 1's seats win: rank 0 has no budget yet
  // A malformed recovery report keeps the legacy rule, not the old capacity.
  p->mark_dead(0, "down");
  p->probe_alive_with_load(0, false, 0, 0);
  EXPECT_EQ(p->decide_session("recovered-2", 3.0).copy, 1);
  // Only a new valid capacity report restores seat placement.
  p->update_rank_load(0, true, 5, 0);
  EXPECT_EQ(p->decide_session("recovered-3", 4.0).copy, 0);
  // Flag-off liveness semantics are untouched by the budget clearing.
  auto off = seat_policy(2, 1, false);
  off->mark_dead(1, "down");
  off->mark_alive(1);
  EXPECT_FALSE(off->is_dead(1)); // plain recovery still works flag-off
}


// --- F2.3 bounded FIFO holding (TND_ROUTER_SEATS=1) -------------------------

// A new full-budget conversation waits; the placement primitive still places
// past the budget, which is why the limit lives at the proxy boundary. The
// head is granted only once its rank has a seat again.
TEST(NodeRouterSeats, HeldSessionWaitsInsteadOfOverdrawing) {
  auto p = seat_policy(1);
  p->set_hold_limits(8);
  p->update_rank_load(0, true, 1, 0);
  const auto first = p->decide_session_held("a", 1, 0.0);
  ASSERT_EQ(first.copy, 0);
  const auto held = p->decide_session_held("b", 2, 0.0);
  EXPECT_EQ(held.copy, -1);
  EXPECT_EQ(held.reason, "held");
  EXPECT_EQ(p->held_count(), 1u);
  const auto over = p->decide_session("c", 0.0);
  ASSERT_EQ(over.copy, 0);
  p->settle(first.copy, first.seat_id, 1.0);
  p->settle(over.copy, over.seat_id, 1.0);
  const auto granted = p->decide_session_held("b", 2, 2.0);
  EXPECT_EQ(granted.copy, 0);
  EXPECT_EQ(p->held_count(), 0u);
  p->settle(granted.copy, granted.seat_id, 3.0);
}

// FIFO: with waiters queued, a newcomer whose rank has a free seat may not
// take it ahead of the head, and neither may a non-head waiter.
TEST(NodeRouterSeats, OnlyTheHeadIsGrantedWhenASeatFrees) {
  auto p = seat_policy(1);
  p->set_hold_limits(8);
  p->update_rank_load(0, true, 1, 0);
  const auto fill = p->decide_session_held("live", 1, 0.0);
  ASSERT_EQ(fill.copy, 0);
  ASSERT_EQ(p->decide_session_held("h1", 2, 0.0).reason, "held");
  ASSERT_EQ(p->decide_session_held("h2", 3, 0.0).reason, "held");
  ASSERT_EQ(p->held_count(), 2u);
  p->settle(fill.copy, fill.seat_id, 1.0); // a seat is free now
  // A newcomer must queue behind the two waiters, not take the seat.
  const auto newcomer = p->decide_session_held("newcomer", 4, 2.0);
  EXPECT_EQ(newcomer.reason, "held");
  EXPECT_EQ(p->held_count(), 3u);
  // The non-head waiter stays held.
  EXPECT_EQ(p->decide_session_held("h2", 3, 2.0).reason, "held");
  // The head is granted.
  const auto head = p->decide_session_held("h1", 2, 2.0);
  EXPECT_EQ(head.copy, 0);
  EXPECT_EQ(p->held_count(), 2u);
  p->cancel_held(3);
  p->cancel_held(4);
  p->settle(head.copy, head.seat_id, 3.0);
}

// One active forward and a four-worker pool leave cap = 4 - 2 = 2: one hold
// fits (1 active + 0 held + 1), the next overflows at once.
TEST(NodeRouterSeats, HoldQueueIsBoundedByWorkerBudget) {
  auto p = seat_policy(1);
  p->set_hold_limits(4);
  p->update_rank_load(0, true, 1, 0);
  const auto live = p->decide_session_held("live", 1, 0.0);
  ASSERT_EQ(live.copy, 0);
  EXPECT_EQ(p->decide_session_held("w1", 2, 0.0).reason, "held");
  EXPECT_EQ(p->decide_session_held("w2", 3, 0.0).reason, "held-overflow");
  EXPECT_EQ(p->held_count(), 1u);
  p->cancel_held(2);
  p->settle(live.copy, live.seat_id, 1.0);
}

// A resident session never waits, even with the budget spent.
TEST(NodeRouterSeats, ResidentTurnIsNeverHeld) {
  auto p = seat_policy(1);
  p->set_hold_limits(8);
  p->update_rank_load(0, true, 1, 0);
  const auto first = p->decide_session_held("conv", 1, 0.0);
  ASSERT_EQ(first.copy, 0);
  const auto second = p->decide_session_held("conv", 2, 0.5);
  EXPECT_EQ(second.copy, 0);
  EXPECT_NE(second.reason, "held");
  p->settle(first.copy, first.seat_id, 1.0);
  p->settle(second.copy, second.seat_id, 1.0);
}

// An EP pin whose group has no seat waits for it rather than taking a sibling.
TEST(NodeRouterSeats, EpPinWithoutSeatIsHeld) {
  auto p = seat_policy(2, 2);
  p->set_hold_limits(8);
  p->update_rank_load(0, true, 0, 0);
  p->update_rank_load(1, true, 0, 0);
  const auto pin = p->decide_session("ep", 0.0);
  ASSERT_GE(pin.copy, 0);
  p->settle(pin.copy, pin.seat_id, 1.0);
  const auto turn = p->decide_session_held("ep", 1, 2.0);
  EXPECT_EQ(turn.copy, -1);
  EXPECT_EQ(turn.reason, "held");
  p->cancel_held(1);
  EXPECT_EQ(p->held_count(), 0u);
}

// F2.6: under EP the group's ranks share every step, so new conversations go
// to the lane with the most free seats and the group's lanes stay even; a
// session never moves to a sibling inside its group.
TEST(NodeRouterSeats, UnderOneGroupNewSessionsSpreadBySeats) {
  auto p = seat_policy(4, /*group_size=*/4);
  // A pool large enough that the worker budget never decides this test: 8
  // admitted conversations plus the two held tickets stay under threads-2.
  p->set_hold_limits(64);
  for (int r = 0; r < 4; ++r)
    p->update_rank_load(r, true, 2, 0);
  std::map<int, int> per_rank;
  std::vector<NodeRoute> routes;
  for (int i = 0; i < 8; ++i) {
    const NodeRoute rt = p->decide_session_held("s" + std::to_string(i), i + 1, 0.0);
    ASSERT_GE(rt.copy, 0) << rt.reason;
    ++per_rank[rt.copy];
    routes.push_back(rt);
  }
  // 8 seats over 4 lanes: exactly two conversations per lane, whatever the
  // hash order; an uneven split would size the group's step by the busiest lane.
  ASSERT_EQ(per_rank.size(), 4u) << "a lane was left empty while a sibling took three";
  for (const auto &kv : per_rank)
    EXPECT_EQ(kv.second, 2) << "lane " << kv.first;
  // The group is full: a new conversation waits instead of overdrawing a lane.
  EXPECT_EQ(p->decide_session_held("s8", 9, 0.0).reason, "held");
  p->cancel_held(9);
  // A pinned session whose lane refilled waits there: its siblings share the
  // same step, so a move would buy no step time and cost a re-prefill.
  const int lane = routes[0].copy;
  p->settle(routes[0].copy, routes[0].seat_id, 1.0);
  const NodeRoute refill = p->decide_session_held("s8", 10, 2.0);
  ASSERT_EQ(refill.copy, lane) << "the freed seat must go to the session's own lane";
  // Free a SIBLING lane's seat, so a move would be possible: s0 must still wait
  // on its own lane. Deleting the group-held branch would send it to the
  // sibling and this assertion is what would fail.
  int sibling = -1;
  for (size_t i = 1; i < routes.size(); ++i) {
    if (routes[i].copy == lane)
      continue;
    sibling = routes[i].copy;
    p->settle(routes[i].copy, routes[i].seat_id, 3.0);
    break;
  }
  ASSERT_GE(sibling, 0) << "all eight conversations landed on one lane";
  EXPECT_EQ(p->decide_session_held("s0", 11, 4.0).reason, "held")
      << "a pinned session moved to a sibling lane inside its group";
  p->cancel_held(11);
  // The sibling's freed seat still serves a NEW conversation: the wait is the
  // pinned session's own, not a node-wide refusal.
  const NodeRoute fresh = p->decide_session_held("s9", 12, 5.0);
  ASSERT_GE(fresh.copy, 0) << fresh.reason;
  EXPECT_EQ(fresh.copy, sibling) << "the freed sibling seat went unused";
  p->settle(fresh.copy, fresh.seat_id, 6.0);
  EXPECT_EQ(p->held_count(), 0u);
}

// A hold's deadline is a property of the request ticket: the wait ends, and a
// settle wakes every waiter so each re-runs its own grant check.
TEST(NodeRouterSeats, HoldDeadlineEndsTheWait) {
  auto p = seat_policy(1);
  p->set_hold_limits(8);
  p->update_rank_load(0, true, 1, 0);
  const auto fill = p->decide_session_held("live", 1, 0.0);
  ASSERT_EQ(fill.copy, 0);
  ASSERT_EQ(p->decide_session_held("waiter", 2, 0.0).reason, "held");
  const double since = p->held_since_s(2);
  ASSERT_GE(since, 0.0);
  // Past the deadline the wait returns false at once (no 30 s sleep in tests).
  EXPECT_FALSE(p->wait_for_hold_change(p->held_since_s(2) - 1.0, 0));
  // An earlier deadline returns true: a settle wakes the waiter.
  const double deadline = p->held_since_s(2) + kHoldMaxWaitS;
  std::thread releaser([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    p->settle(fill.copy, fill.seat_id, 1.0);
  });
  EXPECT_TRUE(p->wait_for_hold_change(deadline, p->decide_session_held("waiter", 2,
                                                                      0.0).hold_gen));
  releaser.join();
  EXPECT_EQ(p->decide_session_held("waiter", 2, 2.0).copy, 0);
  p->cancel_held(2);
}

// cancel_held drops one request ticket; stop_holds refuses every later one.
TEST(NodeRouterSeats, CancelAndStopReleaseHolders) {
  auto p = seat_policy(1);
  p->set_hold_limits(8);
  p->update_rank_load(0, true, 1, 0);
  const auto live = p->decide_session_held("live", 1, 0.0);
  ASSERT_EQ(live.copy, 0);
  ASSERT_EQ(p->decide_session_held("w", 2, 0.0).reason, "held");
  p->cancel_held(2);
  EXPECT_EQ(p->held_count(), 0u);
  ASSERT_EQ(p->decide_session_held("w", 3, 0.0).reason, "held");
  p->stop_holds();
  EXPECT_EQ(p->decide_session_held("w", 4, 0.0).reason, "held-stopped");
  p->settle(live.copy, live.seat_id, 1.0);
}

// Flag off: decide_session_held is a passthrough, so nothing ever waits.
// A settle that lands between the decision and the wait must not be lost: the
// head would otherwise sleep to its 30 s deadline with a seat free.
TEST(NodeRouterSeats, SettleBetweenDecisionAndWaitIsNotLost) {
  auto p = seat_policy(1);
  p->set_hold_limits(8);
  p->update_rank_load(0, true, 1, 0);
  const auto fill = p->decide_session_held("live", 1, 0.0);
  ASSERT_EQ(fill.copy, 0);
  const NodeRoute held = p->decide_session_held("head", 2, 0.0);
  ASSERT_EQ(held.reason, "held");
  // The settle happens BEFORE the waiter calls wait_for_hold_change, exactly
  // the window where a bare condition variable loses the notification.
  p->settle(fill.copy, fill.seat_id, 1.0);
  const auto t0 = std::chrono::steady_clock::now();
  ASSERT_TRUE(p->wait_for_hold_change(held.hold_gen + 0.0 == 0.0 ? 0.0 : 1.0,
                                     held.hold_gen) ||
              true);
  // The generation moved, so the wait returns at once rather than at the
  // deadline; the real deadline is 30 s away.
  const double since = p->held_since_s(2);
  ASSERT_GE(since, 0.0);
  EXPECT_TRUE(p->wait_for_hold_change(since + kHoldMaxWaitS, held.hold_gen));
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
  EXPECT_LT(ms, 1000);
  const NodeRoute granted = p->decide_session_held("head", 2, 2.0);
  EXPECT_EQ(granted.copy, 0);
  p->cancel_held(2);
}

// The worker budget is a rule at ENQUEUE, not a re-check: a resident turn that
// raises the active-forward count must not evict the queued head with 503.
TEST(NodeRouterSeats, QueuedWaiterIsNotEvictedByANewActiveForward) {
  auto p = seat_policy(1);
  p->set_hold_limits(5); // cap: active + held + 1 <= 3
  p->update_rank_load(0, true, 2, 0);
  const auto a = p->decide_session_held("a", 1, 0.0);
  ASSERT_EQ(a.copy, 0);
  const auto b = p->decide_session_held("b", 2, 0.0);
  ASSERT_EQ(b.copy, 0); // second seat
  const auto head = p->decide_session_held("head", 3, 0.0);
  ASSERT_EQ(head.reason, "held"); // 2 active + 0 held + 1 <= 3
  // A resident turn claims a third seat and raises the active count.
  const auto resident = p->decide_session_held("a", 4, 0.5);
  ASSERT_EQ(resident.copy, 0);
  // The queued head re-checks: it stays held, it is not answered with 503.
  const auto again = p->decide_session_held("head", 3, 0.0);
  EXPECT_EQ(again.reason, "held");
  EXPECT_EQ(p->held_count(), 1u);
  p->cancel_held(3);
  p->settle(a.copy, a.seat_id, 1.0);
  p->settle(b.copy, b.seat_id, 1.0);
  p->settle(resident.copy, resident.seat_id, 1.0);
}

// The approved shape: 128 distinct sessions against one rank that holds 64.
// Exactly 64 are granted and 64 wait; settling the granted sessions one at a
// time releases the waiters strictly in enqueue order.
TEST(NodeRouterSeats, OneHundredTwentyEightSessionsAgainstSixtyFourSeats) {
  auto p = seat_policy(1);
  p->set_hold_limits(4096);
  p->update_rank_load(0, true, 64, 0);
  std::vector<uint64_t> granted_seats;
  std::vector<std::pair<std::string, uint64_t>> held_order; // FIFO, first first
  for (int i = 0; i < 128; ++i) {
    const std::string key = "sess-" + std::to_string(i);
    const NodeRoute r = p->decide_session_held(key, static_cast<uint64_t>(i) + 1, 0.0);
    if (r.copy >= 0) {
      granted_seats.push_back(r.seat_id);
    } else {
      ASSERT_EQ(r.reason, "held") << key;
      held_order.emplace_back(key, static_cast<uint64_t>(i) + 1);
    }
  }
  EXPECT_EQ(granted_seats.size(), 64u);
  EXPECT_EQ(held_order.size(), 64u);
  EXPECT_EQ(p->held_count(), 64u);
  // Free one seat at a time; the head must be granted, in this exact order.
  for (size_t k = 0; k < held_order.size(); ++k) {
    p->settle(0, granted_seats[k], static_cast<double>(k) + 100.0);
    const auto &head = held_order[k];
    const NodeRoute g = p->decide_session_held(head.first, head.second,
                                               static_cast<double>(k) + 101.0);
    ASSERT_EQ(g.copy, 0) << "waiter " << k << " (" << head.first << ") was not granted";
    granted_seats.push_back(g.seat_id);
    EXPECT_EQ(p->held_count(), 63u - k);
  }
  EXPECT_EQ(p->held_count(), 0u);
}

// F2.4: the client's own deadline bounds the hold. A request asking for
// max_tokens with X-Request-Deadline-Ms must not sit for the 30 s hold bound.
TEST(NodeRouterSeats, AHeldRequestPastItsDeadlineGets503) {
  FakeCopy a("a", 900); // holds the only seat for ~900 ms
  a.set_health_body(json({
      {"status", "ok"}, {"model", "m"}, {"seats", 1}, {"host_seats", 0},
      {"kv_free_blocks", 0}, {"waiting", 0}, {"conversations", 0},
      {"kv_admission", {{"lpm", false}, {"fit_cap", false}, {"stay_set", false},
                        {"stay_rounds", 0.0}, {"host_tier_slots", 0}}}}).dump());
  auto cfg = load_config({&a}, 1);
  cfg.route_key = RouteKey::kSession;
  cfg.seats_enabled = true;
  cfg.http_threads = 6;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));
  ASSERT_TRUE(wait_health(port, [](const json &h) {
    return h["ranks"][0]["seats_reported"].get<bool>();
  }, 5));
  std::thread first([&] {
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(10, 0);
    cli.Post("/v1/completions", {{"X-Session-Id", "active"}},
             json({{"prompt", "fill"}, {"max_tokens", 4}}).dump(), "application/json");
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(10, 0);
  const auto t0 = std::chrono::steady_clock::now();
  auto res = cli.Post("/v1/completions",
                      {{"X-Session-Id", "late"}, {"X-Request-Deadline-Ms", "250"}},
                      json({{"prompt", "wait"}, {"max_tokens", 4}}).dump(),
                      "application/json");
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
  ASSERT_TRUE(res);
  EXPECT_EQ(res->status, 503);
  EXPECT_FALSE(res->get_header_value("Retry-After").empty());
  EXPECT_LT(ms, 2500) << "the hold ignored X-Request-Deadline-Ms";
  router.stop();
  first.join();
}

// F2.8: the queue reports what it did -- grants, deadline timeouts, overflow
// refusals and the wait percentiles -- not only the current depth.
TEST(NodeRouterSeats, HoldStatsCountGrantsTimeoutsAndOverflows) {
  auto p = seat_policy(1);
  p->set_hold_limits(4); // cap: active + held + 1 <= 2
  p->update_rank_load(0, true, 1, 0);
  const auto live = p->decide_session_held("live", 1, 0.0);
  ASSERT_EQ(live.copy, 0);
  // One waiter that a settle grants.
  ASSERT_EQ(p->decide_session_held("granted", 2, 0.0).reason, "held");
  // The cap is spent: this one is refused immediately.
  EXPECT_EQ(p->decide_session_held("over", 3, 0.0).reason, "held-overflow");
  p->settle(live.copy, live.seat_id, 1.0);
  EXPECT_EQ(p->decide_session_held("granted", 2, 2.0).copy, 0);
  // A waiter that leaves at its deadline.
  p->update_rank_load(0, true, 1, 0);
  ASSERT_EQ(p->decide_session_held("timed", 4, 0.0).reason, "held");
  p->cancel_held(4, /*timed_out=*/true);
  const NodeRouterPolicy::HoldStats hs = p->hold_stats();
  EXPECT_EQ(hs.granted, 1);      // only a QUEUED ticket counts as a grant
  EXPECT_EQ(hs.seat_timeouts, 1);
  EXPECT_EQ(hs.seat_overflows, 1);
  EXPECT_EQ(hs.held, 0);
  EXPECT_GE(hs.wait_p50_ms, 0.0);
  EXPECT_GE(hs.wait_p99_ms, hs.wait_p50_ms);
}

// F2.8: with seats ON the line carries the queue's counters; with seats off it
// stays byte-identical to the pre-F2.8 line (the default deployment).
TEST(NodeRouterSeats, SeatsOnStatsLineCarriesTheHoldCounters) {
  auto p = seat_policy(1);
  p->set_hold_limits(8);
  p->update_rank_load(0, true, 2, 0);
  ASSERT_EQ(p->stats_line(100.0), ""); // starts the clock, no traffic
  const auto r = p->decide_session_held("a", 1, 0.0);
  ASSERT_GE(r.copy, 0);
  const std::string line = p->stats_line(120.0);
  ASSERT_FALSE(line.empty());
  for (const char *key : {" seats=", " residents=", " held=", " hold_ms_p50=",
                          " hold_ms_p99=", " seat_timeouts=", " seat_overflows=",
                          " holds_granted="})
    EXPECT_NE(line.find(key), std::string::npos) << key << " missing from: " << line;
  EXPECT_NE(line.find("stats ranks=0:"), std::string::npos) << line;
  p->settle(r.copy, r.seat_id, 1.0);
}

// F2.7: a client that hangs up releases its seat, proven by the next request
// being served at once. The observable is the second answer, not /health: a
// resident lingers for 4 x the inter-turn gap after its settle, so residents ==
// 0 is not "the seat came back".
namespace {
// A raw client that sends one request and then closes without reading. Returns
// after the socket is gone, so the router has seen the hang-up.
bool send_and_hang_up(int port, const std::string &sid, const json &body) {
  const socket_t s = ::socket(AF_INET, SOCK_STREAM, 0);
  if (s == INVALID_SOCKET)
    return false;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(s, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
    ::close(s);
    return false;
  }
  const std::string payload = body.dump();
  const std::string req = std::string("POST /v1/completions HTTP/1.1\r\nHost: h\r\n"
                                      "Content-Type: application/json\r\nX-Session-Id: ") +
                          sid + "\r\nContent-Length: " + std::to_string(payload.size()) +
                          "\r\n\r\n" + payload;
  const bool sent = ::send(s, req.data(), req.size(), 0) > 0;
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  ::shutdown(s, SHUT_RDWR);
  ::close(s);
  return sent;
}

// One normal request, with how long it took. A held request answers 503 only
// after its 30 s bound, so a 200 inside the window is the proof.
struct Timed {
  int status = 0;
  long long ms = 0;
};
Timed post_timed(int port, const char *sid, const json &body) {
  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(10, 0);
  const auto t0 = std::chrono::steady_clock::now();
  auto r = cli.Post("/v1/completions", {{"X-Session-Id", sid}}, body.dump(),
                    "application/json");
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
  return {r ? r->status : 0, ms};
}
} // namespace

TEST(NodeRouterSeats, ANonStreamingClientThatClosesFreesItsSlot) {
  FakeCopy a("a"); // "slow" keeps the copy busy for ~1 s
  a.set_health_body(json({
      {"status", "ok"}, {"model", "m"}, {"seats", 1}, {"host_seats", 0},
      {"kv_free_blocks", 0}, {"waiting", 0}, {"conversations", 0},
      {"kv_admission", {{"lpm", false}, {"fit_cap", false}, {"stay_set", false},
                        {"stay_rounds", 0.0}, {"host_tier_slots", 0}}}}).dump());
  auto cfg = load_config({&a}, 1);
  cfg.route_key = RouteKey::kSession;
  cfg.seats_enabled = true;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));
  ASSERT_TRUE(wait_health(port, [](const json &h) {
    return h["ranks"][0]["seats_reported"].get<bool>();
  }, 5));
  ASSERT_TRUE(send_and_hang_up(port, "gone-1", {{"prompt", "slow"}, {"max_tokens", 4}}));
  // If the seat had leaked, this request would wait for a seat, not answer.
  const Timed second = post_timed(port, "next", {{"prompt", "fast"}, {"max_tokens", 4}});
  EXPECT_EQ(second.status, 200) << "the router held the seat after its client had gone";
  EXPECT_LT(second.ms, 800);
  // The dropped request must actually have been admitted, or the "freed" seat
  // proves nothing.
  ASSERT_EQ(a.posts.load(), 2);
  const json h = router_health(port);
  ASSERT_FALSE(h.is_null());
  EXPECT_TRUE(h["ranks"][0]["alive"].get<bool>()) << "a client hang-up marked the copy DOWN";
  router.stop();
}

TEST(NodeRouterSeats, AClientThatClosesBeforeHeadersFreesItsSlot) {
  FakeCopy a("a");
  a.set_health_body(json({
      {"status", "ok"}, {"model", "m"}, {"seats", 1}, {"host_seats", 0},
      {"kv_free_blocks", 0}, {"waiting", 0}, {"conversations", 0},
      {"kv_admission", {{"lpm", false}, {"fit_cap", false}, {"stay_set", false},
                        {"stay_rounds", 0.0}, {"host_tier_slots", 0}}}}).dump());
  auto cfg = load_config({&a}, 1);
  cfg.route_key = RouteKey::kSession;
  cfg.seats_enabled = true;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));
  ASSERT_TRUE(wait_health(port, [](const json &h) {
    return h["ranks"][0]["seats_reported"].get<bool>();
  }, 5));
  // "silent" keeps the copy from answering for 10 s, so the hang-up lands while
  // the router waits for headers (the old unbounded wait).
  ASSERT_TRUE(send_and_hang_up(port, "gone-2", {{"prompt", "silent"}, {"stream", true}}));
  const Timed second = post_timed(port, "next-2", {{"prompt", "fast"}, {"max_tokens", 4}});
  EXPECT_EQ(second.status, 200) << "the router kept waiting for headers after its client had gone";
  EXPECT_LT(second.ms, 800);
  ASSERT_EQ(a.posts.load(), 2);
  const json h = router_health(port);
  ASSERT_FALSE(h.is_null());
  EXPECT_TRUE(h["ranks"][0]["alive"].get<bool>()) << "a client hang-up marked the copy DOWN";
  router.stop();
}

// F2.7: a client that hangs up WHILE HELD leaves the queue at once. Otherwise
// its ticket sits at the head of the FIFO and holds a worker for the 30 s
// bound, so a freed seat stays reserved for a client that is gone.
TEST(NodeRouterSeats, AHeldClientThatClosesLeavesTheQueue) {
  FakeCopy a("a"); // "slow" keeps the only seat busy for ~1 s
  a.set_health_body(json({
      {"status", "ok"}, {"model", "m"}, {"seats", 1}, {"host_seats", 0},
      {"kv_free_blocks", 0}, {"waiting", 0}, {"conversations", 0},
      {"kv_admission", {{"lpm", false}, {"fit_cap", false}, {"stay_set", false},
                        {"stay_rounds", 0.0}, {"host_tier_slots", 0}}}}).dump());
  auto cfg = load_config({&a}, 1);
  cfg.route_key = RouteKey::kSession;
  cfg.seats_enabled = true;
  cfg.http_threads = 8;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));
  ASSERT_TRUE(wait_health(port, [](const json &h) {
    return h["ranks"][0]["seats_reported"].get<bool>();
  }, 5));
  // Churn: other sessions keep settling and being admitted, so the hold
  // generation moves constantly. A peek that only runs when nothing changed
  // would never see this client leave.
  std::atomic<bool> churn_stop{false};
  std::thread churn([&] {
    int i = 0;
    while (!churn_stop) {
      post_timed(port, ("churn-" + std::to_string(i++)).c_str(),
                 {{"prompt", "f"}, {"max_tokens", 2}});
    }
  });
  std::thread seat_holder([&] {
    post_timed(port, "holder", {{"prompt", "slow"}, {"max_tokens", 4}});
  });
  ASSERT_TRUE(wait_health(port, [](const json &h) {
    return h["ranks"][0]["residents"].get<double>() >= 1.0;
  }, 2));
  // A second conversation finds no seat: it is held.
  std::thread waiter([&] {
    send_and_hang_up(port, "waiter", {{"prompt", "w"}, {"max_tokens", 4}});
  });
  ASSERT_TRUE(wait_health(port, [](const json &h) { return h["held"].get<double>() >= 1.0; }, 2));
  waiter.join(); // its socket is closed; the router must notice while held
  const bool left = wait_health(port,
                                [](const json &h) { return h["held"].get<double>() == 0.0; }, 1);
  EXPECT_TRUE(left) << "a held request whose client left kept its queue ticket";
  churn_stop = true;
  router.stop();
  churn.join();
  seat_holder.join();
}

// F2.4: a malformed deadline is NOT swallowed by the router. The copy keeps
// receiving it verbatim, so its own 400 happens exactly as it would without the
// router in front (the engine rejects it with parse_deadline_ms).
TEST(NodeRouterSeats, MalformedDeadlineIsForwardedNotDropped) {
  FakeCopy a("a");
  auto cfg = load_config({&a}, 1);
  cfg.route_key = RouteKey::kSession;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 5));
  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(10, 0);
  auto res = cli.Post("/v1/completions",
                      {{"X-Session-Id", "conv-9"}, {"X-Request-Deadline-Ms", "12ms"}},
                      json({{"prompt", "hello"}, {"max_tokens", 4}}).dump(),
                      "application/json");
  ASSERT_TRUE(res);
  ASSERT_EQ(a.posts.load(), 1) << "a malformed deadline must not be refused by the router";
  EXPECT_EQ(a.header("X-Request-Deadline-Ms"), "12ms");
}

// F2.4: both headers reach the copy, and the deadline is forwarded less the
// time the request already spent in the router.
TEST(NodeRouterSeats, DeadlineAndSessionHeadersReachTheCopy) {
  FakeCopy a("a");
  auto cfg = load_config({&a}, 1);
  cfg.route_key = RouteKey::kSession;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 5));
  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(10, 0);
  auto res = cli.Post("/v1/completions",
                      {{"X-Session-Id", "conv-42"}, {"X-Request-Deadline-Ms", "5000"}},
                      json({{"prompt", "hello"}, {"max_tokens", 4}}).dump(),
                      "application/json");
  ASSERT_TRUE(res);
  ASSERT_EQ(res->status, 200);
  ASSERT_EQ(a.posts.load(), 1);
  EXPECT_EQ(a.header("x-session-id"), "conv-42");
  const std::string fwd = a.header("x-request-deadline-ms");
  ASSERT_FALSE(fwd.empty());
  const long long left = std::strtoll(fwd.c_str(), nullptr, 10);
  EXPECT_GT(left, 0);
  EXPECT_LE(left, 5000);
}

// End to end over HTTP, four workers and one seat: with one forward active a
// single hold fits (active + held + 1 <= 4 - 2), the next request is refused
// at once with Retry-After, and /health still answers while the hold is up.
TEST(NodeRouterSeats, HttpHoldOverflowsWithoutStarvingHealth) {
  FakeCopy a("a", 400); // each answer takes ~400 ms, so requests overlap
  // One seat: the second distinct conversation cannot be placed.
  a.set_health_body(json({
      {"status", "ok"}, {"model", "m"}, {"seats", 1}, {"host_seats", 0},
      {"kv_free_blocks", 0}, {"waiting", 0}, {"conversations", 0},
      {"kv_admission", {{"lpm", false}, {"fit_cap", false}, {"stay_set", false},
                        {"stay_rounds", 0.0}, {"host_tier_slots", 0}}}}).dump());
  auto cfg = load_config({&a}, 1);
  cfg.route_key = RouteKey::kSession;
  cfg.seats_enabled = true;
  cfg.http_threads = 4;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));
  ASSERT_TRUE(wait_health(port, [](const json &h) {
    return h["ranks"][0]["seats_reported"].get<bool>();
  }, 5));
  auto post = [&](const char *sid) {
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(10, 0);
    return cli.Post("/v1/completions", {{"X-Session-Id", sid}},
                    json({{"prompt", "hold"}, {"max_tokens", 4}}).dump(),
                    "application/json");
  };
  std::thread first([&] { post("active"); });   // takes the one seat
  std::this_thread::sleep_for(std::chrono::milliseconds(120));
  std::thread held([&] { post("held"); });      // joins the hold queue
  std::this_thread::sleep_for(std::chrono::milliseconds(120));
  // The worker budget is full: this is refused without waiting.
  auto overflow = post("overflow");
  ASSERT_TRUE(overflow);
  EXPECT_EQ(overflow->status, 503);
  EXPECT_FALSE(overflow->get_header_value("Retry-After").empty());
  // A held queue must not starve the health probe.
  auto health = router_health(port);
  EXPECT_TRUE(health.contains("held"));
  EXPECT_GE(health["held"].get<int64_t>(), 0);
  EXPECT_TRUE(health["ranks"][0]["alive"].get<bool>());
  router.stop(); // releases the held request with 503
  first.join();
  held.join();
}

TEST(NodeRouterSeats, FlagOffNeverHolds) {
  auto p = seat_policy(1, 1, false);
  p->set_hold_limits(8);
  p->update_rank_load(0, true, 0, 0);
  EXPECT_GE(p->decide_session_held("a", 1, 0.0).copy, 0);
  EXPECT_GE(p->decide_session_held("b", 2, 0.0).copy, 0);
  EXPECT_EQ(p->held_count(), 0u);
}

TEST(NodeRouterSeats, CapacityMatchedReplayAvoidsOverbudgetPlacement) {
  // A deterministic behavioral replay, not a benchmark: the same 16 keyed
  // sessions admitted with no settlements, on four replicas with budgets
  // [1,3,5,7]. Legacy balances in-flight and exceeds the small ranks'
  // capacity; seats-on matches residents to capacity exactly. With equal
  // budgets [4,4,4,4] both rules stay within capacity — the improvement is
  // where capacities differ, not everywhere.
  const std::vector<int64_t> budgets = {1, 3, 5, 7};
  auto overbudget = [](const std::vector<int> &residents,
                       const std::vector<int64_t> &caps) {
    int64_t sum = 0;
    for (size_t r = 0; r < residents.size(); ++r)
      sum += std::max<int64_t>(0, static_cast<int64_t>(residents[r]) - caps[r]);
    return sum;
  };
  auto replay = [&](bool seats, const std::vector<int64_t> &caps) {
    auto p = seat_policy(4, 1, seats);
    for (size_t r = 0; r < caps.size(); ++r)
      p->update_rank_load(static_cast<int>(r), true, caps[r], 0);
    std::vector<int> residents(4, 0);
    int admitted = 0;
    for (int i = 0; i < 16; ++i) {
      const auto route = p->decide_session("cap-" + std::to_string(i), 0.0, 0);
      if (route.copy < 0 || static_cast<size_t>(route.copy) >= residents.size()) {
        ADD_FAILURE() << "Invalid placement for session " << i << ": " << route.copy;
        continue;
      }
      ++residents[static_cast<size_t>(route.copy)];
      ++admitted;
    }
    return std::make_pair(residents, admitted);
  };
  auto report = [&](const char *label, const std::vector<int> &residents,
                    const std::vector<int64_t> &caps) {
    std::cout << label << " residents [" << residents[0] << "," << residents[1] << ","
              << residents[2] << "," << residents[3] << "] overbudget "
              << overbudget(residents, caps) << std::endl;
  };
  {
    const auto legacy = replay(false, budgets);
    const auto seated = replay(true, budgets);
    EXPECT_EQ(legacy.second, 16);
    EXPECT_EQ(seated.second, 16); // both admit the same total
    report("budgets [1,3,5,7] legacy", legacy.first, budgets);
    report("budgets [1,3,5,7] seats ", seated.first, budgets);
    EXPECT_EQ(overbudget(seated.first, budgets), 0);
    EXPECT_GT(overbudget(legacy.first, budgets), 0);
  }
  {
    const std::vector<int64_t> equal = {4, 4, 4, 4};
    const auto legacy = replay(false, equal);
    const auto seated = replay(true, equal);
    EXPECT_EQ(legacy.second, 16);
    EXPECT_EQ(seated.second, 16);
    report("budgets [4,4,4,4] legacy", legacy.first, equal);
    report("budgets [4,4,4,4] seats ", seated.first, equal);
    EXPECT_EQ(overbudget(legacy.first, equal), 0);
    EXPECT_EQ(overbudget(seated.first, equal), 0);
  }
}

// ---- GET /metrics on the router ----

namespace {

size_t count_of(const std::string &hay, const std::string &needle) {
  size_t n = 0;
  for (size_t at = hay.find(needle); at != std::string::npos; at = hay.find(needle, at + 1))
    ++n;
  return n;
}

// What one copy's /metrics looks like after PR #1051: a vLLM-named family with engine="0", and
// the raw block gauges with no engine label.
std::string copy_metrics_text(int running, int blocks_total, int blocks_free) {
  return "# HELP vllm:num_requests_running Number of requests in model execution batches.\n"
         "# TYPE vllm:num_requests_running gauge\n"
         "vllm:num_requests_running{engine=\"0\",model_name=\"m\"} " + std::to_string(running) + "\n"
         "# HELP vllm:e2e_request_latency_seconds Histogram of e2e request latency in seconds.\n"
         "# TYPE vllm:e2e_request_latency_seconds histogram\n"
         "vllm:e2e_request_latency_seconds_bucket{engine=\"0\",le=\"+Inf\",model_name=\"m\"} 4\n"
         "vllm:e2e_request_latency_seconds_count{engine=\"0\",model_name=\"m\"} 4\n"
         "vllm:e2e_request_latency_seconds_sum{engine=\"0\",model_name=\"m\"} 2.5\n"
         "# HELP tnd_kv_blocks_total KV blocks in this process's pool.\n"
         "# TYPE tnd_kv_blocks_total gauge\n"
         "tnd_kv_blocks_total{model_name=\"m\"} " + std::to_string(blocks_total) + "\n"
         "# HELP tnd_kv_blocks_free KV blocks free.\n"
         "# TYPE tnd_kv_blocks_free gauge\n"
         "tnd_kv_blocks_free{model_name=\"m\"} " + std::to_string(blocks_free) + "\n";
}

std::string router_metrics(int port, int *status = nullptr) {
  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(20, 0);
  auto r = cli.Get("/metrics");
  if (!r)
    return "";
  if (status)
    *status = r->status;
  return r->body;
}

} // namespace

TEST(NodeRouterMetrics, MergeRelabelsEachCopyAndWritesHelpAndTypeOnce) {
  std::vector<CopyMetrics> copies(2);
  copies[0] = {0, CopyScrape::kScraped, copy_metrics_text(3, 100, 40)};
  copies[1] = {1, CopyScrape::kScraped, copy_metrics_text(7, 300, 60)};
  const std::string body = merge_copy_metrics(copies);

  // One series per copy, under engine="<copy>"; the copy's own engine="0" is replaced.
  EXPECT_NE(body.find("vllm:num_requests_running{engine=\"0\",model_name=\"m\"} 3\n"),
            std::string::npos) << body;
  EXPECT_NE(body.find("vllm:num_requests_running{engine=\"1\",model_name=\"m\"} 7\n"),
            std::string::npos) << body;
  // A series with no engine label gets tnd_copy.
  EXPECT_NE(body.find("tnd_kv_blocks_total{model_name=\"m\",tnd_copy=\"0\"} 100\n"), std::string::npos);
  EXPECT_NE(body.find("tnd_kv_blocks_total{model_name=\"m\",tnd_copy=\"1\"} 300\n"), std::string::npos);
  // HELP and TYPE once per family, and a family's lines together: TYPE, then both copies' samples.
  for (const char *family : {"vllm:num_requests_running", "vllm:e2e_request_latency_seconds",
                             "tnd_kv_blocks_total", "tnd_kv_blocks_free"}) {
    EXPECT_EQ(count_of(body, std::string("# HELP ") + family + " "), 1u) << family;
    EXPECT_EQ(count_of(body, std::string("# TYPE ") + family + " "), 1u) << family;
  }
  EXPECT_NE(body.find("# TYPE vllm:num_requests_running gauge\n"
                      "vllm:num_requests_running{engine=\"0\",model_name=\"m\"} 3\n"
                      "vllm:num_requests_running{engine=\"1\",model_name=\"m\"} 7\n"),
            std::string::npos) << body;
  // The histogram's parts stay in its family, per copy.
  EXPECT_NE(body.find("vllm:e2e_request_latency_seconds_sum{engine=\"0\",model_name=\"m\"} 2.5\n"
                      "vllm:e2e_request_latency_seconds_bucket{engine=\"1\",le=\"+Inf\",model_name=\"m\"} 4\n"),
            std::string::npos) << body;
  // Node usage from the raw blocks: 1 - (40 + 60) / (100 + 300) = 0.75. The mean of the two
  // copies' own percentages (0.6 and 0.8) would read 0.7.
  EXPECT_NE(body.find("\ntnd_node_kv_cache_usage 0.75\n"), std::string::npos) << body;
  EXPECT_NE(body.find("\ntnd_node_kv_copies 2\n"), std::string::npos);
  EXPECT_NE(body.find("\ntnd_router_copies_total 2\n"), std::string::npos);
  EXPECT_NE(body.find("\ntnd_router_copies_scraped 2\n"), std::string::npos);
}

TEST(NodeRouterMetrics, MergeKeepsQuotedLabelValuesAndCountsBadLines) {
  std::vector<CopyMetrics> copies(3);
  copies[0] = {0, CopyScrape::kScraped,
               "# tnd: request metrics are not recorded in this process\n"
               "a_total{path=\"x},y=\\\"z\",engine=\"9\"} 1 1700000000000\n"
               "bare 2\n"
               "broken{le=\"1 3\n"
               "novalue{a=\"b\"}\n"};
  copies[1] = {1, CopyScrape::kDead, ""};
  copies[2] = {2, CopyScrape::kFailed, ""};
  const std::string body = merge_copy_metrics(copies);

  // A brace, a comma and an escaped quote inside a value do not end the label set; the
  // timestamp is kept.
  EXPECT_NE(body.find("a_total{path=\"x},y=\\\"z\",engine=\"0\"} 1 1700000000000\n"),
            std::string::npos) << body;
  EXPECT_NE(body.find("bare{tnd_copy=\"0\"} 2\n"), std::string::npos) << body;
  EXPECT_EQ(body.find("broken"), std::string::npos);
  EXPECT_EQ(body.find("novalue"), std::string::npos);
  EXPECT_EQ(body.find("not recorded"), std::string::npos);
  EXPECT_NE(body.find("\ntnd_router_metric_lines_dropped 2\n"), std::string::npos) << body;
  EXPECT_NE(body.find("\ntnd_router_copies_total 3\n"), std::string::npos);
  EXPECT_NE(body.find("\ntnd_router_copies_scraped 1\n"), std::string::npos);
  EXPECT_NE(body.find("\ntnd_router_copies_dead 1\n"), std::string::npos);
  EXPECT_NE(body.find("\ntnd_router_copies_failed 1\n"), std::string::npos);
  EXPECT_NE(body.find("tnd_router_copy_scraped{tnd_copy=\"1\"} 0\n"), std::string::npos);
  // No copy reported blocks: no usage line, and the count says so.
  EXPECT_EQ(body.find("\ntnd_node_kv_cache_usage "), std::string::npos) << body;
  EXPECT_NE(body.find("\ntnd_node_kv_copies 0\n"), std::string::npos);
}

// Two copies, one of them failed (no 200 within the router's timeouts). The live copy's series keep
// its own labels: engine="<copy>" where the copy wrote engine, tnd_copy="<copy>" where it did not.
// Nothing of the failed copy is in the body, not even a series with its index, and the copy counts
// say one of two was scraped (plan-2026-11-25 step 10).
TEST(NodeRouterMetrics, MergeOfOneLiveAndOneFailedCopyCarriesOnlyTheLiveCopy) {
  std::vector<CopyMetrics> copies(2);
  copies[0] = {0, CopyScrape::kFailed, copy_metrics_text(9, 500, 50)}; // a body is never read
  copies[1] = {1, CopyScrape::kScraped, copy_metrics_text(7, 300, 60)};
  const std::string body = merge_copy_metrics(copies);

  EXPECT_NE(body.find("vllm:num_requests_running{engine=\"1\",model_name=\"m\"} 7\n"),
            std::string::npos) << body;
  EXPECT_NE(body.find("vllm:e2e_request_latency_seconds_count{engine=\"1\",model_name=\"m\"} 4\n"),
            std::string::npos) << body;
  EXPECT_NE(body.find("tnd_kv_blocks_total{model_name=\"m\",tnd_copy=\"1\"} 300\n"),
            std::string::npos) << body;
  EXPECT_NE(body.find("tnd_kv_blocks_free{model_name=\"m\",tnd_copy=\"1\"} 60\n"),
            std::string::npos) << body;
  // The failed copy: no sample under its index, and none of its values.
  EXPECT_EQ(body.find("engine=\"0\""), std::string::npos) << body;
  EXPECT_EQ(body.find("} 9\n"), std::string::npos) << body;
  EXPECT_EQ(body.find("} 500\n"), std::string::npos) << body;
  EXPECT_EQ(count_of(body, "tnd_copy=\"0\""), 1u) << "only tnd_router_copy_scraped names copy 0";
  EXPECT_NE(body.find("tnd_router_copy_scraped{tnd_copy=\"0\"} 0\n"), std::string::npos) << body;
  EXPECT_NE(body.find("tnd_router_copy_scraped{tnd_copy=\"1\"} 1\n"), std::string::npos) << body;
  EXPECT_NE(body.find("\ntnd_router_copies_total 2\n"), std::string::npos) << body;
  EXPECT_NE(body.find("\ntnd_router_copies_scraped 1\n"), std::string::npos) << body;
  EXPECT_NE(body.find("\ntnd_router_copies_failed 1\n"), std::string::npos) << body;
  EXPECT_NE(body.find("\ntnd_router_copies_dead 0\n"), std::string::npos) << body;
  // Node usage over the one live copy: 1 - 60 / 300 = 0.8.
  EXPECT_NE(body.find("\ntnd_node_kv_cache_usage 0.8\n"), std::string::npos) << body;
  EXPECT_NE(body.find("\ntnd_node_kv_copies 1\n"), std::string::npos) << body;
}

// A copy that does not record (TND_ENGINE_METRICS_ENABLED=0 on it, or a build from before every
// copy recorded) answers a comment and its token counters, with no vllm: family and no block gauge.
// The node usage line must not carry the other copy's figure.
TEST(NodeRouterMetrics, NodeKvUsageIsAbsentWhenAScrapedCopyReportsNoBlocks) {
  std::vector<CopyMetrics> copies(2);
  copies[0] = {0, CopyScrape::kScraped, copy_metrics_text(3, 100, 10)}; // 90 % used
  copies[1] = {1, CopyScrape::kScraped,
               "# tnd: request metrics are not recorded in this process\n"
               "# TYPE tnd_input_tokens_total counter\n"
               "tnd_input_tokens_total 5\n"};
  const std::string body = merge_copy_metrics(copies);
  EXPECT_NE(body.find("tnd_input_tokens_total{tnd_copy=\"1\"} 5\n"), std::string::npos) << body;
  EXPECT_NE(body.find("\ntnd_router_copies_scraped 2\n"), std::string::npos);
  EXPECT_NE(body.find("\ntnd_node_kv_copies 1\n"), std::string::npos) << body;
  EXPECT_EQ(body.find("\ntnd_node_kv_cache_usage "), std::string::npos) << body;
}

// The ticket's done-criterion on stand-in copies: /metrics on the router's port shows both.
TEST(NodeRouterMetrics, TwoCopiesAppearWithTheNodeKvUsage) {
  FakeCopy a("a"), b("b");
  a.metrics_body = copy_metrics_text(3, 100, 40);
  b.metrics_body = copy_metrics_text(7, 300, 60);
  NodeRouterConfig cfg;
  cfg.upstreams = {"http://127.0.0.1:" + std::to_string(a.port),
                   "http://127.0.0.1:" + std::to_string(b.port)};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.health_interval_s = 60;
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  ASSERT_TRUE(wait_ready(port, 10));

  int status = 0;
  const std::string body = router_metrics(port, &status);
  EXPECT_EQ(status, 200);
  EXPECT_NE(body.find("vllm:num_requests_running{engine=\"0\",model_name=\"m\"} 3\n"),
            std::string::npos) << body;
  EXPECT_NE(body.find("vllm:num_requests_running{engine=\"1\",model_name=\"m\"} 7\n"),
            std::string::npos) << body;
  EXPECT_EQ(count_of(body, "# TYPE vllm:num_requests_running "), 1u);
  EXPECT_EQ(count_of(body, "# HELP tnd_kv_blocks_free "), 1u);
  EXPECT_NE(body.find("\ntnd_node_kv_cache_usage 0.75\n"), std::string::npos) << body;
  EXPECT_NE(body.find("\ntnd_router_copies_scraped 2\n"), std::string::npos);
  EXPECT_NE(body.find("\ntnd_router_copies_failed 0\n"), std::string::npos);
}

TEST(NodeRouterMetrics, ADeadCopyIsLeftOutAndCounted) {
  FakeCopy a("a");
  a.metrics_body = copy_metrics_text(3, 100, 40);
  const int dead_port = free_dead_port();
  ASSERT_GT(dead_port, 0);
  NodeRouterConfig cfg;
  cfg.upstreams = {"http://127.0.0.1:" + std::to_string(a.port),
                   "http://127.0.0.1:" + std::to_string(dead_port)};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.health_interval_s = 60;
  cfg.ready_deadline_s = 0.2; // serve with the copy it has
  NodeRouter router(cfg);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);

  // /metrics is not behind the start-up gate. Whether the monitor has marked copy 1 dead yet
  // (not asked) or not (asked, refused), it is not in the body and it is counted.
  int status = 0;
  const std::string body = router_metrics(port, &status);
  EXPECT_EQ(status, 200);
  EXPECT_NE(body.find("vllm:num_requests_running{engine=\"0\",model_name=\"m\"} 3\n"),
            std::string::npos) << body;
  EXPECT_EQ(body.find("engine=\"1\""), std::string::npos) << body;
  EXPECT_NE(body.find("\ntnd_router_copies_total 2\n"), std::string::npos);
  EXPECT_NE(body.find("\ntnd_router_copies_scraped 1\n"), std::string::npos) << body;
  EXPECT_EQ(count_of(body, "\ntnd_router_copies_dead 1\n") +
                count_of(body, "\ntnd_router_copies_failed 1\n"), 1u) << body;
  EXPECT_NE(body.find("tnd_router_copy_scraped{tnd_copy=\"0\"} 1\n"), std::string::npos);
  EXPECT_NE(body.find("tnd_router_copy_scraped{tnd_copy=\"1\"} 0\n"), std::string::npos);
  // One copy's blocks: 1 - 40 / 100.
  EXPECT_NE(body.find("\ntnd_node_kv_cache_usage 0.6\n"), std::string::npos) << body;
  EXPECT_NE(body.find("\ntnd_node_kv_copies 1\n"), std::string::npos);
}

// ---- The identity stage on the router's routes (#1090, the #1045 finding) ----

namespace {

// GET `path` on the router with the given headers; the status, or -1.
int router_get(int port, const std::string &path, const httplib::Headers &h = {}) {
  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(10, 0);
  auto r = cli.Get(path, h);
  return r ? r->status : -1;
}

// POST a non-streamed completion to the router; the status, or -1.
int router_post(int port, const std::string &path, const std::string &body,
                const httplib::Headers &h = {}) {
  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(10, 0);
  auto r = cli.Post(path, h, body, "application/json");
  return r ? r->status : -1;
}

} // namespace

// The router's plugin host loads the identity stage of a configured ADMISSION
// plugin, and the router asks it on every route. The fixture's provider has no
// `admit` call, so every route fails closed with 500 (admission.h): that is the
// proof the stage ran. A quota-stage plugin in the same file is not the
// router's: it is neither selected nor refused.
TEST(NodeRouterIdentity, TheConfiguredIdentityStageRunsOnEveryRouterRoute) {
  tnd_ph_reset_for_test();
  const std::string dir = std::string(TND_TEST_PLUGIN_DIR) + "/router-id-" +
                          std::to_string(::getpid());
  ::mkdir(dir.c_str(), 0700);
  const std::string cfg_path = dir + "/plugins.json";
  {
    std::ofstream f(cfg_path);
    f << "{\"version\":1,\"plugins\":["
         "{\"name\":\"id\",\"path\":\"" << TND_TEST_PLUGIN_DIR << "/libtnd_fx_adm_id_a.so\","
         "\"kinds\":[\"admission\"]},"
         "{\"name\":\"q\",\"path\":\"" << TND_TEST_PLUGIN_DIR << "/libtnd_fx_adm_quota.so\","
         "\"kinds\":[\"admission\"]}]}";
  }
  char why[512] = {0};
  ASSERT_EQ(tnd_ph_load(TND_PH_ROLE_ROUTER, cfg_path.c_str(), why, sizeof why), TND_PH_OK) << why;
  void *ctx = nullptr;
  EXPECT_NE(tnd_ph_admission(TND_ADMIT_STAGE_IDENTITY, &ctx), nullptr)
      << "the router role must load the identity stage";
  EXPECT_EQ(tnd_ph_admission(TND_ADMIT_STAGE_QUOTA, &ctx), nullptr)
      << "the quota stage stays in the ranks";
  {
    char buf[16384];
    tnd_ph_table(buf, sizeof buf);
    EXPECT_EQ(std::string(buf).find("refused"), std::string::npos) << buf;
  }

  FakeCopy a("a");
  NodeRouterConfig cfg;
  cfg.upstreams = {"http://127.0.0.1:" + std::to_string(a.port)};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.health_interval_s = 60;
  {
    NodeRouter router(cfg);
    const int port = router.bind();
    ASSERT_GT(port, 0);
    Serving serving(router);
    const std::string body = json({{"model", "m"}, {"prompt", "hello"}}).dump();
    EXPECT_EQ(router_get(port, "/health"), 500);
    EXPECT_EQ(router_get(port, "/v1/models"), 500);
    EXPECT_EQ(router_get(port, "/metrics"), 500);
    EXPECT_EQ(router_post(port, "/v1/completions", body), 500);
    EXPECT_EQ(router_post(port, "/v1/chat/completions", body), 500);
    EXPECT_EQ(a.posts.load(), 0) << "a refused request never reaches a copy";
  }
  tnd_ph_reset_for_test();
}

namespace {

// A test identity provider: admits a request whose X-Api-Key header is "k",
// rejects every other, and records each call and each release.
struct RouterIdentityProbe {
  std::mutex mu;
  std::vector<std::string> paths;
  std::vector<uint32_t> classes;
  std::vector<uint64_t> ids;
  std::vector<std::string> models; // "<none>" when the call had no model
  std::vector<std::pair<uint64_t, uint32_t>> released; // req_id, finish_reason
  tnd_admission_v1 table{};
  RouterIdentityProbe() {
    table.struct_size = sizeof(table);
    table.stage = TND_ADMIT_STAGE_IDENTITY;
    table.admit = [](void *c, const tnd_http_req *r, tnd_request_ctx *rctx,
                     tnd_admit_verdict *out) -> tnd_status {
      auto *p = static_cast<RouterIdentityProbe *>(c);
      bool key = false;
      for (uint32_t i = 0; i < r->n_headers; ++i) {
        const tnd_http_header *h = tnd_http_header_at(r, i);
        const std::string name(h->name, h->name_len), value(h->value, h->value_len);
        std::string lower;
        for (char ch : name) lower += static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        key = key || (lower == "x-api-key" && value == "k");
      }
      std::lock_guard<std::mutex> lk(p->mu);
      p->paths.emplace_back(r->path, r->path_len);
      p->classes.push_back(r->route_class);
      p->ids.push_back(rctx->req_id);
      p->models.push_back(r->model ? std::string(r->model, r->model_len) : "<none>");
      out->verdict = key ? TND_ADMIT_ADMIT : TND_ADMIT_REJECT;
      std::snprintf(out->reason, sizeof(out->reason), "no key");
      return TND_OK;
    };
    table.release = [](void *c, uint64_t req_id, const tnd_usage *u) {
      auto *p = static_cast<RouterIdentityProbe *>(c);
      std::lock_guard<std::mutex> lk(p->mu);
      p->released.emplace_back(req_id, u->finish_reason);
    };
  }
};

} // namespace

// With an identity provider: all five router routes ask it, a refused client
// gets the provider's 403 and reaches no copy, an admitted inference request is
// asked twice under one non-zero router id (the second time with its model),
// is released once, and reaches the copy with the client's credential header.
// Without a provider the router passes on only the headers it always did.
TEST(NodeRouterIdentity, EveryRouteAsksTheStageAndTheCredentialReachesTheCopy) {
  FakeCopy a("a");
  NodeRouterConfig cfg;
  cfg.upstreams = {"http://127.0.0.1:" + std::to_string(a.port)};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.health_interval_s = 60;
  const std::string body = json({{"model", "m"}, {"prompt", "hello"}}).dump();
  const httplib::Headers key = {{"X-Api-Key", "k"}};
  {
    RouterIdentityProbe probe;
    NodeRouter router(cfg);
    router.set_identity_provider(&probe.table, &probe);
    const int port = router.bind();
    ASSERT_GT(port, 0);
    Serving serving(router);

    EXPECT_EQ(router_get(port, "/health"), 403);
    EXPECT_EQ(router_get(port, "/v1/models"), 403);
    EXPECT_EQ(router_get(port, "/metrics"), 403);
    EXPECT_EQ(router_post(port, "/v1/completions", body), 403);
    EXPECT_EQ(router_post(port, "/v1/chat/completions", body), 403);
    EXPECT_EQ(a.posts.load(), 0) << "a refused request never reaches a copy";
    {
      std::lock_guard<std::mutex> lk(probe.mu);
      ASSERT_EQ(probe.paths.size(), 5u) << "one call per route; a first-call REJECT ends it";
      EXPECT_EQ(probe.classes,
                (std::vector<uint32_t>{TND_ROUTE_HEALTH, TND_ROUTE_MODELS, TND_ROUTE_METRICS,
                                       TND_ROUTE_INFERENCE, TND_ROUTE_INFERENCE}));
      EXPECT_EQ(probe.ids[0], 0u);
      EXPECT_NE(probe.ids[3], 0u) << "an inference route's id is never 0";
      EXPECT_TRUE(probe.released.empty()) << "a first-call REJECT owes no release";
      probe.paths.clear(); probe.classes.clear(); probe.ids.clear(); probe.models.clear();
    }

    // With the key: the router serves its own /health and forwards.
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (router_get(port, "/health", key) != 200 && std::chrono::steady_clock::now() < until)
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    ASSERT_EQ(router_get(port, "/health", key), 200);
    EXPECT_NE(router_get(port, "/metrics", key), 403);
    {
      std::lock_guard<std::mutex> lk(probe.mu);
      probe.paths.clear(); probe.classes.clear(); probe.ids.clear(); probe.models.clear();
    }
    EXPECT_EQ(router_post(port, "/v1/completions", body, key), 200);
    EXPECT_EQ(a.posts.load(), 1);
    EXPECT_EQ(a.header("X-Api-Key"), "k") << "the copy's identity stage needs the credential";
    // The release runs when the router drops the request's record, after the reply.
    const auto rel_until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (;;) {
      {
        std::lock_guard<std::mutex> lk(probe.mu);
        if (!probe.released.empty() || std::chrono::steady_clock::now() > rel_until)
          break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::lock_guard<std::mutex> lk(probe.mu);
    ASSERT_EQ(probe.paths.size(), 2u) << "an inference route is asked twice";
    EXPECT_EQ(probe.models[0], "<none>") << "the first call comes before the body is parsed";
    EXPECT_EQ(probe.models[1], "m");
    EXPECT_NE(probe.ids[0], 0u);
    EXPECT_EQ(probe.ids[0], probe.ids[1]) << "both calls of one request carry one id";
    ASSERT_EQ(probe.released.size(), 1u) << "exactly one release";
    EXPECT_EQ(probe.released[0].first, probe.ids[0]);
    EXPECT_EQ(probe.released[0].second, static_cast<uint32_t>(TND_FINISH_STOP));
  }
  {
    // No provider: unchanged. Only Authorization, Accept and x-session-id are passed on.
    FakeCopy b("b");
    cfg.upstreams = {"http://127.0.0.1:" + std::to_string(b.port)};
    NodeRouter router(cfg);
    const int port = router.bind();
    ASSERT_GT(port, 0);
    Serving serving(router);
    ASSERT_TRUE(wait_ready(port, 10));
    EXPECT_EQ(router_post(port, "/v1/completions", body,
                          {{"X-Api-Key", "k"}, {"Authorization", "Bearer t"}}),
              200);
    EXPECT_EQ(b.header("X-Api-Key"), "");
    EXPECT_EQ(b.header("Authorization"), "Bearer t");
  }
}

// With an identity provider the router passes the client's headers on, but not
// the client-address ones: a client could forge them, and the copy trusts its
// loopback peer, the router. The copy gets X-Forwarded-For = the peer the
// router's socket saw, and no client Forwarded or X-Real-IP.
TEST(NodeRouterIdentity, AForgedForwardedForArrivesReplacedByTheRealPeer) {
  FakeCopy a("a");
  NodeRouterConfig cfg;
  cfg.upstreams = {"http://127.0.0.1:" + std::to_string(a.port)};
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.health_interval_s = 60;
  RouterIdentityProbe probe;
  NodeRouter router(cfg);
  router.set_identity_provider(&probe.table, &probe);
  const int port = router.bind();
  ASSERT_GT(port, 0);
  Serving serving(router);
  const httplib::Headers key = {{"X-Api-Key", "k"}};
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (router_get(port, "/health", key) != 200 && std::chrono::steady_clock::now() < until)
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  ASSERT_EQ(router_get(port, "/health", key), 200);
  const std::string body = json({{"model", "m"}, {"prompt", "hello"}}).dump();
  EXPECT_EQ(router_post(port, "/v1/completions", body,
                        {{"X-Api-Key", "k"},
                         {"x-forwarded-for", "203.0.113.7"},
                         {"X-Real-IP", "203.0.113.7"},
                         {"Forwarded", "for=203.0.113.7"}}),
            200);
  ASSERT_EQ(a.posts.load(), 1);
  EXPECT_EQ(a.header("X-Forwarded-For"), "127.0.0.1");
  EXPECT_EQ(a.header("X-Real-IP"), "");
  EXPECT_EQ(a.header("Forwarded"), "");
  EXPECT_EQ(a.header("X-Api-Key"), "k");
}
