// tnd-node-router: one endpoint in front of the per-GPU copies of tnd.serve.
// See csrc/distributed/node_router.h for the routing policy.
//
//   tnd-node-router --upstreams http://127.0.0.1:8000,http://127.0.0.1:8001 \
//                   [--host 127.0.0.1] [--port 8080] [--on-dead reroute|fail]
//                   [--watermark 2.0] [--shed-floor 8] [--health-interval 2]
//                   [--route-key prefix|session|load|pending] [--session-choices 2]
//                   [--session-ttl 1800] [--session-cap 1000000] [--group-size 1]
//                   [--ready-deadline 3600]
//
// --route-key defaults to $TND_ROUTE_KEY, else session. --group-size (session, load and
// pending) is the number of lockstep ranks per group; the upstreams list them group by
// group. Under session routing a re-pin never moves a session inside its group.
// --ready-deadline: with two or more upstreams the router answers 503 until every
// copy has passed a probe once, or until this many seconds have passed.
// TND_NODE_ROUTER_COPY_PIDS (set by tnd-serve): the copies' process ids in upstream
// order; a copy whose process has exited is not waited for.
//
// Exit codes: 0 after a clean stop, 2 bad arguments, 3 cannot bind.

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "csrc/distributed/fd_limit.h"
#include "csrc/distributed/node_router.h"
#include "csrc/distributed/node_router_fds.h"
#include "csrc/plugin_host/plugin_host.h"
#include "csrc/serve_auto/stop_deadlines.h"

namespace {

// The handler only raises a flag: stop() joins threads and takes locks, which
// a signal handler must not do. A watcher thread turns the flag into stop().
volatile std::sig_atomic_t g_stop = 0;

void on_signal(int) { g_stop = 1; }

// The last resort: after a stop request the router has this long to finish `stop()` and destroy
// its worker pool, then it exits with `_Exit(0)`. tnd-serve waits 30 s for every process before
// it sends SIGKILL (csrc/serve_auto/launch.cpp `stop_all`); 20 s leaves the router time to exit
// by itself.
//
// `NodeRouter::stop()` ends every request that waits on a copy (a stream, a buffered answer), in
// milliseconds. Before that, one such request held a worker for the 1,800 s I/O timeout and the
// router ran on past the 30 s, which tnd-serve logged as "grace period expired; SIGKILL to the
// remainder" after all four copies had logged "stopped cleanly" (autobench run 20261121204315).
//
// This deadline can still fire for a client that `stop()` cannot reach: one that sent half a
// request (the server waits up to the 1,800 s read timeout for the rest), or one that stopped
// reading its response (the server waits up to the 1,800 s write timeout). Those server threads
// sit in a socket call that cpp-httplib gives no handle to interrupt.
//
// The value (20 s) lives in stop_deadlines.h, which a rank also reads to size its drain.
constexpr int kStopDeadlineS = tnd::stop::kRouterStopDeadlineS;

void log_node(const char *msg, long value = -1) {
  if (value >= 0)
    std::fprintf(stdout, "[TND-NODE] %s (%ld ms)\n", msg, value);
  else
    std::fprintf(stdout, "[TND-NODE] %s\n", msg);
  std::fflush(stdout);
}

void usage() {
  std::fprintf(stderr,
               "usage: tnd-node-router --upstreams URL[,URL...] [--host H] "
               "[--port P] [--on-dead reroute|fail] [--watermark W] "
               "[--shed-floor N] [--health-interval S] [--io-timeout S] "
               "[--http-threads N] [--route-key prefix|session|load|pending] "
               "[--session-choices N] [--session-ttl S] [--session-cap N] "
               "[--group-size N] [--ready-deadline S]\n");
}

std::vector<std::string> split_commas(const std::string &s) {
  std::vector<std::string> out;
  size_t start = 0;
  while (start <= s.size()) {
    const size_t comma = s.find(',', start);
    const std::string part =
        s.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
    if (!part.empty())
      out.push_back(part);
    if (comma == std::string::npos)
      break;
    start = comma + 1;
  }
  return out;
}

} // namespace

static bool parse_route_key(const std::string &v, tnd::distributed::RouteKey &out) {
  if (v == "prefix") out = tnd::distributed::RouteKey::kPrefix;
  else if (v == "session") out = tnd::distributed::RouteKey::kSession;
  else if (v == "load") out = tnd::distributed::RouteKey::kLoad;
  else if (v == "pending") out = tnd::distributed::RouteKey::kPending;
  else return false;
  return true;
}

int main(int argc, char **argv) {
  tnd::distributed::NodeRouterConfig cfg;
  if (const char *env = std::getenv("TND_ROUTE_KEY"); env && *env) {
    if (!parse_route_key(env, cfg.route_key)) {
      std::fprintf(stderr, "tnd-node-router: TND_ROUTE_KEY must be prefix, session, load or pending\n");
      return 2;
    }
  }
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&](const char *name) -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "tnd-node-router: %s needs a value\n", name);
        std::exit(2);
      }
      return argv[++i];
    };
    try {
      if (a == "--upstreams") cfg.upstreams = split_commas(value("--upstreams"));
      else if (a == "--host") cfg.host = value("--host");
      else if (a == "--port") cfg.port = std::stoi(value("--port"));
      else if (a == "--watermark") cfg.watermark = std::stod(value("--watermark"));
      else if (a == "--shed-floor") cfg.shed_floor = std::stoi(value("--shed-floor"));
      else if (a == "--health-interval") cfg.health_interval_s = std::stod(value("--health-interval"));
      else if (a == "--io-timeout") cfg.io_timeout_s = std::stod(value("--io-timeout"));
      else if (a == "--http-threads") cfg.http_threads = std::stoi(value("--http-threads"));
      else if (a == "--session-choices") cfg.session_choices = std::stoi(value("--session-choices"));
      else if (a == "--session-ttl") cfg.session_ttl_s = std::stod(value("--session-ttl"));
      else if (a == "--session-cap") cfg.session_cap = std::stoul(value("--session-cap"));
      else if (a == "--group-size") cfg.group_size = std::stoi(value("--group-size"));
      else if (a == "--ready-deadline") cfg.ready_deadline_s = std::stod(value("--ready-deadline"));
      else if (a == "--route-key") {
        if (!parse_route_key(value("--route-key"), cfg.route_key)) {
          std::fprintf(stderr, "tnd-node-router: --route-key must be prefix, session, load or pending\n");
          return 2;
        }
      }
      else if (a == "--on-dead") {
        const std::string v = value("--on-dead");
        if (v == "reroute") cfg.on_dead = tnd::distributed::OnDead::kReroute;
        else if (v == "fail") cfg.on_dead = tnd::distributed::OnDead::kFail;
        else { std::fprintf(stderr, "tnd-node-router: --on-dead must be reroute or fail\n"); return 2; }
      } else if (a == "-h" || a == "--help") { usage(); return 0; }
      else { std::fprintf(stderr, "tnd-node-router: unknown argument %s\n", a.c_str()); usage(); return 2; }
    } catch (const std::exception &e) {
      std::fprintf(stderr, "tnd-node-router: bad value for %s: %s\n", a.c_str(), e.what());
      return 2;
    }
  }
  if (cfg.upstreams.empty()) {
    usage();
    return 2;
  }
  if (const char *env = std::getenv("TND_NODE_ROUTER_COPY_PIDS"); env && *env) {
    std::vector<int> pids;
    try {
      for (const std::string &p : split_commas(env))
        pids.push_back(std::stoi(p));
    } catch (const std::exception &) {
      pids.clear();
    }
    if (pids.size() == cfg.upstreams.size())
      cfg.copy_pids = pids;
    else
      std::fprintf(stderr, "tnd-node-router: TND_NODE_ROUTER_COPY_PIDS='%s' does not name one pid "
                           "per upstream; ignored (only the start-up deadline applies)\n", env);
  }
  {
    // Two descriptors per proxied stream (fd_limit.h): a soft limit of 1,024 held
    // 506 streams on 4x B300 and refused the rest.
    // raise_open_file_limit() takes the soft limit to min(hard, 2^20);
    // raise_open_files_to_hard() (node_router_fds.h) takes any rest of the hard
    // limit (macOS: OPEN_MAX) and is a no-op when the first reached it. Both lines
    // report the limit found at start.
    const auto lim = tnd::distributed::raise_open_file_limit();
    auto files = tnd::distributed::raise_open_files_to_hard();
    if (lim.before > 0) files.before = lim.before;
    const unsigned long long soft = files.soft > 0 ? files.soft : lim.after;
    std::fprintf(stdout,
                 "[TND-NODE] open files: soft %llu (was %llu), hard %llu -- %llu streams at 2 "
                 "descriptors each%s\n",
                 soft,
                 static_cast<unsigned long long>(lim.before),
                 static_cast<unsigned long long>(lim.hard),
                 static_cast<unsigned long long>(
                     tnd::distributed::streams_within_fd_limit(soft)),
                 lim.err ? " (setrlimit refused; the soft limit stays)" : "");
    std::fflush(stdout);
    // Each in-flight request holds a client socket and an upstream socket. The worker pool bounds
    // how many requests run at once; the probe sockets (one per copy), the listen socket and stdio
    // are the rest.
    const int64_t requests = cfg.http_threads > 0 ? cfg.http_threads : tnd::distributed::kNodeRouterHttpThreads;
    const int64_t headroom = static_cast<int64_t>(cfg.upstreams.size()) + 4;
    std::string warning;
    const std::string line = tnd::distributed::open_files_line(files, requests, 2, headroom, &warning);
    log_node(line.c_str());
    if (!warning.empty())
      log_node(warning.c_str());
  }
  {
    // Plugins: the router runs ROUTING and the identity stage of ADMISSION, from
    // the file tnd-serve passed in TND_PLUGIN_CONFIG. Its lines go out before bind,
    // so they are in the log before the router answers anything.
    char why[1024];
    const int rc = tnd_ph_load(TND_PH_ROLE_ROUTER, nullptr, why, sizeof why);
    const size_t need = tnd_ph_table(nullptr, 0);
    std::string table(need + 1, '\0');
    tnd_ph_table(&table[0], table.size());
    table.resize(need);
    size_t at = 0;
    while (at < table.size()) {
      size_t end = table.find('\n', at);
      if (end == std::string::npos) end = table.size();
      const std::string line = table.substr(at, end - at);
      at = end + 1;
      // The router's own rows, the header, and any refusal; the other 14 kinds are not its.
      if (line.rfind("plugins:", 0) == 0 || line.rfind("provider routing ", 0) == 0 ||
          line.rfind("provider admission ", 0) == 0)
        log_node(line.c_str());
    }
    std::fflush(stdout);
    if (rc == TND_PH_FATAL) {
      std::fprintf(stderr, "tnd-node-router: FATAL: %s\n", why);
      return 2;
    }
  }
  try {
    tnd::distributed::NodeRouter router(cfg);
    if (router.bind() < 0) {
      std::fprintf(stderr, "tnd-node-router: cannot bind %s:%d\n", cfg.host.c_str(), cfg.port);
      return 3;
    }
    if (cfg.host == "localhost" || cfg.host == "::1" || cfg.host.rfind("127.", 0) == 0)
      log_node("listening on loopback only; pass --host 0.0.0.0 to listen on every interface");
    std::signal(SIGTERM, on_signal);
    std::signal(SIGINT, on_signal);
    std::atomic<bool> served{false};
    std::thread watcher([&] {
      while (!served.load()) {
        if (g_stop) {
          log_node("stop requested");
          std::thread([] {
            std::this_thread::sleep_for(std::chrono::seconds(kStopDeadlineS));
            std::fprintf(stdout,
                         "[TND-NODE] stop did not finish in %d s (an in-flight request or the worker "
                         "pool is still open); exiting now\n", kStopDeadlineS);
            std::fflush(stdout);
            std::_Exit(0);
          }).detach();
          const auto t0 = std::chrono::steady_clock::now();
          router.stop();
          log_node("stop() returned", std::chrono::duration_cast<std::chrono::milliseconds>(
                                          std::chrono::steady_clock::now() - t0).count());
          return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
    });
    router.serve();
    served.store(true);
    watcher.join();
  } catch (const std::invalid_argument &e) {
    std::fprintf(stderr, "tnd-node-router: %s\n", e.what());
    return 2;
  }
  return 0;
}
