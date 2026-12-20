#include "csrc/serve_auto/launch.h"

#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "csrc/serve_auto/proc.h"
#include "csrc/serve_auto/stop_deadlines.h"

namespace tnd::serve_auto {

const std::vector<std::string> kLayoutFlags = {"--tensor-parallel-size", "--tp", "--expert-parallel-size",
                                               "--ep-rank", "--tp-rank"};
const std::vector<std::string> kLayoutEnv = {"TND_AUTOCONFIG_CHILD", "TND_EP_WORLD_SIZE",
                                             "TND_EP_RANK",          "TND_TP_WORLD_SIZE",
                                             "TND_TP_RANK",          "TND_DISTRIBUTED_MANIFEST"};
const std::vector<std::string> kServeLayoutEnvNames = {kServeLayoutEnv, kServeRanksEnv,
                                                       kServeGpuFamilyEnv};

std::map<std::string, std::string> serve_layout_env(const std::string &layout, int ranks,
                                                    const std::string &gpu_family) {
  std::map<std::string, std::string> env = {{kServeLayoutEnv, layout},
                                            {kServeRanksEnv, std::to_string(ranks < 1 ? 1 : ranks)}};
  if (!gpu_family.empty() && gpu_family != "none") env[kServeGpuFamilyEnv] = gpu_family;
  return env;
}

Decision route_key_decision(const std::string &layout, const char *env_value) {
  if (env_value && *env_value)
    return {"route-key", env_value, "TND_ROUTE_KEY set by the operator"};
  if (layout == "ep")
    return {"route-key", "session",
            "a conversation returns to the rank that holds its prefix and is never re-pinned "
            "inside its lockstep group",
    };
  return {"route-key", "session",
          "a conversation returns to the copy that holds its prefix; a new one goes to the least "
          "loaded live copy when its top-two HRW copies are busier",
  };
}

namespace {

bool is_flag(const std::string &tok, const std::string &flag) {
  return tok == flag || tok.rfind(flag + "=", 0) == 0;
}

std::mutex g_err_mu;

void log_line(const std::string &s) {
  std::lock_guard<std::mutex> lk(g_err_mu);
  std::fprintf(stderr, "[tnd-serve] %s\n", s.c_str());
  std::fflush(stderr);
}

std::atomic<int> g_signal{0};
void on_signal(int sig) { g_signal = sig; }

// Tee threads still copying a child's output. The supervisor waits for them
// before it exits, so the ranks' shutdown lines (degraded_batches=...) reach
// the log a benchmark reads.
std::atomic<int> g_open_tees{0};

// Copy a child's output to its log file and, line by line with `prefix`, to
// stderr. Ends when every writer of the pipe has closed it.
void tee(int fd, int log_fd, std::string prefix) {
  std::string pending;
  char buf[8192];
  while (true) {
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    if (log_fd >= 0) {
      ssize_t off = 0;
      while (off < n) {
        const ssize_t w = ::write(log_fd, buf + off, static_cast<size_t>(n - off));
        if (w <= 0) break;
        off += w;
      }
    }
    pending.append(buf, static_cast<size_t>(n));
    size_t nl;
    while ((nl = pending.find('\n')) != std::string::npos) {
      {
        std::lock_guard<std::mutex> lk(g_err_mu);
        std::fprintf(stderr, "%s%s\n", prefix.c_str(), pending.substr(0, nl).c_str());
      }
      pending.erase(0, nl + 1);
    }
  }
  if (!pending.empty()) {
    std::lock_guard<std::mutex> lk(g_err_mu);
    std::fprintf(stderr, "%s%s\n", prefix.c_str(), pending.c_str());
  }
  ::close(fd);
  if (log_fd >= 0) ::close(log_fd);
  --g_open_tees;
}

std::vector<std::string> env_for(const ProcCmd &c) {
  std::vector<std::string> env = merged_env(c.env);
  env.erase(std::remove_if(env.begin(), env.end(),
                           [&](const std::string &kv) {
                             const std::string key = kv.substr(0, kv.find('='));
                             return std::find(c.unset.begin(), c.unset.end(), key) != c.unset.end();
                           }),
            env.end());
  return env;
}

// Reaps `pid` when it has exited; `how` then says how ("exit 3", "signal 9").
bool alive(pid_t pid, std::string *how = nullptr) {
  int status = 0;
  const pid_t r = ::waitpid(pid, &status, WNOHANG);
  if (r == pid && how != nullptr)
    *how = WIFEXITED(status)     ? "exit " + std::to_string(WEXITSTATUS(status))
           : WIFSIGNALED(status) ? "signal " + std::to_string(WTERMSIG(status))
                                 : "status " + std::to_string(status);
  return r == 0;
}

}  // namespace

std::optional<std::string> flag_value(const std::vector<std::string> &argv, const std::string &flag) {
  std::optional<std::string> out;
  for (size_t i = 0; i < argv.size(); ++i) {
    if (argv[i] == flag && i + 1 < argv.size()) out = argv[i + 1];
    else if (argv[i].rfind(flag + "=", 0) == 0) out = argv[i].substr(flag.size() + 1);
  }
  return out;  // the last occurrence wins, as in argparse
}

bool has_flag(const std::vector<std::string> &argv, const std::string &flag) {
  return std::any_of(argv.begin(), argv.end(), [&](const std::string &t) { return is_flag(t, flag); });
}

namespace {

// A world of 1 or a rank of 0: no layout at all (review-2026-11-10-autoconfig-optimality, D4).
// Until 2026-11-10 `TND_EP_WORLD_SIZE=1` counted as a layout: the profile was skipped (one B200
// lost its gpu-memory-utilization 0.95) and the rank attached the EP convoy at world 1.
bool trivial_layout_value(const std::string &name, const std::string &value) {
  if (name == "--expert-parallel-size" || name == "--tensor-parallel-size" || name == "--tp" ||
      name == "TND_EP_WORLD_SIZE" || name == "TND_TP_WORLD_SIZE")
    return value == "1";
  if (name == "--ep-rank" || name == "--tp-rank" || name == "TND_EP_RANK" || name == "TND_TP_RANK")
    return value == "0";
  return false;
}

}  // namespace

std::optional<std::string> layout_chosen_by_operator(
    const std::vector<std::string> &argv, const std::function<const char *(const char *)> &getenv_fn) {
  for (size_t i = 0; i < argv.size(); ++i)
    for (const auto &flag : kLayoutFlags) {
      if (!is_flag(argv[i], flag)) continue;
      const std::string value = argv[i] == flag ? (i + 1 < argv.size() ? argv[i + 1] : std::string())
                                                : argv[i].substr(flag.size() + 1);
      if (!trivial_layout_value(flag, value)) return flag;
    }
  for (const auto &var : kLayoutEnv) {
    const char *v = getenv_fn(var.c_str());
    if (v && *v && !trivial_layout_value(var, v)) return var;
  }
  return std::nullopt;
}

std::vector<std::string> trivial_layout_env(const std::function<const char *(const char *)> &getenv_fn) {
  std::vector<std::string> out;
  for (const auto &var : kLayoutEnv) {
    const char *v = getenv_fn(var.c_str());
    if (v && *v && trivial_layout_value(var, v)) out.push_back(var);
  }
  return out;
}

std::vector<std::string> strip_bind_flags(const std::vector<std::string> &argv) {
  std::vector<std::string> out;
  for (size_t i = 0; i < argv.size(); ++i) {
    const auto &t = argv[i];
    if (t == "--host" || t == "--port") {
      ++i;
      continue;
    }
    if (t.rfind("--host=", 0) == 0 || t.rfind("--port=", 0) == 0) continue;
    out.push_back(t);
  }
  return out;
}

std::vector<std::string> with_plan_args(const std::vector<std::string> &argv,
                                        const std::map<std::string, std::string> &plan_args,
                                        std::vector<std::string> *overrides) {
  std::vector<std::string> out = argv;
  for (const auto &[name, value] : plan_args) {
    const std::string flag = "--" + name;
    // The operator named the flag: kept, with or without a value. `--mtp-speculative`
    // takes an optional one, so the token after it may be the next flag or nothing.
    if (has_flag(argv, flag)) {
      const auto set = flag_value(argv, flag);
      const bool bare = !set || set->rfind("--", 0) == 0;
      if (overrides)
        overrides->push_back(name + (bare ? " (no value)" : "=" + *set) + " kept (plan said " +
                             value + ")");
      continue;
    }
    out.push_back(flag);
    out.push_back(value);
  }
  return out;
}

std::string added_plan_arg_names(const std::vector<std::string> &argv,
                                 const std::map<std::string, std::string> &plan_args) {
  std::string out;
  for (const auto &kv : plan_args) {
    if (has_flag(argv, "--" + kv.first)) continue;  // the operator's flag is kept
    out += (out.empty() ? "" : ",") + kv.first;
  }
  return out;
}

bool needs_router(const GroupSpec &s) { return s.layout != "tp" || s.groups > 1; }

std::optional<int> operator_tp_group(const std::vector<std::string> &argv,
                                     const std::function<const char *(const char *)> &getenv_fn,
                                     std::string *error) {
  std::optional<std::string> size = flag_value(argv, "--tensor-parallel-size");
  if (const auto alias = flag_value(argv, "--tp")) size = alias;  // argparse: both set one dest
  if (!size || *size == "1") return std::nullopt;
  // A rank of a group some other launcher started (tnd-serve-tp-launch, a manifest): it already
  // has its place in the group, so it runs as given.
  if (has_flag(argv, "--tp-rank") || has_flag(argv, "--tp-master-port")) return std::nullopt;
  for (const char *var : {"TND_TP_RANK", "TND_TP_WORLD_SIZE", "TND_DISTRIBUTED_MANIFEST", "TND_AUTOCONFIG_CHILD"}) {
    const char *v = getenv_fn(var);
    if (v && *v) return std::nullopt;
  }
  if (*size == "auto") return 0;
  char *end = nullptr;
  errno = 0;
  const long v = std::strtol(size->c_str(), &end, 10);
  if (size->empty() || *end != '\0' || errno != 0 || v < 2 || v > 1024) {
    if (error) *error = "--tensor-parallel-size must be a positive integer or auto (got '" + *size + "')";
    return std::nullopt;
  }
  return static_cast<int>(v);
}

std::vector<std::string> strip_tp_size_flags(const std::vector<std::string> &argv) {
  std::vector<std::string> out;
  for (size_t i = 0; i < argv.size(); ++i) {
    const auto &t = argv[i];
    if (t == "--tensor-parallel-size" || t == "--tp") {
      ++i;
      continue;
    }
    if (t.rfind("--tensor-parallel-size=", 0) == 0 || t.rfind("--tp=", 0) == 0) continue;
    out.push_back(t);
  }
  return out;
}

std::vector<ProcCmd> rank_commands(const GroupSpec &s) {
  if (s.layout != "ep" && s.layout != "replicas" && s.layout != "tp")
    throw std::invalid_argument("layout must be ep, replicas or tp (got '" + s.layout + "')");
  if (s.group_size < 1 || s.groups < 1)
    throw std::invalid_argument("group size and group count must be positive");
  if (s.rank_cmd.empty()) throw std::invalid_argument("no rank command");
  const int groups = s.layout == "replicas" ? 1 : s.groups;
  const int total = s.group_size * groups;
  if (static_cast<int>(s.gpu_ids.size()) < total)
    throw std::invalid_argument("the plan needs " + std::to_string(total) + " GPU(s); " +
                                std::to_string(s.gpu_ids.size()) + " visible");
  // How many TND server processes share this node. An inherited
  // TND_NODE_SERVER_PROCS (the plan env, else tnd-serve's own environment) that
  // is larger wins: an operator who runs two launches on one node exports the
  // node's total, which this launch alone cannot see. A smaller or unreadable
  // value is ignored, since this launch alone already starts `total` processes.
  int node_procs = total;
  {
    const auto it = s.env.find("TND_NODE_SERVER_PROCS");
    const char *raw = it != s.env.end() ? it->second.c_str() : std::getenv("TND_NODE_SERVER_PROCS");
    if (raw && *raw) {
      char *end = nullptr;
      errno = 0;
      const long v = std::strtol(raw, &end, 10);
      if (errno == 0 && end && *end == '\0' && v > total && v <= (1L << 20))
        node_procs = static_cast<int>(v);
    }
  }
  std::vector<ProcCmd> out;
  const bool tp = s.layout == "tp";
  for (int g = 0; g < groups; ++g) {
    // A TP rank binds GPU `rank` of what it sees (python/tnd/serve.py: set_device(tp_rank)), so every
    // rank of a group sees the group's GPUs, in order (scripts/deb/tnd-serve-tp-launch, "EVERY RANK
    // SEES EVERY GPU").
    std::string group_gpus;
    if (tp)
      for (int r = 0; r < s.group_size; ++r)
        group_gpus += (r ? "," : "") + s.gpu_ids[static_cast<size_t>(g * s.group_size + r)];
    for (int r = 0; r < s.group_size; ++r) {
      const int i = g * s.group_size + r;
      ProcCmd c;
      c.port = s.rank_port + i;
      // One TP group runs without a router: its rank 0 binds the operator's address. Ranks 1..
      // build no HTTP server (python/tnd/_tp_runner.py), so their port is never bound.
      const bool public_rank0 = tp && groups == 1 && r == 0;
      if (public_rank0) c.port = s.port;
      // Rendezvous family per group (ep, tp) or per copy (replicas). TND binds
      // MASTER_PORT..+4 even at world size 1, so families are 10 apart.
      const int family = s.master_port + 10 * (s.layout == "replicas" ? i : g);
      c.argv = s.rank_cmd;
      c.argv.insert(c.argv.end(), s.serve_args.begin(), s.serve_args.end());
      c.argv.insert(c.argv.end(), {"--host", public_rank0 ? s.host : "127.0.0.1", "--port", std::to_string(c.port)});
      c.env = s.env;
      c.env["CUDA_VISIBLE_DEVICES"] = tp ? group_gpus : s.gpu_ids[i];
      c.env["TND_AUTOCONFIG_CHILD"] = "1";
      c.env["MASTER_PORT"] = std::to_string(family);
      c.env["TND_TP_MASTER_PORT"] = std::to_string(family);
      // How many TND server processes share the node (node_procs, above). Each
      // one divides the container's CPU quota by it when it sizes its CPU thread
      // pools (python/tnd/cpu_quota.py), and the host-RAM KV tier divides the
      // node's free RAM by it. The router is not counted: it runs no OpenMP pool.
      c.env["TND_NODE_SERVER_PROCS"] = std::to_string(node_procs);
      // Which layout this process serves in, and over how many processes the router spreads
      // the sessions: `total`, not node_procs (another launch's processes get none of them).
      c.env[kServeLayoutEnv] = s.layout;
      // Under TP one scheduler (rank 0) serves each group, so the sessions split over the groups.
      c.env[kServeRanksEnv] = std::to_string(tp ? groups : total);
      // This process's index among the rank processes the node launches: on the
      // ep layout every group restarts r at 0, so r alone is not unique across
      // groups — g * group_size + r is. The engine metrics page keys off it:
      // slot 0 keeps the canonical /run/tnd/engine-metrics.v1 and slot N > 0
      // gets its own ".rN" page, so no two rank processes race one O_EXCL
      // create. It is never in c.unset, so the replicas branch keeps it too.
      c.env["TND_SERVE_SLOT"] = std::to_string(i);
      if (s.layout == "ep") {
        c.name = "g" + std::to_string(g) + "r" + std::to_string(r);
        c.argv.insert(c.argv.end(), {"--expert-parallel-size", std::to_string(s.group_size),
                                     "--ep-rank", std::to_string(r), "--ep-master-addr",
                                     "127.0.0.1", "--ep-master-port", std::to_string(family)});
        c.env["MASTER_ADDR"] = "127.0.0.1";
      } else if (tp) {
        c.name = groups == 1 ? "rank" + std::to_string(r) : "g" + std::to_string(g) + "r" + std::to_string(r);
        c.argv.insert(c.argv.end(), {"--tensor-parallel-size", std::to_string(s.group_size), "--tp-rank",
                                     std::to_string(r), "--tp-master-addr", "127.0.0.1",
                                     "--tp-master-port", std::to_string(family)});
        c.env["MASTER_ADDR"] = "127.0.0.1";
        c.env["TND_TP_MASTER_ADDR"] = "127.0.0.1";
        c.env["TND_TP_WORLD_SIZE"] = std::to_string(s.group_size);
        c.env["TND_TP_RANK"] = std::to_string(r);
        // As tnd-serve-tp-launch: no hybrid EP inside a TP group unless the plan asks for it.
        if (!c.env.count("TND_MOE_EP_HYBRID")) c.env["TND_MOE_EP_HYBRID"] = "0";
        c.unset = {"TND_EP_WORLD_SIZE", "TND_EP_RANK"};
      } else {
        c.name = "copy" + std::to_string(r);
        c.argv.insert(c.argv.end(), {"--ep-master-port", std::to_string(family),
                                     "--tp-master-port", std::to_string(family)});
        // TND starts its EP convoy whenever TND_EP_WORLD_SIZE exists, even "1".
        c.unset = {"TND_EP_WORLD_SIZE", "TND_EP_RANK"};
      }
      c.log = s.log_dir + "/server_" + c.name + ".log";
      out.push_back(std::move(c));
    }
  }
  return out;
}

std::vector<size_t> served_ranks(const GroupSpec &s, const std::vector<ProcCmd> &ranks) {
  std::vector<size_t> out;
  for (size_t i = 0; i < ranks.size(); ++i)
    if (s.layout != "tp" || i % static_cast<size_t>(s.group_size) == 0) out.push_back(i);
  return out;
}

ProcCmd router_command(const GroupSpec &s, const std::vector<ProcCmd> &ranks) {
  if (!needs_router(s)) throw std::invalid_argument("one TP group runs without a router");
  std::string ups;
  // Under TP only rank 0 of each group serves HTTP.
  for (const size_t i : served_ranks(s, ranks))
    ups += (ups.empty() ? "" : ",") + std::string("http://127.0.0.1:") + std::to_string(ranks[i].port);
  // A TP group, like an EP group, cannot lose a rank and go on: --on-dead fail.
  const bool ep = s.layout == "ep" || s.layout == "tp";
  const bool by_load = s.route_key == "load" || s.route_key == "pending";
  if (s.route_key != "session" && !by_load)
    throw std::invalid_argument("TND_ROUTE_KEY must be session, load or pending (got '" +
                                s.route_key + "')");
  ProcCmd c;
  c.name = "router";
  c.argv = {s.router, "--upstreams", ups, "--host", s.host, "--port", std::to_string(s.port),
            "--on-dead", ep ? "fail" : "reroute", "--route-key", s.route_key};
  // Load and pending routing read the group size, and so does session routing
  // under EP: a session is never re-pinned to another rank of its own lockstep
  // group (the EP group pin; 4x B300 EP4,
  // 2026-11-23: 11 such re-pins re-computed 160,653 tokens). A replicas launch in
  // session mode keeps develop's argv, so an older router named by
  // TND_NODE_ROUTER still starts. Replica copies are independent, so the router
  // sees groups of 1; there group_size counts the copies, not ranks that serve
  // in lockstep.
  // TP groups reach the router as one upstream each (their rank 0), so the router sees groups of 1.
  const int lockstep = s.layout == "ep" ? s.group_size : 1;
  if (by_load || s.layout == "ep")
    c.argv.insert(c.argv.end(), {"--group-size", std::to_string(lockstep)});
  // tnd-node-router falls back to TND_ROUTE_KEY; the flag above is the only source.
  c.unset = {"TND_ROUTE_KEY"};
  c.log = s.log_dir + "/router.log";
  return c;
}

void set_copy_pids(ProcCmd &router, const std::vector<int> &pids) {
  std::string v;
  for (const int p : pids) v += (v.empty() ? "" : ",") + std::to_string(p);
  router.env[kCopyPidsEnv] = v;
}

int open_process_log(const std::string &path, const std::string &name) {
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
  if (fd < 0) return fd;
  char when[32] = "?";
  const std::time_t now = std::time(nullptr);
  std::tm utc{};
  if (::gmtime_r(&now, &utc) != nullptr)
    std::strftime(when, sizeof(when), "%Y-%m-%dT%H:%M:%SZ", &utc);
  const std::string line = "[tnd-serve] " + name + " started " + when +
                           " (a restart appends; earlier lives stay above)\n";
  ssize_t off = 0;
  while (off < static_cast<ssize_t>(line.size())) {
    const ssize_t w = ::write(fd, line.data() + off, line.size() - static_cast<size_t>(off));
    if (w <= 0) break;
    off += w;
  }
  return fd;
}

int run_group(const GroupSpec &spec) {
  std::vector<ProcCmd> cmds;
  try {
    cmds = rank_commands(spec);
  } catch (const std::invalid_argument &e) {
    log_line(std::string("FATAL: ") + e.what());
    return kExitBadArgs;
  }
  const bool with_router = needs_router(spec);
  const std::vector<size_t> served = served_ranks(spec, cmds);
  if (with_router && spec.router.empty()) {
    log_line("FATAL: tnd-node-router not found (install the DEB, or set TND_NODE_ROUTER)");
    return kExitNotStarted;
  }
  if (with_router) {
    try {
      cmds.push_back(router_command(spec, cmds));
    } catch (const std::invalid_argument &e) {
      log_line(std::string("FATAL: ") + e.what());
      return kExitBadArgs;
    }
  }

  struct sigaction sa {};
  sa.sa_handler = on_signal;
  sigemptyset(&sa.sa_mask);
  ::sigaction(SIGTERM, &sa, nullptr);
  ::sigaction(SIGINT, &sa, nullptr);

  std::vector<pid_t> pids;
  std::vector<bool> reported(cmds.size(), false);
  auto stop_all = [&]() {
    log_line("stopping " + std::to_string(pids.size()) + " process(es)");
    for (pid_t p : pids) ::kill(-p, SIGTERM);
    // 300 polls of 100 ms = 30 s; a rank sizes its drain from the same numbers.
    for (int waited = 0; waited < tnd::stop::kSupervisorStopPolls; ++waited) {
      bool any = false;
      for (pid_t p : pids) any = any || alive(p);
      if (!any) return;
      std::this_thread::sleep_for(std::chrono::milliseconds(tnd::stop::kSupervisorStopPollMs));
    }
    log_line("grace period expired; SIGKILL to the remainder");
    for (pid_t p : pids) ::kill(-p, SIGKILL);
    for (pid_t p : pids) ::waitpid(p, nullptr, 0);
  };
  // A grandchild that outlives its rank can hold the pipe open, so the wait
  // for the last output is bounded.
  auto drain = [&]() {
    for (int i = 0; i < 50 && g_open_tees.load() > 0; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
  };

  const int groups = spec.layout == "replicas" ? 1 : spec.groups;
  const size_t n_ranks = cmds.size() - (with_router ? 1 : 0);
  log_line("mode=" + spec.layout + " group_size=" + std::to_string(spec.group_size) +
           " groups=" + std::to_string(groups) + " -> " + std::to_string(n_ranks) + " rank(s); " +
           (with_router ? "router" : "TP rank 0") + " on " + spec.host + ":" + std::to_string(spec.port));
  for (auto &c : cmds) {
    // The router starts last, so every served copy's pid is known: it stops waiting
    // at start-up for a copy whose process has exited.
    if (with_router && &c == &cmds.back()) {
      std::vector<int> up;
      for (const size_t i : served) up.push_back(pids[i]);
      set_copy_pids(c, up);
    }
    int fds[2];
    if (::pipe(fds) != 0) {
      log_line("FATAL: pipe: " + std::string(std::strerror(errno)));
      stop_all();
      return kExitNotStarted;
    }
    ::fcntl(fds[0], F_SETFD, FD_CLOEXEC);
    const int log_fd = open_process_log(c.log, c.name);
    const pid_t pid = spawn(c.argv, env_for(c), fds[1]);
    ::close(fds[1]);
    if (pid < 0) {
      log_line("FATAL: could not start " + c.name + " (" + c.argv[0] + "): " + std::strerror(errno));
      ::close(fds[0]);
      if (log_fd >= 0) ::close(log_fd);
      stop_all();
      return kExitNotStarted;
    }
    pids.push_back(pid);
    ++g_open_tees;
    std::thread(tee, fds[0], log_fd, "[" + c.name + "] ").detach();
    std::string where = c.port ? ", GPU " + c.env.at("CUDA_VISIBLE_DEVICES") + ", port " + std::to_string(c.port) : "";
    log_line("  " + c.name + where + ", pid " + std::to_string(pid) + ", log " + c.log);
  }
  const pid_t router_pid = with_router ? pids.back() : -1;
  log_line("send traffic to " + spec.host + ":" + std::to_string(spec.port));

  while (true) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    if (g_signal) {
      stop_all();
      drain();
      return kExitOk;
    }
    int live_ranks = 0;
    for (size_t i = 0; i < pids.size(); ++i) {
      if (reported[i]) continue;
      const pid_t p = pids[i];
      std::string how = "exit status unknown";
      if (alive(p, &how)) {
        if (p != router_pid) ++live_ranks;
        continue;
      }
      reported[i] = true;
      if (spec.layout == "replicas" && p != router_pid) {
        log_line(cmds[i].name + " exited (" + how + "); the router reroutes its traffic");
        continue;
      }
      // The process's own last line says why (a router that cannot bind its port
      // prints "tnd-node-router: FATAL: cannot bind ...", exit 3).
      log_line(cmds[i].name + " exited (" + how + ") -- tearing the launch down; its log: " +
               cmds[i].log);
      stop_all();
      drain();
      return kExitDied;
    }
    if (spec.layout == "replicas" && live_ranks == 0) {
      log_line("every copy has exited -- stopping the router");
      stop_all();
      drain();
      return kExitDied;
    }
  }
}

}  // namespace tnd::serve_auto
