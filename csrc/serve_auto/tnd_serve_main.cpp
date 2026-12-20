// tnd-serve: zero-flag serving. Probe the node, read the checkpoint's
// config.json, pick the model's serving profile, log every decision with its
// evidence, and start the plan: one process, or the ranks of an EP / replicas
// layout behind tnd-node-router. Replaces python/tnd/autoconfig and
// scripts/deb/tnd-serve-ep-launch (removed 2026-11-03).
//
//   tnd-serve [tnd-serve flags] [--] <tnd.serve flags>
//   tnd-serve --model deepseek-ai/DeepSeek-V4-Flash --host 0.0.0.0 --port 8000
//   tnd-serve --dry-run --model deepseek-ai/DeepSeek-V4-Flash
//   tnd-serve --layout ep --group-size 4 --groups 2 -- --model ...
//
// tnd-serve flags (everything else goes to tnd.serve):
//   --dry-run           print the plan and the commands; start nothing
//   --assume-node S     with --dry-run only: plan for a node this machine is not, S = <family>x<count>
//                       (b300, b200, h200, h100, rtx5090, rtx5080, rtx5060ti8, rtx4090, l4, a100-40,
//                       a100-80; for example b200x4 or l4x4). No GPU is probed. The benchmark harness
//                       dry-runs a contract's TND arm this way before it buys a node.
//   --layout L          single | ep | replicas | tp: skip the profile's layout
//   --group-size N      with --layout (ranks per EP or TP group, or copies)
//   --groups N          with --layout ep or tp: groups (default 1); with --layout replicas: copies,
//                       like --group-size (a copy is one GPU, so one of the two must be 1)
//
// An operator's `--tensor-parallel-size N` (or `--tp N`) among the tnd.serve flags is read as
// `--layout tp --group-size N`: tnd-serve starts all N ranks. `auto` takes the widest group of at
// most the visible GPUs that splits the model (tp_width_blocker), and says which GPUs stay idle.
//   --profile-dir DIR   serving profiles (default: $TND_SERVING_PROFILE_DIR,
//                       else <prefix>/share/tnd/serving-profiles)
//   --rank-python PATH  start ranks as `PATH -m tnd.serve` (tnd.serve passes
//                       its own interpreter when it delegates here)
//
//   --cache-dir DIR     parent of the startup, FlashInfer, Triton, Inductor and CUDA-home caches
//                       (default $QIX_CACHE_DIR, else ${XDG_CACHE_HOME:-~/.cache}/qix); every
//                       process started gets QIX_CACHE_DIR set to the resolved directory
//
// The QIX_ settings (qix_settings.h): QIX_MODEL, QIX_HOST, QIX_PORT and QIX_CACHE_DIR stand in for
// --model, --host, --port and --cache-dir when no flag gives them; QIX_ARGS adds flags before the
// command line's. A flag always wins. HF_TOKEN and HF_HOME reach every process unchanged.
//
// Env: TND_SERVE_INVOKED_AS (the command name `--help` prints; the qix-serve alias sets it),
// TND_SERVE_RANK_CMD (rank command, default `tnd-serve-launch --`),
// TND_NODE_ROUTER, TND_SERVE_LOG_DIR (default /var/log/tnd, else /tmp),
// TND_SERVE_RANK_PORT (default --port + 10000), TND_SERVE_MASTER_PORT (default
// $MASTER_PORT, else 29500), TND_ROUTE_KEY (ep and replicas router: session, the
// default, load or pending).
//
// Exit codes: the rank's own when one process is exec'd; 0 clean stop; 2 bad
// arguments, a refused plan or too few GPUs; 3 nothing started; 9 a process
// died while serving.

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <optional>
#include <sstream>
#include <vector>

#include "csrc/distributed/fd_limit.h"
#include "csrc/distributed/node_router_fds.h"
#include "csrc/plugin_host/plugin_host.h"
#include "csrc/serve_auto/launch.h"
#include "csrc/serve_auto/model_config.h"
#include "csrc/serve_auto/node_probe.h"
#include "csrc/serve_auto/proc.h"
#include "csrc/serve_auto/qix_settings.h"
#include "csrc/serve_auto/serving_profile.h"

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

namespace fs = std::filesystem;
using namespace tnd::serve_auto;

namespace {

void say(const std::string &s) { std::fprintf(stderr, "[tnd-serve] %s\n", s.c_str()); }

// `name` is the command the operator typed: `qix-serve` runs this binary through an alias
// (the qix-serve script) that sets TND_SERVE_INVOKED_AS, so its --help says qix-serve.
void usage(const std::string &name) {
  std::fprintf(stderr,
               "usage: %s [--dry-run [--assume-node <family>x<count>]] [--layout single|ep|replicas|tp --group-size N "
               "[--groups N]] [--profile-dir DIR] [--rank-python PATH] [--plugin-config FILE] [--cache-dir DIR] [--] "
               "<tnd.serve flags>\n",
               name.c_str());
}

std::string env_or(const char *name, const std::string &fallback = "") {
  const char *v = std::getenv(name);
  return (v && *v) ? std::string(v) : fallback;
}

// The text after `--` of one `auto-config:` line: the reason, then its evidence (the runs and
// numbers behind it) only with TND_AUTOCONFIG_EVIDENCE=1 (python/tnd/layout_config.py reads the
// same switch).
std::string with_evidence(const std::string &reason, const std::string &evidence) {
  if (evidence.empty() || env_or("TND_AUTOCONFIG_EVIDENCE", "0") == "0") return reason;
  return reason + "; evidence: " + evidence;
}

void say_decision(const Decision &d) {
  say("auto-config: " + d.key + " = " + d.value + " -- " + with_evidence(d.reason, d.evidence));
}

fs::path self_dir(const char *argv0) {
  std::error_code ec;
#ifdef __APPLE__
  char buf[4096];
  uint32_t size = sizeof(buf);
  if (_NSGetExecutablePath(buf, &size) == 0) {
    auto p = fs::canonical(buf, ec);
    if (!ec) return p.parent_path();
  }
#else
  auto p = fs::canonical("/proc/self/exe", ec);
  if (!ec) return p.parent_path();
#endif
  auto q = fs::canonical(argv0, ec);
  return ec ? fs::path() : q.parent_path();
}

std::string profile_dir(const std::string &flag, const fs::path &self) {
  std::vector<std::string> cands;
  if (!flag.empty()) return flag;
  if (const std::string e = env_or("TND_SERVING_PROFILE_DIR"); !e.empty()) return e;
  if (!self.empty()) cands.push_back((self.parent_path() / "share" / "tnd" / "serving-profiles").string());
  cands.push_back("/usr/share/tnd/serving-profiles");
#ifdef TND_SERVE_PROFILE_SOURCE_DIR
  cands.push_back(TND_SERVE_PROFILE_SOURCE_DIR);
#endif
  std::error_code ec;
  for (const auto &c : cands)
    if (fs::is_directory(c, ec)) return c;
  return "";
}

std::vector<std::string> split_ws(const std::string &s) {
  std::istringstream ss(s);
  std::vector<std::string> out;
  std::string t;
  while (ss >> t) out.push_back(t);
  return out;
}

std::vector<std::string> rank_command(const std::string &rank_python, const fs::path &self) {
  if (const std::string e = env_or("TND_SERVE_RANK_CMD"); !e.empty()) return split_ws(e);
  if (!rank_python.empty()) return {rank_python, "-m", "tnd.serve"};
  // The launcher installed beside this binary comes first. pip puts both in
  // <venv>/bin, and a venv that was never activated is not on PATH: without this
  // the ranks started as the system `python3`, which has another torch or no tnd.
  if (!self.empty()) {
    if (const std::string beside = which((self / "tnd-serve-launch").string()); !beside.empty())
      return {beside, "--"};
  }
  if (!which("tnd-serve-launch").empty()) return {"tnd-serve-launch", "--"};
  say("WARN: tnd-serve-launch is not beside tnd-serve or on PATH; ranks start as `python3 -m tnd.serve` "
      "(no tnd-cuda-env, no C++ core check)");
  return {"python3", "-m", "tnd.serve"};
}

std::string find_router(const fs::path &self) {
  if (const std::string e = env_or("TND_NODE_ROUTER"); !e.empty()) return which(e);
  if (std::string p = which("tnd-node-router"); !p.empty()) return p;
  if (!self.empty()) return which((self / "tnd-node-router").string());
  return "";
}

std::string log_dir() {
  if (const std::string e = env_or("TND_SERVE_LOG_DIR"); !e.empty()) return e;
  std::error_code ec;
  fs::create_directories("/var/log/tnd", ec);
  if (!ec && ::access("/var/log/tnd", W_OK) == 0) return "/var/log/tnd";
  return "/tmp";
}

int parse_int(const std::string &s, const char *what) {
  char *end = nullptr;
  errno = 0;
  const long v = std::strtol(s.c_str(), &end, 10);
  if (s.empty() || *end != '\0' || errno != 0 || v < 1 || v > 65535) {
    say(std::string("FATAL: ") + what + " must be a positive integer (got '" + s + "')");
    std::exit(kExitBadArgs);
  }
  return static_cast<int>(v);
}

std::string join(const std::vector<std::string> &v) {
  std::string out;
  for (const auto &s : v) out += (out.empty() ? "" : " ") + s;
  return out;
}

[[noreturn]] void exec_single(const std::vector<std::string> &rank_cmd, std::vector<std::string> args,
                              const std::map<std::string, std::string> &env, bool dry_run) {
  std::vector<std::string> argv = rank_cmd;
  argv.insert(argv.end(), args.begin(), args.end());
  std::map<std::string, std::string> set = env;
  set["TND_AUTOCONFIG_CHILD"] = "1";
  // Only the flags this launch's plan added; never a value inherited from the caller's shell.
  if (!set.count("TND_AUTOCONFIG_ARGS")) set["TND_AUTOCONFIG_ARGS"] = "";
  // A world of 1 is no layout (D4 of review-2026-11-10-autoconfig-optimality): the rank does
  // not inherit it, so it wires neither the EP convoy nor the EP dispatcher. TND_EP_WORLD1=1
  // keeps it for one-process rigs.
  const char *keep = std::getenv("TND_EP_WORLD1");
  std::vector<std::string> drop =
      (keep && std::string(keep) == "1") ? std::vector<std::string>{}
                                         : trivial_layout_env([](const char *n) { return std::getenv(n); });
  for (const auto &name : drop) say("auto-config: " + name + " (a world of 1) is not passed to the rank");
  // The layout variables describe THIS launch (launch.h). A value inherited from the caller's
  // shell, on a path whose plan set none (--no-auto-config, layout flags, no --model), is not
  // passed on: the rank reads its layout from its EP / TP world instead.
  for (const auto &name : kServeLayoutEnvNames)
    if (!set.count(name) && std::getenv(name.c_str())) drop.push_back(name);
  if (dry_run) {
    std::string e;
    for (const auto &[k, v] : set) e += k + "=" + v + " ";
    for (const auto &name : drop) e += "-u " + name + " ";
    std::printf("%s%s\n", e.c_str(), join(argv).c_str());
    std::exit(kExitOk);
  }
  say("exec " + join(argv));
  std::fflush(stderr);
  std::vector<std::string> child_env = merged_env(set);
  child_env.erase(std::remove_if(child_env.begin(), child_env.end(),
                                 [&](const std::string &kv) {
                                   const std::string key = kv.substr(0, kv.find('='));
                                   return std::find(drop.begin(), drop.end(), key) != drop.end();
                                 }),
                  child_env.end());
  exec_replace(argv, child_env);
  say("FATAL: could not exec " + argv[0] + ": " + std::strerror(errno));
  std::exit(kExitNotStarted);
}

}  // namespace

int main(int argc, char **argv) {
  // Every rank and the router start from here and inherit the limit. A Vast
  // container gave 1,024 open files; the router needs two per stream
  // (csrc/distributed/fd_limit.h).
  // The auto-config line below reports this raise (node_router_fds.h).
  const auto early_files = tnd::distributed::raise_open_file_limit();
  bool dry_run = false;
  std::string layout, profile_flag, rank_python, assume_node, plugin_config;
  int group_size = 0, groups = 1;
  std::vector<std::string> fwd;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&](const char *name) -> std::string {
      if (i + 1 >= argc) {
        say(std::string("FATAL: ") + name + " needs a value");
        std::exit(kExitBadArgs);
      }
      return argv[++i];
    };
    if (a == "--") {
      for (++i; i < argc; ++i) fwd.push_back(argv[i]);
      break;
    }
    if (a == "-h" || a == "--help") {
      const char *as = std::getenv("TND_SERVE_INVOKED_AS");
      usage((as && *as) ? as : fs::path(argv[0]).filename().string());
      return kExitOk;
    }
    if (a == "--dry-run") dry_run = true;
    else if (a == "--layout") layout = value("--layout");
    else if (a == "--group-size") group_size = parse_int(value("--group-size"), "--group-size");
    else if (a == "--groups") groups = parse_int(value("--groups"), "--groups");
    else if (a == "--profile-dir") profile_flag = value("--profile-dir");
    else if (a == "--rank-python") rank_python = value("--rank-python");
    else if (a == "--assume-node") assume_node = value("--assume-node");
    else if (a == "--plugin-config") plugin_config = value("--plugin-config");
    else fwd.push_back(a);
  }
  // The alias's name is for --help only; the ranks and the router do not inherit it.
  ::unsetenv("TND_SERVE_INVOKED_AS");
  // `python -m tnd.serve --plugin-config F` hands its argv over after `--`: take the flag
  // from there too. The ranks get the file through TND_PLUGIN_CONFIG, never the flag.
  for (size_t i = 0; i < fwd.size(); ++i) {
    if (fwd[i] == "--plugin-config" && i + 1 < fwd.size()) {
      plugin_config = fwd[i + 1];
      fwd.erase(fwd.begin() + static_cast<long>(i), fwd.begin() + static_cast<long>(i) + 2);
      --i;
    } else if (fwd[i].rfind("--plugin-config=", 0) == 0) {
      plugin_config = fwd[i].substr(std::strlen("--plugin-config="));
      fwd.erase(fwd.begin() + static_cast<long>(i));
      --i;
    }
  }
  if (!assume_node.empty() && !dry_run) {
    say("FATAL: --assume-node describes a node this machine is not, so it needs --dry-run");
    return kExitBadArgs;
  }
  // The QIX_ settings (qix_settings.h), before anything reads fwd: every branch below (the dry run,
  // --no-auto-config, an operator's layout, the plan) then sees the same flags, and every process
  // started gets the cache variables. A flag on the command line wins over the environment.
  std::map<std::string, std::string> settings_env;
  {
    const auto getenv_fn = [](const char *n) -> const char * { return std::getenv(n); };
    const QixSettings qs = resolve_qix_settings(fwd, getenv_fn);
    if (!qs.error.empty()) {
      say("FATAL: " + qs.error);
      return kExitBadArgs;
    }
    for (const auto &line : qix_settings_lines(qs, getenv_fn)) say(line);
    fwd = qs.argv;
    settings_env = qs.env;
    if (!dry_run) {
      std::error_code ec;
      fs::create_directories(qs.cache_dir, ec);
      if (ec) say("WARN: cache-dir " + qs.cache_dir + " could not be created: " + ec.message());
    }
  }

  {
    // Every process this launcher starts (the copies, tnd-node-router) inherits the raised soft
    // limit. The router is the largest holder: two sockets per in-flight request, up to its worker
    // pool. Each process raises its own limit again at start, for a launch that skips tnd-serve.
    // raise_open_file_limit() at the top of main() took the soft limit to min(hard, 2^20); this
    // takes any rest of the hard limit (macOS: OPEN_MAX) and is a no-op when the first reached it.
    // The line reports the limit found at start, not the one after the first raise.
    auto files = tnd::distributed::raise_open_files_to_hard();
    if (early_files.before > 0) files.before = early_files.before;
    std::string warning;
    say(tnd::distributed::open_files_line(files, tnd::distributed::kNodeRouterHttpThreads, 2,
                                          /*headroom: listen + stdio=*/4, &warning));
    if (!warning.empty()) say(warning);
  }

  const fs::path self = self_dir(argv[0]);
  const std::vector<std::string> rank_cmd = rank_command(rank_python, self);

  // Plugins (the plugin host, csrc/plugin_host/; ABI in include/tnd/plugin/).
  // Before every exec branch, so a fatal plugin config stops a --no-auto-config launch too.
  // The launcher runs MODEL_SOURCE only; it prints the whole table, and each rank and the
  // router resolve their own kinds. With no config this is one getenv and no file read.
  std::map<std::string, std::string> plugin_env = settings_env;
  {
    char why[1024];
    const int rc = tnd_ph_load(TND_PH_ROLE_LAUNCHER, plugin_config.empty() ? nullptr : plugin_config.c_str(),
                               why, sizeof why);
    const size_t need = tnd_ph_table(nullptr, 0);
    std::string table(need + 1, '\0');
    tnd_ph_table(&table[0], table.size());
    table.resize(need);
    std::istringstream lines(table);
    for (std::string line; std::getline(lines, line);) say(line);
    if (rc == TND_PH_FATAL) {
      say(std::string("FATAL: ") + why);
      return kExitBadArgs;
    }
    if (const char *path = tnd_ph_config_path(plugin_config.empty() ? nullptr : plugin_config.c_str())) {
      // The ranks and the router load the same file, by its absolute path, whatever their cwd.
      std::error_code ec;
      const fs::path real = fs::canonical(path, ec);
      const std::string abs = ec ? std::string(path) : real.string();
      ::setenv("TND_PLUGIN_CONFIG", abs.c_str(), 1);
      plugin_env["TND_PLUGIN_CONFIG"] = abs;
    }
  }

  if (has_flag(fwd, "--no-auto-config")) {
    say("auto-config: off (--no-auto-config); layout unchanged");
    exec_single(rank_cmd, fwd, plugin_env, dry_run);
  }
  if (!layout.empty() && layout != "single" && layout != "ep" && layout != "replicas" && layout != "tp") {
    say("FATAL: --layout must be single, ep, replicas or tp (got '" + layout + "')");
    return kExitBadArgs;
  }
  // An operator's --tensor-parallel-size starts the whole group here (launch.h, operator_tp_group).
  bool tp_auto = false;
  {
    std::string why;
    const auto tp = operator_tp_group(fwd, [](const char *n) { return std::getenv(n); }, &why);
    if (!why.empty()) {
      say("FATAL: " + why);
      return kExitBadArgs;
    }
    if (tp) {
      if (!layout.empty()) {
        say("FATAL: --layout and --tensor-parallel-size both set the layout; pass one");
        return kExitBadArgs;
      }
      layout = "tp";
      group_size = *tp;
      tp_auto = *tp == 0;
      fwd = strip_tp_size_flags(fwd);
      say("auto-config: --tensor-parallel-size " + (tp_auto ? std::string("auto") : std::to_string(*tp)) +
          " -> layout tp: tnd-serve starts every rank of the group");
    }
  }
  if (const auto chosen = layout_chosen_by_operator(fwd, [](const char *n) { return std::getenv(n); })) {
    if (!layout.empty()) {
      say("FATAL: --layout and " + *chosen + " both set the layout; pass one");
      return kExitBadArgs;
    }
    say("auto-config: layout left as set (" + *chosen + ")");
    exec_single(rank_cmd, fwd, plugin_env, dry_run);
  }

  ServingPlan plan;
  NodeProbe node;
  std::optional<std::vector<GpuInfo>> machine;
  if (!assume_node.empty()) {
    std::string why;
    auto assumed = assumed_node(assume_node, &why);
    if (!assumed) {
      say("FATAL: " + why);
      return kExitBadArgs;
    }
    node = *assumed;
    machine = node.gpus;
    say("auto-config: node assumed from --assume-node " + assume_node + "; no GPU was probed");
  } else {
    node = probe_node(&machine);
  }

  if (!layout.empty()) {
    // A replicas copy is one GPU: the copy count is --group-size N, or --groups N with
    // --group-size 1 (or none). Both above 1 asks for multi-GPU copies, which no launch starts.
    if (layout == "replicas" && group_size > 1 && groups > 1) {
      say("FATAL: --layout replicas starts one-GPU copies; give the copy count as --group-size N or "
          "--groups N, not both above 1 (got --group-size " + std::to_string(group_size) + " --groups " +
          std::to_string(groups) + ")");
      return kExitBadArgs;
    }
    if (layout == "replicas" && group_size < 1 && groups > 1) group_size = 1;
    if (layout != "single" && group_size < 1 && !tp_auto) {
      say("FATAL: --layout " + layout + " needs --group-size");
      return kExitBadArgs;
    }
    // The layout is the operator's; the per-process settings still come from the model's
    // profile, from its rule for one process of that layout (resolve_operator_layout). A
    // missing profile directory or config.json leaves the settings empty, never fails the launch.
    std::vector<ServingProfile> profiles;
    ModelFacts facts;
    if (const auto model = flag_value(fwd, "--model")) {
      const ConfigRead cfg = read_model_config(*model, flag_value(fwd, "--model-revision").value_or(""));
      facts = facts_from_config(*model, cfg.config ? &*cfg.config : nullptr);
      if (const std::string dir = profile_dir(profile_flag, self); !dir.empty()) {
        try {
          profiles = load_profiles(dir);
        } catch (const std::exception &e) {
          say(std::string("WARN: ") + e.what() + "; --layout runs without profile settings");
        }
      }
      say("auto-config: model " + *model + " (config.json: " + cfg.source + ")");
    }
    if (tp_auto) {
      // RT-5: the widest group that splits the model, not every visible GPU (3 GPUs split no
      // supported model's 32 or 28 heads).
      group_size = largest_tp_width(node.gpu_count(), facts);
      const int idle = node.gpu_count() - group_size;
      say("auto-config: --tensor-parallel-size auto = " + std::to_string(group_size) + " of " +
          std::to_string(node.gpu_count()) + " visible GPU(s)" +
          (idle > 0 ? "; " + std::to_string(idle) + " GPU(s) idle: no wider group splits " +
                          facts.model + "'s heads, KV heads and intermediate size"
                    : std::string()));
      if (group_size < 2) {
        say("FATAL: --tensor-parallel-size auto: no group of 2 or more of the " +
            std::to_string(node.gpu_count()) + " visible GPU(s) splits " + facts.model);
        return kExitBadArgs;
      }
    }
    plan = resolve_operator_layout(profiles, node, facts, layout, group_size, groups);
  } else {
    const auto model = flag_value(fwd, "--model");
    if (!model) {
      say("auto-config: no --model; nothing to resolve");
      exec_single(rank_cmd, fwd, plugin_env, dry_run);
    }
    // A configured model source opens the model before its first read (A15): the launcher
    // reads config.json from the root it returns. A failure stops start-up.
    const std::string revision = flag_value(fwd, "--model-revision").value_or("");
    char root[4096], why[1024];
    const int opened = tnd_ph_model_open(model->c_str(), revision.c_str(), root, sizeof root, why, sizeof why);
    if (opened == TND_PH_FATAL) {
      say(std::string("FATAL: ") + why);
      return kExitBadArgs;
    }
    ConfigRead cfg;
    if (opened == TND_PH_OPENED) {
      say("model source: opened " + *model + (revision.empty() ? "" : " (revision " + revision + ")") +
          " -> " + root);
      cfg = read_model_config(root, "");
      if (!cfg.config) {
        say("FATAL: model source root " + std::string(root) + " has no readable config.json (" +
            cfg.source + "); a configured model source has no fallback");
        return kExitBadArgs;
      }
    } else {
      cfg = read_model_config(*model, revision);
    }
    ModelFacts facts = facts_from_config(*model, cfg.config ? &*cfg.config : nullptr);
    // How the rank will hold the weights and KV: the pre-load fit check prices them this way.
    facts.load = load_options_from(fwd, [](const char *n) { return std::getenv(n); });
    const std::string dir = profile_dir(profile_flag, self);
    if (dir.empty()) {
      say("FATAL: no serving-profile directory (--profile-dir, $TND_SERVING_PROFILE_DIR, "
          "<prefix>/share/tnd/serving-profiles, /usr/share/tnd/serving-profiles)");
      return kExitBadArgs;
    }
    std::vector<ServingProfile> profiles;
    try {
      profiles = load_profiles(dir);
    } catch (const std::exception &e) {
      say(std::string("FATAL: ") + e.what());
      return kExitBadArgs;
    }
    plan = resolve_plan(profiles, node, facts);
    say("auto-config: model " + *model + " -> profile " + plan.profile + " (config.json: " +
        cfg.source + "; " + std::to_string(profiles.size()) + " profile(s) in " + dir + ")");
  }
  say("auto-config: node " + node.describe());
  for (const auto &d : plan.decisions) say_decision(d);
  if (plan.refusal) {
    say("auto-config: refused -- " + with_evidence(*plan.refusal, plan.refusal_evidence));
    return kExitBadArgs;
  }
  // The public port binds loopback unless --host says otherwise.
  if (const std::string host = flag_value(fwd, "--host").value_or("127.0.0.1");
      host == "localhost" || host == "::1" || host.rfind("127.", 0) == 0)
    say("listening on loopback (" + host + ") only; pass --host 0.0.0.0 to listen on every "
        "interface");
  std::vector<std::string> overrides;
  if (!plan.needs_group_launch()) {
    auto args = with_plan_args(fwd, plan.args, &overrides);
    for (const auto &o : overrides) say("auto-config: override " + o);
    auto env = plan.env;
    env.insert(plugin_env.begin(), plugin_env.end());
    env["TND_AUTOCONFIG_ARGS"] = added_plan_arg_names(fwd, plan.args);
    for (const auto &[k, v] : serve_layout_env("single", 1, node.gpu_family())) env[k] = v;
    exec_single(rank_cmd, args, env, dry_run);
  }

  GroupSpec spec;
  spec.layout = plan.layout;
  spec.group_size = plan.group_size;
  spec.groups = plan.groups;
  spec.host = flag_value(fwd, "--host").value_or("127.0.0.1");
  spec.port = parse_int(flag_value(fwd, "--port").value_or("8000"), "--port");
  spec.serve_args = with_plan_args(strip_bind_flags(fwd), plan.args, &overrides);
  for (const auto &o : overrides) say("auto-config: override " + o);
  spec.rank_cmd = rank_cmd;
  spec.router = find_router(self);
  spec.log_dir = log_dir();
  spec.rank_port = parse_int(env_or("TND_SERVE_RANK_PORT", std::to_string(spec.port + 10000)),
                             "TND_SERVE_RANK_PORT");
  spec.master_port = parse_int(env_or("TND_SERVE_MASTER_PORT", env_or("MASTER_PORT", "29500")),
                               "TND_SERVE_MASTER_PORT");
  spec.gpu_ids = visible_gpu_ids(assume_node.empty() ? std::getenv("CUDA_VISIBLE_DEVICES") : nullptr,
                                 machine ? static_cast<int>(machine->size()) : 0);
  spec.env = plan.env;
  spec.env.insert(plugin_env.begin(), plugin_env.end());
  spec.env["TND_AUTOCONFIG_ARGS"] = added_plan_arg_names(strip_bind_flags(fwd), plan.args);
  // rank_commands adds TND_SERVE_LAYOUT and TND_SERVE_RANKS per rank; the family is the node's.
  for (const auto &[k, v] : serve_layout_env(plan.layout, plan.gpus_used(), node.gpu_family()))
    if (k == kServeGpuFamilyEnv) spec.env[k] = v;
  if (needs_router(spec)) {
    const std::string key_env = env_or("TND_ROUTE_KEY");
    const Decision rk = route_key_decision(spec.layout, key_env.empty() ? nullptr : key_env.c_str());
    spec.route_key = rk.value;
    say_decision(rk);
  }

  if (dry_run) {
    if (spec.router.empty()) spec.router = "<tnd-node-router: not found>";
    try {
      auto ranks = rank_commands(spec);
      if (needs_router(spec)) ranks.push_back(router_command(spec, ranks));
      for (const auto &c : ranks) {
        std::string e;
        for (const auto &[k, v] : c.env) e += k + "=" + v + " ";
        for (const auto &u : c.unset) e += "-u " + u + " ";
        std::printf("%s%s\n", e.c_str(), join(c.argv).c_str());
      }
    } catch (const std::invalid_argument &e) {
      say(std::string("FATAL: ") + e.what());
      return kExitBadArgs;
    }
    return kExitOk;
  }
  return run_group(spec);
}
