#pragma once

// What `tnd-serve` starts once a plan is resolved, and the supervisor that keeps
// a multi-GPU plan running.
//
// single    exec the rank command in place (one process, the operator's
//           --host/--port).
// ep        GROUPS expert-parallel groups of GROUP_SIZE ranks. Rank r of group
//           g runs on GPU g*GROUP_SIZE+r with --expert-parallel-size,
//           --ep-rank and its group's rendezvous port family. One dead rank
//           takes its group's collectives with it, so ANY exit ends the launch
//           (exit 9) and the router runs with --on-dead fail.
// replicas  GROUP_SIZE independent one-GPU copies, each with its own port
//           family and no EP env. A dead copy is routed around (--on-dead
//           reroute); the launch ends when the router or the last copy exits.
// tp        GROUPS tensor-parallel groups of GROUP_SIZE ranks. Every rank of
//           group g sees the group's GPUs (CUDA_VISIBLE_DEVICES lists them all)
//           and binds GPU r of them, with --tensor-parallel-size, --tp-rank and
//           its group's rendezvous port family. Rank 0 schedules and serves
//           HTTP; ranks 1.. replay its steps (python/tnd/_tp_runner.py). One
//           group: rank 0 binds the operator's --host/--port and no router
//           runs. Two or more: each group's rank 0 is one upstream of the router
//           (--on-dead fail). Any exit ends the launch (exit 9): a group that
//           lost a rank hangs in its next collective. This is what
//           scripts/deb/tnd-serve-tp-launch does for one group, in C++.
// With a router the route key is TND_ROUTE_KEY: session (the default), load
// or pending.
//
// The request path is C++ end to end: tnd-node-router in front, each rank's
// _tnd_server.Server behind it. Ranks bind 127.0.0.1; the router binds the
// operator's --host/--port. Every rank carries TND_AUTOCONFIG_CHILD=1 so it
// never resolves a layout of its own. Each child's output goes to its log file
// and, prefixed with its name, to this process's stderr.

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "csrc/serve_auto/serve_plan.h"

namespace tnd::serve_auto {

// Flags and env vars that mean "the operator, or a launcher, already chose the
// multi-GPU layout". When any is present the layout is left alone.
extern const std::vector<std::string> kLayoutFlags;
extern const std::vector<std::string> kLayoutEnv;

// The value of `--flag V` or `--flag=V` in argv, or nullopt.
std::optional<std::string> flag_value(const std::vector<std::string> &argv, const std::string &flag);
bool has_flag(const std::vector<std::string> &argv, const std::string &flag);

// The flag or env var that already fixes the layout, or nullopt. A world of 1 and a rank of 0
// (`--expert-parallel-size 1`, `TND_EP_WORLD_SIZE=1`, `TND_EP_RANK=0`, the TP twins) fix
// nothing: one process on one GPU is what the profile plans anyway, so the profile still applies.
std::optional<std::string> layout_chosen_by_operator(
    const std::vector<std::string> &argv, const std::function<const char *(const char *)> &getenv_fn);

// Layout env vars set to a world of 1 / a rank of 0 (see above). The process `tnd-serve` starts
// does not inherit them, so neither the EP convoy nor the EP dispatcher wires a world of 1.
std::vector<std::string> trivial_layout_env(const std::function<const char *(const char *)> &getenv_fn);

// argv without --host/--port (either form).
std::vector<std::string> strip_bind_flags(const std::vector<std::string> &argv);

// An operator's `--tensor-parallel-size N` / `--tp N` (N > 1, or `auto` -> 0) on a launch that is
// not already one rank of a group (no --tp-rank, --tp-master-port, TND_TP_RANK, TND_TP_WORLD_SIZE,
// TND_DISTRIBUTED_MANIFEST or TND_AUTOCONFIG_CHILD). tnd-serve starts every rank of such a group
// itself (the `tp` layout). Before 2026-12-16 it exec'd one process with the flag, and that rank 0
// waited for ranks nobody started. nullopt: no such flag, or a bad value (`error` says which).
std::optional<int> operator_tp_group(const std::vector<std::string> &argv,
                                     const std::function<const char *(const char *)> &getenv_fn,
                                     std::string *error);
// argv without --tensor-parallel-size / --tp (either form); the `tp` layout adds its own.
std::vector<std::string> strip_tp_size_flags(const std::vector<std::string> &argv);

// argv plus `--flag value` for each planned arg the operator did not set.
// Each kept operator value is described in `overrides`.
std::vector<std::string> with_plan_args(const std::vector<std::string> &argv,
                                        const std::map<std::string, std::string> &plan_args,
                                        std::vector<std::string> *overrides);

// The names (no "--") of the planned args `with_plan_args` adds to argv, comma-joined: the
// value of TND_AUTOCONFIG_ARGS on every process tnd-serve starts. `tnd.serve` reads it to tell
// a value the plan chose from one the operator set (an operator's --gpu-memory-utilization
// caps the KV pool's growth; the plan's does not:).
std::string added_plan_arg_names(const std::vector<std::string> &argv,
                                 const std::map<std::string, std::string> &plan_args);

struct GroupSpec {
  std::string layout;  // ep | replicas | tp
  int group_size = 1;
  int groups = 1;
  std::string host = "127.0.0.1";
  int port = 8000;
  std::vector<std::string> serve_args;  // bind flags already stripped
  std::vector<std::string> rank_cmd;    // e.g. {"tnd-serve-launch", "--"}
  std::string router;                   // path to tnd-node-router
  std::string log_dir;
  int rank_port = 18000;   // first rank's loopback port
  int master_port = 29500; // first group's (or copy's) rendezvous family
  std::vector<std::string> gpu_ids;
  std::map<std::string, std::string> env;  // the plan's env, on every rank
  std::string route_key = "session";       // session | load | pending
};

struct ProcCmd {
  std::string name;
  std::vector<std::string> argv;
  std::map<std::string, std::string> env;
  std::vector<std::string> unset;
  std::string log;
  int port = 0;
};

// Pure: the commands a GroupSpec starts, ranks first. Throws
// std::invalid_argument on a malformed spec, too few GPUs, or an ep route key
// other than session or load.
std::vector<ProcCmd> rank_commands(const GroupSpec &spec);
// False only for one TP group, whose rank 0 binds the public address itself.
bool needs_router(const GroupSpec &spec);
// Indices into `ranks` of the processes that serve HTTP: every rank, or rank 0 of each TP group.
std::vector<size_t> served_ranks(const GroupSpec &spec, const std::vector<ProcCmd> &ranks);
// Throws std::invalid_argument when the spec needs no router (one TP group).
ProcCmd router_command(const GroupSpec &spec, const std::vector<ProcCmd> &ranks);

// What every process tnd-serve starts learns about its layout (python/tnd/layout_config.py).
// A replica copy and a one-GPU server both run an EP world of 1, so the rank cannot tell them
// apart without being told; the per-layout settings (early collect, the host tier's pin policy,
// the share of --expected-sessions one process holds) differ between them.
//   TND_SERVE_LAYOUT      single | replicas | ep
//   TND_SERVE_RANKS       the server processes behind the router that share the clients'
//                         sessions: every rank of every EP group, or every copy; 1 for single
//   TND_SERVE_GPU_FAMILY  the family tnd-serve probed (b300, b200, h200, h100, other)
constexpr const char *kServeLayoutEnv = "TND_SERVE_LAYOUT";
constexpr const char *kServeRanksEnv = "TND_SERVE_RANKS";
constexpr const char *kServeGpuFamilyEnv = "TND_SERVE_GPU_FAMILY";
extern const std::vector<std::string> kServeLayoutEnvNames;

// The three variables above for one process of `layout` among `ranks`.
std::map<std::string, std::string> serve_layout_env(const std::string &layout, int ranks,
                                                    const std::string &gpu_family);

// The router's route key for `layout` ("ep" or "replicas") and the reason it is logged with.
// `env_value` is TND_ROUTE_KEY (null or empty: not set). The value is checked by router_command.
Decision route_key_decision(const std::string &layout, const char *env_value);

// The router's environment variable for the copies' process ids, and the call
// that sets it on the router command once the ranks are started (their pids in
// rank order). With it, the router's start-up gate does not wait for a copy
// whose process has exited; the router answers 503 until every other copy is UP.
constexpr const char *kCopyPidsEnv = "TND_NODE_ROUTER_COPY_PIDS";
void set_copy_pids(ProcCmd &router, const std::vector<int> &pids);

// Open one process's log file (`ProcCmd::log`) for appending and write a start line
// naming the process and the wall-clock time. Returns the fd, or -1.
//
// APPEND, NOT TRUNCATE. A benchmark kit that restarts `tnd-serve` after a dead copy
// reuses TND_SERVE_LOG_DIR. A truncating open cut the earlier life out of every log:
// on 4x B300 (2026-11-24, arm tnd_rep4_fix) the restart left router.log with its 16
// start-up lines and none of the 3,568 "done copy=" lines of the life that crashed,
// and server_copy0.log without the crash.
int open_process_log(const std::string &path, const std::string &name);

// Start the ranks and the router and supervise them until a signal (exit 0) or
// a death the layout cannot survive (exit 9). 2: bad spec or too few GPUs;
// 3: a process could not be started.
int run_group(const GroupSpec &spec);

// Exit codes, shared with tnd_serve_main.cpp.
constexpr int kExitOk = 0;
constexpr int kExitBadArgs = 2;
constexpr int kExitNotStarted = 3;
constexpr int kExitDied = 9;

}  // namespace tnd::serve_auto
