// The plugin host (csrc/plugin_host; MODEL_SOURCE fails closed).
//
// Each test writes a config into a private directory under the build tree, loads
// it with tnd_ph_load, and reads the provider table back. The fixture plugins are
// tests/plugins/fixture_plugin.c, built once per mode into TND_TEST_PLUGIN_DIR.
#include <gtest/gtest.h>
#include <dlfcn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <iterator>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "csrc/plugin_host/events.h"
#include "csrc/plugin_host/host_internal.h"
#include "csrc/plugin_host/plugin_host.h"
#include "tnd/plugin/plugin.h"

namespace {

std::string fx(const char *mode) { return std::string(TND_TEST_PLUGIN_DIR) + "/libtnd_fx_" + mode + ".so"; }

// A library the test keeps mapped, so its counters outlive the host's dlclose.
struct Held {
  explicit Held(const std::string &path) : h(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {}
  ~Held() {
    if (h) dlclose(h);
  }
  template <class F> F fn(const char *name) const { return reinterpret_cast<F>(dlsym(h, name)); }
  void *h;
};

// The launcher contract: a start-up that tnd_ph_load or
// tnd_ph_model_open refuses ends the process with this code as its exit status.
// Four programs call the host: tnd-serve (tnd_serve_main.cpp: tnd_ph_load and
// tnd_ph_model_open), tnd-node-router (node_router_main.cpp: tnd_ph_load), the
// Python rank loader (python/tnd/_plugins.py) and the gate's replay. This file
// checks the replay (AGroupWritableConfigEndsTheReplayWithExitStatus2);
// tests/test_plugin_launcher.cpp checks the exit 2 on tnd-serve.
static_assert(TND_PH_FATAL == 2, "a refused start-up exits 2: the launcher returns TND_PH_FATAL");

// Runs a shell command and returns its exit status, or -1 when it did not exit.
int exit_status(const std::string &cmd) {
  const int rc = std::system(cmd.c_str());
  return WIFEXITED(rc) ? WEXITSTATUS(rc) : -1;
}

class PluginHost : public ::testing::Test {
 protected:
  void SetUp() override {
    tnd_ph_reset_for_test();
    unsetenv("TND_PLUGIN_CONFIG");
    dir_ = std::string(TND_TEST_PLUGIN_DIR) + "/cfg-" + std::to_string(::getpid()) + "-" +
           ::testing::UnitTest::GetInstance()->current_test_info()->name();
    ::mkdir(dir_.c_str(), 0700);
  }
  void TearDown() override { tnd_ph_reset_for_test(); }

  // A real directory for a fixture model source to return: tnd_ph_model_open
  // accepts only a root that exists. The canonical path.
  std::string model_root() {
    const std::string d = dir_ + "/model";
    ::mkdir(d.c_str(), 0700);
    char real[PATH_MAX];
    return ::realpath(d.c_str(), real) != nullptr ? std::string(real) : d;
  }
  std::string write_config(const std::string &body) {
    const std::string p = dir_ + "/plugins.json";
    std::ofstream(p) << body;
    return p;
  }
  static std::string entry(const std::string &name, const std::string &path,
                           const std::string &kinds, const std::string &extra = "") {
    return "{\"name\":\"" + name + "\",\"path\":\"" + path + "\",\"kinds\":[" + kinds + "]" +
           extra + "}";
  }
  int load(uint32_t role, const std::string &cfg_body) {
    const std::string p = write_config(cfg_body);
    return tnd_ph_load(role, p.c_str(), why_, sizeof why_);
  }
  static std::string table() {
    char buf[16384];
    tnd_ph_table(buf, sizeof buf);
    return buf;
  }

  std::string dir_;
  char why_[1024] = {0};  // the config error names its path twice; 512 cut a long checkout path short
};

TEST_F(PluginHost, NoConfigIsSixteenBuiltinsAndNoFileOrDlopen) {
  ASSERT_EQ(tnd_ph_load(TND_PH_ROLE_RANK, nullptr, why_, sizeof why_), TND_PH_OK);
  const std::string t = table();
  EXPECT_NE(t.find("plugins: none configured"), std::string::npos) << t;
  for (const char *k : {"tuning", "kernels", "allocator", "comm", "routing", "fused_block",
                        "control", "admission", "events", "model_source", "token_policy",
                        "stream_filter", "kv_lifecycle", "channel_security", "scheduling",
                        "kv_tier"})
    EXPECT_NE(t.find(std::string("provider ") + k + " = builtin." + k + " -- in-engine"),
              std::string::npos)
        << k << "\n" << t;
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_DLOPENS), 0u);
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_CONFIG_READS), 0u);
  for (uint32_t k = TND_KIND_TUNING; k <= TND_KIND_KV_TIER; ++k)
    EXPECT_EQ(tnd_ph_provider(k, nullptr), nullptr);
  char root[256];
  EXPECT_EQ(tnd_ph_model_open("org/model", "", root, sizeof root, why_, sizeof why_), TND_PH_OK);
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_PROVIDER_CALLS), 0u);
}

TEST_F(PluginHost, TheEnvironmentVariableNamesTheConfig) {
  const std::string p = write_config("{\"version\":1,\"plugins\":[" +
                                     entry("fx", fx("kernels"), "\"kernels\"") + "]}");
  setenv("TND_PLUGIN_CONFIG", p.c_str(), 1);
  ASSERT_EQ(tnd_ph_load(TND_PH_ROLE_RANK, nullptr, why_, sizeof why_), TND_PH_OK) << why_;
  EXPECT_NE(tnd_ph_provider(TND_KIND_KERNELS, nullptr), nullptr);
  EXPECT_NE(table().find("provider kernels = fx.kernels 1.0.0"), std::string::npos) << table();
  EXPECT_NE(table().find("not called in this build"), std::string::npos);
}

TEST_F(PluginHost, AnAbiMismatchKeepsTheBuiltinAndSaysWhy) {
  ASSERT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" +
                                       entry("fx", fx("abi2"), "\"kernels\"") + "]}"),
            TND_PH_OK)
      << why_;
  EXPECT_EQ(tnd_ph_provider(TND_KIND_KERNELS, nullptr), nullptr);
  const std::string t = table();
  EXPECT_NE(t.find("refused fx"), std::string::npos) << t;
  EXPECT_NE(t.find("abi_major 2, this engine reads 1"), std::string::npos) << t;
  EXPECT_NE(t.find("builtin.kernels runs"), std::string::npos) << t;
}

TEST_F(PluginHost, TheWorkspaceCallsTakeAPoolAndGiveNoMemoryWithoutAnAllocator) {
  // ABI plan A28: workspace_alloc and workspace_free carry a pool id. No ALLOCATOR
  // is wired, so the default pool answers UNSUPPORTED and a pool the engine never
  // gave answers INVALID. Both leave *out NULL.
  Held lib(fx("workspace"));
  ASSERT_NE(lib.h, nullptr);
  ASSERT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" +
                                       entry("fx", fx("workspace"), "\"kernels\"") + "]}"),
            TND_PH_OK)
      << why_;
  EXPECT_NE(tnd_ph_provider(TND_KIND_KERNELS, nullptr), nullptr) << table();
  EXPECT_EQ(lib.fn<int (*)()>("fx_ws_default")(), int(TND_E_UNSUPPORTED));
  EXPECT_EQ(lib.fn<int (*)()>("fx_ws_other")(), int(TND_E_INVALID));
  EXPECT_EQ(lib.fn<int (*)()>("fx_ws_out_null")(), 1);
}

TEST_F(PluginHost, AConfiguredModelSourceThatFailsStopsStartup) {
  // ABI mismatch on a library listed as a model source.
  EXPECT_EQ(load(TND_PH_ROLE_LAUNCHER, "{\"version\":1,\"plugins\":[" +
                                           entry("fx", fx("abi2"), "\"model_source\"") + "]}"),
            TND_PH_FATAL);
  EXPECT_NE(std::string(why_).find("no fallback"), std::string::npos) << why_;
  tnd_ph_reset_for_test();
  // A missing library: fatal before any dlopen.
  EXPECT_EQ(load(TND_PH_ROLE_LAUNCHER, "{\"version\":1,\"plugins\":[" +
                                           entry("fx", dir_ + "/missing.so", "\"model_source\"") +
                                           "]}"),
            TND_PH_FATAL);
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_DLOPENS), 0u);
  tnd_ph_reset_for_test();
  // init fails.
  EXPECT_EQ(load(TND_PH_ROLE_LAUNCHER, "{\"version\":1,\"plugins\":[" +
                                           entry("fx", fx("init_fail"), "\"model_source\"") + "]}"),
            TND_PH_FATAL);
  EXPECT_NE(std::string(why_).find("licence expired"), std::string::npos) << why_;
  tnd_ph_reset_for_test();
  // It loads, and open refuses the model.
  ASSERT_EQ(load(TND_PH_ROLE_LAUNCHER, "{\"version\":1,\"plugins\":[" +
                                           entry("fx", fx("ms_deny"), "\"model_source\"") + "]}"),
            TND_PH_OK)
      << why_;
  char root[256];
  EXPECT_EQ(tnd_ph_model_open("org/model", "main", root, sizeof root, why_, sizeof why_),
            TND_PH_FATAL);
  EXPECT_NE(std::string(why_).find("not on the allow list"), std::string::npos) << why_;
}

TEST_F(PluginHost, AModelSourceOpensAndReturnsTheRoot) {
  // The provider names the root through a symlink and a ".."; the caller gets the
  // canonical directory.
  const std::string real_root = dir_ + "/model";
  ::mkdir(real_root.c_str(), 0700);
  const std::string link = dir_ + "/link";
  ::unlink(link.c_str());
  ASSERT_EQ(::symlink(real_root.c_str(), link.c_str()), 0);
  ASSERT_EQ(load(TND_PH_ROLE_LAUNCHER,
                 "{\"version\":1,\"plugins\":[" +
                     entry("fx", fx("ms_ok"), "\"model_source\"",
                           ",\"config\":{\"root\":\"" + link + "/../link\"}") +
                     "]}"),
            TND_PH_OK)
      << why_;
  char root[512];
  ASSERT_EQ(tnd_ph_model_open("org/model", "main", root, sizeof root, why_, sizeof why_),
            TND_PH_OPENED)
      << why_;
  char want[PATH_MAX];
  ASSERT_NE(::realpath(real_root.c_str(), want), nullptr);
  EXPECT_STREQ(root, want);
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_PROVIDER_CALLS), 1u);
  EXPECT_EQ(tnd_ph_calls(TND_KIND_MODEL_SOURCE), 1u);
}

// A root that is a file, and a root that does not exist, stop start-up.
TEST_F(PluginHost, AModelRootThatIsAFileOrDoesNotExistStopsStartup) {
  const std::string file_root = dir_ + "/weights.bin";
  std::ofstream(file_root) << "x";
  const std::string roots[] = {file_root, dir_ + "/no-such-model"};
  const char *reasons[] = {"is not a directory", "does not exist"};
  for (int i = 0; i < 2; ++i) {
    tnd_ph_reset_for_test();
    ASSERT_EQ(load(TND_PH_ROLE_LAUNCHER,
                   "{\"version\":1,\"plugins\":[" +
                       entry("fx", fx("ms_ok"), "\"model_source\"",
                             ",\"config\":{\"root\":\"" + roots[i] + "\"}") +
                       "]}"),
              TND_PH_OK)
        << why_;
    char root[512] = "unset";
    EXPECT_EQ(tnd_ph_model_open("org/model", "main", root, sizeof root, why_, sizeof why_),
              TND_PH_FATAL);
    EXPECT_STREQ(root, "");
    EXPECT_NE(std::string(why_).find(reasons[i]), std::string::npos) << why_;
    EXPECT_NE(std::string(why_).find("no fallback"), std::string::npos) << why_;
  }
}

// The config-file rule at process level, on the gate's replay. With a
// group-writable config named by TND_PLUGIN_CONFIG the process itself must end with exit status 2 and say why; with the same file at
// mode 0644 it runs to the end and exits 0. The same rule on tnd-serve is
// tests/test_plugin_launcher.cpp AGroupWritableConfigStopsTheLaunch.
TEST_F(PluginHost, AGroupWritableConfigEndsTheReplayWithExitStatus2) {
  const std::string cfg = write_config("{\"version\":1,\"plugins\":[]}");
  const std::string err = dir_ + "/replay.err";
  const std::string run = "TND_PLUGIN_CONFIG=" + cfg + " " + TND_REPLAY_BIN +
                          " --requests 4 >/dev/null 2>" + err;
  ::chmod(cfg.c_str(), 0664);
  EXPECT_EQ(exit_status(run), 2);
  std::ifstream in(err);
  const std::string said((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  EXPECT_NE(said.find("group-writable (mode 0664)"), std::string::npos) << said;
  EXPECT_NE(said.find("start-up stops"), std::string::npos) << said;
  ::chmod(cfg.c_str(), 0644);
  EXPECT_EQ(exit_status(run), 0);
}

// D46 "The step 2 gate harness": a build with a plugin host that prints no
// provider-call count fails the gate, and a fixture's own count must equal the
// host's. The gate's --self-test runs its own read_counts and calls_verdict on
// eight written replay outputs and checks that the replay still prints both lines.
TEST_F(PluginHost, TheStepGateFailsAHostBuildWithNoCount) {
  EXPECT_EQ(exit_status(std::string("bash ") + TND_STEP_GATE_SH + " --self-test >" + dir_ +
                        "/gate-self-test.txt 2>&1"),
            0)
      << "see " << dir_ << "/gate-self-test.txt";
}

// The config file gets the owner and mode rule of the plugin libraries,
// on its real path and each real parent. A failure stops start-up before a byte
// of the file is read.
TEST_F(PluginHost, AConfigFileOthersCanWriteOrOwnStopsStartup) {
  const std::string body = "{\"version\":1,\"plugins\":[]}";
  const std::string cfg = write_config(body);
  // Group-writable file.
  ::chmod(cfg.c_str(), 0664);
  EXPECT_EQ(tnd_ph_load(TND_PH_ROLE_RANK, cfg.c_str(), why_, sizeof why_), TND_PH_FATAL);
  EXPECT_NE(std::string(why_).find("group-writable (mode 0664)"), std::string::npos) << why_;
  EXPECT_NE(std::string(why_).find("start-up stops"), std::string::npos) << why_;
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_CONFIG_READS), 0u);
  ::chmod(cfg.c_str(), 0644);
  tnd_ph_reset_for_test();
  // Group-writable parent directory.
  ::chmod(dir_.c_str(), 0770);
  EXPECT_EQ(tnd_ph_load(TND_PH_ROLE_RANK, cfg.c_str(), why_, sizeof why_), TND_PH_FATAL);
  EXPECT_NE(std::string(why_).find(dir_ + " is group-writable"), std::string::npos) << why_;
  ::chmod(dir_.c_str(), 0700);
  tnd_ph_reset_for_test();
  // A symlink in a clean directory to a group-writable file: the real file is checked.
  const std::string open_dir = dir_ + "/shared";
  ::mkdir(open_dir.c_str(), 0700);
  const std::string target = open_dir + "/plugins.json";
  std::ofstream(target) << body;
  ::chmod(target.c_str(), 0664);
  const std::string link = dir_ + "/link.json";
  ::unlink(link.c_str());
  ASSERT_EQ(::symlink(target.c_str(), link.c_str()), 0);
  EXPECT_EQ(tnd_ph_load(TND_PH_ROLE_RANK, link.c_str(), why_, sizeof why_), TND_PH_FATAL);
  EXPECT_NE(std::string(why_).find(target + " is group-writable"), std::string::npos) << why_;
  tnd_ph_reset_for_test();
  // Owned by another user, through tnd_ph_load. Only root can give a file away, so
  // this half runs when the suite runs as root (uid 65534 is "nobody"). The owner
  // rule itself is pinned for every user by TheOwnerRuleRefusesAFileOfAnotherUser.
  if (::geteuid() == 0) {
    ::chmod(cfg.c_str(), 0644);
    ASSERT_EQ(::chown(cfg.c_str(), 65534, static_cast<gid_t>(-1)), 0);
    EXPECT_EQ(tnd_ph_load(TND_PH_ROLE_RANK, cfg.c_str(), why_, sizeof why_), TND_PH_FATAL);
    EXPECT_NE(std::string(why_).find("is owned by uid 65534"), std::string::npos) << why_;
    ASSERT_EQ(::chown(cfg.c_str(), 0, static_cast<gid_t>(-1)), 0);
    tnd_ph_reset_for_test();
  }
  // The same file with a clean owner and mode loads.
  EXPECT_EQ(tnd_ph_load(TND_PH_ROLE_RANK, cfg.c_str(), why_, sizeof why_), TND_PH_OK) << why_;
}

// The owner rule, reachable by a test user who is not root. The check
// takes the server's uid as an argument (real_path_check passes geteuid()), so the
// test names a server uid that owns none of the files. The config and the plugin
// libraries share this one function, so one case pins the rule for both.
TEST_F(PluginHost, TheOwnerRuleRefusesAFileOfAnotherUser) {
  using tnd::plugin_host::real_path_check_for_uid;
  const std::string cfg = write_config("{\"version\":1,\"plugins\":[]}");
  ::chmod(cfg.c_str(), 0644);
  struct stat st {};
  ASSERT_EQ(::stat(cfg.c_str(), &st), 0);
  std::string real;
  // The file's own owner as the server's user: the check passes.
  EXPECT_EQ(real_path_check_for_uid(cfg, st.st_uid, &real), "");
  EXPECT_FALSE(real.empty());
  if (st.st_uid != 0) {
    // A server uid that is not the file's owner: the file itself is refused.
    const std::string why = real_path_check_for_uid(cfg, st.st_uid + 1, nullptr);
    EXPECT_NE(why.find(real + " is owned by uid " + std::to_string(st.st_uid)), std::string::npos)
        << why;
    EXPECT_NE(why.find("owner root or the server's user"), std::string::npos) << why;
  } else {
    // Root owns the file and root is always allowed, so give the file to "nobody".
    // The parents stay root's: the refusal names the file, not a directory.
    ASSERT_EQ(::chown(cfg.c_str(), 65534, static_cast<gid_t>(-1)), 0);
    const std::string why = real_path_check_for_uid(cfg, 0, nullptr);
    EXPECT_NE(why.find(real + " is owned by uid 65534"), std::string::npos) << why;
    EXPECT_NE(why.find("owner root or the server's user"), std::string::npos) << why;
    // A parent directory another user owns is refused too.
    ASSERT_EQ(::chown(cfg.c_str(), 0, static_cast<gid_t>(-1)), 0);
    ASSERT_EQ(::chown(dir_.c_str(), 65534, static_cast<gid_t>(-1)), 0);
    const std::string why_dir = real_path_check_for_uid(cfg, 0, nullptr);
    EXPECT_NE(why_dir.find(dir_ + " is owned by uid 65534"), std::string::npos) << why_dir;
    ASSERT_EQ(::chown(dir_.c_str(), 0, static_cast<gid_t>(-1)), 0);
  }
}

// A call into ANY provider kind is counted when the call site counts it
// through the host. The total the step gate reads is the sum over the kinds.
TEST_F(PluginHost, ACallIntoAnyProviderKindIsCounted) {
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_PROVIDER_CALLS), 0u);
  uint64_t want = 0;
  for (uint32_t k = TND_KIND_TUNING; k <= TND_KIND_KV_TIER; ++k) {
    // Kind k is counted k times, so a counter shared by two kinds would show.
    for (uint32_t i = 0; i < k; ++i) tnd_ph_count_call(k);
    want += k;
    EXPECT_EQ(tnd_ph_calls(k), k) << "kind " << k;
    EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_PROVIDER_CALLS), want) << "kind " << k;
  }
  // A number that is not a kind counts nothing.
  tnd_ph_count_call(0);
  tnd_ph_count_call(TND_KIND_KV_TIER + 1);
  EXPECT_EQ(tnd_ph_calls(0), 0u);
  EXPECT_EQ(tnd_ph_calls(TND_KIND_KV_TIER + 1), 0u);
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_PROVIDER_CALLS), want);
  // The other two counters do not move.
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_DLOPENS), 0u);
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_CONFIG_READS), 0u);
  tnd_ph_reset_for_test();
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_PROVIDER_CALLS), 0u);
  EXPECT_EQ(tnd_ph_calls(TND_KIND_EVENTS), 0u);
}

TEST_F(PluginHost, HygieneRefusesARelativePathAndGroupWritableFilesAndParents) {
  EXPECT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" +
                                       entry("fx", "libtnd_fx_kernels.so", "\"kernels\"") + "]}"),
            TND_PH_OK);
  EXPECT_NE(table().find("not absolute"), std::string::npos) << table();
  tnd_ph_reset_for_test();

  const std::string copy = dir_ + "/libgw.so";
  ASSERT_EQ(std::system(("cp " + fx("kernels") + " " + copy).c_str()), 0);
  ::chmod(copy.c_str(), 0775);
  EXPECT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" +
                                       entry("fx", copy, "\"kernels\"") + "]}"),
            TND_PH_OK);
  EXPECT_NE(table().find("group-writable (mode 0775)"), std::string::npos) << table();
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_DLOPENS), 0u);
  tnd_ph_reset_for_test();

  // A group-writable parent of the library. The library sits in its own directory:
  // the config file's parents get the same rule, and that case is fatal.
  const std::string lib_dir = dir_ + "/libs";
  ::mkdir(lib_dir.c_str(), 0700);
  const std::string deep = lib_dir + "/libgw.so";
  ASSERT_EQ(std::system(("cp " + fx("kernels") + " " + deep).c_str()), 0);
  ::chmod(deep.c_str(), 0755);
  ::chmod(lib_dir.c_str(), 0770);
  EXPECT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" +
                                       entry("fx", deep, "\"kernels\"") + "]}"),
            TND_PH_OK);
  EXPECT_NE(table().find(lib_dir + " is group-writable"), std::string::npos) << table();
  ::chmod(lib_dir.c_str(), 0700);
}

TEST_F(PluginHost, EveryConfigErrorIsFatal) {
  const char *bad[] = {
      "not json",
      "{\"version\":1,\"plugins\":[],\"extra\":1}",
      "{\"version\":2,\"plugins\":[]}",
      "{\"version\":1,\"plugins\":[{\"name\":\"fx\",\"path\":\"/x.so\"}]}",
      "{\"version\":1,\"plugins\":[{\"name\":\"fx\",\"path\":\"/x.so\",\"kinds\":[\"kernal\"]}]}",
      "{\"version\":1,\"plugins\":[{\"name\":\"fx\",\"path\":\"/x.so\",\"kinds\":[\"kernels\"],"
      "\"sha\":\"\"}]}",
  };
  for (const char *b : bad) {
    tnd_ph_reset_for_test();
    EXPECT_EQ(load(TND_PH_ROLE_RANK, b), TND_PH_FATAL) << b;
    EXPECT_NE(std::string(why_).find("start-up stops"), std::string::npos) << why_;
  }
  tnd_ph_reset_for_test();
  const std::string missing = dir_ + "/none.json";
  EXPECT_EQ(tnd_ph_load(TND_PH_ROLE_RANK, missing.c_str(), why_, sizeof why_), TND_PH_FATAL);
  EXPECT_NE(std::string(why_).find("cannot resolve"), std::string::npos) << why_;
}

TEST_F(PluginHost, TwoProvidersOfAnExclusiveKindNeedAPreference) {
  const std::string plugins = entry("a", fx("alloc_a"), "\"allocator\"") + "," +
                              entry("b", fx("alloc_b"), "\"allocator\"");
  EXPECT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" + plugins + "]}"), TND_PH_FATAL);
  EXPECT_NE(std::string(why_).find("fx.alloc_a (a) and fx.alloc_b (b)"), std::string::npos) << why_;
  tnd_ph_reset_for_test();
  ASSERT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" + plugins +
                                       "],\"prefer\":{\"allocator\":\"fx.alloc_b\"}}"),
            TND_PH_OK)
      << why_;
  EXPECT_NE(table().find("provider allocator = fx.alloc_b"), std::string::npos) << table();
}

TEST_F(PluginHost, AProcessOpensOnlyThePluginsWhoseKindsItRuns) {
  ASSERT_EQ(load(TND_PH_ROLE_LAUNCHER, "{\"version\":1,\"plugins\":[" +
                                           entry("fx", fx("kernels"), "\"kernels\"") + "]}"),
            TND_PH_OK)
      << why_;
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_DLOPENS), 0u);
  EXPECT_NE(table().find("provider kernels = builtin.kernels -- a plugin declares it"),
            std::string::npos)
      << table();
}

TEST_F(PluginHost, APluginOfEveryKindIsNeverCalledWhileLoading) {
  ASSERT_EQ(load(TND_PH_ROLE_TEST,
                 "{\"version\":1,\"plugins\":[" +
                     entry("fx", fx("every_kind"),
                           "\"tuning\",\"kernels\",\"allocator\",\"comm\",\"routing\","
                           "\"fused_block\",\"control\",\"admission\",\"events\",\"model_source\","
                           "\"token_policy\",\"stream_filter\",\"kv_lifecycle\","
                           "\"channel_security\",\"scheduling\",\"kv_tier\"") +
                     "]}"),
            TND_PH_OK)
      << why_;
  for (uint32_t k = TND_KIND_TUNING; k <= TND_KIND_KV_TIER; ++k)
    EXPECT_NE(tnd_ph_provider(k, nullptr), nullptr) << k;
  // ADMISSION is looked up per stage: the fixture fills identity only.
  EXPECT_NE(tnd_ph_admission(TND_ADMIT_STAGE_IDENTITY, nullptr), nullptr);
  EXPECT_EQ(tnd_ph_admission(TND_ADMIT_STAGE_QUOTA, nullptr), nullptr);
  EXPECT_EQ(tnd_ph_admission(TND_ADMIT_STAGE_CAPACITY, nullptr), nullptr);
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_PROVIDER_CALLS), 0u);
  // The plugin's own count of calls into it, which a call the host did not route
  // through its counter would still raise.
  Held lib(fx("every_kind"));
  auto calls = lib.fn<unsigned long (*)()>("fx_call_count");
  ASSERT_NE(calls, nullptr);
  EXPECT_EQ(calls(), 0u);
}

TEST_F(PluginHost, AFatalLoadStaysFatal) {
  // Review finding: a second load after a fatal one returned OK and the builtin
  // reader then read the model.
  EXPECT_EQ(load(TND_PH_ROLE_LAUNCHER, "{\"version\":1,\"plugins\":[" +
                                           entry("fx", dir_ + "/missing.so", "\"model_source\"") +
                                           "]}"),
            TND_PH_FATAL);
  const std::string first = why_;
  EXPECT_EQ(tnd_ph_load(TND_PH_ROLE_LAUNCHER, nullptr, why_, sizeof why_), TND_PH_FATAL);
  EXPECT_EQ(first, std::string(why_));
  char root[256];
  EXPECT_EQ(tnd_ph_model_open("org/model", "", root, sizeof root, why_, sizeof why_), TND_PH_FATAL);
  EXPECT_NE(table().find("START-UP STOPPED"), std::string::npos) << table();
}

TEST_F(PluginHost, ModelOpenBeforeLoadFailsClosed) {
  char root[256];
  EXPECT_EQ(tnd_ph_model_open("org/model", "", root, sizeof root, why_, sizeof why_), TND_PH_FATAL);
}

TEST_F(PluginHost, ASecondLoadFromAnotherRoleUnloadsNothing) {
  ASSERT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" +
                                       entry("fx", fx("kernels"), "\"kernels\"") + "]}"),
            TND_PH_OK);
  EXPECT_EQ(tnd_ph_load(TND_PH_ROLE_ROUTER, nullptr, why_, sizeof why_), TND_PH_FATAL);
  EXPECT_NE(tnd_ph_provider(TND_KIND_KERNELS, nullptr), nullptr);
  EXPECT_EQ(tnd_ph_load(99u, nullptr, why_, sizeof why_), TND_PH_FATAL);
}

TEST_F(PluginHost, ADuplicateKeyCannotHideAModelSource) {
  // The first "kinds" lists model_source; nlohmann would keep the second.
  const std::string body = "{\"version\":1,\"plugins\":[{\"name\":\"fx\",\"path\":\"" +
                           dir_ + "/missing.so\",\"kinds\":[\"model_source\"],\"kinds\":[\"kernels\"]}]}";
  EXPECT_EQ(load(TND_PH_ROLE_LAUNCHER, body), TND_PH_FATAL);
  EXPECT_NE(std::string(why_).find("twice"), std::string::npos) << why_;
}

TEST_F(PluginHost, APluginReadsOnlyItsOwnConfigAndSeesItDuringInit) {
  // ms_ok's init fails unless config_get("fx","root") answers; a second plugin
  // whose entry is listed first must not shadow it.
  const std::string root_a = dir_ + "/a", root_b = dir_ + "/b";
  ::mkdir(root_a.c_str(), 0700);
  ::mkdir(root_b.c_str(), 0700);
  ASSERT_EQ(load(TND_PH_ROLE_RANK,
                 "{\"version\":1,\"plugins\":[" +
                     entry("a", fx("alloc_b"), "\"allocator\"",
                           ",\"config\":{\"root\":\"" + root_a + "\"}") + "," +
                     entry("fx", fx("ms_ok"), "\"model_source\"",
                           ",\"config\":{\"root\":\"" + root_b + "\"}") +
                     "]}"),
            TND_PH_OK)
      << why_;
  char root[512];
  ASSERT_EQ(tnd_ph_model_open("org/model", "", root, sizeof root, why_, sizeof why_), TND_PH_OPENED)
      << why_;
  char want[PATH_MAX];
  ASSERT_NE(::realpath(root_b.c_str(), want), nullptr);
  EXPECT_STREQ(root, want);
  tnd_ph_reset_for_test();
  // The same library under two entry names is refused.
  EXPECT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" +
                                       entry("k1", fx("kernels"), "\"kernels\"") + "," +
                                       entry("k2", fx("kernels"), "\"kernels\"") + "]}"),
            TND_PH_OK);
  EXPECT_NE(table().find("already loaded as k1"), std::string::npos) << table();
}

TEST_F(PluginHost, HygieneChecksTheRealFileBehindASymlink) {
  const std::string open_dir = dir_ + "/shared";
  ::mkdir(open_dir.c_str(), 0700);
  ASSERT_EQ(std::system(("cp " + fx("kernels") + " " + open_dir + "/k.so").c_str()), 0);
  ::chmod(open_dir.c_str(), 0777);
  const std::string link = dir_ + "/link.so";
  ASSERT_EQ(::symlink((open_dir + "/k.so").c_str(), link.c_str()), 0);
  EXPECT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" +
                                       entry("fx", link, "\"kernels\"") + "]}"),
            TND_PH_OK);
  EXPECT_NE(table().find(open_dir + " is world-writable"), std::string::npos) << table();
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_DLOPENS), 0u);
  ::chmod(open_dir.c_str(), 0700);
}

TEST_F(PluginHost, EachProviderCheckRefusesWithItsReason) {
  struct Case { const char *mode; const char *kinds; const char *want; };
  const Case cases[] = {
      {"bad_version", "\"control\"", "control table version 1, this engine reads 0"},
      {"builtin_name", "\"kernels\"", "reserved builtin. prefix"},
      {"small_table", "\"kernels\"", "kernels table struct_size 8"},
      {"kernels", "\"tuning\"", "does not list kernels"},
  };
  for (const Case &c : cases) {
    tnd_ph_reset_for_test();
    ASSERT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" +
                                         entry("fx", fx(c.mode), c.kinds) + "]}"),
              TND_PH_OK)
        << c.mode << ": " << why_;
    EXPECT_NE(table().find(c.want), std::string::npos) << c.mode << "\n" << table();
  }
  tnd_ph_reset_for_test();
  EXPECT_EQ(load(TND_PH_ROLE_LAUNCHER, "{\"version\":1,\"plugins\":[" +
                                           entry("fx", fx("ms_no_open"), "\"model_source\"") + "]}"),
            TND_PH_FATAL);
  EXPECT_NE(std::string(why_).find("has no open call"), std::string::npos) << why_;
}

TEST_F(PluginHost, AnAdmissionStageOutsideTheRangeStopsStartup) {
  // A configured admission provider has no fallback (#1090, #1045 finding): the
  // builtin admits every request, so a refused provider stops start-up.
  EXPECT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" +
                                       entry("fx", fx("adm_bad_stage"), "\"admission\"") + "]}"),
            TND_PH_FATAL);
  const std::string why = why_;
  EXPECT_NE(why.find("admission provider fx.adm_bad has stage 0, and the stages are 1 to 3"),
            std::string::npos)
      << why;
  EXPECT_NE(why.find("a configured admission provider has no fallback"), std::string::npos) << why;
  EXPECT_EQ(tnd_ph_provider(TND_KIND_ADMISSION, nullptr), nullptr);
}

// #1090 (finding on #1045): a config that names an ADMISSION plugin the host
// refuses stops start-up, as a refused MODEL_SOURCE does. With no ADMISSION in the
// config, a refused plugin of another kind still leaves the builtin and starts.
TEST_F(PluginHost, AConfiguredAdmissionPluginThatFailsStopsStartup) {
  const std::string no_fallback = "a configured admission provider has no fallback";
  // ABI mismatch.
  EXPECT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" +
                                       entry("fx", fx("abi2"), "\"admission\"") + "]}"),
            TND_PH_FATAL);
  EXPECT_NE(std::string(why_).find("abi_major 2, this engine reads 1"), std::string::npos) << why_;
  EXPECT_NE(std::string(why_).find(no_fallback), std::string::npos) << why_;
  tnd_ph_reset_for_test();
  // A missing library: fatal before any dlopen.
  EXPECT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" +
                                       entry("fx", dir_ + "/missing.so", "\"admission\"") + "]}"),
            TND_PH_FATAL);
  EXPECT_NE(std::string(why_).find(no_fallback), std::string::npos) << why_;
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_DLOPENS), 0u);
  tnd_ph_reset_for_test();
  // The config lists admission and the plugin offers no admission provider.
  EXPECT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" +
                                       entry("fx", fx("kernels"), "\"kernels\",\"admission\"") +
                                       "]}"),
            TND_PH_FATAL);
  EXPECT_NE(std::string(why_).find("offers no admission provider"), std::string::npos) << why_;
  tnd_ph_reset_for_test();
  // "prefer.admission" names a provider that did not load, beside one that did.
  EXPECT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" +
                                       entry("q", fx("adm_quota"), "\"admission\"") +
                                       "],\"prefer\":{\"admission\":\"fx.absent\"}}"),
            TND_PH_FATAL);
  EXPECT_NE(std::string(why_).find(no_fallback), std::string::npos) << why_;
  tnd_ph_reset_for_test();
  // A disabled entry is not configured: the builtin runs and start-up goes on.
  ASSERT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" +
                                       entry("fx", fx("abi2"), "\"admission\"",
                                             ",\"enabled\":false") +
                                       "]}"),
            TND_PH_OK)
      << why_;
  EXPECT_NE(table().find("provider admission = builtin.admission"), std::string::npos) << table();
  tnd_ph_reset_for_test();
  // No admission configured: a refused plugin of another kind keeps the builtins.
  ASSERT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" +
                                       entry("fx", fx("abi2"), "\"kernels\"") + "]}"),
            TND_PH_OK)
      << why_;
  EXPECT_EQ(tnd_ph_provider(TND_KIND_ADMISSION, nullptr), nullptr);
  EXPECT_NE(table().find("provider admission = builtin.admission"), std::string::npos) << table();
  tnd_ph_reset_for_test();
  // The router hosts ADMISSION for its identity stage, so a refused admission
  // plugin stops the router too: without it every route would be admitted.
  EXPECT_EQ(load(TND_PH_ROLE_ROUTER, "{\"version\":1,\"plugins\":[" +
                                         entry("fx", fx("abi2"), "\"admission\"") + "]}"),
            TND_PH_FATAL);
  EXPECT_NE(std::string(why_).find("no fallback"), std::string::npos) << why_;
  tnd_ph_reset_for_test();
  // A good admission provider loads and is selected.
  ASSERT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" +
                                       entry("a", fx("adm_id_a"), "\"admission\"") + "]}"),
            TND_PH_OK)
      << why_;
  EXPECT_NE(table().find("provider admission = fx.adm_id_a"), std::string::npos) << table();
}

// events.h "The drain period" (ABI plan A33): a period of 0 steps is refused when the
// provider loads, and the builtin stays in the slot.
TEST_F(PluginHost, AnEventsProviderWithADrainPeriodOfZeroIsRefused) {
  ASSERT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" +
                                       entry("fx", fx("ev_no_period"), "\"events\"") + "]}"),
            TND_PH_OK)
      << why_;
  EXPECT_EQ(tnd_ph_provider(TND_KIND_EVENTS, nullptr), nullptr);
  const std::string t = table();
  EXPECT_NE(t.find("events provider fx.ev_no_period has drain_period_steps 0, and the period is at "
                   "least 1 step"),
            std::string::npos)
      << t;
  EXPECT_NE(t.find("provider events = builtin.events"), std::string::npos) << t;
}

TEST_F(PluginHost, TwoAdmissionProvidersForOneStageNeedAPreferenceThatNamesOne) {
  const std::string two = entry("a", fx("adm_id_a"), "\"admission\"") + "," +
                          entry("b", fx("adm_id_b"), "\"admission\"");
  const std::string want = "two admission providers for stage 1: fx.adm_id_a (a) and fx.adm_id_b (b)";
  // No "prefer": the stage is ambiguous.
  EXPECT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" + two + "]}"), TND_PH_FATAL);
  EXPECT_NE(std::string(why_).find(want), std::string::npos) << why_;
  tnd_ph_reset_for_test();
  // "prefer" names a provider of another stage: the identity stage is still ambiguous.
  const std::string three = two + "," + entry("q", fx("adm_quota"), "\"admission\"");
  EXPECT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" + three +
                                       "],\"prefer\":{\"admission\":\"fx.adm_quota\"}}"),
            TND_PH_FATAL);
  EXPECT_NE(std::string(why_).find(want), std::string::npos) << why_;
  EXPECT_NE(std::string(why_).find("prefer.admission names fx.adm_quota, which is not one of them"),
            std::string::npos)
      << why_;
  tnd_ph_reset_for_test();
  // "prefer" names a provider that did not load: it resolves nothing.
  EXPECT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" + two +
                                       "],\"prefer\":{\"admission\":\"fx.absent\"}}"),
            TND_PH_FATAL);
  tnd_ph_reset_for_test();
  // "prefer" names one of the two: the load succeeds and that one is selected.
  ASSERT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" + three +
                                       "],\"prefer\":{\"admission\":\"fx.adm_id_b\"}}"),
            TND_PH_OK)
      << why_;
  EXPECT_NE(table().find("provider admission = fx.adm_id_b"), std::string::npos) << table();
}

TEST_F(PluginHost, APreferenceSettlesAStageThatHoldsThreeProviders) {
  const std::string three = entry("a", fx("adm_id_a"), "\"admission\"") + "," +
                            entry("b", fx("adm_id_b"), "\"admission\"") + "," +
                            entry("c", fx("adm_id_c"), "\"admission\"");
  // No "prefer": one message names all three.
  EXPECT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" + three + "]}"), TND_PH_FATAL);
  EXPECT_NE(std::string(why_).find("3 admission providers for stage 1: fx.adm_id_a (a) and "
                                   "fx.adm_id_b (b) and fx.adm_id_c (c)"),
            std::string::npos)
      << why_;
  tnd_ph_reset_for_test();
  // "prefer" names one of the three: the stage is settled and that one is selected.
  ASSERT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" + three +
                                       "],\"prefer\":{\"admission\":\"fx.adm_id_a\"}}"),
            TND_PH_OK)
      << why_;
  EXPECT_NE(table().find("provider admission = fx.adm_id_a"), std::string::npos) << table();
}

TEST_F(PluginHost, TwoCrowdedAdmissionStagesAskForADisabledEntry) {
  // "prefer" holds one name, so it settles the identity stage and not the quota stage.
  const std::string four = entry("a", fx("adm_id_a"), "\"admission\"") + "," +
                           entry("b", fx("adm_id_b"), "\"admission\"") + "," +
                           entry("q", fx("adm_quota"), "\"admission\"") + "," +
                           entry("q2", fx("adm_quota_b"), "\"admission\"");
  EXPECT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" + four +
                                       "],\"prefer\":{\"admission\":\"fx.adm_id_a\"}}"),
            TND_PH_FATAL);
  const std::string why = why_;
  EXPECT_NE(why.find("two admission providers for stage 2: fx.adm_quota (q) and fx.adm_quota_b (q2)"),
            std::string::npos)
      << why;
  EXPECT_NE(why.find("disable config entries"), std::string::npos) << why;
  EXPECT_EQ(why.find("name one of them"), std::string::npos) << why;
}

TEST_F(PluginHost, ALaterMinorsWiderProviderArrayStillReads) {
  ASSERT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" +
                                       entry("fx", fx("wide_stride"), "\"kernels\",\"tuning\"") +
                                       "]}"),
            TND_PH_OK)
      << why_;
  EXPECT_NE(tnd_ph_provider(TND_KIND_KERNELS, nullptr), nullptr);
  EXPECT_NE(tnd_ph_provider(TND_KIND_TUNING, nullptr), nullptr);
}

TEST_F(PluginHost, InitsCtxComesBackAndShutdownRunsOnUnload) {
  Held lib(fx("kernels"));
  ASSERT_NE(lib.h, nullptr);
  auto token = lib.fn<void *(*)()>("fx_ctx_token");
  auto shutdowns = lib.fn<unsigned long (*)()>("fx_shutdown_count");
  ASSERT_TRUE(token && shutdowns);
  ASSERT_EQ(load(TND_PH_ROLE_RANK, "{\"version\":1,\"plugins\":[" +
                                       entry("fx", fx("kernels"), "\"kernels\"") + "]}"),
            TND_PH_OK);
  void *ctx = nullptr;
  ASSERT_NE(tnd_ph_provider(TND_KIND_KERNELS, &ctx), nullptr);
  EXPECT_EQ(ctx, token());
  const unsigned long before = shutdowns();
  tnd_ph_reset_for_test();
  EXPECT_EQ(shutdowns(), before + 1);
}

// ---- EVENTS ------------------------------------------------------------------

// The conformance check: the model source runs through tnd_ph_model_open (the
// call the launcher's config read and the Python loader both make), an EVENTS
// provider is loaded but subscribes to nothing, and not one event is written:
// not the model-open admin event, not a posted security event.
TEST_F(PluginHost, NoSubscriberMeansNoEventIsWritten) {
  const uint64_t before = tnd_ph_events_written();
  ASSERT_EQ(load(TND_PH_ROLE_RANK,
                 "{\"version\":1,\"plugins\":[" +
                     entry("fx", fx("every_kind"), "\"model_source\",\"events\"",
                           ",\"config\":{\"root\":\"" + model_root() + "\"}") +
                     "]}"),
            TND_PH_OK)
      << why_;
  ASSERT_NE(tnd_ph_provider(TND_KIND_EVENTS, nullptr), nullptr) << table();
  char root[256];
  ASSERT_EQ(tnd_ph_model_open("org/model", "main", root, sizeof root, why_, sizeof why_),
            TND_PH_OPENED)
      << why_;
  EXPECT_EQ(tnd_ph_event_post(TND_EV_SEC_ADMIT_REJECT, 0, 7, "/metrics", 8), 1);
  EXPECT_EQ(tnd_ph_events_written(), before);
}

// The EVENTS + MODEL_SOURCE fixture pair (FX_EV_BLOCK, FX_EV_FAIL_CLOSED): the
// fixture pumps through tnd_host_api.events_pump and keeps what drain received.
struct EvFixture {
  explicit EvFixture(const std::string &path)
      : lib(path),
        pump(lib.fn<size_t (*)(size_t)>("fx_pump")),
        count(lib.fn<unsigned long (*)()>("fx_ev_count")),
        kind(lib.fn<uint32_t (*)(unsigned long)>("fx_ev_kind")),
        seq(lib.fn<uint64_t (*)(unsigned long)>("fx_ev_seq")),
        stride(lib.fn<uint32_t (*)()>("fx_ev_stride")),
        dropped(lib.fn<uint64_t (*)(uint32_t)>("fx_ev_dropped")),
        calls(lib.fn<unsigned long (*)()>("fx_call_count")) {}
  Held lib;
  size_t (*pump)(size_t);
  unsigned long (*count)();
  uint32_t (*kind)(unsigned long);
  uint64_t (*seq)(unsigned long);
  uint32_t (*stride)();
  uint64_t (*dropped)(uint32_t);
  unsigned long (*calls)();
};

// A model open at start-up, before any code has sized the no-loss queue, with a
// provider that blocks on a full queue. The open returns, and the provider's
// pump gets the ADMIN_MODEL_OPEN record as seq 0, one stride apart. Before the
// queue had a bound at load, this open waited forever under the registry lock.
TEST_F(PluginHost, AModelOpenAtStartupDoesNotWaitOnAnUnsizedBlockingQueue) {
  EvFixture f(fx("ev_block"));
  ASSERT_NE(f.pump, nullptr);
  ASSERT_EQ(load(TND_PH_ROLE_RANK,
                 "{\"version\":1,\"plugins\":[" +
                     entry("fx", fx("ev_block"), "\"model_source\",\"events\"",
                           ",\"config\":{\"root\":\"" + model_root() + "\"}") +
                     "]}"),
            TND_PH_OK)
      << why_;
  struct Result {
    std::promise<int> rc;
    char root[256] = {0};
    char why[512] = {0};
  };
  auto r = std::make_shared<Result>();
  std::future<int> done = r->rc.get_future();
  std::thread([r] {
    r->rc.set_value(tnd_ph_model_open("org/model", "main", r->root, sizeof r->root, r->why,
                                      sizeof r->why));
  }).detach();
  if (done.wait_for(std::chrono::seconds(20)) != std::future_status::ready) {
    // The opener holds the host; no teardown can run. End the process with the reason.
    fprintf(stderr, "tnd_ph_model_open did not return in 20 s: it waits on the event queue\n");
    fflush(stderr);
    _exit(1);
  }
  ASSERT_EQ(done.get(), TND_PH_OPENED) << r->why;
  EXPECT_EQ(std::string(r->root), model_root());

  const unsigned long before = f.count();
  EXPECT_EQ(f.pump(0), 1u) << "pump(0) has no bound: it delivers the queued record";
  ASSERT_EQ(f.count(), before + 1);
  EXPECT_EQ(f.kind(before), static_cast<uint32_t>(TND_EV_ADMIN_MODEL_OPEN));
  EXPECT_EQ(f.seq(before), 0u) << "the first admin record of this provider";
  EXPECT_EQ(f.stride(), sizeof(tnd_event));
  EXPECT_EQ(f.dropped(TND_EV_ADMIN), 0u);
}

// A model open whose admin record waits for the provider's pump (a full queue
// and a provider that blocks) holds no host lock while it waits: another thread
// still reads the provider table. The pump then makes room and the open returns.
TEST_F(PluginHost, AModelOpenThatWaitsForThePumpHoldsNoHostLock) {
  EvFixture f(fx("ev_block"));
  ASSERT_NE(f.pump, nullptr);
  ASSERT_EQ(load(TND_PH_ROLE_RANK,
                 "{\"version\":1,\"plugins\":[" +
                     entry("fx", fx("ev_block"), "\"model_source\",\"events\"",
                           ",\"config\":{\"root\":\"" + model_root() + "\"}") +
                     "]}"),
            TND_PH_OK)
      << why_;
  // The model-open record is an ADMIN record, and a class counts only against
  // its own share: fill the ADMIN share.
  const size_t cap = tnd::plugin_host::EventBus::get().share_capacity(TND_EV_ADMIN);
  ASSERT_GT(cap, 0u);
  for (size_t i = 0; i < cap; ++i)
    ASSERT_EQ(tnd_ph_event_post(TND_EV_ADMIN_CACHE_RESET, 0, 0, nullptr, 0), 1);

  struct Result {
    std::promise<int> rc;
    std::promise<bool> table_read;
    char root[256] = {0};
    char why[512] = {0};
  };
  auto r = std::make_shared<Result>();
  std::future<int> opened = r->rc.get_future();
  std::future<bool> table_read = r->table_read.get_future();
  std::thread([r] {
    r->rc.set_value(tnd_ph_model_open("org/model", "main", r->root, sizeof r->root, r->why,
                                      sizeof r->why));
  }).detach();
  EXPECT_EQ(opened.wait_for(std::chrono::milliseconds(300)), std::future_status::timeout)
      << "the ADMIN share is full and the provider blocks: the open waits for the pump";
  std::thread([r] {
    r->table_read.set_value(tnd_ph_provider(TND_KIND_EVENTS, nullptr) != nullptr);
  }).detach();
  if (table_read.wait_for(std::chrono::seconds(20)) != std::future_status::ready) {
    fprintf(stderr, "tnd_ph_provider did not return in 20 s: the waiting open holds the host lock\n");
    fflush(stderr);
    _exit(1);
  }
  EXPECT_TRUE(table_read.get());

  EXPECT_EQ(f.pump(0), cap);
  if (opened.wait_for(std::chrono::seconds(20)) != std::future_status::ready) {
    fprintf(stderr, "tnd_ph_model_open did not return 20 s after the pump made room\n");
    fflush(stderr);
    _exit(1);
  }
  EXPECT_EQ(opened.get(), TND_PH_OPENED) << r->why;
  EXPECT_EQ(f.pump(0), 1u);
}

// A provider that fails closed: once the ADMIN share is full, a model open's
// admin record is refused, so the open fails, the model is closed and no root
// comes back. The refused records are visible: the next admin record's seq skips
// two numbers, and the admin drop count is 2. A full ADMIN share takes no room
// from SECURITY. The host's provider-call count equals the fixture's own count
// (plugin host plan P14): MODEL_SOURCE open and close and EVENTS drain each
// count once per call.
TEST_F(PluginHost, ARefusedModelOpenRecordFailsTheOpenAndLeavesASeqGap) {
  EvFixture f(fx("ev_fail_closed"));
  ASSERT_NE(f.pump, nullptr);
  ASSERT_EQ(load(TND_PH_ROLE_RANK,
                 "{\"version\":1,\"plugins\":[" +
                     entry("fx", fx("ev_fail_closed"), "\"model_source\",\"events\"",
                           ",\"config\":{\"root\":\"" + model_root() + "\"}") +
                     "]}"),
            TND_PH_OK)
      << why_;
  const unsigned long fx_calls0 = f.calls();
  const uint64_t host_calls0 = tnd_ph_counter(TND_PH_COUNT_PROVIDER_CALLS);
  const uint64_t ms_calls0 = tnd_ph_calls(TND_KIND_MODEL_SOURCE);
  const uint64_t ev_calls0 = tnd_ph_calls(TND_KIND_EVENTS);
  // Fill the ADMIN share to its load-time size, whatever this machine derives.
  size_t queued = 0;
  while (queued < 1000000 && tnd_ph_event_post(TND_EV_ADMIN_CACHE_RESET, 0, 0, nullptr, 0) == 1)
    ++queued;
  ASSERT_GT(queued, 0u) << "the share has room from the load on";
  ASSERT_LT(queued, 1000000u);
  EXPECT_EQ(tnd_ph_event_post(TND_EV_SEC_ADMIT_REJECT, 0, 7, "/metrics", 8), 1)
      << "a full ADMIN share takes no room from SECURITY";

  char root[256] = "unset";
  const unsigned long calls = f.calls();
  EXPECT_EQ(tnd_ph_model_open("org/model", "main", root, sizeof root, why_, sizeof why_),
            TND_PH_FATAL);
  EXPECT_NE(std::string(why_).find("admin event was refused"), std::string::npos) << why_;
  EXPECT_STREQ(root, "") << "a failed open returns no root";
  EXPECT_EQ(f.calls(), calls + 2) << "open, then close: the refused open releases the model";

  const unsigned long before = f.count();
  EXPECT_EQ(f.pump(0), queued + 1) << "the admin records and the one security record";
  ASSERT_EQ(tnd_ph_model_open("org/model", "main", root, sizeof root, why_, sizeof why_),
            TND_PH_OPENED)
      << why_;
  EXPECT_EQ(f.pump(0), 1u);
  ASSERT_EQ(f.count(), before + queued + 2);
  // drain hands SECURITY first, then ADMIN, each class in seq order.
  EXPECT_EQ(f.kind(before), static_cast<uint32_t>(TND_EV_SEC_ADMIT_REJECT));
  EXPECT_EQ(f.seq(before), 0u);
  for (unsigned long i = 0; i < queued; ++i)
    ASSERT_EQ(f.seq(before + 1 + i), i) << "admin records that were queued have no gap";
  EXPECT_EQ(f.kind(before + queued + 1), static_cast<uint32_t>(TND_EV_ADMIN_MODEL_OPEN));
  EXPECT_EQ(f.seq(before + queued + 1), queued + 2)
      << "two admin records were refused (the post that found the share full, and the "
         "first model open): a visible gap of two";
  EXPECT_EQ(f.dropped(TND_EV_ADMIN), 2u);
  EXPECT_EQ(f.dropped(TND_EV_SECURITY), 0u);

  // P14: open, close, open on MODEL_SOURCE; two drain calls on EVENTS.
  EXPECT_EQ(tnd_ph_calls(TND_KIND_MODEL_SOURCE) - ms_calls0, 3u);
  EXPECT_EQ(tnd_ph_calls(TND_KIND_EVENTS) - ev_calls0, 2u);
  EXPECT_EQ(tnd_ph_counter(TND_PH_COUNT_PROVIDER_CALLS) - host_calls0, f.calls() - fx_calls0)
      << "the host counted every provider call the fixture saw";
}

// A provider that subscribes to every class, collecting what drain hands it.
struct Collect {
  std::vector<tnd_event> got;
  std::vector<uint64_t> dropped;
  std::vector<uint32_t> strides;  // one per drain call
  tnd_events_v1 table{};
  explicit Collect(uint32_t overflow) {
    table.struct_size = sizeof(table);
    table.subscribe_mask = TND_EV_SUBSCRIBE(TND_EV_SECURITY) | TND_EV_SUBSCRIBE(TND_EV_ADMIN) |
                           TND_EV_SUBSCRIBE(TND_EV_OPERATIONS) | TND_EV_SUBSCRIBE(TND_EV_USAGE) |
                           TND_EV_SUBSCRIBE(TND_EV_FAULT);
    table.no_loss_overflow = overflow;
    table.drain_period_steps = 1;
    table.drain = [](void *c, const tnd_event *ev, size_t n, uint32_t stride, const uint64_t *d,
                     size_t nc) {
      auto *self = static_cast<Collect *>(c);
      for (size_t i = 0; i < n; ++i) self->got.push_back(*tnd_event_at(ev, stride, i));
      self->dropped.assign(d, d + nc);
      self->strides.push_back(stride);
    };
  }
};

// The sizing every EventBus test below uses: 1 HTTP thread, 1 row, a waiting
// queue of 1, 1 admission a step, 1 fault source. With a drain period of 1 that
// gives: lossy ring (1 + 4 x 1) x 1 = 5, SECURITY 1, ADMIN 1,
// USAGE (1 + 1) + 1 x 1 = 3, FAULT 2 x 1 = 2.
tnd::plugin_host::EventsSizing small_sizing() {
  tnd::plugin_host::EventsSizing s;
  s.http_threads = 1;
  s.row_cap = 1;
  s.waiting_queue_cap = 1;
  s.admit_cap_per_step = 1;
  s.fault_sources = 1;
  return s;
}

// Each class uses one queue and has its own bound from the running
// config. The driver thread's call (`op`) writes OPERATIONS and nothing else. A
// full share refuses its own class and takes no room from another. FAULT has its
// own class, share and seq. A usage record goes into the place its request took
// at admission, so none is ever refused when it is written.
TEST(EventBus, EachClassHasOneBoundedQueueAndTheDriverWritesOnlyOperations) {
  using tnd::plugin_host::EventBus;
  Collect c(TND_EV_OVERFLOW_FAIL_CLOSED);
  EventBus bus;
  bus.attach(&c.table, &c);
  bus.size(small_sizing());
  EXPECT_EQ(bus.lossy_capacity(), 5u);
  EXPECT_EQ(bus.share_capacity(TND_EV_SECURITY), 1u);
  EXPECT_EQ(bus.share_capacity(TND_EV_ADMIN), 1u);
  EXPECT_EQ(bus.share_capacity(TND_EV_USAGE), 3u);
  EXPECT_EQ(bus.share_capacity(TND_EV_FAULT), 2u);
  EXPECT_EQ(bus.share_capacity(TND_EV_OPERATIONS), 0u) << "OPERATIONS has no share";

  // The driver thread: the lossy ring drops and counts; no other class is written.
  for (uint64_t r = 1; r <= 7; ++r) bus.op(TND_EV_OP_START, r, 0, 100, nullptr, 0);
  EXPECT_EQ(bus.dropped(TND_EV_OPERATIONS), 2u);
  const uint64_t writes = bus.writes();
  bus.op(TND_EV_USAGE_RECORD, 1, 0, 100, nullptr, 0);
  bus.op(TND_EV_FAULT_REPORT, 0, 0, 100, nullptr, 0);
  bus.op(TND_EV_SEC_ADMIT_REJECT, 0, 0, 100, nullptr, 0);
  EXPECT_EQ(bus.writes(), writes) << "the driver's call writes no usage, fault or security record";

  // SECURITY and ADMIN: each fills alone and fails closed.
  EXPECT_TRUE(bus.post(TND_EV_ADMIN_CACHE_RESET, 0, 0, nullptr, 0));
  EXPECT_FALSE(bus.post(TND_EV_ADMIN_CACHE_RESET, 0, 0, nullptr, 0)) << "full and fail-closed";
  EXPECT_EQ(bus.dropped(TND_EV_ADMIN), 1u) << "a refused record is counted";
  EXPECT_TRUE(bus.post(TND_EV_SEC_ADMIT_REJECT, 0, 0, nullptr, 0))
      << "a full ADMIN share takes no room from SECURITY";

  // FAULT: its own share of 2.
  EXPECT_TRUE(bus.post(TND_EV_FAULT_REPORT, 0, 0, nullptr, 0));
  EXPECT_TRUE(bus.post(TND_EV_FAULT_REPORT, 0, 0, nullptr, 0));
  EXPECT_FALSE(bus.post(TND_EV_FAULT_REPORT, 0, 0, nullptr, 0));
  EXPECT_EQ(bus.dropped(TND_EV_FAULT), 1u);

  // USAGE: a class has one way in. `post` does not write it.
  EXPECT_FALSE(bus.post(TND_EV_USAGE_RECORD, 1, 0, nullptr, 0));
  EXPECT_FALSE(bus.post(TND_EV_OP_START, 1, 0, nullptr, 0)) << "nor an OPERATIONS record";
  // Three places. A fourth request is refused at admission: no record, no drop.
  for (int i = 0; i < 3; ++i) EXPECT_EQ(bus.usage_reserve(), EventBus::Place::kHeld);
  EXPECT_EQ(bus.usage_reserve(), EventBus::Place::kRefused);
  bus.usage_give_back();  // one request never entered the waiting queue
  EXPECT_EQ(bus.usage_reserve(), EventBus::Place::kHeld) << "the place it gave back is free at once";
  bus.usage_give_back();
  tnd_usage u{};
  u.struct_size = sizeof(u);
  u.completion_tokens = 9;
  bus.usage_write(11, 5, &u);
  u.completion_tokens = 0;  // cancelled while waiting: zero tokens, still one record
  u.finish_reason = TND_FINISH_ABORT;
  bus.usage_write(12, 5, &u);
  EXPECT_EQ(bus.usage_reserve(), EventBus::Place::kHeld);
  EXPECT_EQ(bus.usage_reserve(), EventBus::Place::kRefused)
      << "a written record holds its place until drain has delivered it";
  bus.usage_give_back();

  EXPECT_EQ(bus.pump(0), 1u + 1u + 2u + 2u + 5u);  // security, admin, usage, fault, lossy
  size_t ops = 0, usage = 0, faults = 0;
  uint64_t last_op_seq = 0;
  for (const tnd_event &e : c.got) {
    if (e.kind == TND_EV_OP_START) { ++ops; last_op_seq = e.seq; }
    if (e.kind == TND_EV_USAGE_RECORD) {
      EXPECT_EQ(e.seq, usage) << "usage seq has no gap";
      EXPECT_EQ(e.req_id, 11u + usage);
      EXPECT_EQ(e.tenant_id, 5u);
      tnd_usage got{};
      std::memcpy(&got, e.payload, sizeof got);
      EXPECT_EQ(got.struct_size, sizeof(tnd_usage));
      EXPECT_EQ(got.completion_tokens, usage == 0 ? 9u : 0u);
      ++usage;
    }
    if (e.kind == TND_EV_FAULT_REPORT) EXPECT_EQ(e.seq, faults++) << "FAULT counts its own seq";
  }
  EXPECT_EQ(ops, 5u);
  EXPECT_EQ(last_op_seq, 4u) << "the two dropped records are seq 5 and 6: a visible gap";
  EXPECT_EQ(usage, 2u);
  EXPECT_EQ(faults, 2u);
  ASSERT_EQ(c.dropped.size(), static_cast<size_t>(TND_EV_N_CLASSES));
  EXPECT_EQ(c.dropped[TND_EV_OPERATIONS], 2u);
  EXPECT_EQ(c.dropped[TND_EV_ADMIN], 1u);
  EXPECT_EQ(c.dropped[TND_EV_FAULT], 1u);
  EXPECT_EQ(c.dropped[TND_EV_SECURITY], 0u);
  EXPECT_EQ(c.dropped[TND_EV_USAGE], 0u) << "no usage record is ever refused";
  for (int i = 0; i < 3; ++i)
    EXPECT_EQ(bus.usage_reserve(), EventBus::Place::kHeld) << "drain delivered: the places are free";
}

// The drain period is the provider's number, capped from the running config
// (tnd_events_drain_period_used): a provider that asks for 1,000 steps on a node
// whose waiting queue fills in ceil(8 / 4) = 2 steps gets 2, and the lossy ring
// and the USAGE share are sized with 2. A class nobody subscribed to gets no
// share and no ring.
TEST(EventBus, TheDrainPeriodIsCappedFromTheRunningConfigAndSizesTheQueues) {
  using tnd::plugin_host::EventBus;
  Collect c(TND_EV_OVERFLOW_FAIL_CLOSED);
  c.table.drain_period_steps = 1000;
  c.table.subscribe_mask = TND_EV_SUBSCRIBE(TND_EV_OPERATIONS) | TND_EV_SUBSCRIBE(TND_EV_USAGE);
  EventBus bus;
  bus.attach(&c.table, &c);
  EXPECT_EQ(bus.lossy_capacity(), 0u) << "nothing is sized from the plugin's number alone";
  tnd::plugin_host::EventsSizing s;
  s.http_threads = 8;
  s.row_cap = 4;
  s.waiting_queue_cap = 8;
  s.admit_cap_per_step = 4;
  s.fault_sources = 3;
  bus.size(s);
  EXPECT_EQ(bus.drain_period(), 2u);
  EXPECT_EQ(bus.lossy_capacity(), (4u + 4u * 4u) * 2u);
  EXPECT_EQ(bus.share_capacity(TND_EV_USAGE), (4u + 8u) + 4u * 2u);
  EXPECT_EQ(bus.share_capacity(TND_EV_SECURITY), 0u) << "not subscribed: no share";
  EXPECT_EQ(bus.share_capacity(TND_EV_ADMIN), 0u);
  EXPECT_EQ(bus.share_capacity(TND_EV_FAULT), 0u);
}

// events_pump(ctx, 0) has no bound (tnd_plugin.h): one call delivers every record
// queued when it starts, from the shares of the no-loss queue and the lossy ring.
// Each drain call carries the stride of this build's tnd_event.
TEST(EventBus, PumpZeroDeliversEveryQueuedRecordAndDrainGetsTheStride) {
  using tnd::plugin_host::EventBus;
  Collect c(TND_EV_OVERFLOW_FAIL_CLOSED);
  EventBus bus;
  bus.attach(&c.table, &c);
  bus.size(small_sizing());
  for (uint64_t r = 1; r <= 3; ++r) bus.op(TND_EV_OP_START, r, 0, 100, nullptr, 0);
  tnd_usage u{};
  u.struct_size = sizeof(u);
  for (uint64_t r = 1; r <= 2; ++r) {
    ASSERT_EQ(bus.usage_reserve(), EventBus::Place::kHeld);
    bus.usage_write(r, 0, &u);
  }
  ASSERT_TRUE(bus.post(TND_EV_ADMIN_CACHE_RESET, 0, 0, nullptr, 0));
  ASSERT_TRUE(bus.post(TND_EV_SEC_ADMIT_REJECT, 0, 0, nullptr, 0));

  EXPECT_EQ(bus.pump(0), 7u);
  EXPECT_EQ(c.got.size(), 7u);
  EXPECT_EQ(bus.pump(0), 0u) << "nothing is left";
  ASSERT_EQ(c.strides.size(), 1u) << "an empty pump does not call drain";
  EXPECT_EQ(c.strides[0], sizeof(tnd_event));
}

// events_pump(ctx, n) with n > 0 hands drain at most n records a call, in order,
// and with nothing dropped each class's seq runs 0, 1, 2, ... with no gap.
TEST(EventBus, PumpNBoundsACallAndSeqHasNoGapWhenNothingDrops) {
  using tnd::plugin_host::EventBus;
  Collect c(TND_EV_OVERFLOW_FAIL_CLOSED);
  EventBus bus;
  bus.attach(&c.table, &c);
  tnd::plugin_host::EventsSizing s = small_sizing();
  s.http_threads = 4;  // an ADMIN share of 4
  bus.size(s);
  for (int i = 0; i < 4; ++i) ASSERT_TRUE(bus.post(TND_EV_ADMIN_CACHE_RESET, 0, 0, nullptr, 0));
  for (uint64_t r = 1; r <= 5; ++r) bus.op(TND_EV_OP_START, r, 0, 100, nullptr, 0);

  EXPECT_EQ(bus.pump(3), 3u);
  EXPECT_EQ(c.got.size(), 3u);
  EXPECT_EQ(bus.pump(3), 3u) << "the last admin record, then two from the lossy ring";
  EXPECT_EQ(bus.pump(3), 3u);
  EXPECT_EQ(bus.pump(3), 0u);
  ASSERT_EQ(c.got.size(), 9u);

  uint64_t next_admin = 0, next_op = 0;
  for (const tnd_event &e : c.got) {
    if (e.kind == TND_EV_ADMIN_CACHE_RESET) EXPECT_EQ(e.seq, next_admin++);
    if (e.kind == TND_EV_OP_START) EXPECT_EQ(e.seq, next_op++);
  }
  EXPECT_EQ(next_admin, 4u);
  EXPECT_EQ(next_op, 5u);
  for (size_t cls = 0; cls < TND_EV_N_CLASSES; ++cls) EXPECT_EQ(bus.dropped(cls), 0u);
}

// Review of 2026-11-27. Under TND_EV_OVERFLOW_BLOCK a request that
// finds the USAGE share full waits in `usage_reserve`; it is not refused. The
// provider's next pump delivers the queued records, frees their places and wakes
// the waiter, which then holds a place. The two waits are test waits, UNMEASURED:
// 200 ms to see that the call has not returned, 5 s for it to return after the
// pump. If it never returns, detaching the provider ends the wait so the test
// fails instead of hanging.
TEST(EventBus, AUsageReserveUnderBlockWaitsOnAFullShareAndAPumpWakesIt) {
  using tnd::plugin_host::EventBus;
  Collect c(TND_EV_OVERFLOW_BLOCK);
  EventBus bus;
  bus.attach(&c.table, &c);
  bus.size(small_sizing());
  ASSERT_EQ(bus.share_capacity(TND_EV_USAGE), 3u);
  tnd_usage u{};
  u.struct_size = sizeof(u);
  for (uint64_t r = 1; r <= 3; ++r) {
    ASSERT_EQ(bus.usage_reserve(), EventBus::Place::kHeld);
    bus.usage_write(r, 0, &u);
  }
  std::atomic<int> returned{0};
  EventBus::Place got = EventBus::Place::kNone;
  std::thread waiter([&] {
    got = bus.usage_reserve();
    returned.store(1);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_EQ(returned.load(), 0) << "a full share under BLOCK waits; it does not refuse";
  EXPECT_EQ(bus.pump(0), 3u);
  for (int k = 0; k < 500 && returned.load() == 0; ++k)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  const bool woke = returned.load() != 0;
  EXPECT_TRUE(woke) << "the pump freed three places and must wake the waiter";
  if (!woke) bus.attach(nullptr, nullptr);
  waiter.join();
  if (woke) {
    EXPECT_EQ(got, EventBus::Place::kHeld);
    bus.usage_give_back();
  }
  EXPECT_EQ(bus.dropped(TND_EV_USAGE), 0u) << "waiting loses no record";
}

// The SECURITY and ADMIN shares have room from the moment a provider attaches,
// before any caller sizes them. A share of exactly 0 can never be drained into,
// so a post to it fails at once even when the provider asked to block; the
// refused record takes its seq and is counted. A FAULT writer never waits: with
// a provider that blocks, a full FAULT share still refuses at once.
TEST(EventBus, SharesHaveRoomFromAttachAZeroShareNeverWaitsAndFaultNeverBlocks) {
  using tnd::plugin_host::EventBus;
  Collect c(TND_EV_OVERFLOW_BLOCK);
  EventBus bus;
  bus.attach(&c.table, &c);
  EXPECT_EQ(bus.share_capacity(TND_EV_ADMIN), EventBus::load_time_share());
  EXPECT_EQ(bus.share_capacity(TND_EV_SECURITY), EventBus::load_time_share());
  EXPECT_GE(bus.share_capacity(TND_EV_ADMIN), 1u);
  EXPECT_EQ(bus.share_capacity(TND_EV_USAGE), 0u) << "no USAGE place before the config is known";
  EXPECT_EQ(bus.usage_reserve(), EventBus::Place::kRefused) << "a share of 0 never waits";
  EXPECT_TRUE(bus.post(TND_EV_ADMIN_MODEL_OPEN, 0, 0, "m", 1));  // seq 0

  bus.set_share_capacity(TND_EV_ADMIN, 0);
  EXPECT_EQ(bus.share_capacity(TND_EV_ADMIN), 1u) << "a share never drops the record it holds";
  EXPECT_EQ(bus.pump(0), 1u);
  bus.set_share_capacity(TND_EV_ADMIN, 0);
  EXPECT_FALSE(bus.post(TND_EV_ADMIN_MODEL_OPEN, 0, 0, "m", 1)) << "no wait on a share of 0";  // seq 1
  EXPECT_EQ(bus.dropped(TND_EV_ADMIN), 1u);

  bus.set_share_capacity(TND_EV_ADMIN, 4);
  EXPECT_TRUE(bus.post(TND_EV_ADMIN_MODEL_OPEN, 0, 0, "m", 1));  // seq 2

  // FAULT under a provider that blocks: these calls return, they do not wait.
  bus.set_share_capacity(TND_EV_FAULT, 1);
  EXPECT_TRUE(bus.post(TND_EV_FAULT_REPORT, 0, 0, nullptr, 0));   // seq 0
  EXPECT_FALSE(bus.post(TND_EV_FAULT_REPORT, 0, 0, nullptr, 0));  // seq 1, lost
  EXPECT_EQ(bus.dropped(TND_EV_FAULT), 1u);

  EXPECT_EQ(bus.pump(0), 2u);
  ASSERT_EQ(c.got.size(), 3u);
  EXPECT_EQ(c.got[0].seq, 0u);
  EXPECT_EQ(c.got[1].kind, static_cast<uint32_t>(TND_EV_ADMIN_MODEL_OPEN));
  EXPECT_EQ(c.got[1].seq, 2u) << "seq 1 was refused: the gap shows it";
  EXPECT_EQ(c.dropped[TND_EV_ADMIN], 1u);
  EXPECT_EQ(c.dropped[TND_EV_FAULT], 1u);
  EXPECT_TRUE(bus.post(TND_EV_FAULT_REPORT, 0, 0, nullptr, 0));  // seq 2: the gap is one record
  EXPECT_EQ(bus.pump(0), 1u);
  EXPECT_EQ(c.got.back().seq, 2u);
}

}  // namespace
