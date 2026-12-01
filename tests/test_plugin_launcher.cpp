// tnd-serve and the plugin host (the launcher half of the plugin host work).
//
// Each test runs the built tnd-serve with --dry-run --assume-node, so it probes no
// GPU and starts nothing: it prints the provider table, opens a configured model
// source, reads config.json, and prints the command it would exec. The fixture
// plugins are tests/plugins/fixture_plugin.c, built into TND_TEST_PLUGIN_DIR.
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cstdio>
#include <fstream>
#include <string>

namespace {

struct Launch {
  int code = -1;
  std::string out;  // stdout and stderr together
};

Launch run(const std::string &args, const std::string &env = "") {
  const std::string cmd = "env -u TND_PLUGIN_CONFIG -u TND_AUTOCONFIG_CHILD " + env + " " +
                          TND_SERVE_BIN + " --dry-run --assume-node b200x1 " + args + " 2>&1";
  Launch r;
  FILE *p = ::popen(cmd.c_str(), "r");
  if (p == nullptr) return r;
  std::array<char, 4096> buf;
  while (std::fgets(buf.data(), buf.size(), p)) r.out += buf.data();
  const int st = ::pclose(p);
  r.code = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
  return r;
}

int count(const std::string &hay, const std::string &needle) {
  int n = 0;
  for (size_t at = hay.find(needle); at != std::string::npos; at = hay.find(needle, at + 1)) ++n;
  return n;
}

class PluginLauncher : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = std::string(TND_TEST_PLUGIN_DIR) + "/launch-" + std::to_string(::getpid()) + "-" +
           ::testing::UnitTest::GetInstance()->current_test_info()->name();
    ::mkdir(dir_.c_str(), 0700);
    model_ = dir_ + "/model";
    ::mkdir(model_.c_str(), 0700);
    std::ofstream(model_ + "/config.json")
        << R"({"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":64,)"
           R"("num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":4,)"
           R"("intermediate_size":128,"vocab_size":100,"max_position_embeddings":2048})";
  }
  std::string config(const std::string &mode, const std::string &extra = "") {
    const std::string p = dir_ + "/plugins.json";
    std::ofstream(p) << R"({"version":1,"plugins":[{"name":"fx","path":")" << TND_TEST_PLUGIN_DIR
                     << "/libtnd_fx_" << mode << R"(.so","kinds":["model_source"])" << extra << "}]}";
    return p;
  }
  std::string dir_, model_;
};

TEST_F(PluginLauncher, NoConfigPrintsSixteenBuiltinRowsAndChangesNothingElse) {
  const Launch r = run("-- --model " + model_);
  EXPECT_EQ(r.code, 0) << r.out;
  EXPECT_EQ(count(r.out, "[tnd-serve] plugins: none configured"), 1) << r.out;
  EXPECT_EQ(count(r.out, "[tnd-serve] provider "), 16) << r.out;
  EXPECT_EQ(count(r.out, " = builtin."), 16) << r.out;
  EXPECT_EQ(r.out.find("TND_PLUGIN_CONFIG="), std::string::npos) << r.out;
  EXPECT_NE(r.out.find("python3 -m tnd.serve --model " + model_), std::string::npos) << r.out;
}

TEST_F(PluginLauncher, AModelSourcesRootFeedsTheConfigRead) {
  const std::string cfg = config("ms_ok", R"(,"config":{"root":")" + model_ + R"("})");
  const Launch r = run("--plugin-config " + cfg + " -- --model org/secret");
  ASSERT_EQ(r.code, 0) << r.out;
  EXPECT_NE(r.out.find("model source: opened org/secret -> " + model_), std::string::npos) << r.out;
  EXPECT_NE(r.out.find("(config.json: " + model_ + "/config.json;"), std::string::npos) << r.out;
  // The ranks get the file, by its absolute path, and keep the model's name.
  EXPECT_NE(r.out.find("TND_PLUGIN_CONFIG=" + cfg), std::string::npos) << r.out;
  EXPECT_NE(r.out.find("--model org/secret"), std::string::npos) << r.out;
}

TEST_F(PluginLauncher, TheFlagAfterTheDoubleDashBecomesTheEnvironment) {
  const std::string cfg = config("ms_ok", R"(,"config":{"root":")" + model_ + R"("})");
  const Launch r = run("-- --model org/secret --plugin-config " + cfg);
  ASSERT_EQ(r.code, 0) << r.out;
  EXPECT_NE(r.out.find("TND_PLUGIN_CONFIG=" + cfg), std::string::npos) << r.out;
  const std::string last = r.out.substr(r.out.rfind("TND_AUTOCONFIG_ARGS"));
  EXPECT_EQ(last.find("--plugin-config"), std::string::npos) << last;
}

TEST_F(PluginLauncher, AFailingModelSourceStopsEveryLaunchPath) {
  const Launch deny = run("--plugin-config " + config("ms_deny") + " -- --model org/secret");
  EXPECT_EQ(deny.code, 2) << deny.out;
  EXPECT_NE(deny.out.find("FATAL: model source fx.source: open org/secret"), std::string::npos)
      << deny.out;
  EXPECT_EQ(deny.out.find("TND_AUTOCONFIG_CHILD=1"), std::string::npos) << deny.out;  // no rank command

  // A library that does not load stops even the launches that read no config.json.
  const std::string missing = dir_ + "/missing.json";
  std::ofstream(missing) << R"({"version":1,"plugins":[{"name":"fx","path":")" << dir_
                         << R"(/none.so","kinds":["model_source"]}]})";
  for (const std::string &bypass : {std::string("--no-auto-config"), std::string("--expert-parallel-size 2")}) {
    const Launch r = run("--plugin-config " + missing + " -- " + bypass + " --model org/secret");
    EXPECT_EQ(r.code, 2) << bypass << "\n" << r.out;
    EXPECT_NE(r.out.find("a configured model source has no fallback"), std::string::npos) << r.out;
  }
  const Launch unreadable = run("", "TND_PLUGIN_CONFIG=" + dir_ + "/nope.json");
  EXPECT_EQ(unreadable.code, 2) << unreadable.out;
}

// Plan item P15: the host refuses a config file another user could rewrite,
// and the launcher turns that refusal into exit 2 before it prints any rank command.
TEST_F(PluginLauncher, AGroupWritableConfigStopsTheLaunch) {
  const std::string cfg = config("ms_ok", R"(,"config":{"root":")" + model_ + R"("})");
  ASSERT_EQ(::chmod(cfg.c_str(), 0664), 0);
  const Launch r = run("--plugin-config " + cfg + " -- --model org/secret");
  EXPECT_EQ(r.code, 2) << r.out;
  EXPECT_NE(r.out.find("FATAL: "), std::string::npos) << r.out;
  EXPECT_EQ(r.out.find("model source: opened"), std::string::npos) << r.out;
  EXPECT_EQ(r.out.find("TND_AUTOCONFIG_CHILD=1"), std::string::npos) << r.out;
}

// Carry of ABI A33 (plan P19): the host refuses an EVENTS provider whose drain period is 0
// when the process that runs EVENTS loads it. The launcher runs MODEL_SOURCE only, so it
// does not open that library: the launch goes on, the table says the rank resolves the
// kind, and the rank gets the config. The refusal is the rank's (PluginHost, rank role).
TEST_F(PluginLauncher, AnEventsOnlyPluginIsLeftToTheRank) {
  const std::string cfg = dir_ + "/events.json";
  std::ofstream(cfg) << R"({"version":1,"plugins":[{"name":"fx","path":")" << TND_TEST_PLUGIN_DIR
                     << R"(/libtnd_fx_ev_no_period.so","kinds":["events"]}]})";
  const Launch r = run("--plugin-config " + cfg + " -- --model " + model_);
  EXPECT_EQ(r.code, 0) << r.out;
  EXPECT_EQ(r.out.find("drain_period_steps"), std::string::npos) << r.out;  // not opened here
  EXPECT_EQ(count(r.out, "a plugin declares it; the process that runs it resolves it"), 1) << r.out;
  EXPECT_NE(r.out.find("provider model_source = builtin."), std::string::npos) << r.out;
  EXPECT_NE(r.out.find("TND_PLUGIN_CONFIG=" + cfg), std::string::npos) << r.out;
}

}  // namespace
