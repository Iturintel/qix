// Unit tests for the Phase 1 immutable rank mesh
// (csrc/distributed/rank_mesh.{h,cpp}).
//
// CPU-only and vendor-free: the parser is host machinery in libtnd_paged_core,
// so these tests link the core lib and touch no GPU, NIC, or network. Test
// manifests are written to files under the system temp directory — the parser
// contract is "parse a manifest file", not "parse a string" — so the suite is
// self-contained with no fixture directory.

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "csrc/distributed/rank_mesh.h"

namespace tnd {
namespace distributed {
namespace {

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

// Canonical 2-node / 5-rank mesh: K_0 = 2, K_1 = 3, one 5-rank group. node-0
// and node-1 deliberately share gpu_pci_bdf "0000:01:00.0" — a BDF is only
// per-node unique, so the shared bus address MUST parse.
const char *const kValidMeshJson = R"json({
  "schema_version": 1,
  "epoch_id": "eg-2026-09-20T00:00:00Z-node-0-init",
  "execution_groups": [
    {"group_id": "tp-0", "tp_size": 5, "ep_size": 1, "ranks": [0, 1, 2, 3, 4]}
  ],
  "nodes": [
    {
      "node_id": "node-0",
      "node_ip": "10.0.0.1",
      "local_workers": [
        {"worker_id": "w0", "gpu_uuid": "GPU-aaaa", "gpu_pci_bdf": "0000:01:00.0", "nic_pci_bdf": "0000:81:00.0", "nic_port": 1, "cuda_visible_devices": "0"},
        {"worker_id": "w1", "gpu_uuid": "GPU-bbbb", "gpu_pci_bdf": "0000:02:00.0", "nic_pci_bdf": "0000:82:00.0", "nic_port": 1}
      ]
    },
    {
      "node_id": "node-1",
      "node_ip": "10.0.0.2",
      "local_workers": [
        {"worker_id": "w0", "gpu_uuid": "GPU-cccc", "gpu_pci_bdf": "0000:01:00.0", "nic_pci_bdf": "0000:81:00.0", "nic_port": 1},
        {"worker_id": "w1", "gpu_uuid": "GPU-dddd", "gpu_pci_bdf": "0000:02:00.0", "nic_pci_bdf": "0000:82:00.0", "nic_port": 1},
        {"worker_id": "w2", "gpu_uuid": "GPU-eeee", "gpu_pci_bdf": "0000:03:00.0", "nic_pci_bdf": "0000:83:00.0", "nic_port": 1}
      ]
    }
  ]
})json";

// A one-node / one-rank mesh used where a minimal manifest reads better than a
// surgical edit of the canonical one (empty workers, missing fields).
const char *const kMinimalValidMeshJson = R"json({
  "schema_version": 1,
  "epoch_id": "eg-min",
  "execution_groups": [{"group_id": "tp-0", "tp_size": 1, "ep_size": 1, "ranks": [0]}],
  "nodes": [{"node_id": "node-0", "node_ip": "10.0.0.1", "local_workers": [{"worker_id": "w0", "gpu_uuid": "GPU-a", "gpu_pci_bdf": "0000:01:00.0", "nic_pci_bdf": "0000:81:00.0", "nic_port": 1}]}]
})json";

const char *const kEmptyWorkersMeshJson = R"json({
  "schema_version": 1,
  "epoch_id": "eg-min",
  "execution_groups": [{"group_id": "tp-0", "tp_size": 1, "ep_size": 1, "ranks": [0]}],
  "nodes": [{"node_id": "node-0", "node_ip": "10.0.0.1", "local_workers": []}]
})json";

// The canonical group array, verbatim, so group-geometry variants replace an
// exact fragment instead of guessing at whitespace.
const char *const kCanonicalGroupFragment =
    R"json({"group_id": "tp-0", "tp_size": 5, "ep_size": 1, "ranks": [0, 1, 2, 3, 4]})json";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Writes a manifest to a uniquely named temp file; removes it at scope exit.
class TempMeshFile {
public:
  explicit TempMeshFile(const std::string &body) {
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = fs::temp_directory_path() /
            ("tnd_rank_mesh_" + std::to_string(stamp) + "_" +
             std::to_string(counter_++) + ".json");
    std::ofstream out(path_, std::ios::binary | std::ios::trunc);
    out << body;
    out.close();
  }
  ~TempMeshFile() {
    std::error_code ec;
    fs::remove(path_, ec);
  }
  TempMeshFile(const TempMeshFile &) = delete;
  TempMeshFile &operator=(const TempMeshFile &) = delete;
  std::string path() const { return path_.string(); }

private:
  static int counter_;
  fs::path path_;
};
int TempMeshFile::counter_ = 0;

// Saves and restores the four launcher variables around a test, and UNSETS all
// of them on construction so an ambient environment cannot leak into a case.
class EnvGuard {
public:
  EnvGuard() {
    for (const char *name : kNames) {
      const char *current = std::getenv(name);
      if (current != nullptr) {
        saved_.emplace_back(name, current);
      } else {
        cleared_.emplace_back(name);
      }
      ::unsetenv(name);
    }
  }
  ~EnvGuard() {
    for (const auto &kv : saved_)
      ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
    for (const std::string &name : cleared_)
      ::unsetenv(name.c_str());
  }
  EnvGuard(const EnvGuard &) = delete;
  EnvGuard &operator=(const EnvGuard &) = delete;

  static void set(const char *name, const std::string &value) {
    ::setenv(name, value.c_str(), 1);
  }

private:
  static constexpr const char *kNames[4] = {"TND_TP_RANK", "TND_TP_WORLD_SIZE",
                                            "RANK", "WORLD_SIZE"};
  std::vector<std::pair<std::string, std::string>> saved_;
  std::vector<std::string> cleared_;
};

std::string replace_once(std::string text, const std::string &from,
                         const std::string &to) {
  const size_t pos = text.find(from);
  EXPECT_NE(pos, std::string::npos) << "fixture fragment not found: " << from;
  if (pos == std::string::npos)
    return text;
  text.replace(pos, from.size(), to);
  return text;
}

// Appends a top-level field to a JSON object string (before its final brace).
std::string with_top_level_field(std::string text, const std::string &field) {
  const size_t pos = text.rfind('}');
  EXPECT_NE(pos, std::string::npos);
  if (pos == std::string::npos)
    return text;
  text.insert(pos, "," + field);
  return text;
}

template <typename Fn>
void expect_runtime_error_containing(Fn &&fn, const std::string &needle) {
  try {
    fn();
    FAIL() << "expected std::runtime_error containing '" << needle << "'";
  } catch (const std::runtime_error &e) {
    const std::string message = e.what();
    EXPECT_NE(message.find(needle), std::string::npos)
        << "expected the message to contain '" << needle
        << "', got: " << message;
  }
}

// Parses `body` through a temp manifest file.
RankMesh parse_body(const std::string &body) {
  TempMeshFile file(body);
  return parse_rank_mesh(file.path());
}

// ---------------------------------------------------------------------------
// Test 1 — frozen rank assignment over a heterogeneous mesh
// ---------------------------------------------------------------------------

TEST(RankMeshParse, ValidMeshFreezesRanksByPrefixSum) {
  const RankMesh mesh = parse_body(kValidMeshJson);

  EXPECT_EQ(mesh.schema_version, 1);
  EXPECT_EQ(mesh.epoch_id, "eg-2026-09-20T00:00:00Z-node-0-init");
  ASSERT_EQ(mesh.nodes.size(), 2u);
  ASSERT_EQ(mesh.execution_groups.size(), 1u);
  EXPECT_EQ(mesh.world_size(), 5);

  // Global rank = prefix sum of preceding node sizes + local index.
  EXPECT_EQ(mesh.global_rank_for("node-0", 0), 0);
  EXPECT_EQ(mesh.global_rank_for("node-0", 1), 1);
  EXPECT_EQ(mesh.global_rank_for("node-1", 0), 2);
  EXPECT_EQ(mesh.global_rank_for("node-1", 2), 4);

  // Local rank is the node-local index, not a re-derived global.
  EXPECT_EQ(mesh.local_rank_for("node-0", 0), 0);
  EXPECT_EQ(mesh.local_rank_for("node-1", 2), 2);

  // Within-group (tp_rank) index is the position inside the owning group.
  const ExecutionGroup *group = mesh.group_for_rank(3);
  ASSERT_NE(group, nullptr);
  EXPECT_EQ(group->group_id, "tp-0");
  EXPECT_EQ(group->tp_size, 5);
  EXPECT_EQ(group->ep_size, 1);
  EXPECT_EQ(mesh.group_rank_for(0), 0);
  EXPECT_EQ(mesh.group_rank_for(3), 3);
  EXPECT_EQ(mesh.group_rank_for(4), 4);

  EXPECT_EQ(mesh.node_for_rank(0).node_id, "node-0");
  EXPECT_EQ(mesh.node_for_rank(1).node_id, "node-0");
  EXPECT_EQ(mesh.node_for_rank(2).node_id, "node-1");
  EXPECT_EQ(mesh.node_for_rank(4).node_id, "node-1");

  // Optional visible-device string is carried through when present, and the
  // absent one stays empty rather than being invented.
  EXPECT_EQ(mesh.nodes[0].local_workers[0].cuda_visible_devices, "0");
  EXPECT_EQ(mesh.nodes[0].local_workers[1].cuda_visible_devices, "");
  EXPECT_EQ(mesh.nodes[0].local_workers[0].nic_port, 1);
  EXPECT_EQ(mesh.nodes[1].local_workers[2].gpu_uuid, "GPU-eeee");
}

TEST(RankMeshParse, RanksAndGroupsThatDoNotCoverTheWorldAreRejected) {
  // Gap: a 4-rank group over a 5-rank world leaves rank 4 unowned.
  expect_runtime_error_containing(
      [&] {
        parse_body(replace_once(
            kValidMeshJson, kCanonicalGroupFragment,
            R"json({"group_id": "tp-0", "tp_size": 4, "ep_size": 1, "ranks": [0, 1, 2, 3]})json"));
      },
      "not covered");

  // Duplicate rank inside one group (kept consistent with tp_size so the
  // coverage check, not the geometry check, is what fires).
  expect_runtime_error_containing(
      [&] {
        parse_body(replace_once(
            kValidMeshJson, kCanonicalGroupFragment,
            R"json({"group_id": "tp-0", "tp_size": 5, "ep_size": 1, "ranks": [0, 1, 2, 3, 3]})json"));
      },
      "duplicate rank 3");

  // Rank beyond the world.
  expect_runtime_error_containing(
      [&] {
        parse_body(replace_once(
            kValidMeshJson, kCanonicalGroupFragment,
            R"json({"group_id": "tp-0", "tp_size": 5, "ep_size": 1, "ranks": [0, 1, 2, 3, 5]})json"));
      },
      "out of range");

  // Negative rank.
  expect_runtime_error_containing(
      [&] {
        parse_body(replace_once(
            kValidMeshJson, kCanonicalGroupFragment,
            R"json({"group_id": "tp-0", "tp_size": 5, "ep_size": 1, "ranks": [-1, 0, 1, 2, 3]})json"));
      },
      "negative rank");

  // Overlap: rank 2 is owned by two execution groups.
  expect_runtime_error_containing(
      [&] {
        parse_body(replace_once(
            kValidMeshJson, kCanonicalGroupFragment,
            R"json({"group_id": "tp-0", "tp_size": 3, "ep_size": 1, "ranks": [0, 1, 2]},
                                       {"group_id": "tp-1", "tp_size": 3, "ep_size": 1, "ranks": [2, 3, 4]})json"));
      },
      "overlapping execution groups");

  // Duplicate group_id.
  expect_runtime_error_containing(
      [&] {
        parse_body(replace_once(
            kValidMeshJson, kCanonicalGroupFragment,
            R"json({"group_id": "tp-0", "tp_size": 3, "ep_size": 1, "ranks": [0, 1, 2]},
                                       {"group_id": "tp-0", "tp_size": 2, "ep_size": 1, "ranks": [3, 4]})json"));
      },
      "duplicate group_id 'tp-0'");
}

TEST(RankMeshParse, DisjointGroupsResolveTheirOwnWithinGroupIndex) {
  const std::string body = replace_once(
      kValidMeshJson, kCanonicalGroupFragment,
      R"json({"group_id": "tp-0", "tp_size": 3, "ep_size": 1, "ranks": [0, 1, 2]},
             {"group_id": "tp-1", "tp_size": 2, "ep_size": 1, "ranks": [3, 4]})json");
  const RankMesh mesh = parse_body(body);

  ASSERT_EQ(mesh.execution_groups.size(), 2u);
  ASSERT_NE(mesh.group_for_rank(3), nullptr);
  EXPECT_EQ(mesh.group_for_rank(3)->group_id, "tp-1");
  EXPECT_EQ(mesh.group_for_rank(3)->tp_size, 2);
  EXPECT_EQ(mesh.group_rank_for(0), 0);
  EXPECT_EQ(mesh.group_rank_for(2), 2);
  EXPECT_EQ(mesh.group_rank_for(3), 0); // first rank of tp-1
  EXPECT_EQ(mesh.group_rank_for(4), 1);
}

TEST(RankMeshParse, GroupGeometryMustEqualTpTimesEp) {
  expect_runtime_error_containing(
      [&] {
        parse_body(replace_once(
            kValidMeshJson, kCanonicalGroupFragment,
            R"json({"group_id": "tp-0", "tp_size": 5, "ep_size": 2, "ranks": [0, 1, 2, 3, 4]})json"));
      },
      "tp_size(5) * ep_size(2)");

  // tp_size = 0 is out of the declared [1,65535] range.
  expect_runtime_error_containing(
      [&] {
        parse_body(replace_once(
            kValidMeshJson, kCanonicalGroupFragment,
            R"json({"group_id": "tp-0", "tp_size": 0, "ep_size": 1, "ranks": [0, 1, 2, 3, 4]})json"));
      },
      "tp_size");
}

TEST(RankMeshParse, DuplicateIdentitiesAreRejected) {
  // Same GPU UUID under two different nodes: UUIDs are global-unique.
  expect_runtime_error_containing(
      [&] {
        parse_body(replace_once(kValidMeshJson,
                                R"json("gpu_uuid": "GPU-cccc")json",
                                R"json("gpu_uuid": "GPU-aaaa")json"));
      },
      "duplicate gpu_uuid 'GPU-aaaa'");

  // Same BDF within one node: rejected (and the canonical fixture proves the
  // same BDF across two nodes is fine).
  expect_runtime_error_containing(
      [&] {
        parse_body(replace_once(kValidMeshJson,
                                R"json("gpu_pci_bdf": "0000:02:00.0")json",
                                R"json("gpu_pci_bdf": "0000:01:00.0")json"));
      },
      "duplicate gpu_pci_bdf '0000:01:00.0' within node 'node-0'");

  expect_runtime_error_containing(
      [&] {
        parse_body(replace_once(kValidMeshJson,
                                R"json("node_id": "node-1")json",
                                R"json("node_id": "node-0")json"));
      },
      "duplicate node_id 'node-0'");

  expect_runtime_error_containing(
      [&] {
        parse_body(replace_once(kValidMeshJson,
                                R"json("node_ip": "10.0.0.2")json",
                                R"json("node_ip": "10.0.0.1")json"));
      },
      "duplicate node_ip '10.0.0.1'");
}

TEST(RankMeshParse, StrictSchemaRejectsUnknownAndMalformedFields) {
  // Unknown field at every level of the manifest.
  expect_runtime_error_containing(
      [&] {
        parse_body(
            with_top_level_field(kValidMeshJson, R"json("extra": 1)json"));
      },
      "unknown field 'extra'");
  expect_runtime_error_containing(
      [&] {
        parse_body(
            replace_once(kValidMeshJson, R"json("node_ip": "10.0.0.1")json",
                         R"json("node_ip": "10.0.0.1", "node_extra": 1)json"));
      },
      "unknown field 'node_extra'");
  expect_runtime_error_containing(
      [&] {
        parse_body(
            replace_once(kValidMeshJson, R"json("worker_id": "w0")json",
                         R"json("worker_id": "w0", "worker_extra": true)json"));
      },
      "unknown field 'worker_extra'");
  expect_runtime_error_containing(
      [&] {
        parse_body(
            replace_once(kValidMeshJson, R"json("group_id": "tp-0")json",
                         R"json("group_id": "tp-0", "group_extra": 1)json"));
      },
      "unknown field 'group_extra'");

  // schema_version mismatch.
  expect_runtime_error_containing(
      [&] {
        parse_body(replace_once(kValidMeshJson,
                                R"json("schema_version": 1)json",
                                R"json("schema_version": 2)json"));
      },
      "schema_version 2");

  // Empty identity strings.
  expect_runtime_error_containing(
      [&] {
        parse_body(replace_once(
            kValidMeshJson,
            R"json("epoch_id": "eg-2026-09-20T00:00:00Z-node-0-init")json",
            R"json("epoch_id": "")json"));
      },
      "epoch_id must be non-empty");
  expect_runtime_error_containing(
      [&] {
        parse_body(replace_once(kValidMeshJson,
                                R"json("node_id": "node-0")json",
                                R"json("node_id": "")json"));
      },
      "node_id must be non-empty");

  // A node with no GPU workers cannot own a rank.
  expect_runtime_error_containing([&] { parse_body(kEmptyWorkersMeshJson); },
                                  "local_workers must be non-empty");

  // Missing required field.
  expect_runtime_error_containing(
      [&] {
        parse_body(replace_once(kMinimalValidMeshJson,
                                R"json("node_ip": "10.0.0.1", )json", ""));
      },
      "missing required field 'node_ip'");

  // nic_port outside [1,65535].
  expect_runtime_error_containing(
      [&] {
        parse_body(replace_once(kMinimalValidMeshJson,
                                R"json("nic_port": 1)json",
                                R"json("nic_port": 0)json"));
      },
      "nic_port");
  expect_runtime_error_containing(
      [&] {
        parse_body(replace_once(kMinimalValidMeshJson,
                                R"json("nic_port": 1)json",
                                R"json("nic_port": 70000)json"));
      },
      "nic_port");
}

TEST(RankMeshParse, IpAndBdfLiteralsAreValidated) {
  const std::string valid_bdf = R"json("gpu_pci_bdf": "0000:01:00.0")json";
  const std::string valid_v4 = R"json("node_ip": "10.0.0.1")json";

  for (const char *bad :
       {"10.0.0.999", "10.0.0", "300.1.1.1", "10.0.0.1.5", "not-an-ip",
        "192.168.0.01", "fd00:::1", "1:2:3:4:5:6:7", "1:2:3:4:5:6:7:8:9"}) {
    const std::string body = replace_once(
        kValidMeshJson, valid_v4,
        R"json("node_ip": ")json" + std::string(bad) + R"json(")json");
    expect_runtime_error_containing([&] { parse_body(body); },
                                    "is not a valid IPv4/IPv6");
  }

  for (const char *bad : {"0000:01:00.00", "000:01:00.0", "0000:01:00.g",
                          "0000-01:00.0", "0000:01:00"}) {
    const std::string body = replace_once(
        kValidMeshJson, valid_bdf,
        R"json("gpu_pci_bdf": ")json" + std::string(bad) + R"json(")json");
    expect_runtime_error_containing([&] { parse_body(body); }, "must match");
  }

  // IPv6 literals that ARE legal parse cleanly (the validator is not a
  // reject-everything filter).
  const std::string v6 = replace_once(
      replace_once(kValidMeshJson, valid_v4, R"json("node_ip": "fd00::1")json"),
      R"json("node_ip": "10.0.0.2")json", R"json("node_ip": "::1")json");
  EXPECT_EQ(parse_body(v6).world_size(), 5);
}

TEST(RankMeshParse, UnknownFileAndMalformedJsonAreLoud) {
  expect_runtime_error_containing(
      [&] { parse_rank_mesh("/nonexistent/tnd/rank_mesh_manifest.json"); },
      "cannot open manifest");
  expect_runtime_error_containing([&] { parse_body("{ this is not json"); },
                                  "is not valid JSON");
}

TEST(RankMeshParse, UnknownNodeIndexAndRankLookupsThrow) {
  const RankMesh mesh = parse_body(kValidMeshJson);

  expect_runtime_error_containing([&] { mesh.global_rank_for("node-9", 0); },
                                  "unknown node_id 'node-9'");
  expect_runtime_error_containing([&] { mesh.global_rank_for("node-0", 2); },
                                  "no local_worker_idx 2");
  expect_runtime_error_containing([&] { mesh.global_rank_for("node-0", -1); },
                                  "no local_worker_idx -1");
  expect_runtime_error_containing([&] { mesh.local_rank_for("node-1", 3); },
                                  "no local_worker_idx 3");
  expect_runtime_error_containing([&] { mesh.local_rank_for("node-9", 0); },
                                  "unknown node_id 'node-9'");

  // group_for_rank returns nullptr when nothing owns the rank; the throwing
  // accessors name the rank.
  EXPECT_EQ(mesh.group_for_rank(9), nullptr);
  EXPECT_EQ(mesh.group_for_rank(-1), nullptr);
  expect_runtime_error_containing([&] { mesh.group_rank_for(9); },
                                  "rank 9 is not owned by any execution group");
  expect_runtime_error_containing([&] { mesh.node_for_rank(9); },
                                  "rank 9 is not owned by any execution group");
}

TEST(RankMeshWorldSize, Int32OverflowIsRejected) {
  // world_size() sums the per-node local-worker counts behind an int32 guard.
  // The guard cannot be reached through parse_rank_mesh (it would take 2^31
  // worker entries materialized on disk and in memory), so the checked
  // accumulator world_size() calls per node is driven directly.
  EXPECT_EQ(detail::checked_world_size_add(0, 2), 2);
  EXPECT_EQ(detail::checked_world_size_add(2, 3), 5);
  EXPECT_EQ(detail::checked_world_size_add(
                0, static_cast<size_t>(std::numeric_limits<int32_t>::max())),
            std::numeric_limits<int32_t>::max());
  EXPECT_THROW(
      detail::checked_world_size_add(std::numeric_limits<int32_t>::max(), 1),
      std::runtime_error);
  EXPECT_THROW(
      detail::checked_world_size_add(
          0, static_cast<size_t>(std::numeric_limits<int32_t>::max()) + 1),
      std::runtime_error);
}

// ---------------------------------------------------------------------------
// Test 2 — env validation, each variable against its own coordinate
// ---------------------------------------------------------------------------

TEST(RankMeshEnvValidation, EachVariableIsCheckedAgainstItsOwnCoordinate) {
  EnvGuard env;
  const RankMesh mesh = parse_body(kValidMeshJson);

  // TND_TP_WORLD_SIZE / TND_TP_RANK are the subgroup geometry; RANK /
  // WORLD_SIZE are the global mesh. All four agree here (rank 3 is the 4th of
  // the group's 5 ranks).
  EnvGuard::set("TND_TP_WORLD_SIZE", "5");
  EnvGuard::set("TND_TP_RANK", "3");
  EnvGuard::set("RANK", "3");
  EnvGuard::set("WORLD_SIZE", "5");
  EXPECT_NO_THROW(validate_env_against_mesh(mesh, "node-0"));
  EXPECT_NO_THROW(validate_env_against_mesh(mesh, "node-1"));

  // TP subgroup size disagrees with the group's tp_size.
  EnvGuard::set("TND_TP_WORLD_SIZE", "4");
  expect_runtime_error_containing(
      [&] { validate_env_against_mesh(mesh, "node-0"); }, "TND_TP_WORLD_SIZE");
  EnvGuard::set("TND_TP_WORLD_SIZE", "5");

  // Global rank outside the mesh.
  EnvGuard::set("RANK", "5");
  expect_runtime_error_containing(
      [&] { validate_env_against_mesh(mesh, "node-0"); }, "env RANK=5");
  EnvGuard::set("RANK", "3");

  // TP rank outside [0, tp_size).
  EnvGuard::set("TND_TP_RANK", "5");
  expect_runtime_error_containing(
      [&] { validate_env_against_mesh(mesh, "node-0"); }, "TND_TP_RANK");
  EnvGuard::set("TND_TP_RANK", "3");

  // TP rank inconsistent with the global rank it claims to accompany
  // (rank 3's within-group index is 3, not 1).
  EnvGuard::set("TND_TP_RANK", "1");
  expect_runtime_error_containing(
      [&] { validate_env_against_mesh(mesh, "node-0"); }, "TND_TP_RANK");

  // WORLD_SIZE disagrees with the mesh world size.
  EnvGuard::set("TND_TP_RANK", "3");
  EnvGuard::set("WORLD_SIZE", "4");
  expect_runtime_error_containing(
      [&] { validate_env_against_mesh(mesh, "node-0"); }, "WORLD_SIZE");
}

TEST(RankMeshEnvValidation, UnsetVariablesAreSkippedAndUnknownNodesThrow) {
  EnvGuard env;
  const RankMesh mesh = parse_body(kValidMeshJson);

  // Nothing set: partial validation is a legal bootstrap state.
  EXPECT_NO_THROW(validate_env_against_mesh(mesh, "node-0"));

  // Only the global coordinates set.
  EnvGuard::set("RANK", "0");
  EnvGuard::set("WORLD_SIZE", "5");
  EXPECT_NO_THROW(validate_env_against_mesh(mesh, "node-0"));

  // Only the TP coordinates set (no RANK to pin the group index).
  ::unsetenv("RANK");
  ::unsetenv("WORLD_SIZE");
  EnvGuard::set("TND_TP_RANK", "4");
  EnvGuard::set("TND_TP_WORLD_SIZE", "5");
  EXPECT_NO_THROW(validate_env_against_mesh(mesh, "node-1"));

  expect_runtime_error_containing(
      [&] { validate_env_against_mesh(mesh, "node-9"); },
      "unknown node_id 'node-9'");

  // A malformed value is a loud failure, not a skipped check.
  EnvGuard::set("RANK", "abc");
  expect_runtime_error_containing(
      [&] { validate_env_against_mesh(mesh, "node-0"); }, "RANK");
}

} // namespace
} // namespace distributed
} // namespace tnd
