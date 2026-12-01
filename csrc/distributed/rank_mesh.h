#pragma once

// RankMesh — Phase 1 immutable rank/topology mesh
// (the distributed foundations design,
// Part A behavior steps 1-3).
//
// Host-only C++17: this TU compiles into libtnd_paged_core and links nothing
// but nlohmann_json. No CUDA, no hwloc, no NVML, no libibverbs, no libtorch —
// the actual hardware probe (csrc/distributed/hardware_inventory.{h,cpp})
// consumes this mesh from a separate, TND_ENABLE_RDMA-gated target, so the
// CPU/macOS build keeps its vendor-free core.
//
// Design contract (the plan's rank_mesh Dat + rank_assign Trn):
//   * Global ranks are FROZEN AT PARSE TIME by prefix-sum over the node order
//     declared in the manifest: R = sum_{j<i}(K_j) + local_worker_idx, where
//     K_j is node j's local_workers count. Arrival order is NEVER consulted,
//     so every process derives the same rank map from the same file — no
//     consensus round, no re-derivation, no epoch mutation.
//   * The mesh is immutable for the lifetime of one execution-group epoch.
//     epoch_id travels with the ranks; a newly discovered engine joins only by
//     forming a NEW epoch with a NEW mesh, never by mutating this one (the
//     sibling discovery/election fragment consumes epoch_id read-only).
//   * Local rank is the index within its node's local_workers (0..K_i-1). It
//     is NOT the visible CUDA ordinal: the ordinal is resolved by actual
//     enumeration at bootstrap (hardware_inventory.h). One process per GPU
//     with CUDA_VISIBLE_DEVICES=3 has local_rank 3 and ordinal 0 — the two
//     must not be conflated.
//   * TND_TP_RANK / TND_TP_WORLD_SIZE are TP-subgroup coordinates (the
//     execution group's tp_size and the within-group index), NOT global world
//     coordinates. validate_env_against_mesh checks every env var against its
//     OWN coordinate and never interchangeably; python/tnd/serve.py's
//     tp_rank -> cuda:<tp_rank> conflation is exactly the confusion this
//     schema is designed to make impossible.
//   * parse_rank_mesh is strict: unknown fields at every level, duplicate
//     node_id/node_ip/gpu_uuid (global) / gpu_pci_bdf (within a node), invalid
//     IPv4/IPv6 and PCI BDF literals, empty worker sets, ranks that do not
//     cover [0, world_size) exactly once, overlapping execution groups,
//     tp_size*ep_size != ranks.size(), and int32 overflow all throw
//     std::runtime_error naming the offending value. A malformed mesh is a
//     startup failure, never a degraded mode (plan composition rule 5: no
//     silent fallback).

#include <cstdint>
#include <string>
#include <vector>

namespace tnd::distributed {

// One GPU-owning worker process on a node. Identities are carried in three
// separate namespaces on purpose: gpu_uuid is global-unique (NVML), while the
// PCI BDFs are only per-node unique (the same bus address repeats across
// hosts). cuda_visible_devices is the optional, manifest-declared filter the
// bootstrap enumeration must reproduce.
struct LocalWorkerEntry {
  std::string worker_id;
  std::string gpu_uuid;             // global-unique (NVML UUID)
  std::string gpu_pci_bdf;          // per-node unique
  std::string nic_pci_bdf;          // per-node unique
  int32_t nic_port = 0;             // 1..65535
  std::string cuda_visible_devices; // optional, validated at enumeration
};

struct NodeEntry {
  std::string node_id;                         // global-unique, non-empty
  std::string node_ip;                         // validated IPv4/IPv6 literal
  std::vector<LocalWorkerEntry> local_workers; // explicitly ordered
};

// A TP/EP execution group. tp_size/ep_size describe the subgroup geometry and
// are NOT global world coordinates; ranks holds the group's global ranks in
// the order that defines the within-group index (tp_rank).
struct ExecutionGroup {
  std::string group_id;       // global-unique, non-empty
  int32_t tp_size = 0;        // 1..65535
  int32_t ep_size = 0;        // 1..65535
  std::vector<int32_t> ranks; // global ranks, size == tp_size * ep_size
};

struct RankMesh {
  int32_t schema_version = 0;
  std::string epoch_id; // immutable for this mesh's lifetime
  std::vector<NodeEntry> nodes;
  std::vector<ExecutionGroup> execution_groups;

  // W = sum_i(K_i), K_i = nodes[i].local_workers.size(). Throws
  // std::runtime_error if the sum does not fit int32.
  int32_t world_size() const;

  // Global rank by prefix-sum over node-local indices; NEVER arrival order.
  // Throws naming the node or the index when either is unknown/out of range.
  int32_t global_rank_for(const std::string &node_id,
                          int32_t local_worker_idx) const;

  // Local rank = local_worker_idx within its node (0..K_i-1). Throws naming
  // the node or the index when either is unknown/out of range.
  int32_t local_rank_for(const std::string &node_id,
                         int32_t local_worker_idx) const;

  // The within-group index (tp_rank) of a global rank: the position of
  // global_rank inside its owning ExecutionGroup::ranks. Throws when no
  // execution group owns the rank.
  int32_t group_rank_for(int32_t global_rank) const;

  // The execution group that owns a global rank, or nullptr when none does.
  const ExecutionGroup *group_for_rank(int32_t global_rank) const;

  // The node that owns a global rank. Throws when the rank is out of
  // [0, world_size) or is not owned by any execution group.
  const NodeEntry &node_for_rank(int32_t global_rank) const;
};

namespace detail {

// Overflow-checked accumulator used by RankMesh::world_size(). Declared here
// (rather than hidden in the .cpp) so the int32 guard is directly testable:
// materializing the 2^31 local workers that would trip it through
// world_size() is not feasible, so the guard would otherwise be untested.
// `running` is the sum so far, `count` the next node's K_i. Returns the new
// int32 sum; throws std::runtime_error naming the overflowing value.
int32_t checked_world_size_add(int64_t running, size_t count);

} // namespace detail

// Strict parse of a rank mesh manifest. See the header contract above for the
// full rejection list; every rejection throws std::runtime_error naming the
// offending value. Throws (naming the path) when the file cannot be read.
RankMesh parse_rank_mesh(const std::string &json_path);

// Validate the launcher environment against the mesh BEFORE any side effect.
// Each variable is checked against its OWN coordinate, never interchangeably:
//   TND_TP_WORLD_SIZE -> the process's execution-group tp_size
//   TND_TP_RANK       -> the group's within-group index (group_rank_for(RANK)
//                        when RANK is present, otherwise [0, tp_size))
//   RANK / WORLD_SIZE -> the global mesh (global rank range / world_size)
// The process's execution group is the one owning RANK. Only when RANK is
// absent is it inferred from the node — and then only if every rank of that
// node lives in ONE execution group; a node spanning several groups (two TP
// replicas on one host) leaves the TP coordinate genuinely ambiguous and
// throws, demanding RANK rather than validating against an arbitrary group.
// Unset variables are skipped (partial validation is a legal bootstrap state);
// a present-but-malformed variable throws, as does an unknown `node_id`, a
// RANK out of [0, world_size), or a RANK no group owns.
void validate_env_against_mesh(const RankMesh &mesh,
                               const std::string &node_id);

} // namespace tnd::distributed
