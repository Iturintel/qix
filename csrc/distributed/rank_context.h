#pragma once

// RankContext — the per-process rank/placement tuple produced from an immutable
// rank mesh (csrc/distributed/rank_mesh.h), host-only and vendor-free.
//
// This header is compiled into `tnd_paged_core` (the C++-only shared lib — no
// CUDA, no hwloc, no ibverbs, no libtorch). It therefore includes ONLY the rank
// mesh header plus the standard library. Nothing here probes hardware: the
// visible CUDA ordinal is NOT derived from rank or worker index and is NOT
// computed in this file — it is resolved by ACTUAL device enumeration in the
// native backend (hardware_inventory.cpp) and is left at -1 here.
//
// Contract (plan:
// the distributed foundations design, Behavior
// step 3):
//   * `cuda_ordinal` is resolved by CUDA enumeration, never inferred from rank.
//     With one process per GPU and CUDA_VISIBLE_DEVICES=3 the process-visible
//     ordinal is 0 while local_rank is 3 — they are separate and correctly
//     diverge. This file must never synthesize a value for it.
//   * `local_rank` is the index within the node's `local_workers`
//   (heterogeneous
//     per-node sizes are allowed: K_i varies per node).
//   * `group_rank` is the WITHIN-GROUP index (tp_rank) obtained from
//     RankMesh::group_rank_for — never arrival order, never a global rank.
//   * There is NO process singleton: every build_rank_context() call parses the
//     manifest and builds a FRESH context. Two calls never share mutable state.
//   * Every inconsistency (node absent from the mesh, RANK belonging to another
//     node, malformed RANK, local rank out of range, global rank with no owning
//     execution group, env disagreeing with the mesh) throws
//     std::runtime_error before any field is published. There is no partial or
//     "best effort" context.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>

#include "csrc/distributed/rank_mesh.h"

namespace tnd::distributed {

// Immutable-for-the-mesh's-lifetime per-process placement tuple. Plain struct:
// all fields public, no invariants beyond those build_rank_context enforces.
struct RankContext {
  int32_t global_rank = -1;
  int32_t world_size = -1;
  int32_t local_rank = -1;       // index within this node's local_workers
  int32_t local_world_size = -1; // K_i for this node
  int32_t group_rank = -1;       // tp_rank: within-group index
  int32_t cuda_ordinal = -1;     // process-visible CUDA device, resolved by
                                 // enumeration in the native backend — NOT
                                 // derived from global_rank/local_rank here.
  std::string gpu_uuid;          // global-unique
  std::string gpu_pci_bdf;       // per-node unique
  std::string nic_pci_bdf;       // per-node unique
  int32_t nic_port = -1;
  std::string node_id;
  std::string node_ip;
  std::string epoch_id; // immutable for this mesh's lifetime
  std::shared_ptr<RankMesh> mesh;

  // Read-only epoch endpoint consumed by the sibling discovery/election
  // fragment (it binds to this mesh epoch; a newly discovered engine joins only
  // by forming/joining a NEW epoch — discovery never mutates this one). Mirrors
  // RankContext::epoch_id, exposed as a call so the pybind module can bind
  // `rank_context.mesh_epoch_id()` directly.
  std::string mesh_epoch_id() const { return epoch_id; }
};

namespace rank_context_detail {

// Node identity: TND_NODE_ID override, else the hostname. Loud on failure —
// an empty/unresolvable identity would silently match no mesh node.
inline std::string resolve_node_id() {
  if (const char *env = std::getenv("TND_NODE_ID");
      env != nullptr && *env != '\0') {
    return std::string(env);
  }
  char buf[256] = {0};
  if (::gethostname(buf, sizeof(buf) - 1) != 0) {
    throw std::runtime_error(
        "rank context: gethostname() failed and TND_NODE_ID is unset; set "
        "TND_NODE_ID to the mesh node_id for this host");
  }
  buf[sizeof(buf) - 1] = '\0';
  if (buf[0] == '\0') {
    throw std::runtime_error(
        "rank context: hostname is empty and TND_NODE_ID is unset; set "
        "TND_NODE_ID to the mesh node_id for this host");
  }
  return std::string(buf);
}

// Strict decimal parse of an env var (no trailing garbage, no sign, no
// whitespace): a malformed launcher coordinate must abort, not coerce.
inline int32_t parse_rank_env(const char *name, const char *value) {
  if (value == nullptr || *value == '\0') {
    throw std::runtime_error(std::string("rank context: env ") + name +
                             " is empty");
  }
  int64_t parsed = 0;
  for (const char *p = value; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9') {
      throw std::runtime_error(std::string("rank context: env ") + name +
                               " is not a non-negative decimal integer: '" +
                               value + "'");
    }
    parsed = parsed * 10 + (*p - '0');
    if (parsed > static_cast<int64_t>(INT32_MAX)) {
      throw std::runtime_error(std::string("rank context: env ") + name +
                               " exceeds int32 range: '" + value + "'");
    }
  }
  return static_cast<int32_t>(parsed);
}

} // namespace rank_context_detail

// Parse the manifest, resolve THIS process's identity from the environment,
// validate the environment against the mesh, and return a freshly built
// context. Throws std::runtime_error on any mismatch. No process singleton.
inline std::shared_ptr<RankContext>
build_rank_context(const std::string &manifest_path) {
  // parse_rank_mesh validates the schema strictly (duplicates, unknown fields,
  // overlap, coverage) and freezes ranks at parse time.
  auto mesh = std::make_shared<RankMesh>(parse_rank_mesh(manifest_path));

  const std::string node_id = rank_context_detail::resolve_node_id();

  const NodeEntry *node = nullptr;
  for (const NodeEntry &candidate : mesh->nodes) {
    if (candidate.node_id == node_id) {
      node = &candidate;
      break;
    }
  }
  if (node == nullptr) {
    throw std::runtime_error("rank context: node '" + node_id +
                             "' is not present in rank mesh " + manifest_path);
  }
  if (node->local_workers.empty()) {
    // parse_rank_mesh already rejects this; keep the guard so this TU never
    // indexes an empty vector even if the parser contract drifts.
    throw std::runtime_error("rank context: node '" + node_id +
                             "' declares no local_workers in rank mesh " +
                             manifest_path);
  }

  // Which worker of this node is this process? The launcher's global RANK is
  // authoritative. A single-worker node may omit it (the only possible answer
  // is that worker); anything else is ambiguous and aborts.
  const int32_t node_base_rank = mesh->global_rank_for(node_id, 0);
  const int32_t world_size = mesh->world_size();
  const int32_t local_world_size =
      static_cast<int32_t>(node->local_workers.size());

  const char *rank_env = std::getenv("RANK");
  int32_t global_rank;
  if (rank_env != nullptr && *rank_env != '\0') {
    global_rank = rank_context_detail::parse_rank_env("RANK", rank_env);
  } else if (local_world_size == 1) {
    global_rank = node_base_rank;
  } else {
    throw std::runtime_error(
        "rank context: RANK is unset and node '" + node_id + "' declares " +
        std::to_string(local_world_size) +
        " local workers; cannot infer which of them this process is");
  }

  if (global_rank < 0 || global_rank >= world_size) {
    throw std::runtime_error("rank context: global rank " +
                             std::to_string(global_rank) + " is outside [0, " +
                             std::to_string(world_size) + ")");
  }
  const NodeEntry &owning_node = mesh->node_for_rank(global_rank);
  if (owning_node.node_id != node_id) {
    throw std::runtime_error("rank context: global rank " +
                             std::to_string(global_rank) +
                             " belongs to node '" + owning_node.node_id +
                             "', not this node '" + node_id + "'");
  }

  const int32_t local_rank = global_rank - node_base_rank;
  if (local_rank < 0 || local_rank >= local_world_size) {
    throw std::runtime_error("rank context: local rank " +
                             std::to_string(local_rank) + " is outside [0, " +
                             std::to_string(local_world_size) + ") for node '" +
                             node_id + "'");
  }

  const ExecutionGroup *group = mesh->group_for_rank(global_rank);
  if (group == nullptr) {
    throw std::runtime_error(
        "rank context: global rank " + std::to_string(global_rank) +
        " is not owned by any execution group in rank mesh " + manifest_path);
  }
  const int32_t group_rank = mesh->group_rank_for(global_rank);

  // Launcher env must agree with the mesh BEFORE any field is published.
  // Each env var is checked against its OWN coordinate (TND_TP_* against the
  // execution group, RANK/WORLD_SIZE against the global mesh) — never
  // interchangeably.
  validate_env_against_mesh(*mesh, node_id);

  const LocalWorkerEntry &worker =
      node->local_workers[static_cast<size_t>(local_rank)];

  auto ctx = std::make_shared<RankContext>();
  ctx->global_rank = global_rank;
  ctx->world_size = world_size;
  ctx->local_rank = local_rank;
  ctx->local_world_size = local_world_size;
  ctx->group_rank = group_rank;
  // cuda_ordinal is deliberately NOT derived here: it is resolved by actual
  // CUDA device enumeration (cudaGetDeviceCount + cudaDeviceGetUuid matched
  // against gpu_uuid) in the native backend at bootstrap, because the visible
  // ordinal diverges from local_rank whenever CUDA_VISIBLE_DEVICES remaps
  // devices. -1 means "not yet resolved by enumeration".
  ctx->cuda_ordinal = -1;
  ctx->gpu_uuid = worker.gpu_uuid;
  ctx->gpu_pci_bdf = worker.gpu_pci_bdf;
  ctx->nic_pci_bdf = worker.nic_pci_bdf;
  ctx->nic_port = worker.nic_port;
  ctx->node_id = node_id;
  ctx->node_ip = node->node_ip;
  ctx->epoch_id = mesh->epoch_id;
  ctx->mesh = mesh;
  return ctx;
}

} // namespace tnd::distributed
