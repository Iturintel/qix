// tnd_distributed_inspect — local hardware inventory CLI.
// (the distributed foundations design, Part A
// behavior step 2; CMake target `tnd_distributed_inspect`.)
//
// Prints THIS host's probed placement facts for one mesh node: the enumerated
// GPUs (globally-unique UUID, per-node PCI BDF, NVML machine-wide index,
// process-visible CUDA ordinal, MIG flag, ACTIVE NVLink edges, hwloc locality
// path) and the manifest-referenced NIC ports (PCI BDF, ibverbs device name,
// port). It is the operator-facing check that a rank-mesh manifest matches the
// machine BEFORE an engine binds a device: probe_local_inventory fails closed
// on every mismatch (see hardware_inventory.h), so a zero exit is a positive
// statement about this node's manifest consistency — not a guess, and not a
// degraded "best effort" report.
//
// REDACTION CONTRACT (plan invariant, satisfied by construction): this tool
// never sees a registration pool, an MR handle, an rkey, a QP, or a capability
// distribution — it includes no registration/transport header and links no
// such interface — so its output cannot contain a remote descriptor, an rkey,
// or a GPU pointer. Identity and locality only; never an address. The types it
// prints (LocalGpuInfo/LocalNicInfo) carry no capability fields at all, so the
// redaction is structural rather than a filtering step that could be lost.
//
// USAGE
//   tnd_distributed_inspect --manifest <rank_mesh.json> [--node-id <id>]
//
// --node-id defaults to the node identity RankContext resolves (TND_NODE_ID
// override, else the hostname). When --node-id is given and TND_NODE_ID is
// UNSET, this CLI adopts it for the process environment so build_rank_context
// resolves the node the operator asked for instead of this host's hostname.
// When TND_NODE_ID IS set it stays the authority: a --node-id that disagrees
// is a hard error, because probing node X while the process claims node Y is
// exactly the placement inconsistency the mesh contract refuses to paper over.
//
// The mesh is parsed with parse_rank_mesh (strict; epoch-frozen ranks) and this
// process's own tuple is built with build_rank_context — the SAME construction
// path the engine's bootstrap uses — so the tool also validates the launcher
// environment (RANK/WORLD_SIZE/TND_TP_*) against the mesh before reporting.
// Run it from the engine's environment; an env/mesh disagreement aborts with
// the same diagnostic the engine itself would die on.
//
// EXIT STATUS
//   0  inventory printed to stdout as JSON.
//   1  any parse, identity, or probe failure, with a stderr diagnostic:
//      unreadable manifest, unknown node, duplicate/unknown mesh fields,
//      RANK/WORLD_SIZE/TND_TP_* disagreement with the mesh, missing
//      nvidia-peermem, manifest GPU UUID absent from enumeration or filtered
//      out by CUDA_VISIBLE_DEVICES, MIG active without a manifest slice,
//      unknown or link-down NIC, empty permitted cpuset, unplaceable GPU.
//   2  this TU was compiled without TND_HAS_RDMA (see below).
//
// PORTABILITY / BUILD CONTRACT: probe_local_inventory is declared only under
// TND_HAS_RDMA (hardware_inventory.h) and that define is PRIVATE to
// tnd_distributed_native, so the implementation below is guarded. A build that
// reaches this TU without the define exits LOUD (2) rather than printing an
// empty device list — an empty list is indistinguishable from a healthy node
// with no GPUs, and a silently empty inventory is worse than a failure.

#include <iostream>

#ifdef TND_HAS_RDMA

#include <cstdlib>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "csrc/distributed/hardware_inventory.h"
#include "csrc/distributed/rank_context.h"
#include "csrc/distributed/rank_mesh.h"

namespace {

constexpr const char *kUsage =
    "usage: tnd_distributed_inspect --manifest <rank_mesh.json> "
    "[--node-id <id>]\n";

struct Options {
  std::string manifest; // required
  std::string node_id; // empty = resolve via RankContext (TND_NODE_ID/hostname)
  bool help_requested = false;
};

// Manual argv parse: no CLI dependency, and (unlike a permissive generic
// parser) every unknown or value-less token is a hard error — a typo must not
// silently fall back to a default manifest or node and inspect the wrong
// machine.
Options parse_args(int argc, char **argv) {
  Options opts;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    // Consumes the following token as this flag's value; throws when absent.
    const auto take_value = [&](const char *flag) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error(std::string("missing value for ") + flag);
      }
      return std::string(argv[++i]);
    };
    if (arg == "--manifest") {
      opts.manifest = take_value("--manifest");
    } else if (arg == "--node-id") {
      opts.node_id = take_value("--node-id");
    } else if (arg == "-h" || arg == "--help") {
      opts.help_requested = true;
      return opts;
    } else {
      throw std::runtime_error("unknown argument '" + arg + "'");
    }
  }
  if (opts.manifest.empty()) {
    throw std::runtime_error("--manifest <rank_mesh.json> is required");
  }
  return opts;
}

// Local inventory -> JSON. Field names mirror the C++ struct member names so
// an operator can map every printed value back to the probe that produced it.
// No address, rkey, or MR handle is representable here (redaction contract).
nlohmann::json inventory_to_json(const tnd::distributed::LocalInventory &inv) {
  nlohmann::json gpus = nlohmann::json::array();
  for (const tnd::distributed::LocalGpuInfo &gpu : inv.gpus) {
    nlohmann::json edges = nlohmann::json::array();
    for (const auto &edge : gpu.nvlink_edges) {
      // Only ACTIVE NVLink edges whose remote endpoint resolved to a GPU this
      // probe enumerated appear here; NVSwitch endpoints are never fabricated
      // into an edge (hardware_inventory.h contract).
      edges.push_back(
          {{"peer_gpu_uuid", edge.first}, {"local_endpoint", edge.second}});
    }
    gpus.push_back({{"uuid", gpu.uuid},
                    {"pci_bdf", gpu.pci_bdf},
                    {"nvml_device_index", gpu.nvml_device_index},
                    {"cuda_visible_ordinal", gpu.cuda_visible_ordinal},
                    {"mig_enabled", gpu.mig_enabled},
                    {"nvlink_edges", edges},
                    {"pci_ancestor_path", gpu.pci_ancestor_path}});
  }

  nlohmann::json nics = nlohmann::json::array();
  for (const tnd::distributed::LocalNicInfo &nic : inv.nics) {
    nics.push_back({{"pci_bdf", nic.pci_bdf},
                    {"ibv_device_name", nic.ibv_device_name},
                    {"port", nic.port}});
  }

  nlohmann::json doc;
  doc["gpus"] = std::move(gpus);
  doc["nics"] = std::move(nics);
  return doc;
}

int run(const Options &opts) {
  using namespace tnd::distributed;

  // Adopt the operator's node id for identity resolution only when the env
  // declares none (overwrite=0: an explicit TND_NODE_ID is never clobbered).
  if (!opts.node_id.empty() && std::getenv("TND_NODE_ID") == nullptr) {
    if (::setenv("TND_NODE_ID", opts.node_id.c_str(), 0) != 0) {
      throw std::runtime_error(
          "could not set TND_NODE_ID for node-id resolution");
    }
  }

  // Strict parse: the manifest is the ONLY rank source, and ranks are frozen
  // here at parse time (never arrival order, never re-derived).
  const RankMesh mesh = parse_rank_mesh(opts.manifest);

  // The engine's own construction path: resolves this process's node identity,
  // validates RANK / WORLD_SIZE / TND_TP_* against their OWN coordinates, and
  // throws before publishing anything on any disagreement.
  const std::shared_ptr<RankContext> ctx = build_rank_context(opts.manifest);

  // Both paths must agree on the epoch: epoch_id is immutable for the mesh's
  // lifetime, so a divergence is a construction bug, not an operator error.
  if (ctx->epoch_id != mesh.epoch_id) {
    throw std::runtime_error("rank context epoch '" + ctx->epoch_id +
                             "' disagrees with mesh epoch '" + mesh.epoch_id +
                             "'");
  }
  if (!opts.node_id.empty() && ctx->node_id != opts.node_id) {
    throw std::runtime_error("--node-id '" + opts.node_id +
                             "' disagrees with the process node identity '" +
                             ctx->node_id +
                             "' (TND_NODE_ID/hostname); align them instead of "
                             "inspecting one node while this process claims "
                             "another");
  }

  // Probe the ACTUAL hardware and cross-validate it against the mesh. Every
  // printed value is measured here — never inferred from a rank, a local rank,
  // or a worker index.
  const LocalInventory inventory = probe_local_inventory(mesh, ctx->node_id);

  nlohmann::json doc = inventory_to_json(inventory);
  doc["epoch_id"] = ctx->epoch_id;
  doc["node_id"] = ctx->node_id;
  doc["node_ip"] = ctx->node_ip;

  std::cout << doc.dump(2) << "\n";
  if (!std::cout) {
    throw std::runtime_error("failed writing inventory JSON to stdout");
  }
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  try {
    const Options opts = parse_args(argc, argv);
    if (opts.help_requested) {
      std::cout << kUsage;
      return 0;
    }
    return run(opts);
  } catch (const std::exception &e) {
    std::cerr << "tnd_distributed_inspect: " << e.what() << "\n" << kUsage;
    return 1;
  } catch (...) {
    std::cerr << "tnd_distributed_inspect: unknown non-standard exception\n"
              << kUsage;
    return 1;
  }
}

#else // !TND_HAS_RDMA

int main() {
  std::cerr << "tnd_distributed_inspect: this executable was built without "
               "TND_HAS_RDMA, so the hardware inventory backend is not "
               "compiled into it; it cannot report a local inventory. Rebuild "
               "with -DTND_ENABLE_RDMA=ON and ensure TND_HAS_RDMA is defined "
               "for this target.\n";
  return 2;
}

#endif // TND_HAS_RDMA
