// RankMesh implementation — see rank_mesh.h for the design contract.
// Host-only C++17 + nlohmann_json; no torch, no CUDA, no hwloc, no ibverbs.

#include "csrc/distributed/rank_mesh.h"

#include <nlohmann/json.hpp>

#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace tnd::distributed {

namespace {

using json = nlohmann::json;

constexpr int32_t kSchemaVersion = 1;

// Every rejection is a loud std::runtime_error naming the offending value
// (plan composition rule 5: a malformed mesh fails startup, it never degrades).
[[noreturn]] void fail(const std::string &message) {
  throw std::runtime_error(message);
}

std::string to_string_i64(int64_t v) { return std::to_string(v); }

// Strict field scan: any key outside `allowed` is a parse error, at every
// level of the manifest. nlohmann's iteration order is the document order; the
// check is a membership scan over a handful of literals.
void reject_unknown_fields(const json &obj,
                           std::initializer_list<const char *> allowed,
                           const std::string &ctx) {
  for (auto it = obj.begin(); it != obj.end(); ++it) {
    bool known = false;
    for (const char *key : allowed) {
      if (it.key() == key) {
        known = true;
        break;
      }
    }
    if (!known)
      fail(ctx + ": unknown field '" + it.key() + "'");
  }
}

const json &require_member(const json &obj, const char *key,
                           const std::string &ctx) {
  const auto it = obj.find(key);
  if (it == obj.end()) {
    fail(ctx + ": missing required field '" + key + "'");
  }
  return *it;
}

std::string require_string(const json &obj, const char *key,
                           const std::string &ctx) {
  const json &v = require_member(obj, key, ctx);
  if (!v.is_string()) {
    fail(ctx + ": field '" + key + "' must be a string");
  }
  return v.get<std::string>();
}

// Integer fields are read through int64 so an out-of-int32 literal is reported
// as a range error naming the value, never silently narrowed.
int64_t require_int(const json &obj, const char *key, const std::string &ctx) {
  const json &v = require_member(obj, key, ctx);
  if (!v.is_number_integer()) {
    fail(ctx + ": field '" + key + "' must be an integer");
  }
  if (v.is_number_unsigned()) {
    const uint64_t u = v.get<uint64_t>();
    if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      fail(ctx + ": field '" + key + "' value " + std::to_string(u) +
           " is out of int64 range");
    }
    return static_cast<int64_t>(u);
  }
  return v.get<int64_t>();
}

int64_t require_int_in_range(const json &obj, const char *key, int64_t lo,
                             int64_t hi, const std::string &ctx) {
  const int64_t v = require_int(obj, key, ctx);
  if (v < lo || v > hi) {
    fail(ctx + ": field '" + key + "' value " + to_string_i64(v) +
         " out of range [" + to_string_i64(lo) + "," + to_string_i64(hi) + "]");
  }
  return v;
}

// ---------------------------------------------------------------------------
// Literal validators (stdlib only — no inet_pton, no regex)
// ---------------------------------------------------------------------------

bool is_hex_digits(const std::string &s, size_t max_len) {
  if (s.empty() || s.size() > max_len)
    return false;
  for (char c : s) {
    if (std::isxdigit(static_cast<unsigned char>(c)) == 0)
      return false;
  }
  return true;
}

// Dotted quad. Rejects empty/oversized octets, non-digits, values > 255 and
// leading zeros (the inet_pton rule; "010.0.0.1" is ambiguous, so it is out).
bool is_valid_ipv4(const std::string &s) {
  size_t octets = 0;
  size_t start = 0;
  for (size_t i = 0; i <= s.size(); ++i) {
    if (i != s.size() && s[i] != '.')
      continue;
    const std::string tok = s.substr(start, i - start);
    if (tok.empty() || tok.size() > 3)
      return false;
    if (tok.size() > 1 && tok[0] == '0')
      return false;
    int value = 0;
    for (char c : tok) {
      if (std::isdigit(static_cast<unsigned char>(c)) == 0)
        return false;
      value = value * 10 + (c - '0');
    }
    if (value > 255)
      return false;
    ++octets;
    start = i + 1;
  }
  return octets == 4;
}

// RFC 4291 textual IPv6: at most one "::", <= 8 groups (an embedded IPv4
// literal counts as two), hex groups of 1..4 digits, zone indices rejected.
// We deliberately do not accept the IPv6 forms inet_pton rejects (lone ':',
// more than one "::", "::" with 8 explicit groups, IPv4 in a non-final slot).
bool is_valid_ipv6(const std::string &s) {
  if (s.empty() || s.find('%') != std::string::npos)
    return false;
  const size_t dc = s.find("::");
  if (dc != std::string::npos && s.find("::", dc + 1) != std::string::npos) {
    return false;
  }
  auto split = [](const std::string &text, std::vector<std::string> &out) {
    if (text.empty())
      return true; // "" => zero groups (legal only around "::")
    size_t start = 0;
    for (;;) {
      const size_t pos = text.find(':', start);
      const std::string tok = text.substr(
          start, (pos == std::string::npos ? text.size() : pos) - start);
      if (tok.empty())
        return false; // a lone/adjacent ':' without "::"
      out.push_back(tok);
      if (pos == std::string::npos)
        break;
      start = pos + 1;
    }
    return true;
  };
  auto groups_of = [](const std::string &tok) -> int {
    if (tok.find('.') != std::string::npos)
      return is_valid_ipv4(tok) ? 2 : -1;
    return is_hex_digits(tok, 4) ? 1 : -1;
  };

  std::vector<std::string> left;
  std::vector<std::string> right;
  bool ok = false;
  if (dc == std::string::npos) {
    ok = split(s, left);
  } else {
    ok = split(s.substr(0, dc), left) && split(s.substr(dc + 2), right);
  }
  if (!ok)
    return false;

  // An embedded IPv4 literal is legal only as the final group of the address.
  for (size_t i = 0; i + 1 < left.size(); ++i) {
    if (left[i].find('.') != std::string::npos)
      return false;
  }
  if (!left.empty() && left.back().find('.') != std::string::npos &&
      !right.empty()) {
    return false;
  }
  for (size_t i = 0; i + 1 < right.size(); ++i) {
    if (right[i].find('.') != std::string::npos)
      return false;
  }

  int groups = 0;
  for (const std::string &tok : left) {
    const int n = groups_of(tok);
    if (n < 0)
      return false;
    groups += n;
  }
  for (const std::string &tok : right) {
    const int n = groups_of(tok);
    if (n < 0)
      return false;
    groups += n;
  }
  // "::" must stand for at least one compressed zero group, so <= 7 explicit.
  return dc == std::string::npos ? groups == 8 : groups <= 7;
}

bool is_valid_ip(const std::string &s) {
  return is_valid_ipv4(s) || is_valid_ipv6(s);
}

// ^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]$ — 12 chars,
// exactly the PCIe BDF shape NVML reports (domain:bus:device.function).
bool is_valid_bdf(const std::string &s) {
  if (s.size() != 12)
    return false;
  for (size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (i == 4 || i == 7) {
      if (c != ':')
        return false;
      continue;
    }
    if (i == 10) {
      if (c != '.')
        return false;
      continue;
    }
    if (std::isxdigit(static_cast<unsigned char>(c)) == 0)
      return false;
  }
  return true;
}

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    fail("rank mesh: cannot open manifest '" + path + "'");
  std::ostringstream buf;
  buf << in.rdbuf();
  if (in.bad())
    fail("rank mesh: read error on manifest '" + path + "'");
  return buf.str();
}

// ---------------------------------------------------------------------------
// Manifest walk (strict; every branch throws naming the offending value)
// ---------------------------------------------------------------------------

LocalWorkerEntry parse_local_worker(const json &jw, const std::string &ctx,
                                    std::set<std::string> &gpu_uuids,
                                    std::set<std::string> &node_gpu_bdfs,
                                    const std::string &node_id) {
  if (!jw.is_object())
    fail(ctx + " must be an object");
  reject_unknown_fields(jw,
                        {"worker_id", "gpu_uuid", "gpu_pci_bdf", "nic_pci_bdf",
                         "nic_port", "cuda_visible_devices"},
                        ctx);

  LocalWorkerEntry w;
  w.worker_id = require_string(jw, "worker_id", ctx);

  w.gpu_uuid = require_string(jw, "gpu_uuid", ctx);
  if (!gpu_uuids.insert(w.gpu_uuid).second) {
    fail(ctx + ": duplicate gpu_uuid '" + w.gpu_uuid +
         "' (gpu_uuid is global-unique across the mesh)");
  }

  w.gpu_pci_bdf = require_string(jw, "gpu_pci_bdf", ctx);
  if (!is_valid_bdf(w.gpu_pci_bdf)) {
    fail(ctx + ": gpu_pci_bdf '" + w.gpu_pci_bdf +
         "' must match ^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\\."
         "[0-9a-fA-F]$");
  }
  if (!node_gpu_bdfs.insert(w.gpu_pci_bdf).second) {
    fail(ctx + ": duplicate gpu_pci_bdf '" + w.gpu_pci_bdf + "' within node '" +
         node_id + "'");
  }

  w.nic_pci_bdf = require_string(jw, "nic_pci_bdf", ctx);
  if (!is_valid_bdf(w.nic_pci_bdf)) {
    fail(ctx + ": nic_pci_bdf '" + w.nic_pci_bdf +
         "' must match ^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\\."
         "[0-9a-fA-F]$");
  }

  w.nic_port =
      static_cast<int32_t>(require_int_in_range(jw, "nic_port", 1, 65535, ctx));

  // Optional: the manifest-declared filter the bootstrap enumeration must
  // reproduce. Absent means "respect whatever CUDA_VISIBLE_DEVICES says".
  const auto it = jw.find("cuda_visible_devices");
  if (it != jw.end()) {
    if (!it->is_string()) {
      fail(ctx + ": field 'cuda_visible_devices' must be a string");
    }
    w.cuda_visible_devices = it->get<std::string>();
  }
  return w;
}

NodeEntry parse_node(const json &jn, size_t index,
                     std::set<std::string> &node_ids,
                     std::set<std::string> &node_ips,
                     std::set<std::string> &gpu_uuids) {
  const std::string ctx = "rank mesh: nodes[" + std::to_string(index) + "]";
  if (!jn.is_object())
    fail(ctx + " must be an object");
  reject_unknown_fields(jn, {"node_id", "node_ip", "local_workers"}, ctx);

  NodeEntry node;
  node.node_id = require_string(jn, "node_id", ctx);
  if (node.node_id.empty())
    fail(ctx + ": node_id must be non-empty");
  if (!node_ids.insert(node.node_id).second) {
    fail("rank mesh: duplicate node_id '" + node.node_id + "'");
  }

  node.node_ip = require_string(jn, "node_ip", ctx);
  if (!is_valid_ip(node.node_ip)) {
    fail(ctx + ": node_ip '" + node.node_ip +
         "' is not a valid IPv4/IPv6 literal");
  }
  if (!node_ips.insert(node.node_ip).second) {
    fail("rank mesh: duplicate node_ip '" + node.node_ip + "'");
  }

  const json &jws = require_member(jn, "local_workers", ctx);
  if (!jws.is_array())
    fail(ctx + ": field 'local_workers' must be an array");
  if (jws.empty()) {
    fail(ctx + ": local_workers must be non-empty (node '" + node.node_id +
         "' owns no GPU worker)");
  }
  std::set<std::string> node_gpu_bdfs; // per-node uniqueness only
  node.local_workers.reserve(jws.size());
  for (size_t i = 0; i < jws.size(); ++i) {
    node.local_workers.push_back(parse_local_worker(
        jws[i], ctx + ".local_workers[" + std::to_string(i) + "]", gpu_uuids,
        node_gpu_bdfs, node.node_id));
  }
  return node;
}

ExecutionGroup parse_group(const json &jg, size_t index,
                           std::set<std::string> &group_ids) {
  const std::string ctx =
      "rank mesh: execution_groups[" + std::to_string(index) + "]";
  if (!jg.is_object())
    fail(ctx + " must be an object");
  reject_unknown_fields(jg, {"group_id", "tp_size", "ep_size", "ranks"}, ctx);

  ExecutionGroup g;
  g.group_id = require_string(jg, "group_id", ctx);
  if (g.group_id.empty())
    fail(ctx + ": group_id must be non-empty");
  if (!group_ids.insert(g.group_id).second) {
    fail("rank mesh: duplicate group_id '" + g.group_id + "'");
  }

  g.tp_size =
      static_cast<int32_t>(require_int_in_range(jg, "tp_size", 1, 65535, ctx));
  g.ep_size =
      static_cast<int32_t>(require_int_in_range(jg, "ep_size", 1, 65535, ctx));

  const json &jr = require_member(jg, "ranks", ctx);
  if (!jr.is_array())
    fail(ctx + ": field 'ranks' must be an array");
  if (jr.empty())
    fail(ctx + ": ranks must be non-empty");
  std::set<int32_t> in_group;
  g.ranks.reserve(jr.size());
  for (size_t i = 0; i < jr.size(); ++i) {
    const std::string rctx = ctx + ".ranks[" + std::to_string(i) + "]";
    const json &v = jr[i];
    if (!v.is_number_integer())
      fail(rctx + " must be an integer");
    if (v.is_number_unsigned()) {
      if (v.get<uint64_t>() >
          static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        fail(rctx + ": rank " + std::to_string(v.get<uint64_t>()) +
             " does not fit int32");
      }
    } else if (v.get<int64_t>() < 0) {
      fail(rctx + ": negative rank " + to_string_i64(v.get<int64_t>()));
    }
    const int32_t r = static_cast<int32_t>(v.get<int64_t>());
    if (!in_group.insert(r).second) {
      fail(rctx + ": duplicate rank " + std::to_string(r) +
           " in execution group '" + g.group_id + "'");
    }
    g.ranks.push_back(r);
  }

  const int64_t geometry =
      static_cast<int64_t>(g.tp_size) * static_cast<int64_t>(g.ep_size);
  if (geometry != static_cast<int64_t>(g.ranks.size())) {
    fail(ctx + ": tp_size(" + std::to_string(g.tp_size) + ") * ep_size(" +
         std::to_string(g.ep_size) + ") = " + to_string_i64(geometry) +
         " != ranks.size()(" + std::to_string(g.ranks.size()) + ")");
  }
  return g;
}

RankMesh build_mesh(json root, const std::string &json_path) {
  if (!root.is_object()) {
    fail("rank mesh: '" + json_path + "' must be a JSON object");
  }
  reject_unknown_fields(
      root, {"schema_version", "epoch_id", "execution_groups", "nodes"},
      "rank mesh");

  RankMesh mesh;
  const int64_t schema = require_int(root, "schema_version", "rank mesh");
  if (schema != kSchemaVersion) {
    fail("rank mesh: schema_version " + to_string_i64(schema) +
         " is unsupported (expected " + std::to_string(kSchemaVersion) + ")");
  }
  mesh.schema_version = static_cast<int32_t>(schema);

  mesh.epoch_id = require_string(root, "epoch_id", "rank mesh");
  if (mesh.epoch_id.empty())
    fail("rank mesh: epoch_id must be non-empty");

  const json &jnodes = require_member(root, "nodes", "rank mesh");
  if (!jnodes.is_array())
    fail("rank mesh: field 'nodes' must be an array");
  if (jnodes.empty())
    fail("rank mesh: 'nodes' must be non-empty");

  std::set<std::string> node_ids;
  std::set<std::string> node_ips;
  std::set<std::string> gpu_uuids;
  mesh.nodes.reserve(jnodes.size());
  for (size_t i = 0; i < jnodes.size(); ++i) {
    mesh.nodes.push_back(
        parse_node(jnodes[i], i, node_ids, node_ips, gpu_uuids));
  }

  const json &jgroups = require_member(root, "execution_groups", "rank mesh");
  if (!jgroups.is_array()) {
    fail("rank mesh: field 'execution_groups' must be an array");
  }
  if (jgroups.empty()) {
    fail("rank mesh: 'execution_groups' must be non-empty");
  }
  std::set<std::string> group_ids;
  mesh.execution_groups.reserve(jgroups.size());
  for (size_t i = 0; i < jgroups.size(); ++i) {
    mesh.execution_groups.push_back(parse_group(jgroups[i], i, group_ids));
  }

  // Ranks must cover [0, world_size) exactly once: no gap, no duplicate, and
  // no rank owned by two execution groups. This is where the frozen mapping
  // and the group geometry are reconciled before anything downstream sees it.
  const int32_t world = mesh.world_size();
  std::vector<const ExecutionGroup *> owner(static_cast<size_t>(world),
                                            nullptr);
  for (const ExecutionGroup &g : mesh.execution_groups) {
    for (int32_t r : g.ranks) {
      if (r >= world) {
        fail("rank mesh: execution group '" + g.group_id + "' rank " +
             std::to_string(r) + " out of range [0," + std::to_string(world) +
             ")");
      }
      if (owner[static_cast<size_t>(r)] != nullptr) {
        fail("rank mesh: rank " + std::to_string(r) +
             " appears in both execution group '" +
             owner[static_cast<size_t>(r)]->group_id + "' and '" + g.group_id +
             "' (overlapping execution groups)");
      }
      owner[static_cast<size_t>(r)] = &g;
    }
  }
  for (int32_t r = 0; r < world; ++r) {
    if (owner[static_cast<size_t>(r)] == nullptr) {
      fail("rank mesh: rank " + std::to_string(r) +
           " is not covered by any execution group (world_size=" +
           std::to_string(world) + ")");
    }
  }
  return mesh;
}

// ---------------------------------------------------------------------------
// Env bridge
// ---------------------------------------------------------------------------

// Returns false when absent (or empty — treated as absent so a launcher that
// exports an empty placeholder is not a hard failure). Throws when present but
// not a well-formed integer.
bool env_int(const char *name, int64_t *out) {
  const char *raw = std::getenv(name);
  if (raw == nullptr || *raw == '\0')
    return false;
  errno = 0;
  char *end = nullptr;
  const long long parsed = std::strtoll(raw, &end, 10);
  if (errno != 0 || end == raw || *end != '\0') {
    fail("rank mesh: env " + std::string(name) + "='" + raw +
         "' is not an integer");
  }
  *out = static_cast<int64_t>(parsed);
  return true;
}

} // namespace

// ---------------------------------------------------------------------------
// RankMesh accessors
// ---------------------------------------------------------------------------

namespace detail {

int32_t checked_world_size_add(int64_t running, size_t count) {
  const int64_t kMax =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max());
  const int64_t next = count > static_cast<size_t>(kMax)
                           ? kMax + 1
                           : running + static_cast<int64_t>(count);
  if (next > kMax) {
    fail("rank mesh: world_size overflows int32 (" + std::to_string(next) +
         " local workers)");
  }
  return static_cast<int32_t>(next);
}

} // namespace detail

int32_t RankMesh::world_size() const {
  int64_t total = 0;
  for (const NodeEntry &node : nodes) {
    total = detail::checked_world_size_add(total, node.local_workers.size());
  }
  return static_cast<int32_t>(total);
}

int32_t RankMesh::global_rank_for(const std::string &node_id,
                                  int32_t local_worker_idx) const {
  int64_t base = 0;
  for (const NodeEntry &node : nodes) {
    const size_t k = node.local_workers.size();
    if (node.node_id == node_id) {
      if (local_worker_idx < 0 || static_cast<size_t>(local_worker_idx) >= k) {
        fail("rank mesh: node '" + node_id + "' has no local_worker_idx " +
             std::to_string(local_worker_idx) + " (K=" + std::to_string(k) +
             ")");
      }
      return detail::checked_world_size_add(
          base, static_cast<size_t>(local_worker_idx));
    }
    base = detail::checked_world_size_add(base, k);
  }
  fail("rank mesh: global_rank_for: unknown node_id '" + node_id + "'");
}

int32_t RankMesh::local_rank_for(const std::string &node_id,
                                 int32_t local_worker_idx) const {
  for (const NodeEntry &node : nodes) {
    if (node.node_id != node_id)
      continue;
    const size_t k = node.local_workers.size();
    if (local_worker_idx < 0 || static_cast<size_t>(local_worker_idx) >= k) {
      fail("rank mesh: node '" + node_id + "' has no local_worker_idx " +
           std::to_string(local_worker_idx) + " (K=" + std::to_string(k) + ")");
    }
    return local_worker_idx;
  }
  fail("rank mesh: local_rank_for: unknown node_id '" + node_id + "'");
}

int32_t RankMesh::group_rank_for(int32_t global_rank) const {
  for (const ExecutionGroup &g : execution_groups) {
    for (size_t i = 0; i < g.ranks.size(); ++i) {
      if (g.ranks[i] == global_rank)
        return static_cast<int32_t>(i);
    }
  }
  fail("rank mesh: rank " + std::to_string(global_rank) +
       " is not owned by any execution group");
}

const ExecutionGroup *RankMesh::group_for_rank(int32_t global_rank) const {
  for (const ExecutionGroup &g : execution_groups) {
    for (int32_t r : g.ranks) {
      if (r == global_rank)
        return &g;
    }
  }
  return nullptr;
}

const NodeEntry &RankMesh::node_for_rank(int32_t global_rank) const {
  if (group_for_rank(global_rank) == nullptr) {
    fail("rank mesh: rank " + std::to_string(global_rank) +
         " is not owned by any execution group");
  }
  int64_t base = 0;
  for (const NodeEntry &node : nodes) {
    const int64_t k = static_cast<int64_t>(node.local_workers.size());
    if (static_cast<int64_t>(global_rank) < base + k)
      return node;
    base += k;
  }
  fail("rank mesh: node_for_rank: rank " + std::to_string(global_rank) +
       " out of range [0," + std::to_string(world_size()) + ")");
}

// ---------------------------------------------------------------------------
// Parse
// ---------------------------------------------------------------------------

RankMesh parse_rank_mesh(const std::string &json_path) {
  const std::string blob = read_file(json_path);
  json root;
  try {
    root = json::parse(blob);
  } catch (const json::parse_error &e) {
    fail("rank mesh: '" + json_path + "' is not valid JSON: " + e.what());
  }
  try {
    return build_mesh(std::move(root), json_path);
  } catch (const json::exception &e) {
    // A JSON-level type/range surprise is a manifest defect; surface it as the
    // file's parse failure rather than an nlohmann exception type.
    fail("rank mesh: '" + json_path + "': " + e.what());
  }
}

// ---------------------------------------------------------------------------
// Env validation against the mesh
// ---------------------------------------------------------------------------

void validate_env_against_mesh(const RankMesh &mesh,
                               const std::string &node_id) {
  const NodeEntry *node = nullptr;
  for (const NodeEntry &n : mesh.nodes) {
    if (n.node_id == node_id) {
      node = &n;
      break;
    }
  }
  if (node == nullptr) {
    fail("rank mesh: env validation for unknown node_id '" + node_id + "'");
  }
  if (node->local_workers.empty()) {
    fail("rank mesh: node '" + node_id +
         "' has no local workers; cannot resolve its execution group");
  }

  // RANK first: when present it pins the process's global rank and therefore
  // the execution group whose TP coordinate the TND_TP_* variables describe.
  // Reading it first is load-bearing — one node can host workers of several
  // execution groups (e.g. two TP replicas on an 8-GPU host), so inferring the
  // group from the node alone would validate against the wrong tp_size.
  int64_t global_rank = 0;
  const bool has_global_rank = env_int("RANK", &global_rank);
  if (has_global_rank) {
    const int32_t world = mesh.world_size();
    if (global_rank < 0 || global_rank >= static_cast<int64_t>(world)) {
      fail("rank mesh: env RANK=" + to_string_i64(global_rank) +
           " out of range [0," + std::to_string(world) + ")");
    }
  }

  const ExecutionGroup *group = nullptr;
  if (has_global_rank) {
    group = mesh.group_for_rank(static_cast<int32_t>(global_rank));
    if (group == nullptr) {
      fail("rank mesh: env RANK=" + to_string_i64(global_rank) +
           " is not owned by any execution group");
    }
  } else {
    // Without RANK the group is inferable only when every rank of this node
    // lives in a single execution group. A node spanning several groups leaves
    // the process's TP coordinate genuinely ambiguous — fail closed rather
    // than validate against an arbitrary group (plan composition rule 5).
    for (int32_t local = 0;
         local < static_cast<int32_t>(node->local_workers.size()); ++local) {
      const int32_t rank = mesh.global_rank_for(node_id, local);
      const ExecutionGroup *owner = mesh.group_for_rank(rank);
      if (owner == nullptr) {
        fail("rank mesh: node '" + node_id + "' rank " + std::to_string(rank) +
             " is not owned by any execution group");
      }
      if (group == nullptr) {
        group = owner;
      } else if (group != owner) {
        fail("rank mesh: node '" + node_id + "' spans execution groups '" +
             group->group_id + "' and '" + owner->group_id +
             "'; set RANK so the process's TP coordinate is unambiguous");
      }
    }
    if (group == nullptr) {
      fail("rank mesh: node '" + node_id +
           "' owns no ranks in any execution group");
    }
  }

  int64_t value = 0;
  if (env_int("TND_TP_WORLD_SIZE", &value) &&
      value != static_cast<int64_t>(group->tp_size)) {
    fail("rank mesh: env TND_TP_WORLD_SIZE=" + to_string_i64(value) +
         " does not match execution group '" + group->group_id +
         "' tp_size=" + std::to_string(group->tp_size));
  }

  int64_t tp_rank = 0;
  if (env_int("TND_TP_RANK", &tp_rank)) {
    if (has_global_rank) {
      // RANK pins the process's global rank, so the TP coordinate is the
      // within-group index of that rank — not a free-floating small integer.
      const int64_t expected =
          mesh.group_rank_for(static_cast<int32_t>(global_rank));
      if (tp_rank != expected) {
        fail("rank mesh: env TND_TP_RANK=" + to_string_i64(tp_rank) +
             " does not match group_rank " + to_string_i64(expected) +
             " of RANK=" + to_string_i64(global_rank) +
             " in execution group '" + group->group_id + "'");
      }
    } else if (tp_rank < 0 || tp_rank >= static_cast<int64_t>(group->tp_size)) {
      fail("rank mesh: env TND_TP_RANK=" + to_string_i64(tp_rank) +
           " out of range [0," + std::to_string(group->tp_size) +
           ") for execution group '" + group->group_id + "'");
    }
  }

  if (env_int("WORLD_SIZE", &value) &&
      value != static_cast<int64_t>(mesh.world_size())) {
    fail(
        "rank mesh: env WORLD_SIZE=" + to_string_i64(value) +
        " does not match mesh world_size=" + std::to_string(mesh.world_size()));
  }
}

} // namespace tnd::distributed
