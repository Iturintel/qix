// NCCL leg for TP Phase 0 — bootstrap (oob_bootstrap Trm) plus the two
// collectives the dense TP layer needs (all_reduce_sum / all_gather Trn).
// See tp_nccl.h for the contracts. Cloned from csrc/distributed/ep_nccl.cpp
// with the grouped a2a and the dtype-size table deleted; the rendezvous is the
// same blocking TCP exchange on its own port family (+3, TND_TP_NCCL_PORT).
// No D2H, no per-token host work: every call carries a host-known constant
// element count and is stream-ordered.

// The header include lives inside the guard (unlike ep_nccl.cpp): with
// TND_ENABLE_TP=OFF this TU is empty rather than a missing-nccl.h error, so an
// accidental add to a non-TP source list fails at link, not at parse.
#ifdef TND_ENABLE_TP

#include "csrc/distributed/tp_nccl.h"
#include "csrc/distributed/rank_id_rendezvous.h"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

namespace tnd {

namespace {

void nccl_check(ncclResult_t res, const char *what, int32_t rank) {
  if (res != ncclSuccess) {
    throw std::runtime_error(std::string("tnd_tp NCCL rank ") +
                             std::to_string(rank) + ": " + what +
                             " failed: " + ncclGetErrorString(res));
  }
}

// Bootstrap endpoint: TND_TP_NCCL_PORT wins; else MASTER_PORT + 3 (+1 is the EP
// NCCL bootstrap, +2 the EP convoy, +4 the TP batch channel — the plan's port
// family); else 29503. MASTER_ADDR defaults to 127.0.0.1 (single-node torchrun).
std::string bootstrap_addr() {
  const char *addr = std::getenv("MASTER_ADDR");
  return (addr && addr[0] != '\0') ? std::string(addr) : std::string("127.0.0.1");
}

int32_t bootstrap_port() {
  int32_t port = 29503;
  const char *own = std::getenv("TND_TP_NCCL_PORT");
  if (own && own[0] != '\0') {
    port = std::atoi(own);
  } else {
    const char *master = std::getenv("MASTER_PORT");
    if (master && master[0] != '\0') port = std::atoi(master) + 3;
  }
  if (port < 1 || port > 65535) {
    throw std::runtime_error(
        "tnd_tp bootstrap: port " + std::to_string(port) +
        " out of range (TND_TP_NCCL_PORT / MASTER_PORT+3)");
  }
  return port;
}

// The id exchange itself (listen, accept, connect, the CHANNEL_SECURITY calls)
// is in rank_id_rendezvous.cpp, in libtnd_paged_core, where a host test runs it.
const distributed::RankIdRendezvous kRendezvous{
    distributed::RankChannel::kTpNcclBoot, "tnd_tp", "tnd_tp NCCL bootstrap", "MASTER_ADDR/TND_TP_NCCL_PORT"};

} // namespace

ncclComm_t tnd_tp_nccl_init(int32_t world_size, int32_t rank) {
  // world_size == 1 is a caller bug here: the degenerate group must not build a
  // communicator at all (tp_group.h returns before this call).
  if (world_size < 2 || rank < 0 || rank >= world_size) {
    throw std::runtime_error(
        "tnd_tp_nccl_init: invalid (world_size=" + std::to_string(world_size) +
        ", rank=" + std::to_string(rank) +
        "); world_size == 1 must never reach the NCCL init edge");
  }
  ncclUniqueId id;
  if (rank == 0) {
    nccl_check(ncclGetUniqueId(&id), "ncclGetUniqueId", rank);
  }
  const std::string host = bootstrap_addr();
  const int32_t port = bootstrap_port();
  std::fprintf(stderr,
               "[TND-ENGAGE][core] tnd_tp bootstrap rank %d/%d: rendezvous "
               "%s:%d (MASTER_ADDR/MASTER_PORT env, +3 port; TND_TP_NCCL_PORT "
               "overrides)\n",
               rank, world_size, host.c_str(), port);
  std::fflush(stderr);
  if (rank == 0) {
    distributed::serve_rank_id(kRendezvous, id.internal, NCCL_UNIQUE_ID_BYTES,
                               world_size, rank, host, port);
  } else {
    distributed::fetch_rank_id(kRendezvous, id.internal, NCCL_UNIQUE_ID_BYTES,
                               host, port, rank);
  }
  ncclComm_t comm = nullptr;
  nccl_check(ncclCommInitRank(&comm, world_size, id, rank), "ncclCommInitRank",
             rank);
  std::fprintf(stderr,
               "[TND-ENGAGE][core] tnd_tp NCCL communicator LIVE rank %d/%d "
               "(ncclCommInitRank OK)\n",
               rank, world_size);
  std::fflush(stderr);
  return comm;
}

void tnd_tp_nccl_destroy(ncclComm_t comm) noexcept {
  if (comm == nullptr) return;
  const ncclResult_t res = ncclCommDestroy(comm);
  if (res != ncclSuccess) {
    std::fprintf(stderr, "tnd_tp: ncclCommDestroy failed at teardown: %s\n",
                 ncclGetErrorString(res));
    std::fflush(stderr);
  }
}

void tnd_tp_all_reduce_sum(ncclComm_t comm, const void *send, void *recv,
                           size_t count, ncclDataType_t dtype, int32_t rank,
                           cudaStream_t stream) {
  nccl_check(ncclAllReduce(send, recv, count, dtype, ncclSum, comm, stream),
             "ncclAllReduce(sum)", rank);
}

void tnd_tp_reduce_scatter_sum(ncclComm_t comm, const void *send, void *recv,
                               size_t count_per_rank, ncclDataType_t dtype,
                               int32_t rank, cudaStream_t stream) {
  nccl_check(ncclReduceScatter(send, recv, count_per_rank, dtype, ncclSum, comm,
                               stream),
             "ncclReduceScatter(sum)", rank);
}

void tnd_tp_all_gather(ncclComm_t comm, const void *send, void *recv,
                       size_t count_per_rank, ncclDataType_t dtype,
                       int32_t rank, cudaStream_t stream) {
  nccl_check(
      ncclAllGather(send, recv, count_per_rank, dtype, comm, stream),
      "ncclAllGather(logits)", rank);
}

} // namespace tnd

#endif // TND_ENABLE_TP
