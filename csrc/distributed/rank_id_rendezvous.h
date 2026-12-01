// rank_id_rendezvous.h -- the TCP exchange that hands rank 0's NCCL id to the
// other ranks.
//
// tp_nccl.cpp and ep_nccl.cpp each held a copy of this exchange. Both need
// NCCL, so no host build compiled or ran them. The exchange itself uses only
// sockets and an opaque blob, so it lives here, in libtnd_paged_core, where a
// host test runs it (tests/test_distributed_channel_hook.cpp).
//
// The wire is unchanged: a peer connects, sends its rank (int32, host order),
// receives `id_bytes` bytes (128, an ncclUniqueId) and disconnects.
//
// Both sides call the CHANNEL_SECURITY provider through `ChannelHook`
// (channel_hook.h): `accepted` on rank 0, `connected` on a peer, each before
// the first byte. This file adds no mechanism.
//
// Start-up only. Nothing here runs after the NCCL communicator is built.
#ifndef TND_DISTRIBUTED_RANK_ID_RENDEZVOUS_H
#define TND_DISTRIBUTED_RANK_ID_RENDEZVOUS_H

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

#include "csrc/distributed/channel_hook.h"

namespace tnd::distributed {

// How long rank 0 waits for every peer, and how long a peer keeps dialling.
// UNMEASURED: 180 s is the value ep_nccl.cpp already used on both sides and
// tp_nccl.cpp used on the peer side; no run backs it. One constant now, so the
// two files cannot drift.
constexpr std::chrono::milliseconds kRankIdRendezvousBudget{180000};

struct RankIdRendezvous {
  RankChannel channel;       // kTpNcclBoot or kEpNcclBoot
  const char *tag;           // "tnd_tp" or "tnd_ep": prefixes every error
  const char *listener_name; // what rank_bind.h logs for the listener
  const char *port_hint;     // the env names a "could not reach" error cites
  std::chrono::milliseconds budget = kRankIdRendezvousBudget;
};

// Rank 0: listen on `addr:port` and serve `id` to the `world - 1` peers.
// Throws std::runtime_error when the budget ends before every peer was served.
// A peer the provider refuses is dropped and does not count; rank 0 keeps
// listening until the budget ends, and the timeout error says how many peers
// were refused.
void serve_rank_id(const RankIdRendezvous &r, const void *id, size_t id_bytes,
                   int32_t world, int32_t rank, const std::string &addr,
                   int32_t port);

// A peer: dial `host:port` until the listener is up, then fetch `id`.
// Throws at once, with no retry, when the provider refuses the connection.
void fetch_rank_id(const RankIdRendezvous &r, void *id, size_t id_bytes,
                   const std::string &host, int32_t port, int32_t rank);

}  // namespace tnd::distributed

#endif  // TND_DISTRIBUTED_RANK_ID_RENDEZVOUS_H
