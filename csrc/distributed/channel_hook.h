// channel_hook.h -- the CHANNEL_SECURITY call site of the rank sockets.
//
// `ChannelHook` is what a rank socket's owner holds to reach the provider of
// TND_KIND_CHANNEL_SECURITY (include/tnd/plugin/channel_security.h). The open
// engine adds no mechanism here: no token, MAC, seal, TLS, key or nonce. The
// hook only looks the provider up and makes the calls the header defines.
//
// The lookup runs once, in the constructor (`tnd_ph_provider`). Every later
// call tests one pointer that never changes afterwards.
//
// What a connection pays with no provider (the builtin, "plain rank sockets"):
//   * `connected` / `accepted`: one not-taken branch, no call;
//   * `close_fd`: one not-taken branch, then the same close(2) as before;
//   * every frame: nothing. No read or write goes through this class.
//
// With a provider, per connection: one `on_connect` or `on_accept` call after
// connect(2) or accept(2) and before the first byte, and one `close` call when
// the socket closes if the provider set a session. The provider is refused, and
// the socket closed, when it asks for the per-frame seal (TND_CHSEC_SEAL): this
// build has no sealed I/O path, and sending plain frames on a connection the
// provider wanted sealed would be a silent downgrade.
//
// This header does not include the plugin ABI, so tp_nccl.cpp and ep_nccl.cpp
// (libtnd_paged_cuda) need no extra include directory. channel_hook.cpp checks
// the `RankChannel` values against the ABI's TND_CH_* ids at compile time.
#ifndef TND_DISTRIBUTED_CHANNEL_HOOK_H
#define TND_DISTRIBUTED_CHANNEL_HOOK_H

#include <cstdint>

#include <unistd.h>

extern "C" {
struct tnd_channel_security_v0;
}

namespace tnd::distributed {

// The engine-owned rank sockets. The values are the ABI's TND_CH_* ids.
// TND_CH_EP_A2A_BOOT (5) is absent on purpose: torch owns that socket.
// kEpConvoy and kEpHeartbeat share one listener: see `connected_tagged`.
enum class RankChannel : uint32_t {
  kTpBatch = 1,     // MASTER_PORT+4, tp_batch_channel.cpp
  kTpNcclBoot = 2,  // MASTER_PORT+3, tp_nccl.cpp
  kEpConvoy = 3,    // MASTER_PORT+2, convoy_coordinator.cpp
  kEpNcclBoot = 4,  // MASTER_PORT+1, ep_nccl.cpp
  kEpHeartbeat = 6, // MASTER_PORT+2 (the convoy's listener), convoy_coordinator.cpp beat_main_
};

// The 4 bytes a dialler sends first on a listener that carries two channels, only
// while a provider is loaded: kChannelTagBase | the channel id (channel_security.h).
constexpr uint32_t kChannelTagBase = 0x54434800u;

const char *rank_channel_name(RankChannel c);

class ChannelHook {
 public:
  // Looks the CHANNEL_SECURITY provider up once. A provider whose table has
  // neither `on_connect` nor `on_accept` counts as none. Logs one line when a
  // provider guards the channel, and nothing when the builtin runs.
  ChannelHook(RankChannel channel, int32_t local_rank);
  // Closes the sessions of connections the owner never closed (provider only).
  ~ChannelHook();
  ChannelHook(const ChannelHook &) = delete;
  ChannelHook &operator=(const ChannelHook &) = delete;

  bool has_provider() const { return table_ != nullptr; }

  // Call after connect(2) succeeds and before the first byte. `peer_rank` is the
  // rank dialled (0 on every rank socket today). False: the provider refused;
  // the socket is closed, *fd is -1 and one line is logged. The caller must not
  // retry the connect: a refusal is a verdict, not a transient error.
  bool connected(int *fd, int32_t peer_rank) {
    if (__builtin_expect(table_ == nullptr, 1)) return true;
    return call_(true, fd, peer_rank);
  }

  // Call after accept(2) succeeds and before the first byte. The peer's rank is
  // not known yet, so the provider sees -1. False: as for `connected`; the
  // caller drops this peer and keeps listening.
  bool accepted(int *fd) {
    if (__builtin_expect(table_ == nullptr, 1)) return true;
    return call_(false, fd, -1);
  }

  // `connected` for a listener that carries two channels (the convoy's). With a
  // provider, first sends the 4-byte channel tag, so the acceptor can name this
  // channel to its provider. False: as for `connected` (a failed tag write is
  // logged and fails the same way). With no provider: the same one branch.
  bool connected_tagged(int *fd, int32_t peer_rank) {
    if (__builtin_expect(table_ == nullptr, 1)) return true;
    return tag_then_call_(fd, peer_rank);
  }

  // `accepted` for a listener that this hook shares with `other`. With a
  // provider, reads the dialler's 4-byte tag (waiting up to `tag_wait_ms`) and
  // calls the provider through the hook whose channel the tag names. Returns that
  // hook, which owns the connection's session from here on; the caller closes the
  // connection through it. nullptr: the tag was missing or unknown, or the
  // provider refused; the socket is closed and *fd is -1. With no provider:
  // returns this hook after one branch, and reads nothing.
  ChannelHook *accepted_tagged(int *fd, ChannelHook *other, int tag_wait_ms) {
    if (__builtin_expect(table_ == nullptr, 1)) return this;
    return read_tag_then_call_(fd, other, tag_wait_ms);
  }

  // The two halves of `accepted_tagged` for a loop that must not wait on one
  // peer (the convoy's server loop, which also acks heartbeats: a peer that
  // connects and sends nothing must not stop it).
  //
  // `read_tag_some` reads what has arrived of the 4-byte tag into `*tag`, with
  // `*got` bytes already in, without blocking. Returns 1 when the tag is whole,
  // 0 when more is to come, -1 when the peer closed or the socket failed. It
  // closes nothing and calls no provider.
  static int read_tag_some(int fd, uint32_t *tag, size_t *got);

  // Names the channel from a whole tag and calls the provider through the hook
  // of that channel. Returns as `accepted_tagged`: that hook, or nullptr with
  // the socket closed and *fd -1.
  ChannelHook *accepted_with_tag(int *fd, ChannelHook *other, uint32_t tag);

  RankChannel channel() const { return channel_; }

  // Close a connection that went through `connected` or `accepted`. Ends the
  // provider's session first, if it set one.
  void close_fd(int fd) {
    if (__builtin_expect(table_ != nullptr, 0)) end_session_(fd);
    ::close(fd);
  }

 private:
  struct Sessions;
  bool call_(bool connect_side, int *fd, int32_t peer_rank);
  bool tag_then_call_(int *fd, int32_t peer_rank);
  ChannelHook *read_tag_then_call_(int *fd, ChannelHook *other, int tag_wait_ms);
  void drop_(int *fd, const char *why);  // log one line, close *fd, set it to -1
  void end_session_(int fd);
  void close_session_(void *sess);  // counts the call, then calls the provider's close

  const tnd_channel_security_v0 *table_ = nullptr;  // nullptr: the builtin runs
  void *ctx_ = nullptr;
  Sessions *sessions_ = nullptr;  // allocated only with a provider
  RankChannel channel_;
  int32_t local_rank_;
};

}  // namespace tnd::distributed

#endif  // TND_DISTRIBUTED_CHANNEL_HOOK_H
