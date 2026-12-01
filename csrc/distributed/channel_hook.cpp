// channel_hook.cpp -- see channel_hook.h.
#include "csrc/distributed/channel_hook.h"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <utility>
#include <vector>

#include <poll.h>
#include <sys/socket.h>

#include "csrc/plugin_host/plugin_host.h"
#include "tnd/plugin/channel_security.h"

namespace tnd::distributed {

static_assert(static_cast<uint32_t>(RankChannel::kTpBatch) == TND_CH_TP_BATCH, "channel id");
static_assert(static_cast<uint32_t>(RankChannel::kTpNcclBoot) == TND_CH_TP_NCCL_BOOT, "channel id");
static_assert(static_cast<uint32_t>(RankChannel::kEpConvoy) == TND_CH_EP_CONVOY, "channel id");
static_assert(static_cast<uint32_t>(RankChannel::kEpNcclBoot) == TND_CH_EP_NCCL_BOOT, "channel id");
static_assert(static_cast<uint32_t>(RankChannel::kEpHeartbeat) == TND_CH_EP_HEARTBEAT, "channel id");
static_assert((kChannelTagBase & 0xffu) == 0u, "the low byte of a tag is the channel id");

// The sessions the provider set, by socket. A rank socket's owner holds at most
// one connection per peer rank, so a linear scan is enough. The mutex is there
// because the convoy's rank 0 accepts on one thread and connects on another.
struct ChannelHook::Sessions {
  std::mutex mu;
  std::vector<std::pair<int, void *>> open;
};

const char *rank_channel_name(RankChannel c) {
  switch (c) {
    case RankChannel::kTpBatch: return "tp_batch";
    case RankChannel::kTpNcclBoot: return "tp_nccl_boot";
    case RankChannel::kEpConvoy: return "ep_convoy";
    case RankChannel::kEpNcclBoot: return "ep_nccl_boot";
    case RankChannel::kEpHeartbeat: return "ep_heartbeat";
  }
  return "unknown";
}

ChannelHook::ChannelHook(RankChannel channel, int32_t local_rank)
    : channel_(channel), local_rank_(local_rank) {
  void *ctx = nullptr;
  const auto *table =
      static_cast<const tnd_channel_security_v0 *>(tnd_ph_provider(TND_KIND_CHANNEL_SECURITY, &ctx));
  if (table == nullptr || (table->on_connect == nullptr && table->on_accept == nullptr)) return;
  table_ = table;
  ctx_ = ctx;
  sessions_ = new Sessions();
  std::fprintf(stderr,
               "[TND-ENGAGE][core] channel_security: a provider guards channel %s on rank %d "
               "(on_connect %s, on_accept %s; per-frame seal is not run in this build)\n",
               rank_channel_name(channel_), local_rank_, table->on_connect ? "called" : "absent",
               table->on_accept ? "called" : "absent");
  std::fflush(stderr);
}

ChannelHook::~ChannelHook() {
  if (sessions_ == nullptr) return;
  if (table_->close != nullptr)
    for (const auto &s : sessions_->open) close_session_(s.second);
  delete sessions_;
}

// Every call into the provider's table goes through this function or call_ below,
// and each counts itself first with tnd_ph_count_call (host plan P14), so the step
// gate's provider_calls sees it. Both run only when table_ is set: an engine with
// no CHANNEL_SECURITY provider never reaches the count.
void ChannelHook::close_session_(void *sess) {
  tnd_ph_count_call(TND_KIND_CHANNEL_SECURITY);
  table_->close(ctx_, sess);
}

bool ChannelHook::call_(bool connect_side, int *fd, int32_t peer_rank) {
  const auto fn = connect_side ? table_->on_connect : table_->on_accept;
  if (fn == nullptr) return true;  // the provider leaves this side plain
  tnd_channel_info info{};
  info.struct_size = sizeof(info);
  info.channel = static_cast<uint32_t>(channel_);
  info.local_rank = local_rank_;
  info.peer_rank = peer_rank;
  void *sess = nullptr;
  uint32_t caps = 0;
  tnd_ph_count_call(TND_KIND_CHANNEL_SECURITY);
  const int rc = fn(ctx_, &info, fd, &sess, &caps);
  const char *why = nullptr;
  if (rc != 0) {
    why = "the provider refused it";
    sess = nullptr;  // a refusing provider keeps no session (channel_security.h)
  } else if (*fd < 0) {
    why = "the provider returned no socket";
  } else if (caps & TND_CHSEC_SEAL) {
    why = "the provider asked for the per-frame seal, which this build does not run";
  }
  if (why != nullptr) {
    if (sess != nullptr && table_->close != nullptr) close_session_(sess);
    std::fprintf(stderr,
                 "tnd channel_security: rank %d closed the %s connection on channel %s: %s "
                 "(provider returned %d)\n",
                 local_rank_, connect_side ? "outgoing" : "incoming", rank_channel_name(channel_),
                 why, rc);
    std::fflush(stderr);
    if (*fd >= 0) ::close(*fd);
    *fd = -1;
    return false;
  }
  if (sess != nullptr) {
    std::lock_guard<std::mutex> lk(sessions_->mu);
    sessions_->open.emplace_back(*fd, sess);
  }
  return true;
}

void ChannelHook::drop_(int *fd, const char *why) {
  std::fprintf(stderr, "tnd channel_security: rank %d closed a connection on channel %s: %s\n",
               local_rank_, rank_channel_name(channel_), why);
  std::fflush(stderr);
  if (*fd >= 0) ::close(*fd);
  *fd = -1;
}

bool ChannelHook::tag_then_call_(int *fd, int32_t peer_rank) {
  const uint32_t tag = kChannelTagBase | static_cast<uint32_t>(channel_);
  const char *p = reinterpret_cast<const char *>(&tag);
#ifdef MSG_NOSIGNAL
  const int flags = MSG_NOSIGNAL;
#else
  const int flags = 0;  // macOS: the owner set SO_NOSIGPIPE on the socket
#endif
  size_t sent = 0;
  while (sent < sizeof(tag)) {
    const ssize_t n = ::send(*fd, p + sent, sizeof(tag) - sent, flags);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) {
      drop_(fd, "the channel tag could not be sent");
      return false;
    }
    sent += static_cast<size_t>(n);
  }
  return call_(true, fd, peer_rank);
}

int ChannelHook::read_tag_some(int fd, uint32_t *tag, size_t *got) {
  char *p = reinterpret_cast<char *>(tag);
  while (*got < sizeof(*tag)) {
    const ssize_t n = ::recv(fd, p + *got, sizeof(*tag) - *got, MSG_DONTWAIT);
    if (n == 0) return -1;
    if (n < 0) {
      if (errno == EINTR) continue;
      return (errno == EAGAIN || errno == EWOULDBLOCK) ? 0 : -1;
    }
    *got += static_cast<size_t>(n);
  }
  return 1;
}

ChannelHook *ChannelHook::accepted_with_tag(int *fd, ChannelHook *other, uint32_t tag) {
  ChannelHook *named = nullptr;
  if (tag == (kChannelTagBase | static_cast<uint32_t>(channel_)))
    named = this;
  else if (other != nullptr && tag == (kChannelTagBase | static_cast<uint32_t>(other->channel_)))
    named = other;
  if (named == nullptr) {
    drop_(fd, "the dialler named no channel this listener carries");
    return nullptr;
  }
  // `other` was built for the same process, so it sees the same provider.
  if (named->table_ == nullptr) return named;
  return named->call_(false, fd, -1) ? named : nullptr;
}

ChannelHook *ChannelHook::read_tag_then_call_(int *fd, ChannelHook *other, int tag_wait_ms) {
  uint32_t tag = 0;
  size_t got = 0;
  const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(tag_wait_ms);
  for (;;) {
    const int st = read_tag_some(*fd, &tag, &got);
    if (st > 0) break;
    if (st < 0) {
      drop_(fd, "the dialler closed before its channel tag");
      return nullptr;
    }
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                          until - std::chrono::steady_clock::now()).count();
    if (left <= 0) {
      drop_(fd, "the dialler sent no channel tag in time");
      return nullptr;
    }
    pollfd pf{*fd, POLLIN, 0};
    ::poll(&pf, 1, static_cast<int>(left));  // EINTR or timeout: the loop re-checks
  }
  return accepted_with_tag(fd, other, tag);
}

void ChannelHook::end_session_(int fd) {
  void *sess = nullptr;
  {
    std::lock_guard<std::mutex> lk(sessions_->mu);
    for (size_t i = 0; i < sessions_->open.size(); ++i) {
      if (sessions_->open[i].first != fd) continue;
      sess = sessions_->open[i].second;
      sessions_->open[i] = sessions_->open.back();
      sessions_->open.pop_back();
      break;
    }
  }
  if (sess != nullptr && table_->close != nullptr) close_session_(sess);
}

}  // namespace tnd::distributed
