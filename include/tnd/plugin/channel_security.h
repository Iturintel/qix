/* channel_security.h -- TND_KIND_CHANNEL_SECURITY (version 0, D39 §3.6).
 *
 * The hook on the rank sockets. The open engine adds no mechanism here;
 * authentication, MACs, TLS and key rotation are provider work.
 *
 * Called once per connect and once per accept, after connect() or accept() and
 * before the first byte, on the thread that connects or accepts. The provider
 * may authenticate the peer, install kernel TLS on *fd, or replace *fd. A
 * nonzero return closes the socket and logs one line.
 *
 * What the call sites do (csrc/distributed/channel_hook.h):
 *   - A NULL on_connect or on_accept leaves that side plain.
 *   - Zero return: the engine uses *fd from here on. A provider that replaces
 *     *fd owns the socket it took away, and carries its options (timeouts) over.
 *     If the provider set *sess, the engine calls close(ctx, sess) once, just
 *     before it closes *fd.
 *   - Nonzero return: the engine ignores *sess, closes *fd and does not retry.
 *     The connecting rank fails the call it was in (its step, or its start-up);
 *     the accepting rank drops that peer and keeps listening.
 *
 * Per frame: only when the provider sets TND_CHSEC_SEAL in *caps. The engine
 * then takes the sealed I/O path, chosen at connect, so the plain path keeps no
 * per-frame test. The sealed path is not built yet: an engine without it treats
 * TND_CHSEC_SEAL as a refusal (it ends the session and closes the socket),
 * because plain frames on a channel the provider wanted sealed would be a
 * silent downgrade. seal and open are never called by such an engine.
 *
 * With no provider: one branch per connect and per accept; no call and no extra
 * byte per frame.
 *
 * A listener that carries two channels. Rank 0's convoy listener (MASTER_PORT+2)
 * takes the per-step rounds (TND_CH_EP_CONVOY) and each rank's heartbeat link
 * (TND_CH_EP_HEARTBEAT, PR #1036). Rank 0 cannot tell them apart before the first
 * byte. So, only while a provider is loaded, the dialler sends 4 plain bytes
 * first: the u32 0x54434800 | channel id, in host byte order. It sends them after
 * connect() and before on_connect. The acceptor reads them after accept() and
 * before on_accept, and passes that id to on_accept. An unknown id, or a link
 * whose first frame is not of the named channel, is closed. The 4 bytes name the
 * channel; they prove nothing, and the provider still decides. With no provider
 * nothing is sent: the wire is as before.
 *
 * TND_CH_EP_A2A_BOOT is the gloo bootstrap of the FlashInfer all-to-all. Torch
 * owns that socket, so in v1.0 the hook is not called on it; v1.1 moves the
 * exchange to an engine-owned socket. Moves to version 1 when RS-27
 * passes.
 */
#ifndef TND_PLUGIN_CHANNEL_SECURITY_H
#define TND_PLUGIN_CHANNEL_SECURITY_H

#include <stddef.h>
#include <stdint.h>

#include "tnd/plugin/tnd_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Channel ids: the rank-0 listeners (csrc/distributed/rank_bind.h) and the rest. */
#define TND_CH_TP_BATCH     1u /* MASTER_PORT+4, tp_batch_channel.cpp */
#define TND_CH_TP_NCCL_BOOT 2u /* MASTER_PORT+3, tp_nccl.cpp */
#define TND_CH_EP_CONVOY    3u /* MASTER_PORT+2, convoy_coordinator.cpp */
#define TND_CH_EP_NCCL_BOOT 4u /* MASTER_PORT+1, ep_nccl.cpp */
#define TND_CH_EP_A2A_BOOT  5u /* MASTER_PORT+3 gloo, torch-owned; no call site in v1.0 */
#define TND_CH_EP_HEARTBEAT 6u /* MASTER_PORT+2, shares the convoy listener (see above) */

/* caps bits */
#define TND_CHSEC_SEAL 0x1u /* seal and open every frame */

typedef struct tnd_channel_info {
  uint32_t struct_size;
  uint32_t channel;    /* TND_CH_* */
  int32_t  local_rank;
  int32_t  peer_rank;  /* -1 when not yet known (the accept side) */
} tnd_channel_info;

typedef struct tnd_channel_security_v0 {
  uint32_t struct_size;
  uint32_t reserved0;
  int (*on_connect)(void *ctx, const tnd_channel_info *info, int *fd, void **sess,
                    uint32_t *caps);
  int (*on_accept)(void *ctx, const tnd_channel_info *info, int *fd, void **sess,
                   uint32_t *caps);
  /* With TND_CHSEC_SEAL only. Return the bytes written to out, or -1. */
  int64_t (*seal)(void *ctx, void *sess, const void *in, size_t n, void *out, size_t cap);
  int64_t (*open)(void *ctx, void *sess, const void *in, size_t n, void *out, size_t cap);
  void (*close)(void *ctx, void *sess);
} tnd_channel_security_v0;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_CHANNEL_SECURITY_H */
