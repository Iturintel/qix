/* Fixture plugins for tests/test_plugin_host.cpp.
 *
 * One C99 source, built several times as MODULE libraries with FX_MODE set:
 *   FX_KERNELS       a KERNELS provider that loads cleanly.
 *   FX_ABI2          abi_major 2: refused, the builtin runs.
 *   FX_WORKSPACE     a KERNELS provider whose init calls the host's workspace
 *                    calls with the default pool and with pool 7, and keeps
 *                    what came back (fx_ws_default, fx_ws_other, fx_ws_out_null).
 *   FX_MS_OK         a MODEL_SOURCE whose open writes config "root" as the root.
 *   FX_MS_DENY       a MODEL_SOURCE whose open returns TND_E_DENIED.
 *   FX_INIT_FAIL     a MODEL_SOURCE plugin whose init fails.
 *   FX_ALLOC_A/B     two ALLOCATOR providers, for the exclusive-kind check.
 *   FX_EVERY_KIND    one provider of every kind. Only the model source has calls;
 *                    every other table's calls are NULL, so an engine that called
 *                    one per step would crash the replay.
 *   FX_BAD_VERSION   a CONTROL (version 0) provider that claims table version 1.
 *   FX_BUILTIN_NAME  a KERNELS provider named "builtin.kernels".
 *   FX_SMALL_TABLE   a KERNELS table whose struct_size is 8.
 *   FX_MS_NO_OPEN    a MODEL_SOURCE table with no open call.
 *   FX_WIDE_STRIDE   two providers in an array whose elements are larger than
 *                    v1.0's tnd_provider (a later minor), KERNELS and TUNING.
 *   FX_ADM_BAD_STAGE an ADMISSION provider whose stage is 0, outside the range.
 *   FX_EV_NO_PERIOD  an EVENTS provider whose drain_period_steps is 0.
 *   FX_ADM_ID_A/B/C  three ADMISSION providers that all fill the identity stage.
 *   FX_ADM_QUOTA     an ADMISSION provider that fills the quota stage.
 *   FX_ADM_QUOTA_B   a second ADMISSION provider for the quota stage.
 *   FX_CHAN          a CHANNEL_SECURITY provider that counts its calls and records
 *                    the last tnd_channel_info of each side. It holds
 *                    no mechanism: it passes, refuses, or asks for the seal, as
 *                    fx_chan_set_mode says. Read back with fx_chan_get.
 *   FX_EV_BLOCK      an EVENTS provider with a drain, subscribed to every class,
 *                    whose full no-loss queue blocks the writer, and a MODEL_SOURCE.
 *   FX_EV_FAIL_CLOSED the same pair; a full no-loss queue refuses the record.
 * Exported for the tests: fx_call_count (calls into any provider), fx_shutdown_count,
 * fx_ctx_token (the ctx init hands the engine). The two EVENTS modes also export
 * fx_pump (calls tnd_host_api.events_pump, as a provider's own thread does) and
 * what drain received: fx_ev_count, fx_ev_kind, fx_ev_seq, fx_ev_stride,
 * fx_ev_dropped.
 */
#include <string.h>

#include "tnd/plugin/plugin.h"

static const tnd_host_api *g_host;
static unsigned long g_calls;
static unsigned long g_shutdowns;
static int g_token;

TND_PLUGIN_EXPORT unsigned long fx_call_count(void) { return g_calls; }
TND_PLUGIN_EXPORT unsigned long fx_shutdown_count(void) { return g_shutdowns; }
TND_PLUGIN_EXPORT void *fx_ctx_token(void) { return &g_token; }

static void fx_say(char *why, size_t why_len, const char *msg) {
  if (why_len == 0) return;
  strncpy(why, msg, why_len - 1);
  why[why_len - 1] = '\0';
}

#if defined(FX_WORKSPACE)
static int g_ws_default = -1, g_ws_other = -1, g_ws_out_null;
TND_PLUGIN_EXPORT int fx_ws_default(void) { return g_ws_default; }
TND_PLUGIN_EXPORT int fx_ws_other(void) { return g_ws_other; }
TND_PLUGIN_EXPORT int fx_ws_out_null(void) { return g_ws_out_null; }
#endif

static tnd_status fx_init(const tnd_host_api *host, void **ctx, char *why, size_t why_len) {
  g_host = host;
  *ctx = &g_token;
#if defined(FX_WORKSPACE)
  {
    /* Device 2, 5 bytes: the pool is the only thing that differs between the calls. */
    void *a = &g_token, *b = &g_token;
    g_ws_default = (int)host->workspace_alloc(2, TND_POOL_HOST_DEFAULT, 5u, &a);
    g_ws_other = (int)host->workspace_alloc(2, (tnd_pool)7, 5u, &b);
    g_ws_out_null = (a == 0 && b == 0);
    host->workspace_free(2, TND_POOL_HOST_DEFAULT, a);
    host->workspace_free(2, (tnd_pool)7, b);
  }
#endif
#if defined(FX_INIT_FAIL)
  fx_say(why, why_len, "licence expired");
  return TND_E_DENIED;
#elif defined(FX_MS_OK)
  /* A model source reads its config in init, as a real one reads its key directory. */
  if (host->config_get("fx", "root") == 0) {
    fx_say(why, why_len, "config root is not visible during init");
    return TND_E_INVALID;
  }
  return TND_OK;
#else
  (void)why; (void)why_len;
  return TND_OK;
#endif
}
static void fx_shutdown(void *ctx) { (void)ctx; ++g_shutdowns; }

/* ---- MODEL_SOURCE ------------------------------------------------------- */
static tnd_status fx_open(void *ctx, const char *uri, const char *revision, char *root,
                          size_t root_cap, void **model, char *why, size_t why_len) {
  (void)uri; (void)revision;
  ++g_calls;
  *model = 0;
  if (ctx != &g_token) {
    fx_say(why, why_len, "open got a ctx that is not the one init returned");
    return TND_E_INTERNAL;
  }
#if defined(FX_MS_DENY)
  (void)root; (void)root_cap;
  fx_say(why, why_len, "not on the allow list");
  return TND_E_DENIED;
#else
  (void)why; (void)why_len;
  {
    const char *r = g_host->config_get("fx", "root");
    if (r == 0 || strlen(r) + 1 > root_cap) return TND_E_INVALID;
    strcpy(root, r);
  }
  *model = (void *)root;
  return TND_OK;
#endif
}
static tnd_status fx_file_open(void *c, void *m, const char *p, void **f) {
  (void)c; (void)m; (void)p; ++g_calls; *f = 0; return TND_E_UNSUPPORTED; }
static tnd_status fx_file_size(void *c, void *f, uint64_t *n) {
  (void)c; (void)f; ++g_calls; *n = 0; return TND_E_UNSUPPORTED; }
static tnd_status fx_read(void *c, void *f, void *b, size_t n, size_t *got) {
  (void)c; (void)f; (void)b; (void)n; ++g_calls; *got = 0; return TND_E_UNSUPPORTED; }
static tnd_status fx_read_at(void *c, void *f, uint64_t o, void *b, size_t n, size_t *got) {
  (void)c; (void)f; (void)o; (void)b; (void)n; ++g_calls; *got = 0; return TND_E_UNSUPPORTED; }
static void fx_file_close(void *c, void *f) { (void)c; (void)f; ++g_calls; }
static void fx_close(void *c, void *m) { (void)c; (void)m; ++g_calls; }
static const tnd_model_source_v1 fx_ms_no_open = {sizeof(tnd_model_source_v1), 0u, 0, fx_file_open,
                                                  fx_file_size, fx_read, fx_read_at,
                                                  fx_file_close, fx_close};
static const tnd_kernels_v1 fx_kernels_small = {8u, 0u, 0, 0, 0, 0};
static const tnd_model_source_v1 fx_ms = {sizeof(tnd_model_source_v1), 0u, fx_open, fx_file_open,
                                          fx_file_size, fx_read, fx_read_at, fx_file_close,
                                          fx_close};

/* ---- the other kinds: tables of the right size. The loader checks only
 * struct_size for a kind it does not call, so the calls stay NULL. -------- */
static const tnd_tuning_v1 fx_tuning = {sizeof(tnd_tuning_v1), 0u, 0, 0};
static const tnd_kernels_v1 fx_kernels = {sizeof(tnd_kernels_v1), 0u, 0, 0, 0, 0};
static const tnd_allocator_v1 fx_alloc = {sizeof(tnd_allocator_v1), 0u, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
static const tnd_comm_v1 fx_comm = {sizeof(tnd_comm_v1), 0u, 0, 0, 0, 0, 0, 0, 0, 0, 0};
static const tnd_routing_v1 fx_routing = {sizeof(tnd_routing_v1), 0u, 0, 0, 0, 0, 0, 0};
static const tnd_fused_block_v1 fx_fused = {sizeof(tnd_fused_block_v1), 0u, 0, 0, 0, 0, 0};
static const tnd_control_v0 fx_control = {sizeof(tnd_control_v0), 0u, 0, 0};
static const tnd_admission_v1 fx_admission = {sizeof(tnd_admission_v1), TND_ADMIT_STAGE_IDENTITY, 0, 0, 0};
static const tnd_admission_v1 fx_adm_bad_stage = {sizeof(tnd_admission_v1), 0u, 0, 0, 0};
static const tnd_admission_v1 fx_adm_quota = {sizeof(tnd_admission_v1), TND_ADMIT_STAGE_QUOTA, 0, 0, 0};
static const tnd_events_v1 fx_events = {sizeof(tnd_events_v1), 0u, TND_EV_OVERFLOW_BLOCK, 1u, 0};
static const tnd_events_v1 fx_events_no_period = {sizeof(tnd_events_v1), 0u, TND_EV_OVERFLOW_BLOCK, 0u, 0};

#if defined(FX_EV_BLOCK) || defined(FX_EV_FAIL_CLOSED)
/* An EVENTS provider that keeps what drain hands it. It reads each record by the
 * host's stride (tnd_event_at), as events.h requires. */
#define FX_EV_KEEP 4096u
static uint32_t g_ev_kind[FX_EV_KEEP];
static uint64_t g_ev_seq[FX_EV_KEEP];
static unsigned long g_ev_n;
static uint32_t g_ev_stride;
static uint64_t g_ev_dropped[TND_EV_N_CLASSES];
static void fx_drain(void *ctx, const tnd_event *ev, size_t n, uint32_t stride,
                     const uint64_t *dropped_by_class, size_t n_classes) {
  size_t i;
  (void)ctx;
  ++g_calls; /* drain is a provider call: the host counts it too (P14) */
  g_ev_stride = stride;
  for (i = 0; i < n && g_ev_n < FX_EV_KEEP; ++i) {
    const tnd_event *e = tnd_event_at(ev, stride, i);
    g_ev_kind[g_ev_n] = e->kind;
    g_ev_seq[g_ev_n] = e->seq;
    ++g_ev_n;
  }
  for (i = 0; i < n_classes && i < TND_EV_N_CLASSES; ++i) g_ev_dropped[i] = dropped_by_class[i];
}
#define FX_EV_MASK (TND_EV_SUBSCRIBE(TND_EV_SECURITY) | TND_EV_SUBSCRIBE(TND_EV_ADMIN) | \
                    TND_EV_SUBSCRIBE(TND_EV_OPERATIONS) | TND_EV_SUBSCRIBE(TND_EV_USAGE) | \
                    TND_EV_SUBSCRIBE(TND_EV_FAULT))
#if defined(FX_EV_BLOCK)
#define FX_EV_OVERFLOW TND_EV_OVERFLOW_BLOCK
#else
#define FX_EV_OVERFLOW TND_EV_OVERFLOW_FAIL_CLOSED
#endif
static const tnd_events_v1 fx_events_drain = {sizeof(tnd_events_v1), FX_EV_MASK, FX_EV_OVERFLOW, 1u,
                                              fx_drain};
TND_PLUGIN_EXPORT size_t fx_pump(size_t max_events) { return g_host->events_pump(&g_token, max_events); }
TND_PLUGIN_EXPORT unsigned long fx_ev_count(void) { return g_ev_n; }
TND_PLUGIN_EXPORT uint32_t fx_ev_kind(unsigned long i) { return g_ev_kind[i]; }
TND_PLUGIN_EXPORT uint64_t fx_ev_seq(unsigned long i) { return g_ev_seq[i]; }
TND_PLUGIN_EXPORT uint32_t fx_ev_stride(void) { return g_ev_stride; }
TND_PLUGIN_EXPORT uint64_t fx_ev_dropped(uint32_t cls) { return g_ev_dropped[cls]; }
#endif
static const tnd_token_policy_v0 fx_token = {sizeof(tnd_token_policy_v0), 0u, 0, 0, 0, 0};
static const tnd_stream_filter_v0 fx_stream = {sizeof(tnd_stream_filter_v0), 0u, 0};
static const tnd_kv_lifecycle_v0 fx_kvl = {sizeof(tnd_kv_lifecycle_v0), 0u, 0, 0};
static const tnd_channel_security_v0 fx_chan = {sizeof(tnd_channel_security_v0), 0u, 0, 0, 0, 0, 0};

/* ---- CHANNEL_SECURITY that counts (FX_CHAN) -------------------------------
 * Two ranks of one test process share this provider, and they call it from
 * different threads, so the counters are atomics (GCC builtins; C99 has none). */
enum { FX_CH_CONNECTS, FX_CH_ACCEPTS, FX_CH_CLOSES, FX_CH_FRAMES, FX_CH_BAD_CTX,
       FX_CH_CONNECT_CHANNEL, FX_CH_CONNECT_LOCAL, FX_CH_CONNECT_PEER,
       FX_CH_ACCEPT_CHANNEL, FX_CH_ACCEPT_LOCAL, FX_CH_ACCEPT_PEER,
       /* calls by channel id 0..7: connects, then accepts */
       FX_CH_CONNECT_BY, FX_CH_ACCEPT_BY = FX_CH_CONNECT_BY + 8, FX_CH_N = FX_CH_ACCEPT_BY + 8 };
#define FX_CH_REFUSE_CONNECT 1
#define FX_CH_REFUSE_ACCEPT 2
#define FX_CH_SEAL_CONNECT 4
#define FX_CH_ONLY_HEARTBEAT 8 /* the refuse bits apply to TND_CH_EP_HEARTBEAT only */
static long g_ch[FX_CH_N];
static int g_ch_mode;
static int g_ch_sess; /* its address is the session every connection gets */
TND_PLUGIN_EXPORT long fx_chan_get(int which) { return __sync_fetch_and_add(&g_ch[which], 0); }
TND_PLUGIN_EXPORT void fx_chan_set_mode(int mode) {
  int i;
  for (i = 0; i < FX_CH_N; ++i) __sync_lock_test_and_set(&g_ch[i], 0);
  __sync_lock_test_and_set(&g_ch_mode, mode);
}
static int fx_ch_call(void *ctx, const tnd_channel_info *info, const int *fd, void **sess,
                      uint32_t *caps, int count, int first, int refuse_bit, int seal_bit) {
  const int mode = __sync_fetch_and_add(&g_ch_mode, 0);
  if (ctx != &g_token || info->struct_size != sizeof(*info) || *fd < 0)
    __sync_fetch_and_add(&g_ch[FX_CH_BAD_CTX], 1);
  __sync_fetch_and_add(&g_ch[count], 1);
  if (info->channel < 8u)
    __sync_fetch_and_add(
        &g_ch[(count == FX_CH_CONNECTS ? FX_CH_CONNECT_BY : FX_CH_ACCEPT_BY) + (int)info->channel], 1);
  __sync_lock_test_and_set(&g_ch[first], (long)info->channel);
  __sync_lock_test_and_set(&g_ch[first + 1], (long)info->local_rank);
  __sync_lock_test_and_set(&g_ch[first + 2], (long)info->peer_rank);
  if ((mode & refuse_bit) &&
      (!(mode & FX_CH_ONLY_HEARTBEAT) || info->channel == TND_CH_EP_HEARTBEAT))
    return 13;
  *sess = &g_ch_sess;
  if (mode & seal_bit) *caps |= TND_CHSEC_SEAL;
  return 0;
}
static int fx_ch_connect(void *ctx, const tnd_channel_info *info, int *fd, void **sess,
                         uint32_t *caps) {
  return fx_ch_call(ctx, info, fd, sess, caps, FX_CH_CONNECTS, FX_CH_CONNECT_CHANNEL,
                    FX_CH_REFUSE_CONNECT, FX_CH_SEAL_CONNECT);
}
static int fx_ch_accept(void *ctx, const tnd_channel_info *info, int *fd, void **sess,
                        uint32_t *caps) {
  return fx_ch_call(ctx, info, fd, sess, caps, FX_CH_ACCEPTS, FX_CH_ACCEPT_CHANNEL,
                    FX_CH_REFUSE_ACCEPT, 0);
}
/* The engine must never reach these two: this build runs no per-frame seal. */
static int64_t fx_ch_frame(void *ctx, void *sess, const void *in, size_t n, void *out,
                           size_t cap) {
  (void)ctx; (void)sess; (void)in; (void)n; (void)out; (void)cap;
  __sync_fetch_and_add(&g_ch[FX_CH_FRAMES], 1);
  return -1;
}
static void fx_ch_close(void *ctx, void *sess) {
  if (ctx != &g_token || sess != &g_ch_sess) __sync_fetch_and_add(&g_ch[FX_CH_BAD_CTX], 1);
  __sync_fetch_and_add(&g_ch[FX_CH_CLOSES], 1);
}
static const tnd_channel_security_v0 fx_chan_counting = {
    sizeof(tnd_channel_security_v0), 0u, fx_ch_connect, fx_ch_accept, fx_ch_frame, fx_ch_frame,
    fx_ch_close};
static const tnd_scheduling_v0 fx_sched = {sizeof(tnd_scheduling_v0), 0u, 0};
static const tnd_kv_tier_v0 fx_tier = {sizeof(tnd_kv_tier_v0), 0u, 0, 0, 0, 0};

#define P(kind, ver, name, table) {sizeof(tnd_provider), kind, ver, 0u, name, &table}

#if defined(FX_WIDE_STRIDE)
/* A later minor's tnd_provider, with one appended field. */
typedef struct fx_wide_provider {
  tnd_provider p;
  uint64_t appended;
} fx_wide_provider;
static const fx_wide_provider fx_wide[] = {
    {{sizeof(fx_wide_provider), TND_KIND_KERNELS, TND_KIND_KERNELS_VERSION, 0u, "fx.kernels",
      &fx_kernels}, 7u},
    {{sizeof(fx_wide_provider), TND_KIND_TUNING, TND_KIND_TUNING_VERSION, 0u, "fx.tuning",
      &fx_tuning}, 7u},
};
#define FX_PROVIDERS (&fx_wide[0].p)
#define FX_N_PROVIDERS 2u
#else
static const tnd_provider fx_providers[] = {
#if defined(FX_KERNELS) || defined(FX_ABI2) || defined(FX_WORKSPACE)
    P(TND_KIND_KERNELS, TND_KIND_KERNELS_VERSION, "fx.kernels", fx_kernels),
#elif defined(FX_MS_OK) || defined(FX_MS_DENY) || defined(FX_INIT_FAIL)
    P(TND_KIND_MODEL_SOURCE, TND_KIND_MODEL_SOURCE_VERSION, "fx.source", fx_ms),
#elif defined(FX_BAD_VERSION)
    P(TND_KIND_CONTROL, 1u, "fx.control", fx_control),
#elif defined(FX_BUILTIN_NAME)
    P(TND_KIND_KERNELS, TND_KIND_KERNELS_VERSION, "builtin.kernels", fx_kernels),
#elif defined(FX_SMALL_TABLE)
    P(TND_KIND_KERNELS, TND_KIND_KERNELS_VERSION, "fx.kernels", fx_kernels_small),
#elif defined(FX_MS_NO_OPEN)
    P(TND_KIND_MODEL_SOURCE, TND_KIND_MODEL_SOURCE_VERSION, "fx.source", fx_ms_no_open),
#elif defined(FX_ALLOC_A)
    P(TND_KIND_ALLOCATOR, TND_KIND_ALLOCATOR_VERSION, "fx.alloc_a", fx_alloc),
#elif defined(FX_ALLOC_B)
    P(TND_KIND_ALLOCATOR, TND_KIND_ALLOCATOR_VERSION, "fx.alloc_b", fx_alloc),
#elif defined(FX_ADM_BAD_STAGE)
    P(TND_KIND_ADMISSION, TND_KIND_ADMISSION_VERSION, "fx.adm_bad", fx_adm_bad_stage),
#elif defined(FX_EV_NO_PERIOD)
    P(TND_KIND_EVENTS, TND_KIND_EVENTS_VERSION, "fx.ev_no_period", fx_events_no_period),
#elif defined(FX_ADM_ID_A)
    P(TND_KIND_ADMISSION, TND_KIND_ADMISSION_VERSION, "fx.adm_id_a", fx_admission),
#elif defined(FX_ADM_ID_B)
    P(TND_KIND_ADMISSION, TND_KIND_ADMISSION_VERSION, "fx.adm_id_b", fx_admission),
#elif defined(FX_ADM_ID_C)
    P(TND_KIND_ADMISSION, TND_KIND_ADMISSION_VERSION, "fx.adm_id_c", fx_admission),
#elif defined(FX_ADM_QUOTA_B)
    P(TND_KIND_ADMISSION, TND_KIND_ADMISSION_VERSION, "fx.adm_quota_b", fx_adm_quota),
#elif defined(FX_ADM_QUOTA)
    P(TND_KIND_ADMISSION, TND_KIND_ADMISSION_VERSION, "fx.adm_quota", fx_adm_quota),
#elif defined(FX_CHAN)
    P(TND_KIND_CHANNEL_SECURITY, TND_KIND_CHANNEL_SECURITY_VERSION, "fx.channel_security",
      fx_chan_counting),
#elif defined(FX_EV_BLOCK) || defined(FX_EV_FAIL_CLOSED)
    P(TND_KIND_EVENTS, TND_KIND_EVENTS_VERSION, "fx.events", fx_events_drain),
    P(TND_KIND_MODEL_SOURCE, TND_KIND_MODEL_SOURCE_VERSION, "fx.source", fx_ms),
#elif defined(FX_EVERY_KIND)
    P(TND_KIND_TUNING, TND_KIND_TUNING_VERSION, "fx.tuning", fx_tuning),
    P(TND_KIND_KERNELS, TND_KIND_KERNELS_VERSION, "fx.kernels", fx_kernels),
    P(TND_KIND_ALLOCATOR, TND_KIND_ALLOCATOR_VERSION, "fx.allocator", fx_alloc),
    P(TND_KIND_COMM, TND_KIND_COMM_VERSION, "fx.comm", fx_comm),
    P(TND_KIND_ROUTING, TND_KIND_ROUTING_VERSION, "fx.routing", fx_routing),
    P(TND_KIND_FUSED_BLOCK, TND_KIND_FUSED_BLOCK_VERSION, "fx.fused_block", fx_fused),
    P(TND_KIND_CONTROL, TND_KIND_CONTROL_VERSION, "fx.control", fx_control),
    P(TND_KIND_ADMISSION, TND_KIND_ADMISSION_VERSION, "fx.admission", fx_admission),
    P(TND_KIND_EVENTS, TND_KIND_EVENTS_VERSION, "fx.events", fx_events),
    P(TND_KIND_MODEL_SOURCE, TND_KIND_MODEL_SOURCE_VERSION, "fx.source", fx_ms),
    P(TND_KIND_TOKEN_POLICY, TND_KIND_TOKEN_POLICY_VERSION, "fx.token_policy", fx_token),
    P(TND_KIND_STREAM_FILTER, TND_KIND_STREAM_FILTER_VERSION, "fx.stream_filter", fx_stream),
    P(TND_KIND_KV_LIFECYCLE, TND_KIND_KV_LIFECYCLE_VERSION, "fx.kv_lifecycle", fx_kvl),
    P(TND_KIND_CHANNEL_SECURITY, TND_KIND_CHANNEL_SECURITY_VERSION, "fx.channel_security", fx_chan),
    P(TND_KIND_SCHEDULING, TND_KIND_SCHEDULING_VERSION, "fx.scheduling", fx_sched),
    P(TND_KIND_KV_TIER, TND_KIND_KV_TIER_VERSION, "fx.kv_tier", fx_tier),
#else
#error "set FX_MODE"
#endif
};
#define FX_PROVIDERS fx_providers
#define FX_N_PROVIDERS ((uint32_t)(sizeof(fx_providers) / sizeof(fx_providers[0])))
#endif

/* Two plugins loaded together need two names (the loader refuses a repeat). */
#if defined(FX_ALLOC_B) || defined(FX_ADM_ID_B)
#define FX_NAME "fx_b"
#elif defined(FX_ADM_ID_C)
#define FX_NAME "fx_c"
#elif defined(FX_ADM_QUOTA_B)
#define FX_NAME "fx_q2"
#elif defined(FX_ADM_QUOTA)
#define FX_NAME "fx_q"
#else
#define FX_NAME "fx"
#endif

#if defined(FX_ABI2)
#define FX_MAJOR 2u
#else
#define FX_MAJOR TND_PLUGIN_ABI_MAJOR
#endif

static const tnd_plugin_desc fx_desc = {
    sizeof(tnd_plugin_desc), FX_MAJOR, TND_PLUGIN_ABI_MINOR,
    FX_N_PROVIDERS, FX_NAME, "1.0.0", "TND tests", "Apache-2.0", fx_init, fx_shutdown, FX_PROVIDERS};

TND_PLUGIN_EXPORT const tnd_plugin_desc *tnd_plugin_get_v1(void) { return &fx_desc; }
