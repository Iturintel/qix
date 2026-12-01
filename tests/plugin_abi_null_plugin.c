/* A plugin written in plain C99 against include/tnd/plugin.
 *
 * It fills one call table of every kind with calls that do nothing, and exports
 * the entry symbol. CMake builds it with -std=c99 -pedantic -Werror, so a header
 * that is not C99, or a table a C plugin cannot fill, fails the build.
 * tests/test_plugin_abi.cpp links it and reads the descriptor back.
 */
#include "tnd/plugin/plugin.h"
#include "tnd/plugin/layout_check.h"

/* The opt-in layout check an outside plugin author runs (layout_check.h):
 * built here under -std=c99 -pedantic -Werror, its C99 typedef path. */
TND_PLUGIN_LAYOUT_CHECK();

/* C99 has no _Static_assert: a negative array size fails the build instead. */
#define TND_C_ASSERT(name, cond) typedef char tnd_c_assert_##name[(cond) ? 1 : -1]
TND_C_ASSERT(request_ctx_96, sizeof(tnd_request_ctx) == 96);
TND_C_ASSERT(admit_info_32, sizeof(tnd_admit_info) == 32);
TND_C_ASSERT(usage_40, sizeof(tnd_usage) == 40);
TND_C_ASSERT(http_header_24, sizeof(tnd_http_header) == 24);
TND_C_ASSERT(http_req_64, sizeof(tnd_http_req) == 64);
TND_C_ASSERT(event_96, sizeof(tnd_event) == 96);
TND_C_ASSERT(usage_fits_payload, sizeof(tnd_usage) <= TND_EV_PAYLOAD_BYTES);
TND_C_ASSERT(fault_has_its_own_class, TND_EV_CLASS(TND_EV_FAULT_REPORT) == TND_EV_FAULT);
TND_C_ASSERT(driver_writes_operations_only,
             TND_EV_CLASS_ON_DRIVER_THREAD(TND_EV_OPERATIONS) &&
                 !TND_EV_CLASS_ON_DRIVER_THREAD(TND_EV_USAGE) &&
                 !TND_EV_CLASS_ON_DRIVER_THREAD(TND_EV_FAULT));

static tnd_status np_init(const tnd_host_api *host, void **ctx, char *why, size_t why_len) {
  (void)why; (void)why_len;
  *ctx = 0;
  /* Both workspace calls carry a pool id; a v1.0 plugin passes the host's default.
   * Device 2, pool 0 and 5 bytes are three different values on purpose: the
   * test's host records what arrives in each position (PluginAbi.
   * WorkspaceCallsCarryDeviceThenPoolThenBytes). */
  if (host != 0 && host->workspace_alloc != 0 && host->workspace_free != 0) {
    void *p = 0;
    if (host->workspace_alloc(2, TND_POOL_HOST_DEFAULT, 5u, &p) == TND_OK)
      host->workspace_free(2, TND_POOL_HOST_DEFAULT, p);
  }
  return TND_OK;
}
static void np_shutdown(void *ctx) { (void)ctx; }

/* ADMISSION: admit everything, at the identity stage. */
static tnd_status np_admit(void *ctx, const tnd_http_req *req, tnd_request_ctx *rctx,
                           tnd_admit_verdict *out) {
  uint32_t i;
  (void)ctx; (void)rctx;
  /* Headers are read by the host's stride, never req->headers[i]. */
  for (i = 0; i < req->n_headers; ++i) (void)tnd_http_header_at(req, i)->name_len;
  out->verdict = TND_ADMIT_ADMIT;
  return TND_OK;
}
static tnd_status np_admit_tokens(void *ctx, const tnd_request_ctx *rctx,
                                  const tnd_admit_info *info, tnd_admit_verdict *out) {
  (void)ctx; (void)rctx; (void)info;
  out->verdict = TND_ADMIT_ADMIT;
  return TND_OK;
}
static void np_release(void *ctx, uint64_t req_id, const tnd_usage *usage) {
  (void)ctx; (void)req_id; (void)usage;
}
static const tnd_admission_v1 np_admission = {
    sizeof(tnd_admission_v1), TND_ADMIT_STAGE_IDENTITY, np_admit, np_admit_tokens, np_release};

/* EVENTS: subscribed to nothing, so the engine writes nothing. */
static void np_drain(void *ctx, const tnd_event *ev, size_t n, uint32_t stride,
                     const uint64_t *dropped, size_t n_classes) {
  size_t i;
  (void)ctx; (void)dropped; (void)n_classes;
  /* Records are read by the host's stride, never ev[i]. */
  for (i = 0; i < n; ++i) (void)tnd_event_at(ev, stride, i)->seq;
}
static const tnd_events_v1 np_events = {sizeof(tnd_events_v1), 0u, TND_EV_OVERFLOW_BLOCK, 1u,
                                        np_drain};

/* MODEL_SOURCE: refuses every model, so a test can see the load stop. */
static tnd_status np_open(void *ctx, const char *uri, const char *revision, char *root,
                          size_t root_cap, void **model, char *why, size_t why_len) {
  (void)ctx; (void)uri; (void)revision; (void)root; (void)root_cap;
  *model = 0;
  if (why_len > 0) why[0] = '\0';
  return TND_E_DENIED;
}
static const tnd_model_source_v1 np_model_source = {
    sizeof(tnd_model_source_v1), 0u, np_open, 0, 0, 0, 0, 0, 0};

/* The remaining kinds: zero tables of the right size, which the engine would
 * refuse at load (a NULL call), and which prove only that C can declare them. */
/* TUNING: one call, so C checks the "schema" key of both inputs and writes it
 * into the output (json.h). */
static tnd_status np_resolve_plan(void *ctx, const char *node_json, const char *model_json,
                                  char *plan, size_t cap, size_t *len) {
  static const char out[] = "{\"" TND_JSON_SCHEMA_KEY "\":\"" TND_SCHEMA_TUNING_PLAN "\"}";
  (void)ctx;
  if (tnd_json_schema_check(node_json, TND_SCHEMA_TUNING_NODE) != TND_OK ||
      tnd_json_schema_check(model_json, TND_SCHEMA_TUNING_MODEL) != TND_OK)
    return TND_E_UNSUPPORTED;
  *len = sizeof(out) - 1u;
  if (*len >= cap) return TND_E_INVALID;
  memcpy(plan, out, sizeof(out));
  return TND_OK;
}
static const tnd_tuning_v1 np_tuning = {sizeof(tnd_tuning_v1), 0u, np_resolve_plan, 0};
static const tnd_kernels_v1 np_kernels = {sizeof(tnd_kernels_v1), 0u, 0, 0, 0, 0};
static const tnd_allocator_v1 np_allocator = {sizeof(tnd_allocator_v1), 0u, 0, 0, 0, 0, 0,
                                              0, 0, 0, 0, 0};
static const tnd_comm_v1 np_comm = {sizeof(tnd_comm_v1), 0u, 0, 0, 0, 0, 0, 0, 0, 0, 0};
/* ROUTING: the two calls that carry the request id, so C checks their arguments. */
static void np_on_first_byte(void *ctx, uint64_t req_id, int32_t copy, int64_t charged) {
  (void)ctx; (void)req_id; (void)copy; (void)charged;
}
static void np_route_release(void *ctx, uint64_t req_id, int32_t copy, int64_t charged,
                             uint32_t ok, uint32_t first_byte_seen) {
  (void)ctx; (void)req_id; (void)copy; (void)charged; (void)ok; (void)first_byte_seen;
}
static const tnd_routing_v1 np_routing = {
    sizeof(tnd_routing_v1), 0u, 0, 0, np_on_first_byte, np_route_release, 0, 0};
/* FUSED_BLOCK: `supports` takes a stack only when its shape carries the schema id. */
static int32_t np_supports(void *ctx, const tnd_block_query *q, char *why, size_t why_len) {
  static const char no_schema[] = "shape_json has no \"schema\": \"" TND_SCHEMA_FUSED_BLOCK_SHAPE "\"";
  (void)ctx;
  if (tnd_json_schema_check(q->shape_json, TND_SCHEMA_FUSED_BLOCK_SHAPE) == TND_OK) {
    if (why_len > 0) why[0] = '\0';
    return 1;
  }
  if (why_len >= sizeof(no_schema)) memcpy(why, no_schema, sizeof(no_schema));
  else if (why_len > 0) why[0] = '\0';
  return 0;
}
static const tnd_fused_block_v1 np_fused = {sizeof(tnd_fused_block_v1), 0u, np_supports, 0, 0,
                                            0, 0};
static const tnd_control_v0 np_control = {sizeof(tnd_control_v0), 0u, 0, 0};
static const tnd_token_policy_v0 np_token_policy = {sizeof(tnd_token_policy_v0), 0u, 0, 0, 0,
                                                    0};
static const tnd_stream_filter_v0 np_stream_filter = {sizeof(tnd_stream_filter_v0), 0u, 0};
static const tnd_kv_lifecycle_v0 np_kv_lifecycle = {sizeof(tnd_kv_lifecycle_v0), 0u, 0, 0};
static const tnd_channel_security_v0 np_channel = {sizeof(tnd_channel_security_v0), 0u, 0, 0,
                                                   0, 0, 0};
static const tnd_scheduling_v0 np_scheduling = {sizeof(tnd_scheduling_v0), 0u, 0};
static const tnd_kv_tier_v0 np_kv_tier = {sizeof(tnd_kv_tier_v0), 0u, 0, 0, 0, 0};

#define NP_PROVIDER(kind, version, table) \
  { sizeof(tnd_provider), kind, version, 0u, "null." #table, &table }

static const tnd_provider np_providers[] = {
    NP_PROVIDER(TND_KIND_TUNING, TND_KIND_TUNING_VERSION, np_tuning),
    NP_PROVIDER(TND_KIND_KERNELS, TND_KIND_KERNELS_VERSION, np_kernels),
    NP_PROVIDER(TND_KIND_ALLOCATOR, TND_KIND_ALLOCATOR_VERSION, np_allocator),
    NP_PROVIDER(TND_KIND_COMM, TND_KIND_COMM_VERSION, np_comm),
    NP_PROVIDER(TND_KIND_ROUTING, TND_KIND_ROUTING_VERSION, np_routing),
    NP_PROVIDER(TND_KIND_FUSED_BLOCK, TND_KIND_FUSED_BLOCK_VERSION, np_fused),
    NP_PROVIDER(TND_KIND_CONTROL, TND_KIND_CONTROL_VERSION, np_control),
    NP_PROVIDER(TND_KIND_ADMISSION, TND_KIND_ADMISSION_VERSION, np_admission),
    NP_PROVIDER(TND_KIND_EVENTS, TND_KIND_EVENTS_VERSION, np_events),
    NP_PROVIDER(TND_KIND_MODEL_SOURCE, TND_KIND_MODEL_SOURCE_VERSION, np_model_source),
    NP_PROVIDER(TND_KIND_TOKEN_POLICY, TND_KIND_TOKEN_POLICY_VERSION, np_token_policy),
    NP_PROVIDER(TND_KIND_STREAM_FILTER, TND_KIND_STREAM_FILTER_VERSION, np_stream_filter),
    NP_PROVIDER(TND_KIND_KV_LIFECYCLE, TND_KIND_KV_LIFECYCLE_VERSION, np_kv_lifecycle),
    NP_PROVIDER(TND_KIND_CHANNEL_SECURITY, TND_KIND_CHANNEL_SECURITY_VERSION, np_channel),
    NP_PROVIDER(TND_KIND_SCHEDULING, TND_KIND_SCHEDULING_VERSION, np_scheduling),
    NP_PROVIDER(TND_KIND_KV_TIER, TND_KIND_KV_TIER_VERSION, np_kv_tier),
};

static const tnd_plugin_desc np_desc = {
    sizeof(tnd_plugin_desc), TND_PLUGIN_ABI_MAJOR, TND_PLUGIN_ABI_MINOR,
    (uint32_t)(sizeof(np_providers) / sizeof(np_providers[0])),
    "null", "0.0.0", "TND tests", "Apache-2.0", np_init, np_shutdown, np_providers};

/* Named for the test, not tnd_plugin_get_v1, so linking it into the test binary
 * cannot clash with a real plugin's symbol. */
const tnd_plugin_desc *tnd_test_null_plugin_get_v1(void) { return &np_desc; }
