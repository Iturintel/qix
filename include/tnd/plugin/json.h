/* json.h -- the contract of every JSON string that crosses the plugin ABI
 * (frozen at v1), and the check of its "schema" key.
 *
 * D46 §3 "Must change before the freeze". Two frozen kinds pass JSON:
 * TUNING (tuning.h: node_json, model_json, plan, window_json, actions) and
 * FUSED_BLOCK (fused_block.h: shape_json). A JSON string can grow without an ABI
 * change, which is why they use it. Without a rule, it can also break a v1
 * provider without an ABI change: rename one key and the layout test still
 * passes. These rules close that.
 *
 *   1. Every payload is one JSON object, UTF-8, NUL-terminated.
 *   2. Its top level has the key "schema" exactly once. The value is a string:
 *      the payload's schema id, one of the TND_SCHEMA_* constants in the kind's
 *      header (for example "tnd.tuning.plan.v1"). The key may sit anywhere in
 *      the object; a writer need not put it first. Every top-level key, and the
 *      value of "schema", is written with no escape sequence (no backslash), so
 *      one key has one spelling and a second "schema" cannot hide as
 *      "sch\u0065ma". A payload with two top-level "schema" keys is malformed
 *      whatever they hold: JSON parsers differ on which of two equal keys they
 *      keep, so the id the check read could differ from the id the parser reads.
 *   3. Keys are append-only within a schema id. A key that exists keeps its
 *      name, its JSON type, its unit and its meaning for as long as the id is in
 *      use. It is never renamed, never removed and never reused. A new key may be
 *      added at any level, in any minor release.
 *   4. A reader ignores a key it does not know, and treats a key it knows but
 *      does not find as absent, never as an error of the whole payload. Only a
 *      key the kind's header marks "required" may be relied on.
 *   5. A schema id never changes what it means. A change rule 3 forbids needs a
 *      new id, and a new id travels only through a new call appended to the
 *      kind's table. So through a call frozen at v1, a v1 provider always gets,
 *      and always returns, the v1 ids that call names.
 *   6. What a wrong "schema" does, checked by the side that reads the payload:
 *        - A provider that reads an input whose "schema" is missing or is not
 *          the id the call names returns TND_E_UNSUPPORTED (`supports` answers
 *          0 and says why). The engine then uses the next provider, then the
 *          builtin.
 *        - The engine that reads a provider's output whose "schema" is missing
 *          or is not the id the call names discards the whole output, logs one
 *          line naming the provider and the id it found, and goes on as if the
 *          call had returned TND_E_UNSUPPORTED. It never applies part of it.
 *
 * tnd_json_schema_check is the check both sides run. It reads the whole top
 * level: it finds the one "schema" key, and it refuses a second one, an escaped
 * top-level key, an object that never closes and text after the closing brace.
 * It is not a JSON validator: it does not look inside a nested value beyond
 * counting its brackets, so a reader still parses the payload with its own
 * parser. None of this runs per step: TUNING runs at start and once per
 * autotune window, FUSED_BLOCK once per layer stack at load.
 */
#ifndef TND_PLUGIN_JSON_H
#define TND_PLUGIN_JSON_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "tnd/plugin/tnd_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The required top-level key of every JSON payload. */
#define TND_JSON_SCHEMA_KEY "schema"

/* Skip JSON white space. */
static inline const char *tnd_json_skip_ws_(const char *p) {
  while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
  return p;
}

/* `p` points at a string's opening quote. Returns one past its closing quote,
 * or NULL when the text ends first. */
static inline const char *tnd_json_string_end_(const char *p) {
  ++p;
  while (*p != '\0' && *p != '"') {
    if (*p == '\\') {
      ++p;
      if (*p == '\0') return NULL;
    }
    ++p;
  }
  return *p == '"' ? p + 1 : NULL;
}

/* `p` points at a string's opening quote and `end` one past its closing quote.
 * Does the string hold a backslash? */
static inline int tnd_json_has_escape_(const char *p, const char *end) {
  return memchr(p, '\\', (size_t)(end - p)) != NULL;
}

/* Does `json` carry the schema id `schema` at its top level?
 *   TND_OK            the one top-level "schema" key holds exactly `schema`.
 *   TND_E_UNSUPPORTED it holds another string: a schema this reader does not speak.
 *   TND_E_INVALID     the payload breaks rule 1 or 2: `json` or `schema` is NULL,
 *                     `json` is not an object, the object has no top-level
 *                     "schema" key or has two, the value of "schema" is not a
 *                     string, a top-level key or that value holds a backslash,
 *                     the text ends before the object closes, or anything but
 *                     white space follows the closing brace.
 * TND_E_INVALID wins over the other two: a payload with two "schema" keys is
 * invalid even when the first one holds `schema`.
 * It allocates nothing and reads `json` once, front to back, to its end. */
static inline tnd_status tnd_json_schema_check(const char *json, const char *schema) {
  const char *p;
  const char *end;
  size_t want;
  int is_schema;
  int depth;
  int found = 0;
  tnd_status answer = TND_E_INVALID;

  if (json == NULL || schema == NULL) return TND_E_INVALID;
  want = strlen(schema);
  p = tnd_json_skip_ws_(json);
  if (*p != '{') return TND_E_INVALID;
  p = tnd_json_skip_ws_(p + 1);
  for (;;) {
    if (*p != '"') return TND_E_INVALID; /* an empty object, or not a key */
    end = tnd_json_string_end_(p);
    if (end == NULL) return TND_E_INVALID;
    if (tnd_json_has_escape_(p, end)) return TND_E_INVALID; /* rule 2: one spelling per key */
    is_schema = (size_t)(end - p) == sizeof(TND_JSON_SCHEMA_KEY) + 1u &&
                memcmp(p + 1, TND_JSON_SCHEMA_KEY, sizeof(TND_JSON_SCHEMA_KEY) - 1u) == 0;
    p = tnd_json_skip_ws_(end);
    if (*p != ':') return TND_E_INVALID;
    p = tnd_json_skip_ws_(p + 1);
    if (is_schema) {
      if (found) return TND_E_INVALID; /* rule 2: exactly once */
      found = 1;
      if (*p != '"') return TND_E_INVALID;
      end = tnd_json_string_end_(p);
      if (end == NULL) return TND_E_INVALID;
      if (tnd_json_has_escape_(p, end)) return TND_E_INVALID;
      answer = ((size_t)(end - p) == want + 2u && memcmp(p + 1, schema, want) == 0)
                   ? TND_OK
                   : TND_E_UNSUPPORTED;
      p = tnd_json_skip_ws_(end);
    } else {
      /* Skip this key's value: to the next ',' or '}' of the top level. */
      depth = 0;
      for (;;) {
        if (*p == '\0') return TND_E_INVALID;
        if (*p == '"') {
          p = tnd_json_string_end_(p);
          if (p == NULL) return TND_E_INVALID;
          continue;
        }
        if (*p == '{' || *p == '[') {
          ++depth;
        } else if (*p == '}' || *p == ']') {
          if (depth == 0) break;
          --depth;
        } else if (*p == ',' && depth == 0) {
          break;
        }
        ++p;
      }
    }
    if (*p == ',') { /* another key follows; keep reading, a second "schema" may too */
      p = tnd_json_skip_ws_(p + 1);
      continue;
    }
    if (*p != '}') return TND_E_INVALID; /* cut short, or a ']' closed the object */
    p = tnd_json_skip_ws_(p + 1);
    if (*p != '\0') return TND_E_INVALID; /* text after the object */
    return found ? answer : TND_E_INVALID;
  }
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_JSON_H */
