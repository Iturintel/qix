// request_ctx.h -- the engine's side of the plugin request context
// (include/tnd/plugin/request.h). Header-only, no dependencies beyond
// the ABI header, so the scheduler tests can use it without the serve loop.
#pragma once

#include <cstdint>

#include "include/tnd/plugin/request.h"

namespace tnd {

// The request context's 16-byte cache key as BlockHasher's two words: bytes 0-7
// are extra_key_lo and bytes 8-15 extra_key_hi, each little-endian on every host
// (include/tnd/plugin/request.h). A zero key gives 0, 0: today's hashes.
inline uint64_t cache_key_word(const tnd_request_ctx &c, int word) {
  uint64_t v = 0;
  for (int b = 7; b >= 0; --b) v = (v << 8) | c.cache_key[word * 8 + b];
  return v;
}
inline uint64_t cache_key_lo(const tnd_request_ctx &c) { return cache_key_word(c, 0); }
inline uint64_t cache_key_hi(const tnd_request_ctx &c) { return cache_key_word(c, 1); }

} // namespace tnd
