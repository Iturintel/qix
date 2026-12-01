#ifndef TND_SERVER_RAGGED_CHECK_H
#define TND_SERVER_RAGGED_CHECK_H
// Checks on a speculative (ragged) result before the forward bridge writes it
// into the serve loop's buffers
// phase A5; review-2026-11-20-a5 m2, m3). Python-free, so the host-only tests
// can call them; forward_bridge.cpp calls them on the async collect.
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tnd {
namespace server {

// A result that carries `accepted_counts` must carry `new_token_offsets` and
// `emitted_token_ids` too. Without them the async slot's offset and token
// buffers still hold that slot's previous step, and the fold would append those
// tokens with the new counts. Throws, which stops the loop (fail_forward).
inline void check_ragged_keys(bool has_counts, bool has_offsets, bool has_tokens) {
  if (has_counts && !(has_offsets && has_tokens)) {
    throw std::runtime_error(
        std::string("forward bridge: a speculative result has accepted_counts but no ") +
        (has_offsets ? "emitted_token_ids" : "new_token_offsets") +
        "; folding it would read the previous step's offsets and tokens");
  }
}

// `tokens` ints are about to be written into a buffer of `capacity` ints.
// capacity < 0: not known (the synchronous crossing), not checked.
inline void check_ragged_fits(int64_t tokens, int64_t capacity) {
  if (capacity >= 0 && (tokens < 0 || tokens > capacity)) {
    throw std::runtime_error("forward bridge: a speculative result holds " +
                             std::to_string(tokens) + " tokens; the buffer holds " +
                             std::to_string(capacity) +
                             " (max_num_seqs x (K + 1)); refusing to overrun it");
  }
}

} // namespace server
} // namespace tnd
#endif
