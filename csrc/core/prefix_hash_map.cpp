#include "csrc/core/prefix_hash_map.h"

#include <cstring>
#include <xxhash.h>

namespace tnd {

BlockHasher::BlockHasher(int32_t block_size, uint64_t extra_key_lo,
                         uint64_t extra_key_hi)
    : block_size_(block_size), tokens_in_current_block_(0), prev_hash_lo_(0),
      prev_hash_hi_(0), extra_key_lo_(extra_key_lo), extra_key_hi_(extra_key_hi) {
  state_ = XXH3_createState();
  seed_state();
}

BlockHasher::~BlockHasher() {
  XXH3_freeState(static_cast<XXH3_state_t *>(state_));
}

void BlockHasher::seed_state() {
  auto *s = static_cast<XXH3_state_t *>(state_);
  XXH3_128bits_reset(s);
  // Fold the request-scoped extra key into the first block's hash so the whole
  // chain diverges across tenants. A zero key feeds nothing, preserving the
  // exact hashes of the plain-text path (no LoRA / mm / cache_salt).
  // A non-zero key goes in behind an 8-byte domain tag. Without it, block 0
  // would hash xxh3(lo || hi || tokens), the same framing as a later block's
  // xxh3(prev_lo || prev_hi || tokens), so a key equal to some chained digest
  // would name that later block's content (plugin ABI decision A18).
  if (extra_key_lo_ != 0 || extra_key_hi_ != 0) {
    static constexpr uint64_t kKeyDomainTag = 0x3159454B2E444E54ull; // "TND.KEY1"
    XXH3_128bits_update(s, &kKeyDomainTag, sizeof(uint64_t));
    XXH3_128bits_update(s, &extra_key_lo_, sizeof(uint64_t));
    XXH3_128bits_update(s, &extra_key_hi_, sizeof(uint64_t));
  }
}

void BlockHasher::reset() {
  tokens_in_current_block_ = 0;
  prev_hash_lo_ = 0;
  prev_hash_hi_ = 0;
  seed_state();
}

void BlockHasher::resume(uint64_t prev_lo, uint64_t prev_hi) {
  auto *s = static_cast<XXH3_state_t *>(state_);
  tokens_in_current_block_ = 0;
  prev_hash_lo_ = prev_lo;
  prev_hash_hi_ = prev_hi;
  // Same two updates finalize_block() performs after a digest, so a resumed
  // chain and an unbroken one produce identical hashes for every later block.
  XXH3_128bits_reset(s);
  XXH3_128bits_update(s, &prev_hash_lo_, sizeof(uint64_t));
  XXH3_128bits_update(s, &prev_hash_hi_, sizeof(uint64_t));
}

void BlockHasher::finalize_block(uint64_t &out_lo, uint64_t &out_hi) {
  auto *s = static_cast<XXH3_state_t *>(state_);
  XXH128_hash_t h = XXH3_128bits_digest(s);
  out_lo = h.low64;
  out_hi = h.high64;

  // Save as chain seed for next block
  prev_hash_lo_ = h.low64;
  prev_hash_hi_ = h.high64;
  tokens_in_current_block_ = 0;

  // Reset state and seed with previous block hash for chain hashing
  XXH3_128bits_reset(s);
  XXH3_128bits_update(s, &prev_hash_lo_, sizeof(uint64_t));
  XXH3_128bits_update(s, &prev_hash_hi_, sizeof(uint64_t));
}

BlockHasher::HashResult BlockHasher::append_token(int32_t token_id) {
  auto *s = static_cast<XXH3_state_t *>(state_);
  XXH3_128bits_update(s, &token_id, sizeof(int32_t));
  tokens_in_current_block_++;

  HashResult result{0, 0, false};
  if (tokens_in_current_block_ == block_size_) {
    finalize_block(result.lo, result.hi);
    result.is_full_block = true;
  }
  return result;
}

int32_t BlockHasher::append_tokens(const int32_t *tokens, int32_t n,
                                   uint64_t *out_lo, uint64_t *out_hi) {
  auto *s = static_cast<XXH3_state_t *>(state_);
  int32_t num_completed = 0;

  for (int32_t i = 0; i < n; ++i) {
    XXH3_128bits_update(s, &tokens[i], sizeof(int32_t));
    tokens_in_current_block_++;

    if (tokens_in_current_block_ == block_size_) {
      finalize_block(out_lo[num_completed], out_hi[num_completed]);
      num_completed++;
    }
  }
  return num_completed;
}

} // namespace tnd
