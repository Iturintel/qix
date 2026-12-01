#pragma once

#include <cstdint>

#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"

namespace tnd {

// Two-level prefix-cache map (Gap 7): 128-bit content hash -> small list of
// blocks sharing that content. Mirrors vLLM's cached_block_hash_to_block. The
// per-hash list lets a freed-but-still-cached duplicate block stay reachable
// instead of being clobbered by a later identical-content block. find() returns
// the most recently registered block; BlockManager validates content_hash on
// use and eagerly evicts a block's stale entry when it is reused, so the lists
// stay bounded under high churn.
class PrefixHashMap {
public:
    int32_t find(uint64_t hash_lo, uint64_t hash_hi) const {
        auto it = map_.find(HashKey{hash_lo, hash_hi});
        if (it == map_.end() || it->second.empty()) return -1;
        return it->second.back();
    }

    void insert(uint64_t hash_lo, uint64_t hash_hi, int32_t block_id) {
        auto& blocks = map_[HashKey{hash_lo, hash_hi}];
        for (int32_t b : blocks) {
            if (b == block_id) return;  // already registered
        }
        blocks.push_back(block_id);
    }

    bool remove(uint64_t hash_lo, uint64_t hash_hi, int32_t block_id) {
        auto it = map_.find(HashKey{hash_lo, hash_hi});
        if (it == map_.end()) return false;
        auto& blocks = it->second;
        for (size_t i = 0; i < blocks.size(); ++i) {
            if (blocks[i] == block_id) {
                blocks[i] = blocks.back();
                blocks.pop_back();
                if (blocks.empty()) map_.erase(it);
                return true;
            }
        }
        return false;
    }

    // Number of distinct content hashes currently registered.
    size_t size() const { return map_.size(); }
    void clear() { map_.clear(); }

private:
    struct HashKey {
        uint64_t lo, hi;
        bool operator==(const HashKey& o) const { return lo == o.lo && hi == o.hi; }
    };

    struct HashKeyHash {
        size_t operator()(const HashKey& k) const {
            return k.lo ^ (k.hi * 0x9e3779b97f4a7c15ULL);
        }
    };

    absl::flat_hash_map<HashKey, absl::InlinedVector<int32_t, 2>, HashKeyHash> map_;
};

// Streaming block hasher using xxHash-128 with chain hashing.
// Each block's hash incorporates the previous block's hash, creating
// a hash chain: H(block_n) = xxh128(H(block_{n-1}) || tokens_n)
class BlockHasher {
public:
    struct HashResult {
        uint64_t lo;
        uint64_t hi;
        bool is_full_block;
    };

    // extra_key folds a request-scoped 128-bit key (LoRA id, multimodal hash,
    // tenant cache_salt) into the first block's hash so distinct tenants with
    // identical token windows never share physical KV blocks. Zero key (the
    // default) is byte-identical to the plain-text path.
    explicit BlockHasher(int32_t block_size, uint64_t extra_key_lo = 0,
                         uint64_t extra_key_hi = 0);
    ~BlockHasher();

    // Append a single token. Returns hash result if a full block was completed.
    HashResult append_token(int32_t token_id);

    // Append multiple tokens. Writes completed block hashes to output arrays.
    // Returns the number of full blocks completed.
    int32_t append_tokens(const int32_t* tokens, int32_t n,
                          uint64_t* out_lo, uint64_t* out_hi);

    // Reset state for a new request.
    void reset();

    // Re-seed the chain at an already-computed block boundary so hashing can
    // continue from block k+1 without replaying blocks 0..k. The extra key is
    // already folded into prev_lo/prev_hi by construction (it enters the chain
    // at block 0), so a resumed chain is byte-identical to an unbroken one.
    // Used to extend a request's hash chain over generated tokens.
    void resume(uint64_t prev_lo, uint64_t prev_hi);

    int32_t block_size() const { return block_size_; }
    int32_t tokens_in_current_block() const { return tokens_in_current_block_; }

private:
    void finalize_block(uint64_t& out_lo, uint64_t& out_hi);
    // Reset the XXH3 state and fold in the extra key (if non-zero).
    void seed_state();

    int32_t block_size_;
    int32_t tokens_in_current_block_;
    uint64_t prev_hash_lo_;
    uint64_t prev_hash_hi_;
    uint64_t extra_key_lo_;
    uint64_t extra_key_hi_;

    // Opaque pointer to XXH3 state (avoids xxhash.h in header)
    void* state_;
};

} // namespace tnd
