#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>

namespace tnd {

// 32-byte block metadata — fits two per cache line.
// All block metadata lives in a contiguous arena for L2-friendly iteration.
// Layout carefully ordered to avoid padding: uint64_t first, then int32_t fields.
struct BlockMeta {
    uint64_t content_hash;  // Prefix cache content hash (0 = unhashed)
    int32_t block_id;       // Physical block index in GPU memory
    int32_t ref_cnt;        // Number of requests using this block
    int32_t prev;           // Index into arena (free list prev, -1 if not in list)
    int32_t next;           // Index into arena (free list next, -1 if not in list)
    int32_t hash_bucket;    // Index into hash table (-1 = no hash)
    int32_t kv_group_id;    // KV cache group (for hybrid attention)
};
static_assert(sizeof(BlockMeta) == 32, "BlockMeta must be 32 bytes");

// Contiguous arena of block metadata. Allocates num_blocks + 2 sentinel nodes
// at the end (used by FreeBlockList for head/tail sentinels).
class BlockArena {
public:
    explicit BlockArena(int32_t num_blocks)
        : num_blocks_(num_blocks) {
        // +2 for sentinel nodes used by FreeBlockList
        blocks_.resize(num_blocks + 2);
        reset_from(0);
    }

    // Grow to new_num_blocks usable blocks. The
    // old sentinel slots become ordinary blocks and the sentinels move to the
    // new end, unlinked: only FreeBlockList::grow calls this, and it re-links
    // them. Blocks below the old count keep their state.
    void grow(int32_t new_num_blocks) {
        const int32_t old = num_blocks_;
        blocks_.resize(new_num_blocks + 2);
        num_blocks_ = new_num_blocks;
        reset_from(old);
    }

    BlockMeta& operator[](int32_t id) {
        assert(id >= 0 && id < static_cast<int32_t>(blocks_.size()));
        return blocks_[id];
    }

    const BlockMeta& operator[](int32_t id) const {
        assert(id >= 0 && id < static_cast<int32_t>(blocks_.size()));
        return blocks_[id];
    }

    BlockMeta* data() { return blocks_.data(); }
    const BlockMeta* data() const { return blocks_.data(); }

    // Number of usable blocks (excludes sentinels)
    int32_t size() const { return num_blocks_; }

    // Total capacity including sentinels
    int32_t capacity() const { return static_cast<int32_t>(blocks_.size()); }

    // Sentinel indices (last two entries)
    int32_t sentinel_head_idx() const { return num_blocks_; }
    int32_t sentinel_tail_idx() const { return num_blocks_ + 1; }

private:
    void reset_from(int32_t first) {
        for (int32_t i = first; i < static_cast<int32_t>(blocks_.size()); ++i) {
            blocks_[i].content_hash = 0;
            blocks_[i].block_id = i;
            blocks_[i].ref_cnt = 0;
            blocks_[i].prev = -1;
            blocks_[i].next = -1;
            blocks_[i].hash_bucket = -1;
            blocks_[i].kv_group_id = -1;
        }
    }

    std::vector<BlockMeta> blocks_;
    int32_t num_blocks_;
};

// Block free-pool eviction policy.
//   LRU     — pop the least-recently-freed block (head). A block freed long ago
//             is reused first; recently-freed (e.g. a shared system-prompt
//             prefix) survives longest. This is the default and the policy the
//             shared-prefix-cache-survival path needs.
//   NEWEST  — pop the most-recently-freed block (tail / MRU). The old LIFO
//             behaviour, kept opt-in.
//   PRIORITY / LARGEST — not yet implemented; the BlockManager parser
//             fail-opens these to LRU (documented in block_manager.cpp).
//   LRFU    — BlockManager keeps the cached free blocks in a heap keyed by
//             log2(crf) + log2(1 + 1/depth) and evicts the lowest key first.
//             This list then holds only the uncached free blocks, in LRU
//             order, and they go before any cached block.
enum class EvictionPolicy : uint8_t { LRU = 0, NEWEST = 1, PRIORITY = 2, LARGEST = 3, LRFU = 4 };

// Intrusive doubly-linked free block list with O(1) pop, push, and remove-by-ID.
//
// Design (mirrors vLLM v1 FreeKVCacheBlockQueue,
// examples/vllm/vllm/v1/core/kv_cache_utils.py:164-372): the list threads
// through the otherwise-unused BlockMeta.prev/next int32 fields in the arena.
// Two sentinel nodes (the arena's last two entries,
// BlockArena::sentinel_head_idx()/sentinel_tail_idx()) act as fake head/tail so
// every splice is branch-free on null. No separate pool/pos vectors and no
// per-op allocation — the structure is the arena itself plus a small bitset for
// O(1) contains().
//
// Eviction order (the load-bearing property): freed blocks append to the TAIL
// and are evicted LAST; popleft pulls from the HEAD = least-recently-freed = LRU
// victim. Combined with BlockManager::free_request freeing a request's blocks in
// reverse (suffix-first), the deepest/least-shared block lands nearest the
// eviction front while block 0 (the shared prefix root) lands at the tail and
// survives until the pool fully drains.
//
// Trivially-copyable members only (BlockArena*, three int32, a uint8 enum, and a
// std::vector<uint8_t>) to keep the ABI clean under the pinned CXX11 ABI.
class FreeBlockList {
public:
    // Intrusive constructor: links live in the arena, sentinels are its last two
    // nodes. The list starts empty (head <-> tail directly connected).
    FreeBlockList(BlockArena& arena, int32_t head_sentinel, int32_t tail_sentinel)
        : arena_(&arena),
          head_(head_sentinel),
          tail_(tail_sentinel),
          num_free_(0),
          policy_(EvictionPolicy::LRU),
          in_free_(arena.capacity(), 0) {
        (*arena_)[head_].next = tail_;
        (*arena_)[head_].prev = -1;
        (*arena_)[tail_].prev = head_;
        (*arena_)[tail_].next = -1;
    }

    // LRFU orders the uncached free blocks this list holds by release time,
    // as LRU does (BlockManager keeps the cached ones in its own heap).
    void set_policy(EvictionPolicy p) { policy_ = p == EvictionPolicy::LRFU ? EvictionPolicy::LRU : p; }
    EvictionPolicy policy() const { return policy_; }

    // Reset to empty, re-seating the sentinels. Used by apply_defrag, which
    // permutes BlockMeta (clobbering prev/next links) and then rebuilds the
    // free set from scratch — so the old chain must not be walked.
    void clear() {
        (*arena_)[head_].next = tail_;
        (*arena_)[head_].prev = -1;
        (*arena_)[tail_].prev = head_;
        (*arena_)[tail_].next = -1;
        std::fill(in_free_.begin(), in_free_.end(), static_cast<uint8_t>(0));
        num_free_ = 0;
    }

    // Pop up to n blocks. Returns count actually popped.
    // LRU pops from the head (oldest freed first); NEWEST pops from the tail
    // (most-recently freed first, the legacy LIFO behaviour).
    int32_t popleft_n(int32_t n, int32_t* out_ids) {
        int32_t count = std::min(n, num_free_);
        if (count == 0) return 0;

        BlockMeta* arena_data = arena_->data();
        uint8_t* in_free_data = in_free_.data();

        if (policy_ == EvictionPolicy::LRU) {
            int32_t current = arena_data[head_].next;
            for (int32_t i = 0; i < count; ++i) {
                out_ids[i] = current;
                in_free_data[current] = 0;
                current = arena_data[current].next;
            }
            arena_data[head_].next = current;
            arena_data[current].prev = head_;
        } else {
            int32_t current = arena_data[tail_].prev;
            for (int32_t i = 0; i < count; ++i) {
                out_ids[i] = current;
                in_free_data[current] = 0;
                current = arena_data[current].prev;
            }
            arena_data[tail_].prev = current;
            arena_data[current].next = tail_;
        }
        num_free_ -= count;
        return count;
    }

    // Push blocks back to the pool. Each lands at the TAIL (most-recently freed),
    // so under LRU it is evicted last.
    void append_n(const int32_t* block_ids, int32_t n) {
        if (n == 0) return;
        BlockMeta* arena_data = arena_->data();
        uint8_t* in_free_data = in_free_.data();
        int32_t last = arena_data[tail_].prev;
        arena_data[last].next = block_ids[0];

        for (int32_t i = 0; i < n - 1; ++i) {
            int32_t curr = block_ids[i];
            int32_t nxt = block_ids[i + 1];
            in_free_data[curr] = 1;
            arena_data[curr].prev = last;
            arena_data[curr].next = nxt;
            last = curr;
        }

        int32_t final_node = block_ids[n - 1];
        in_free_data[final_node] = 1;
        arena_data[final_node].prev = last;
        arena_data[final_node].next = tail_;

        arena_data[tail_].prev = final_node;
        num_free_ += n;
    }

    // O(1) removal by block ID. Used by touch() when a free block becomes a
    // prefix-cache hit. No-op if the block is not currently free.
    void remove(int32_t block_id) {
        if (block_id < 0 || block_id >= static_cast<int32_t>(in_free_.size())) return;
        uint8_t* in_free_data = in_free_.data();
        if (in_free_data[block_id] == 0) return;

        BlockMeta* arena_data = arena_->data();
        BlockMeta& m = arena_data[block_id];
        int32_t p = m.prev;
        int32_t nx = m.next;
        if (p >= 0) arena_data[p].next = nx;
        if (nx >= 0) arena_data[nx].prev = p;
        
        in_free_data[block_id] = 0;
        num_free_--;
    }

    // Grow the arena to new_num_blocks blocks and put the new ids
    // (old count .. new_num_blocks-1) where the next pop takes them first:
    // after the head under LRU, before the tail otherwise (popleft_n takes from
    // the tail for every non-LRU policy). A new block holds no prefix-cache
    // content, so taking it first keeps cached blocks alive longer. The
    // sentinels move to the arena's new end; the free blocks already listed
    // keep their order. No-op when new_num_blocks <= the arena's size.
    void grow(int32_t new_num_blocks) {
        const int32_t old = arena_->size();
        if (new_num_blocks <= old) return;
        const int32_t first = (*arena_)[head_].next;  // == tail_ when empty
        const int32_t last = (*arena_)[tail_].prev;   // == head_ when empty
        const bool was_empty = first == tail_;
        arena_->grow(new_num_blocks);
        head_ = arena_->sentinel_head_idx();
        tail_ = arena_->sentinel_tail_idx();
        in_free_.resize(arena_->capacity(), 0);
        in_free_[head_] = in_free_[tail_] = 0;

        BlockMeta* a = arena_->data();
        a[head_].prev = -1;
        a[tail_].next = -1;
        if (was_empty) {
            a[head_].next = tail_;
            a[tail_].prev = head_;
        } else {
            a[head_].next = first;
            a[first].prev = head_;
            a[last].next = tail_;
            a[tail_].prev = last;
        }

        // Splice old .. new_num_blocks-1 in between `before` and `after`.
        const int32_t before = policy_ == EvictionPolicy::LRU ? head_ : a[tail_].prev;
        const int32_t after = a[before].next;
        int32_t prev = before;
        for (int32_t id = old; id < new_num_blocks; ++id) {
            a[prev].next = id;
            a[id].prev = prev;
            in_free_[id] = 1;
            prev = id;
        }
        a[prev].next = after;
        a[after].prev = prev;
        num_free_ += new_num_blocks - old;
    }

    int32_t num_free() const { return num_free_; }
    bool empty() const { return num_free_ == 0; }

    bool contains(int32_t block_id) const {
        return block_id >= 0 && block_id < static_cast<int32_t>(in_free_.size())
               && in_free_[block_id] != 0;
    }

private:
    BlockArena* arena_;          // not owned
    int32_t head_;               // head sentinel arena index
    int32_t tail_;               // tail sentinel arena index
    int32_t num_free_;
    EvictionPolicy policy_;
    std::vector<uint8_t> in_free_;  // O(1) membership: in_free_[block_id] != 0
};

} // namespace tnd
