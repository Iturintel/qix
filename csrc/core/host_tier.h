#pragma once

// Host tier of the KV prefix cache.
//
// When BlockManager evicts a cached GPU block, the block's content can be
// copied to a slot in pinned host RAM. A later prefix hit on that content
// copies it back into a GPU block instead of recomputing it. This header holds
// the bookkeeping only: which content hash sits in which host slot, and the
// copy lists of one step. The copies themselves run in Python
// (python/tnd/kv_host_tier.py, part B3).

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"

namespace tnd {

// The copies one scheduler step asks the runner to make. Every list is a pair
// of equal-length int32 arrays. Block ids and GPU plane ids index the GPU
// pools; slots and plane slots index the host pools. Blocks and planes have
// separate index spaces on both sides.
//
// Order the runner must keep (composition rules 1 and 2):
//   1. Every spill reads its GPU block (plane) before any KV write of the step
//      and before any restore of the step writes a GPU block (plane): a block
//      can be the source of a spill and the target of a restore in one step.
//   2. A restore whose slot is also in this step's spill list reads what that
//      spill wrote (the staging copy, or the host slot once the copy lands).
//   3. Every restore lands before the step's forward reads KV.
//   4. Step k's copies finish (or are stream-ordered) before step k+1's.
// Within one list a slot appears at most once, and a block appears at most once.
//
// Rotation lists (BlockManager::host_spill_conversation). A rotated-out
// conversation's cached blocks are copied to the host while they stay cached
// on the GPU, so the runner need not copy them in this step: it queues them
// and copies between steps (KVHostTier.spill_conversation). Two rules bind it:
//   5. A block in rotate_flush gets a new owner in this step. If its copy is
//      still queued or in flight, it completes before the step's KV writes.
//   6. A restore whose slot has a queued copy runs after that copy.
struct HostTierCopies {
    std::vector<int32_t> spill_blocks;         // GPU block to copy out
    std::vector<int32_t> spill_slots;          // host slot it goes to
    std::vector<int32_t> restore_slots;        // host slot to copy in
    std::vector<int32_t> restore_blocks;       // GPU block it goes to
    std::vector<int32_t> spill_planes;         // GPU window plane to copy out
    std::vector<int32_t> spill_plane_slots;    // host plane slot it goes to
    std::vector<int32_t> restore_plane_slots;  // host plane slot to copy in
    std::vector<int32_t> restore_planes;       // GPU window plane it goes to
    std::vector<int32_t> rotate_blocks;        // GPU blocks of rotated-out conversations, to copy out
    std::vector<int32_t> rotate_slots;         // host slot each goes to
    std::vector<int32_t> rotate_lens;          // blocks per conversation, in list order
    std::vector<int32_t> rotate_flush;         // rotated blocks that lose their content in this step

    void clear() {
        spill_blocks.clear();
        spill_slots.clear();
        restore_slots.clear();
        restore_blocks.clear();
        spill_planes.clear();
        spill_plane_slots.clear();
        restore_plane_slots.clear();
        restore_planes.clear();
        rotate_blocks.clear();
        rotate_slots.clear();
        rotate_lens.clear();
        rotate_flush.clear();
    }
    bool empty() const {
        return spill_blocks.empty() && restore_slots.empty() && spill_planes.empty() &&
               restore_plane_slots.empty() && rotate_blocks.empty() && rotate_flush.empty();
    }
    void swap(HostTierCopies& o) {
        spill_blocks.swap(o.spill_blocks);
        spill_slots.swap(o.spill_slots);
        restore_slots.swap(o.restore_slots);
        restore_blocks.swap(o.restore_blocks);
        spill_planes.swap(o.spill_planes);
        spill_plane_slots.swap(o.spill_plane_slots);
        restore_plane_slots.swap(o.restore_plane_slots);
        restore_planes.swap(o.restore_planes);
        rotate_blocks.swap(o.rotate_blocks);
        rotate_slots.swap(o.rotate_slots);
        rotate_lens.swap(o.rotate_lens);
        rotate_flush.swap(o.rotate_flush);
    }
};

// Counters of the host tier, cumulative since enable_host_tier().
struct HostTierStats {
    int32_t num_slots = 0;          // host block slots
    int32_t slots_used = 0;         // slots holding a content hash now
    int32_t num_plane_slots = 0;    // host plane slots
    int32_t plane_slots_used = 0;
    uint64_t spilled = 0;           // block copies GPU -> host listed
    uint64_t spill_present = 0;     // evicted blocks whose content was already on the host: no copy
    uint64_t dropped_no_slot = 0;   // evicted blocks lost: every host slot was pinned this step
    uint64_t dropped_bound = 0;     // evicted blocks lost: past max_spill_per_step this step
    uint64_t dropped_gate = 0;      // evicted blocks not spilled: the spill gate was closed
    uint64_t plane_dropped_gate = 0;  // the same for their window planes
    uint64_t rotate_gated = 0;      // host_spill_conversation calls skipped: the gate was closed
    uint64_t host_hits = 0;         // blocks a prefix hit found on the host (restored + refused)
    uint64_t restored = 0;          // block copies host -> GPU listed
    uint64_t refused_no_gpu = 0;    // host hits not restored: the GPU pool could not give the blocks
    uint64_t host_evictions = 0;    // host slots taken from an older content (LRU)
    uint64_t restores_cancelled = 0;  // listed restores (blocks or planes) removed: the target got a new owner first
    uint64_t plane_spilled = 0;
    uint64_t plane_live_kept = 0;   // planes the LRU took from a running request's reply blocks:
                                    // not spilled, no hit can end there while it runs
                                    // (BlockManager::plane_live_reply_)
    uint64_t plane_spill_present = 0;
    uint64_t plane_dropped = 0;     // no plane slot, or past the plane bound (both)
    uint64_t plane_dropped_bound = 0;  // of plane_dropped: past max_plane_spill_per_step
    uint64_t plane_restored = 0;
    uint64_t plane_restore_failed = 0;  // the hit's end block got no GPU plane (pool sized so this stays 0)
    uint64_t plane_host_evictions = 0;
    uint64_t rotated = 0;           // block copies listed for rotated-out conversations
    uint64_t rotated_conversations = 0;  // host_spill_conversation calls that listed a copy
    uint64_t rotate_skipped_planes = 0;  // host_spill_conversation calls skipped: window planes on
    uint64_t rotate_present = 0;    // rotated blocks whose content was already on the host: no copy
    uint64_t rotate_no_slot = 0;    // rotated blocks not copied: every host slot was pinned
    uint64_t rotate_flushed = 0;    // rotated blocks that got a new owner (rotate_flush entries)
    int32_t max_spills_step = 0;    // most block spills one step listed
    int32_t max_restores_step = 0;  // most block restores one step listed
    int32_t max_plane_spills_step = 0;
    int32_t max_plane_restores_step = 0;
};

// A pool of host slots keyed by a 128-bit content hash. Each operation is O(1)
// (one hash-map probe plus list links); nothing scans the pool.
//
// A slot is in one of three states:
//   free    — holds nothing: never used yet (at or above the high-water
//             mark), or used and given back (on the free stack).
//   cached  — holds a content hash; in the LRU list (head = least recent).
//   pinned  — named by a copy list not yet handed to the runner. It is out of
//             the LRU, so no eviction can take it, and it goes back (to the
//             LRU tail, or to the free stack if its hash was dropped) only in
//             unpin_all(), when the lists are handed over.
//
// Low slots first: acquire() takes a
// given-back slot before a never-used one, and never-used slots go in
// ascending order. So every slot ever named is below high_water(), and
// high_water() grows only when no given-back slot exists. The runner pins host
// memory lazily up to the high-water mark (python/tnd/kv_host_tier.py,
// LazyPinnedHost); this order keeps the pinned bytes at the slots in use.
class HostSlotPool {
public:
    HostSlotPool() { reset(0); }

    void reset(int32_t num_slots) {
        n_ = num_slots < 0 ? 0 : num_slots;
        map_.clear();
        map_.reserve(static_cast<size_t>(n_));
        lo_.assign(static_cast<size_t>(n_), 0);
        hi_.assign(static_cast<size_t>(n_), 0);
        mapped_.assign(static_cast<size_t>(n_), 0);
        pinned_.assign(static_cast<size_t>(n_), 0);
        prev_.assign(static_cast<size_t>(n_) + 1, n_);
        next_.assign(static_cast<size_t>(n_) + 1, n_);
        free_.clear();
        fresh_ = 0;
        pin_list_.clear();
        used_ = 0;
    }

    int32_t size() const { return n_; }
    int32_t used() const { return used_; }
    // Slots [0, high_water()) have been named at least once; no slot at or
    // above it ever has.
    int32_t high_water() const { return fresh_; }

    // The slot holding (lo, hi), or -1.
    int32_t find(uint64_t lo, uint64_t hi) const {
        auto it = map_.find(Key{lo, hi});
        return it == map_.end() ? -1 : it->second;
    }

    // A slot for new content (lo, hi), which must not be in the pool: a free
    // slot, else the least recently used cached slot (its old hash leaves the
    // map; *evicted is set). The slot comes back pinned. -1 when every slot is
    // pinned (or the pool is empty).
    int32_t acquire(uint64_t lo, uint64_t hi, bool* evicted) {
        int32_t s;
        *evicted = false;
        if (!free_.empty()) {
            s = free_.back();
            free_.pop_back();
        } else if (fresh_ < n_) {
            s = fresh_++;
        } else {
            s = next_[n_];
            if (s == n_) return -1;
            lru_unlink(s);
            map_.erase(Key{lo_[s], hi_[s]});
            mapped_[s] = 0;
            --used_;
            *evicted = true;
        }
        lo_[s] = lo;
        hi_[s] = hi;
        mapped_[s] = 1;
        ++used_;
        map_[Key{lo, hi}] = s;
        pinned_[s] = 1;
        pin_list_.push_back(s);
        return s;
    }

    // Pin a cached slot (a restore reads it this step). No-op if pinned.
    void pin(int32_t s) {
        if (pinned_[s]) return;
        lru_unlink(s);
        pinned_[s] = 1;
        pin_list_.push_back(s);
    }

    // Move a cached slot to the LRU tail (most recent). No-op if pinned.
    void touch(int32_t s) {
        if (pinned_[s]) return;
        lru_unlink(s);
        lru_push_back(s);
    }

    // Every pinned slot back: to the LRU tail in pin order if it still holds a
    // hash, else to the free stack.
    void unpin_all() {
        for (int32_t s : pin_list_) {
            pinned_[s] = 0;
            if (mapped_[s]) {
                lru_push_back(s);
            } else {
                free_.push_back(s);
            }
        }
        pin_list_.clear();
    }

    // Drop every hash. Pinned slots stay pinned (a listed copy still names
    // them) and become free at unpin_all().
    void clear_map() {
        map_.clear();
        for (int32_t s = 0; s < n_; ++s) {
            if (!mapped_[s]) continue;
            mapped_[s] = 0;
            if (!pinned_[s]) {
                lru_unlink(s);
                free_.push_back(s);
            }
        }
        used_ = 0;
    }

    // Test hooks: state of one slot.
    bool is_pinned(int32_t s) const { return pinned_[s] != 0; }
    bool is_mapped(int32_t s) const { return mapped_[s] != 0; }
    uint64_t slot_lo(int32_t s) const { return lo_[s]; }
    uint64_t slot_hi(int32_t s) const { return hi_[s]; }
    int32_t num_free() const { return static_cast<int32_t>(free_.size()) + (n_ - fresh_); }

    // Test check, O(slots): every slot is in exactly one of the free stack,
    // the LRU list and the pin list; a free slot holds no hash; the map and
    // the slots agree. Returns the first violation, or "" if none.
    std::string debug_check() const {
        std::vector<int32_t> seen(static_cast<size_t>(n_), 0);
        for (int32_t s : free_) {
            if (s >= fresh_) return "slot " + std::to_string(s) + " is on the free stack above the high-water mark";
            if (mapped_[s]) return "slot " + std::to_string(s) + " is free and mapped";
            if (pinned_[s]) return "slot " + std::to_string(s) + " is free and pinned";
            ++seen[s];
        }
        int32_t guard = 0;
        for (int32_t s = next_[n_]; s != n_; s = next_[s]) {
            if (++guard > n_) return "LRU list has a cycle";
            if (!mapped_[s]) return "slot " + std::to_string(s) + " is in the LRU without a hash";
            if (pinned_[s]) return "slot " + std::to_string(s) + " is in the LRU and pinned";
            ++seen[s];
        }
        for (int32_t s : pin_list_) {
            if (!pinned_[s]) return "slot " + std::to_string(s) + " on the pin list is not pinned";
            ++seen[s];
        }
        int32_t mapped = 0;
        for (int32_t s = fresh_; s < n_; ++s) {
            if (mapped_[s] || pinned_[s]) return "slot " + std::to_string(s) + " above the high-water mark is in use";
            ++seen[s];
        }
        for (int32_t s = 0; s < n_; ++s) {
            if (seen[s] != 1)
                return "slot " + std::to_string(s) + " is in " + std::to_string(seen[s]) + " lists";
            if (!mapped_[s]) continue;
            ++mapped;
            if (find(lo_[s], hi_[s]) != s) return "slot " + std::to_string(s) + " is not in the map";
        }
        if (mapped != used_ || static_cast<int32_t>(map_.size()) != used_)
            return "used count " + std::to_string(used_) + " != mapped " + std::to_string(mapped);
        return "";
    }

private:
    struct Key {
        uint64_t lo, hi;
        bool operator==(const Key& o) const { return lo == o.lo && hi == o.hi; }
        template <typename H>
        friend H AbslHashValue(H h, const Key& k) {
            return H::combine(std::move(h), k.lo, k.hi);
        }
    };

    void lru_unlink(int32_t s) {
        const int32_t p = prev_[s], q = next_[s];
        if (p == n_ && q == n_ && next_[n_] != s) return;  // not linked
        next_[p] = q;
        prev_[q] = p;
        prev_[s] = next_[s] = n_;
    }
    void lru_push_back(int32_t s) {
        const int32_t last = prev_[n_];
        next_[last] = s;
        prev_[s] = last;
        next_[s] = n_;
        prev_[n_] = s;
    }

    int32_t n_ = 0;
    int32_t used_ = 0;
    absl::flat_hash_map<Key, int32_t> map_;
    std::vector<uint64_t> lo_, hi_;
    std::vector<uint8_t> mapped_, pinned_;
    std::vector<int32_t> prev_, next_;  // LRU over slots; index n_ is the sentinel
    std::vector<int32_t> free_;     // given-back slots, all below fresh_
    int32_t fresh_ = 0;             // the high-water mark: slots >= fresh_ never named
    std::vector<int32_t> pin_list_;
};

}  // namespace tnd
