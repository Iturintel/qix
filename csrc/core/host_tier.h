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
//   7. State-checkpoint planes (BlockManager::enable_state_checkpoints): the
//      step's plane saves (slot -> plane, ScheduleResult::save_plane) run after
//      every spill and restore of this list. A save that took a plane from an
//      older block lists that block's spill in this same list (schedule() calls
//      hand_restore_planes_ before the hand-over), so the spill reads the old
//      bytes and the save then overwrites them.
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

// One waiting request's detached host-tier restore job.
// The scheduler reserves destination GPU blocks and window planes, async-pins
// the source host slots, parks the request in RESTORING, and emits this job
// out of the step batch. A background worker runs the H2D copies on a detached
// stream and reports completion via SchedulerCore::complete_restores().
struct PendingRestoreJob {
    uint64_t req_id = 0;
    std::vector<int32_t> restore_slots;        // host block slots to read
    std::vector<int32_t> restore_blocks;       // reserved GPU block ids to write
    std::vector<int32_t> restore_plane_slots;  // host plane slots to read
    std::vector<int32_t> restore_planes;       // reserved GPU plane ids to write
    // Target GPU block id for each entry in restore_planes (kept unlinked from
    // plane_of_[b] until commit_async_restore so concurrent requests never read
    // an uninitialized plane while DMA is in flight).
    std::vector<int32_t> restore_plane_blocks;
    // Prerequisite spills emitted in a step that scheduled 0 forward rows:
    // flushed before the restore worker writes reused GPU blocks/planes.
    std::vector<int32_t> prereq_spill_blocks;
    std::vector<int32_t> prereq_spill_slots;
    std::vector<int32_t> prereq_spill_planes;
    std::vector<int32_t> prereq_spill_plane_slots;
    std::vector<int32_t> prereq_rotate_blocks;
    std::vector<int32_t> prereq_rotate_slots;
    std::vector<int32_t> prereq_rotate_lens;
    std::vector<int32_t> prereq_rotate_flush;

    bool empty() const {
        return restore_slots.empty() && restore_plane_slots.empty();
    }
    bool has_prereq_spills() const {
        return !prereq_spill_blocks.empty() || !prereq_spill_planes.empty() ||
               !prereq_rotate_blocks.empty() || !prereq_rotate_flush.empty();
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
    // Planes the LRU took in the same schedule() that attached them, before
    // take_host_copies handed the lists over. A state-checkpoint plane is
    // attached by checkpoint_block, but the runner writes its bytes only when
    // the step runs, so a copy of it would carry the previous tenant's state
    // under the new block's hash. Not copied (BlockManager::plane_save_pending_).
    uint64_t plane_unsaved_skipped = 0;
    // Interior planes that left their block (plane classes). A returning turn
    // does not end its hit there, but a NEW conversation's hit on a shared
    // prefix can, so an interior plane is copied into a free or reuse-first
    // slot (copied), never into a slot of the live list: with neither left it
    // is not copied (skipped) (BlockManager::host_spill_plane).
    uint64_t plane_interior_copied = 0;
    uint64_t plane_interior_skipped = 0;
    // Host plane slots moved to the reuse-first list: their end group was
    // retired by a later turn's admission, so their slot is reused before any
    // live one (BlockManager::retire_end_groups, HostSlotPool::demote).
    uint64_t plane_slots_retired = 0;
    uint64_t plane_dropped = 0;     // no plane slot, past the plane bound, or the gate closed (all three)
    uint64_t plane_dropped_bound = 0;  // of plane_dropped: past max_plane_spill_per_step
    uint64_t plane_restored = 0;
    // The hit's end block got no GPU plane (pool sized so this stays 0), or a
    // state-checkpoint hit's last block had a plane on neither side
    // (BlockManager::prepare_async_restore refuses it before any change).
    uint64_t plane_restore_failed = 0;
    uint64_t plane_host_dropped_bad = 0;  // host checkpoint copies dropped after a restore failed its token check
    uint64_t plane_host_evictions = 0;      // host plane slots taken from an older content
    uint64_t plane_host_evictions_reuse_first = 0;  // of those, slots taken from the reuse-first list
    uint64_t rotated = 0;          // block copies listed for rotated-out conversations
    uint64_t rotated_conversations = 0;  // host_spill_conversation calls that listed a copy
    uint64_t rotate_skipped_planes = 0;  // host_spill_conversation calls skipped: window planes on
    uint64_t rotate_planes = 0;     // checkpoint planes listed for a copy by a rotation (state checkpoints)
    uint64_t rotate_present = 0;    // rotated blocks whose content was already on the host: no copy
    uint64_t rotate_no_slot = 0;    // rotated blocks not copied: every host slot was pinned
    uint64_t rotate_flushed = 0;    // rotated blocks that got a new owner (rotate_flush entries)
    int32_t max_spills_step = 0;    // most block spills one step listed
    int32_t max_restores_step = 0;  // most block restores one step listed
    int32_t max_plane_spills_step = 0;
    int32_t max_plane_restores_step = 0;
    uint64_t restore_ahead_jobs = 0;       // async restore jobs emitted
    uint64_t restore_ahead_blocks = 0;     // block restores emitted via restore-ahead
    uint64_t restore_ahead_planes = 0;     // plane restores emitted via restore-ahead
    uint64_t restore_ahead_completed = 0;  // live jobs promoted via complete_restores
    uint64_t restore_ahead_aborted = 0;    // aborted restoring jobs freed on completion
    uint64_t restore_ahead_cap_waits = 0;  // waiting heads held back by restoring caps
};

// A pool of host slots keyed by a 128-bit content hash. Each operation is O(1)
// (one hash-map probe plus list links); nothing scans the pool.
//
// A slot is in one of three states:
//   free    — holds nothing: never used yet (at or above the high-water
//             mark), or used and given back (on the free stack).
//   cached  — holds a content hash; in one of two LRU lists (head = least
//             recent): the main (live) list, or the reuse-first list of slots
//             whose content a hit is less likely to want (demote(), or
//             acquire_reuse_first()).
//   pinned  — named by a copy list not yet handed to the runner. It is out of
//             the LRU, so no eviction can take it, and it goes back (to the
//             tail of its list, or to the free stack if its hash was dropped)
//             only in unpin_all(), when the lists are handed over.
//
// Reuse order: a free slot, else the oldest reuse-first slot, else the oldest
// slot of the main list. Only the plane pool uses the reuse-first list (a
// retired end group's planes, BlockManager::retire_end_groups; interior plane
// copies, BlockManager::host_spill_plane); the block pool never does, so its
// reuse-first list stays empty and its order is plain LRU. touch() and
// acquire() put a slot on the main list.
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
        async_pin_cnt_.assign(static_cast<size_t>(n_), 0);
        cold_.assign(static_cast<size_t>(n_), 0);
        // Index n_ heads the main list, n_ + 1 the reuse-first list; -1 = not linked.
        prev_.assign(static_cast<size_t>(n_) + 2, -1);
        next_.assign(static_cast<size_t>(n_) + 2, -1);
        for (int32_t h : {n_, n_ + 1}) prev_[h] = next_[h] = h;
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
    // slot, else the least recently used reuse-first slot, else the least
    // recently used cached slot (its old hash leaves the map; *evicted is set,
    // and *was_reuse_first when it came from the reuse-first list). The slot
    // comes back pinned, on the main list once unpinned. -1 when every slot is
    // pinned (or the pool is empty).
    int32_t acquire(uint64_t lo, uint64_t hi, bool* evicted, bool* was_reuse_first = nullptr) {
        return take(lo, hi, /*live_ok=*/true, evicted, was_reuse_first);
    }

    // The same, but never from the main list: a free slot, else the least
    // recently used reuse-first slot; -1 when neither exists. The slot comes
    // back pinned and goes to the reuse-first list once unpinned, so it is
    // reused before any slot of the main list.
    int32_t acquire_reuse_first(uint64_t lo, uint64_t hi, bool* evicted) {
        return take(lo, hi, /*live_ok=*/false, evicted, nullptr);
    }

    // Pin a cached slot (a restore reads it this step). No-op if pinned.
    void pin(int32_t s) {
        if (pinned_[s]) return;
        if (async_pin_cnt_[s] == 0) lru_unlink(s);
        pinned_[s] = 1;
        pin_list_.push_back(s);
    }

    // Ref-counted pin across steps while a detached async restore reads slot s.
    void pin_async(int32_t s) {
        if (!pinned_[s] && async_pin_cnt_[s] == 0) lru_unlink(s);
        ++async_pin_cnt_[s];
    }

    // Release one async restore reference on slot s. Returns to the tail of its
    // LRU list (or the free stack if unmapped) when both async and per-step
    // pins reach zero.
    void unpin_async(int32_t s) {
        if (s < 0 || s >= n_ || async_pin_cnt_[s] <= 0) return;
        --async_pin_cnt_[s];
        if (async_pin_cnt_[s] == 0 && !pinned_[s]) {
            if (mapped_[s]) {
                lru_push_back(s);
            } else {
                cold_[s] = 0;
                free_.push_back(s);
            }
        }
    }

    // Move a cached slot to the main list's tail (most recent); a reuse-first
    // slot becomes an ordinary one again. A pinned slot (per step or by an
    // async restore) only loses the mark; it goes to the main list once unpinned.
    void touch(int32_t s) {
        cold_[s] = 0;
        if (pinned_[s] || async_pin_cnt_[s] > 0) return;
        lru_unlink(s);
        lru_push_back(s);
    }

    // Move a cached slot to the reuse-first list's tail, so acquire() reuses
    // it before any slot of the main list. A pinned slot (per step or by an
    // async restore) keeps the mark and goes to that list once unpinned. No-op
    // on a slot that holds no hash.
    void demote(int32_t s) {
        if (!mapped_[s] || cold_[s]) return;
        cold_[s] = 1;
        if (pinned_[s] || async_pin_cnt_[s] > 0) return;
        lru_unlink(s);
        lru_push_back(s);
    }

    // Every per-step pinned slot back: to the tail of its list in pin order if
    // it still holds a hash (and no async restore still pins it), else to the
    // free stack.
    void unpin_all() {
        for (int32_t s : pin_list_) {
            pinned_[s] = 0;
            if (async_pin_cnt_[s] > 0) continue;
            if (mapped_[s]) {
                lru_push_back(s);
            } else {
                cold_[s] = 0;
                free_.push_back(s);
            }
        }
        pin_list_.clear();
    }

    // Drop one hash: the next find() misses. A pinned slot keeps its pin (a
    // listed copy or an in-flight async restore still names it) and becomes
    // free once unpinned, as in clear_map(). Returns the slot, -1 when the hash
    // is not in the pool.
    int32_t erase(uint64_t lo, uint64_t hi) {
        auto it = map_.find(Key{lo, hi});
        if (it == map_.end()) return -1;
        const int32_t s = it->second;
        map_.erase(it);
        mapped_[s] = 0;
        --used_;
        if (!pinned_[s] && async_pin_cnt_[s] == 0) {
            cold_[s] = 0;
            lru_unlink(s);
            free_.push_back(s);
        }
        return s;
    }

    // Drop every hash. Pinned slots stay pinned (a listed copy or in-flight
    // async restore still names them) and become free once unpinned.
    void clear_map() {
        map_.clear();
        for (int32_t s = 0; s < n_; ++s) {
            if (!mapped_[s]) continue;
            mapped_[s] = 0;
            if (!pinned_[s] && async_pin_cnt_[s] == 0) {
                cold_[s] = 0;
                lru_unlink(s);
                free_.push_back(s);
            }
        }
        used_ = 0;
    }

    // Test hooks: state of one slot.
    bool is_pinned(int32_t s) const { return pinned_[s] != 0 || async_pin_cnt_[s] > 0; }
    int32_t async_pin_count(int32_t s) const { return async_pin_cnt_[s]; }
    bool is_mapped(int32_t s) const { return mapped_[s] != 0; }
    bool is_reuse_first(int32_t s) const { return cold_[s] != 0; }
    uint64_t slot_lo(int32_t s) const { return lo_[s]; }
    uint64_t slot_hi(int32_t s) const { return hi_[s]; }
    int32_t num_free() const { return static_cast<int32_t>(free_.size()) + (n_ - fresh_); }

    // Test check, O(slots): every slot is in exactly one of the free stack,
    // the LRU lists and the pinned set; a free slot holds no hash; the map and
    // the slots agree. Returns the first violation, or "" if none.
    std::string debug_check() const {
        std::vector<int32_t> seen(static_cast<size_t>(n_), 0);
        for (int32_t s : free_) {
            if (s >= fresh_) return "slot " + std::to_string(s) + " is on the free stack above the high-water mark";
            if (mapped_[s]) return "slot " + std::to_string(s) + " is free and mapped";
            if (pinned_[s] || async_pin_cnt_[s] > 0) return "slot " + std::to_string(s) + " is free and pinned";
            if (cold_[s]) return "slot " + std::to_string(s) + " is free and reuse-first";
            ++seen[s];
        }
        for (int32_t h : {n_, n_ + 1}) {
            int32_t guard = 0;
            for (int32_t s = next_[h]; s != h; s = next_[s]) {
                if (s < 0 || s >= n_) return "LRU list holds a bad link";
                if (++guard > n_) return "LRU list has a cycle";
                if (!mapped_[s]) return "slot " + std::to_string(s) + " is in the LRU without a hash";
                if (pinned_[s] || async_pin_cnt_[s] > 0) return "slot " + std::to_string(s) + " is in the LRU and pinned";
                if ((cold_[s] != 0) != (h == n_ + 1))
                    return "slot " + std::to_string(s) + " is on the wrong LRU list";
                if (prev_[next_[s]] != s) return "LRU list links disagree at slot " + std::to_string(s);
                ++seen[s];
            }
        }
        for (int32_t s : pin_list_) {
            if (!pinned_[s]) return "slot " + std::to_string(s) + " on the pin list is not pinned";
            ++seen[s];
        }
        for (int32_t s = 0; s < fresh_; ++s) {
            if (async_pin_cnt_[s] > 0 && !pinned_[s]) ++seen[s];
        }
        int32_t mapped = 0;
        for (int32_t s = fresh_; s < n_; ++s) {
            if (mapped_[s] || pinned_[s] || async_pin_cnt_[s] > 0)
                return "slot " + std::to_string(s) + " above the high-water mark is in use";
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

    // acquire() and acquire_reuse_first(): `live_ok` lets the main list give
    // a slot; without it the slot is marked reuse-first.
    int32_t take(uint64_t lo, uint64_t hi, bool live_ok, bool* evicted, bool* was_reuse_first) {
        int32_t s;
        *evicted = false;
        if (was_reuse_first != nullptr) *was_reuse_first = false;
        if (!free_.empty()) {
            s = free_.back();
            free_.pop_back();
        } else if (fresh_ < n_) {
            s = fresh_++;
        } else {
            s = next_[n_ + 1];
            if (s == n_ + 1) {
                if (!live_ok) return -1;
                s = next_[n_];
            }
            if (s == n_) return -1;
            if (was_reuse_first != nullptr) *was_reuse_first = cold_[s] != 0;
            lru_unlink(s);
            map_.erase(Key{lo_[s], hi_[s]});
            mapped_[s] = 0;
            --used_;
            *evicted = true;
        }
        cold_[s] = live_ok ? 0 : 1;
        lo_[s] = lo;
        hi_[s] = hi;
        mapped_[s] = 1;
        ++used_;
        map_[Key{lo, hi}] = s;
        pinned_[s] = 1;
        pin_list_.push_back(s);
        return s;
    }

    void lru_unlink(int32_t s) {
        const int32_t p = prev_[s], q = next_[s];
        if (p < 0) return;  // not linked
        next_[p] = q;
        prev_[q] = p;
        prev_[s] = next_[s] = -1;
    }
    // To the tail of the slot's list: the reuse-first list if it is marked so.
    void lru_push_back(int32_t s) {
        const int32_t h = cold_[s] ? n_ + 1 : n_;
        const int32_t last = prev_[h];
        next_[last] = s;
        prev_[s] = last;
        next_[s] = h;
        prev_[h] = s;
    }

    int32_t n_ = 0;
    int32_t used_ = 0;
    absl::flat_hash_map<Key, int32_t> map_;
    std::vector<uint64_t> lo_, hi_;
    std::vector<uint8_t> mapped_, pinned_;
    std::vector<int32_t> async_pin_cnt_;
    std::vector<uint8_t> cold_;         // 1 = on the reuse-first list: reused before the main list
    // Two LRU lists over slots: index n_ heads the main list, n_ + 1 the
    // reuse-first one; -1 = not linked.
    std::vector<int32_t> prev_, next_;
    std::vector<int32_t> free_;     // given-back slots, all below fresh_
    int32_t fresh_ = 0;             // the high-water mark: slots >= fresh_ never named
    std::vector<int32_t> pin_list_;
};

}  // namespace tnd
