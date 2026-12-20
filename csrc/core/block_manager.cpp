#include "csrc/core/block_manager.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace tnd {

BlockManager::BlockManager(int32_t num_blocks, int32_t block_size, int32_t max_num_seqs, bool enable_caching,
                           int32_t sliding_window)
    : arena_(num_blocks),
      // Intrusive LRU free list threaded through the arena; sentinels are the
      // arena's last two nodes (BlockArena reserves +2 for exactly this).
      free_list_(arena_, arena_.sentinel_head_idx(), arena_.sentinel_tail_idx()),
      block_size_(block_size),
      enable_caching_(enable_caching),
      sliding_window_(sliding_window),
      max_blocks_per_window_(sliding_window > 0
          ? (sliding_window + block_size - 1) / block_size : 0) {
    // Side array for hash_hi (indexed by block_id)
    block_hash_hi_.resize(num_blocks, 0);
    req_entries_.resize(max_num_seqs);

    // All blocks start free
    alloc_scratch_.resize(num_blocks);
    for (int32_t i = 0; i < num_blocks; ++i) {
        alloc_scratch_[i] = i;
    }
    free_list_.append_n(alloc_scratch_.data(), num_blocks);
    alloc_scratch_.resize(std::max(num_blocks, 1024));
    resize_lrfu_arrays(num_blocks);
    resize_tree_arrays(num_blocks);
}

void BlockManager::resize_lrfu_arrays(int32_t num_blocks) {
    crf_log2_.resize(static_cast<size_t>(num_blocks), 0.0);
    depth_.resize(static_cast<size_t>(num_blocks), 0);
    cached_pool_.resize(num_blocks);
}

void BlockManager::resize_tree_arrays(int32_t num_blocks) {
    const size_t n = static_cast<size_t>(num_blocks);
    parent_.resize(n, -1);
    parent_gen_.resize(n, 0u);
    gen_.resize(n, 0u);
    nchild_.resize(n, 0);
}

bool BlockManager::grow(int32_t new_num_blocks) {
    if (new_num_blocks <= arena_.size()) return false;
    free_list_.grow(new_num_blocks);
    // Side arrays indexed by block id. plane_of_ is sized only once window
    // planes are enabled (enable_window_planes); empty means off.
    block_hash_hi_.resize(new_num_blocks, 0);
    if (!plane_of_.empty()) plane_of_.resize(new_num_blocks, -1);
    resize_lrfu_arrays(new_num_blocks);
    resize_tree_arrays(new_num_blocks);
    if (host_on_) {
        restore_pending_.resize(static_cast<size_t>(new_num_blocks), 0);
        rotate_listed_.resize(static_cast<size_t>(new_num_blocks), 0);
    }
    // KV tracking: an added block never held content (BlockSec's default).
    if (kv_sec_on_) block_sec_.resize(static_cast<size_t>(new_num_blocks));
    return true;
}

// ---- Free pool + LRFU ----

void BlockManager::pool_release(int32_t block_id) {
    if (policy_ == EvictionPolicy::LRFU && enable_caching_ &&
        arena_[block_id].content_hash != 0) {
        cached_pool_.push(block_id, block_eviction_key(block_id), depth_[block_id]);
        // Plane trim: a freed block with no plane and no cached block below
        // it is dead weight; a freed chain end puts its plane in its class.
        settle(block_id);
    } else {
        free_list_.append_n(&block_id, 1);
    }
}

void BlockManager::pool_take(int32_t block_id) {
    if (cached_pool_.contains(block_id)) {
        cached_pool_.remove(block_id);
    } else {
        free_list_.remove(block_id);
    }
}

int32_t BlockManager::pool_pop_n(int32_t n, int32_t* out_ids) {
    // Uncached blocks first, in the list's own order (all of them under LRU).
    int32_t got = free_list_.popleft_n(n, out_ids);
    const bool trim = trim_active();
    while (got < n) {
        const int32_t b = cached_pool_.pop_min();
        if (b < 0) break;
        out_ids[got++] = b;
        if (!trim) continue;
        // Plane trim: b (a chain's deepest block, with its plane) leaves the
        // cache now. The blocks back to the previous plane of its chain are
        // then dead weight: settle() moves them to the free list, and the
        // next blocks come from there, before any other scored block. The
        // caller's maybe_evict_hash / drop_plane on b are then no-ops. The
        // hash goes first so a host-tier spill still sees b's plane; the two
        // calls touch disjoint state, so the order changes nothing else.
        const uint64_t dead_before = dead_trimmed_;
        maybe_evict_hash(b);
        drop_plane(b);
        ++trim_cuts_;
        trim_cut_blocks_ += 1 + (dead_trimmed_ - dead_before);
        got += free_list_.popleft_n(n - got, out_ids + got);
    }
    return got;
}

namespace {
// One unit handed to a request of namespace `ns`. A never-written unit only loses its
// mark. Any other unit gets one entry per step: popped again before the list is taken
// (preempted and re-placed, or a cancelled restore), the entry keeps the namespace of the
// bytes the unit still holds and takes the namespace the unit is for last.
template <class Sec>
inline void sec_note_unit(Sec& s, int32_t id, uint64_t ns, std::vector<int32_t>& ids,
                          std::vector<uint64_t>& old_ns, std::vector<uint64_t>& new_ns) {
    if (s.flags & Sec::kNeverWritten) {
        s.flags &= ~Sec::kNeverWritten;
    } else if (s.pos >= 0) {
        new_ns[static_cast<size_t>(s.pos)] = ns;
    } else {
        s.pos = static_cast<int32_t>(ids.size());
        ids.push_back(id);
        old_ns.push_back(s.ns);
        new_ns.push_back(ns);
    }
    s.ns = ns;
}
}  // namespace

void BlockManager::sec_note_pop(const int32_t* ids, int32_t n, int32_t slot) {
    const uint64_t ns = slot_namespace_(slot);
    for (int32_t i = 0; i < n; ++i)
        sec_note_unit(block_sec_[ids[i]], ids[i], ns, reassign_.ids, reassign_.old_ns,
                      reassign_.new_ns);
}

void BlockManager::sec_note_plane(int32_t plane, int32_t slot) {
    sec_note_unit(plane_sec_[plane], plane, slot_namespace_(slot), reassign_.plane_ids,
                  reassign_.plane_old_ns, reassign_.plane_new_ns);
}

void BlockManager::sec_note_ring(int32_t ring, int32_t slot) {
    sec_note_unit(ring_sec_[ring], ring, slot_namespace_(slot), reassign_.ring_ids,
                  reassign_.ring_old_ns, reassign_.ring_new_ns);
}

void BlockManager::enable_kv_sec() {
    if (kv_sec_on_) return;
    kv_sec_on_ = true;
    block_sec_.assign(block_hash_hi_.size(), BlockSec{});
    plane_sec_.assign(static_cast<size_t>(num_planes_), BlockSec{});
    // A unit that holds something now is not never-written: a block a request lists or
    // the prefix cache keeps, and a plane attached to a block. Its content has no known
    // tenant, so it is namespace 0.
    for (int32_t b = 0; b < arena_.size(); ++b)
        if (arena_[b].ref_cnt > 0 || arena_[b].content_hash != 0) block_sec_[b].flags = 0;
    for (int32_t p = 0; p < num_planes_; ++p)
        if (plane_block_[p] >= 0) plane_sec_[p].flags = 0;
    // A window ring a request holds now is written too; a free ring cannot be told from
    // one that was used and returned (the same limit as a block freed uncached).
    ring_sec_.assign(static_cast<size_t>(ring_max_seqs_), BlockSec{});
    for (const auto& e : req_entries_)
        if (e.ring >= 0) ring_sec_[e.ring].flags = 0;
    slot_ns_.assign(req_entries_.size(), 0u);
    refresh_step_lists_();
}

void BlockManager::set_slot_namespace(int32_t req_idx, uint64_t ns) {
    if (!kv_sec_on_ || req_idx < 0) return;
    // req_entries_ grows when the scheduler hands out a slot beyond max_num_seqs, so this
    // array grows with the writes rather than at a fixed size (a fixed size read past its end).
    if (req_idx >= static_cast<int32_t>(slot_ns_.size())) slot_ns_.resize(req_idx + 1, 0u);
    slot_ns_[req_idx] = ns;
}

void BlockManager::take_kv_reassign(KvReassign& out) {
    // Nothing is dropped here: the provider filters. The host only
    // says which entries have a host-tier restore still listed. A cancelled restore is
    // no longer pending, so its entry carries no flag.
    reassign_.flags.assign(reassign_.ids.size(), 0);
    for (size_t i = 0; i < reassign_.ids.size(); ++i) {
        const int32_t b = reassign_.ids[i];
        block_sec_[b].pos = -1;
        if (host_on_ && restore_pending_[b]) reassign_.flags[i] = KvReassign::kRestorePending;
    }
    reassign_.plane_flags.assign(reassign_.plane_ids.size(), 0);
    for (size_t i = 0; i < reassign_.plane_ids.size(); ++i) {
        const int32_t p = reassign_.plane_ids[i];
        plane_sec_[p].pos = -1;
        if (host_on_ && plane_restore_pending_[p])
            reassign_.plane_flags[i] = KvReassign::kRestorePending;
    }
    // A ring has no host-tier copy (free_request drops its KV), so it has no flag.
    for (const int32_t r : reassign_.ring_ids) ring_sec_[r].pos = -1;
    // Swap, so both sides keep their capacity and a steady step allocates nothing.
    out.clear();
    std::swap(out, reassign_);
}

uint64_t BlockManager::block_namespace(int32_t block_id) const {
    return (kv_sec_on_ && block_id >= 0 && block_id < static_cast<int32_t>(block_sec_.size()))
               ? block_sec_[block_id].ns : 0u;
}

uint64_t BlockManager::ring_namespace(int32_t ring) const {
    return (kv_sec_on_ && ring >= 0 && ring < static_cast<int32_t>(ring_sec_.size()))
               ? ring_sec_[ring].ns : 0u;
}

uint64_t BlockManager::plane_namespace(int32_t plane) const {
    return (kv_sec_on_ && plane >= 0 && plane < static_cast<int32_t>(plane_sec_.size()))
               ? plane_sec_[plane].ns : 0u;
}

bool BlockManager::block_never_written(int32_t block_id) const {
    return kv_sec_on_ && block_id >= 0 && block_id < static_cast<int32_t>(block_sec_.size()) &&
           (block_sec_[block_id].flags & BlockSec::kNeverWritten) != 0;
}

double BlockManager::block_eviction_key(int32_t block_id) const {
    double k = crf_log2_[block_id];
    const int32_t d = depth_[block_id];
    if (depth_term_ && d > 0) k += std::log2(1.0 + 1.0 / static_cast<double>(d));
    return k;
}

void BlockManager::lrfu_hit(int32_t block_id) {
    // crf += 2^(t/H), in the log domain: L = max(a,b) + log2(1 + 2^-|a-b|).
    // 2^(t/H) itself is never formed (it overflows a double after ~1,024
    // half-lives); L grows like t/H.
    const double a = crf_log2_[block_id];
    const double b = static_cast<double>(clock_) / half_life_;
    crf_log2_[block_id] = std::max(a, b) + std::log2(1.0 + std::exp2(-std::fabs(a - b)));
}

void BlockManager::set_eviction_half_life(double steps) {
    if (!(steps > 0.0) || !std::isfinite(steps))
        throw std::invalid_argument("eviction half-life must be a finite number of steps > 0");
    half_life_ = steps;
}

void BlockManager::set_eviction_depth(bool on) { depth_term_ = on; }

void BlockManager::set_eviction_plane_trim(bool on) {
    plane_trim_ = on;
    rebuild_trim_state();
}

void BlockManager::set_eviction_plane_protect(bool on) {
    plane_protect_ = on;
    rebuild_trim_state();
}

void BlockManager::set_chain_tree_stats(bool on) {
    const bool was_on = tree_on();
    tree_stats_ = on;
    tree_transition(was_on);
}

// ---- Chain tree and plane trim ----

void BlockManager::reset_tree() {
    // Links made while the tree was off (or before) were never cut: drop them
    // all. A block cached now has unknown children, so it never counts as a
    // chain end.
    const int32_t n = arena_.size();
    for (int32_t b = 0; b < n; ++b) {
        parent_[b] = -1;
        ++gen_[b];
        nchild_[b] = arena_[b].content_hash != 0 ? kUnknownChildren : 0;
    }
}

void BlockManager::tree_transition(bool was_on) {
    if (!was_on && tree_on()) reset_tree();
    rebuild_trim_state();
}

int32_t BlockManager::live_parent(int32_t block_id) const {
    const int32_t p = parent_[block_id];
    return (p >= 0 && parent_gen_[block_id] == gen_[p]) ? p : -1;
}

void BlockManager::tree_link(int32_t block_id, int32_t parent) {
    if (parent >= 0 && arena_[parent].content_hash != 0) {
        parent_[block_id] = parent;
        parent_gen_[block_id] = gen_[parent];
        ++nchild_[parent];
        // The parent is held by the request caching block_id, so its plane is
        // not a free chain end's; keep the classes exact all the same.
        if (protect_active()) reclassify_plane(parent);
    } else {
        parent_[block_id] = -1;
    }
}

int32_t BlockManager::tree_unlink(int32_t block_id) {
    if (!tree_on()) return -1;
    const int32_t p = live_parent(block_id);
    ++gen_[block_id];  // cuts the links of any child still cached
    nchild_[block_id] = 0;
    parent_[block_id] = -1;
    if (p < 0) return -1;
    --nchild_[p];
    return p;
}

void BlockManager::settle(int32_t block_id) {
    if (!trim_active()) return;
    // cached_pool_ holds exactly the free cached blocks under LRFU.
    for (int32_t b = block_id; b >= 0 && cached_pool_.contains(b);) {
        if (nchild_[b] > 0 || plane_of_[b] >= 0) {
            reclassify_plane(b);
            return;
        }
        // Dead weight (rule 1): no plane here and no cached block below, so
        // no hit can end at or pass through it. It joins the uncached free
        // blocks; its parent may now be dead weight too.
        cached_pool_.remove(b);
        const int32_t parent = drop_hash(b);
        free_list_.append_n(&b, 1);
        ++dead_trimmed_;
        b = parent;
    }
}

void BlockManager::reclassify_plane(int32_t block_id) {
    const int32_t p = plane_of(block_id);
    if (p < 0 || plane_holds_[p] > 0) return;  // no plane, or a request holds it
    const bool leaf = protect_active() && cached_pool_.contains(block_id) &&
                      nchild_[block_id] == 0;
    if (leaf == leaf_planes_.contains(p)) return;
    if (leaf) {
        lru_remove(p);
        leaf_planes_.push(p, block_eviction_key(block_id), depth_[block_id]);
    } else {
        leaf_planes_.remove(p);
        lru_push_back(p);
    }
}

void BlockManager::rebuild_trim_state() {
    if (num_planes_ == 0) return;
    // Every protected plane back to the cold LRU, lowest key first.
    // Plane-class end planes lose their class here too (a config-time call).
    for (int32_t p = leaf_planes_.pop_min(); p >= 0; p = leaf_planes_.pop_min()) {
        if (plane_is_end_[p]) {
            plane_is_end_[p] = 0;
            --num_end_planes_;
        }
        lru_push_back(p);
    }
    if (!trim_active()) return;
    // Drop all dead weight; every free chain end's plane goes to its class.
    const int32_t n = arena_.size();
    for (int32_t b = 0; b < n; ++b)
        if (cached_pool_.contains(b) && nchild_[b] == 0) settle(b);
}

int32_t BlockManager::dead_weight_blocks() const {
    if (!tree_on()) return 0;
    const int32_t n = arena_.size();
    std::vector<uint8_t> alive(static_cast<size_t>(n), 0);
    for (int32_t p = 0; p < num_planes_; ++p) {
        for (int32_t b = plane_block_[p]; b >= 0 && !alive[b] && arena_[b].content_hash != 0;
             b = live_parent(b))
            alive[b] = 1;
    }
    // A block with unknown children (cached before the tree started) is not
    // counted: it cannot be shown dead.
    int32_t dead = 0;
    for (int32_t b = 0; b < n; ++b)
        if (arena_[b].ref_cnt == 0 && arena_[b].content_hash != 0 && !alive[b] &&
            nchild_[b] < kUnknownChildren / 2)
            ++dead;
    return dead;
}

void BlockManager::set_eviction_policy(EvictionPolicy p) {
    const bool was_lrfu = policy_ == EvictionPolicy::LRFU;
    const bool to_lrfu = p == EvictionPolicy::LRFU;
    const bool tree_was_on = tree_on();
    policy_ = p;
    free_list_.set_policy(p);
    if (was_lrfu == to_lrfu) return;
    const int32_t n = arena_.size();
    if (to_lrfu) {
        // Cached free blocks move from the list to the heap. Blocks cached
        // under LRU carry no hit history: they start with one hit now.
        const double now = static_cast<double>(clock_) / half_life_;
        for (int32_t b = 0; b < n; ++b) {
            if (!free_list_.contains(b) || arena_[b].content_hash == 0 || !enable_caching_) continue;
            free_list_.remove(b);
            crf_log2_[b] = now;
            cached_pool_.push(b, block_eviction_key(b), depth_[b]);
        }
    } else {
        // Back to the list, lowest key first, so the list's head is the block
        // LRFU would have evicted next.
        for (int32_t b = cached_pool_.pop_min(); b >= 0; b = cached_pool_.pop_min())
            free_list_.append_n(&b, 1);
    }
    tree_transition(tree_was_on);
}

EvictionPolicy BlockManager::parse_eviction_policy(const std::string& name) {
    if (name == "newest") return EvictionPolicy::NEWEST;
    if (name == "lru") return EvictionPolicy::LRU;
    if (name == "lrfu") return EvictionPolicy::LRFU;
    // "priority" and "largest" are advertised by config but not yet implemented
    // as free-pool orderings — fail open to LRU rather than rejecting, so a
    // config requesting them still gets sane (shared-prefix-surviving) behavior.
    // PRIORITY/LARGEST preemption is handled separately by SchedulerPolicy.
    return EvictionPolicy::LRU;
}

int32_t BlockManager::drop_hash(int32_t block_id) {
    BlockMeta& meta = arena_[block_id];
    if (meta.content_hash == 0 || !enable_caching_) return -1;
    if (host_on_) host_spill_block(block_id);
    hash_map_.remove(meta.content_hash, block_hash_hi_[block_id], block_id);
    meta.content_hash = 0;
    block_hash_hi_[block_id] = 0;
    return tree_unlink(block_id);
}

void BlockManager::maybe_evict_hash(int32_t block_id) {
    const bool cached = enable_caching_ && arena_[block_id].content_hash != 0;
    const int32_t parent = drop_hash(block_id);
    if (cached) ++kv_evictions_;  // F6: a cached hash dropped so the block can be reused
    // Plane trim: the parent may have lost its last cached child (no-op otherwise).
    if (parent >= 0) settle(parent);
}

void BlockManager::touch(const int32_t* block_ids, int32_t n) {
    const bool lrfu = policy_ == EvictionPolicy::LRFU;
    const bool protect = protect_active();
    for (int32_t i = 0; i < n; ++i) {
        BlockMeta& meta = arena_[block_ids[i]];
        const bool was_free = meta.ref_cnt == 0;
        if (was_free) {
            pool_take(block_ids[i]);
        }
        meta.ref_cnt++;
        // Every touched block is a prefix-cache hit (allocate_slots touches
        // only the cached run), so the whole hit chain gains one hit at this
        // step and keeps its parent >= child order.
        if (lrfu && meta.content_hash != 0) lrfu_hit(block_ids[i]);
        // Plane protect: a held block is no free chain end; its plane goes cold.
        if (protect && was_free) reclassify_plane(block_ids[i]);
    }
}

void BlockManager::append_blocks_to_request(int32_t req_idx, const int32_t* ids, int32_t n) {
    auto& entry = req_entries_[req_idx];
    entry.blocks.insert(entry.blocks.end(), ids, ids + n);
}

int32_t BlockManager::hold_prefix(int32_t req_idx, const uint64_t* hash_lo,
                                  const uint64_t* hash_hi, int32_t num_hashes) {
    if (!enable_caching_ || sliding_window_ > 0 || num_hashes <= 0 || req_idx < 0)
        return 0;
    if (req_idx >= static_cast<int32_t>(req_entries_.size()))
        req_entries_.resize(req_idx + 1);
    auto& entry = req_entries_[req_idx];
    if (!entry.blocks.empty()) return 0;
    if (static_cast<int32_t>(alloc_scratch_.size()) < num_hashes)
        alloc_scratch_.resize(num_hashes);
    const int32_t n = find_longest_cache_hit(hash_lo, hash_hi, num_hashes, alloc_scratch_.data());
    if (n <= 0) return 0;
    touch(alloc_scratch_.data(), n);
    append_blocks_to_request(req_idx, alloc_scratch_.data(), n);
    return n;
}

void BlockManager::pin_blocks(const int32_t* block_ids, int32_t n) {
    const bool protect = protect_active();
    for (int32_t i = 0; i < n; ++i) {
        BlockMeta& meta = arena_[block_ids[i]];
        const bool was_free = meta.ref_cnt == 0;
        if (was_free) pool_take(block_ids[i]);
        meta.ref_cnt++;
        if (protect && was_free) reclassify_plane(block_ids[i]);
    }
}

void BlockManager::unpin_blocks(const int32_t* block_ids, int32_t n) {
    for (int32_t i = n - 1; i >= 0; --i) {
        BlockMeta& meta = arena_[block_ids[i]];
        if (meta.ref_cnt <= 0) continue;
        if (--meta.ref_cnt == 0) pool_release(block_ids[i]);
    }
}

BlockManager::AllocResult BlockManager::allocate_slots(
    int32_t req_idx, int32_t num_computed, int32_t num_needed,
    const uint64_t* hash_lo, const uint64_t* hash_hi,
    int32_t num_hashes, int32_t* out_block_ids, int32_t max_cached_blocks) {
    // Window ring: a request without a ring needs one before it may hold
    // blocks for a step. No free ring fails here, before any block moves.
    const bool needs_ring = ring_blocks_ > 0 && ring_index(req_idx) < 0;
    if (needs_ring && req_idx < 0) return AllocResult{0, 0, false};
    if (needs_ring && ring_free_.empty()) {
        ++ring_starved_;
        return AllocResult{0, 0, false};
    }
    AllocResult result = allocate_slots_full(req_idx, num_computed, num_needed, hash_lo,
                                             hash_hi, num_hashes, out_block_ids,
                                             max_cached_blocks);
    if (needs_ring && result.success) {
        // allocate_slots_full has sized req_entries_ to hold req_idx.
        auto& entry = req_entries_[req_idx];
        entry.ring = ring_free_.back();
        ring_free_.pop_back();
        if (kv_sec_on_) [[unlikely]] sec_note_ring(entry.ring, req_idx);
        // The ring holds nothing before this position: after a prefix hit
        // (num_computed > 0) it starts empty, and the scheduler backed the
        // hit off so the re-run refills it (the hit back-off above
        // enable_window_ring in the header).
        entry.ring_valid_from = num_computed;
        // The refill span ends where the request's leading cached (hashed)
        // blocks end: no forward has run for it yet, so every hashed block it
        // holds is a hit block another request computed.
        int32_t hashed = 0;
        while (hashed < static_cast<int32_t>(entry.blocks.size()) && entry.blocks[hashed] >= 0 &&
               arena_[entry.blocks[hashed]].content_hash != 0)
            ++hashed;
        entry.ring_refill_end = std::max(num_computed, hashed * block_size_);
    }
    return result;
}

BlockManager::AllocResult BlockManager::allocate_slots_full(
    int32_t req_idx, int32_t num_computed, int32_t num_needed,
    const uint64_t* hash_lo, const uint64_t* hash_hi,
    int32_t num_hashes, int32_t* out_block_ids, int32_t max_cached_blocks) {

    AllocResult result{0, 0, true};
    int32_t out_idx = 0;

    // Bug #2 fix (post-merge): the scheduler can call us with req_idx values
    // that exceed the initial max_num_seqs sizing because waiting requests
    // grow indices monotonically until free_indices_ recycles. Resize on
    // demand so we never index out of bounds. (Pre-merge BlockManager used a
    // hash map keyed by req_id; the merge converted to vector-by-index for
    // O(1) access without bumping the cap to running+waiting.)
    if (req_idx >= static_cast<int32_t>(req_entries_.size())) {
        req_entries_.resize(req_idx + 1);
    }

    // Gap 4: sliding-window-aware allocation. With a window, the cached run is
    // the window SUFFIX, not a head prefix — block 0 may have slid out. Place
    // the reused blocks at their true positions (front fresh, cached tail) so
    // evict_sliding_window keeps the right blocks. Only the first allocation
    // (entry.blocks empty) takes this path; later prefill chunks extend via the
    // standard tail-append below.
    {
        auto& sw_entry = req_entries_[req_idx];
        if (sliding_window_ > 0 && enable_caching_ && num_hashes > 0 &&
            sw_entry.blocks.empty()) {
            int32_t total_tokens = num_computed + num_needed;
            int32_t total_blocks_needed =
                (total_tokens + block_size_ - 1) / block_size_;

            std::vector<int32_t> cached_ids(num_hashes, -1);
            int32_t run = find_longest_cache_hit_windowed(hash_lo, hash_hi,
                                                          num_hashes,
                                                          cached_ids.data());
            int32_t hit_start = num_hashes - run;  // first cached position
            int32_t num_fresh = total_blocks_needed - run;

            // Capacity: need num_fresh non-cached free blocks. The cached run's
            // free members will be removed from the pool by touch().
            int32_t run_free = 0;
            for (int32_t i = 0; i < run; ++i) {
                if (pool_contains(cached_ids[i])) ++run_free;
            }
            if (num_fresh + run_free > pool_free()) {
                result.success = false;
                return result;
            }

            // Reserve the cached run first (ref++, unlink from free) so the
            // fresh pop below cannot hand a cached block back as "fresh".
            if (run > 0) touch(cached_ids.data(), run);

            std::vector<int32_t> fresh(num_fresh > 0 ? num_fresh : 0);
            if (num_fresh > 0) {
                int32_t got = pool_pop_n(num_fresh, fresh.data());
                if (kv_sec_on_) [[unlikely]] sec_note_pop(fresh.data(), got, req_idx);
                for (int32_t i = 0; i < got; ++i) {
                    int32_t bid = fresh[i];
                    maybe_evict_hash(bid);
                    auto& meta = arena_[bid];
                    meta.content_hash = 0;
                    block_hash_hi_[bid] = 0;
                    meta.ref_cnt = 1;
                }
            }

            // Assemble block table in position order.
            int32_t fi = 0;
            for (int32_t pos = 0; pos < total_blocks_needed; ++pos) {
                if (pos >= hit_start && pos < num_hashes) {
                    out_block_ids[pos] = cached_ids[pos - hit_start];
                } else {
                    out_block_ids[pos] = fresh[fi++];
                }
            }
            append_blocks_to_request(req_idx, out_block_ids, total_blocks_needed);

            result.num_cached = run;
            result.num_new = num_fresh;
            evict_sliding_window(req_idx);
            return result;
        }
    }

    // Phase 1: Find prefix cache hits
    auto& entry = req_entries_[req_idx];
    bool hit_admission = false;  // this call looked the prefix up
    if (enable_caching_ && num_hashes > 0) {
        // Optimization: only search hash map if this request has not already resolved its blocks
        if (entry.blocks.empty()) {
            int32_t cached = find_longest_cache_hit(hash_lo, hash_hi, num_hashes,
                                                     out_block_ids);
            if (max_cached_blocks >= 0)
                cached = std::min(cached, max_cached_blocks);
            if (cached > 0) {
                touch(out_block_ids, cached);
                result.num_cached = cached;
                out_idx = cached;

                append_blocks_to_request(req_idx, out_block_ids, cached);
            }
            hit_admission = true;
        }
        // Host tier: the scheduler's fast-forward may count blocks past what
        // the request holds (prefix_hit_blocks); bring them back here. The
        // request holds only hit blocks then: either none yet (the lookup
        // above), or the hit of an earlier admission that ran out of blocks.
        const int32_t held = static_cast<int32_t>(entry.blocks.size());
        if (host_on_ && num_planes_ > 0 && num_computed > 0 &&
            (hit_admission || num_computed > held * block_size_))
            host_pin_resume_planes(num_computed, hash_lo, hash_hi, num_hashes);
        if (host_on_ && num_computed > held * block_size_) {
            if (!hit_admission && held > 0)
                std::memcpy(out_block_ids, entry.blocks.data(), held * sizeof(int32_t));
            const int32_t more = host_extend_hit(req_idx, num_computed, num_needed, hash_lo,
                                                 hash_hi, num_hashes, held, out_block_ids,
                                                 &result.num_restored);
            if (hit_admission) {
                result.num_cached += more;
                out_idx += more;
            }
            hit_admission = true;
        }
        if (host_on_ && hit_admission && num_planes_ > 0 && num_computed > 0 &&
            static_cast<int32_t>(entry.blocks.size()) * block_size_ >= num_computed)
            host_restore_planes(req_idx, num_computed, hash_lo, hash_hi, num_hashes);
    }

    // Phase 2: Calculate new blocks needed
    int32_t total_tokens = num_computed + num_needed;
    int32_t total_blocks_needed = (total_tokens + block_size_ - 1) / block_size_;
    int32_t existing_blocks = result.num_cached;

    // Check existing blocks from prior allocations
    if (!entry.blocks.empty()) {
        existing_blocks = std::max(existing_blocks, static_cast<int32_t>(entry.blocks.size()));
        // If we already have enough blocks, no new allocation needed
        if (entry.blocks.size() >= total_blocks_needed) {
            // Copy existing block IDs to output
            int32_t count = entry.blocks.size();
            std::memcpy(out_block_ids, entry.blocks.data(), count * sizeof(int32_t));
            result.num_cached = 0; // Fix: already computed, do not trigger fast-forward
            result.num_new = 0;
            return result;
        }
        existing_blocks = entry.blocks.size();
        // Copy existing blocks
        std::memcpy(out_block_ids, entry.blocks.data(), existing_blocks * sizeof(int32_t));
        out_idx = existing_blocks;
        result.num_cached = 0; // Fix: already computed, do not trigger fast-forward
    }

    int32_t num_new_blocks = total_blocks_needed - existing_blocks;
    if (num_new_blocks <= 0) {
        return result;
    }

    // Phase 3: Allocate new blocks from free list
    if (num_new_blocks > pool_free()) {
        result.success = false;
        return result;
    }

    int32_t got = pool_pop_n(num_new_blocks, out_block_ids + out_idx);
    if (got < num_new_blocks) {
        // Put back what we got
        for (int32_t i = 0; i < got; ++i) pool_release(out_block_ids[out_idx + i]);
        result.success = false;
        return result;
    }
    // KV tracking notes the pop only now: blocks put back above were never the
    // request's, so they keep their namespace and are not listed.
    if (kv_sec_on_) [[unlikely]] sec_note_pop(out_block_ids + out_idx, got, req_idx);

    // Set ref_cnt for new blocks. Eagerly evict any stale hash entry for the
    // reused block so the two-level hash map (Gap 7) never accumulates stale
    // block ids in its per-hash lists under high churn.
    for (int32_t i = 0; i < got; ++i) {
        int32_t bid = out_block_ids[out_idx + i];
        maybe_evict_hash(bid);
        drop_plane(bid);
        auto& meta = arena_[bid];
        meta.content_hash = 0;
        block_hash_hi_[bid] = 0;
        meta.ref_cnt = 1;
    }

    result.num_new = got;

    // Track blocks for this request
    append_blocks_to_request(req_idx, out_block_ids + out_idx, got);

    // Evict blocks outside sliding window
    evict_sliding_window(req_idx);

    return result;
}

// ---- Window planes ----

void BlockManager::enable_window_planes(int32_t num_planes, int32_t window_tokens) {
    if (num_planes < 0) throw std::invalid_argument("window planes: num_planes < 0");
    if (num_planes > 0 && window_tokens <= 0)
        throw std::invalid_argument("window planes: window_tokens must be > 0");
    for (const auto& e : req_entries_)
        if (!e.plane_blocks.empty())
            throw std::logic_error("window planes: enable before any request holds a plane");
    num_planes_ = num_planes;
    plane_kind_ = PlaneKind::kWindow;  // enable_state_checkpoints sets its kind after
    window_tokens_ = num_planes > 0 ? window_tokens : 0;
    plane_of_.assign(block_hash_hi_.size(), -1);
    plane_block_.assign(num_planes, -1);
    plane_holds_.assign(num_planes, 0);
    plane_tainted_.assign(num_planes, 0);
    plane_is_end_.assign(num_planes, 0);
    plane_live_reply_.assign(num_planes, 0);
    plane_group_.assign(num_planes, -1);
    plane_save_pending_.assign(static_cast<size_t>(num_planes), 0);
    plane_save_pending_list_.clear();
    end_groups_.clear();
    std::fill(host_plane_group_.begin(), host_plane_group_.end(), -1);  // their groups are gone
    host_grouped_ = 0;
    next_group_ = 0;
    groups_retired_ = 0;
    num_end_planes_ = 0;
    ends_taken_ = 0;
    free_planes_.clear();
    for (int32_t p = num_planes - 1; p >= 0; --p) free_planes_.push_back(p);  // plane 0 first
    lru_prev_.assign(num_planes + 1, num_planes);
    lru_next_.assign(num_planes + 1, num_planes);
    num_cached_planes_ = 0;
    planes_evicted_ = plane_coverage_misses_ = plane_starved_ = 0;
    tails_marked_ = 0;
    leaf_planes_.clear();
    leaf_planes_.resize(num_planes);
    plane_restore_pending_.assign(static_cast<size_t>(num_planes), 0);
    if (kv_sec_on_) {
        // KV tracking: a plane id that existed keeps its record (its storage may be the
        // same memory); a new id never held content. Entries of ids that are gone leave
        // the pending list.
        plane_sec_.resize(static_cast<size_t>(num_planes));
        size_t kept = 0;
        for (size_t i = 0; i < reassign_.plane_ids.size(); ++i) {
            const int32_t p = reassign_.plane_ids[i];
            if (p >= num_planes) continue;
            reassign_.plane_ids[kept] = p;
            reassign_.plane_old_ns[kept] = reassign_.plane_old_ns[i];
            reassign_.plane_new_ns[kept] = reassign_.plane_new_ns[i];
            plane_sec_[p].pos = static_cast<int32_t>(kept++);
        }
        reassign_.plane_ids.resize(kept);
        reassign_.plane_old_ns.resize(kept);
        reassign_.plane_new_ns.resize(kept);
    }
    // The chain tree (re)starts here, with plane ids that mean something new.
    if (tree_on()) reset_tree();
    dead_trimmed_ = trim_cuts_ = trim_cut_blocks_ = 0;
    rebuild_trim_state();
}

void BlockManager::enable_state_checkpoints(int32_t num_planes) {
    // The same pool as the window planes. A window of one block keeps the
    // shared paths' block arithmetic defined; sync_window_planes, the only
    // reader of the window, does nothing for this kind.
    enable_window_planes(num_planes, block_size_);
    plane_kind_ = num_planes > 0 ? PlaneKind::kStateCheckpoint : PlaneKind::kWindow;
}

int32_t BlockManager::checkpoint_block(int32_t req_idx, int32_t num_tokens, bool turn_end) {
    if (!state_checkpoints_enabled()) return -1;
    if (req_idx < 0 || static_cast<size_t>(req_idx) >= req_entries_.size()) return -1;
    if (num_tokens <= 0 || num_tokens % block_size_ != 0) return -1;
    auto& entry = req_entries_[req_idx];
    const int32_t i = num_tokens / block_size_ - 1;  // the block the checkpoint ends
    if (i >= static_cast<int32_t>(entry.blocks.size())) return -1;
    const int32_t b = entry.blocks[i];
    // Unhashed: no hit can find this block, so a plane on it would be lost.
    if (b < 0 || arena_[b].content_hash == 0) return -1;
    // Turn end: the end class, as a window end plane. The block is recorded in
    // the request's tail_blocks, so free_request puts the plane in the
    // request's end group (it is on neither the deepest hashed block, which is
    // a reply block, nor the window tail that sync_window_planes records).
    // The next turn's admission then retires the group (retire_end_groups):
    // the plane goes to the interior class and its host copy to the
    // reuse-first list. Without the record a turn end whose conversation never
    // returns stays in the end class until it is the oldest end plane.
    const bool as_end = turn_end && plane_classes_ && !protect_active();
    if (as_end) {
        const std::pair<int32_t, uint64_t> tail(b, arena_[b].content_hash);
        if (std::find(entry.tail_blocks.begin(), entry.tail_blocks.end(), tail) ==
            entry.tail_blocks.end())
            entry.tail_blocks.push_back(tail);
    }
    int32_t p = plane_of_[b];
    if (p >= 0) {
        // Same tokens, same state: keep the plane, refresh its place.
        if (plane_holds_[p] == 0) {
            plane_cache_remove(p);
            plane_cache_insert(p, as_end);
        }
        return p;
    }
    // A chunk-edge save never takes an end-class plane: with no free and no
    // interior plane left it is refused. take_plane would pop the oldest turn
    // end, the plane a returning conversation hits, for a state that only a
    // shared prefix or a retry of this request could read.
    // (1x H200, Qwen3.6-35B-A3B, c64): 9,028 planes evicted, cached_end=0, a
    // 35 % returning-turn hit rate.
    if (!as_end && plane_classes_ && !protect_active() && free_planes_.empty() &&
        lru_next_[num_planes_] == num_planes_) {
        ++plane_starved_;
        return -1;
    }
    p = take_plane();
    if (p < 0) {
        ++plane_starved_;
        return -1;
    }
    // KV tracking: the plane gets new content, written for this request.
    if (kv_sec_on_) [[unlikely]] sec_note_plane(p, req_idx);
    plane_of_[b] = p;
    plane_block_[p] = b;
    plane_holds_[p] = 0;
    plane_cache_insert(p, as_end);
    // Host tier: the model writes this plane's bytes when the step runs, after
    // take_host_copies. Until then a copy of it would carry the previous
    // tenant's state under this block's hash, so host_spill_plane skips it.
    if (host_on_) mark_plane_save_pending_(p);
    return p;
}

int32_t BlockManager::restore_checkpoint(int32_t req_idx, int32_t num_tokens) {
    if (!state_checkpoints_enabled()) return -1;
    if (req_idx < 0 || static_cast<size_t>(req_idx) >= req_entries_.size()) return -1;
    if (num_tokens <= 0 || num_tokens % block_size_ != 0) return -1;
    auto& entry = req_entries_[req_idx];
    const int32_t i = num_tokens / block_size_ - 1;  // the block the state was saved at
    if (i >= static_cast<int32_t>(entry.blocks.size())) return -1;
    const int32_t b = entry.blocks[i];
    if (b < 0 || arena_[b].content_hash == 0) return -1;
    const int32_t p = plane_of_[b];
    if (p < 0 || plane_tainted_[p]) {
        ++plane_coverage_misses_;
        return -1;
    }
    if (std::find(entry.plane_blocks.begin(), entry.plane_blocks.end(), b) !=
        entry.plane_blocks.end())
        return p;  // this request already holds it
    // The plane exists, so hold_plane takes it out of the LRU and counts a hold
    // without allocating one.
    hold_plane(b, /*must_exist=*/true, req_idx);
    entry.plane_blocks.push_back(b);
    return p;
}

bool BlockManager::drop_checkpoint_plane(int32_t plane, bool drop_host_copy) {
    if (!state_checkpoints_enabled() || plane < 0 || plane >= num_planes_) return false;
    const int32_t b = plane_block_[plane];
    if (b < 0) return false;
    if (drop_host_copy && host_planes_.size() > 0 && arena_[b].content_hash != 0) {
        // The copy goes even when a request still holds the GPU plane: the
        // next find() misses, so no later hit restores the wrong state again.
        const int32_t s = host_planes_.find(arena_[b].content_hash, block_hash_hi_[b]);
        if (s >= 0) {
            host_plane_untag(s);
            host_planes_.erase(arena_[b].content_hash, block_hash_hi_[b]);
            ++host_stats_.plane_host_dropped_bad;
        }
    }
    if (plane_holds_[plane] > 0) return false;
    drop_plane(b);
    return true;
}

bool BlockManager::release_checkpoint(int32_t req_idx, int32_t num_tokens) {
    if (!state_checkpoints_enabled()) return false;
    if (req_idx < 0 || static_cast<size_t>(req_idx) >= req_entries_.size()) return false;
    if (num_tokens <= 0 || num_tokens % block_size_ != 0) return false;
    auto& entry = req_entries_[req_idx];
    const int32_t i = num_tokens / block_size_ - 1;
    if (i >= static_cast<int32_t>(entry.blocks.size())) return false;
    const int32_t b = entry.blocks[i];
    auto it = std::find(entry.plane_blocks.begin(), entry.plane_blocks.end(), b);
    if (b < 0 || it == entry.plane_blocks.end()) return false;
    entry.plane_blocks.erase(it);
    release_plane(b, /*keep=*/arena_[b].content_hash != 0);
    return true;
}

int32_t BlockManager::plane_of(int32_t block_id) const {
    if (block_id < 0 || block_id >= static_cast<int32_t>(plane_of_.size())) return -1;
    return plane_of_[block_id];
}

void BlockManager::lru_push_back(int32_t plane) {
    const int32_t s = num_planes_;
    const int32_t last = lru_prev_[s];
    lru_next_[last] = plane;
    lru_prev_[plane] = last;
    lru_next_[plane] = s;
    lru_prev_[s] = plane;
}

void BlockManager::lru_remove(int32_t plane) {
    lru_next_[lru_prev_[plane]] = lru_next_[plane];
    lru_prev_[lru_next_[plane]] = lru_prev_[plane];
    lru_prev_[plane] = lru_next_[plane] = num_planes_;
}

void BlockManager::plane_cache_insert(int32_t plane, bool end) {
    ++num_cached_planes_;
    const int32_t b = plane_block_[plane];
    // Plane protect: the plane on a free chain end (no cached block below it)
    // is the one that chain's hit ends at; it waits in leaf_planes_.
    if (protect_active()) {
        if (cached_pool_.contains(b) && nchild_[b] == 0) {
            leaf_planes_.push(plane, block_eviction_key(b), depth_[b]);
        } else {
            lru_push_back(plane);
        }
    } else if (end && plane_classes_) {
        // Plane classes: a finished request's end plane, oldest first.
        end_seq_ += 1.0;
        leaf_planes_.push(plane, end_seq_, 0);
        plane_is_end_[plane] = 1;
        ++num_end_planes_;
    } else {
        lru_push_back(plane);
    }
}

void BlockManager::plane_cache_remove(int32_t plane) {
    --num_cached_planes_;
    if (plane_is_end_[plane]) {
        plane_is_end_[plane] = 0;
        --num_end_planes_;
    }
    if (leaf_planes_.contains(plane)) {
        leaf_planes_.remove(plane);
    } else {
        lru_remove(plane);
    }
}

int32_t BlockManager::take_plane() {
    if (!free_planes_.empty()) {
        const int32_t p = free_planes_.back();
        free_planes_.pop_back();
        return p;
    }
    if (num_cached_planes_ == 0) return -1;
    // The oldest cold plane; a protected chain-end plane only when none is
    // left, lowest block key first (plane protect).
    int32_t p = lru_next_[num_planes_];
    bool end = false;  // an end-class plane (plane classes): read before its mark clears
    if (p != num_planes_) {
        lru_remove(p);
    } else {
        p = leaf_planes_.pop_min();
        if (p < 0) return -1;
        // A chain's end plane goes while its block is still cached: that
        // conversation's next hit is cut back for want of a plane.
        ++ends_taken_;
        if (plane_is_end_[p]) {
            end = true;
            plane_is_end_[p] = 0;
            --num_end_planes_;
        }
    }
    --num_cached_planes_;
    const int32_t group = plane_group_[p];
    const int32_t b = plane_block_[p];
    const bool live = plane_live_reply_[p] != 0;
    plane_live_reply_[p] = 0;
    // Host tier: the plane of a cached block keeps its content on the host,
    // unless it is a live reply plane: its request still runs, so no hit can
    // end at its block before the request ends. The spill runs before
    // leave_group, so a host copy can join the plane's end group while the
    // group still exists.
    if (host_on_ && arena_[b].content_hash != 0) {
        if (live)
            ++host_stats_.plane_live_kept;
        else
            host_spill_plane(arena_[b].content_hash, block_hash_hi_[b], p, end, group);
    }
    leave_group(p);
    plane_of_[b] = -1;
    plane_block_[p] = -1;
    ++planes_evicted_;
    // Plane trim: a free chain end without its plane is dead weight.
    settle(b);
    return p;
}

void BlockManager::drop_plane(int32_t block_id) {
    if (num_planes_ == 0) return;
    const int32_t p = plane_of(block_id);
    // A held plane belongs to a block some running request lists (ref_cnt > 0),
    // and such a block is never reused or reset, so only cached planes get here.
    if (p < 0 || plane_holds_[p] > 0) return;
    plane_cache_remove(p);
    leave_group(p);
    plane_live_reply_[p] = 0;
    plane_of_[block_id] = -1;
    plane_block_[p] = -1;
    free_planes_.push_back(p);
}

bool BlockManager::hold_plane(int32_t block_id, bool must_exist, int32_t slot) {
    int32_t p = plane_of_[block_id];
    if (p >= 0) {
        if (plane_holds_[p] == 0) plane_cache_remove(p);
        ++plane_holds_[p];
        plane_live_reply_[p] = 0;  // held again; a later release decides anew
        return true;
    }
    p = take_plane();
    if (p < 0) return false;
    // KV tracking: the plane is this request's now, and its window gets new content.
    if (kv_sec_on_) [[unlikely]] sec_note_plane(p, slot);
    // A block read this step with no plane: its window is gone. The scheduler's
    // fast-forward and the hold order make this impossible; count it so tests
    // and the metrics can prove it stays 0.
    if (must_exist) {
        ++plane_coverage_misses_;
        plane_tainted_[p] = 1;
    }
    plane_of_[block_id] = p;
    plane_block_[p] = block_id;
    plane_holds_[p] = 1;
    return true;
}

void BlockManager::release_plane(int32_t block_id, bool keep, bool end) {
    const int32_t p = plane_of(block_id);
    if (p < 0 || plane_holds_[p] == 0) return;
    if (--plane_holds_[p] > 0) return;
    leave_group(p);  // its class is decided anew below
    if (keep && !plane_tainted_[p]) {
        plane_cache_insert(p, end);
    } else {
        plane_of_[block_id] = -1;
        plane_block_[p] = -1;
        plane_tainted_[p] = 0;
        plane_live_reply_[p] = 0;
        free_planes_.push_back(p);
    }
}

bool BlockManager::sync_window_planes(int32_t req_idx, int32_t num_computed, int32_t num_new,
                                      int32_t prompt_tokens) {
    // State checkpoints: no request holds a plane (checkpoint_block).
    if (num_planes_ == 0 || plane_kind_ != PlaneKind::kWindow) return true;
    if (req_idx < 0 || static_cast<size_t>(req_idx) >= req_entries_.size()) return true;
    auto& entry = req_entries_[req_idx];
    const int32_t W = window_tokens_, bs = block_size_;
    const int32_t n_blocks = static_cast<int32_t>(entry.blocks.size());
    const int32_t c = num_computed, e = num_computed + num_new;

    // Block-index ranges [lo, hi] overlapping positions [x - W + 1, x - 1].
    auto range = [&](int32_t x, int32_t& lo, int32_t& hi) {
        lo = x > 0 ? std::max(0, x - W + 1) / bs : 0;
        hi = x > 0 ? std::min((x - 1) / bs, n_blocks - 1) : -1;
    };
    int32_t r_lo, r_hi, w_lo, w_hi;
    range(c, r_lo, r_hi);   // read now: must already have planes
    range(e, w_lo, w_hi);   // written now, read next step
    auto wanted = [&](int32_t i) { return (i >= r_lo && i <= r_hi) || (i >= w_lo && i <= w_hi); };
    auto index_of = [&](int32_t b) {
        auto it = std::find(entry.blocks.begin(), entry.blocks.end(), b);
        return it == entry.blocks.end() ? -1 : static_cast<int32_t>(it - entry.blocks.begin());
    };

    // Acquire the holds this step needs. On failure undo this call's holds:
    // a plane that was already attached goes back to the LRU, a fresh one is
    // freed (its window was never written).
    const size_t first_new = entry.plane_blocks.size();
    plane_scratch_.clear();  // 1 = the plane existed before this call
    const int32_t lo = std::min(r_lo, w_lo), hi = std::max(r_hi, w_hi);
    for (int32_t i = lo; i <= hi; ++i) {
        if (!wanted(i)) continue;
        const int32_t b = entry.blocks[i];
        if (b < 0) continue;
        if (std::find(entry.plane_blocks.begin(), entry.plane_blocks.end(), b) !=
            entry.plane_blocks.end())
            continue;
        const bool existed = plane_of_[b] >= 0;
        if (!hold_plane(b, /*must_exist=*/i >= r_lo && i <= r_hi, req_idx)) {
            for (size_t j = first_new; j < entry.plane_blocks.size(); ++j)
                release_plane(entry.plane_blocks[j], /*keep=*/plane_scratch_[j - first_new] != 0);
            entry.plane_blocks.resize(first_new);
            ++plane_starved_;
            return false;
        }
        entry.plane_blocks.push_back(b);
        plane_scratch_.push_back(existed ? 1 : 0);
    }

    // Release the holds outside this step. A block wholly behind the window is
    // fully computed: its plane goes to the LRU for a later hit. A block ahead
    // of this step (positions >= e) holds only rows that were never committed,
    // such as rejected drafts: its plane is freed. A block at or past the
    // prompt's last full block (the reply's blocks) releases a tail plane: end
    // class, so the next turn's hit can end there (set_plane_tail_blocks).
    const bool tail = plane_tail_blocks_ > 0 && plane_classes_ && prompt_tokens > 0;
    const int32_t tail_lo = prompt_tokens / bs - 1;
    size_t w = 0;
    for (size_t j = 0; j < entry.plane_blocks.size(); ++j) {
        const int32_t b = entry.plane_blocks[j];
        const int32_t i = index_of(b);
        if (i >= 0 && wanted(i)) {
            entry.plane_blocks[w++] = b;
            continue;
        }
        const bool keep = i >= 0 && (i + 1) * bs <= c;
        const bool as_tail = tail && keep && i >= tail_lo;
        release_plane(b, keep, /*end=*/as_tail);
        // A live reply plane: the block holds reply tokens (positions >=
        // prompt_tokens) of this request, which keeps running. take_plane does
        // not spill it until free_request releases the chain.
        if (keep && prompt_tokens > 0 && (i + 1) * bs > prompt_tokens) {
            const int32_t rp = plane_of(b);
            if (rp >= 0 && plane_holds_[rp] == 0) plane_live_reply_[rp] = 1;
        }
        if (as_tail && plane_of(b) >= 0 && plane_is_end_[plane_of(b)]) {
            ++tails_marked_;
            entry.tail_blocks.emplace_back(b, arena_[b].content_hash);
            if (static_cast<int32_t>(entry.tail_blocks.size()) > plane_tail_blocks_) {
                demote_tail_plane(entry.tail_blocks.front().first, entry.tail_blocks.front().second);
                entry.tail_blocks.erase(entry.tail_blocks.begin());
            }
        }
    }
    entry.plane_blocks.resize(w);
    return true;
}

void BlockManager::leave_group(int32_t plane) {
    const int32_t g = plane_group_[plane];
    if (g < 0) return;
    plane_group_[plane] = -1;
    auto it = end_groups_.find(g);
    if (it == end_groups_.end()) return;
    // A group whose host copies are still tagged stays: its retirement must
    // still find them (EndGroup::host_slots).
    if (--it->second.live <= 0 && it->second.host_live <= 0) end_groups_.erase(it);
}

void BlockManager::demote_group(int32_t group) {
    auto it = end_groups_.find(group);
    if (it == end_groups_.end()) return;
    for (int32_t p : it->second.planes) {
        if (plane_group_[p] != group) continue;
        plane_group_[p] = -1;
        if (plane_holds_[p] == 0 && plane_is_end_[p]) {
            plane_cache_remove(p);
            plane_cache_insert(p, /*end=*/false);
        }
    }
    // Host tier: the group's host copies move to the reuse-first list; their
    // slots are reused before any live one (HostSlotPool::demote).
    for (int32_t s : it->second.host_slots) {
        if (host_plane_group_[s] != group) continue;  // left the group since
        host_plane_group_[s] = -1;
        --host_grouped_;
        host_planes_.demote(s);
        ++host_stats_.plane_slots_retired;
    }
    end_groups_.erase(it);
    ++groups_retired_;
}

void BlockManager::retire_end_groups(int32_t req_idx) {
    if (!retire_groups_ || num_planes_ == 0 || end_groups_.empty()) return;
    if (req_idx < 0 || static_cast<size_t>(req_idx) >= req_entries_.size()) return;
    // A group's planes may be on the GPU (found by the plane's group) or only
    // on the host (found by the block's hash in the host plane map: the GPU
    // plane was taken, or the hit restored it as a new plane with no group).
    // The host probe runs only while some host slot carries a group.
    const bool probe_host = host_grouped_ > 0;
    for (int32_t b : req_entries_[req_idx].blocks) {
        const int32_t p = plane_of(b);
        if (p >= 0 && plane_group_[p] >= 0) demote_group(plane_group_[p]);
        if (!probe_host || b < 0 || arena_[b].content_hash == 0 || host_grouped_ == 0) continue;
        const int32_t s = host_planes_.find(arena_[b].content_hash, block_hash_hi_[b]);
        if (s >= 0 && host_plane_group_[s] >= 0) demote_group(host_plane_group_[s]);
    }
}

void BlockManager::host_plane_tag(int32_t slot, int32_t group) {
    if (group < 0 || host_plane_group_[slot] == group) return;
    auto it = end_groups_.find(group);
    if (it == end_groups_.end()) return;
    host_plane_untag(slot);  // erases at most another group: `it` stays valid
    host_plane_group_[slot] = group;
    it->second.host_slots.push_back(slot);
    ++it->second.host_live;
    ++host_grouped_;
}

void BlockManager::host_plane_untag(int32_t slot) {
    const int32_t g = host_plane_group_[slot];
    if (g < 0) return;
    host_plane_group_[slot] = -1;
    --host_grouped_;
    auto it = end_groups_.find(g);
    if (it == end_groups_.end()) return;
    if (--it->second.host_live <= 0 && it->second.live <= 0) end_groups_.erase(it);
}

void BlockManager::host_plane_groups_clear() {
    std::fill(host_plane_group_.begin(), host_plane_group_.end(), -1);
    host_grouped_ = 0;
    for (auto it = end_groups_.begin(); it != end_groups_.end();) {
        it->second.host_slots.clear();
        it->second.host_live = 0;
        if (it->second.live <= 0)
            it = end_groups_.erase(it);
        else
            ++it;
    }
}

void BlockManager::demote_tail_plane(int32_t block_id, uint64_t content_hash) {
    const int32_t p = plane_of(block_id);
    // Gone already (taken, dropped), held again, no longer an end plane, or
    // the block holds other content now.
    if (p < 0 || plane_holds_[p] > 0 || !plane_is_end_[p] ||
        arena_[block_id].content_hash != content_hash)
        return;
    plane_cache_remove(p);
    plane_cache_insert(p, /*end=*/false);
}

int32_t BlockManager::window_plane_advance(const uint64_t* hash_lo, const uint64_t* hash_hi,
                                           int32_t num_hashes, int32_t advance) const {
    if (num_planes_ == 0 || advance <= 0) return advance;
    for (int32_t a = advance - advance % block_size_; a > 0; a -= block_size_) {
        const int32_t i = a / block_size_ - 1;  // the hit's last block
        if (i >= num_hashes) continue;
        const int32_t bid = hash_map_.find(hash_lo[i], hash_hi[i]);
        if (bid < 0 || arena_[bid].content_hash != hash_lo[i] || block_hash_hi_[bid] != hash_hi[i])
            continue;
        if (plane_of_[bid] >= 0) return a;
    }
    return 0;
}

void BlockManager::write_plane_table_row(int32_t req_idx, int32_t* out_row,
                                         int32_t max_blocks) const {
    std::fill_n(out_row, max_blocks, -1);
    if (num_planes_ == 0) return;
    if (req_idx < 0 || static_cast<size_t>(req_idx) >= req_entries_.size()) return;
    const auto& blocks = req_entries_[req_idx].blocks;
    const int32_t n = std::min(static_cast<int32_t>(blocks.size()), max_blocks);
    for (int32_t i = 0; i < n; ++i) out_row[i] = plane_of(blocks[i]);
}

BlockManager::WindowPlaneStats BlockManager::window_plane_stats() const {
    WindowPlaneStats s;
    s.free = static_cast<int32_t>(free_planes_.size());
    s.cached = num_cached_planes_;
    s.held = num_planes_ - s.free - s.cached;
    s.evicted = planes_evicted_;
    s.coverage_misses = plane_coverage_misses_;
    s.starved = plane_starved_;
    s.protected_leaf = leaf_planes_.size();
    s.dead_trimmed = dead_trimmed_;
    s.trim_cuts = trim_cuts_;
    s.trim_cut_blocks = trim_cut_blocks_;
    s.ends_taken = ends_taken_;
    s.cached_end = num_end_planes_;
    s.tails_marked = tails_marked_;
    s.groups_retired = groups_retired_;
    return s;
}

// ---- Window ring ----
// The layout, the bound on R and the prefix-hit open point are stated above
// enable_window_ring in block_manager.h.

void BlockManager::enable_window_ring(int32_t window_tokens, int32_t max_seqs,
                                      int32_t max_step_tokens, int32_t window_layers) {
    if (window_tokens <= 0) throw std::invalid_argument("window ring: window_tokens must be > 0");
    if (max_seqs <= 0) throw std::invalid_argument("window ring: max_seqs must be > 0");
    if (max_step_tokens <= 0)
        throw std::invalid_argument("window ring: max_step_tokens must be > 0");
    if (window_layers < 0) throw std::invalid_argument("window ring: window_layers must be >= 0");
    for (const auto& e : req_entries_)
        if (e.ring >= 0)
            throw std::logic_error("window ring: enable before any request holds a ring");
    // R = ceil((W + S - 2) / B) + 1: the fewest blocks that hold the W + S - 1
    // tokens a step of S tokens reads, wherever they fall against block edges.
    const int64_t B = block_size_;
    const int64_t span = static_cast<int64_t>(window_tokens) + max_step_tokens - 2;
    const int64_t R = (span + B - 1) / B + 1;
    // Every ring slot id (ring block id * B + offset) must fit int32_t.
    if (R * B * static_cast<int64_t>(max_seqs) > INT32_MAX)
        throw std::invalid_argument("window ring: max_seqs * ring blocks * block_size overflows int32");
    const int32_t old_ring_blocks = ring_blocks_;
    ring_window_ = window_tokens;
    ring_step_ = max_step_tokens;
    ring_blocks_ = static_cast<int32_t>(R);
    ring_max_seqs_ = max_seqs;
    // Hit back-off: ceil(N * (W - 1) / B) blocks (the derivation is above
    // enable_window_ring in the header). W = 128, B = 16, N = 18: 143.
    ring_layers_ = window_layers;
    const int64_t refill_tokens = static_cast<int64_t>(window_layers) * (window_tokens - 1);
    ring_refill_blocks_ = static_cast<int32_t>((refill_tokens + B - 1) / B);
    ring_free_.clear();
    for (int32_t r = max_seqs - 1; r >= 0; --r) ring_free_.push_back(r);  // ring 0 first
    if (kv_sec_on_) {
        // KV tracking. No request holds a ring here (checked above), but a ring handed
        // out and returned by free_request since the last take_kv_reassign is still in
        // the pending list. Entries of ring ids that are gone leave the list, as for
        // planes in enable_window_planes; a kept entry gets its new position.
        ring_sec_.resize(static_cast<size_t>(max_seqs));
        size_t kept = 0;
        for (size_t i = 0; i < reassign_.ring_ids.size(); ++i) {
            const int32_t r = reassign_.ring_ids[i];
            if (r >= max_seqs) continue;
            reassign_.ring_ids[kept] = r;
            reassign_.ring_old_ns[kept] = reassign_.ring_old_ns[i];
            reassign_.ring_new_ns[kept] = reassign_.ring_new_ns[i];
            ring_sec_[r].pos = static_cast<int32_t>(kept++);
        }
        reassign_.ring_ids.resize(kept);
        reassign_.ring_old_ns.resize(kept);
        reassign_.ring_new_ns.resize(kept);
        // Ring r is the memory [r*R, r*R + R). With the same R, an id that existed keeps
        // its record (the model may keep the same ring memory) and a new id starts
        // never-written. With a new R, index r names different memory, so no record says
        // what that memory held: every ring counts as written and is listed on its next
        // hand-over. Listing a clean ring costs the provider one fill; missing a used one
        // is the unsafe side (plan section 7 decision 8).
        if (old_ring_blocks > 0 && old_ring_blocks != ring_blocks_)
            for (auto& rs : ring_sec_) rs.flags &= ~BlockSec::kNeverWritten;
    }
    ring_starved_ = 0;
}

int32_t BlockManager::ring_index(int32_t req_idx) const {
    if (ring_blocks_ <= 0) return -1;
    if (req_idx < 0 || static_cast<size_t>(req_idx) >= req_entries_.size()) return -1;
    return req_entries_[req_idx].ring;
}

int32_t BlockManager::ring_hold_first_block(int32_t seq_len) const {
    if (seq_len <= 0) return 0;
    const int32_t last = (seq_len - 1) / block_size_;
    return std::max(0, last - ring_blocks_ + 1);
}

int32_t BlockManager::window_ring_of(int32_t req_idx) const { return ring_index(req_idx); }

int32_t BlockManager::window_ring_resume(int32_t advance) const {
    if (ring_blocks_ <= 0 || advance <= 0) return advance;
    return std::max(0, advance - ring_refill_blocks_ * block_size_);
}

int32_t BlockManager::window_ring_refill_end(int32_t req_idx) const {
    if (ring_index(req_idx) < 0) return 0;
    return req_entries_[req_idx].ring_refill_end;
}

int32_t BlockManager::window_ring_valid_from(int32_t req_idx) const {
    if (ring_index(req_idx) < 0) return -1;
    return req_entries_[req_idx].ring_valid_from;
}

int32_t BlockManager::window_ring_slot(int32_t req_idx, int32_t pos) const {
    const int32_t r = ring_index(req_idx);
    if (r < 0 || pos < 0) return -1;
    const int32_t k = pos / block_size_;
    return (r * ring_blocks_ + k % ring_blocks_) * block_size_ + pos % block_size_;
}

int32_t BlockManager::window_ring_blocks_of(int32_t req_idx, int32_t seq_len,
                                            int32_t* out_ids) const {
    const int32_t r = ring_index(req_idx);
    if (r < 0) return -1;
    if (seq_len <= 0) return 0;
    const int32_t last = (seq_len - 1) / block_size_;
    const int32_t first = ring_hold_first_block(seq_len);
    for (int32_t k = first; k <= last; ++k)
        out_ids[k - first] = r * ring_blocks_ + k % ring_blocks_;
    return last - first + 1;
}

int32_t BlockManager::window_ring_tokens(int32_t req_idx, int32_t seq_len) const {
    if (ring_index(req_idx) < 0) return -1;
    if (seq_len <= 0) return 0;
    const int32_t start = std::max(ring_hold_first_block(seq_len) * block_size_,
                                   req_entries_[req_idx].ring_valid_from);
    return std::max(0, seq_len - start);
}

bool BlockManager::window_ring_complete(int32_t req_idx, int32_t num_computed) const {
    if (ring_index(req_idx) < 0) return false;
    const int32_t need_from = std::max(0, num_computed - ring_window_ + 1);
    return req_entries_[req_idx].ring_valid_from <= need_from;
}

int32_t BlockManager::write_window_ring_row(int32_t req_idx, int32_t num_computed,
                                            int32_t num_new, int32_t* out_row,
                                            int32_t* out_slots) const {
    const int32_t r = ring_index(req_idx);
    const int32_t n = std::max(0, num_new);
    if (r < 0) {
        if (ring_blocks_ > 0) std::fill_n(out_row, ring_blocks_, 0);
        std::fill_n(out_slots, n, -1);
        return -1;
    }
    std::fill_n(out_row, ring_blocks_, 0);
    const int32_t seq_len = num_computed + n;
    if (seq_len <= 0) return 0;
    const int32_t B = block_size_;
    const int32_t last = (seq_len - 1) / B;
    const int32_t hold_first = ring_hold_first_block(seq_len);
    // The step's first query (position num_computed) reads back to
    // num_computed - W + 1. With n <= S that block is never older than
    // hold_first (the bound); a longer row starts at hold_first instead.
    const int32_t need_first = std::max(0, num_computed - ring_window_ + 1) / B;
    const int32_t vis_first = std::max(need_first, hold_first);
    const int32_t base = r * ring_blocks_;
    for (int32_t k = vis_first; k <= last; ++k)
        out_row[k - vis_first] = base + k % ring_blocks_;
    for (int32_t t = 0; t < n; ++t) {
        const int32_t p = num_computed + t;
        const int32_t k = p / B;
        out_slots[t] = k < hold_first ? -1 : (base + k % ring_blocks_) * B + p % B;
    }
    return seq_len - vis_first * B;
}

BlockManager::WindowRingStats BlockManager::window_ring_stats() const {
    WindowRingStats s;
    s.free = static_cast<int32_t>(ring_free_.size());
    s.held = ring_max_seqs_ - s.free;
    s.starved = ring_starved_;
    return s;
}

// ---- Host tier ----

void BlockManager::enable_host_tier(int32_t num_host_slots, int32_t max_spill_per_step,
                                    int32_t num_host_planes, int32_t max_plane_spill_per_step) {
    if (num_host_slots < 0) throw std::invalid_argument("host tier: num_host_slots < 0");
    if (num_host_slots > 0 && max_spill_per_step <= 0)
        throw std::invalid_argument("host tier: max_spill_per_step must be > 0");
    if (num_host_slots > 0 && sliding_window_ > 0)
        throw std::invalid_argument("host tier: not supported with sliding_window > 0");
    if (!host_copies_.empty())
        throw std::logic_error("host tier: copies are pending; take them before re-enabling");
    host_on_ = num_host_slots > 0;
    refresh_step_lists_();
    host_max_spill_ = host_on_ ? max_spill_per_step : 0;
    host_max_plane_spill_ =
        host_on_ ? (max_plane_spill_per_step < 0 ? max_spill_per_step : max_plane_spill_per_step) : 0;
    host_.reset(num_host_slots);
    host_planes_.reset(host_on_ ? (num_host_planes < 0 ? num_host_slots : num_host_planes) : 0);
    host_plane_group_.assign(static_cast<size_t>(host_planes_.size()), -1);
    host_plane_groups_clear();
    host_copies_.clear();
    host_stats_ = HostTierStats{};
    step_spills_ = step_plane_spills_ = 0;
    clear_plane_save_pending_();  // the marks belong to the tier that was on
    restore_pending_.assign(host_on_ ? static_cast<size_t>(arena_.size()) : 0, 0);
    rotate_listed_.assign(host_on_ ? static_cast<size_t>(arena_.size()) : 0, 0);
    std::fill(plane_restore_pending_.begin(), plane_restore_pending_.end(), 0);
}

int32_t BlockManager::host_spill_conversation(const int32_t* block_ids, int32_t n) {
    if (!host_on_ || block_ids == nullptr || n <= 0) return 0;
    // Window planes on (DeepSeek-V4): the copy would cover the blocks space only.
    // A block's window KV (and, under W6, its compressor state) lives on a
    // window plane that this copy never moves, so a restored conversation could
    // resume only where its planes survived on the GPU. And on V4-Flash, 1x B200,
    // the first conversation copies ended the server with a device-side
    // `indexSelectSmallIndex` assert, every run, at the end of the kit's q_mt
    // cell after j4 (merged tree 2e86dca4f, node 62098348, 2026-11-23); with the
    // copy off the same run served every request. Planes still spill when their
    // block is evicted. The models #1012 measured it on (Qwen3-MoE, gpt-oss)
    // have no window planes and keep it.
    // State checkpoints (Qwen3.5/3.6) rotate: each listed block's checkpoint
    // plane is copied with it below (plan W5.4 risk 5). Without the plane a
    // returning turn whose blocks left the GPU finds no state on either side
    // and recomputes from token 0 (prepare_async_restore refuses it).
    if (window_planes_enabled()) {
        ++host_stats_.rotate_skipped_planes;
        return 0;
    }
    const bool with_planes = state_checkpoints_enabled() && host_planes_.size() > 0;
    // The spill gate is closed: a copy is not expected to pay.
    // The blocks stay cached on
    // the GPU; a later eviction drops them.
    if (!host_spill_open_) {
        ++host_stats_.rotate_gated;
        return 0;
    }
    int32_t listed = 0;
    for (int32_t i = 0; i < n; ++i) {
        const int32_t b = block_ids[i];
        if (b < 0 || b >= arena_.size()) continue;
        const uint64_t lo = arena_[b].content_hash, hi = block_hash_hi_[b];
        // Not a full cached block (the partial last block, or already evicted),
        // or not the block the GPU map holds for this content.
        if (lo == 0 || gpu_block_of(lo, hi) != b) continue;
        // A listed restore has not run: the bytes are on the host, not here.
        if (restore_pending_[b]) continue;
        // The block's checkpoint plane, copied while it stays on the GPU (the
        // same spill_planes list an eviction uses, copied before the next step
        // writes, HostTierCopies rule 7). Not a plane a request holds, a tainted
        // one, or one whose own restore is still listed (its bytes are only on
        // the host). host_spill_plane skips a plane attached in this schedule
        // (save-pending) and one whose content the host already has.
        if (with_planes) {
            const int32_t p = plane_of_[b];
            if (p >= 0 && plane_holds_[p] == 0 && !plane_tainted_[p] &&
                !plane_restore_pending_[p]) {
                const uint64_t before = host_stats_.plane_spilled;
                host_spill_plane(lo, hi, p, plane_is_end_[p] != 0, plane_group_[p]);
                host_stats_.rotate_planes += host_stats_.plane_spilled - before;
            }
        }
        int32_t s = host_.find(lo, hi);
        if (s >= 0) {
            ++host_stats_.rotate_present;
            host_.touch(s);
            continue;
        }
        bool evicted = false;
        s = host_.acquire(lo, hi, &evicted);
        if (s < 0) {
            ++host_stats_.rotate_no_slot;
            continue;
        }
        if (evicted) ++host_stats_.host_evictions;
        host_copies_.rotate_blocks.push_back(b);
        host_copies_.rotate_slots.push_back(s);
        rotate_listed_[b] = 1;
        ++listed;
    }
    if (listed > 0) {
        host_copies_.rotate_lens.push_back(listed);
        host_stats_.rotated += static_cast<uint64_t>(listed);
        ++host_stats_.rotated_conversations;
    }
    return listed;
}

void BlockManager::host_spill_plane(uint64_t lo, uint64_t hi, int32_t plane, bool end,
                                    int32_t group) {
    if (host_planes_.size() == 0) return;
    // This plane's own restore has not been handed over: its content is still
    // only on the host. Drop the listed restore; the plane gets a new owner.
    if (plane_restore_pending_[plane]) cancel_plane_restore(plane);
    // A state-checkpoint plane attached in this schedule() holds no bytes of
    // this block yet: the step that runs after take_host_copies writes them.
    // A copy now would store the previous tenant's state under this hash, and
    // a later hit would restore the wrong state without any error. The spill
    // of the old tenant, listed when this plane was taken, is already in the
    // lists and reads the old bytes first (HostTierCopies rule 7).
    if (plane_save_pending_[plane]) {
        ++host_stats_.plane_unsaved_skipped;
        return;
    }
    // Plane classes: an end or tail plane takes any slot and joins the live
    // list. An interior plane takes only a free or reuse-first slot and goes
    // to the reuse-first list: a new conversation's hit on a shared prefix
    // can end at it, but it must never push out the end planes returning
    // turns need (see the host tier section of block_manager.h). With plane
    // classes off, or under LRFU plane protect (the chain tree decides the
    // classes there, and no plane carries the end mark), every plane spills
    // as before this rule.
    const bool interior = plane_spill_by_class() && !end;
    int32_t s = host_planes_.find(lo, hi);
    if (s >= 0) {
        // Already on the host: a hash names one content (rule 3). An end-class
        // plane wants the copy again: onto the live list, into its group. An
        // interior plane leaves the copy on the list it is on.
        ++host_stats_.plane_spill_present;
        if (interior) return;
        host_planes_.touch(s);
        host_plane_tag(s, group);
        return;
    }
    if (!host_spill_open_) {
        // The spill gate is closed: dropped as with the tier off.
        ++host_stats_.plane_dropped;
        ++host_stats_.plane_dropped_gate;
        return;
    }
    if (step_plane_spills_ >= host_max_plane_spill_) {
        // Not copied: its block may still spill, and resume_advance never
        // ends a hit at a block whose plane is on neither side.
        ++host_stats_.plane_dropped;
        ++host_stats_.plane_dropped_bound;
        return;
    }
    bool evicted = false, reuse_first = false;
    if (interior) {
        s = host_planes_.acquire_reuse_first(lo, hi, &evicted);
        reuse_first = evicted;
        if (s < 0) {
            // Only live slots (or pinned ones) are left: not copied.
            ++host_stats_.plane_interior_skipped;
            return;
        }
        ++host_stats_.plane_interior_copied;
    } else {
        s = host_planes_.acquire(lo, hi, &evicted, &reuse_first);
        if (s < 0) {
            ++host_stats_.plane_dropped;
            return;
        }
    }
    if (evicted) {
        ++host_stats_.plane_host_evictions;
        if (reuse_first) ++host_stats_.plane_host_evictions_reuse_first;
    }
    host_plane_untag(s);  // the slot's old content left with its group, if it had one
    if (!interior) host_plane_tag(s, group);
    host_copies_.spill_planes.push_back(plane);
    host_copies_.spill_plane_slots.push_back(s);
    ++step_plane_spills_;
    ++host_stats_.plane_spilled;
}

void BlockManager::host_spill_block(int32_t block_id) {
    const uint64_t lo = arena_[block_id].content_hash, hi = block_hash_hi_[block_id];
    // The block's cached plane goes with it. A held plane cannot be here: drop_hash
    // runs only on free blocks, and only a listed block's plane is held. Every
    // caller of drop_hash detaches the plane only after it (drop_plane), so the
    // plane's class and group are still on it here.
    if (num_planes_ > 0) {
        const int32_t p = plane_of_[block_id];
        if (p >= 0 && plane_holds_[p] == 0 && !plane_tainted_[p])
            host_spill_plane(lo, hi, p, plane_is_end_[p] != 0, plane_group_[p]);
    }
    int32_t s = host_.find(lo, hi);
    // Rotated out earlier: the runner may still hold this block's copy in its
    // queue. The block gets a new owner now, so name it; the runner finishes
    // that copy before the step writes (HostTierCopies rule 5). When the host
    // has dropped the content since (s < 0), the queued copy has no reader and
    // the block spills below like any other.
    if (rotate_listed_[block_id]) {
        rotate_listed_[block_id] = 0;
        if (s >= 0) {
            host_copies_.rotate_flush.push_back(block_id);
            ++host_stats_.rotate_flushed;
        }
    }
    // Restored but not handed over yet: the content is still only on the host.
    // Drop the listed restore; the block gets a new owner.
    if (restore_pending_[block_id]) cancel_block_restore(block_id);
    if (s >= 0) {
        // Already on the host (restored from there, or the same content spilled
        // from another block): a hash names one content (rule 3).
        ++host_stats_.spill_present;
        host_.touch(s);
        return;
    }
    // The spill gate: a new copy
    // only while a spill is expected to pay. The bookkeeping above (rotation
    // flush, a cancelled restore, content already on the host) runs either way.
    if (!host_spill_open_) {
        ++host_stats_.dropped_gate;
        return;
    }
    if (step_spills_ >= host_max_spill_) {
        ++host_stats_.dropped_bound;
        return;
    }
    bool evicted = false;
    s = host_.acquire(lo, hi, &evicted);
    if (s < 0) {
        ++host_stats_.dropped_no_slot;
        return;
    }
    if (evicted) ++host_stats_.host_evictions;
    host_copies_.spill_blocks.push_back(block_id);
    host_copies_.spill_slots.push_back(s);
    ++step_spills_;
    ++host_stats_.spilled;
}

int32_t BlockManager::prefix_hit_blocks(const uint64_t* hash_lo, const uint64_t* hash_hi,
                                        int32_t num_hashes, int32_t* gpu_blocks) const {
    int32_t k = find_longest_cache_hit(hash_lo, hash_hi, num_hashes, nullptr);
    if (gpu_blocks != nullptr) *gpu_blocks = k;
    if (!host_on_) return k;
    for (; k < num_hashes; ++k) {
        if (gpu_block_of(hash_lo[k], hash_hi[k]) >= 0) continue;
        if (host_.find(hash_lo[k], hash_hi[k]) >= 0) continue;
        break;
    }
    return k;
}

int32_t BlockManager::resume_advance(const uint64_t* hash_lo, const uint64_t* hash_hi,
                                     int32_t num_hashes, int32_t advance) const {
    if (!host_on_ || num_planes_ == 0 || advance <= 0)
        return window_plane_advance(hash_lo, hash_hi, num_hashes, advance);
    for (int32_t a = advance - advance % block_size_; a > 0; a -= block_size_) {
        const int32_t i = a / block_size_ - 1;  // the hit's last block
        if (i >= num_hashes) continue;
        const int32_t bid = gpu_block_of(hash_lo[i], hash_hi[i]);
        if (bid >= 0 && plane_of_[bid] >= 0) return a;
        if (host_planes_.find(hash_lo[i], hash_hi[i]) >= 0) return a;
    }
    return 0;
}

int32_t BlockManager::host_extend_hit(int32_t req_idx, int32_t num_computed, int32_t num_needed,
                                      const uint64_t* hash_lo, const uint64_t* hash_hi,
                                      int32_t num_hashes, int32_t gpu_run,
                                      int32_t* out_block_ids, int32_t* num_restored) {
    const int32_t want_end = std::min(num_hashes, num_computed / block_size_);
    if (want_end <= gpu_run) return 0;
    // Classify each position: a cached GPU block (>= 0) or a host slot (~slot).
    // Stop at the first position on neither.
    host_scratch_.clear();
    int32_t n_host = 0, n_gpu = 0, n_gpu_free = 0;
    for (int32_t i = gpu_run; i < want_end; ++i) {
        const int32_t b = gpu_block_of(hash_lo[i], hash_hi[i]);
        if (b >= 0) {
            host_scratch_.push_back(b);
            ++n_gpu;
            if (arena_[b].ref_cnt == 0) ++n_gpu_free;
            continue;
        }
        const int32_t s = host_.find(hash_lo[i], hash_hi[i]);
        if (s < 0) break;
        host_scratch_.push_back(~s);
        ++n_host;
    }
    const int32_t run = static_cast<int32_t>(host_scratch_.size());
    // Position gpu_run is not on the GPU (the GPU run stopped there), so an
    // empty host part means an empty run.
    if (run == 0) return 0;
    host_stats_.host_hits += static_cast<uint64_t>(n_host);
    // The admission takes every block it needs from the pool, restored or
    // fresh alike (rule 5). If they are not all there, allocate_slots fails;
    // restore nothing, so the scheduler's clamp leaves the request holding
    // only its GPU run.
    const int32_t total_blocks = (num_computed + num_needed + block_size_ - 1) / block_size_;
    const int32_t fresh = total_blocks - gpu_run - n_gpu;
    if (fresh + n_gpu_free > pool_free()) {
        host_stats_.refused_no_gpu += static_cast<uint64_t>(n_host);
        return 0;
    }
    // Pin every slot first: a block popped below can spill and take a host
    // slot, and must not take one this hit is about to read.
    // Take the GPU blocks of the run out of the pool next, for the same
    // reason: a pop for a restore must not evict one of them.
    for (int32_t k = 0; k < run; ++k) {
        if (host_scratch_[k] < 0) {
            host_.pin(~host_scratch_[k]);
        } else {
            out_block_ids[gpu_run + k] = host_scratch_[k];
            touch(&out_block_ids[gpu_run + k], 1);
        }
    }
    const bool lrfu = policy_ == EvictionPolicy::LRFU;
    const double now = lrfu ? static_cast<double>(clock_) / half_life_ : 0.0;
    for (int32_t k = 0; k < run; ++k) {
        const int32_t i = gpu_run + k;
        if (host_scratch_[k] >= 0) continue;
        const int32_t s = ~host_scratch_[k];
        int32_t b = -1;
        pool_pop_n(1, &b);
        // KV tracking lists the block like any other pop. take_kv_reassign() marks the
        // entry kRestorePending while the restore is still listed; a cancelled restore
        // leaves the entry unmarked, so the old tenant's bytes read as still there.
        if (kv_sec_on_) [[unlikely]] sec_note_pop(&b, 1, req_idx);
        // A block of this request is not in the pool (touched, or restored
        // above with ref_cnt 1), so the restore never evicts one.
        maybe_evict_hash(b);
        drop_plane(b);
        BlockMeta& meta = arena_[b];
        meta.ref_cnt = 1;
        // Register as cache_full_blocks does for a block the request just computed.
        meta.content_hash = hash_lo[i];
        block_hash_hi_[b] = hash_hi[i];
        hash_map_.insert(hash_lo[i], hash_hi[i], b);
        const int32_t parent = i > 0 ? out_block_ids[i - 1] : -1;
        if (tree_on()) tree_link(b, parent);
        if (lrfu) {
            depth_[b] = i + 1;
            double l = now;
            if (parent >= 0 && arena_[parent].content_hash != 0) l = std::min(l, crf_log2_[parent]);
            crf_log2_[b] = l;
        }
        restore_pending_[b] = 1;
        out_block_ids[i] = b;
        host_copies_.restore_slots.push_back(s);
        host_copies_.restore_blocks.push_back(b);
        ++host_stats_.restored;
        ++*num_restored;
    }
    append_blocks_to_request(req_idx, out_block_ids + gpu_run, run);
    return run;
}

void BlockManager::host_pin_resume_planes(int32_t num_computed, const uint64_t* hash_lo,
                                          const uint64_t* hash_hi, int32_t num_hashes) {
    if (host_planes_.size() == 0) return;
    // The same read range as host_restore_planes and sync_window_planes:
    // the blocks overlapping positions [num_computed - W + 1, num_computed - 1].
    const int32_t lo_i = std::max(0, num_computed - window_tokens_ + 1) / block_size_;
    const int32_t hi_i = std::min((num_computed - 1) / block_size_, num_hashes - 1);
    for (int32_t i = lo_i; i <= hi_i; ++i) {
        const int32_t hs = host_planes_.find(hash_lo[i], hash_hi[i]);
        if (hs >= 0) host_planes_.pin(hs);  // released by take_host_copies
    }
}

void BlockManager::host_restore_planes(int32_t req_idx, int32_t num_computed,
                                       const uint64_t* hash_lo, const uint64_t* hash_hi,
                                       int32_t num_hashes) {
    const auto& blocks = req_entries_[req_idx].blocks;
    const int32_t n = std::min(static_cast<int32_t>(blocks.size()), num_hashes);
    // The blocks overlapping positions [num_computed - W + 1, num_computed - 1]:
    // the window the first step reads (sync_window_planes' read range).
    const int32_t lo_i = std::max(0, num_computed - window_tokens_ + 1) / block_size_;
    const int32_t hi_i = std::min((num_computed - 1) / block_size_, n - 1);
    for (int32_t i = lo_i; i <= hi_i; ++i) {
        const int32_t b = blocks[i];
        if (b < 0 || plane_of_[b] >= 0) continue;
        const int32_t hs = host_planes_.find(hash_lo[i], hash_hi[i]);
        if (hs < 0) continue;
        host_planes_.pin(hs);
        const int32_t p = take_plane();
        if (p < 0) {
            ++host_stats_.plane_restore_failed;
            continue;
        }
        // KV tracking lists the plane like any other hand-over; take_kv_reassign() marks
        // the entry kRestorePending while this restore is still listed.
        if (kv_sec_on_) [[unlikely]] sec_note_plane(p, req_idx);
        plane_of_[b] = p;
        plane_block_[p] = b;
        plane_tainted_[p] = 0;
        plane_cache_insert(p);  // cached until sync_window_planes holds it
        plane_restore_pending_[p] = 1;
        host_copies_.restore_plane_slots.push_back(hs);
        host_copies_.restore_planes.push_back(p);
        ++host_stats_.plane_restored;
    }
}

namespace {
// Erase the pair whose second element is `id` from (a, b). O(list length).
bool erase_pair_by_second(std::vector<int32_t>& a, std::vector<int32_t>& b, int32_t id) {
    for (size_t k = 0; k < b.size(); ++k) {
        if (b[k] != id) continue;
        a.erase(a.begin() + static_cast<std::ptrdiff_t>(k));
        b.erase(b.begin() + static_cast<std::ptrdiff_t>(k));
        return true;
    }
    return false;
}
}  // namespace

void BlockManager::cancel_block_restore(int32_t block_id) {
    erase_pair_by_second(host_copies_.restore_slots, host_copies_.restore_blocks, block_id);
    restore_pending_[block_id] = 0;
    ++host_stats_.restores_cancelled;
}

void BlockManager::cancel_plane_restore(int32_t plane) {
    erase_pair_by_second(host_copies_.restore_plane_slots, host_copies_.restore_planes, plane);
    plane_restore_pending_[plane] = 0;
    ++host_stats_.restores_cancelled;
}

void BlockManager::take_host_copies(HostTierCopies& out) {
    out.clear();
    out.swap(host_copies_);
    // The step these lists ride with runs its plane saves after them, so from
    // the next schedule a marked plane holds its block's bytes.
    clear_plane_save_pending_();
    if (!host_on_) return;
    for (int32_t b : out.restore_blocks) restore_pending_[b] = 0;
    for (int32_t p : out.restore_planes) plane_restore_pending_[p] = 0;
    host_.unpin_all();
    host_planes_.unpin_all();
    auto bump = [](int32_t& m, size_t v) { m = std::max(m, static_cast<int32_t>(v)); };
    bump(host_stats_.max_spills_step, out.spill_blocks.size());
    bump(host_stats_.max_restores_step, out.restore_blocks.size());
    bump(host_stats_.max_plane_spills_step, out.spill_planes.size());
    bump(host_stats_.max_plane_restores_step, out.restore_planes.size());
    step_spills_ = step_plane_spills_ = 0;
}

bool BlockManager::host_needs_restore(int32_t req_idx, int32_t num_computed,
                                      const uint64_t* hash_lo, const uint64_t* hash_hi,
                                      int32_t num_hashes, int32_t* out_host_blocks,
                                      int32_t* out_host_planes) const {
    if (out_host_blocks) *out_host_blocks = 0;
    if (out_host_planes) *out_host_planes = 0;
    if (!host_on_ || !enable_caching_ || num_computed <= 0 || num_hashes <= 0) return false;
    const int32_t want_blocks = std::min(num_hashes, num_computed / block_size_);
    if (want_blocks <= 0) return false;
    const int32_t held = (req_idx >= 0 && static_cast<size_t>(req_idx) < req_entries_.size())
                             ? static_cast<int32_t>(req_entries_[req_idx].blocks.size())
                             : 0;
    int32_t host_blocks = 0;
    for (int32_t i = held; i < want_blocks; ++i) {
        if (gpu_block_of(hash_lo[i], hash_hi[i]) >= 0) continue;
        if (host_.find(hash_lo[i], hash_hi[i]) >= 0) {
            ++host_blocks;
        } else {
            break;
        }
    }
    int32_t host_planes = 0;
    if (num_planes_ > 0 && host_planes_.size() > 0) {
        const int32_t lo_i = std::max(0, num_computed - window_tokens_ + 1) / block_size_;
        const int32_t hi_i = std::min((num_computed - 1) / block_size_, want_blocks - 1);
        for (int32_t i = lo_i; i <= hi_i; ++i) {
            const int32_t b = (i < held) ? req_entries_[req_idx].blocks[i]
                                         : gpu_block_of(hash_lo[i], hash_hi[i]);
            if (b >= 0 && plane_of_[b] >= 0) continue;
            if (host_planes_.find(hash_lo[i], hash_hi[i]) >= 0) ++host_planes;
        }
    }
    if (out_host_blocks) *out_host_blocks = host_blocks;
    if (out_host_planes) *out_host_planes = host_planes;
    return host_blocks > 0 || host_planes > 0;
}

bool BlockManager::prepare_async_restore(int32_t req_idx, uint64_t req_id, int32_t num_computed,
                                         const uint64_t* hash_lo, const uint64_t* hash_hi,
                                         int32_t num_hashes, PendingRestoreJob& out_job) {
    out_job = PendingRestoreJob{};
    if (!host_on_ || !enable_caching_ || num_computed <= 0 || num_hashes <= 0 || req_idx < 0)
        return false;
    const int32_t want_blocks = std::min(num_hashes, num_computed / block_size_);
    if (want_blocks <= 0) return false;
    if (req_idx >= static_cast<int32_t>(req_entries_.size()))
        req_entries_.resize(static_cast<size_t>(req_idx) + 1);
    auto& entry = req_entries_[req_idx];
    if (!entry.blocks.empty()) return false;

    // Step 1: Classify every hit block [0, want_blocks): GPU block (>= 0) or host slot (~slot).
    host_scratch_.clear();
    host_scratch_.reserve(static_cast<size_t>(want_blocks));
    int32_t n_host = 0, n_gpu_free = 0;
    for (int32_t i = 0; i < want_blocks; ++i) {
        const int32_t b = gpu_block_of(hash_lo[i], hash_hi[i]);
        if (b >= 0) {
            host_scratch_.push_back(b);
            if (arena_[b].ref_cnt == 0) ++n_gpu_free;
            continue;
        }
        const int32_t s = host_.find(hash_lo[i], hash_hi[i]);
        if (s < 0) return false;  // hit shrunk since probe
        host_scratch_.push_back(~s);
        ++n_host;
    }

    // Step 2: Classify window planes overlapping [num_computed - W + 1, num_computed - 1]
    // and check GPU block + plane capacity before mutating any state.
    int32_t lo_i = 0, hi_i = -1;
    int32_t planes_needed = 0;
    int32_t existing_cached_planes = 0;
    plane_scratch_.clear();  // per index in [lo_i, hi_i]: host plane slot or -1
    if (num_planes_ > 0) {
        lo_i = std::max(0, num_computed - window_tokens_ + 1) / block_size_;
        hi_i = std::min((num_computed - 1) / block_size_, want_blocks - 1);
        for (int32_t i = lo_i; i <= hi_i; ++i) {
            const int32_t b = host_scratch_[i];
            if (b >= 0 && plane_of_[b] >= 0) {
                if (plane_holds_[plane_of_[b]] == 0) ++existing_cached_planes;
                plane_scratch_.push_back(-1);
                continue;
            }
            const int32_t hs = host_planes_.size() > 0 ? host_planes_.find(hash_lo[i], hash_hi[i]) : -1;
            if (hs >= 0) {
                ++planes_needed;
                plane_scratch_.push_back(hs);
            } else {
                plane_scratch_.push_back(-1);
            }
        }
        // State checkpoints: the row resumes from the checkpoint on the hit's
        // last block, and from nothing else. A job for a hit whose last block
        // has its plane on neither side would restore the blocks and then
        // start the request past token 0 on a slot that holds no state: refuse
        // it before anything is reserved. resume_advance cut the hit to a block
        // with a plane, so this fires only when the plane left since (a host
        // slot reused, the GPU plane taken). The caller recomputes the hit.
        if (state_checkpoints_enabled()) {
            const int32_t last = num_computed / block_size_ - 1;
            const bool aligned = num_computed % block_size_ == 0;
            const bool in_range = last >= lo_i && last <= hi_i;
            const int32_t b = in_range ? host_scratch_[last] : -1;
            const bool on_gpu = b >= 0 && plane_of_[b] >= 0 && !plane_tainted_[plane_of_[b]];
            const bool on_host = in_range && plane_scratch_[last - lo_i] >= 0;
            if (!aligned || !in_range || (!on_gpu && !on_host)) {
                ++host_stats_.plane_restore_failed;
                return false;
            }
        }
    }
    if (n_host == 0 && planes_needed == 0) return false;
    if (n_host + n_gpu_free > pool_free()) {
        host_stats_.refused_no_gpu += static_cast<uint64_t>(n_host);
        return false;
    }
    if (num_planes_ > 0 &&
        planes_needed + existing_cached_planes >
            static_cast<int32_t>(free_planes_.size()) + num_cached_planes_) {
        host_stats_.plane_restore_failed += static_cast<uint64_t>(planes_needed);
        return false;
    }

    // Step 3: Async-pin every host block slot and host plane slot FIRST, so
    // spills triggered by pool_pop_n / take_plane below never overwrite them.
    for (int32_t i = 0; i < want_blocks; ++i) {
        if (host_scratch_[i] < 0) host_.pin_async(~host_scratch_[i]);
    }
    for (int32_t hs : plane_scratch_) {
        if (hs >= 0) host_planes_.pin_async(hs);
    }

    // Step 4: Touch all GPU-resident hit blocks first so pool_pop_n cannot
    // evict them, and hold all existing GPU planes before any take_plane().
    std::vector<int32_t> block_ids(static_cast<size_t>(want_blocks), -1);
    for (int32_t i = 0; i < want_blocks; ++i) {
        if (host_scratch_[i] >= 0) {
            block_ids[i] = host_scratch_[i];
            touch(&block_ids[i], 1);
        }
    }
    if (num_planes_ > 0) {
        for (int32_t i = lo_i; i <= hi_i; ++i) {
            const int32_t b = block_ids[i];
            if (b >= 0 && plane_of_[b] >= 0) {
                if (std::find(entry.plane_blocks.begin(), entry.plane_blocks.end(), b) ==
                    entry.plane_blocks.end()) {
                    hold_plane(b, /*must_exist=*/true, req_idx);
                    entry.plane_blocks.push_back(b);
                }
            }
        }
    }

    // Step 5: Pop destination GPU blocks for host-resident hit blocks.
    // Keep content_hash == 0 (NOT inserted into hash_map_) until DMA completes
    // in commit_async_restore(), preventing any concurrent request from reading
    // uninitialized blocks.
    out_job.req_id = req_id;
    out_job.restore_slots.reserve(static_cast<size_t>(n_host));
    out_job.restore_blocks.reserve(static_cast<size_t>(n_host));
    for (int32_t i = 0; i < want_blocks; ++i) {
        if (host_scratch_[i] >= 0) continue;
        const int32_t s = ~host_scratch_[i];
        int32_t b = -1;
        pool_pop_n(1, &b);
        if (kv_sec_on_) [[unlikely]] sec_note_pop(&b, 1, req_idx);
        maybe_evict_hash(b);
        drop_plane(b);
        BlockMeta& meta = arena_[b];
        meta.ref_cnt = 1;
        meta.content_hash = 0;
        block_hash_hi_[b] = 0;
        block_ids[i] = b;
        out_job.restore_slots.push_back(s);
        out_job.restore_blocks.push_back(b);
    }
    append_blocks_to_request(req_idx, block_ids.data(), want_blocks);

    // Step 6: Allocate and hold destination GPU planes for host-resident planes.
    // Keep plane_of_[b] == -1 (unlinked) until DMA completes in
    // commit_async_restore(), so no concurrent request sharing GPU-cached block
    // b can observe an uninitialized plane while _restore_stream writes it.
    if (num_planes_ > 0 && planes_needed > 0) {
        out_job.restore_plane_slots.reserve(static_cast<size_t>(planes_needed));
        out_job.restore_planes.reserve(static_cast<size_t>(planes_needed));
        out_job.restore_plane_blocks.reserve(static_cast<size_t>(planes_needed));
        for (int32_t i = lo_i; i <= hi_i; ++i) {
            const int32_t hs = plane_scratch_[i - lo_i];
            if (hs < 0) continue;
            const int32_t b = block_ids[i];
            if (b < 0 || plane_of_[b] >= 0) {
                // Unexpectedly already had a plane; release the extra async pin.
                host_planes_.unpin_async(hs);
                continue;
            }
            const int32_t p = take_plane();
            if (p < 0) {
                host_planes_.unpin_async(hs);
                ++host_stats_.plane_restore_failed;
                continue;
            }
            if (kv_sec_on_) [[unlikely]] sec_note_plane(p, req_idx);
            plane_block_[p] = -1;
            plane_tainted_[p] = 0;
            plane_live_reply_[p] = 0;
            plane_holds_[p] = 1;  // reserved (neither free nor cached) until commit/abort
            out_job.restore_plane_slots.push_back(hs);
            out_job.restore_planes.push_back(p);
            out_job.restore_plane_blocks.push_back(b);
        }
    }

    host_stats_.host_hits += static_cast<uint64_t>(n_host);
    host_stats_.restored += static_cast<uint64_t>(out_job.restore_blocks.size());
    host_stats_.plane_restored += static_cast<uint64_t>(out_job.restore_planes.size());
    ++host_stats_.restore_ahead_jobs;
    host_stats_.restore_ahead_blocks += static_cast<uint64_t>(out_job.restore_blocks.size());
    host_stats_.restore_ahead_planes += static_cast<uint64_t>(out_job.restore_planes.size());
    return true;
}

void BlockManager::commit_async_restore(int32_t req_idx, const uint64_t* hash_lo,
                                        const uint64_t* hash_hi, int32_t num_hashes,
                                        const PendingRestoreJob& job) {
    if (host_on_) {
        for (int32_t s : job.restore_slots) host_.unpin_async(s);
        for (int32_t hs : job.restore_plane_slots) host_planes_.unpin_async(hs);
    }
    if (req_idx < 0 || static_cast<size_t>(req_idx) >= req_entries_.size()) return;
    auto& entry = req_entries_[req_idx];
    const int32_t n = std::min(static_cast<int32_t>(entry.blocks.size()), num_hashes);
    const bool lrfu = policy_ == EvictionPolicy::LRFU;
    const double now = lrfu ? static_cast<double>(clock_) / half_life_ : 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const int32_t b = entry.blocks[i];
        if (b < 0) continue;
        BlockMeta& meta = arena_[b];
        if (meta.content_hash != 0) continue;  // already cached GPU hit
        meta.content_hash = hash_lo[i];
        block_hash_hi_[b] = hash_hi[i];
        hash_map_.insert(hash_lo[i], hash_hi[i], b);
        const int32_t parent = i > 0 ? entry.blocks[i - 1] : -1;
        if (tree_on()) tree_link(b, parent);
        if (lrfu) {
            depth_[b] = i + 1;
            double l = now;
            if (parent >= 0 && arena_[parent].content_hash != 0)
                l = std::min(l, crf_log2_[parent]);
            crf_log2_[b] = l;
        }
    }
    if (num_planes_ > 0) {
        const size_t np = std::min(job.restore_planes.size(), job.restore_plane_blocks.size());
        for (size_t k = 0; k < np; ++k) {
            const int32_t p = job.restore_planes[k];
            const int32_t b = job.restore_plane_blocks[k];
            if (p < 0 || p >= num_planes_) continue;
            if (b >= 0 && b < static_cast<int32_t>(plane_of_.size()) && plane_of_[b] < 0) {
                plane_of_[b] = p;
                plane_block_[p] = b;
                plane_tainted_[p] = 0;
                plane_live_reply_[p] = 0;
                plane_holds_[p] = 1;
                if (std::find(entry.plane_blocks.begin(), entry.plane_blocks.end(), b) ==
                    entry.plane_blocks.end()) {
                    entry.plane_blocks.push_back(b);
                }
            } else {
                // Another concurrent restore already linked a plane onto block b;
                // return the duplicate reserved plane and hold b's live plane.
                plane_holds_[p] = 0;
                plane_block_[p] = -1;
                plane_tainted_[p] = 0;
                plane_live_reply_[p] = 0;
                free_planes_.push_back(p);
                if (b >= 0 && b < static_cast<int32_t>(plane_of_.size()) && plane_of_[b] >= 0 &&
                    std::find(entry.plane_blocks.begin(), entry.plane_blocks.end(), b) ==
                        entry.plane_blocks.end()) {
                    hold_plane(b, /*must_exist=*/true, req_idx);
                    entry.plane_blocks.push_back(b);
                }
            }
        }
    }
    ++host_stats_.restore_ahead_completed;
}

void BlockManager::abort_async_restore(int32_t req_idx, const PendingRestoreJob& job) {
    if (host_on_) {
        for (int32_t s : job.restore_slots) host_.unpin_async(s);
        for (int32_t hs : job.restore_plane_slots) host_planes_.unpin_async(hs);
    }
    if (num_planes_ > 0) {
        for (int32_t p : job.restore_planes) {
            if (p < 0 || p >= num_planes_) continue;
            plane_holds_[p] = 0;
            plane_block_[p] = -1;
            plane_tainted_[p] = 0;
            plane_live_reply_[p] = 0;
            free_planes_.push_back(p);
        }
    }
    free_request(req_idx);
    ++host_stats_.restore_ahead_aborted;
}

HostTierStats BlockManager::host_tier_stats() const {
    HostTierStats s = host_stats_;
    s.num_slots = host_.size();
    s.slots_used = host_.used();
    s.num_plane_slots = host_planes_.size();
    s.plane_slots_used = host_planes_.used();
    return s;
}

bool BlockManager::fork_request(int32_t parent_idx, int32_t child_idx) {
    // Bounds-check both indices before accessing req_entries_ — callers can
    // pass nonexistent IDs (ForkInvalidParent test passes parent_idx=999
    // against max_num_seqs=256). Same UB pattern that broke
    // write_block_table_row before the 2026-05-29 fix.
    if (parent_idx < 0 || static_cast<size_t>(parent_idx) >= req_entries_.size()) return false;
    if (child_idx  < 0 || static_cast<size_t>(child_idx)  >= req_entries_.size()) return false;
    // Window ring: the child would need a copy of the parent's ring KV.
    if (ring_blocks_ > 0) return false;
    const auto& parent_entry = req_entries_[parent_idx];
    if (parent_entry.blocks.empty()) return false;
    if (!req_entries_[child_idx].blocks.empty()) return false;
    const int32_t* parent_blocks = parent_entry.blocks.data();

    // Increment ref_cnt on all shared blocks
    for (int32_t i = 0; i < parent_entry.blocks.size(); ++i) {
        arena_[parent_blocks[i]].ref_cnt++;
    }

    // Create child entry with same block IDs
    append_blocks_to_request(child_idx, parent_blocks, parent_entry.blocks.size());
    return true;
}

BlockManager::CowResult BlockManager::cow_before_write(int32_t req_idx, int32_t block_index) {
    // Bounds-check req_idx before accessing req_entries_ — same UB rationale
    // as fork_request and write_block_table_row.
    if (req_idx < 0 || static_cast<size_t>(req_idx) >= req_entries_.size()) return {-1, -1};
    auto& entry = req_entries_[req_idx];
    if (entry.blocks.empty()) return {-1, -1};
    if (block_index < 0 || block_index >= entry.blocks.size()) return {-1, -1};

    int32_t* blocks = entry.blocks.data();
    int32_t old_bid = blocks[block_index];

    // No copy needed if we're the sole owner
    if (arena_[old_bid].ref_cnt <= 1) return {-1, -1};

    // Allocate a new block
    if (pool_free() == 0) return {old_bid, -1};  // OOM

    int32_t new_bid;
    pool_pop_n(1, &new_bid);
    if (kv_sec_on_) [[unlikely]] sec_note_pop(&new_bid, 1, req_idx);
    maybe_evict_hash(new_bid);
    drop_plane(new_bid);

    // Set up new block
    arena_[new_bid].ref_cnt = 1;

    // Decrement old block's ref_cnt
    arena_[old_bid].ref_cnt--;
    if (arena_[old_bid].ref_cnt <= 0) {
        arena_[old_bid].ref_cnt = 0;
        pool_release(old_bid);
    }

    // Update request's block table
    blocks[block_index] = new_bid;

    return {old_bid, new_bid};
}

void BlockManager::evict_sliding_window(int32_t req_idx) {
    if (sliding_window_ <= 0) return;
    if (req_idx < 0 || static_cast<size_t>(req_idx) >= req_entries_.size()) return;

    auto& entry = req_entries_[req_idx];
    if (entry.blocks.empty()) return;
    if (entry.blocks.size() <= max_blocks_per_window_) return;

    int32_t* blocks = entry.blocks.data();
    int32_t to_free = entry.blocks.size() - max_blocks_per_window_;

    // Free oldest blocks (at the front of the CSR row)
    for (int32_t i = 0; i < to_free; ++i) {
        int32_t bid = blocks[i];
        if (bid < 0) continue;
        BlockMeta& meta = arena_[bid];
        meta.ref_cnt--;
        if (meta.ref_cnt <= 0) {
            meta.ref_cnt = 0;
            maybe_evict_hash(bid);
            pool_release(bid);
        }
    }

    // Shift remaining blocks to front (or erase from vector)
    entry.blocks.erase(entry.blocks.begin(), entry.blocks.begin() + to_free);
}

void BlockManager::free_request(int32_t req_idx) {
    if (req_idx < 0) return;
    // KV tracking: the slot's namespace ends with the request. The next request in this
    // slot starts in namespace 0 until set_slot_namespace() names its own, so a caller
    // that forgets to set one never hands a provider the last tenant's label.
    // This runs before the req_entries_ check: slot_ns_ can be longer than req_entries_,
    // because a slot can be named before its first allocation grows req_entries_.
    if (kv_sec_on_) [[unlikely]] {
        if (static_cast<size_t>(req_idx) < slot_ns_.size()) slot_ns_[req_idx] = 0u;
    }
    if (static_cast<size_t>(req_idx) >= req_entries_.size()) return;
    auto& entry = req_entries_[req_idx];
    // Window ring: give the ring back. Its KV is not kept: a later hit
    // refills its own ring (the hit back-off; see enable_window_ring).
    if (entry.ring >= 0) {
        ring_free_.push_back(entry.ring);
        entry.ring = -1;
        entry.ring_valid_from = 0;
        entry.ring_refill_end = 0;
    }
    // Window planes: a hashed (full, cached) block keeps its plane in the LRU,
    // so a later hit ending at it is exact; the rest go back to the free list.
    // The request's deepest cached block is where its conversation's next hit
    // ends: its plane is an end plane (plane classes).
    if (!entry.plane_blocks.empty()) {
        int32_t end_block = -1;
        for (auto it = entry.blocks.rbegin(); it != entry.blocks.rend(); ++it) {
            if (*it >= 0 && arena_[*it].content_hash != 0) {
                end_block = *it;
                break;
            }
        }
        for (int32_t bid : entry.plane_blocks) {
            release_plane(bid, arena_[bid].content_hash != 0, bid == end_block);
        }
    }
    entry.plane_blocks.clear();
    // Its end plane and tail planes form one end group: they serve this
    // conversation's next turn, and retire together when a later admission
    // passes one of them (retire_end_groups).
    if (plane_classes_ && !protect_active()) {
        EndGroup g;
        // A member whose GPU plane is gone was taken while the request ran
        // (the prompt's last full block: a tail plane, not a live reply
        // plane) and spilled with no group. Its host copy joins the group, so
        // the group's retirement finds it. One host-map probe per tail block.
        host_scratch_slots_.clear();
        auto add = [&](int32_t b, uint64_t hash) {
            if (hash != 0 && arena_[b].content_hash != hash) return;
            const int32_t p = plane_of(b);
            if (p < 0) {
                if (!host_on_ || host_planes_.size() == 0 || arena_[b].content_hash == 0) return;
                const int32_t s = host_planes_.find(arena_[b].content_hash, block_hash_hi_[b]);
                if (s >= 0 && host_plane_group_[s] < 0) host_scratch_slots_.push_back(s);
                return;
            }
            if (!plane_is_end_[p] || plane_group_[p] >= 0 || plane_holds_[p] > 0) return;
            g.planes.push_back(p);
        };
        for (const auto& t : entry.tail_blocks) add(t.first, t.second);
        for (auto it = entry.blocks.rbegin(); it != entry.blocks.rend(); ++it) {
            if (*it >= 0 && arena_[*it].content_hash != 0) {
                add(*it, 0);
                break;
            }
        }
        if (!g.planes.empty() || !host_scratch_slots_.empty()) {
            const int32_t gid = next_group_++;
            for (int32_t p : g.planes) plane_group_[p] = gid;
            g.live = static_cast<int32_t>(g.planes.size());
            end_groups_.emplace(gid, std::move(g));
            for (int32_t s : host_scratch_slots_) host_plane_tag(s, gid);
        }
    }
    entry.tail_blocks.clear();
    if (entry.blocks.empty()) return;
    const int32_t* blocks = entry.blocks.data();

    // Free suffix-first (reverse order) so the intrusive LRU list orders blocks
    // correctly: append_n pushes each freed block to the TAIL, so the last
    // block freed sits at the tail (evicted last). Walking reverse means the
    // deepest/least-shared suffix block is freed first and lands nearest the
    // eviction front, while block 0 (a shared prefix root, still in hash_map_)
    // is freed last and survives longest. This is the vLLM eviction-ordering
    // discipline (kv_cache_utils.py reversed-free) — now actually achieved with
    // the LRU list (the old LIFO array made this comment a lie).
    for (int32_t i = static_cast<int32_t>(entry.blocks.size()) - 1; i >= 0; --i) {
        int32_t bid = blocks[i];
        if (bid < 0) continue;
        // The request no longer runs: its reply planes are ordinary cached
        // planes from here on (take_plane may spill them).
        if (num_planes_ > 0 && plane_of_[bid] >= 0) plane_live_reply_[plane_of_[bid]] = 0;
        BlockMeta& meta = arena_[bid];
        meta.ref_cnt--;
        if (meta.ref_cnt <= 0) {
            meta.ref_cnt = 0;
            // If cached, keep in hash map but add back to free list
            pool_release(bid);
        }
    }

    entry.blocks.clear();
}

void BlockManager::cache_full_blocks(int32_t req_idx,
                                      const uint64_t* hash_lo_chunk,
                                      const uint64_t* hash_hi_chunk, int32_t start_index, int32_t n) {
    if (!enable_caching_) return;
    if (req_idx < 0 || static_cast<size_t>(req_idx) >= req_entries_.size()) return;

    auto& entry = req_entries_[req_idx];
    if (entry.blocks.empty()) return;
    const int32_t* blocks = entry.blocks.data();

    const bool lrfu = policy_ == EvictionPolicy::LRFU;
    const double now = lrfu ? static_cast<double>(clock_) / half_life_ : 0.0;
    for (int32_t i = 0; i < n && (start_index + i) < static_cast<int32_t>(entry.blocks.size()); ++i) {
        const int32_t pos = start_index + i;
        int32_t bid = blocks[pos];
        BlockMeta& meta = arena_[bid];

        // Only cache if not already cached
        if (meta.content_hash == 0) {
            meta.content_hash = hash_lo_chunk[i];
            block_hash_hi_[bid] = hash_hi_chunk[i];
            hash_map_.insert(hash_lo_chunk[i], hash_hi_chunk[i], bid);
            // Chain tree (window planes on): link to the block before it.
            if (tree_on()) tree_link(bid, pos > 0 ? blocks[pos - 1] : -1);
            if (lrfu) {
                // One hit at this step, but never above the parent: the parent
                // was cached at an earlier step or this one, so a fresh hit
                // here would put a child above its parent and let the parent
                // be evicted first (plan §3, the prefix rule).
                depth_[bid] = pos + 1;
                double l = now;
                if (pos > 0) {
                    const int32_t parent = blocks[pos - 1];
                    if (parent >= 0 && arena_[parent].content_hash != 0)
                        l = std::min(l, crf_log2_[parent]);
                }
                crf_log2_[bid] = l;
            }
        }
    }
}

int32_t BlockManager::forget_request_hashes(int32_t req_idx, int32_t from_pos) {
    if (!enable_caching_) return 0;
    if (req_idx < 0 || static_cast<size_t>(req_idx) >= req_entries_.size()) return 0;
    const auto& entry = req_entries_[req_idx];
    int32_t dropped = 0;
    for (size_t pos = static_cast<size_t>(std::max(0, from_pos)); pos < entry.blocks.size(); ++pos) {
        const int32_t bid = entry.blocks[pos];
        if (bid < 0) continue;
        BlockMeta& meta = arena_[bid];
        if (meta.content_hash == 0 || meta.ref_cnt > 1) continue;
        hash_map_.remove(meta.content_hash, block_hash_hi_[bid], bid);
        meta.content_hash = 0;
        block_hash_hi_[bid] = 0;
        const int32_t parent = tree_unlink(bid);
        if (parent >= 0) settle(parent);
        ++dropped;
    }
    return dropped;
}

int32_t BlockManager::find_longest_cache_hit(const uint64_t* hash_lo,
                                              const uint64_t* hash_hi,
                                              int32_t num_hashes,
                                              int32_t* out_cached_ids) const {
    int32_t count = 0;
    for (int32_t i = 0; i < num_hashes; ++i) {
        int32_t bid = hash_map_.find(hash_lo[i], hash_hi[i]);
        if (bid < 0) break; // Prefix must be contiguous
        // Skip stale entries — block was reallocated or overwritten by another hash (lazy hash eviction)
        if (arena_[bid].content_hash != hash_lo[i] || block_hash_hi_[bid] != hash_hi[i]) break;
        if (out_cached_ids) {
            out_cached_ids[count] = bid;
        }
        count++;
    }
    // Hit-rate accounting. Count only real allocation lookups (out_cached_ids
    // non-null); the LPM priority probe and the prefix fast-forward check pass
    // nullptr and would otherwise re-count the same prefix every step.
    if (out_cached_ids) {
        stats_.queries += num_hashes;
        stats_.hits += count;
    }
    return count;
}

int32_t BlockManager::find_longest_cache_hit_windowed(
    const uint64_t* hash_lo, const uint64_t* hash_hi,
    int32_t num_hashes, int32_t* out_cached_ids) const {
    if (num_hashes <= 0) return 0;
    int32_t window_blocks =
        max_blocks_per_window_ > 0 ? max_blocks_per_window_ : num_hashes;
    int32_t lowest = std::max(0, num_hashes - window_blocks);
    // Walk backward from the last block; count a contiguous cached run that
    // ends at num_hashes-1 and stays within the window.
    int32_t start = num_hashes;
    for (int32_t i = num_hashes - 1; i >= lowest; --i) {
        int32_t bid = hash_map_.find(hash_lo[i], hash_hi[i]);
        if (bid < 0) break;
        if (arena_[bid].content_hash != hash_lo[i] ||
            block_hash_hi_[bid] != hash_hi[i]) break;
        start = i;
    }
    int32_t count = num_hashes - start;
    if (out_cached_ids) {
        for (int32_t i = 0; i < count; ++i) {
            out_cached_ids[i] =
                hash_map_.find(hash_lo[start + i], hash_hi[start + i]);
        }
        stats_.queries += num_hashes;
        stats_.hits += count;
    }
    return count;
}

int32_t BlockManager::num_common_prefix_blocks(int32_t ref_req_idx,
                                               int32_t num_running_reqs) const {
    if (num_running_reqs <= 0) return 0;
    if (ref_req_idx < 0 ||
        static_cast<size_t>(ref_req_idx) >= req_entries_.size()) {
        return 0;
    }
    const auto& blocks = req_entries_[ref_req_idx].blocks;
    int32_t count = 0;
    for (int32_t bid : blocks) {
        if (bid < 0) break;
        // A block is common iff every running request references it.
        if (arena_[bid].ref_cnt >= num_running_reqs) {
            ++count;
        } else {
            break;  // prefix must be contiguous
        }
    }
    return count;
}

void BlockManager::reset_prefix_cache() {
    hash_map_.clear();
    // Drop content hashes only for blocks not currently in use; live requests
    // (ref_cnt > 0) keep their hashes so their in-flight blocks stay valid.
    const int32_t n = arena_.size();
    // LRFU: the cached free blocks become uncached, so they move to the list
    // (lowest key first, the order LRFU would have evicted them in).
    for (int32_t b = cached_pool_.pop_min(); b >= 0; b = cached_pool_.pop_min())
        free_list_.append_n(&b, 1);
    for (int32_t bid = 0; bid < n; ++bid) {
        if (arena_[bid].ref_cnt == 0) {
            if (arena_[bid].content_hash != 0) tree_unlink(bid);
            // Host tier: a free block whose restore is listed loses its hash
            // here, so no later eviction would see it; cancel the restore now.
            if (host_on_ && restore_pending_[bid]) cancel_block_restore(bid);
            if (host_on_ && num_planes_ > 0 && plane_of_[bid] >= 0 &&
                plane_restore_pending_[plane_of_[bid]])
                cancel_plane_restore(plane_of_[bid]);
            arena_[bid].content_hash = 0;
            block_hash_hi_[bid] = 0;
            drop_plane(bid);  // no hit can reach this block any more
        }
    }
    stats_ = PrefixCacheStats{};
    // Host tier: no later hit may reach the host copies either. A slot a
    // listed copy still names stays pinned until the copies are handed over.
    if (host_on_) {
        host_.clear_map();
        host_planes_.clear_map();
        host_plane_groups_clear();
        std::fill(rotate_listed_.begin(), rotate_listed_.end(), 0);
    }
}

void BlockManager::write_block_table_row(int32_t req_idx, int32_t* out_row,
                                          int32_t max_blocks) const {
    // Bounds-check req_idx before indexing req_entries_ — the assembler and
    // tests can pass nonexistent request IDs (e.g., 999 against max_num_seqs=256).
    // Accessing the vector out-of-range is undefined behavior; the read appeared
    // to work in some builds only because the memory beyond the vector happened
    // to zero out the std::vector control block so .empty() returned true. On a
    // cross-container binary it crashed (`BlockManagerTest.WriteBlockTableRowNonexistent`
    // segfault in the Tier A CI gate, 2026-05-29).
    if (req_idx < 0 || static_cast<size_t>(req_idx) >= req_entries_.size()) {
        out_row[0] = 0;
        return;
    }
    const auto& entry = req_entries_[req_idx];
    if (entry.blocks.empty()) {
        // No need to memset 0 if it doesn't exist, we don't use it.
        // But for safety, just set the first element to 0.
        out_row[0] = 0;
        return;
    }

    int32_t copy_count = std::min(static_cast<int32_t>(entry.blocks.size()), max_blocks);
    std::memcpy(out_row, entry.blocks.data(), copy_count * sizeof(int32_t));
    // We don't memset the rest of out_row to 0 because the kernel
    // only reads up to seq_lens[out_idx] // block_size.
}

const int32_t* BlockManager::get_request_blocks(int32_t req_idx,
                                                 int32_t* out_count) const {
    // Same bounds-check rationale as write_block_table_row above.
    if (req_idx < 0 || static_cast<size_t>(req_idx) >= req_entries_.size()) {
        *out_count = 0;
        return nullptr;
    }
    const auto& entry = req_entries_[req_idx];
    if (entry.blocks.empty()) {
        *out_count = 0;
        return nullptr;
    }
    *out_count = static_cast<int32_t>(entry.blocks.size());
    return entry.blocks.data();
}

float BlockManager::fragmentation_score() const {
    int32_t total_in_use = 0;
    int32_t contiguous_pairs = 0;
    int32_t num_active_requests = 0;

    for (size_t i = 0; i < req_entries_.size(); ++i) {
        const auto& entry = req_entries_[i];
        if (entry.blocks.empty()) continue;
        const int32_t* blocks = entry.blocks.data();
        int32_t count = static_cast<int32_t>(entry.blocks.size());
        total_in_use += count;
        ++num_active_requests;
        for (int32_t j = 0; j + 1 < count; ++j) {
            if (blocks[j + 1] == blocks[j] + 1) {
                contiguous_pairs++;
            }
        }
    }

    int32_t max_pairs = total_in_use - num_active_requests;
    if (max_pairs <= 0) return 0.0f;
    return 1.0f - static_cast<float>(contiguous_pairs) / static_cast<float>(max_pairs);
}

std::vector<BlockManager::BlockMove> BlockManager::plan_defrag() {
    std::vector<BlockMove> moves;

    // Strategy: pack active blocks per-request into contiguous ranges.
    // Group by request, assign each request a contiguous range of block IDs.

    // Collect requests sorted by earliest block ID (to minimize moves)
    struct ReqInfo {
        uint64_t req_id;
        int32_t first_block;
        int32_t count;
    };
    std::vector<ReqInfo> reqs;
    for (size_t i = 0; i < req_entries_.size(); ++i) {
        const auto& entry = req_entries_[i];
        if (entry.blocks.empty()) continue;
        const int32_t* blocks = entry.blocks.data();
        int32_t count = static_cast<int32_t>(entry.blocks.size());
        if (count == 0) continue;
        int32_t first = blocks[0];
        for (int32_t i = 1; i < count; ++i) {
            first = std::min(first, blocks[i]);
        }
        reqs.push_back({static_cast<uint64_t>(i), first, count});
    }
    std::sort(reqs.begin(), reqs.end(),
              [](const ReqInfo& a, const ReqInfo& b) { return a.first_block < b.first_block; });

    // Assign target ranges: request 0 gets [0..count0), request 1 gets [count0..count0+count1), etc.
    // Build the permutation: for each active block, what's its target position?
    std::vector<int32_t> perm(arena_.size(), -1);  // perm[old_id] = new_id
    int32_t next_dst = 0;

    for (const auto& ri : reqs) {
        const auto& entry = req_entries_[ri.req_id];
        const int32_t* blocks = entry.blocks.data();
        for (int32_t i = 0; i < static_cast<int32_t>(entry.blocks.size()); ++i) {
            perm[blocks[i]] = next_dst++;
        }
    }

    // Generate moves: only for blocks that aren't already in their target slot
    for (int32_t i = 0; i < arena_.size(); ++i) {
        if (perm[i] >= 0 && perm[i] != i) {
            moves.push_back({i, perm[i]});
        }
    }

    return moves;
}

void BlockManager::apply_defrag(const std::vector<BlockMove>& moves) {
    if (moves.empty()) return;
    // Defrag drops every free cached block without a spill and would leave
    // listed copies naming old block ids.
    if (host_on_) throw std::logic_error("apply_defrag: not supported with the host tier on");

    // Build the full permutation: perm[old_id] = new_id
    std::vector<int32_t> perm(arena_.size());
    std::iota(perm.begin(), perm.end(), 0);
    for (const auto& m : moves) {
        perm[m.src_block_id] = m.dst_block_id;
    }

    // Phase 1: Apply permutation to BlockMeta + hash_hi.
    // Use a snapshot of all metadata, then write into the new positions.
    std::vector<BlockMeta> snapshot(arena_.size());
    std::vector<uint64_t> snapshot_hash(arena_.size());
    for (int32_t i = 0; i < arena_.size(); ++i) {
        snapshot[i] = arena_[i];
        snapshot_hash[i] = block_hash_hi_[i];
    }
    // Track which slots are targets of the permutation
    std::vector<bool> is_dst(arena_.size(), false);
    for (int32_t src = 0; src < arena_.size(); ++src) {
        if (perm[src] != src) {
            is_dst[perm[src]] = true;
        }
    }
    // Also mark slots that stay in place and are active
    for (int32_t i = 0; i < arena_.size(); ++i) {
        if (perm[i] == i && snapshot[i].ref_cnt > 0) {
            is_dst[i] = true;
        }
    }

    // Apply the permutation from snapshot
    const std::vector<double> snapshot_crf(crf_log2_);
    const std::vector<int32_t> snapshot_depth(depth_);
    const std::vector<BlockSec> snapshot_sec(block_sec_);  // empty with KV tracking off
    if (kv_sec_on_) {
        // perm is not one-to-one: a free destination keeps perm[dst] == dst while its
        // source also maps to dst. The move overwrites the destination's bytes, so its
        // own entry is stale. Drop it, and the moved block's entry is the only one left
        // for that id (one entry per block).
        std::vector<bool> moved_into(arena_.size(), false);
        for (const auto& m : moves) moved_into[m.dst_block_id] = true;
        size_t kept = 0;
        for (size_t i = 0; i < reassign_.ids.size(); ++i) {
            const int32_t b = reassign_.ids[i];
            if (moved_into[b] && perm[b] == b) continue;
            reassign_.ids[kept] = perm[b];
            reassign_.old_ns[kept] = reassign_.old_ns[i];
            reassign_.new_ns[kept] = reassign_.new_ns[i];
            ++kept;
        }
        reassign_.ids.resize(kept);
        reassign_.old_ns.resize(kept);
        reassign_.new_ns.resize(kept);
    }
    for (int32_t src = 0; src < arena_.size(); ++src) {
        int32_t dst = perm[src];
        if (dst == src) continue;
        // The namespace and the never-written mark move with the block's bytes.
        if (kv_sec_on_) block_sec_[dst] = snapshot_sec[src];
        arena_[dst] = snapshot[src];
        arena_[dst].block_id = dst;
        block_hash_hi_[dst] = snapshot_hash[src];
        crf_log2_[dst] = snapshot_crf[src];
        depth_[dst] = snapshot_depth[src];
    }
    if (kv_sec_on_) {
        // Each listed id points back at its entry (the copies above moved stale indexes).
        for (auto& s : block_sec_) s.pos = -1;
        for (size_t i = 0; i < reassign_.ids.size(); ++i)
            block_sec_[reassign_.ids[i]].pos = static_cast<int32_t>(i);
    }

    // Clear slots that are vacated (were sources but are NOT destinations)
    for (int32_t i = 0; i < arena_.size(); ++i) {
        if (!is_dst[i]) {
            arena_[i].ref_cnt = 0;
            arena_[i].content_hash = 0;
            arena_[i].block_id = i;
            block_hash_hi_[i] = 0;
        }
    }

    // Phase 2: Update every request's block list
    for (auto& entry : req_entries_) {
        for (int32_t& b : entry.plane_blocks) b = perm[b];
        for (auto& t : entry.tail_blocks) t.first = perm[t.first];
        if (entry.blocks.empty()) continue;
        int32_t* blocks = entry.blocks.data();
        for (int32_t i = 0; i < static_cast<int32_t>(entry.blocks.size()); ++i) {
            blocks[i] = perm[blocks[i]];
        }
    }

    // Window planes follow their blocks.
    if (num_planes_ > 0) {
        std::vector<int32_t> moved(plane_of_.size(), -1);
        for (int32_t b = 0; b < static_cast<int32_t>(plane_of_.size()); ++b) {
            const int32_t p = plane_of_[b];
            if (p < 0) continue;
            moved[perm[b]] = p;
            plane_block_[p] = perm[b];
        }
        plane_of_.swap(moved);
    }

    // Phase 3: Rebuild free list from scratch.
    // The permutation in Phase 1 copied stale prev/next links into the new
    // BlockMeta slots, so the old intrusive chain is no longer walkable. Reset
    // the list to empty (re-seating the sentinels and the membership bitset),
    // then re-link every now-free block in ascending order. append_n rewrites
    // prev/next for each, so any stale links left in in-use blocks are inert.
    // Phase 4 drops every free block from the hash map, so under LRFU none of
    // them is reachable as a hit any more: all go to the list, none to the heap.
    free_list_.clear();
    cached_pool_.clear();

    std::vector<int32_t> new_free;
    for (int32_t i = 0; i < arena_.size(); ++i) {
        if (arena_[i].ref_cnt == 0) {
            new_free.push_back(i);
        }
    }
    if (!new_free.empty()) {
        free_list_.append_n(new_free.data(), static_cast<int32_t>(new_free.size()));
    }

    // Phase 4: Rebuild prefix cache
    if (enable_caching_) {
        hash_map_.clear();
        for (int32_t i = 0; i < arena_.size(); ++i) {
            if (arena_[i].content_hash != 0 && arena_[i].ref_cnt > 0) {
                hash_map_.insert(arena_[i].content_hash, block_hash_hi_[i], i);
            }
        }
    }

    // Phase 5: chain tree. Only held blocks stay cached (Phase 4), so keep the
    // links between held blocks, moved with the permutation, and cut the rest.
    if (tree_on()) {
        const std::vector<int32_t> old_parent(parent_);
        const std::vector<uint32_t> old_pgen(parent_gen_);
        const std::vector<uint32_t> old_gen(gen_);
        const int32_t n = arena_.size();
        for (int32_t b = 0; b < n; ++b) {
            parent_[b] = -1;
            nchild_[b] = 0;
            ++gen_[b];
        }
        for (int32_t src = 0; src < n; ++src) {
            if (snapshot[src].ref_cnt <= 0 || snapshot[src].content_hash == 0) continue;
            const int32_t op = old_parent[src];
            if (op < 0 || old_pgen[src] != old_gen[op] || snapshot[op].ref_cnt <= 0) continue;
            const int32_t d = perm[src], pd = perm[op];
            parent_[d] = pd;
            parent_gen_[d] = gen_[pd];
            ++nchild_[pd];
        }
        rebuild_trim_state();
    }
}

std::string BlockManager::debug_validate_block_refs() const {
    std::vector<int32_t> counted_ref(arena_.size(), 0);
    std::vector<int32_t> owner(arena_.size(), -1);
    for (int32_t req_idx = 0; req_idx < static_cast<int32_t>(req_entries_.size()); ++req_idx) {
        const auto& blocks = req_entries_[req_idx].blocks;
        for (int32_t bid : blocks) {
            if (bid < 0 || bid >= static_cast<int32_t>(arena_.size())) {
                return "req_idx=" + std::to_string(req_idx) +
                       " lists out-of-range block_id=" + std::to_string(bid);
            }
            if (counted_ref[bid] > 0 && owner[bid] != req_idx) {
                return "block_id=" + std::to_string(bid) +
                       " listed by BOTH req_idx=" + std::to_string(owner[bid]) +
                       " AND req_idx=" + std::to_string(req_idx) +
                       " simultaneously (double-claim)";
            }
            owner[bid] = req_idx;
            ++counted_ref[bid];
        }
    }
    if (!enable_caching_) {
        // No COW/sharing possible: every block's ref_cnt must equal EXACTLY
        // the number of requests (0 or 1) currently listing it.
        for (int32_t bid = 0; bid < static_cast<int32_t>(arena_.size()); ++bid) {
            if (arena_[bid].ref_cnt != counted_ref[bid]) {
                return "block_id=" + std::to_string(bid) + " ref_cnt=" +
                       std::to_string(arena_[bid].ref_cnt) + " but listed by " +
                       std::to_string(counted_ref[bid]) +
                       " request(s) (owner=" + std::to_string(owner[bid]) + ")";
            }
        }
    }
    return "";
}

// ===========================================================================
// V4 per-ratio compressed pool + window pool allocator implementations.
// ADDITIVE — does not touch any BlockManager method above.
// ===========================================================================

V4RatioPool::V4RatioPool(int32_t ratio, int32_t num_blocks, int32_t block_size,
                         int32_t num_layers)
    : ratio_(ratio),
      block_size_(block_size),
      num_layers_(num_layers),
      total_blocks_(num_blocks),
      free_count_(num_blocks) {
    free_stack_.reserve(num_blocks);
    for (int32_t i = 0; i < num_blocks; ++i) {
        free_stack_.push_back(num_blocks - 1 - i);  // push in reverse so 0 is on top
    }
    owners_.resize(num_blocks, {-1, -1});
}

V4RatioPool::AllocResult V4RatioPool::alloc(int32_t layer_idx_in_pool,
                                            int32_t n, int32_t* out_block_ids) {
    if (n <= 0) return {0, 0, true};
    if (free_count_ < n) return {0, 0, false};

    for (int32_t i = 0; i < n; ++i) {
        int32_t bid = free_stack_.back();
        free_stack_.pop_back();
        --free_count_;
        owners_[bid] = {layer_idx_in_pool, -1};  // seq_idx set by caller context
        out_block_ids[i] = bid;
    }
    return {0, n, true};
}

void V4RatioPool::free_request(int32_t layer_idx_in_pool, int32_t seq_idx) {
    // Walk all blocks and free those owned by (layer_idx_in_pool, seq_idx).
    for (int32_t bid = 0; bid < total_blocks_; ++bid) {
        if (owners_[bid].layer_idx == layer_idx_in_pool &&
            owners_[bid].seq_idx == seq_idx) {
            owners_[bid] = {-1, -1};
            free_stack_.push_back(bid);
            ++free_count_;
        }
    }
}

void V4RatioPool::free_blocks(const int32_t* block_ids, int32_t n) {
    for (int32_t i = 0; i < n; ++i) {
        int32_t bid = block_ids[i];
        if (bid < 0 || bid >= total_blocks_) continue;
        if (owners_[bid].layer_idx == -1) continue;  // already free
        owners_[bid] = {-1, -1};
        free_stack_.push_back(bid);
        ++free_count_;
    }
}

// --- V4WindowPoolAlloc ------------------------------------------------------

V4WindowPoolAlloc::V4WindowPoolAlloc(int32_t num_layers, int32_t window,
                                     int32_t block_size, int32_t max_seqs)
    : num_layers_(num_layers),
      window_(window),
      block_size_(block_size),
      max_seqs_(max_seqs),
      blocks_per_seq_per_layer_((window + block_size - 1) / block_size),
      total_blocks_(num_layers * max_seqs * ((window + block_size - 1) / block_size)) {
    allocated_.assign(num_layers * max_seqs, 0);
}

V4WindowPoolAlloc::AllocResult V4WindowPoolAlloc::alloc(
    int32_t layer_idx, int32_t seq_idx, int32_t* out_block_ids) {
    int32_t bps = blocks_per_seq_per_layer_;
    int32_t base = (layer_idx * max_seqs_ + seq_idx) * bps;
    int32_t slot = layer_idx * max_seqs_ + seq_idx;

    if (allocated_[slot]) {
        // Already allocated — return the same blocks (idempotent).
        for (int32_t i = 0; i < bps; ++i) out_block_ids[i] = base + i;
        return {0, 0, true};
    }

    allocated_[slot] = 1;
    for (int32_t i = 0; i < bps; ++i) out_block_ids[i] = base + i;
    return {0, bps, true};
}

void V4WindowPoolAlloc::free_request(int32_t layer_idx, int32_t seq_idx) {
    allocated_[layer_idx * max_seqs_ + seq_idx] = 0;
}

void V4WindowPoolAlloc::free_seq(int32_t seq_idx) {
    for (int32_t l = 0; l < num_layers_; ++l) {
        allocated_[l * max_seqs_ + seq_idx] = 0;
    }
}

int32_t V4WindowPoolAlloc::num_free_blocks() const {
    int32_t used = 0;
    for (uint8_t a : allocated_) used += a;
    return total_blocks_ - used;
}

} // namespace tnd
