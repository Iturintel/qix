#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "csrc/core/block_arena.h"
#include "csrc/core/host_tier.h"
#include "csrc/core/prefix_hash_map.h"
#include "csrc/core/scored_heap.h"

namespace tnd {

// Unified block manager: arena + free list + prefix hash map + per-request block tracking (CSR).
// Replaces vLLM's BlockPool, BlockHashToBlockMap, SingleTypeKVCacheManager.
class BlockManager {
public:
    BlockManager(int32_t num_blocks, int32_t block_size, int32_t max_num_seqs, bool enable_caching,
                 int32_t sliding_window = 0);

    struct AllocResult {
        int32_t num_cached;
        int32_t num_new;
        bool success;  // false = OOM
        int32_t num_restored = 0;  // host tier: blocks this call listed for a restore
    };

    // Copy-on-Write result for shared blocks.
    struct CowResult {
        int32_t old_block_id;  // source for GPU copy (-1 = no copy needed)
        int32_t new_block_id;  // destination (-1 = no copy or OOM)
    };

    // Block move for defragmentation.
    struct BlockMove {
        int32_t src_block_id;
        int32_t dst_block_id;
    };

    // Prefix-cache hit-rate counters (vLLM PrefixCacheStats). Updated by
    // find_longest_cache_hit; read via prefix_cache_stats().
    struct PrefixCacheStats {
        uint64_t queries = 0;  // total block-hash lookups attempted
        uint64_t hits = 0;     // block-hash lookups that resolved to a cached block
    };

    // Allocate slots for a request. Hash arrays are for prefix cache lookup.
    // out_block_ids receives the allocated block IDs (cached + new).
    // max_cached_blocks caps how many cached blocks the request attaches
    // (negative = every hit). A caller that will recompute the tokens of a
    // hit block passes the count of blocks it keeps, so the blocks it writes
    // are its own: a cached block has other readers and is never rewritten.
    // Window ring on: a request with no ring gets one on success; with no
    // free ring the call fails before touching any block.
    AllocResult allocate_slots(int32_t req_idx, int32_t num_computed,
                               int32_t num_needed,
                               const uint64_t* hash_lo, const uint64_t* hash_hi,
                               int32_t num_hashes, int32_t* out_block_ids,
                               int32_t max_cached_blocks = -1);

    // Free all blocks for a request.
    void free_request(int32_t req_idx);

    // LPM hold (SchedulerCore::set_lpm_hold): give req_idx a reference on the
    // longest cached prefix of the hash chain, as a prefix hit in
    // allocate_slots does, and nothing else. Only for a request that holds no
    // block. free_request ends the hold. Returns the blocks held; 0, with no
    // change, when the request already holds blocks, caching is off, the
    // sliding window is on, or nothing is cached.
    int32_t hold_prefix(int32_t req_idx, const uint64_t* hash_lo,
                        const uint64_t* hash_hi, int32_t num_hashes);

    // Stay set (SchedulerCore::set_kv_stay_set): a reference on blocks that
    // belongs to no request, so no allocation can evict them. pin_blocks adds
    // one reference per block (a free block leaves the free pool);
    // unpin_blocks drops it, the last block first, so a block whose count
    // reaches 0 returns to the free pool in the order free_request uses.
    // Neither counts a prefix hit.
    void pin_blocks(const int32_t* block_ids, int32_t n);
    void unpin_blocks(const int32_t* block_ids, int32_t n);

    // Cache completed full blocks (register their content hashes).
    void cache_full_blocks(int32_t req_idx, const uint64_t* hash_lo_chunk,
                           const uint64_t* hash_hi_chunk, int32_t start_index, int32_t n);

    // A forward that wrote this request's blocks failed (out of memory): drop
    // the hash of every block at position >= from_pos that the request holds
    // alone, so no later request finds content the failed step may have left
    // half written. A block another request also holds keeps its hash: it was
    // a prefix hit, and a recompute writes the same values into it. No host
    // spill (the content is not trusted). Returns the hashes dropped.
    // Part of forward out-of-memory recovery.
    int32_t forget_request_hashes(int32_t req_idx, int32_t from_pos);

    // Find longest prefix cache hit. Returns number of cached blocks found.
    int32_t find_longest_cache_hit(const uint64_t* hash_lo, const uint64_t* hash_hi,
                                   int32_t num_hashes, int32_t* out_cached_ids = nullptr) const;

    // Sliding-window cache hit (Gap 4). With sliding_window_ > 0 the live KV is
    // only the last max_blocks_per_window_ blocks, so a new request can match a
    // cached window even when its block 0 is NOT cached (it slid out). Returns
    // the length of the longest contiguous cached run that ENDS at the last
    // block (num_hashes-1) and lies within the window; out_cached_ids[0..ret)
    // receives those block ids in position order (run start -> end).
    int32_t find_longest_cache_hit_windowed(const uint64_t* hash_lo,
                                            const uint64_t* hash_hi,
                                            int32_t num_hashes,
                                            int32_t* out_cached_ids) const;

    // Number of leading blocks of the reference request (FCFS-first running
    // request) that are shared by ALL num_running_reqs running requests, i.e.
    // ref_cnt >= num_running_reqs. Walks the reference block list and stops at
    // the first non-common block. O(prefix_len). Mirrors vLLM's
    // get_num_common_prefix_blocks ref_cnt-threshold approach. Feeds cascade
    // attention (one shared-prefix pass + per-request tails).
    int32_t num_common_prefix_blocks(int32_t ref_req_idx,
                                     int32_t num_running_reqs) const;

    // Write block table row for a request directly into output buffer.
    void write_block_table_row(int32_t req_idx, int32_t* out_row,
                               int32_t max_blocks) const;

    // Get the list of block IDs for a request.
    const int32_t* get_request_blocks(int32_t req_idx, int32_t* out_count) const;

    // Fork: child shares parent's physical blocks (ref_cnt incremented).
    // Returns false if parent doesn't exist or child already exists, and
    // always while the window ring is on (see the window ring section).
    bool fork_request(int32_t parent_idx, int32_t child_idx);

    // Copy-on-Write: check if block at block_index needs copying before write.
    // If ref_cnt > 1, allocates a new block, updates the request's table,
    // and returns {old, new} so caller can GPU-copy KV data.
    // Returns {-1, -1} if no copy needed or OOM.
    CowResult cow_before_write(int32_t req_idx, int32_t block_index);

    // Plan defragmentation: returns moves needed to compact active blocks.
    // Does NOT move GPU data — caller must copy KV cache for each move.
    // After GPU copies, call apply_defrag() to update metadata.
    std::vector<BlockMove> plan_defrag();

    // Apply defrag metadata updates. Call AFTER GPU copies are complete.
    void apply_defrag(const std::vector<BlockMove>& moves);

    // Fragmentation score: 0.0 = perfect contiguity, 1.0 = maximally scattered.
    float fragmentation_score() const;

    int32_t num_free_blocks() const { return pool_free(); }

    // Grow the pool to new_num_blocks blocks (KV growth).
    // Call between steps, after the KV arenas
    // behind ids [num_total_blocks(), new_num_blocks) have memory. The new ids
    // are free and are taken before any free block that still holds a cached
    // prefix (FreeBlockList::grow). Live requests, ref counts and the prefix
    // hash map are untouched. Returns false, with no change, when
    // new_num_blocks <= num_total_blocks().
    bool grow(int32_t new_num_blocks);

    // A3.3 debug ground-truth check (2026-07-16 storm investigation): scans
    // every request's CSR block row and cross-checks against each block's
    // arena ref_cnt. With enable_caching_=false (no COW/sharing), each block
    // must be referenced by EXACTLY the number of live requests currently
    // listing it — any mismatch (double-claim, stale ref, or an orphaned
    // ref_cnt with no listing request) is real corruption, not a false
    // positive. Returns a human-readable description of the first violation
    // found, or an empty string if none. O(total blocks in use); call only
    // under a debug/storm-test build, not the hot path.
    std::string debug_validate_block_refs() const;
    int32_t num_total_blocks() const { return arena_.size(); }
    int32_t block_size() const { return block_size_; }
    bool caching_enabled() const { return enable_caching_; }

    // Prefix-cache statistics + runtime flush.
    const PrefixCacheStats& prefix_cache_stats() const { return stats_; }
    // Clear the prefix cache: drop every hash-map entry and zero the content
    // hash of every currently-free block, so a later identical request misses.
    // Live requests (ref_cnt > 0) keep their blocks and content hashes — only
    // the reuse path is reset (A/B benching, tenant rotation).
    void reset_prefix_cache();

    // Select the free-pool eviction policy. LRU (default) and NEWEST are
    // implemented in FreeBlockList; PRIORITY/LARGEST fall back to LRU (see
    // parse_eviction_policy). LRFU is below. Switching moves the free blocks
    // between the list and the LRFU heap; call it before serving.
    void set_eviction_policy(EvictionPolicy p);
    EvictionPolicy eviction_policy() const { return policy_; }

    // Parse a policy string ("lru"|"newest"|"lrfu"|"priority"|"largest");
    // unknown or not-yet-implemented values fail open to LRU.
    static EvictionPolicy parse_eviction_policy(const std::string& name);

    // ---- LRFU eviction ----
    //
    // Each cached block carries L = log2(crf), in half-lives, referenced to
    // step 0. crf ("combined recency and frequency") adds 2^(t / H) per hit at
    // step t; L is updated in the log domain only, so it stays finite on a
    // server that runs for ever. A free cached block is evicted lowest key first:
    //   key = L + log2(1 + 1/depth)     (the depth term only when depth is on)
    // depth = the block's index in its hash chain, from 1. A block cached at
    // step t starts at L = min(t / H, L of its parent block), so a child never
    // outranks its parent. Uncached free blocks go before every cached one.
    // The cached window planes keep their own LRU: ordering them all by this
    // key changed no hit in the replays (plan §6, step 0). Plane protect
    // (below) holds back only the plane at each free chain's end.
    //
    // Time is the scheduler step: SchedulerCore::schedule() calls tick() once.
    // H is in steps. H -> infinity tends to LFU, H -> 0 to LRU.
    void set_eviction_half_life(double steps);
    double eviction_half_life() const { return half_life_; }
    void set_eviction_depth(bool on);
    bool eviction_depth() const { return depth_term_; }
    void tick() { ++clock_; }
    int64_t clock() const { return clock_; }
    // L of a block (log2 crf in half-lives); meaningful only under LRFU for a
    // cached block.
    double block_log2_crf(int32_t block_id) const { return crf_log2_[block_id]; }
    // Chain index from 1 of a cached block; 0 when not known.
    int32_t block_depth(int32_t block_id) const { return depth_[block_id]; }
    // The LRFU eviction key of a block (L plus the depth term when on).
    double block_eviction_key(int32_t block_id) const;
    // True when block_id is free (held by no request), cached or not.
    bool is_free_block(int32_t block_id) const { return pool_contains(block_id); }
    // Score gate (SchedulerCore::set_score_gate): how many free blocks an
    // allocation can take without evicting a cached block whose key is at or
    // above `key_threshold`. Uncached free blocks always count; cached free
    // blocks count when their key is below the threshold. Under LRU the cached
    // free blocks sit in the list, not the heap, so every free block counts.
    int32_t num_free_below_key(double key_threshold) const {
        return free_list_.num_free() + cached_pool_.count_below(key_threshold);
    }
    // The clock in half-lives: the L a block hit now moves towards.
    double now_half_lives() const { return static_cast<double>(clock_) / half_life_; }
    bool lrfu_active() const { return policy_ == EvictionPolicy::LRFU && enable_caching_; }

    // ---- Plane trim: LRFU with window planes ----
    //
    // With window planes on, a prefix hit must end at a cached block that still
    // has its plane (window_plane_advance). A free cached block with no plane
    // on itself or on any cached block below it in its chain can never be the
    // end of a hit: it is dead weight. The chain is the tree of cached blocks,
    // each linked to the block before it in the request that cached it.
    //
    // Plane trim (LRFU only, window planes on):
    //  1. Dead weight leaves the cache as soon as it appears and joins the
    //     uncached free blocks, so it is reused before any scored block.
    //  2. Evicting the lowest-key block (a chain's deepest block, which then
    //     has a plane) leaves the blocks back to the previous plane of that
    //     chain dead; they follow at once. A trim always ends on a block that
    //     has its plane.
    // Plane protect (on top of plane trim):
    //  3. The plane on a free chain's deepest block, the plane that chain's
    //     hit ends at, is taken for another block only when no other cached
    //     plane is left. Such planes go lowest block key first.
    // Each event costs O(log n); a trim of s blocks costs O(s) once.
    // The tree is kept only under LRFU (or with chain-tree stats on), so LRU
    // pays nothing and its eviction order is unchanged. Set the policy before
    // serving: blocks cached before the tree starts have no known children,
    // and plane trim never drops them as dead weight.
    void set_eviction_plane_trim(bool on);
    bool eviction_plane_trim() const { return plane_trim_; }
    void set_eviction_plane_protect(bool on);
    bool eviction_plane_protect() const { return plane_protect_; }
    // Keep the chain tree under every policy, for dead_weight_blocks() under
    // LRU in benchmarks. Costs ~0.3 us per engine step at V4 sizes. Off by default.
    void set_chain_tree_stats(bool on);
    // Free cached blocks no hit can end at or pass through to a plane: no
    // plane on the block or on any cached block below it. O(blocks); for
    // tests and benchmarks, not the hot path. 0 when the chain tree is off
    // (window planes off, or neither LRFU nor chain-tree stats).
    int32_t dead_weight_blocks() const;

    BlockArena& arena() { return arena_; }
    const BlockArena& arena() const { return arena_; }

    // ---- Window planes ----
    //
    // A window plane holds one block's sliding-window K/V for every layer. The
    // model stores the planes; this class only decides which block has which
    // plane. A block holds its plane while it lies inside a running request's
    // window. After that, a full block's plane waits in an LRU of cached planes,
    // so a later prefix hit that ends at that block finds its window. A plane
    // leaves the LRU when another block needs it, or when its block is reused
    // for new content.
    //
    // Plane classes, on by default:
    // free_request marks the plane on the request's deepest cached block an
    // END plane. The conversation's next turn extends that prompt, so its hit
    // ends at that block. Every other cached plane is INTERIOR: a block a
    // prefill chunk or a decode moved past (about one per chunk and one per
    // block_size output tokens). take_plane takes the oldest interior plane
    // first and an end plane only when no interior one is left, oldest end
    // first. The plane of a reply block (or of the prompt's last full block)
    // is a tail plane and goes in the end class too, up to
    // set_plane_tail_blocks per request. Under LRFU with plane protect the chain tree decides the classes
    // instead (rule 3 below), and this marking is not used.
    //
    // num_planes == 0 (the default) turns all of this off. No call below then
    // changes anything, and every other path is untouched.
    void enable_window_planes(int32_t num_planes, int32_t window_tokens);
    bool window_planes_enabled() const {
        return num_planes_ > 0 && plane_kind_ == PlaneKind::kWindow;
    }

    // ---- Plane kinds ( P1) ----
    //
    // The plane pool serves one kind of plane, chosen when it is enabled:
    //  * kWindow (enable_window_planes): a plane holds one block's
    //    sliding-window K/V (DeepSeek-V4). Running requests hold planes
    //    (sync_window_planes).
    //  * kStateCheckpoint (enable_state_checkpoints): a plane holds a hybrid
    //    model's linear-attention state (Qwen3.5/3.6: conv window and
    //    recurrent state) as it stood after the last token of its block. No
    //    request holds one: checkpoint_block attaches a plane to the block a
    //    prompt chunk or a turn ended at, and the plane waits in the
    //    cached-plane LRU from that moment. sync_window_planes does nothing.
    // Both kinds share every other rule of this section, with no second
    // structure: a prefix hit is cut back to the last block that still has its
    // plane (window_plane_advance, resume_advance), and a block that is
    // evicted or reused for new content drops its plane in the same call
    // (drop_plane). This class only decides which block has which plane; the
    // model stores the state bytes and copies them (P2).
    enum class PlaneKind : uint8_t { kWindow = 0, kStateCheckpoint = 1 };
    PlaneKind plane_kind() const { return plane_kind_; }
    // Either kind on: a prefix hit must end at a block with a plane.
    bool planes_enabled() const { return num_planes_ > 0; }
    bool state_checkpoints_enabled() const {
        return num_planes_ > 0 && plane_kind_ == PlaneKind::kStateCheckpoint;
    }
    // num_planes == 0 turns planes off (as enable_window_planes(0, ...)).
    // With the host tier on, a cached checkpoint plane spills to a host plane
    // slot like a window plane (host_spill_plane). Three rules keep a restore
    // from reading a wrong state ( W5.4)
    //  * A plane attached this schedule is save-pending (plane_save_pending_):
    //    its bytes are written only when the step runs, so it is never copied
    //    out before take_host_copies (HostTierStats::plane_unsaved_skipped).
    //  * The scheduler attaches the step's save planes (hand_restore_planes_)
    //    before it hands the copy lists over, so a spill that a save caused is
    //    listed in the same step, ahead of the save (HostTierCopies rule 7).
    //  * prepare_async_restore refuses a hit whose last block has no plane on
    //    the GPU or on the host.
    void enable_state_checkpoints(int32_t num_planes);
    // Attach a checkpoint plane to the request's block that ends at token
    // `num_tokens`: the state the model saves into the returned plane is the
    // state after exactly `num_tokens` tokens. `num_tokens` must be a positive
    // multiple of block_size, from accepted tokens only (never a draft
    // position), and the block must be hashed (cache_full_blocks), or no later
    // hit can find it. `turn_end`: the checkpoint at the end of a turn, which
    // the conversation's next turn hits; with plane classes on it waits in the
    // end class and is recorded in the request's tail_blocks, so free_request
    // puts it in the request's end group and the next turn's admission retires
    // the group (retire_end_groups): the plane goes to the interior class and
    // its host copy to the reuse-first list. A block that already has its plane
    // keeps it (same tokens, same state) and returns it. With the host tier on,
    // a plane taken fresh is save-pending until take_host_copies.
    // Returns the plane id, or -1: checkpoints off, a bad request or position,
    // an unhashed block, or no plane free or cached (counted as starved).
    int32_t checkpoint_block(int32_t req_idx, int32_t num_tokens, bool turn_end = false);
    // Restore side. A request that hit a cached prefix starts at
    // `num_tokens` (the advance resume_advance returned, a positive multiple
    // of block_size). Returns the id of the checkpoint plane on the request's
    // block that ends there, and holds the plane for the request, so no other
    // request's allocation can take it before the model has copied the state
    // out of it. The model reads the bytes; this class only answers which
    // plane. Calling it again for the same block returns the same plane and
    // holds nothing more. Returns -1, holding nothing, when checkpoints are
    // off, the request or position is bad, the block is unhashed, or the block
    // has no plane (counted as a coverage miss: the hit was not cut back to a
    // checkpoint, or the plane was taken after the cut).
    int32_t restore_checkpoint(int32_t req_idx, int32_t num_tokens);
    // Give back the hold restore_checkpoint took, once the state is copied.
    // The plane returns to the cached-plane LRU, still attached to its block,
    // so a later request's hit on the same prefix restores it again. Without
    // this call free_request releases the hold. A no-op for a block the
    // request does not hold. Returns true when a hold was released.
    bool release_checkpoint(int32_t req_idx, int32_t num_tokens);
    // Detach checkpoint plane `plane` from its block and free it, unless a
    // request holds it. For a plane checkpoint_block attached whose copy may
    // never have run (a failed step): no later hit may restore it. Returns
    // true when the plane was freed. ``drop_host_copy``: also drop the host
    // tier's copy of the block's checkpoint (a restore that failed its token
    // check: the copy it came from holds the same wrong state, and every later
    // hit would restore it and rewind again; HostTierStats::plane_host_dropped_bad).
    bool drop_checkpoint_plane(int32_t plane, bool drop_host_copy = false);
    int32_t num_window_planes() const { return num_planes_; }
    int32_t window_tokens() const { return window_tokens_; }
    // The plane block_id holds, or -1.
    int32_t plane_of(int32_t block_id) const;
    // Plane classes on (default) or off (one LRU for every cached plane, the
    // rule before 2026-11-17; for A/B runs). Takes effect for planes cached
    // from now on.
    void set_plane_classes(bool on) { plane_classes_ = on; }
    bool plane_classes() const { return plane_classes_; }

    // Tail planes (plane classes only).
    // A turn's next prompt re-tokenizes the reply it got, and that often parts
    // from the generated tokens inside the reply: on 1x B300 j30 37-47 % of
    // the turn-2+ hits ended 1-5 blocks before the last full block. Such a hit
    // ends at a reply block whose plane a decode step released: an interior
    // plane before this rule, and interior planes go first. Under EP4 with
    // 2,048-row prompt steps (8x the chunk-end planes of 16,384-row steps) the
    // interior planes turned over within one turn and 321 of 840 j120 turns
    // hit nothing. Now the plane of a block at or past the prompt's last full
    // block (sync_window_planes' `prompt_tokens`) joins the end class when it
    // is released, at most `n` per request: the oldest of a request's tail
    // goes back to the interior LRU when it has more. 0 = the rule before
    // (only the deepest block's plane is an end plane).
    static constexpr int32_t kDefaultPlaneTailBlocks = 8;
    void set_plane_tail_blocks(int32_t n) { plane_tail_blocks_ = n > 0 ? n : 0; }
    int32_t plane_tail_blocks() const { return plane_tail_blocks_; }

    // Hold planes for the blocks a step of `num_new` tokens from position
    // `num_computed` reads and writes: the blocks overlapping positions
    // [num_computed - W + 1, num_computed - 1] (read now) and
    // [num_computed + num_new - W + 1, num_computed + num_new - 1] (written now,
    // read next step). Release this request's other holds into the LRU. Call
    // after allocate_slots has given the request blocks up to
    // num_computed + num_new. Returns false, with no change, when no plane is
    // free or cached (the pool is sized so this cannot happen).
    // `prompt_tokens` (> 0): the request's prompt length; a plane released for
    // a block at or past the prompt's last full block is a tail plane
    // (set_plane_tail_blocks). -1: no tail planes for this call.
    bool sync_window_planes(int32_t req_idx, int32_t num_computed, int32_t num_new,
                            int32_t prompt_tokens = -1);

    // End groups (plane classes; fix/retire-superseded-ends). A finished request's
    // end plane and its tail planes form one group: they serve that
    // conversation's NEXT turn only. Call after an admission has held its
    // window planes: every group with a plane on one of the request's blocks
    // has been passed by this turn's hit or prefill, so all its planes go back
    // to the interior LRU -- the ones on the request's blocks and the tails left
    // on the branch a re-tokenized reply parted from. O(the request's blocks),
    // once per admission. Without it every finished turn added up to 9 planes
    // to the end class and nothing took them out: on 4x B300 rep4 j120 (768
    // planes a copy, 30 sessions) the end class held 706-722 of 768 planes,
    // superseded turns among them, and take_plane took live end planes of
    // sessions that finished early (18 turn-8 requests cached 0 tokens).
    // Host tier on: the group's host plane copies move to the reuse-first
    // list too (see the host tier section, "Host plane reuse order").
    void retire_end_groups(int32_t req_idx);
    // On (default): retire_end_groups acts. Off: the rule before (for the
    // replay's before/after only).
    void set_retire_end_groups(bool on) { retire_groups_ = on; }

    // The largest block-aligned advance <= `advance` at which a prefix hit is
    // exact: 0, or one whose last block (by the hash chain) still has its plane.
    int32_t window_plane_advance(const uint64_t* hash_lo, const uint64_t* hash_hi,
                                 int32_t num_hashes, int32_t advance) const;

    // plane_of() of each block in the request's block-table row; -1 past its end.
    void write_plane_table_row(int32_t req_idx, int32_t* out_row, int32_t max_blocks) const;

    struct WindowPlaneStats {
        int32_t free = 0;        // attached to no block
        int32_t cached = 0;      // attached, held by no request (the LRU)
        int32_t held = 0;        // attached and held
        uint64_t evicted = 0;    // LRU planes taken for another block
        uint64_t coverage_misses = 0;  // a read block had no plane (must stay 0)
        uint64_t starved = 0;    // sync_window_planes found no plane
        int32_t protected_leaf = 0;  // cached planes on a free chain's deepest block (plane protect)
        uint64_t dead_trimmed = 0;   // cached blocks dropped as dead weight (plane trim)
        uint64_t trim_cuts = 0;      // scored blocks evicted under plane trim
        uint64_t trim_cut_blocks = 0;  // blocks those cuts freed, each cut's block included
        // End planes (or protected chain-end planes) taken for another block
        // while their block was still cached: each one is a conversation whose
        // next hit is cut back for want of a plane, not of a block. > 0 means
        // the plane count, not the pool, limits the prefix cache.
        uint64_t ends_taken = 0;
        int32_t cached_end = 0;  // cached end planes now (plane classes), tail planes included
        uint64_t tails_marked = 0;  // planes a short step released into the end class (tail planes)
        uint64_t groups_retired = 0;  // end groups a later turn's admission retired
    };
    WindowPlaneStats window_plane_stats() const;

    // ---- Window ring ----
    //
    // A model whose "window" layers attend only the last W tokens (gpt-oss:
    // 18 of 36 layers, W = 128) needs to store only those tokens for those
    // layers. The window ring gives each request a fixed run of R blocks for
    // the window layers' KV, separate from its full-context blocks and from
    // the V4 window planes above (neither is touched). The ring blocks have
    // their own id space [0, max_seqs * R): the model keeps a second, small KV
    // pool for the window layers, indexed by these ids.
    //
    // Layout. Ring r owns ring blocks [r * R, r * R + R). Logical block k of a
    // sequence (positions [k*B, k*B + B), B = block_size) lives in ring block
    // r * R + (k mod R), so token p is written at ring slot
    //   (r * R + (p / B) mod R) * B + p mod B.
    // The ring rotates by itself: logical block k reuses the ring block of
    // logical block k - R.
    //
    // Window. W counts the tokens a query sees, itself included: the query at
    // position q reads [q - W + 1, q] (gpt-oss: sink_window_left = 127).
    //
    // The bound. A step writes positions [c, c + n - 1] with n <= S
    // (max_step_tokens: 1 for decode, K + 1 for a speculative verify row).
    // Before the kernel reads, the ring must hold [c - W + 1, c + n - 1].
    //   R = ceil((W + S - 2) / B) + 1,  so  (R - 1) * B >= W + S - 2.
    // Writing logical block k reuses the block of k - R. The newest block the
    // step writes is k = (c + n - 1) / B, so k * B <= c + S - 1, and block
    // k - R ends at (k - R + 1) * B - 1 <= (c + S - 1) - (W + S - 2) - 1
    // = c - W: strictly before c - W + 1, the oldest token the step's first
    // query reads. No token a query of the step needs is overwritten. W + S - 1
    // tokens span at most ceil((W + S - 2) / B) + 1 blocks, so R is also the
    // fewest blocks that can hold them. W = 128, B = 16, S = 1: R = 9 (144
    // slots for a 128-token window; the first block holds up to 15 tokens the
    // kernel masks out).
    //
    // Visible tokens. For a step (c, n), L = c + n, the kernel sees the ring
    // from the start of the block holding c - W + 1 (clamped to 0) to L - 1:
    //   window_seq_len = L - floor(max(0, c - W + 1) / B) * B
    //                 <= W + n + B - 2  (= W + B - 1 for a decode row).
    // Its block-table row lists those blocks oldest first, at most R of them.
    //
    // Rows longer than S (prefill chunks). The ring cannot hold a whole chunk.
    // After the step it holds the newest R logical blocks; a token of the
    // chunk older than that gets slot -1 (no write, so two tokens of one step
    // never race for a slot), and the visible range starts no earlier than the
    // ring's oldest held block. That state is exact for the NEXT step. The
    // chunk's own early queries cannot read their window from the ring: the
    // attention side must take the chunk's K/V straight from the forward.
    //
    // Lifecycle. allocate_slots gives a request its ring the first time it
    // succeeds for that request, with valid_from = the num_computed it was
    // called with; free_request returns the ring (finish, abort, preempt all
    // go through it). No free ring: allocate_slots fails with no change, as on
    // a full block pool (window_ring_stats().starved counts it).
    //
    // Prefix-cache hits: the hit back-off. A hit starts the request at
    // num_computed > 0 with an EMPTY ring: the window layers' KV of the cached
    // prefix was never written into this ring. window_ring_valid_from()
    // returns that start and window_ring_complete() is false until the window
    // behind the next query lies at or after it.
    //
    // The scheduler refills the ring by starting the request earlier than its
    // hit (window_ring_resume): the last refill blocks of the hit are run
    // through the model again. Their window-layer KV goes into the ring. Their
    // full-layer KV is NOT written: the request still holds the cached blocks
    // of the whole hit, the full layers read them, and the batch assembler
    // gives every position before window_ring_refill_end() slot -1. A cached
    // block has other readers and is never rewritten.
    //
    // How far back. With the ring empty before c (the restart), a window
    // layer's output at position p is exact only when its window
    // [p - W + 1, p] lies at or after c. Window layer j (1-based, in layer
    // order) reads KV whose inputs passed through window layers 1..j-1, so its
    // KV is exact from c + (j - 1)(W - 1), and the model's output from
    // c + N(W - 1), N = number of window layers. Full layers widen nothing:
    // they read the cached full-layer KV of [0, hit end), which is exact. So
    // the ring is exact for every query after the hit end e (it reads
    // [e - W + 1, ...] in every window layer) when e - c >= N(W - 1):
    //   refill blocks = ceil(N * (W - 1) / B).
    // gpt-oss-120b: N = 18, W = 128, B = 16: ceil(18 * 127 / 16) = 143 blocks,
    // 2,288 tokens re-run per hit (1.1 % of a 200k-token prompt). One window
    // layer (N = 1): ceil(127 / 16) = 8 blocks. Re-running only the last
    // W - 1 tokens is exact for N = 1 and wrong for N > 1.
    //
    // window_layers = 0 (not given): the back-off is unknown and
    // window_ring_resume leaves a hit as it is; EngineCore::set_window_ring
    // refuses that with prefix caching on.
    //
    // fork_request returns false while the ring is on: a forked child would
    // need a GPU copy of its parent's ring, which nothing provides.
    //
    // With the ring off (the default) no path changes.
    void enable_window_ring(int32_t window_tokens, int32_t max_seqs, int32_t max_step_tokens = 1,
                            int32_t window_layers = 0);
    bool window_ring_enabled() const { return ring_blocks_ > 0; }
    int32_t window_ring_blocks() const { return ring_blocks_; }        // R
    int32_t window_ring_window() const { return ring_window_; }        // W
    int32_t window_ring_step_tokens() const { return ring_step_; }     // S
    int32_t window_ring_max_seqs() const { return ring_max_seqs_; }
    int32_t window_ring_layers() const { return ring_layers_; }        // N
    // Blocks of a hit re-run to refill the ring: ceil(N * (W - 1) / B), 0
    // with the ring off or N unknown.
    int32_t window_ring_refill_blocks() const { return ring_refill_blocks_; }
    // The fast-forward of a prefix hit, backed off by the refill: advance
    // (block-aligned) minus refill blocks * B, at least 0. Unchanged with the
    // ring off.
    int32_t window_ring_resume(int32_t advance) const;
    // End of the request's refill span: positions [valid_from, refill_end)
    // are re-run for the ring and their full-layer KV stays in the cached
    // blocks (slot -1). The leading hashed blocks the request held when it got
    // its ring, times B, and never below valid_from. 0 with no ring.
    int32_t window_ring_refill_end(int32_t req_idx) const;
    // Size of the ring id space: max_seqs * R.
    int32_t window_ring_pool_blocks() const { return ring_max_seqs_ * ring_blocks_; }
    int32_t window_ring_num_free() const { return static_cast<int32_t>(ring_free_.size()); }
    // The ring a request holds, or -1.
    int32_t window_ring_of(int32_t req_idx) const;
    // The first position whose window-layer KV this request's ring holds (the
    // num_computed of its admission), or -1 with no ring.
    int32_t window_ring_valid_from(int32_t req_idx) const;
    // Ring slot where position pos is written, or -1 with no ring / pos < 0.
    int32_t window_ring_slot(int32_t req_idx, int32_t pos) const;
    // Ring blocks of the request in logical order, oldest first, after
    // seq_len tokens: every block the ring holds, min(R, ceil(seq_len / B)).
    // Returns the count written to out_ids (room for R), -1 with no ring.
    int32_t window_ring_blocks_of(int32_t req_idx, int32_t seq_len, int32_t* out_ids) const;
    // Tokens of the window layers' KV the ring holds after seq_len tokens:
    // the positions in the ring's held blocks at or after valid_from. Equals
    // min(seq_len, held span) when valid_from is 0. -1 with no ring.
    int32_t window_ring_tokens(int32_t req_idx, int32_t seq_len) const;
    // True when the ring holds the whole window the query at num_computed
    // reads from earlier tokens ([max(0, num_computed - W + 1), num_computed)).
    // False after a prefix hit until that window passes valid_from, and with
    // no ring.
    bool window_ring_complete(int32_t req_idx, int32_t num_computed) const;
    // One batch row for a step of num_new tokens from num_computed:
    // out_row[0, R) gets the visible ring blocks oldest first, padded with 0;
    // out_slots[0, num_new) gets each new token's ring slot, -1 for a token
    // the ring no longer holds when the step ends (rows longer than S).
    // Returns window_seq_len (see "Visible tokens"), or -1 with no ring (then
    // out_row is zeroed and out_slots is all -1).
    int32_t write_window_ring_row(int32_t req_idx, int32_t num_computed, int32_t num_new,
                                  int32_t* out_row, int32_t* out_slots) const;

    struct WindowRingStats {
        int32_t free = 0;      // rings held by no request
        int32_t held = 0;      // rings held by a request
        uint64_t starved = 0;  // allocate_slots found no free ring
    };
    WindowRingStats window_ring_stats() const;

    // ---- Host tier ----
    //
    // A second copy of evicted cached blocks in pinned host RAM. This class
    // keeps the maps and names the copies; python/tnd/kv_host_tier.py runs
    // them (see HostTierCopies for the order it must keep).
    //
    //  * Spill: when a cached block leaves the GPU prefix map (any eviction
    //    path: LRU, LRFU, plane trim, copy-on-write), its hash moves to a host
    //    slot and (block, slot) goes on the spill list. If the hash is already
    //    on the host (the block was restored earlier, or a copy of the same
    //    content was spilled before), nothing is copied: a hash names one
    //    content (rule 3). No free slot: the least recently used slot is
    //    reused. Every slot pinned, or max_spill_per_step spills already
    //    listed: the block is dropped, as with the tier off. The runner
    //    copies any list length in staging-sized chunks, so the server passes
    //    a bound no step reaches.
    //  * Window planes: a cached plane that leaves its block (the block is
    //    evicted, or the plane LRU takes the plane) spills to a host plane
    //    slot, keyed by its block's hash. Planes have their own per-step
    //    bound, max_plane_spill_per_step (< 0: max_spill_per_step). A plane
    //    past it is dropped (plane_dropped_bound): its block can still spill,
    //    and no hit ends at that block, because resume_advance ends a hit
    //    only at a block whose plane is on the GPU or on the host.
    //    A LIVE reply plane is never spilled (plane_live_kept): the plane of a
    //    block holding reply tokens of a request that is still running, which
    //    sync_window_planes released as the window moved past it. No other
    //    request can hit a block whose hash covers this request's reply, and
    //    this conversation's next turn cannot come before the request ends,
    //    so no hit can end there while it runs. The mark clears when
    //    free_request releases the chain (finish, abort, preemption); a plane
    //    the LRU takes after that spills as before. 4x B300 EP4, lg4 c512
    //    (2026-11-24): every rank spilled ~400 such planes (2.1 GB) per 5.5 s
    //    and restored none.
    //  * State checkpoints (enable_state_checkpoints) use the same plane slots:
    //    the hit's last block is the only block whose plane a resume reads. A
    //    plane attached by checkpoint_block in this schedule() is save-pending
    //    and is not copied out (plane_unsaved_skipped). The turn-end plane joins
    //    its request's end group at free_request, so the next turn's admission
    //    retires its host copy as it does a window end plane's. This class
    //    only names the copies; python/tnd/kv_host_tier.py has no copy for a
    //    checkpoint plane yet (plan W5.4, python side), so serve.py still
    //    refuses the host tier with state checkpoints.
    //  * Plane classes decide where a plane's copy goes (plane classes on,
    //    plane protect not active). An end plane or a tail plane, the planes a
    //    finished conversation's next turn ends its hit at, takes any slot and
    //    joins the live list. An INTERIOR plane is copied only into a free or
    //    reuse-first slot, and goes to the reuse-first list itself
    //    (HostTierStats::plane_interior_copied); with only live slots left it
    //    is not copied (plane_interior_skipped). A returning turn does not end
    //    its hit at an interior plane, but a NEW conversation's hit on a shared
    //    prefix ends at the prefix's last block, whose plane is interior once
    //    a conversation ran past it. Before this rule every cached plane
    //    spilled into one plain LRU, and the interior ones overwrote the end
    //    planes a returning turn needed: a V4-architecture test checkpoint
    //    (2026-12-06, pool 384 blocks, 64 conversations, 81 host plane slots)
    //    spilled ~800 planes into the 81 slots, and ~40 of 64 turns from turn 3
    //    on hit only the 1,024-token shared prefix although their blocks were
    //    on the host (hit rate 0.630 with the tier, 0.853 without). With plane
    //    classes off, or under LRFU plane protect (the chain tree decides which
    //    planes are chain ends, and no end group exists), every cached plane
    //    spills as before.
    //  * Host plane reuse order: a free slot, else the oldest reuse-first
    //    slot, else the oldest live slot. The reuse-first list holds interior
    //    copies and the copies of retired end groups: when retire_end_groups
    //    retires a group (a later turn of that conversation was admitted past
    //    it), the host slots holding copies of the group's planes move there
    //    (HostSlotPool::demote). retire_end_groups finds them by the group tag
    //    (host_plane_group_) and, for a copy whose GPU plane is gone or was
    //    restored, by probing the host map with each block hash of the
    //    admitted request (O(the request's blocks), once per admission, only
    //    while some host slot carries a group). A tail plane taken while its
    //    request still ran spilled with no group; free_request tags its host
    //    copy with the request's new group (one probe per tail block).
    //  * A restored plane keeps its host copy: the hash names the same bytes on
    //    both sides (rule 3), so a later spill of that plane finds it present
    //    and copies nothing. An end-class spill moves the copy to the live list
    //    and into the plane's group (HostSlotPool::touch); an interior spill
    //    leaves it on its list. The restoring turn's admission retires the
    //    group, which moves the copy to the reuse-first list.
    //  * Restore: a prefix hit runs over blocks that are on the GPU or on the
    //    host (prefix_hit_blocks). allocate_slots gives each host block a GPU
    //    block, registers its hash in the GPU map as if the request had just
    //    computed it, and lists (slot, block). If the hit ends on a block whose
    //    plane is only on the host, that plane is restored into a GPU plane.
    //    When the GPU pool cannot give every block the admission needs, no
    //    restore is made and allocate_slots fails as it would without the tier.
    //
    // Copy lists collect until take_host_copies() hands them over. The
    // scheduler does that at the end of a schedule() that scheduled at least
    // one row, so the lists always travel with a batch that runs a forward;
    // spills made between steps (a finished request under LRFU plane trim)
    // ride with the next batch.
    //
    // num_host_slots == 0 turns the tier off: every path is unchanged.
    // num_host_planes < 0 means num_host_slots. Not allowed with the
    // sliding-window path (sliding_window > 0). Call before serving, with no
    // copy pending.
    void enable_host_tier(int32_t num_host_slots, int32_t max_spill_per_step,
                          int32_t num_host_planes = -1, int32_t max_plane_spill_per_step = -1);
    // What one restored block costs, as the runner measured it (the H2D copy
    // time per block, microseconds; 0 = not measured yet). The tier
    // measures; the scheduler's spill gate reads it. Admission does not
    // price a host-resident block with it yet.
    void set_host_restore_cost(double us_per_block) {
        host_restore_us_per_block_ = us_per_block > 0 ? us_per_block : 0.0;
    }
    double host_restore_cost() const { return host_restore_us_per_block_; }
    // The spill gate.
    // Closed: an evicted cached block (and its window plane) is dropped as
    // with the tier off, and host_spill_conversation lists nothing; a block
    // whose content is already on the host stays there, and the rotation
    // flush and restore cancellation still run. Open (the default) leaves the
    // tier as it was. SchedulerCore decides it (set_host_spill_gate).
    void set_host_spill_open(bool open) { host_spill_open_ = open; }
    bool host_spill_open() const { return host_spill_open_; }
    // Costs the gate prices a spill with, µs per block, 0 = not measured:
    //   spill cost: host time a spilled block adds on the step path, measured
    //     by the runner (KVHostTier.spill_cost_us);
    //   copy cost: one block over the host link, from the probe at start
    //     (serve.py measure_host_link_gbs), until a restore is timed;
    //   recompute floor: what recomputing a block costs at least, from the
    //     runner's decode-graph prices at start (serve.py decode_row_cost_us),
    //     for a path whose step-time fit is not fed.
    void set_host_spill_cost(double us_per_block) {
        host_spill_us_per_block_ = us_per_block > 0 ? us_per_block : 0.0;
    }
    double host_spill_cost() const { return host_spill_us_per_block_; }
    void set_host_copy_cost(double us_per_block) {
        host_copy_us_per_block_ = us_per_block > 0 ? us_per_block : 0.0;
    }
    double host_copy_cost() const { return host_copy_us_per_block_; }
    void set_host_recompute_floor(double us_per_block) {
        host_recompute_floor_us_ = us_per_block > 0 ? us_per_block : 0.0;
    }
    double host_recompute_floor() const { return host_recompute_floor_us_; }
    // True when a cached GPU block holds this content (the prefix map has it).
    bool gpu_cached(uint64_t lo, uint64_t hi) const { return gpu_block_of(lo, hi) >= 0; }
    bool host_tier_enabled() const { return host_on_; }
    // The leading blocks of the chain that are on the GPU or on the host, in
    // order, with no gap. find_longest_cache_hit(..., nullptr) when the tier is off.
    // gpu_blocks, when given, gets the leading blocks on the GPU alone (the
    // part of the hit before the first host block); the spill gate's return
    // check reads it (SchedulerCore, RequestState::demand_gpu_hit).
    int32_t prefix_hit_blocks(const uint64_t* hash_lo, const uint64_t* hash_hi,
                              int32_t num_hashes, int32_t* gpu_blocks = nullptr) const;
    // window_plane_advance, where a hit may also end at a block whose plane is
    // on the host. Equal to window_plane_advance when the tier is off.
    int32_t resume_advance(const uint64_t* hash_lo, const uint64_t* hash_hi,
                           int32_t num_hashes, int32_t advance) const;
    // Rotation: copy one conversation's cached blocks to the host while they
    // stay cached on the GPU. Call it when the scheduler rotates a conversation
    // out at a turn boundary, with its block chain (get_request_blocks) before
    // or after free_request; the blocks must not have been evicted in between.
    // Each full cached block whose content is not on the host yet takes a host
    // slot and goes on HostTierCopies::rotate_blocks / rotate_slots, and the
    // call adds one rotate_lens entry. Nothing leaves the GPU map: a later
    // hit still finds the blocks on the GPU, and a later eviction finds the
    // content on the host and copies nothing (spill_present). The lists ride
    // the next batch like every copy list, and the runner copies them between
    // steps. No per-step bound applies: the runner paces the copies.
    // Blocks, not window planes: a plane still spills when its block is
    // evicted. Returns the blocks listed; 0 with the tier off, and 0 with
    // window planes on (the copy would miss the planes; counted in
    // HostTierStats::rotate_skipped_planes). State checkpoints (Qwen3.5/3.6)
    // rotate: each listed block's unheld checkpoint plane goes on
    // spill_planes and stays on the GPU (HostTierStats::rotate_planes).
    int32_t host_spill_conversation(const int32_t* block_ids, int32_t n);
    // Move the copies listed since the last call into `out` (cleared first)
    // and release the host slots they pinned. The planes marked save-pending
    // since the last call are cleared too: this step's saves run after the
    // copies in `out`, so from the next schedule on their bytes are written.
    void take_host_copies(HostTierCopies& out);
    // The copies listed since the last take_host_copies (tests).
    const HostTierCopies& pending_host_copies() const { return host_copies_; }

    // Async detached restore-ahead helpers.
    // Read-only probe: true when resuming at `num_computed` needs at least one
    // host-tier block or window plane restore.
    bool host_needs_restore(int32_t req_idx, int32_t num_computed,
                            const uint64_t* hash_lo, const uint64_t* hash_hi,
                            int32_t num_hashes, int32_t* out_host_blocks = nullptr,
                            int32_t* out_host_planes = nullptr) const;
    // Reserve GPU hit blocks, newly popped GPU restore blocks (content_hash=0,
    // unindexed until commit_async_restore), and held GPU window planes; async-pin
    // source host slots; and populate `out_job` without touching host_copies_.restore_*.
    // Returns false with no state mutated if GPU blocks/planes are insufficient
    // or the host hit vanished. State checkpoints: also false when the hit's last
    // block has no checkpoint plane on the GPU or on the host (a job for it would
    // resume the request on a state nothing holds; counted as plane_restore_failed).
    bool prepare_async_restore(int32_t req_idx, uint64_t req_id, int32_t num_computed,
                               const uint64_t* hash_lo, const uint64_t* hash_hi,
                               int32_t num_hashes, PendingRestoreJob& out_job);
    // Finalize a completed async restore: unpin async host slots and register
    // the restored blocks' content hashes into hash_map_ (plus chain tree / LRFU).
    void commit_async_restore(int32_t req_idx, const uint64_t* hash_lo,
                              const uint64_t* hash_hi, int32_t num_hashes,
                              const PendingRestoreJob& job);
    // Clean up an aborted restoring request once its DMA completes: unpin async
    // host slots and free all reserved GPU blocks and held planes.
    void abort_async_restore(int32_t req_idx, const PendingRestoreJob& job);
    void note_restore_ahead_cap_wait() { ++host_stats_.restore_ahead_cap_waits; }
    int32_t num_request_blocks(int32_t req_idx) const {
        if (req_idx < 0 || static_cast<size_t>(req_idx) >= req_entries_.size()) return 0;
        return static_cast<int32_t>(req_entries_[req_idx].blocks.size());
    }

    // KV block tracking: the hook data KV_LIFECYCLE reads (D46 §3
    // "KV_LIFECYCLE (version 0)"). Off until enable_kv_sec(): the wiring turns it on only
    // when a KV_LIFECYCLE provider is loaded, so with no provider no list is built. On, it
    // only records. A **unit** is a KV block, a V4 window plane, or a window ring (one
    // request's run of R ring blocks, enable_window_ring). A **namespace** is the
    // request's full 64-bit tenant id; 0 is the no-tenant default and an ordinary
    // namespace. Each unit keeps the namespace of the content it last held. Every unit
    // handed to a request for new content is listed with its old and new namespace, the
    // same namespace or not: the provider decides which entries need work (D39 `always`
    // and `cross_tenant`). One exception: a unit that never held content (created with the
    // pool, or added by grow()) is not listed on its first hand-out. The class scrubs
    // nothing. Not tracked here: the V4 Python pools' own alloc sites.
    struct KvReassign {
        // Entry flag: a host-tier restore of this unit is in the copy lists that
        // take_host_copies() hands over next. That copy writes the unit (every pool
        // tensor of its index space, python/tnd/kv_host_tier.py) before the forward reads
        // it. A block's restore does not write the block's window plane: a plane is its
        // own unit with its own entry and its own flag.
        static constexpr uint8_t kRestorePending = 1;
        std::vector<int32_t> ids;        // popped blocks, each listed once
        std::vector<uint64_t> old_ns;    // namespace of the content the block held
        std::vector<uint64_t> new_ns;    // namespace of the request it now holds
        std::vector<uint8_t> flags;      // kRestorePending or 0
        // The same four columns for the window planes take_plane() handed over.
        std::vector<int32_t> plane_ids;
        std::vector<uint64_t> plane_old_ns;
        std::vector<uint64_t> plane_new_ns;
        std::vector<uint8_t> plane_flags;
        // The window rings allocate_slots() handed to a request. An id is a ring index r:
        // its memory is ring blocks [r * R, r * R + R), R = window_ring_blocks(). No flags
        // column: a ring is never restored from the host tier.
        std::vector<int32_t> ring_ids;
        std::vector<uint64_t> ring_old_ns;
        std::vector<uint64_t> ring_new_ns;
        bool empty() const { return ids.empty() && plane_ids.empty() && ring_ids.empty(); }
        void clear() {
            ids.clear(); old_ns.clear(); new_ns.clear(); flags.clear();
            plane_ids.clear(); plane_old_ns.clear(); plane_new_ns.clear(); plane_flags.clear();
            ring_ids.clear(); ring_old_ns.clear(); ring_new_ns.clear();
        }
    };
    // Turn tracking on. Once, at start, before the first request; never per step. Every
    // block and plane that holds nothing at that moment (no reference, no cached content)
    // is marked never-written. Called later, a block a request used and freed uncached is
    // marked never-written too, and its next hand-out is not listed: hence "at start".
    void enable_kv_sec();
    bool kv_sec_enabled() const { return kv_sec_on_; }
    // The namespace of the request in slot `req_idx`. free_request() resets the slot to
    // namespace 0, so the caller sets it for every placement: at admission, and again when
    // a preempted request is placed again. A slot left unset allocates in namespace 0.
    // No-op with tracking off.
    void set_slot_namespace(int32_t req_idx, uint64_t ns);
    // Move the units listed since the last call into `out` (cleared first). Nothing is
    // filtered. An entry whose host-tier restore is still listed carries kRestorePending,
    // so call this BEFORE take_host_copies() in the same step: after it, no entry carries
    // the flag (more work for the provider, nothing missed).
    void take_kv_reassign(KvReassign& out);
    // Which per-step lists schedule() hands over: bit 0 the host-tier copies, bit 1 the
    // reassigned units. One byte, so the hand-off stays one test.
    uint8_t step_lists() const { return step_lists_; }
    uint64_t block_namespace(int32_t block_id) const;           // tests
    uint64_t plane_namespace(int32_t plane) const;              // tests
    uint64_t ring_namespace(int32_t ring) const;                // tests
    bool block_never_written(int32_t block_id) const;           // tests
    const KvReassign& pending_kv_reassign() const { return reassign_; }  // tests
    HostTierStats host_tier_stats() const;
    // Cached hashes dropped so their block could be reused (F6): the reuse path
    // only, not settle()'s dead-weight trim (dead_trimmed_).
    uint64_t kv_evictions() const { return kv_evictions_; }
    const HostSlotPool& host_slots() const { return host_; }
    const HostSlotPool& host_plane_slots() const { return host_planes_; }

private:
    // Window-plane internals (see the public section).
    int32_t take_plane();                       // free, else the LRU's oldest; -1 if none
    void drop_plane(int32_t block_id);          // block reused: detach and free its plane
    bool hold_plane(int32_t block_id, bool must_exist, int32_t slot);
    // end: block_id is the deepest cached block of a request free_request
    // releases (plane classes).
    void release_plane(int32_t block_id, bool keep, bool end = false);
    // A request's oldest tail plane back to the interior LRU (set_plane_tail_blocks);
    // a no-op when the plane is gone, held, or no longer an end plane.
    void demote_tail_plane(int32_t block_id, uint64_t content_hash);
    // A cached plane (attached, held by no request) sits in the cold LRU or,
    // under plane protect, in leaf_planes_. These keep num_cached_planes_.
    // With plane classes (and protect not active), end planes also wait in
    // leaf_planes_, keyed by the order they were cached in.
    void plane_cache_insert(int32_t plane, bool end = false);
    void demote_group(int32_t group);  // the group's planes back to the interior LRU
    void leave_group(int32_t plane);   // the plane left its class another way
    void plane_cache_remove(int32_t plane);
    void lru_push_back(int32_t plane);          // the cold LRU list only
    void lru_remove(int32_t plane);

    int32_t num_planes_ = 0;
    PlaneKind plane_kind_ = PlaneKind::kWindow;
    int32_t window_tokens_ = 0;
    std::vector<int32_t> plane_of_;       // per block, -1 = none
    std::vector<int32_t> plane_block_;    // per plane, the block it is attached to, or -1
    std::vector<int32_t> plane_holds_;    // per plane, the requests holding it
    // per plane: taken on a coverage miss, so its window is incomplete; never cached
    std::vector<uint8_t> plane_tainted_;
    std::vector<int32_t> free_planes_;
    std::vector<int32_t> lru_prev_, lru_next_;  // over plane ids; index num_planes_ is the sentinel
    int32_t num_cached_planes_ = 0;
    uint64_t planes_evicted_ = 0;
    uint64_t plane_coverage_misses_ = 0;
    uint64_t plane_starved_ = 0;
    uint64_t ends_taken_ = 0;
    uint64_t tails_marked_ = 0;
    int32_t plane_tail_blocks_ = kDefaultPlaneTailBlocks;
    bool plane_classes_ = true;
    double end_seq_ = 0.0;      // plane classes: the key of the next end plane (oldest goes first)
    int32_t num_end_planes_ = 0;  // plane classes: end planes in leaf_planes_
    std::vector<uint8_t> plane_is_end_;  // per plane: in leaf_planes_ as an end plane (plane classes)
    // per plane: a live reply plane (see the host tier section): cached by
    // sync_window_planes for a block holding reply tokens of a request that
    // still runs. take_plane does not spill it; free_request of that chain,
    // and the plane leaving its block, clear it.
    std::vector<uint8_t> plane_live_reply_;
    std::vector<int32_t> plane_group_;   // per plane: its end group, or -1
    struct EndGroup {
        std::vector<int32_t> planes;
        int32_t live = 0;  // members still in it
        // Host plane slots holding a copy of one of its planes (host tier).
        // A slot is still a member while host_plane_group_[slot] names this
        // group; the list may hold stale entries. The group stays in
        // end_groups_ while live > 0 or host_live > 0, so its retirement
        // still finds its host copies after every GPU plane has left.
        std::vector<int32_t> host_slots;
        int32_t host_live = 0;
    };
    std::unordered_map<int32_t, EndGroup> end_groups_;
    int32_t next_group_ = 0;
    uint64_t groups_retired_ = 0;
    bool retire_groups_ = true;
    std::vector<int32_t> plane_scratch_;
    // State checkpoints with the host tier on: per plane, 1 from the
    // checkpoint_block that attached it until the next take_host_copies. The
    // plane holds the previous tenant's bytes until the step runs, so
    // host_spill_plane never copies it out meanwhile. The list names the marked
    // planes, so take_host_copies clears them without a scan.
    std::vector<uint8_t> plane_save_pending_;
    std::vector<int32_t> plane_save_pending_list_;
    void mark_plane_save_pending_(int32_t plane) {
        if (plane_save_pending_[plane]) return;
        plane_save_pending_[plane] = 1;
        plane_save_pending_list_.push_back(plane);
    }
    void clear_plane_save_pending_() {
        for (int32_t p : plane_save_pending_list_) plane_save_pending_[p] = 0;
        plane_save_pending_list_.clear();
    }

    // ---- Chain tree and plane trim (see the public section) ----
    // Kept while window planes and caching are on, under LRFU (or with
    // chain-tree stats); only LRFU with plane trim acts on it. Side arrays,
    // indexed by block id (BlockMeta stays 32 bytes). A link parent_[b] is
    // live while parent_gen_[b] == gen_[parent_[b]]: gen_ moves on when a
    // block leaves the cache, which cuts its children's links without
    // finding them.
    std::vector<int32_t> parent_;       // the block before b in the request that cached it, or -1
    std::vector<uint32_t> parent_gen_;  // gen_ of parent_[b] when the link was made
    std::vector<uint32_t> gen_;         // per block: moves on when the block leaves the cache
    std::vector<int32_t> nchild_;       // per block: cached blocks with a live link to it
    // nchild_ of a block already cached when the tree started: its children
    // are unknown, so it never counts as a chain end (never dropped, never protected).
    static constexpr int32_t kUnknownChildren = 1 << 29;
    ScoredHeap leaf_planes_;            // plane protect: planes on free chains' deepest blocks
    bool plane_trim_ = true;
    bool plane_protect_ = true;
    bool tree_stats_ = false;
    uint64_t dead_trimmed_ = 0;
    uint64_t kv_evictions_ = 0;
    uint64_t trim_cuts_ = 0;
    uint64_t trim_cut_blocks_ = 0;
    bool tree_on() const {
        return num_planes_ > 0 && enable_caching_ &&
               (policy_ == EvictionPolicy::LRFU || tree_stats_);
    }
    // Call after any change that can start the tree (policy, stats flag),
    // with tree_on() from before the change.
    void tree_transition(bool was_on);
    void reset_tree();
    bool trim_active() const {
        return plane_trim_ && policy_ == EvictionPolicy::LRFU && tree_on();
    }
    bool protect_active() const { return plane_protect_ && trim_active(); }
    int32_t live_parent(int32_t block_id) const;
    void tree_link(int32_t block_id, int32_t parent);
    int32_t tree_unlink(int32_t block_id);  // returns the parent whose count fell, or -1
    // block_id's state changed (freed, lost its plane or its last child):
    // drop it while it is dead weight and walk up; put its plane in its class.
    void settle(int32_t block_id);
    void reclassify_plane(int32_t block_id);
    // After a policy or flag change: put every cached plane in its class and
    // drop all dead weight. O(blocks + planes).
    void rebuild_trim_state();
    void resize_tree_arrays(int32_t num_blocks);

    // Drop a cached block's hash entry; returns the parent whose cached-child
    // count fell, or -1. maybe_evict_hash also settles that parent.
    int32_t drop_hash(int32_t block_id);

    // Evict a cached block's hash entry before reusing it.
    void maybe_evict_hash(int32_t block_id);

    // The free pool. Under LRU/NEWEST it is free_list_ alone, so these are
    // exactly the old free_list_ calls. Under LRFU, cached free blocks live in
    // cached_pool_ and uncached ones in free_list_.
    int32_t pool_free() const { return free_list_.num_free() + cached_pool_.size(); }
    bool pool_contains(int32_t block_id) const {
        return free_list_.contains(block_id) || cached_pool_.contains(block_id);
    }
    void pool_release(int32_t block_id);              // ref_cnt just reached 0
    void pool_take(int32_t block_id);                 // a hit takes it back
    int32_t pool_pop_n(int32_t n, int32_t* out_ids);  // blocks for new content
    // KV tracking, cold: the blocks in `ids` (or the window plane `plane`) now belong to
    // request slot `slot`. Relabels each unit and lists it once, unless it was never
    // written. Callers run these only with tracking on, and only once the pop is kept.
    void sec_note_pop(const int32_t* ids, int32_t n, int32_t slot);
    void sec_note_plane(int32_t plane, int32_t slot);
    void sec_note_ring(int32_t ring, int32_t slot);
    // LRFU: block_id's L takes one more hit at the current step.
    void lrfu_hit(int32_t block_id);
    void resize_lrfu_arrays(int32_t num_blocks);

    EvictionPolicy policy_ = EvictionPolicy::LRU;
    double half_life_ = 4096.0;     // LRFU half-life H, in scheduler steps
    bool depth_term_ = true;        // LRFU: add log2(1 + 1/depth) to the key
    int64_t clock_ = 0;             // scheduler steps (tick())
    std::vector<double> crf_log2_;  // per block: L = log2(crf), in half-lives
    std::vector<int32_t> depth_;    // per block: chain index from 1; 0 = unknown
    ScoredHeap cached_pool_;        // LRFU: cached blocks with ref_cnt 0

    // Touch blocks on prefix cache hit: increment ref_cnt, remove from free list.
    void touch(const int32_t* block_ids, int32_t n);

    // Append block IDs to a request's CSR entry.
    void append_blocks_to_request(int32_t req_idx, const int32_t* ids, int32_t n);

    BlockArena arena_;
    FreeBlockList free_list_;
    PrefixHashMap hash_map_;

    struct RequestEntry {
        std::vector<int32_t> blocks;
        std::vector<int32_t> plane_blocks;  // blocks whose window plane this request holds
        // Blocks whose plane it released as a tail plane, oldest first, with the
        // block's content hash then (a block reused since is not demoted).
        std::vector<std::pair<int32_t, uint64_t>> tail_blocks;
        int32_t ring = -1;                 // window ring held, or -1
        int32_t ring_valid_from = 0;        // first position the ring holds (admission num_computed)
        int32_t ring_refill_end = 0;        // full-layer KV of [valid_from, this) stays cached
    };
    std::vector<RequestEntry> req_entries_;

    // ---- Window ring internals (see the public section) ----
    int32_t ring_window_ = 0;    // W
    int32_t ring_step_ = 0;      // S
    int32_t ring_blocks_ = 0;    // R; 0 = ring off
    int32_t ring_max_seqs_ = 0;
    int32_t ring_layers_ = 0;          // N, window layers; 0 = not given
    int32_t ring_refill_blocks_ = 0;   // ceil(N * (W - 1) / B)
    std::vector<int32_t> ring_free_;  // free ring indices; back() is taken next
    uint64_t ring_starved_ = 0;
    // The request's ring, or -1 (bounds-checked).
    int32_t ring_index(int32_t req_idx) const;
    // First logical block the ring holds after seq_len tokens: the newest R.
    int32_t ring_hold_first_block(int32_t seq_len) const;

    // allocate_slots before the window ring: the full-class block allocation.
    AllocResult allocate_slots_full(int32_t req_idx, int32_t num_computed,
                                    int32_t num_needed,
                                    const uint64_t* hash_lo, const uint64_t* hash_hi,
                                    int32_t num_hashes, int32_t* out_block_ids,
                                    int32_t max_cached_blocks);

    int32_t block_size_;
    bool enable_caching_;
    int32_t sliding_window_;       // 0 = disabled; >0 = window size in tokens
    int32_t max_blocks_per_window_; // ceil(sliding_window / block_size)

    // Free blocks that have slid out of the attention window for a request.
    void evict_sliding_window(int32_t req_idx);

    // Side array: hash_hi per block (indexed by block_id).
    // Avoids repurposing BlockMeta::hash_bucket/kv_group_id for hash storage.
    std::vector<uint64_t> block_hash_hi_;

    // Prefix-cache hit-rate counters. mutable: incremented from the const
    // find_longest_cache_hit query path.
    mutable PrefixCacheStats stats_;

    // Scratch buffers (reused across calls)
    std::vector<int32_t> alloc_scratch_;

    // ---- Host tier internals (see the public section) ----
    bool host_on_ = false;
    // KV block tracking (enable_kv_sec). All vectors stay empty while it is off.
    // BlockSec is the side record of one unit (a block, a window plane or a window ring),
    // 16 bytes.
    struct BlockSec {
        static constexpr uint32_t kNeverWritten = 1;  // held no content since it was created
        uint64_t ns = 0;                 // namespace of the content the unit last held
        int32_t pos = -1;                // its index in reassign_, -1 = not listed
        uint32_t flags = kNeverWritten;
    };
    bool kv_sec_on_ = false;
    uint8_t step_lists_ = 0;          // bit 0 = host_on_, bit 1 = kv_sec_on_
    std::vector<BlockSec> block_sec_;  // one per block id
    std::vector<BlockSec> plane_sec_;  // one per window plane id
    std::vector<BlockSec> ring_sec_;   // one per window ring index
    std::vector<uint64_t> slot_ns_;    // namespace per request slot; grows on write
    KvReassign reassign_;              // listed since the last take_kv_reassign
    uint64_t slot_namespace_(int32_t slot) const {
        return slot >= 0 && slot < static_cast<int32_t>(slot_ns_.size()) ? slot_ns_[slot] : 0u;
    }
    void refresh_step_lists_() {
        step_lists_ = static_cast<uint8_t>((host_on_ ? 1u : 0u) | (kv_sec_on_ ? 2u : 0u));
    }
    int32_t host_max_spill_ = 0;
    int32_t host_max_plane_spill_ = 0;
    double host_restore_us_per_block_ = 0.0;
    bool host_spill_open_ = true;
    double host_spill_us_per_block_ = 0.0;
    double host_copy_us_per_block_ = 0.0;
    double host_recompute_floor_us_ = 0.0;
    HostSlotPool host_;          // block content hash -> host slot
    HostSlotPool host_planes_;   // block content hash -> host plane slot
    HostTierCopies host_copies_; // listed since the last take_host_copies
    mutable HostTierStats host_stats_;
    int32_t step_spills_ = 0;        // block spills in host_copies_
    int32_t step_plane_spills_ = 0;  // plane spills in host_copies_
    // Per GPU block / plane: 1 while a listed restore has not been handed over.
    // Its content is not on the GPU yet, so it must never be spilled.
    std::vector<uint8_t> restore_pending_;
    std::vector<uint8_t> plane_restore_pending_;
    // Per GPU block: 1 from host_spill_conversation until the block next loses
    // its hash. The runner may still hold its copy in a queue then, so that
    // drop lists the block in rotate_flush.
    std::vector<uint8_t> rotate_listed_;
    std::vector<int32_t> host_scratch_;  // per position of a hit: GPU block or ~slot
    // block_id leaves the GPU map: copy it (and its cached plane) to the host.
    void host_spill_block(int32_t block_id);
    // A cached plane leaves its block. `end`: it was in the end class (an end
    // or tail plane) when it left; `group`: its end group then, or -1. The
    // caller reads both before it clears the plane's class.
    void host_spill_plane(uint64_t lo, uint64_t hi, int32_t plane, bool end, int32_t group);
    // Plane classes decide which planes spill: on with plane classes, off when
    // they are off or when plane protect (LRFU) decides the classes instead.
    bool plane_spill_by_class() const { return plane_classes_ && !protect_active(); }
    // Host plane slot -> end group bookkeeping (see EndGroup::host_slots).
    void host_plane_tag(int32_t slot, int32_t group);
    void host_plane_untag(int32_t slot);
    void host_plane_groups_clear();  // every slot untagged (reset, re-enable)
    std::vector<int32_t> host_plane_group_;  // per host plane slot: its end group, or -1
    int32_t host_grouped_ = 0;               // host plane slots with a group
    std::vector<int32_t> host_scratch_slots_;  // free_request: host copies joining a new group
    // A block / plane with a listed restore gets a new owner before the copies
    // are handed over: remove that restore from the list.
    void cancel_block_restore(int32_t block_id);
    void cancel_plane_restore(int32_t plane);
    // allocate_slots, first allocation of a request: continue the hit past
    // the GPU run [0, gpu_run) up to the block that holds num_computed.
    // Returns the blocks appended (GPU hits further on, and restores).
    int32_t host_extend_hit(int32_t req_idx, int32_t num_computed, int32_t num_needed,
                            const uint64_t* hash_lo, const uint64_t* hash_hi,
                            int32_t num_hashes, int32_t gpu_run, int32_t* out_block_ids,
                            int32_t* num_restored);
    // Pin the host plane slots of the blocks a resume at num_computed reads the
    // window of, before anything in allocate_slots can spill a plane: every
    // spill takes a host plane slot, and with few slots the LRU one it takes
    // can be the resume block's. resume_advance chose num_computed because
    // that plane was on the host; unpinned, it could be gone by the time
    // host_restore_planes looks for it, and the first step would read a
    // window that is not stored (a coverage miss).
    void host_pin_resume_planes(int32_t num_computed, const uint64_t* hash_lo,
                                const uint64_t* hash_hi, int32_t num_hashes);
    // The blocks the next step reads the window of: give each its plane back
    // from the host when it has none on the GPU.
    void host_restore_planes(int32_t req_idx, int32_t num_computed,
                             const uint64_t* hash_lo, const uint64_t* hash_hi,
                             int32_t num_hashes);
    // A cached GPU block with the given hash, or -1.
    int32_t gpu_block_of(uint64_t lo, uint64_t hi) const {
        const int32_t b = hash_map_.find(lo, hi);
        if (b < 0 || arena_[b].content_hash != lo || block_hash_hi_[b] != hi) return -1;
        return b;
    }
};

// ===========================================================================
// DeepSeek-V4 per-ratio compressed KV pool allocator (wave 1 — ADDITIVE).
//
// These classes are completely separate from BlockManager above. They do NOT
// modify any existing symbol, method, or invariant of BlockManager. The
// GLM/DeepSeek-V2/V3 single-pool, prefix-cache, and sliding-window paths
// remain byte-identical.
//
// Reference: docs/models/reference/deepseek-v4-flash/model.py:473-474
//   kv_cache_size = window_size + (max_seq_len // ratio if ratio else 0)
//
// Prefix-cache invariant for compressed blocks:
//   A compressed block at index k covers exactly ratio*block_size contiguous
//   tokens [k*ratio*B, (k+1)*ratio*B). Reuse is legal only at committed
//   full-block boundaries. At ratio 4 the online compressor carries
//   cross-block kv_state (model.py:300-359), so a compressed block is NOT a
//   pure function of its own token window. Decision: STORE the state
//   alongside the block (store-vs-recompute → store). This means a compressed
//   block + its kv_state blob form an atomic reusable unit; partial reuse of
//   a compressed block without its state is illegal.
// ===========================================================================

// A single per-ratio pool: a free-list of blocks, each block covering
// ratio * block_size tokens. One V4RatioPool per distinct compression ratio
// (4 and 128). Multiple layers at the same ratio share the pool but are
// addressed by (layer_idx_in_pool, block_index).
class V4RatioPool {
public:
    // ratio: compression ratio (4 or 128)
    // num_blocks: total blocks in this pool
    // block_size: tokens per block (same as BlockManager::block_size)
    // num_layers: number of layers at this ratio (for per-layer addressing)
    V4RatioPool(int32_t ratio, int32_t num_blocks, int32_t block_size,
                int32_t num_layers);

    // Mirrors BlockManager::AllocResult for a uniform interface.
    struct AllocResult {
        int32_t num_cached;  // always 0 for compressed pools (no prefix cache yet)
        int32_t num_new;     // blocks actually allocated
        bool success;        // false = OOM
    };

    // Allocate n consecutive compressed blocks for a (layer, seq) pair.
    // out_block_ids receives the block IDs. Returns {0, n, true} on success,
    // {0, 0, false} on OOM.
    AllocResult alloc(int32_t layer_idx_in_pool, int32_t n, int32_t* out_block_ids);

    // Free all blocks for a (layer, seq) pair.
    void free_request(int32_t layer_idx_in_pool, int32_t seq_idx);

    // Free specific blocks by ID (for eviction / defrag support).
    void free_blocks(const int32_t* block_ids, int32_t n);

    int32_t num_free_blocks() const { return free_count_; }
    int32_t num_total_blocks() const { return total_blocks_; }
    int32_t ratio() const { return ratio_; }
    int32_t num_layers() const { return num_layers_; }

    // Per-block state: which (layer, seq) currently owns each block.
    // -1 means free. Used for free_request-by-seq and validation.
    struct BlockOwner {
        int32_t layer_idx;  // layer index within this pool
        int32_t seq_idx;    // sequence index (request index)
    };

private:
    int32_t ratio_;
    int32_t block_size_;
    int32_t num_layers_;
    int32_t total_blocks_;
    int32_t free_count_;

    // Free list: simple stack of free block IDs (no LRU needed for compressed
    // pools — compressed blocks are append-only within a sequence and freed
    // wholesale on request completion).
    std::vector<int32_t> free_stack_;

    // Per-block ownership for free_request lookup. Indexed by block_id.
    std::vector<BlockOwner> owners_;
};

// V4 window pool: fixed ceil(window / block_size) blocks per seq per layer.
// Ring semantics — blocks are reused in a circular manner (start_pos % window).
// The window pool has no prefix cache; it is a simple ring buffer per (layer, seq).
class V4WindowPoolAlloc {
public:
    V4WindowPoolAlloc(int32_t num_layers, int32_t window, int32_t block_size,
                      int32_t max_seqs);

    struct AllocResult {
        int32_t num_cached;
        int32_t num_new;
        bool success;
    };

    // Allocate the fixed window blocks for a (layer, seq) pair.
    // Idempotent: re-allocating an already-allocated (layer, seq) returns
    // the same blocks without consuming new ones.
    AllocResult alloc(int32_t layer_idx, int32_t seq_idx, int32_t* out_block_ids);

    // Free the window blocks for a (layer, seq) pair.
    void free_request(int32_t layer_idx, int32_t seq_idx);

    // Free all blocks for a sequence across all layers.
    void free_seq(int32_t seq_idx);

    int32_t blocks_per_seq_per_layer() const { return blocks_per_seq_per_layer_; }
    int32_t num_layers() const { return num_layers_; }
    int32_t num_free_blocks() const;

    // Total blocks managed = num_layers * max_seqs * blocks_per_seq_per_layer.
    int32_t num_total_blocks() const { return total_blocks_; }

private:
    int32_t num_layers_;
    int32_t window_;
    int32_t block_size_;
    int32_t max_seqs_;
    int32_t blocks_per_seq_per_layer_;
    int32_t total_blocks_;

    // Flat block arena: block_id = layer_idx * (max_seqs * bps) + seq_idx * bps + j
    // Each (layer, seq) owns a fixed contiguous run of blocks_per_seq_per_layer.
    // allocated_[(layer, seq)] = true if the run has been handed out.
    std::vector<uint8_t> allocated_;  // num_layers * max_seqs
};

} // namespace tnd
