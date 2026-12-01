// LRFU + depth eviction of the KV prefix cache.
//
// Three groups:
//   * ScoredHeap: order, lazy removal, compaction bound.
//   * BlockManager replays: cyclic sessions that do not fit the pool, abandoned
//     sessions, the prefix rule after random traffic, LRU unchanged, keys that
//     stay finite far past 1,000 half-lives.
//   * SchedulerCore replays with window planes (DeepSeek-V4's sliding window):
//     the 2026-11-10 DeepSeek-V4 multi-turn B200 workload at block
//     scale, hits per turn for LRU and LRFU (plan step 0 and step 1).
#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <memory>
#include <string>
#include <map>
#include <random>
#include <set>
#include <unordered_map>
#include <vector>

#include "csrc/core/block_manager.h"
#include "csrc/core/scheduler_core.h"
#include "csrc/core/prefix_hash_map.h"
#include "csrc/core/kv_demand.h"
#include "csrc/core/scored_heap.h"

namespace tnd {
namespace {

// ---------------------------------------------------------------------------
// ScoredHeap
// ---------------------------------------------------------------------------

TEST(ScoredHeapTest, PopsLowestKeyThenDeepestThenLowestId) {
    ScoredHeap h;
    h.resize(8);
    h.push(0, 2.0, 1);
    h.push(1, 1.0, 1);
    h.push(2, 1.0, 5);  // same key as 1, deeper: first
    h.push(3, 1.0, 5);  // same key and depth as 2, higher id: after 2
    h.push(4, 0.5, 0);
    EXPECT_EQ(h.size(), 5);
    EXPECT_EQ(h.pop_min(), 4);
    EXPECT_EQ(h.pop_min(), 2);
    EXPECT_EQ(h.pop_min(), 3);
    EXPECT_EQ(h.pop_min(), 1);
    EXPECT_EQ(h.pop_min(), 0);
    EXPECT_EQ(h.pop_min(), -1);
    EXPECT_TRUE(h.empty());
}

TEST(ScoredHeapTest, RemoveAndRekeyAreLazyButExact) {
    ScoredHeap h;
    h.resize(4);
    h.push(0, 1.0, 1);
    h.push(1, 2.0, 1);
    h.push(2, 3.0, 1);
    h.remove(0);
    EXPECT_FALSE(h.contains(0));
    h.push(2, 0.0, 1);  // re-key: 2 now goes first
    EXPECT_EQ(h.size(), 2);
    EXPECT_EQ(h.peek_min(), 2);
    EXPECT_EQ(h.pop_min(), 2);
    EXPECT_EQ(h.pop_min(), 1);
    EXPECT_EQ(h.pop_min(), -1);
}

TEST(ScoredHeapTest, DeadEntriesStayBounded) {
    ScoredHeap h;
    h.resize(16);
    for (int round = 0; round < 100000; ++round) {
        const int32_t id = round % 16;
        h.push(id, static_cast<double>(round % 7), round % 3);
        if (round % 5 == 0) h.remove((round * 7) % 16);
    }
    EXPECT_LE(h.heap_entries(), 2u * static_cast<size_t>(h.size()) + 1024u + 1u);
}

// ---------------------------------------------------------------------------
// BlockManager replays. A "session" is a hash chain; one turn allocates the
// whole chain (hits first), caches it, and frees it, as a request does.
// ---------------------------------------------------------------------------

constexpr int32_t kBs = 16;

struct Chain {
    std::vector<uint64_t> lo, hi;
};

// Chain of n blocks for session s: block i's hash covers blocks 0..i, so two
// sessions never share a block unless they share a prefix id.
Chain make_chain(uint64_t prefix_id, int32_t n) {
    Chain c;
    for (int32_t i = 0; i < n; ++i) {
        c.lo.push_back((prefix_id + 1) * 0x9E3779B97F4A7C15ull ^ (static_cast<uint64_t>(i) + 1) * 0xC2B2AE3D27D4EB4Full);
        c.hi.push_back(prefix_id * 1000003ull + static_cast<uint64_t>(i) + 1);
    }
    return c;
}

struct TurnResult {
    int32_t hit = 0;
    bool ok = false;
};

// One request over chain[0..n): allocate (hits first), cache, free. The hit
// is the scheduler's probe (find_longest_cache_hit before allocate_slots):
// allocate_slots reports num_cached = 0 once it has attached the cached run.
TurnResult run_turn(BlockManager& bm, int32_t req, const Chain& c, int32_t n) {
    std::vector<int32_t> out(static_cast<size_t>(n) + 4);
    TurnResult t;
    t.hit = bm.find_longest_cache_hit(c.lo.data(), c.hi.data(), n);
    const auto r = bm.allocate_slots(req, 0, n * kBs, c.lo.data(), c.hi.data(), n, out.data());
    t.ok = r.success;
    if (!r.success) {
        bm.free_request(req);
        return t;
    }
    bm.cache_full_blocks(req, c.lo.data(), c.hi.data(), 0, n);
    bm.free_request(req);
    return t;
}

// Cached positions of a chain, each looked up on its own (no prefix walk).
int32_t count_cached_individually(const BlockManager& bm, const Chain& c, int32_t n) {
    int32_t k = 0;
    for (int32_t i = 0; i < n; ++i)
        k += bm.find_longest_cache_hit(c.lo.data() + i, c.hi.data() + i, 1) > 0 ? 1 : 0;
    return k;
}

// Plane trim and plane protect default on; `trim` = false gives the LRFU of
// plan steps 0-2 ("old"), `protect` = false gives rules 1-2 without rule 3.
void use_lrfu(BlockManager& bm, double half_life, bool depth, bool trim = true, bool protect = true) {
    bm.set_eviction_plane_trim(trim);
    bm.set_eviction_plane_protect(protect);
    bm.set_eviction_policy(EvictionPolicy::LRFU);
    bm.set_eviction_half_life(half_life);
    bm.set_eviction_depth(depth);
}

// Stay set pins (BlockManager::pin_blocks / unpin_blocks):
// a pinned chain's free blocks leave the
// free pool under LRU and LRFU, survive any allocation, and return at unpin.
TEST(KvStayPin, PinnedChainSurvivesEveryAllocationAndReturnsAtUnpin) {
    for (bool lrfu : {false, true}) {
        BlockManager bm(8, kBs, 8, true);
        if (lrfu) use_lrfu(bm, 64.0, true);
        const Chain a = make_chain(1, 4), b = make_chain(2, 8);
        ASSERT_TRUE(run_turn(bm, 0, a, 4).ok);  // a cached, 4 blocks free-cached
        std::vector<int32_t> ids(4);
        ASSERT_EQ(bm.find_longest_cache_hit(a.lo.data(), a.hi.data(), 4, ids.data()), 4);
        bm.pin_blocks(ids.data(), 4);
        EXPECT_EQ(bm.num_free_blocks(), 4);
        bm.tick();
        EXPECT_FALSE(run_turn(bm, 1, b, 8).ok) << "8 blocks need a's pinned 4";
        EXPECT_TRUE(run_turn(bm, 1, b, 4).ok);  // takes the 4 unpinned blocks
        EXPECT_EQ(bm.find_longest_cache_hit(a.lo.data(), a.hi.data(), 4), 4) << "lrfu " << lrfu;
        bm.unpin_blocks(ids.data(), 4);
        EXPECT_EQ(bm.num_free_blocks(), 8);
        EXPECT_EQ(bm.find_longest_cache_hit(a.lo.data(), a.hi.data(), 4), 4) << "still cached, now evictable";
        bm.tick();
        EXPECT_TRUE(run_turn(bm, 1, b, 8).ok);
        EXPECT_EQ(bm.find_longest_cache_hit(a.lo.data(), a.hi.data(), 4), 0);
    }
}

// The plan's first gate: 3 sessions x 4 blocks cycle through a pool of 8.
// LRU evicts the whole oldest session, which is the next to return: no hits
// after round 1. LRFU + depth trims every session's tail and keeps hits.
TEST(KvEvictionReplay, ThreeSessionsFourBlocksPoolEight) {
    struct Arm { const char* name; bool lrfu; bool depth; };
    const Arm arms[] = {{"LRU", false, false}, {"LRFU", true, false}, {"LRFU+depth", true, true}};
    std::map<std::string, double> rate;
    for (const Arm& a : arms) {
        BlockManager bm(8, kBs, 8, true);
        if (a.lrfu) use_lrfu(bm, 64.0, a.depth);
        std::vector<Chain> chains;
        for (int s = 0; s < 3; ++s) chains.push_back(make_chain(static_cast<uint64_t>(s), 4));
        int32_t hit = 0, asked = 0;
        for (int round = 0; round < 10; ++round) {
            for (int s = 0; s < 3; ++s) {
                bm.tick();
                const TurnResult t = run_turn(bm, s, chains[s], 4);
                ASSERT_TRUE(t.ok) << a.name;
                if (round > 0) { hit += t.hit; asked += 4; }
            }
        }
        rate[a.name] = static_cast<double>(hit) / asked;
        std::printf("[replay 3x4/pool 8] %-11s hits after round 1: %d / %d = %.1f %%\n", a.name, hit,
                    asked, 100.0 * rate[a.name]);
        // F6: 3 sessions x 4 blocks in a pool of 8 reuse blocks, so cached
        // hashes are dropped for reuse; the counter must see them.
        EXPECT_GT(bm.kv_evictions(), 0u) << a.name;
    }
    EXPECT_EQ(rate["LRU"], 0.0);
    // pool / need = 8 / 12. Tail trimming leaves every session 2 of its 4 blocks.
    EXPECT_GE(rate["LRFU+depth"], 0.45);
}

struct CyclicResult {
    double hit_rate = 0;        // hit blocks / asked blocks, rounds 2..
    double ceiling = 0;         // what a cache of unlimited size would hit
    int64_t pool = 0, need = 0;
};

// S sessions in a cycle; each turn re-reads the session's chain and adds
// `grow` blocks. Turn 1 of each session is ~`base` blocks. Pool = frac x need,
// need = every session's final chain.
// One tick per turn, so a round of S sessions is S steps. abandon_every > 0:
// sessions with s % abandon_every == 0 stop after round 1 (need still counts
// them as if they went on). Hits count from round count_from (0-based).
CyclicResult cyclic_replay(int32_t sessions, int32_t rounds, int32_t base, int32_t grow, double frac,
                           bool lrfu, bool depth, double half_life, uint64_t seed,
                           int32_t abandon_every = 0, int32_t count_from = 1) {
    std::mt19937_64 rng(seed);
    std::vector<int32_t> len0(static_cast<size_t>(sessions));
    int64_t need = 0;
    for (int32_t s = 0; s < sessions; ++s) {
        len0[s] = base / 2 + static_cast<int32_t>(rng() % static_cast<uint64_t>(base));
        need += len0[s] + grow * (rounds - 1);
    }
    CyclicResult res;
    res.need = need;
    res.pool = std::max<int64_t>(static_cast<int64_t>(frac * static_cast<double>(need)), base * 2 + grow * rounds);
    BlockManager bm(static_cast<int32_t>(res.pool), kBs, sessions, true);
    if (lrfu) use_lrfu(bm, half_life, depth);
    std::vector<Chain> chains;
    for (int32_t s = 0; s < sessions; ++s)
        chains.push_back(make_chain(static_cast<uint64_t>(s), len0[s] + grow * rounds));
    int64_t hit = 0, asked = 0, ceiling = 0;
    for (int32_t r = 0; r < rounds; ++r) {
        for (int32_t s = 0; s < sessions; ++s) {
            const bool abandoned = abandon_every > 0 && s % abandon_every == 0;
            if (abandoned && r > 0) continue;
            bm.tick();
            const int32_t n = len0[s] + grow * r;
            const TurnResult t = run_turn(bm, s, chains[s], n);
            EXPECT_TRUE(t.ok);
            if (r >= std::max(count_from, 1)) {
                hit += t.hit;
                asked += n;
                ceiling += n - grow;
            }
        }
    }
    res.hit_rate = asked ? static_cast<double>(hit) / static_cast<double>(asked) : 0.0;
    res.ceiling = asked ? static_cast<double>(ceiling) / static_cast<double>(asked) : 0.0;
    return res;
}

// 64 sessions, pool = 60 % of what they need, one step per turn (a round =
// 64 steps). LRU hits nothing from round 2. LRFU without the depth term hits
// nothing either: recency still decides between sessions. LRFU + depth hits
// once H spans many rounds, because the depth term (log2(1 + 1/depth), 0.015
// at depth 96) must outweigh the recency gap between two sessions (up to one
// round / H).
TEST(KvEvictionReplay, SixtyFourSessionsCyclicPoolSixtyPercent) {
    const int32_t S = 64, R = 6, base = 96, grow = 4;
    const double frac = 0.6;
    const CyclicResult lru = cyclic_replay(S, R, base, grow, frac, false, false, 0, 7);
    std::printf("[replay 64 cyclic, pool %lld of %lld blocks, ceiling %.1f %%] LRU: %.1f %%\n",
                static_cast<long long>(lru.pool), static_cast<long long>(lru.need), 100 * lru.ceiling,
                100 * lru.hit_rate);
    EXPECT_LT(lru.hit_rate, 0.02);
    double prev = -1.0;
    for (double rounds_per_h : {0.25, 1.0, 4.0, 16.0, 64.0, 256.0}) {
        const double H = rounds_per_h * S;
        const CyclicResult nod = cyclic_replay(S, R, base, grow, frac, true, false, H, 7);
        const CyclicResult dep = cyclic_replay(S, R, base, grow, frac, true, true, H, 7);
        std::printf("[replay 64 cyclic] H = %6.2f rounds (%6.0f steps): LRFU %5.1f %%, LRFU+depth %5.1f %%\n",
                    rounds_per_h, H, 100 * nod.hit_rate, 100 * dep.hit_rate);
        EXPECT_LT(nod.hit_rate, 0.02) << "H=" << H;
        EXPECT_GE(dep.hit_rate, prev - 0.02) << "hits should not fall as H grows; H=" << H;
        prev = dep.hit_rate;
        if (rounds_per_h >= 64.0) EXPECT_GE(dep.hit_rate, 0.40) << "H=" << H;
    }
}

// Half the sessions stop after round 1 (pool = 60 % of what all 64 would
// need, so the active half fits). LRU holds the active sessions at the
// ceiling from round 3. LRFU + depth does so only with a short half-life: an
// abandoned block keeps its one round-1 hit, and the depth term gives its
// shallow blocks (+0.14 at depth 10) more than the few rounds / H of recency
// that separate them from an active session's newest tail block (one hit,
// depth ~100). With H = 64 rounds the abandoned blocks above depth ~24
// outrank active tails; with H = 256 rounds most of them do.
TEST(KvEvictionReplay, AbandonedSessionsLeaveFirst) {
    const int32_t S = 64, R = 6, base = 96, grow = 4;
    const CyclicResult lru = cyclic_replay(S, R, base, grow, 0.6, false, false, 0, 11, 2, 2);
    std::printf("[replay 64, half abandon after round 1, pool %lld of %lld, rounds 3-6, ceiling %.1f %%] LRU %.1f %%\n",
                static_cast<long long>(lru.pool), static_cast<long long>(lru.need), 100 * lru.ceiling,
                100 * lru.hit_rate);
    EXPECT_GE(lru.hit_rate, 0.95 * lru.ceiling);
    std::map<double, double> hit;
    for (double rounds_per_h : {4.0, 64.0, 256.0}) {
        const CyclicResult r = cyclic_replay(S, R, base, grow, 0.6, true, true, rounds_per_h * S, 11, 2, 2);
        hit[rounds_per_h] = r.hit_rate / r.ceiling;
        std::printf("[replay 64, half abandon] LRFU+depth H = %5.0f rounds: %.1f %%\n", rounds_per_h,
                    100 * r.hit_rate);
    }
    EXPECT_GE(hit[4.0], 0.95);
    EXPECT_GE(hit[64.0], 0.85);
    EXPECT_LE(hit[256.0], hit[64.0]);  // the cost grows with H
}

// The LFU side of a long half-life. Group A (32 sessions) runs 6 rounds and
// stops; group B (32 new sessions) then runs 6 rounds. The pool holds one
// group. A's blocks carry 6 hits; B's carry 1..6. B keeps its prefixes only
// once its blocks outrank A's: after about H x log2(6) steps, or once B has as
// many hits as A had. Prints B's hit rate by H; LRU is the reference.
TEST(KvEvictionReplay, WorkloadShiftShowsTheHalfLifeTradeOff) {
    const int32_t G = 32, R = 6, base = 96, grow = 4;
    auto run = [&](bool lrfu, double H) {
        std::mt19937_64 rng(13);
        std::vector<int32_t> len0(2 * G);
        int64_t need_b = 0;
        for (int32_t s = 0; s < 2 * G; ++s) {
            len0[s] = base / 2 + static_cast<int32_t>(rng() % static_cast<uint64_t>(base));
            if (s >= G) need_b += len0[s] + grow * (R - 1);
        }
        BlockManager bm(static_cast<int32_t>(need_b * 11 / 10), kBs, 2 * G, true);
        if (lrfu) use_lrfu(bm, H, true);
        std::vector<Chain> chains;
        for (int32_t s = 0; s < 2 * G; ++s) chains.push_back(make_chain(static_cast<uint64_t>(s), len0[s] + grow * R));
        int64_t hit = 0, asked = 0;
        for (int32_t phase = 0; phase < 2; ++phase) {
            for (int32_t r = 0; r < R; ++r) {
                for (int32_t s = phase * G; s < (phase + 1) * G; ++s) {
                    bm.tick();
                    const int32_t n = len0[s] + grow * r;
                    const TurnResult t = run_turn(bm, s, chains[s], n);
                    EXPECT_TRUE(t.ok);
                    if (phase == 1 && r > 0) { hit += t.hit; asked += n; }
                }
            }
        }
        return static_cast<double>(hit) / static_cast<double>(asked);
    };
    const double lru = run(false, 0);
    std::printf("[replay shift, pool = 110 %% of group B] group B rounds 2-6: LRU %.1f %%\n", 100 * lru);
    std::map<double, double> hit;
    for (double rounds_per_h : {1.0, 4.0, 64.0, 1e6}) {
        hit[rounds_per_h] = run(true, rounds_per_h * G);
        std::printf("[replay shift] LRFU+depth H = %8.0f rounds: %.1f %%\n", rounds_per_h, 100 * hit[rounds_per_h]);
    }
    EXPECT_GE(hit[1.0], 0.8 * lru);
    EXPECT_LT(hit[64.0], 0.5 * lru);  // the LFU side: group A's 6 hits hold the pool
}

// Prefix rule: after random traffic, every chain's cached blocks are a prefix
// of it (no cached block sits behind an evicted one), for LRFU with and
// without the depth term, over random half-lives.
TEST(KvEvictionReplay, PrefixRuleHoldsAfterRandomTraffic) {
    for (bool depth : {false, true}) {
        for (double H : {1.0, 8.0, 100.0, 1e6}) {
            std::mt19937_64 rng(static_cast<uint64_t>(H) * 31 + depth);
            const int32_t S = 40;
            BlockManager bm(300, kBs, S, true);
            use_lrfu(bm, H, depth);
            std::vector<Chain> chains;
            std::vector<int32_t> len(S);
            for (int32_t s = 0; s < S; ++s) {
                // Sessions 0..9 share session 0's first 6 blocks (a system prompt).
                chains.push_back(make_chain(static_cast<uint64_t>(s), 60));
                if (s > 0 && s < 10)
                    for (int i = 0; i < 6; ++i) { chains[s].lo[i] = chains[0].lo[i]; chains[s].hi[i] = chains[0].hi[i]; }
                len[s] = 8 + static_cast<int32_t>(rng() % 20);
            }
            for (int op = 0; op < 3000; ++op) {
                for (uint64_t k = rng() % 4; k > 0; --k) bm.tick();
                const int32_t s = static_cast<int32_t>(rng() % S);
                len[s] = std::min<int32_t>(60, len[s] + static_cast<int32_t>(rng() % 3));
                const TurnResult t = run_turn(bm, s, chains[s], len[s]);
                ASSERT_TRUE(t.ok);
                if (op % 50 == 0) {
                    for (int32_t q = 0; q < S; ++q) {
                        const int32_t prefix = bm.find_longest_cache_hit(chains[q].lo.data(), chains[q].hi.data(), 60);
                        const int32_t each = count_cached_individually(bm, chains[q], 60);
                        ASSERT_EQ(prefix, each) << "a cached block behind an evicted one: session " << q
                                                << " op " << op << " H=" << H << " depth=" << depth;
                    }
                }
            }
        }
    }
}

// L stays finite and keeps its order far past 1,000 half-lives (2^(t/H) would
// overflow a double after 1,024 half-lives; the log-domain update never forms it).
TEST(KvEvictionReplay, KeysStayFiniteFarPastAThousandHalfLives) {
    BlockManager bm(8, kBs, 4, true);
    use_lrfu(bm, 1.0, true);  // one half-life per step
    const Chain a = make_chain(1, 1), b = make_chain(2, 1), c = make_chain(3, 1);
    run_turn(bm, 0, a, 1);
    run_turn(bm, 1, b, 1);
    for (int64_t step = 0; step < 1000000; ++step) {
        bm.tick();
        if (step % 2 == 0) run_turn(bm, 0, a, 1);  // a: a hit every other step
        if (step == 999990) run_turn(bm, 1, b, 1);  // b: one hit near the end
    }
    run_turn(bm, 2, c, 1);  // c: cached now, one hit
    std::vector<int32_t> ids(1);
    bm.find_longest_cache_hit(a.lo.data(), a.hi.data(), 1, ids.data());
    const int32_t ba = ids[0];
    bm.find_longest_cache_hit(b.lo.data(), b.hi.data(), 1, ids.data());
    const int32_t bb = ids[0];
    bm.find_longest_cache_hit(c.lo.data(), c.hi.data(), 1, ids.data());
    const int32_t bc = ids[0];
    for (int32_t id : {ba, bb, bc}) {
        EXPECT_TRUE(std::isfinite(bm.block_log2_crf(id)));
        EXPECT_TRUE(std::isfinite(bm.block_eviction_key(id)));
        EXPECT_GT(bm.block_log2_crf(id), 999000.0);  // ~t/H
    }
    // c (hit now) > a (hit 2 steps ago, every 2 steps) > b (hit 10 half-lives ago).
    EXPECT_GT(bm.block_log2_crf(bc), bm.block_log2_crf(ba));
    EXPECT_GT(bm.block_log2_crf(ba), bm.block_log2_crf(bb));
    // a's hits 2, 4, 6 ... steps back sum to 2^-2 + 2^-4 + ... = 1/3 of a hit now.
    // a was hit at odd steps 1 .. 999,999 and the clock reads 1,000,000:
    // 2^-1 + 2^-3 + ... = 2/3 of a hit now.
    EXPECT_NEAR(bm.block_log2_crf(ba) - static_cast<double>(bm.clock()), std::log2(2.0 / 3.0), 1e-6);
    // 8 blocks: a, b, c cached and free, 5 uncached. Taking 6 takes the 5
    // uncached ones and then the lowest key, b.
    std::vector<int32_t> fresh(8);
    const auto r = bm.allocate_slots(3, 0, 6 * kBs, nullptr, nullptr, 0, fresh.data());
    ASSERT_TRUE(r.success);
    EXPECT_EQ(bm.find_longest_cache_hit(b.lo.data(), b.hi.data(), 1), 0);
    EXPECT_EQ(bm.find_longest_cache_hit(a.lo.data(), a.hi.data(), 1), 1);
    EXPECT_EQ(bm.find_longest_cache_hit(c.lo.data(), c.hi.data(), 1), 1);
}

// LRU is unchanged: the same random trace gives the same block ids as a
// reference LRU list (release order, tail first per request, hits removed).
// With window planes on and chain-tree stats on, the chain tree is kept under
// LRU too (for dead_weight_blocks); it must not change one block id.
TEST(KvEvictionReplay, LruAllocatesExactlyAsTheReferenceList) {
  for (int variant = 0; variant < 3; ++variant) {
    SCOPED_TRACE(variant == 0 ? "planes off" : variant == 1 ? "planes on" : "planes on, chain-tree stats on");
    const int32_t N = 120, S = 30;
    BlockManager bm(N, kBs, S, true);
    if (variant > 0) bm.enable_window_planes(64, kBs);
    if (variant > 1) bm.set_chain_tree_stats(true);
    std::list<int32_t> ref;  // free blocks, eviction front first
    for (int32_t b = 0; b < N; ++b) ref.push_back(b);
    std::map<std::pair<uint64_t, uint64_t>, int32_t> ref_cache;  // hash -> block
    std::vector<std::pair<uint64_t, uint64_t>> ref_hash_of(N, {0, 0});
    std::mt19937_64 rng(5);
    std::vector<Chain> chains;
    for (int32_t s = 0; s < S; ++s) chains.push_back(make_chain(static_cast<uint64_t>(s), 30));
    for (int op = 0; op < 4000; ++op) {
        bm.tick();
        const int32_t s = static_cast<int32_t>(rng() % S);
        const int32_t n = 2 + static_cast<int32_t>(rng() % 20);
        // Reference: hits = longest cached prefix.
        std::vector<int32_t> want;
        int32_t hits = 0;
        for (int32_t i = 0; i < n; ++i) {
            auto it = ref_cache.find({chains[s].lo[i], chains[s].hi[i]});
            if (it == ref_cache.end()) break;
            want.push_back(it->second);
            ref.remove(it->second);
            ++hits;
        }
        ASSERT_GE(static_cast<int32_t>(ref.size()), n - hits) << "every op frees its blocks, so the pool never runs dry";
        for (int32_t i = hits; i < n; ++i) {
            const int32_t b = ref.front();
            ref.pop_front();
            if (ref_hash_of[b].first != 0 || ref_hash_of[b].second != 0) ref_cache.erase(ref_hash_of[b]);
            ref_hash_of[b] = {0, 0};
            want.push_back(b);
        }
        std::vector<int32_t> out(static_cast<size_t>(n) + 4);
        ASSERT_EQ(bm.find_longest_cache_hit(chains[s].lo.data(), chains[s].hi.data(), n), hits) << "op " << op;
        const auto r = bm.allocate_slots(s, 0, n * kBs, chains[s].lo.data(), chains[s].hi.data(), n, out.data());
        ASSERT_TRUE(r.success);
        for (int32_t i = 0; i < n; ++i) ASSERT_EQ(out[i], want[i]) << "op " << op << " block " << i;
        bm.cache_full_blocks(s, chains[s].lo.data(), chains[s].hi.data(), 0, n);
        for (int32_t i = 0; i < n; ++i) {
            const auto h = std::make_pair(chains[s].lo[i], chains[s].hi[i]);
            if (!ref_cache.count(h)) { ref_cache[h] = want[i]; ref_hash_of[want[i]] = h; }
        }
        bm.free_request(s);
        for (int32_t i = n - 1; i >= 0; --i) ref.push_back(want[i]);
    }
  }
}

// ---------------------------------------------------------------------------
// SchedulerCore replays with window planes (plan step 0 and step 1).
//
// The 2026-11-10 B200 multi-turn workload, at block scale: S sessions, 6 turns,
// closed loop. Turn 1 is a prompt of 60-110 blocks; each later turn is the
// previous prompt + the 2-block reply + a 1-3-block follow-up. Prefill runs in
// 32-block chunks (4,096 tokens at block 128), so a prompt holds a window plane
// at each chunk end; decode passes a plane through every block. Window = one
// block, as on V4-Flash (--block-size 128 = the sliding window). Planes =
// 4 x max_num_seqs + 2 x max_num_seqs, serve.py's rule.
// ---------------------------------------------------------------------------

struct SimConfig {
    int32_t sessions = 64;
    int32_t turns = 6;
    int32_t prompt_blocks_min = 60, prompt_blocks_max = 110;
    int32_t reply_tokens = 2 * kBs;
    int32_t followup_min = kBs, followup_max = 3 * kBs;
    double pool_frac = 0.6;  // pool = frac x need (need = every session's last prompt + reply)
    int32_t max_num_seqs = 128;
    int32_t chunk = 32 * kBs;
    bool planes = true;
    bool lrfu = false;
    bool depth = true;
    double half_life = 256.0;
    bool trim = true;     // LRFU plane trim (rules 1-2)
    bool protect = true;  // LRFU plane protect (rule 3)
    int32_t abandon_every = 0;  // >0: sessions with s % abandon_every == 0 stop after turn 1
    int32_t num_planes = 0;           // 0 = 6 x max_num_seqs (serve.py's rule)
    int32_t shared_prefix_tokens = 0; // even sessions open with session 0's first tokens
    int32_t think_max = 0;            // >0: a session waits 0 .. think_max - 1 steps between turns
    int32_t check_every = 64;         // steps between hole and dead-weight checks
    // The next prompt carries the reply with its last N tokens re-tokenized
    // (other ids), as a chat template that re-reads the reply text can do:
    // the next hit then ends inside the reply, not at its last full block.
    int32_t reply_retokenized = 0;
    int32_t plane_tail = -1;          // BlockManager::set_plane_tail_blocks; -1 = its default
    uint64_t seed = 1105;
};

struct SimTurn {
    int64_t prompt = 0, cached = 0, reusable = 0;
    int32_t requests = 0;
};

struct SimResult {
    std::vector<SimTurn> turns;
    int64_t steps = 0;
    int32_t pool = 0;
    int64_t need = 0;
    BlockManager::WindowPlaneStats planes;
    bool stalled = false;
    int64_t holes = 0;  // checks that found a cached block behind an evicted one
    int64_t dead_max = 0;  // most dead-weight blocks seen at one check
    double dead_mean = 0;  // mean dead-weight blocks over the checks
};

int32_t tok(uint64_t a, uint64_t b, uint64_t c) {
    uint64_t x = a * 0x9E3779B97F4A7C15ull + b * 0xBF58476D1CE4E5B9ull + c * 0x94D049BB133111EBull + 1;
    x ^= x >> 31;
    x *= 0xD6E8FEB86659FD93ull;
    x ^= x >> 29;
    return static_cast<int32_t>(x & 0x3fffffff) + 1;
}

// Chains (one per session, its whole conversation so far) whose cached blocks
// are not a prefix: some block is cached while an earlier one is not.
template <typename Sessions>
int64_t count_holes(const BlockManager& bm, const Sessions& ss) {
    int64_t holes = 0;
    for (const auto& se : ss) {
        const int32_t n = static_cast<int32_t>(se.tokens.size()) / kBs;
        std::vector<uint64_t> lo(static_cast<size_t>(n) + 1), hi(static_cast<size_t>(n) + 1);
        BlockHasher h(kBs);
        const int32_t got = h.append_tokens(se.tokens.data(), n * kBs, lo.data(), hi.data());
        const int32_t prefix = bm.find_longest_cache_hit(lo.data(), hi.data(), got);
        int32_t each = 0;
        for (int32_t i = 0; i < got; ++i) each += bm.find_longest_cache_hit(lo.data() + i, hi.data() + i, 1);
        holes += prefix != each ? 1 : 0;
    }
    return holes;
}

SimResult run_multiturn(const SimConfig& c) {
    std::mt19937_64 rng(c.seed);
    struct Sess {
        std::vector<int32_t> tokens;
        int32_t turn = 0;
        int32_t prev_total = 0;
        bool done = false;
    };
    std::vector<Sess> ss(static_cast<size_t>(c.sessions));
    std::vector<std::vector<int32_t>> followups;  // [s * turns + t]
    int64_t need = 0;
    for (int32_t s = 0; s < c.sessions; ++s) {
        const int32_t blocks = c.prompt_blocks_min +
            static_cast<int32_t>(rng() % static_cast<uint64_t>(c.prompt_blocks_max - c.prompt_blocks_min + 1));
        const int32_t n = blocks * kBs + static_cast<int32_t>(rng() % kBs);
        for (int32_t i = 0; i < n; ++i) {
            const bool shared = s % 2 == 0 && i < c.shared_prefix_tokens;
            ss[s].tokens.push_back(tok(1, shared ? 0u : static_cast<uint64_t>(s), static_cast<uint64_t>(i)));
        }
        int64_t total = n + c.reply_tokens;
        const bool abandons = c.abandon_every > 0 && s % c.abandon_every == 0;
        for (int32_t t = 0; t < c.turns; ++t) {
            const int32_t f = c.followup_min +
                static_cast<int32_t>(rng() % static_cast<uint64_t>(c.followup_max - c.followup_min + 1));
            std::vector<int32_t> fu;
            for (int32_t i = 0; i < f; ++i) fu.push_back(tok(3, static_cast<uint64_t>(s * 64 + t), static_cast<uint64_t>(i)));
            followups.push_back(fu);
            if (t > 0 && !abandons) total += f + c.reply_tokens;
        }
        need += (total + kBs - 1) / kBs;
    }
    SimResult res;
    res.need = need;
    res.pool = static_cast<int32_t>(c.pool_frac * static_cast<double>(need));
    res.turns.assign(static_cast<size_t>(c.turns), SimTurn{});

    BlockManager bm(res.pool, kBs, c.max_num_seqs, true);
    if (c.planes) bm.enable_window_planes(c.num_planes > 0 ? c.num_planes : 6 * c.max_num_seqs, kBs);
    if (c.plane_tail >= 0) bm.set_plane_tail_blocks(c.plane_tail);
    if (c.lrfu) {
        use_lrfu(bm, c.half_life, c.depth, c.trim, c.protect);
    }
    SchedulerCore sched(bm, c.chunk + c.max_num_seqs, c.max_num_seqs, kBs, true, 1024);
    sched.set_prefill_step_budget(c.chunk);

    std::unordered_map<uint64_t, int32_t> session_of;
    std::set<uint64_t> admitted;
    uint64_t next_id = 1;
    auto submit = [&](int32_t s) {
        const uint64_t id = next_id++;
        session_of[id] = s;
        sched.add_request(id, ss[s].tokens.data(), static_cast<int32_t>(ss[s].tokens.size()), c.reply_tokens);
    };
    for (int32_t s = 0; s < c.sessions; ++s) submit(s);
    int32_t active = c.sessions;
    int32_t idle = 0;
    std::vector<uint64_t> ids;
    std::vector<int32_t> toks;
    std::unique_ptr<bool[]> fin(new bool[static_cast<size_t>(c.max_num_seqs)]);
    int64_t dead_checks = 0;
    std::vector<std::pair<int64_t, int32_t>> pending;  // (step it is due, session)
    while (active > 0) {
        for (size_t j = 0; j < pending.size();) {
            if (pending[j].first <= res.steps) {
                submit(pending[j].second);
                pending[j] = pending.back();
                pending.pop_back();
            } else {
                ++j;
            }
        }
        const ScheduleResult& r = sched.schedule();
        ++res.steps;
        if (r.num_scheduled == 0) {
            if (pending.empty() && ++idle > 1000) { res.stalled = true; break; }
            continue;
        }
        idle = 0;
        if (res.steps % c.check_every == 0) {
            res.holes += count_holes(bm, ss);
            const int64_t d = bm.dead_weight_blocks();
            res.dead_max = std::max(res.dead_max, d);
            res.dead_mean += static_cast<double>(d);
            ++dead_checks;
        }
        ids.assign(r.req_ids.begin(), r.req_ids.begin() + r.num_scheduled);
        toks.assign(static_cast<size_t>(r.num_scheduled), 0);
        for (int32_t i = 0; i < r.num_scheduled; ++i) {
            const uint64_t id = r.req_ids[i];
            const int32_t s = session_of[id];
            Sess& se = ss[s];
            if (r.is_new_request[i] && admitted.insert(id).second) {
                SimTurn& st = res.turns[static_cast<size_t>(se.turn)];
                const int64_t prompt = static_cast<int64_t>(se.tokens.size());
                st.prompt += prompt;
                st.cached += r.num_computed_tokens[i];
                st.reusable += se.turn > 0 ? std::min<int64_t>(prompt, se.prev_total) / kBs * kBs : 0;
                ++st.requests;
            }
            const RequestState& rq = sched.get_request(id);
            toks[i] = tok(2, static_cast<uint64_t>(s * 64 + se.turn), static_cast<uint64_t>(rq.num_output_tokens));
            fin[i] = false;
        }
        sched.update_from_output(ModelOutput{r.num_scheduled, ids.data(), nullptr, toks.data(), fin.get()});
        for (const FinishedRequestInfo& f : sched.drain_finished()) {
            const int32_t s = session_of[f.req_id];
            Sess& se = ss[s];
            for (int32_t k = 0; k < c.reply_tokens; ++k)
                se.tokens.push_back(tok(k < c.reply_tokens - c.reply_retokenized ? 2 : 4,
                                        static_cast<uint64_t>(s * 64 + se.turn), static_cast<uint64_t>(k)));
            se.prev_total = static_cast<int32_t>(se.tokens.size()) - 1;  // the last reply token is never computed
            ++se.turn;
            const bool abandons = c.abandon_every > 0 && s % c.abandon_every == 0;
            if (se.turn >= c.turns || (abandons && se.turn >= 1)) {
                se.done = true;
                --active;
                continue;
            }
            const auto& fu = followups[static_cast<size_t>(s * c.turns + se.turn)];
            se.tokens.insert(se.tokens.end(), fu.begin(), fu.end());
            if (c.think_max > 0) {
                pending.emplace_back(res.steps + static_cast<int64_t>(rng() % static_cast<uint64_t>(c.think_max)), s);
            } else {
                submit(s);
            }
        }
    }
    res.holes += count_holes(bm, ss);
    if (dead_checks > 0) res.dead_mean /= static_cast<double>(dead_checks);
    res.planes = bm.window_plane_stats();
    return res;
}

double rate(const SimTurn& t) { return t.prompt ? static_cast<double>(t.cached) / static_cast<double>(t.prompt) : 0.0; }

std::string describe(const SimConfig& c) {
    char buf[160];
    if (!c.lrfu) {
        std::snprintf(buf, sizeof buf, "LRU%s", c.planes ? " (planes LRU)" : " (no planes)");
    } else {
        std::snprintf(buf, sizeof buf, "LRFU%s H=%.0f%s%s", c.depth ? "+depth" : "", c.half_life,
                      !c.planes ? " (no planes)" : " (planes)",
                      !c.planes ? "" : !c.trim ? " old" : c.protect ? " trim+protect" : " trim");
    }
    return buf;
}

void print_row(const char* tag, const SimConfig& c, const SimResult& r) {
    std::printf("[%s] %-38s pool %5d/%5lld |", tag, describe(c).c_str(), r.pool, static_cast<long long>(r.need));
    int64_t p = 0, h = 0, u = 0;
    for (size_t t = 0; t < r.turns.size(); ++t) {
        std::printf(" t%zu %5.1f%%", t + 1, 100 * rate(r.turns[t]));
        if (t > 0) { p += r.turns[t].prompt; h += r.turns[t].cached; u += r.turns[t].reusable; }
    }
    std::printf(" | t2+ %5.1f%% of %5.1f%% | steps %lld | planes evicted %llu misses %llu | holes %lld"
                " | dead weight mean %.0f max %lld%s\n",
                p ? 100.0 * h / p : 0.0, p ? 100.0 * u / p : 0.0, static_cast<long long>(r.steps),
                static_cast<unsigned long long>(r.planes.evicted),
                static_cast<unsigned long long>(r.planes.coverage_misses), static_cast<long long>(r.holes),
                r.dead_mean, static_cast<long long>(r.dead_max), r.stalled ? " STALLED" : "");
}

double hits_after_turn1(const SimResult& r) {
    int64_t p = 0, h = 0;
    for (size_t t = 1; t < r.turns.size(); ++t) { p += r.turns[t].prompt; h += r.turns[t].cached; }
    return p ? static_cast<double>(h) / static_cast<double>(p) : 0.0;
}

// Runs every request in `ids` to its end (one sampled token per row per step,
// token = 7000 + output index). Returns each request's num_computed_tokens at
// its first admission (the cached_tokens the server reports).
std::map<uint64_t, int32_t> drive_to_end(SchedulerCore& sched, const std::set<uint64_t>& ids) {
    std::map<uint64_t, int32_t> first;
    std::set<uint64_t> left(ids);
    std::vector<uint64_t> rid;
    std::vector<int32_t> tk;
    bool fin[64] = {};
    for (int guard = 0; !left.empty() && guard < 10000; ++guard) {
        const ScheduleResult& r = sched.schedule();
        rid.assign(r.req_ids.begin(), r.req_ids.begin() + r.num_scheduled);
        tk.assign(static_cast<size_t>(r.num_scheduled), 0);
        for (int32_t i = 0; i < r.num_scheduled; ++i) {
            if (!first.count(r.req_ids[i])) first[r.req_ids[i]] = r.num_computed_tokens[i];
            tk[i] = 7000 + sched.get_request(r.req_ids[i]).num_output_tokens;
        }
        sched.update_from_output(ModelOutput{r.num_scheduled, rid.data(), nullptr, tk.data(), fin});
        for (const auto& f : sched.drain_finished()) left.erase(f.req_id);
    }
    EXPECT_TRUE(left.empty());
    return first;
}

// The hit the scheduler gives a request whose prompt starts with `tokens`
// (full blocks only): the cached run, cut back to its deepest block that still
// has its window plane. `run` (optional) receives the cached run in blocks.
int32_t probe_hit(const BlockManager& bm, const std::vector<int32_t>& tokens, int32_t* run = nullptr) {
    const int32_t n = static_cast<int32_t>(tokens.size()) / kBs;
    std::vector<uint64_t> lo(static_cast<size_t>(n) + 1), hi(static_cast<size_t>(n) + 1);
    BlockHasher h(kBs);
    const int32_t got = h.append_tokens(tokens.data(), n * kBs, lo.data(), hi.data());
    const int32_t r = bm.find_longest_cache_hit(lo.data(), hi.data(), got);
    if (run) *run = r;
    return bm.window_plane_advance(lo.data(), hi.data(), got, r * kBs);
}

std::vector<int32_t> seq_tokens(int32_t base, int32_t n) {
    std::vector<int32_t> t(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) t[i] = base + i;
    return t;
}

// The three LRFU arms of the plane-trim tests.
struct TrimArm {
    const char* name;
    bool trim, protect;
};
constexpr TrimArm kTrimArms[] = {{"old", false, false}, {"trim", true, false}, {"trim+protect", true, true}};

// Step 0 (the plan's first gate) and plane trim (rules 1-2). Session A: a
// 165-token prompt (10 full blocks + 5 tokens) prefilled in 4-block chunks, 4
// output tokens. Its window planes stay at the chunk ends (blocks 3, 7) and at
// its last full block (9). Session B then needs k more blocks than the
// uncached ones, so LRFU takes A's deepest blocks. When A returns, the hit
// runs to the deepest kept block that still has its plane, in every arm:
//   k = 0 -> 160 tokens, k = 1 -> 128, k = 3 -> 64, k = 5 -> 64, k = 7 -> 0.
// The old LRFU keeps the blocks between that plane and the cut cached: dead
// weight (k = 1: block 8; k = 3: 4-6; k = 5: 4; k = 7: 0-2), plus B's own tail
// behind its last plane. Plane trim drops them at the cut: A keeps exactly the
// blocks up to its last plane, and no dead weight is left.
TEST(KvEvictionSim, StepZeroTrimmedSessionHitsAtItsDeepestPlane) {
    struct Want { int32_t hit, kept_old, kept_trim, dead_old; };
    // dead_old = A's blocks behind its last plane + B's blocks behind its last plane.
    const std::map<int32_t, Want> expect = {
        {0, {160, 10, 10, 1}}, {1, {128, 9, 8, 3}}, {3, {64, 7, 4, 3}}, {5, {64, 5, 4, 3}}, {7, {0, 3, 0, 3}}};
    for (const TrimArm& arm : kTrimArms) {
        for (const auto& [k, want] : expect) {
            SCOPED_TRACE(std::string(arm.name) + " k=" + std::to_string(k));
            BlockManager bm(16, kBs, 8, true);
            bm.enable_window_planes(16, kBs);
            use_lrfu(bm, 1e6, true, arm.trim, arm.protect);
            SchedulerCore sched(bm, 64 + 8, 8, kBs, true, 64);
            sched.set_prefill_step_budget(64);
            const std::vector<int32_t> a = seq_tokens(100, 165);
            sched.add_request(1, a.data(), 165, 4);
            drive_to_end(sched, {1});
            // Request 1 has finished, so the scheduler no longer holds it: hash A's
            // 10 full blocks here. (get_request on a finished id reads past the map.)
            std::vector<uint64_t> a_lo(11), a_hi(11);
            BlockHasher a_hasher(kBs);
            ASSERT_EQ(a_hasher.append_tokens(a.data(), 10 * kBs, a_lo.data(), a_hi.data()), 10);
            for (int32_t b : {3, 7, 9}) {
                std::vector<int32_t> ids(16);
                ASSERT_EQ(bm.find_longest_cache_hit(a_lo.data(), a_hi.data(), 10, ids.data()), 10);
                EXPECT_GE(bm.plane_of(ids[b]), 0) << "block " << b << " should hold a plane";
            }
            // B: (6 + k) blocks; 6 uncached blocks are free, so A's deepest go.
            const std::vector<int32_t> bt = seq_tokens(900000, (6 + k) * kBs - 1);
            sched.add_request(2, bt.data(), static_cast<int32_t>(bt.size()), 1);
            drive_to_end(sched, {2});
            int32_t kept = 0;
            EXPECT_EQ(probe_hit(bm, a, &kept), want.hit);
            EXPECT_EQ(kept, arm.trim ? want.kept_trim : want.kept_old);
            EXPECT_EQ(bm.dead_weight_blocks(), arm.trim ? 0 : want.dead_old);
            // A returns: prompt + its 4 output tokens + a 10-token follow-up.
            std::vector<int32_t> a2(a);
            for (int32_t j = 0; j < 4; ++j) a2.push_back(7000 + j);
            for (int32_t j = 0; j < 10; ++j) a2.push_back(500 + j);
            sched.add_request(3, a2.data(), static_cast<int32_t>(a2.size()), 1);
            const auto first = drive_to_end(sched, {3});
            EXPECT_EQ(first.at(3), want.hit);
            EXPECT_EQ(bm.window_plane_stats().coverage_misses, 0u);
            if (arm.trim) EXPECT_EQ(bm.dead_weight_blocks(), 0);
        }
    }
}

// Rule 2: a trim takes whole segments. Sessions A then C, each 10 full blocks
// with planes at 3, 7, 9 (as above); B then needs 2 cached blocks. The old
// LRFU takes A's block 9, then C's block 9 (depth 10 keys below A's block 8 at
// depth 9): both A and C fall back to their plane at 7 and keep one block of
// dead weight each. Plane trim takes A's block 9, which leaves A's block 8
// dead, and takes that one next: C keeps its whole hit.
TEST(KvEvictionSim, PlaneTrimTakesOneSegmentNotOneBlockOfTwoChains) {
    const std::vector<int32_t> a = seq_tokens(100, 165), c = seq_tokens(300000, 165);
    for (const TrimArm& arm : kTrimArms) {
        SCOPED_TRACE(arm.name);
        BlockManager bm(24, kBs, 8, true);
        bm.enable_window_planes(16, kBs);
        use_lrfu(bm, 1e6, true, arm.trim, arm.protect);
        SchedulerCore sched(bm, 64 + 8, 8, kBs, true, 64);
        sched.set_prefill_step_budget(64);
        sched.add_request(1, a.data(), 165, 4);
        drive_to_end(sched, {1});
        sched.add_request(2, c.data(), 165, 4);
        drive_to_end(sched, {2});
        ASSERT_EQ(probe_hit(bm, a), 160);
        ASSERT_EQ(probe_hit(bm, c), 160);
        // 4 uncached blocks are free; B needs 6.
        const std::vector<int32_t> bt = seq_tokens(900000, 6 * kBs - 1);
        sched.add_request(3, bt.data(), static_cast<int32_t>(bt.size()), 1);
        drive_to_end(sched, {3});
        const int32_t hit_a = probe_hit(bm, a), hit_c = probe_hit(bm, c);
        std::printf("[segment trim] %-13s A %3d tokens, C %3d tokens, dead weight %d blocks\n", arm.name, hit_a,
                    hit_c, bm.dead_weight_blocks());
        EXPECT_EQ(hit_a, 128);
        EXPECT_EQ(hit_c, arm.trim ? 160 : 128);
        // old: A's block 8, C's block 8 and B's block 4 (behind B's plane at 3).
        EXPECT_EQ(bm.dead_weight_blocks(), arm.trim ? 0 : 3);
        EXPECT_EQ(bm.window_plane_stats().coverage_misses, 0u);
    }
}

// Rule 3: the plane each chain's hit ends at goes last. Sessions A then C as
// above (planes at 3, 7, 9 each), 7 planes in all, so 1 is free after them.
// B (16 blocks, 4 prefill chunks) needs 4 planes: the free one and 3 cached
// ones. The plane LRU gives it A's planes 3, 7 and 9, the oldest: A has no
// plane left and no hit. Plane protect keeps A's 9 and C's 9 (each chain's
// deepest block) while colder planes are left, and takes A's 3, A's 7 and
// C's 3: both A and C keep their whole hit. With trim on, A's planeless chain
// leaves the cache instead of staying as 10 blocks of dead weight.
TEST(KvEvictionSim, PlaneProtectKeepsEachChainsLastPlane) {
    const std::vector<int32_t> a = seq_tokens(100, 165), c = seq_tokens(300000, 165);
    for (const TrimArm& arm : kTrimArms) {
        SCOPED_TRACE(arm.name);
        BlockManager bm(64, kBs, 8, true);
        bm.enable_window_planes(7, kBs);
        // The plane LRU of this test is the one before plane classes
        // (2026-11-17); PlaneClassesKeepEveryIdleSessionsEndPlane covers them.
        bm.set_plane_classes(false);
        use_lrfu(bm, 1e6, true, arm.trim, arm.protect);
        SchedulerCore sched(bm, 64 + 8, 8, kBs, true, 64);
        sched.set_prefill_step_budget(64);
        sched.add_request(1, a.data(), 165, 4);
        drive_to_end(sched, {1});
        sched.add_request(2, c.data(), 165, 4);
        drive_to_end(sched, {2});
        ASSERT_EQ(probe_hit(bm, a), 160);
        ASSERT_EQ(probe_hit(bm, c), 160);
        ASSERT_EQ(bm.window_plane_stats().free, 1);
        ASSERT_EQ(bm.window_plane_stats().protected_leaf, arm.protect ? 2 : 0);
        const std::vector<int32_t> bt = seq_tokens(900000, 16 * kBs - 1);
        sched.add_request(3, bt.data(), static_cast<int32_t>(bt.size()), 1);
        drive_to_end(sched, {3});
        const auto st = bm.window_plane_stats();
        const int32_t hit_a = probe_hit(bm, a), hit_c = probe_hit(bm, c);
        std::printf("[plane protect] %-13s A %3d tokens, C %3d tokens, planes taken %llu, dead weight %d blocks\n",
                    arm.name, hit_a, hit_c, static_cast<unsigned long long>(st.evicted), bm.dead_weight_blocks());
        EXPECT_EQ(st.evicted, 3u);
        EXPECT_EQ(hit_a, arm.protect ? 160 : 0);
        EXPECT_EQ(hit_c, 160);
        // old: A's 10 blocks and B's blocks 12-14 (behind B's plane at 11).
        EXPECT_EQ(bm.dead_weight_blocks(), arm.trim ? 0 : 13);
        EXPECT_EQ(st.coverage_misses, 0u);
    }
}

// The 2026-11-17 2xB300 claim: "every block a cold prefill moves past gets a cached plane, so one cold
// long prefill pushes out every idle session's last plane". Eight idle sessions
// each hold three cached planes (blocks 3 and 7 at their 4-block chunk ends,
// block 9 their end), 24 in all; 28 planes, so 4 are free. Then one cold
// 1,025-token prompt (64 full blocks) runs in 4-block chunks, 1 output token.
//  * The claim's count is wrong: the prefill leaves 16 cached planes (its
//    chunk ends and its end), not one per block (64). It takes 17 planes over
//    its run: the 4 free ones and 13 cached ones.
//  * The mechanism is right under the one-LRU rule: the 13 oldest are every
//    plane of sessions 0-3 and session 4's block 3, so 4 of 8 lose their hit.
//  * Plane classes take interior planes first (the idle sessions' blocks 3
//    and 7): all 8 keep their whole hit. LRFU with plane protect also keeps all 8.
TEST(KvEvictionSim, PlaneClassesKeepEveryIdleSessionsEndPlane) {
    enum Arm { kLruFlat, kLruClasses, kLrfuProtect };
    for (Arm arm : {kLruFlat, kLruClasses, kLrfuProtect}) {
        SCOPED_TRACE(arm == kLruFlat ? "LRU, one plane LRU" : arm == kLruClasses ? "LRU, plane classes"
                                                                                  : "LRFU, plane protect");
        BlockManager bm(256, kBs, 16, true);
        bm.enable_window_planes(28, kBs);
        bm.set_plane_classes(arm != kLruFlat);
        if (arm == kLrfuProtect) use_lrfu(bm, 1e6, true);
        SchedulerCore sched(bm, 64 + 16, 16, kBs, true, 256);
        sched.set_prefill_step_budget(64);
        std::vector<std::vector<int32_t>> idle;
        for (int32_t k = 0; k < 8; ++k) {
            idle.push_back(seq_tokens(100000 * (k + 1), 165));
            sched.add_request(static_cast<uint64_t>(k + 1), idle.back().data(), 165, 2);
            drive_to_end(sched, {static_cast<uint64_t>(k + 1)});
        }
        for (const auto& t : idle) ASSERT_EQ(probe_hit(bm, t), 160);
        const auto before = bm.window_plane_stats();
        ASSERT_EQ(before.cached, 24);
        ASSERT_EQ(before.free, 4);
        const std::vector<int32_t> cold = seq_tokens(5000000, 64 * kBs + 1);
        sched.add_request(100, cold.data(), static_cast<int32_t>(cold.size()), 1);
        drive_to_end(sched, {100});
        const auto after = bm.window_plane_stats();
        int32_t still = 0;
        for (const auto& t : idle) still += probe_hit(bm, t) == 160 ? 1 : 0;
        std::printf("[cold prefill vs idle planes] arm %d: planes taken %llu, cached %d -> %d, "
                    "idle sessions still hitting %d / 8, end planes taken %llu\n",
                    static_cast<int>(arm), static_cast<unsigned long long>(after.evicted), before.cached,
                    after.cached, still, static_cast<unsigned long long>(after.ends_taken));
        EXPECT_EQ(after.evicted, 13u);
        EXPECT_EQ(after.cached, 27) << "24 - 13 taken + 16 the prefill left";
        EXPECT_EQ(still, arm == kLruFlat ? 4 : 8);
        // The one-LRU rule never marks an end plane, so it counts none taken.
        EXPECT_EQ(after.ends_taken, 0u);
        EXPECT_EQ(after.coverage_misses, 0u);
    }
}

// The 64-session multi-turn replay with window planes: LRU keeps no prefix;
// LRFU + depth with a long half-life keeps ~40 % of every prompt (old), and
// plane trim takes back what the planes cost: 41.6 % -> 47.2 %, against 47.5 %
// with no planes at all (plan §6.1).
TEST(KvEvictionSim, MultiTurnSixtyFourSessionsWithPlanes) {
    SimConfig c;
    const SimResult lru = run_multiturn(c);
    print_row("S=64 ", c, lru);
    EXPECT_FALSE(lru.stalled);
    EXPECT_LT(hits_after_turn1(lru), 0.02);
    EXPECT_EQ(lru.planes.coverage_misses, 0u);
    c.lrfu = true;
    c.half_life = 16384;
    std::map<std::string, double> hit;
    for (const TrimArm& arm : kTrimArms) {
        c.trim = arm.trim;
        c.protect = arm.protect;
        const SimResult r = run_multiturn(c);
        print_row("S=64 ", c, r);
        hit[arm.name] = hits_after_turn1(r);
        EXPECT_FALSE(r.stalled) << arm.name;
        EXPECT_EQ(r.planes.coverage_misses, 0u) << arm.name;
        // The prefix rule in a replay whose blocks are cached across many
        // steps (prefill chunks, then decode): no cached block behind an
        // evicted one.
        EXPECT_EQ(r.holes, 0) << arm.name;
        if (arm.trim) EXPECT_EQ(r.dead_max, 0) << arm.name;
    }
    EXPECT_GE(hit["old"], 0.35);
    EXPECT_GE(hit["trim"], hit["old"] + 0.04);
    EXPECT_GE(hit["trim+protect"], hit["old"] + 0.04);
}

// A request fast-forwarded at a step that then did not admit it holds its hit
// blocks but not their planes. Before the re-check in SchedulerCore::schedule
// this 128-session replay attended 4 windows that were gone (coverage misses).
TEST(KvEvictionSim, NoCoverageMissWhenAnAdmissionWaitsAfterItsFastForward) {
    SimConfig c;
    c.sessions = 128;
    c.lrfu = true;
    c.half_life = 4096;
    const SimResult r = run_multiturn(c);
    print_row("S=128", c, r);
    EXPECT_FALSE(r.stalled);
    EXPECT_EQ(r.planes.coverage_misses, 0u);
}

// The chain tree is kept only under LRFU. Blocks cached under LRU have no
// known children, so switching to LRFU with a warm cache drops none of them
// as dead weight and counts none as dead weight; later traffic stays exact.
TEST(KvEvictionSim, SwitchToLrfuWithAWarmCacheDropsNothing) {
    const std::vector<int32_t> a = seq_tokens(100, 165);
    BlockManager bm(24, kBs, 8, true);
    bm.enable_window_planes(16, kBs);
    SchedulerCore sched(bm, 64 + 8, 8, kBs, true, 64);
    sched.set_prefill_step_budget(64);
    sched.add_request(1, a.data(), 165, 4);
    drive_to_end(sched, {1});
    int32_t run = 0;
    ASSERT_EQ(probe_hit(bm, a, &run), 160);
    ASSERT_EQ(run, 10);
    EXPECT_EQ(bm.dead_weight_blocks(), 0);  // LRU: no tree, nothing counted
    use_lrfu(bm, 1e6, true);                // trim + protect on
    EXPECT_EQ(probe_hit(bm, a, &run), 160);
    EXPECT_EQ(run, 10);
    EXPECT_EQ(bm.dead_weight_blocks(), 0);
    EXPECT_EQ(bm.window_plane_stats().dead_trimmed, 0u);
    // New traffic under LRFU: a session that fills the pool, then A returns.
    const std::vector<int32_t> bt = seq_tokens(900000, 18 * kBs - 1);
    sched.add_request(2, bt.data(), static_cast<int32_t>(bt.size()), 1);
    drive_to_end(sched, {2});
    std::vector<int32_t> a2(a);
    for (int32_t j = 0; j < 4; ++j) a2.push_back(7000 + j);
    for (int32_t j = 0; j < 10; ++j) a2.push_back(500 + j);
    sched.add_request(3, a2.data(), static_cast<int32_t>(a2.size()), 1);
    drive_to_end(sched, {3});
    EXPECT_EQ(bm.window_plane_stats().coverage_misses, 0u);
    struct One { std::vector<int32_t> tokens; };
    EXPECT_EQ(count_holes(bm, std::vector<One>{{a2}, {bt}}), 0);
}

// Plane trim under random traffic: half the sessions share a 5-block system
// prompt, random think times, pools at 30-80 % of need, 4 planes per session
// (so the plane LRU takes cached planes all the time), small prefill chunks
// (more chunk-end planes), the three LRFU arms. At every check: no cached
// block behind an evicted one, no window read without its plane, no stall;
// with trim on, no dead weight cached.
TEST(KvEvictionSim, PlaneTrimInvariantsUnderRandomTraffic) {
    int runs = 0;
    for (uint64_t seed : {11u, 12u, 13u, 14u}) {
        for (const TrimArm& arm : kTrimArms) {
            std::mt19937_64 rng(seed);
            SimConfig c;
            c.seed = seed;
            c.sessions = 24;
            c.turns = 5;
            c.prompt_blocks_min = 20;
            c.prompt_blocks_max = 70;
            c.chunk = 8 * kBs;
            c.max_num_seqs = 32;
            c.num_planes = 4 * c.sessions + 8;
            c.shared_prefix_tokens = 5 * kBs + 3;
            c.think_max = seed % 2 ? 200 : 0;
            c.pool_frac = 0.3 + 0.1 * static_cast<double>(rng() % 6);
            c.half_life = rng() % 2 ? 256.0 : 4096.0;
            c.check_every = 4;
            c.lrfu = true;
            c.trim = arm.trim;
            c.protect = arm.protect;
            const SimResult r = run_multiturn(c);
            print_row("rand ", c, r);
            EXPECT_FALSE(r.stalled) << "seed " << seed;
            EXPECT_EQ(r.holes, 0) << "seed " << seed;
            if (arm.trim) EXPECT_EQ(r.dead_max, 0) << "seed " << seed;
            EXPECT_EQ(r.planes.coverage_misses, 0u) << "seed " << seed;
            EXPECT_LE(r.planes.protected_leaf, r.planes.cached) << "seed " << seed;
            EXPECT_GT(r.planes.evicted, 0u) << "seed " << seed << ": the planes should be scarce";
            ++runs;
        }
    }
    EXPECT_EQ(runs, 12);
}

// Block-manager cost under pressure (plan §4): the 64-session cyclic replay
// at 60 % of need, 30 rounds, timed per block a turn asks for (a hit touched
// or a block taken from the pool, plus its cache and free). Disabled in CI.
TEST(KvEvictionReplay, DISABLED_ReportCostPerBlock) {
    for (int rep = 0; rep < 3; ++rep) {
        for (int arm = 0; arm < 3; ++arm) {
            const bool lrfu = arm > 0;
            const int32_t S = 64, R = 30, base = 96, grow = 4;
            std::mt19937_64 rng(7);
            std::vector<int32_t> len0(S);
            int64_t need = 0;
            for (int32_t s = 0; s < S; ++s) {
                len0[s] = base / 2 + static_cast<int32_t>(rng() % base);
                need += len0[s] + grow * (R - 1);
            }
            BlockManager bm(static_cast<int32_t>(need * 6 / 10), kBs, S, true);
            if (lrfu) use_lrfu(bm, arm == 1 ? 4096.0 : 65536.0, true);
            std::vector<Chain> chains;
            for (int32_t s = 0; s < S; ++s) chains.push_back(make_chain(static_cast<uint64_t>(s), len0[s] + grow * R));
            int64_t blocks = 0, hits = 0;
            const auto t0 = std::chrono::steady_clock::now();
            for (int32_t r = 0; r < R; ++r) {
                for (int32_t s = 0; s < S; ++s) {
                    bm.tick();
                    const int32_t n = len0[s] + grow * r;
                    hits += run_turn(bm, s, chains[s], n).hit;
                    blocks += n;
                }
            }
            const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[cost] %-18s %7.1f ns per block (%lld blocks, %.1f %% hits)\n",
                        arm == 0 ? "LRU" : arm == 1 ? "LRFU+depth H=4096" : "LRFU+depth H=65536",
                        ns / static_cast<double>(blocks), static_cast<long long>(blocks),
                        100.0 * static_cast<double>(hits) / static_cast<double>(blocks));
        }
    }
}

// Tables for the plan (§6). Disabled in CI; run with
//   tnd_paged_core_tests --gtest_also_run_disabled_tests --gtest_filter='*DISABLED_Report*'
TEST(KvEvictionSim, DISABLED_ReportHalfLifeSweep) {
    for (int32_t S : {64, 128}) {
        SimConfig base;
        base.sessions = S;
        SimConfig a = base; a.lrfu = false;
        print_row(S == 64 ? "S=64 " : "S=128", a, run_multiturn(a));
        for (bool planes : {false, true}) {
            for (double H : {256.0, 1024.0, 4096.0, 16384.0, 65536.0}) {
                for (bool depth : {false, true}) {
                    a = base; a.lrfu = true; a.planes = planes; a.half_life = H; a.depth = depth;
                    print_row(S == 64 ? "S=64 " : "S=128", a, run_multiturn(a));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Score gate (SchedulerCore::set_score_gate), measured in the 2026-11-12
// DeepSeek-V4 prefix-cache check.
// ---------------------------------------------------------------------------

TEST(ScoredHeapTest, CountBelowMatchesABruteForceCount) {
    ScoredHeap h;
    h.resize(64);
    std::map<int32_t, double> live;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int32_t> id(0, 63), op(0, 9);
    std::uniform_real_distribution<double> key(0.0, 10.0);
    for (int round = 0; round < 20000; ++round) {
        const int32_t o = op(rng);
        const int32_t i = id(rng);
        if (o < 5) {
            const double k = key(rng);
            h.push(i, k, 1);
            live[i] = k;
        } else if (o < 8) {
            h.remove(i);
            live.erase(i);
        } else if (o == 8) {
            const int32_t b = h.pop_min();
            if (b >= 0) live.erase(b);
        }
        const double k = key(rng);
        int32_t want = 0;
        for (const auto& [_, v] : live) want += v < k ? 1 : 0;
        ASSERT_EQ(h.count_below(k), want) << "round " << round;
    }
}

// Drives a scheduler; returns, per request id, the step of its first admission
// and its num_computed_tokens then (the cached tokens).
struct Admission {
    int32_t step = -1;
    int32_t cached = -1;
};
std::map<uint64_t, Admission> drive_steps(SchedulerCore& sched, const std::set<uint64_t>& ids, int32_t first_step) {
    std::map<uint64_t, Admission> first;
    std::set<uint64_t> left(ids);
    std::vector<uint64_t> rid;
    std::vector<int32_t> tk;
    bool fin[64] = {};
    for (int32_t step = first_step; !left.empty() && step < first_step + 1000; ++step) {
        const ScheduleResult& r = sched.schedule();
        rid.assign(r.req_ids.begin(), r.req_ids.begin() + r.num_scheduled);
        tk.assign(static_cast<size_t>(r.num_scheduled), 0);
        for (int32_t i = 0; i < r.num_scheduled; ++i) {
            if (!first.count(r.req_ids[i])) first[r.req_ids[i]] = Admission{step, r.num_computed_tokens[i]};
            tk[i] = 7000 + sched.get_request(r.req_ids[i]).num_output_tokens;
        }
        sched.update_from_output(ModelOutput{r.num_scheduled, rid.data(), nullptr, tk.data(), fin});
        for (const auto& f : sched.drain_finished()) left.erase(f.req_id);
    }
    EXPECT_TRUE(left.empty());
    return first;
}

// Pool of 8 blocks. A (4 full blocks) runs and ends: its 4 blocks stay cached
// and free, just hit. B (6 new blocks, queued first) would have to evict 2 of
// them; A2 (A's conversation + a follow-up, 1 new block) would not.
//   gate on (wait cap 5): B is held, A2 goes first with its whole 64-token hit,
//     and B is admitted once it has waited more than 5 steps;
//   gate off: B goes first, evicts A's tail, and A2 hits less;
//   gate on under LRU: no LRFU keys, so the gate never holds B.
TEST(ScoreGate, HoldsAnAdmissionThatWouldEvictARecentHitUntilTheWaitCap) {
    enum Mode { kGate, kNoGate, kGateUnderLru };
    for (Mode mode : {kGate, kNoGate, kGateUnderLru}) {
        BlockManager bm(8, kBs, 8, true);
        if (mode != kGateUnderLru) use_lrfu(bm, 1000.0, true);
        SchedulerCore sched(bm, 128, 8, kBs, true, 64);
        if (mode != kNoGate) sched.set_score_gate(true, 5);
        std::vector<int32_t> a(64);
        for (int32_t i = 0; i < 64; ++i) a[i] = 100 + i;
        sched.add_request(1, a.data(), 64, 1);
        drive_steps(sched, {1}, 0);
        std::vector<int32_t> b(96);
        for (int32_t i = 0; i < 96; ++i) b[i] = 900000 + i;
        sched.add_request(2, b.data(), 96, 1);
        std::vector<int32_t> a2(a);
        a2.push_back(7000);
        for (int32_t j = 0; j < 15; ++j) a2.push_back(500 + j);
        sched.add_request(3, a2.data(), static_cast<int32_t>(a2.size()), 1);
        const auto first = drive_steps(sched, {2, 3}, 0);
        if (mode == kGate) {
            EXPECT_EQ(first.at(3).step, 0);
            EXPECT_EQ(first.at(3).cached, 64);
            // schedule() ticks the clock first, so at call k B has waited k + 1
            // steps: held at calls 0-4, admitted at call 5.
            EXPECT_EQ(first.at(2).step, 5) << "B passes the gate once it has waited more than 5 steps";
            EXPECT_EQ(sched.score_gate_holds(), 5);
        } else {
            EXPECT_EQ(first.at(2).step, 0) << "mode " << mode;
            EXPECT_LT(first.at(3).cached, 64) << "mode " << mode;
            EXPECT_EQ(sched.score_gate_holds(), 0) << "mode " << mode;
        }
    }
}


// ---------------------------------------------------------------------------
// KV demand (csrc/core/kv_demand.h)
// ---------------------------------------------------------------------------

// A conversation is found again by the last full block of its previous
// prompt; only conversations that came back count; an idle one leaves after
// two horizons.
TEST(KvDemand, CountsReturningConversationsAndForgetsIdleOnes) {
    KvDemand d;
    // Conversation A: blocks a0..a2, then a0..a4 (it extends its prompt).
    const uint64_t a1[] = {11, 12, 13}, a2[] = {11, 12, 13, 14, 15};
    // Conversation B shares A's first block (a system prompt) and never returns.
    const uint64_t b1[] = {11, 22, 23};
    const int32_t ca = d.on_arrival(a1, 3, 50, 0);
    d.on_finish(ca, 60, 10);
    const int32_t cb = d.on_arrival(b1, 3, 50, 10);
    EXPECT_NE(cb, ca);
    d.on_finish(cb, 55, 20);
    EXPECT_EQ(d.on_arrival(a2, 5, 90, 30), ca) << "A's new prompt contains block 13, its old key";
    KvDemand::Stats s = d.stats(31);
    EXPECT_EQ(s.conversations, 1) << "B never came back";
    EXPECT_EQ(s.tokens, 90);
    EXPECT_EQ(s.tracked, 2);
    d.on_finish(ca, 100, 40);
    s = d.stats(41);
    EXPECT_EQ(s.tokens, 100);
    // Horizon: one gap of 30 steps -> max(256, 4 x 30) = 256. Idle past it,
    // A stops counting; idle past two horizons, both leave the table.
    EXPECT_EQ(s.horizon_steps, 256);
    EXPECT_EQ(d.stats(40 + 257).conversations, 0);
    EXPECT_EQ(d.stats(40 + 513).tracked, 0);
}

// The scheduler warns once when the returning conversations need more KV than
// the pool: 12 conversations of ~200 tokens (2,400+) against a 1,024-token
// pool warn; 3 (~700) do not. Each runs 12 turns, one at a time.
TEST(KvDemand, SchedulerWarnsOnceWhenReturningConversationsExceedThePool) {
    for (const int32_t convs : {3, 12}) {
        SCOPED_TRACE(std::to_string(convs) + " conversations");
        BlockManager bm(64, kBs, 8, true);
        SchedulerCore sched(bm, 512, 8, kBs, true, 64);
        std::vector<std::vector<int32_t>> tok(static_cast<size_t>(convs));
        for (int32_t c = 0; c < convs; ++c) tok[c] = seq_tokens(1000000 * (c + 1), 160);
        uint64_t id = 1;
        int warnings = 0;
        KvDemand::Stats w;
        for (int32_t turn = 0; turn < 12; ++turn) {
            for (int32_t c = 0; c < convs; ++c) {
                sched.add_request(id, tok[c].data(), static_cast<int32_t>(tok[c].size()), 4);
                drive_to_end(sched, {id});
                ++id;
                for (int32_t j = 0; j < 4; ++j) tok[c].push_back(7000 + j);  // the reply
                for (int32_t j = 0; j < 6; ++j) tok[c].push_back(500 + j);   // the next user turn
                if (sched.take_kv_demand_warning(&w)) ++warnings;
            }
        }
        const KvDemand::Stats s = sched.kv_demand_stats();
        EXPECT_EQ(sched.kv_pool_tokens(), 1024);
        EXPECT_EQ(s.conversations, convs);
        if (convs == 12) {
            EXPECT_EQ(warnings, 1);
            EXPECT_EQ(w.conversations, 12);
            EXPECT_GT(w.tokens, 1024);
        } else {
            EXPECT_EQ(warnings, 0);
            EXPECT_LT(s.tokens, 1024);
        }
    }
}

// Plane classes count an end plane taken while its block stays cached. With 6
// planes, 4 sessions of 3 planes each (blocks 3, 7, 9) already run short:
// every session's end plane is either still cached or counted in ends_taken.
// A cold prompt then holds up to 3 planes at once and takes the rest. Each
// session whose end went loses its full hit, though all its blocks are still
// cached (256 blocks).
TEST(KvEvictionSim, EndsTakenCountsEndPlanesTakenWhileTheirBlocksStayCached) {
    BlockManager bm(256, kBs, 16, true);
    bm.enable_window_planes(6, kBs);
    SchedulerCore sched(bm, 64 + 16, 16, kBs, true, 256);
    sched.set_prefill_step_budget(64);
    std::vector<std::vector<int32_t>> s;
    for (int32_t k = 0; k < 4; ++k) {
        s.push_back(seq_tokens(100000 * (k + 1), 165));
        sched.add_request(static_cast<uint64_t>(k + 1), s.back().data(), 165, 2);
        drive_to_end(sched, {static_cast<uint64_t>(k + 1)});
    }
    auto st = bm.window_plane_stats();
    EXPECT_EQ(static_cast<int32_t>(st.ends_taken) + st.cached_end, 4);
    const std::vector<int32_t> cold = seq_tokens(5000000, 64 * kBs + 1);
    sched.add_request(100, cold.data(), static_cast<int32_t>(cold.size()), 1);
    drive_to_end(sched, {100});
    st = bm.window_plane_stats();
    int32_t still = 0;
    for (const auto& t : s) still += probe_hit(bm, t) == 160 ? 1 : 0;
    std::printf("[ends taken] ends taken %llu, idle sessions still hitting %d / 4\n",
                static_cast<unsigned long long>(st.ends_taken), still);
    EXPECT_GT(st.ends_taken, 0u);
    EXPECT_EQ(static_cast<int32_t>(st.ends_taken), 4 - still);
    EXPECT_EQ(st.coverage_misses, 0u);
}


// Tail planes (BlockManager::set_plane_tail_blocks).
// Session A: a 165-token prompt (4-block chunks) and a 64-token
// reply, 228 tokens computed, 14 full blocks. Its decode steps release the
// planes of blocks 7 (the last chunk boundary, a prompt block: interior) and
// 9-12 (the prompt's last full block and the reply: tail); its end plane is
// block 13. A cold 1,025-token prompt
// then needs planes from a 12-plane pool. A next turn whose re-tokenized reply
// parts from the generated tokens at reply token 20 matches 11 full blocks, so
// its hit needs block 10's plane. With tail planes that plane is in the end
// class and survives the cold prompt; before (tail 0) it was interior, went
// first, and the hit walked back to nothing.
std::vector<int32_t> reply_parted_at(const std::vector<int32_t>& prompt, int32_t reply, int32_t at) {
    std::vector<int32_t> t(prompt);
    for (int32_t k = 0; k < reply; ++k) t.push_back(k < at ? 7000 + k : 9000 + k);
    return t;
}

TEST(KvEvictionSim, TailPlaneKeepsAHitThatEndsInsideTheReply) {
    for (int32_t tail : {BlockManager::kDefaultPlaneTailBlocks, 0}) {
        SCOPED_TRACE("tail planes " + std::to_string(tail));
        BlockManager bm(512, kBs, 16, true);
        bm.enable_window_planes(12, kBs);
        bm.set_plane_tail_blocks(tail);
        SchedulerCore sched(bm, 64 + 16, 16, kBs, true, 512);
        sched.set_prefill_step_budget(64);
        const std::vector<int32_t> a = seq_tokens(100000, 165);
        sched.add_request(1, a.data(), 165, 64);
        drive_to_end(sched, {1});
        const auto mid = bm.window_plane_stats();
        const std::vector<int32_t> cold = seq_tokens(5000000, 64 * kBs + 1);
        sched.add_request(2, cold.data(), static_cast<int32_t>(cold.size()), 1);
        drive_to_end(sched, {2});
        const auto st = bm.window_plane_stats();
        int32_t run = 0;
        const int32_t parted = probe_hit(bm, reply_parted_at(a, 64, 20), &run);
        const int32_t whole = probe_hit(bm, reply_parted_at(a, 64, 64));
        std::printf("[tail planes %d] tails marked %llu, planes taken %llu, ends taken %llu; "
                    "hit parted at reply token 20: %d of %d cached, whole reply: %d\n",
                    tail, static_cast<unsigned long long>(st.tails_marked),
                    static_cast<unsigned long long>(st.evicted),
                    static_cast<unsigned long long>(st.ends_taken), parted, run * kBs, whole);
        EXPECT_EQ(run, 11);
        EXPECT_EQ(whole, 224) << "the end plane (block 13) survives either way";
        EXPECT_EQ(st.ends_taken, 0u);
        EXPECT_EQ(st.coverage_misses, 0u);
        if (tail > 0) {
            EXPECT_EQ(mid.tails_marked, 4u) << "blocks 9-12";
            EXPECT_EQ(parted, 176);
        } else {
            EXPECT_EQ(mid.tails_marked, 0u);
            EXPECT_EQ(parted, 0);
        }
    }
}

// The cap: with 2 tail planes per request only the reply's last two released
// planes (blocks 11, 12) stay in the end class; blocks 9 and 10 go back to
// the interior LRU and the cold prompt takes them. A turn parted at reply token 52
// (13 full blocks matched, hit ends at block 12) keeps its hit; one parted at
// reply token 20 (needs block 10) does not.
TEST(KvEvictionSim, TailPlaneCapDemotesARequestsOldestTail) {
    BlockManager bm(512, kBs, 16, true);
    bm.enable_window_planes(12, kBs);
    bm.set_plane_tail_blocks(2);
    SchedulerCore sched(bm, 64 + 16, 16, kBs, true, 512);
    sched.set_prefill_step_budget(64);
    const std::vector<int32_t> a = seq_tokens(100000, 165);
    sched.add_request(1, a.data(), 165, 64);
    drive_to_end(sched, {1});
    const auto mid = bm.window_plane_stats();
    EXPECT_EQ(mid.tails_marked, 4u);
    EXPECT_EQ(mid.cached_end, 3) << "two tails and the end plane";
    const std::vector<int32_t> cold = seq_tokens(5000000, 64 * kBs + 1);
    sched.add_request(2, cold.data(), static_cast<int32_t>(cold.size()), 1);
    drive_to_end(sched, {2});
    EXPECT_EQ(probe_hit(bm, reply_parted_at(a, 64, 52)), 208);
    EXPECT_EQ(probe_hit(bm, reply_parted_at(a, 64, 20)), 0);
    EXPECT_EQ(bm.window_plane_stats().ends_taken, 0u);
}

// The j120 mechanism on a CPU, sized like one EP rank of that run: 30
// sessions on an engine of 128 rows and 768 planes (4 x 128 running + 256
// cached, serve.py's V4 rule), a KV pool that holds every session twice (only
// planes can cut a hit), and every next prompt re-tokenizing the reply's last
// 35 tokens, so its hit ends 2-3 blocks before the reply's last full block. A
// prompt chunk of 2 blocks leaves one interior plane per 2 prompt blocks
// (EP's 2,048-row steps over ~210k-token prompts: ~100 per prompt); a chunk of
// 32 blocks leaves a few (one GPU's 16,384-row steps: ~13). Before tail planes
// the hit's plane was interior: short chunks turned the interior planes over
// within a round and those turns hit nothing. Tail planes keep the hit at
// both chunk sizes.
TEST(KvEvictionSim, TailPlanesKeepHitsThatEndInsideTheReplyUnderChunkChurn) {
    SimConfig c;
    c.sessions = 30;
    c.turns = 5;
    c.reply_tokens = 5 * kBs;
    c.reply_retokenized = 2 * kBs + 3;
    c.pool_frac = 2.0;
    c.max_num_seqs = 128;
    c.num_planes = 4 * 128 + 2 * 128;
    const int32_t on = BlockManager::kDefaultPlaneTailBlocks;
    // turn 2+ hits by chunk blocks (2, 32) and tail arm (0 = off, 1 = on)
    double hit[2][2] = {};
    for (int32_t ci = 0; ci < 2; ++ci) {
        const int32_t chunk_blocks = ci == 0 ? 2 : 32;
        for (int32_t ti = 0; ti < 2; ++ti) {
            const int32_t tail = ti == 0 ? 0 : on;
            c.chunk = chunk_blocks * kBs;
            c.plane_tail = tail;
            const SimResult r = run_multiturn(c);
            char tag[32];
            std::snprintf(tag, sizeof tag, "chunk %2d tail %d", chunk_blocks, tail);
            print_row(tag, c, r);
            hit[ci][ti] = hits_after_turn1(r);
            EXPECT_FALSE(r.stalled) << tag;
            EXPECT_EQ(r.planes.coverage_misses, 0u) << tag;
            EXPECT_EQ(r.holes, 0) << tag;
        }
    }
    std::printf("[tail planes under chunk churn] turn 2+ hits: chunk 2 blocks tail 0 %.1f %% / "
                "tail %d %.1f %%; chunk 32 blocks tail 0 %.1f %% / tail %d %.1f %%\n",
                100 * hit[0][0], on, 100 * hit[0][1], 100 * hit[1][0], on, 100 * hit[1][1]);
    EXPECT_LE(hit[0][0], 0.5);
    EXPECT_GE(hit[0][1], 0.9);
    EXPECT_GE(hit[1][1], 0.9);
    EXPECT_GE(hit[1][1], hit[1][0] - 0.01);
}

// End groups (BlockManager::retire_end_groups; fix/retire-superseded-ends).
// Session A's turn 1 (a 165-token prompt in 4-block chunks, a 64-token reply)
// leaves one end group: the end plane (block 13) and the tail planes (blocks
// 9-12). Its turn 2 (the whole turn 1 and a 20-token follow-up) passes them:
// the group retires at the admission, its tails go back to the interior LRU,
// and after turn 2 the end class holds turn 2's group only.
TEST(KvEvictionSim, EndGroupRetiresWhenTheNextTurnPassesIt) {
    BlockManager bm(512, kBs, 16, true);
    bm.enable_window_planes(16, kBs);
    SchedulerCore sched(bm, 64 + 16, 16, kBs, true, 512);
    sched.set_prefill_step_budget(64);
    std::vector<int32_t> a = seq_tokens(100000, 165);
    sched.add_request(1, a.data(), 165, 64);
    drive_to_end(sched, {1});
    const auto t1 = bm.window_plane_stats();
    EXPECT_EQ(t1.cached_end, 5) << "end (block 13) + tails (blocks 9-12)";
    EXPECT_EQ(t1.groups_retired, 0u);
    std::vector<int32_t> b = reply_parted_at(a, 64, 64);
    for (int32_t j = 0; j < 20; ++j) b.push_back(60000 + j);
    sched.add_request(2, b.data(), static_cast<int32_t>(b.size()), 64);
    const auto first = drive_to_end(sched, {2});
    EXPECT_EQ(first.at(2), 224) << "turn 2 hits through turn 1's end";
    const auto t2 = bm.window_plane_stats();
    EXPECT_EQ(t2.groups_retired, 1u);
    // Turn 2's own group: its end plane and its reply's tails, nothing of turn 1.
    EXPECT_LE(t2.cached_end, 1 + BlockManager::kDefaultPlaneTailBlocks);
    EXPECT_EQ(t2.ends_taken, 0u);
    EXPECT_EQ(t2.coverage_misses, 0u);
}

// The misordering behind the rep4 j120 turn-8 misses: session A finishes its
// turn early and waits; session B runs three more turns. Before, each of B's
// finished turns added its end group to the end class and kept it, so B's
// superseded turn-1 and turn-2 groups were protected like A's live one, and a
// cold prompt that needed end-class planes took the OLDEST end first: A's.
// With end groups B's superseded groups are interior when the cold prompt
// comes, and A's live end plane survives. Off: A's next hit is 0 tokens.
TEST(KvEvictionSim, SupersededTurnsGoBeforeAnotherSessionsLiveEnd) {
    int32_t hit[2] = {-1, -1};
    for (int on = 0; on < 2; ++on) {
        SCOPED_TRACE(on ? "retire on" : "retire off");
        BlockManager bm(1024, kBs, 16, true);
        bm.enable_window_planes(20, kBs);
        bm.set_retire_end_groups(on != 0);
        SchedulerCore sched(bm, 64 + 16, 16, kBs, true, 512);
        sched.set_prefill_step_budget(64);
        const std::vector<int32_t> a = seq_tokens(100000, 165);
        sched.add_request(1, a.data(), 165, 64);
        drive_to_end(sched, {1});
        std::vector<int32_t> b = seq_tokens(200000, 165);
        uint64_t id = 10;
        for (int32_t turn = 0; turn < 3; ++turn) {
            sched.add_request(id, b.data(), static_cast<int32_t>(b.size()), 64);
            drive_to_end(sched, {id});
            b = reply_parted_at(b, 64, 64);
            for (int32_t j = 0; j < 20; ++j) b.push_back(70000 + 100 * turn + j);
            ++id;
        }
        // Six cold prompts that run at once, two planes held by each.
        const int32_t n_cold = 6;
        std::vector<std::vector<int32_t>> colds;
        std::set<uint64_t> cold_ids;
        for (int32_t k = 0; k < n_cold; ++k) {
            colds.push_back(seq_tokens(5000000 + 10000 * k, 2 * kBs + 1));
            sched.add_request(static_cast<uint64_t>(100 + k), colds.back().data(),
                              static_cast<int32_t>(colds.back().size()), 1);
            cold_ids.insert(static_cast<uint64_t>(100 + k));
        }
        drive_to_end(sched, cold_ids);
        hit[on] = probe_hit(bm, reply_parted_at(a, 64, 64));
        const auto st = bm.window_plane_stats();
        std::printf("[end groups %s] A's next hit %d, ends taken %llu, groups retired %llu, cached end %d\n",
                    on ? "on " : "off", hit[on], static_cast<unsigned long long>(st.ends_taken),
                    static_cast<unsigned long long>(st.groups_retired), st.cached_end);
        EXPECT_EQ(st.coverage_misses, 0u);
    }
    EXPECT_EQ(hit[1], 224) << "A's live end plane survives";
    EXPECT_EQ(hit[0], 0) << "before: A's older live group went first, and A's next turn hit nothing "
                            "(the rep4 j120 turn-8 symptom: cached_tokens 0)";
}

// ---------------------------------------------------------------------------
// The 4x B300 rep4 j120 shape (2026-11-23 DeepSeek-V4 round 2 profile):
// one copy of 4 replicas, 30 sessions of ~200k tokens, 8 turns, 640-token
// replies, a next prompt that re-tokenizes the reply (on 42 % of turns it parts
// 1-5 blocks before the reply's last full block), block size 128, 128 rows, 768
// planes, 8 tail planes, an 89,202-block pool, 16,384-row prompt chunks, closed
// loop, the server's default admission (LPM, fit cap, linger 1). Turn-2+
// requests whose hit is 0, with end groups off (the rule of ae5e3db31) and on.
//
// What it reproduces: the end class filling with superseded groups (end planes
// taken: 1,854 over 4 copies off, the node's 416-496 a copy; 0 on). What it
// does not: the node's 18 turn-8 zero hits (0 here in both arms, also with a
// think-time stagger of up to 3,000 steps); the closed loop here never leaves a
// session's live group the oldest in the end class. The misordering itself is
// SupersededTurnsGoBeforeAnotherSessionsLiveEnd.
// ---------------------------------------------------------------------------

struct Rep4 {
    int32_t sessions = 30, turns = 8, reply = 640;
    int32_t prompt_min = 185784, prompt_max = 214989, fu_min = 29, fu_max = 302;
    double part_share = 0.42;
    int32_t bs = 128, max_seqs = 128, pool = 89202, chunk = 16384, planes = 768, tail = 8;
    bool retire = true;
    int32_t think_max = 0;  // > 0: a session waits 0 .. think_max - 1 steps before its next turn
    bool server_admission = true;  // LPM + fit cap + linger, as ServeLoop turns them on by default
    uint64_t seed = 1123;
};

struct Rep4Result {
    int32_t later = 0, zero = 0;
    std::map<int32_t, int32_t> zero_by_turn;
    int64_t prompt = 0, cached = 0;
    BlockManager::WindowPlaneStats planes;
};

int32_t rtok(uint64_t a, uint64_t b, uint64_t c) { return tok(a, b, c); }

Rep4Result run_rep4(const Rep4& c) {
    std::mt19937_64 rng(c.seed);
    BlockManager bm(c.pool, c.bs, c.max_seqs, true);
    bm.enable_window_planes(c.planes, c.bs);
    bm.set_plane_tail_blocks(c.tail);
    bm.set_retire_end_groups(c.retire);
    SchedulerCore sched(bm, c.chunk + c.max_seqs, c.max_seqs, c.bs, true, 4096);
    sched.set_prefill_step_budget(c.chunk);
    if (c.server_admission) {
        sched.enable_lpm_scheduling(true);
        sched.set_fit_cap(true);
        sched.set_fit_cap_linger_steps(1);
    }
    struct Sess { std::vector<int32_t> tokens; int32_t turn = 0; };
    std::vector<Sess> ss(static_cast<size_t>(c.sessions));
    for (int32_t s = 0; s < c.sessions; ++s) {
        const int32_t n = c.prompt_min + static_cast<int32_t>(rng() % static_cast<uint64_t>(c.prompt_max - c.prompt_min + 1));
        for (int32_t i = 0; i < n; ++i) ss[s].tokens.push_back(rtok(1, static_cast<uint64_t>(s) + 1000 * c.seed, static_cast<uint64_t>(i)));
    }
    Rep4Result res;
    std::unordered_map<uint64_t, int32_t> session_of;
    std::set<uint64_t> admitted;
    uint64_t next_id = 1;
    auto submit = [&](int32_t s) {
        const uint64_t id = next_id++;
        session_of[id] = s;
        sched.add_request(id, ss[s].tokens.data(), static_cast<int32_t>(ss[s].tokens.size()), c.reply);
    };
    for (int32_t s = 0; s < c.sessions; ++s) submit(s);
    int32_t active = c.sessions, idle = 0;
    int64_t step = 0;
    std::vector<std::pair<int64_t, int32_t>> pending;  // (step it is due, session)
    std::vector<uint64_t> ids;
    std::vector<int32_t> toks;
    std::unique_ptr<bool[]> fin(new bool[static_cast<size_t>(c.max_seqs)]);
    while (active > 0) {
        ++step;
        for (size_t j = 0; j < pending.size();) {
            if (pending[j].first <= step) {
                submit(pending[j].second);
                pending[j] = pending.back();
                pending.pop_back();
            } else {
                ++j;
            }
        }
        const ScheduleResult& r = sched.schedule();
        if (r.num_scheduled == 0) {
            if (pending.empty() && ++idle > 1000) break;
            continue;
        }
        idle = 0;
        ids.assign(r.req_ids.begin(), r.req_ids.begin() + r.num_scheduled);
        toks.assign(static_cast<size_t>(r.num_scheduled), 0);
        for (int32_t i = 0; i < r.num_scheduled; ++i) {
            const uint64_t id = r.req_ids[i];
            Sess& se = ss[static_cast<size_t>(session_of[id])];
            if (r.is_new_request[i] && admitted.insert(id).second && se.turn > 0) {
                ++res.later;
                res.prompt += static_cast<int64_t>(se.tokens.size());
                res.cached += r.num_computed_tokens[i];
                if (r.num_computed_tokens[i] == 0) {
                    ++res.zero;
                    ++res.zero_by_turn[se.turn + 1];
                }
            }
            toks[i] = rtok(2, static_cast<uint64_t>(session_of[id] * 64 + se.turn) + 1000 * c.seed,
                           static_cast<uint64_t>(sched.get_request(id).num_output_tokens));
            fin[i] = false;
        }
        sched.update_from_output(ModelOutput{r.num_scheduled, ids.data(), nullptr, toks.data(), fin.get()});
        for (const FinishedRequestInfo& f : sched.drain_finished()) {
            const int32_t s = session_of[f.req_id];
            Sess& se = ss[static_cast<size_t>(s)];
            const int32_t prompt_len = static_cast<int32_t>(se.tokens.size());
            for (int32_t k = 0; k < c.reply; ++k)
                se.tokens.push_back(rtok(2, static_cast<uint64_t>(s * 64 + se.turn) + 1000 * c.seed, static_cast<uint64_t>(k)));
            if (std::uniform_real_distribution<double>(0.0, 1.0)(rng) < c.part_share) {
                const int32_t total = static_cast<int32_t>(se.tokens.size());
                const int32_t k = 1 + static_cast<int32_t>(rng() % 5u);
                const int32_t at = std::max(prompt_len - c.bs, (total / c.bs - k) * c.bs +
                                            static_cast<int32_t>(rng() % static_cast<uint64_t>(c.bs)));
                for (int32_t p = at; p < total; ++p)
                    se.tokens[static_cast<size_t>(p)] = rtok(4, static_cast<uint64_t>(s * 64 + se.turn) + 1000 * c.seed, static_cast<uint64_t>(p));
            }
            ++se.turn;
            if (se.turn >= c.turns) { --active; continue; }
            const int32_t fu = c.fu_min + static_cast<int32_t>(rng() % static_cast<uint64_t>(c.fu_max - c.fu_min + 1));
            for (int32_t i = 0; i < fu; ++i) se.tokens.push_back(rtok(3, static_cast<uint64_t>(s * 64 + se.turn) + 1000 * c.seed, static_cast<uint64_t>(i)));
            if (c.think_max > 0)
                pending.emplace_back(step + static_cast<int64_t>(rng() % static_cast<uint64_t>(c.think_max)), s);
            else
                submit(s);
        }
    }
    res.planes = bm.window_plane_stats();
    return res;
}

// CI keeps one copy at a third of the size (10 sessions, 256 planes: the same
// ratio of end groups to planes); TND_J120_COPIES=4 runs the full shape
// (TND_J120_THINK=N staggers the turns).
TEST(KvEvictionSim, Rep4J120SupersededEndGroupsNoLongerTakeLiveEnds) {
    const char* full = std::getenv("TND_J120_COPIES");
    const int32_t copies = full ? std::max(1, std::atoi(full)) : 0;
    Rep4 shape;
    if (copies == 0) {
        shape.sessions = 10;
        shape.planes = 256;
        shape.pool = 89202 / 3;
    }
    const int32_t n = copies > 0 ? copies : 1;
    if (const char* t = std::getenv("TND_J120_THINK")) shape.think_max = std::max(0, std::atoi(t));
    int32_t zero[2] = {0, 0}, later[2] = {0, 0};
    int64_t prompt[2] = {0, 0}, cached[2] = {0, 0};
    uint64_t ends_on = 0;
    for (int on = 0; on < 2; ++on) {
        std::map<int32_t, int32_t> by_turn;
        uint64_t ends = 0, retired = 0;
        for (int32_t k = 0; k < n; ++k) {
            Rep4 c = shape;
            c.retire = on != 0;
            c.seed = shape.seed + static_cast<uint64_t>(k);
            const Rep4Result r = run_rep4(c);
            zero[on] += r.zero;
            later[on] += r.later;
            prompt[on] += r.prompt;
            cached[on] += r.cached;
            for (const auto& kv : r.zero_by_turn) by_turn[kv.first] += kv.second;
            ends += r.planes.ends_taken;
            if (on) ends_on += r.planes.ends_taken;
            retired += r.planes.groups_retired;
            EXPECT_EQ(r.planes.coverage_misses, 0u);
        }
        std::string turns;
        for (const auto& kv : by_turn) turns += " t" + std::to_string(kv.first) + ":" + std::to_string(kv.second);
        std::printf("[rep4 j120 %s] %d cop%s x %d sessions, %d planes: zero-hit turns %d of %d (%s), "
                    "t2+ reused %.2f %%, ends taken %llu, groups retired %llu\n",
                    on ? "end groups on " : "end groups off", n, n == 1 ? "y" : "ies", shape.sessions,
                    shape.planes, zero[on], later[on], turns.empty() ? " none" : turns.c_str(),
                    prompt[on] ? 100.0 * static_cast<double>(cached[on]) / static_cast<double>(prompt[on]) : 0.0,
                    static_cast<unsigned long long>(ends), static_cast<unsigned long long>(retired));
    }
    EXPECT_EQ(zero[1], 0) << "no turn-2+ request loses its whole prefix";
    EXPECT_LE(zero[1], zero[0]);
    EXPECT_EQ(ends_on, 0u) << "with end groups no end plane is taken: the class holds live groups only";
}

}  // namespace
}  // namespace tnd
