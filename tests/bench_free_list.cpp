// Benchmark: FreeBlockList (linked list) vs FreeBlockStack (contiguous)
//            vs MPSCFreeStack (lock-free atomic)
//
// Simulates paged attention block allocation/free patterns:
// - Burst alloc N blocks (new request prefill)
// - Incremental alloc 1 block (decode growth)
// - Burst free M blocks (request completion)
// - Mixed alloc/free (steady state with churn)
//
// Build: g++ -O2 -std=c++17 -march=native -pthread tests/bench_free_list.cpp -I. -o build/bench_free_list

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

#include "csrc/core/block_arena.h"

namespace tnd {

// ============================================================
// Alternative 1: Contiguous Stack (LIFO, cache-friendly)
// ============================================================
class FreeBlockStack {
public:
    explicit FreeBlockStack(int32_t capacity)
        : stack_(capacity), top_(0) {}

    void push_n(const int32_t* ids, int32_t n) {
        std::memcpy(stack_.data() + top_, ids, n * sizeof(int32_t));
        top_ += n;
    }

    int32_t pop_n(int32_t n, int32_t* out) {
        int32_t count = std::min(n, top_);
        top_ -= count;
        std::memcpy(out, stack_.data() + top_, count * sizeof(int32_t));
        return count;
    }

    int32_t num_free() const { return top_; }

    // Bulk init
    void init_all(int32_t num_blocks) {
        top_ = num_blocks;
        std::iota(stack_.begin(), stack_.begin() + num_blocks, 0);
    }

private:
    std::vector<int32_t> stack_;
    int32_t top_;
};

// ============================================================
// Alternative 2: MPSC Lock-Free Stack (atomic, single consumer)
// ============================================================
class MPSCFreeStack {
public:
    explicit MPSCFreeStack(int32_t capacity)
        : stack_(capacity), top_(0) {}

    // Multiple producers can push concurrently
    void push_n(const int32_t* ids, int32_t n) {
        int32_t slot = top_.fetch_add(n, std::memory_order_acq_rel);
        std::memcpy(stack_.data() + slot, ids, n * sizeof(int32_t));
    }

    // Single consumer pops
    int32_t pop_n(int32_t n, int32_t* out) {
        int32_t cur = top_.load(std::memory_order_acquire);
        int32_t count = std::min(n, cur);
        int32_t new_top = cur - count;
        // Single consumer: no CAS needed
        top_.store(new_top, std::memory_order_release);
        std::memcpy(out, stack_.data() + new_top, count * sizeof(int32_t));
        return count;
    }

    int32_t num_free() const { return top_.load(std::memory_order_relaxed); }

    void init_all(int32_t num_blocks) {
        top_.store(num_blocks, std::memory_order_release);
        std::iota(stack_.begin(), stack_.begin() + num_blocks, 0);
    }

private:
    std::vector<int32_t> stack_;
    std::atomic<int32_t> top_;
};

// ============================================================
// Alternative 3: IndexedFreePool (contiguous + O(1) remove)
// Best of both worlds: memcpy batch ops + O(1) remove-by-id
// ============================================================
class IndexedFreePool {
public:
    explicit IndexedFreePool(int32_t capacity)
        : pool_(capacity), pos_(capacity, -1), top_(0) {}

    void push_n(const int32_t* ids, int32_t n) {
        // Batch memcpy for pool_, then update pos_ index
        std::memcpy(pool_.data() + top_, ids, n * sizeof(int32_t));
        for (int32_t i = 0; i < n; ++i) {
            pos_[ids[i]] = top_ + i;
        }
        top_ += n;
    }

    int32_t pop_n(int32_t n, int32_t* out) {
        int32_t count = std::min(n, top_);
        top_ -= count;
        std::memcpy(out, pool_.data() + top_, count * sizeof(int32_t));
        for (int32_t i = 0; i < count; ++i) {
            pos_[out[i]] = -1;
        }
        return count;
    }

    // O(1) removal by block_id: swap with last element
    void remove(int32_t block_id) {
        int32_t idx = pos_[block_id];
        if (idx < 0) return;  // not in pool
        top_--;
        if (idx != top_) {
            // Swap with last
            int32_t last = pool_[top_];
            pool_[idx] = last;
            pos_[last] = idx;
        }
        pool_[top_] = -1;
        pos_[block_id] = -1;
    }

    bool contains(int32_t block_id) const { return pos_[block_id] >= 0; }
    int32_t num_free() const { return top_; }

    void init_all(int32_t count) {
        top_ = count;
        for (int32_t i = 0; i < count; ++i) {
            pool_[i] = i;
            pos_[i] = i;
        }
        for (int32_t i = count; i < static_cast<int32_t>(pos_.size()); ++i) {
            pos_[i] = -1;
        }
    }

private:
    std::vector<int32_t> pool_;  // pool_[0..top_-1] = free block IDs
    std::vector<int32_t> pos_;   // pos_[block_id] = index in pool_ (-1 if not free)
    int32_t top_;
};

} // namespace tnd

using namespace tnd;
using Clock = std::chrono::high_resolution_clock;

// ============================================================
// Benchmark Harness
// ============================================================

struct BenchResult {
    const char* name;
    double burst_alloc_ns;     // N blocks at once
    double incr_alloc_ns;      // 1 block at a time, N times
    double burst_free_ns;      // N blocks returned at once
    double mixed_ns;           // alloc+free interleaved
    double full_lifecycle_ns;  // simulate real paged attention
};

static constexpr int WARMUP = 3;
static constexpr int TRIALS = 10;

template <typename FreeList>
double bench_burst_alloc(FreeList& fl, int32_t num_blocks, int32_t burst) {
    std::vector<int32_t> out(burst);
    std::vector<int32_t> ids(num_blocks);
    std::iota(ids.begin(), ids.end(), 0);

    double best = 1e18;
    for (int t = 0; t < WARMUP + TRIALS; ++t) {
        // Reset: push all blocks back
        fl.init_all(num_blocks);

        auto t0 = Clock::now();
        int32_t total = 0;
        while (total < num_blocks) {
            int32_t n = std::min(burst, num_blocks - total);
            fl.pop_n(n, out.data());
            total += n;
        }
        auto t1 = Clock::now();
        if (t >= WARMUP) {
            double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
            best = std::min(best, ns);
        }
    }
    return best;
}

template <typename FreeList>
double bench_incr_alloc(FreeList& fl, int32_t num_blocks) {
    int32_t out;

    double best = 1e18;
    for (int t = 0; t < WARMUP + TRIALS; ++t) {
        fl.init_all(num_blocks);

        auto t0 = Clock::now();
        for (int32_t i = 0; i < num_blocks; ++i) {
            fl.pop_n(1, &out);
        }
        auto t1 = Clock::now();
        if (t >= WARMUP) {
            double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
            best = std::min(best, ns);
        }
    }
    return best;
}

template <typename FreeList>
double bench_burst_free(FreeList& fl, int32_t num_blocks, int32_t burst) {
    std::vector<int32_t> ids(burst);

    double best = 1e18;
    for (int t = 0; t < WARMUP + TRIALS; ++t) {
        // Start empty
        fl.init_all(0);
        std::vector<int32_t> all(num_blocks);
        std::iota(all.begin(), all.end(), 0);

        auto t0 = Clock::now();
        int32_t total = 0;
        while (total < num_blocks) {
            int32_t n = std::min(burst, num_blocks - total);
            fl.push_n(all.data() + total, n);
            total += n;
        }
        auto t1 = Clock::now();
        if (t >= WARMUP) {
            double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
            best = std::min(best, ns);
        }
    }
    return best;
}

template <typename FreeList>
double bench_mixed(FreeList& fl, int32_t num_blocks, int32_t iters) {
    std::vector<int32_t> scratch(64);
    std::mt19937 rng(42);

    double best = 1e18;
    for (int t = 0; t < WARMUP + TRIALS; ++t) {
        fl.init_all(num_blocks);

        auto t0 = Clock::now();
        for (int32_t i = 0; i < iters; ++i) {
            // Alloc 1-8 blocks
            int32_t n_alloc = (rng() % 8) + 1;
            if (fl.num_free() >= n_alloc) {
                fl.pop_n(n_alloc, scratch.data());
                // Free them back (simulates request churn)
                fl.push_n(scratch.data(), n_alloc);
            }
        }
        auto t1 = Clock::now();
        if (t >= WARMUP) {
            double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
            best = std::min(best, ns);
        }
    }
    return best;
}

// Simulate realistic paged attention lifecycle:
// - 64 concurrent requests, each allocating 16-64 blocks
// - Requests complete and free blocks, new requests arrive
template <typename FreeList>
double bench_paged_lifecycle(FreeList& fl, int32_t num_blocks) {
    std::vector<int32_t> scratch(256);
    std::mt19937 rng(42);

    const int num_requests = 512;
    const int max_concurrent = 64;

    double best = 1e18;
    for (int t = 0; t < WARMUP + TRIALS; ++t) {
        fl.init_all(num_blocks);

        struct Req { int32_t blocks[64]; int32_t count; };
        std::vector<Req> active(max_concurrent);
        int active_count = 0;

        auto t0 = Clock::now();
        for (int r = 0; r < num_requests; ++r) {
            // Free a completed request if at capacity
            if (active_count >= max_concurrent) {
                int victim = rng() % active_count;
                fl.push_n(active[victim].blocks, active[victim].count);
                active[victim] = active[active_count - 1];
                active_count--;
            }

            // Allocate blocks for new request (16-64 blocks)
            int32_t n = 16 + (rng() % 49);
            if (fl.num_free() >= n) {
                auto& req = active[active_count];
                req.count = fl.pop_n(n, req.blocks);
                active_count++;
            }

            // Simulate decode growth: each active request gets 1 more block
            for (int i = 0; i < active_count && fl.num_free() > 0; ++i) {
                if (active[i].count < 64) {
                    int32_t got = fl.pop_n(1, &active[i].blocks[active[i].count]);
                    active[i].count += got;
                }
            }
        }
        auto t1 = Clock::now();
        if (t >= WARMUP) {
            double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
            best = std::min(best, ns);
        }
    }
    return best;
}

// Adapter for FreeBlockList (linked list) to match stack interface
class LinkedListAdapter {
public:
    LinkedListAdapter(int32_t num_blocks)
        : arena_(num_blocks),
          fl_(arena_, arena_.sentinel_head_idx(), arena_.sentinel_tail_idx()),
          num_blocks_(num_blocks) {}

    void push_n(const int32_t* ids, int32_t n) { fl_.append_n(ids, n); }
    int32_t pop_n(int32_t n, int32_t* out) { return fl_.popleft_n(n, out); }
    int32_t num_free() const { return fl_.num_free(); }
    bool contains(int32_t id) const { return fl_.contains(id); }
    void remove(int32_t id) { fl_.remove(id); }

    void init_all(int32_t count) {
        // Reconstruct in-place
        arena_.~BlockArena();
        new (&arena_) BlockArena(num_blocks_);
        fl_.~FreeBlockList();
        new (&fl_) FreeBlockList(arena_, arena_.sentinel_head_idx(), arena_.sentinel_tail_idx());
        if (count > 0) {
            std::vector<int32_t> ids(count);
            std::iota(ids.begin(), ids.end(), 0);
            fl_.append_n(ids.data(), count);
        }
    }

private:
    int32_t num_blocks_;
    BlockArena arena_;
    FreeBlockList fl_;
};

// Benchmark: prefix cache hit simulation (alloc + remove from middle + realloc)
// This tests the critical touch() pattern where a cached block is yanked from
// the free list and reused.
template <typename FreeList>
double bench_prefix_cache_hits(FreeList& fl, int32_t num_blocks, int32_t num_hits) {
    std::vector<int32_t> scratch(64);
    std::mt19937 rng(42);

    double best = 1e18;
    for (int t = 0; t < WARMUP + TRIALS; ++t) {
        fl.init_all(num_blocks);

        // Alloc half the blocks (simulate existing requests using them)
        int32_t half = num_blocks / 2;
        std::vector<int32_t> allocated(half);
        fl.pop_n(half, allocated.data());

        // Free them back (they're now "free but cached" — content_hash still valid)
        fl.push_n(allocated.data(), half);

        // Now simulate prefix cache hits: remove specific block IDs from
        // the middle of the free list (this is what touch() does)
        // Pick random block IDs that are in the free list
        std::vector<int32_t> hit_ids;
        for (int32_t i = 0; i < num_hits && i < half; ++i) {
            hit_ids.push_back(allocated[rng() % half]);
        }

        auto t0 = Clock::now();
        for (int32_t id : hit_ids) {
            if (fl.contains(id)) {
                fl.remove(id);
            }
        }
        auto t1 = Clock::now();
        if (t >= WARMUP) {
            double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
            best = std::min(best, ns);
        }
    }
    return best;
}

// For FreeBlockStack — no remove support, measure with scan fallback
template <>
double bench_prefix_cache_hits<FreeBlockStack>(FreeBlockStack& fl, int32_t num_blocks, int32_t num_hits) {
    // Stack can't do O(1) remove — skip this benchmark
    return -1;
}

template <>
double bench_prefix_cache_hits<MPSCFreeStack>(MPSCFreeStack& fl, int32_t num_blocks, int32_t num_hits) {
    return -1;
}

void print_result(const BenchResult& r, int32_t num_blocks) {
    printf("  %-24s  burst_alloc: %8.0f ns  incr_alloc: %8.0f ns  "
           "burst_free: %8.0f ns  mixed: %8.0f ns  lifecycle: %8.0f ns\n",
           r.name, r.burst_alloc_ns, r.incr_alloc_ns,
           r.burst_free_ns, r.mixed_ns, r.full_lifecycle_ns);
}

int main() {
    for (int32_t num_blocks : {4096, 16384, 65536}) {
        printf("\n=== %d blocks ===\n", num_blocks);

        // Linked list (current)
        {
            LinkedListAdapter ll(num_blocks);
            BenchResult r;
            r.name = "LinkedList (current)";
            r.burst_alloc_ns = bench_burst_alloc(ll, num_blocks, 32);
            r.incr_alloc_ns = bench_incr_alloc(ll, num_blocks);
            r.burst_free_ns = bench_burst_free(ll, num_blocks, 32);
            r.mixed_ns = bench_mixed(ll, num_blocks, 10000);
            r.full_lifecycle_ns = bench_paged_lifecycle(ll, num_blocks);
            print_result(r, num_blocks);
        }

        // Contiguous stack (no remove)
        {
            FreeBlockStack st(num_blocks);
            BenchResult r;
            r.name = "Stack (no remove)";
            r.burst_alloc_ns = bench_burst_alloc(st, num_blocks, 32);
            r.incr_alloc_ns = bench_incr_alloc(st, num_blocks);
            r.burst_free_ns = bench_burst_free(st, num_blocks, 32);
            r.mixed_ns = bench_mixed(st, num_blocks, 10000);
            r.full_lifecycle_ns = bench_paged_lifecycle(st, num_blocks);
            print_result(r, num_blocks);
        }

        // MPSC lock-free stack (no remove)
        {
            MPSCFreeStack mpsc(num_blocks);
            BenchResult r;
            r.name = "MPSC (no remove)";
            r.burst_alloc_ns = bench_burst_alloc(mpsc, num_blocks, 32);
            r.incr_alloc_ns = bench_incr_alloc(mpsc, num_blocks);
            r.burst_free_ns = bench_burst_free(mpsc, num_blocks, 32);
            r.mixed_ns = bench_mixed(mpsc, num_blocks, 10000);
            r.full_lifecycle_ns = bench_paged_lifecycle(mpsc, num_blocks);
            print_result(r, num_blocks);
        }

        // IndexedFreePool (contiguous + O(1) remove)
        {
            IndexedFreePool pool(num_blocks);
            BenchResult r;
            r.name = "IndexedPool (O(1) rm)";
            r.burst_alloc_ns = bench_burst_alloc(pool, num_blocks, 32);
            r.incr_alloc_ns = bench_incr_alloc(pool, num_blocks);
            r.burst_free_ns = bench_burst_free(pool, num_blocks, 32);
            r.mixed_ns = bench_mixed(pool, num_blocks, 10000);
            r.full_lifecycle_ns = bench_paged_lifecycle(pool, num_blocks);
            print_result(r, num_blocks);
        }
    }

    // Separate benchmark for prefix cache hit (remove-by-id)
    printf("\n=== Prefix Cache Hit: remove-by-id (4096 blocks, 256 hits) ===\n");
    {
        LinkedListAdapter ll(4096);
        double ll_ns = bench_prefix_cache_hits(ll, 4096, 256);
        printf("  %-24s  remove_256: %8.0f ns  (%.0f ns/hit)\n",
               "LinkedList", ll_ns, ll_ns / 256);
    }
    {
        IndexedFreePool pool(4096);
        double pool_ns = bench_prefix_cache_hits(pool, 4096, 256);
        printf("  %-24s  remove_256: %8.0f ns  (%.0f ns/hit)\n",
               "IndexedPool", pool_ns, pool_ns / 256);
    }

    printf("\n");
    return 0;
}
