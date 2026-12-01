#pragma once

// Random multi-turn traffic through SchedulerCore + BlockManager, for
// tests/test_kv_host_tier.cpp. It uses only APIs that existed before the host
// tier, so the same driver also runs against the base commit to produce the
// off-mode fingerprints that test compares with (see OffModeIdentity there).

#include <cstdint>
#include <map>
#include <random>
#include <vector>

#include "csrc/core/block_manager.h"
#include "csrc/core/scheduler_core.h"

namespace tnd {
namespace traffic {

struct Config {
    int32_t blocks = 96;       // GPU pool
    int32_t block_size = 16;
    int32_t max_seqs = 8;
    int32_t max_tokens = 256;  // tokens per step
    int32_t prefill = 128;     // prompt tokens per step (chunked prefill)
    int32_t planes = 0;        // window planes (0 = off), window = one block
    bool lrfu = false;         // LRFU with plane trim + protect, else LRU
    int32_t steps = 2000;
    uint32_t seed = 1;
};

// Runs `c.steps` scheduler steps. Before each update_from_output it calls
// on_step(result), with the result of that step's schedule(). Each step may
// add a request (a new conversation over one of a few shared system prompts,
// or the next turn of a finished one) and may abort a live one.
template <typename OnStep>
void run(BlockManager& bm, SchedulerCore& sched, const Config& c, OnStep&& on_step) {
    std::mt19937 rng(c.seed);
    auto uni = [&](int32_t lo, int32_t hi) {  // [lo, hi]
        return static_cast<int32_t>(lo + rng() % static_cast<uint32_t>(hi - lo + 1));
    };
    std::vector<std::vector<int32_t>> systems;
    for (int k = 0; k < 3; ++k) {
        std::vector<int32_t> s(static_cast<size_t>(c.block_size * uni(1, 4)));
        for (auto& t : s) t = uni(1, 30000);
        systems.push_back(s);
    }
    std::map<uint64_t, std::vector<int32_t>> live;    // req id -> tokens so far
    std::vector<std::vector<int32_t>> done;           // finished conversations
    uint64_t next_id = 1;
    std::vector<uint64_t> ids;
    std::vector<int32_t> toks;
    std::vector<uint8_t> finb;
    for (int32_t step = 0; step < c.steps; ++step) {
        for (int tries = 0; tries < 2; ++tries) {
        if (live.size() >= static_cast<size_t>(c.max_seqs + 8) || rng() % 2 == 0) continue;
            std::vector<int32_t> p;
            if (!done.empty() && rng() % 2 == 0) {
                const size_t k = rng() % done.size();
                p = done[k];
                done.erase(done.begin() + static_cast<std::ptrdiff_t>(k));
            } else {
                p = systems[rng() % systems.size()];
            }
            const int32_t extra = uni(1, 3 * c.block_size);
            for (int32_t i = 0; i < extra; ++i) p.push_back(uni(1, 30000));
            // Keep prompts well inside one pool.
            if (static_cast<int32_t>(p.size()) > (c.blocks / 3) * c.block_size)
                p.resize(static_cast<size_t>((c.blocks / 3) * c.block_size));
            const uint64_t id = next_id++;
            sched.add_request(id, p.data(), static_cast<int32_t>(p.size()), uni(1, 16));
            live[id] = p;
        }
        if (!live.empty() && rng() % 30 == 0) {
            auto it = live.begin();
            std::advance(it, rng() % live.size());
            sched.abort_request(it->first);
            live.erase(it);
        }
        const ScheduleResult& r = sched.schedule();
        on_step(r);
        ids.assign(r.req_ids.begin(), r.req_ids.begin() + r.num_scheduled);
        toks.assign(static_cast<size_t>(r.num_scheduled), 0);
        finb.assign(static_cast<size_t>(r.num_scheduled), 0);
        for (int32_t i = 0; i < r.num_scheduled; ++i) {
            toks[i] = uni(1, 30000);
            const RequestState& st = sched.get_request(r.req_ids[i]);
            if (r.emits_token[i] && st.num_computed_tokens + r.num_scheduled_tokens[i] >= st.num_prompt_tokens)
                live[r.req_ids[i]].push_back(toks[i]);
        }
        sched.update_from_output(ModelOutput{r.num_scheduled, ids.data(), nullptr, toks.data(),
                                             reinterpret_cast<bool*>(finb.data())});
        for (const auto& f : sched.drain_finished()) {
            auto it = live.find(f.req_id);
            if (it == live.end()) continue;
            done.push_back(it->second);
            live.erase(it);
            if (done.size() > 24) done.erase(done.begin());
        }
    }
}

inline void setup(BlockManager& bm, const Config& c) {
    if (c.planes > 0) bm.enable_window_planes(c.planes, c.block_size);
    if (c.lrfu) {
        bm.set_eviction_half_life(64.0);
        bm.set_eviction_policy(EvictionPolicy::LRFU);
    }
}

// FNV-1a over every scheduled row of every step: request id, computed and
// scheduled tokens, the request's block row and, with planes, its plane row.
template <typename BM>
uint64_t fingerprint(const Config& c, BM&& extra_setup) {
    BlockManager bm(c.blocks, c.block_size, c.max_seqs + 8, true);
    setup(bm, c);
    extra_setup(bm);
    SchedulerCore sched(bm, c.max_tokens, c.max_seqs, c.block_size, true, 256);
    sched.set_prefill_step_budget(c.prefill);
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    std::vector<int32_t> planes(256);
    run(bm, sched, c, [&](const ScheduleResult& r) {
        mix(static_cast<uint64_t>(r.num_scheduled));
        for (int32_t i = 0; i < r.num_scheduled; ++i) {
            mix(r.req_ids[i]);
            mix(static_cast<uint64_t>(r.num_computed_tokens[i]));
            mix(static_cast<uint64_t>(r.num_scheduled_tokens[i]));
            int32_t n = 0;
            const int32_t* b = bm.get_request_blocks(r.req_indices[i], &n);
            for (int32_t k = 0; k < n; ++k) mix(static_cast<uint64_t>(b[k]));
            if (c.planes > 0) {
                bm.write_plane_table_row(r.req_indices[i], planes.data(), 256);
                for (int32_t k = 0; k < n && k < 256; ++k) mix(static_cast<uint64_t>(planes[k] + 1));
            }
        }
    });
    return h;
}

// The configurations the off-mode fingerprints cover.
inline std::vector<Config> off_mode_configs() {
    std::vector<Config> v;
    for (int planes : {0, 24}) {
        for (bool lrfu : {false, true}) {
            Config c;
            c.planes = planes;
            c.lrfu = lrfu;
            c.seed = 7 + static_cast<uint32_t>(planes) + (lrfu ? 100u : 0u);
            v.push_back(c);
        }
    }
    return v;
}

}  // namespace traffic
}  // namespace tnd
