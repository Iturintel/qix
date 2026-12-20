// Admission in SchedulerCore:
//   * A1 fit cap: admit while the running requests' blocks(prompt + max_tokens) sum fits the pool.
//   * Fit cap linger: a finished request's cached blocks stay counted for a few steps.
//   * A2 LPM age: a request that waited long enough goes ahead of every hit.
//   * A2 LPM hold: a waiting request holds the cached blocks its probe found.
//   * A3: a waiting request whose hit is gone goes back to its FCFS priority.
//   * Stay set: pinned conversations, the miss admission rule, rotation, the off switch.
// Block size 16 throughout; "need" = blocks(prompt + reserved output), where the reserved output is
// min(max_output_tokens, max(64, 2 x observed output estimate)) (SchedulerCore::fit_output_reserve).
// Every test with max_output_tokens <= 64 reserves exactly max_output_tokens, as before.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <set>
#include <vector>

#include "csrc/core/block_manager.h"
#include "csrc/core/scheduler_core.h"
#include "csrc/server/request_ctx.h"

namespace tnd {
namespace {

constexpr int32_t kBs = 16;

std::vector<int32_t> tokens(int32_t first, int32_t n) {
    std::vector<int32_t> t(n);
    for (int32_t i = 0; i < n; ++i) t[i] = first + i;
    return t;
}

std::vector<int32_t> concat(std::vector<int32_t> a, const std::vector<int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

// Drives one SchedulerCore: one schedule() + update_from_output() per step.
// Records, per request id, the step of its first admission and its
// num_computed_tokens then (the cached tokens).
struct Driver {
    SchedulerCore& s;
    std::map<uint64_t, int32_t> first_step;
    std::map<uint64_t, int32_t> first_cached;
    std::set<uint64_t> done;
    int32_t step = 0;
    int32_t preempted = 0;

    explicit Driver(SchedulerCore& sched) : s(sched) {}

    void add(uint64_t id, const std::vector<int32_t>& t, int32_t max_output) {
        s.add_request(id, t.data(), static_cast<int32_t>(t.size()), max_output);
    }

    // One step. Requests in `finish` report finished = true this step.
    void run(const std::set<uint64_t>& finish = {}) {
        const ScheduleResult& r = s.schedule();
        preempted += r.num_preempted;
        const int32_t n = r.num_scheduled;
        std::vector<uint64_t> ids(r.req_ids.begin(), r.req_ids.begin() + n);
        std::vector<int32_t> tok(n);
        std::unique_ptr<bool[]> fin(new bool[n > 0 ? n : 1]());
        for (int32_t i = 0; i < n; ++i) {
            if (!first_step.count(ids[i])) {
                first_step[ids[i]] = step;
                first_cached[ids[i]] = r.num_computed_tokens[i];
            }
            tok[i] = 900000 + step;
            fin[i] = finish.count(ids[i]) > 0;
        }
        s.update_from_output(ModelOutput{n, ids.data(), nullptr, tok.data(), fin.get()});
        for (const auto& f : s.drain_finished()) done.insert(f.req_id);
        ++step;
    }

    void run_until_done(const std::set<uint64_t>& ids, int32_t max_steps = 1000) {
        for (int32_t k = 0; k < max_steps; ++k) {
            bool all = true;
            for (uint64_t id : ids) all = all && done.count(id);
            if (all) return;
            run();
        }
        ADD_FAILURE() << "requests did not finish in " << max_steps << " steps";
    }

    bool running(uint64_t id) const {
        return s.get_request(id).status == RequestState::RUNNING;
    }
};

// ---------------------------------------------------------------------------
// A1 fit cap
// ---------------------------------------------------------------------------

// Pool 20 blocks. A needs 5 (64 + 16 tokens), B needs 15 (224 + 16): 5 + 15 = 20
// fits exactly. C needs 1 more: 21 > 20, refused while they run.
TEST(FitCap, AdmitsAtTheBoundaryAndRefusesOneBlockOver) {
    for (bool cap : {true, false}) {
        BlockManager bm(20, kBs, 8, false);
        SchedulerCore sched(bm, 512, 8, kBs, false);
        sched.set_fit_cap(cap);
        Driver d(sched);
        d.add(1, tokens(1, 64), 16);
        d.add(2, tokens(1, 224), 16);
        d.add(3, tokens(1, 8), 8);
        d.run();
        EXPECT_TRUE(d.running(1));
        EXPECT_TRUE(d.running(2));
        EXPECT_EQ(sched.running_need_blocks(), cap ? 20 : 21) << "the sum is kept with the cap off too";
        if (cap) {
            EXPECT_EQ(sched.get_request(3).status, RequestState::WAITING);
            EXPECT_EQ(sched.fit_cap_refusals(), 1);
        } else {
            EXPECT_TRUE(d.running(3)) << "cap off: 18 of 20 blocks used, C's 1 block fits";
            EXPECT_EQ(sched.fit_cap_refusals(), 0);
        }
        d.run_until_done({1, 2, 3});
        EXPECT_EQ(sched.running_need_blocks(), 0);
        EXPECT_EQ(bm.num_free_blocks(), 20);
    }
}

// A request whose need alone exceeds the pool runs when nothing else does, and
// keeps everything else out while it runs.
TEST(FitCap, OversizeRequestRunsAloneAndHoldsTheQueue) {
    BlockManager bm(10, kBs, 8, false);
    SchedulerCore sched(bm, 512, 8, kBs, false);
    sched.set_fit_cap(true);
    Driver d(sched);
    d.add(1, tokens(1, 32), 1000);  // need 64 blocks > 10
    d.run();
    EXPECT_TRUE(d.running(1)) << "nothing runs, so the oversize request goes";
    d.add(2, tokens(5000, 16), 4);  // need 2
    for (int32_t k = 0; k < 5; ++k) d.run();
    EXPECT_EQ(sched.get_request(2).status, RequestState::WAITING);
    d.run({1});  // 1 reports finished
    EXPECT_TRUE(d.done.count(1));
    d.run();
    EXPECT_TRUE(d.running(2));
    d.run_until_done({2});
    EXPECT_EQ(sched.running_need_blocks(), 0);
}

// running_need_blocks() equals the sum of the need of the RUNNING requests after
// every step, across admissions, preemptions, finishes and an abort. The cap is
// off so the small pool preempts.
TEST(FitCap, NeedFollowsAdmitFinishPreemptAndAbort) {
    BlockManager bm(6, kBs, 8, false);
    SchedulerCore sched(bm, 512, 8, kBs, false);
    Driver d(sched);
    const std::map<uint64_t, int32_t> need = {{1, 5}, {2, 5}, {3, 2}};
    d.add(1, tokens(1, 40), 40);     // 80 tokens: 5 blocks
    d.add(2, tokens(100, 40), 40);   // 5 blocks
    d.add(3, tokens(200, 16), 16);   // 2 blocks
    bool aborted = false;
    for (int32_t k = 0; k < 400 && d.done.size() + (aborted ? 1 : 0) < 3; ++k) {
        d.run();
        if (!aborted && !d.done.count(3) && d.running(3)) {
            sched.abort_request(3);
            aborted = true;
        }
        int64_t expect = 0;
        for (const auto& [id, n] : need) {
            if (d.done.count(id) || (id == 3 && aborted)) continue;
            if (d.running(id)) expect += n;
        }
        ASSERT_EQ(sched.running_need_blocks(), expect) << "step " << d.step;
    }
    EXPECT_TRUE(aborted);
    EXPECT_GT(d.preempted, 0) << "the workload must preempt to test that path";
    EXPECT_TRUE(d.done.count(1) && d.done.count(2));
    EXPECT_EQ(sched.running_need_blocks(), 0);
    EXPECT_EQ(bm.num_free_blocks(), 6);
}

// ---------------------------------------------------------------------------
// Fit cap linger
// ---------------------------------------------------------------------------

// Pool 10. A (64 + 1 tokens, need 5) runs; N (96 + 16, need 7) waits: 12 > 10.
// A ends with 4 cached blocks. With linger 3 those 4 stay counted for 3 steps:
// 4 + 7 = 11 > 10 keeps N out; the follow-up F (A's 64 tokens + 16) is admitted
// with its whole hit because its own reservation does not count against it. The
// reservation keeps N out even though nothing runs.
TEST(FitCapLinger, KeepsRoomForTheFollowUpUntilItArrivesOrExpires) {
    enum Case { kNoLinger, kLingerExpires, kFollowUp };
    for (Case c : {kNoLinger, kLingerExpires, kFollowUp}) {
        BlockManager bm(10, kBs, 8, true);
        SchedulerCore sched(bm, 512, 8, kBs, true);
        sched.set_fit_cap(true);
        if (c != kNoLinger) sched.set_fit_cap_linger_steps(3);
        // F must rank ahead of N, which arrived first.
        if (c == kFollowUp) sched.enable_lpm_scheduling(true);
        Driver d(sched);
        const auto a = tokens(100, 64);
        d.add(1, a, 1);
        d.add(2, tokens(5000, 96), 16);
        d.run();  // step 0: A runs and ends; N refused
        ASSERT_TRUE(d.done.count(1));
        EXPECT_EQ(sched.get_request(2).status, RequestState::WAITING);
        if (c == kFollowUp) d.add(3, concat(a, tokens(7000, 16)), 1);
        d.run_until_done(c == kFollowUp ? std::set<uint64_t>{2, 3} : std::set<uint64_t>{2});
        if (c == kNoLinger) {
            EXPECT_EQ(d.first_step.at(2), 1) << "A's room is refilled at once";
        } else if (c == kLingerExpires) {
            // A ended in step 0's update; steps 1-3 count the reservation.
            EXPECT_EQ(d.first_step.at(2), 4);
        } else {
            EXPECT_EQ(d.first_step.at(3), 1);
            EXPECT_EQ(d.first_cached.at(3), 64);
            EXPECT_GT(d.first_step.at(2), 1);
        }
        for (int32_t k = 0; k < 4; ++k) d.run();  // the last finish's reservation runs out
        EXPECT_EQ(sched.linger_blocks_total(), 0);
        EXPECT_EQ(bm.num_free_blocks(), 10);
    }
}

// ---------------------------------------------------------------------------
// A2 LPM age
// ---------------------------------------------------------------------------

// One running row at a time; every request ends after its prefill (max 1 token),
// so one admission per step. N (no hit) waits while a new request that hits A's
// cached prefix arrives every step (each is admitted the step it arrives, so none
// of them ages). Without age, LPM serves the six hits first. With age 3, N goes
// as soon as it has waited 3 steps.
TEST(LpmAge, AgedRequestOutranksEveryHit) {
    for (int32_t age : {0, 3}) {
        BlockManager bm(64, kBs, 8, true);
        SchedulerCore sched(bm, 512, 1, kBs, true);
        sched.enable_lpm_scheduling(true);
        sched.set_lpm_age_steps(age);
        Driver d(sched);
        const auto a = tokens(100, 64);
        d.add(1, a, 1);
        d.run();
        ASSERT_TRUE(d.done.count(1));
        d.step = 0;
        d.add(2, tokens(5000, 32), 1);  // N
        std::set<uint64_t> all = {2};
        for (uint64_t id = 10; id < 16; ++id) {
            d.add(id, concat(a, tokens(static_cast<int32_t>(id) * 100, 16)), 1);
            all.insert(id);
            d.run();
        }
        d.run_until_done(all);
        // schedule() ticks the clock first: at call k, N has waited k + 1 steps.
        EXPECT_EQ(d.first_step.at(2), age == 0 ? 6 : 2) << "age " << age;
        for (uint64_t id = 10; id < 16; ++id) EXPECT_EQ(d.first_cached.at(id), 64);
    }
}

// ---------------------------------------------------------------------------
// A2 LPM hold
// ---------------------------------------------------------------------------

// Pool 13, one running row. A and D (4 blocks each) run and end; LRU order then
// puts 5 never-used blocks first, A's 4 next, D's 4 last. R (16 + 80 tokens,
// 6 blocks) runs while B (A's 64 tokens + 16) waits behind it. R's growth takes
// the 4 spare blocks and one more: without the hold that is A's last block, with
// the hold it is one of D's. B then hits 48 tokens without the hold, 64 with it.
TEST(LpmHold, HeldHitSurvivesTheRunningRequestsGrowth) {
    for (bool hold : {false, true}) {
        BlockManager bm(13, kBs, 8, true);
        SchedulerCore sched(bm, 512, 1, kBs, true);
        sched.enable_lpm_scheduling(true);
        sched.set_lpm_hold(hold);
        Driver d(sched);
        const auto a = tokens(100, 64);
        d.add(1, a, 1);
        d.run();
        d.add(2, tokens(3000, 64), 1);
        d.run();
        d.add(3, tokens(6000, 16), 80);  // R
        d.run();
        ASSERT_TRUE(d.running(3));
        d.add(4, concat(a, tokens(8000, 16)), 1);  // B
        d.run();
        EXPECT_EQ(sched.num_lpm_holds(), hold ? 1 : 0);
        EXPECT_EQ(sched.held_blocks_total(), hold ? 4 : 0);
        d.run_until_done({3, 4});
        EXPECT_EQ(d.first_cached.at(4), hold ? 64 : 48) << "hold " << hold;
        EXPECT_EQ(d.preempted, 0);
        EXPECT_EQ(sched.lpm_holds_yielded(), 0);
        EXPECT_EQ(sched.num_lpm_holds(), 0) << "admission ends the hold";
        EXPECT_EQ(sched.held_blocks_total(), 0);
        EXPECT_EQ(bm.num_free_blocks(), 13) << "no reference leaked";
    }
}

// The hold ends on abort, when turned off, and when a running request finds no
// free block (it gives way; nothing is preempted). No reference leaks.
TEST(LpmHold, ReleasedOnAbortOnToggleAndWhenARunningRequestRunsShort) {
    enum Exit { kAbort, kToggle, kYield };
    for (Exit e : {kAbort, kToggle, kYield}) {
        // kYield: pool 9 = A's 4 + R's 6 - 1, so R's growth needs a held block.
        const int32_t pool = e == kYield ? 9 : 13;
        BlockManager bm(pool, kBs, 8, true);
        SchedulerCore sched(bm, 512, 1, kBs, true);
        sched.enable_lpm_scheduling(true);
        sched.set_lpm_hold(true);
        Driver d(sched);
        const auto a = tokens(100, 64);
        d.add(1, a, 1);
        d.run();
        d.add(3, tokens(6000, 16), 80);  // R: 6 blocks by its end
        d.run();
        d.add(4, concat(a, tokens(8000, 16)), 1);  // B
        d.run();
        ASSERT_EQ(sched.num_lpm_holds(), 1);
        if (e == kAbort) {
            sched.abort_request(4);
            EXPECT_EQ(sched.num_lpm_holds(), 0);
            EXPECT_EQ(sched.held_blocks_total(), 0);
            d.run_until_done({3});
        } else if (e == kToggle) {
            sched.set_lpm_hold(false);
            EXPECT_EQ(sched.num_lpm_holds(), 0);
            EXPECT_EQ(sched.held_blocks_total(), 0);
            d.run_until_done({3, 4});
        } else {
            d.run_until_done({3, 4});
            EXPECT_GE(sched.lpm_holds_yielded(), 1);
            EXPECT_EQ(d.preempted, 0) << "a hold gives way before any preemption";
            EXPECT_LT(d.first_cached.at(4), 64);
        }
        EXPECT_EQ(sched.num_lpm_holds(), 0);
        EXPECT_EQ(sched.held_blocks_total(), 0);
        EXPECT_EQ(bm.num_free_blocks(), pool) << "exit " << e;
    }
}

// With the fit cap and the hold, held blocks count in the cap. A ends with 4
// cached blocks; R (need 6) runs. B (A + 96 tokens, need 11) cannot run beside R
// and holds A's 4 blocks. N (need 4) arrived first and, at age 1, ranks ahead of
// B. Pool 14: 6 running + 4 held + 4 fits, N goes and B keeps its hold. Pool 13:
// 14 > 13, but 6 + 4 fits without the hold, so B's hold gives way and N goes.
TEST(LpmHold, HeldBlocksCountInTheFitCapAndGiveWayToAPassingRequest) {
    for (int32_t pool : {14, 13}) {
        BlockManager bm(pool, kBs, 8, true);
        SchedulerCore sched(bm, 512, 2, kBs, true);
        sched.enable_lpm_scheduling(true);
        sched.set_fit_cap(true);
        sched.set_lpm_hold(true);
        sched.set_lpm_age_steps(1);
        // The block arithmetic above takes R's need as blocks(16 + 80). Under
        // the observed-output rule A's 1-token finish sets the estimate to 1
        // and R would reserve 64 output tokens (5 blocks), so pin the old rule.
        sched.set_fit_observed_output(false);
        Driver d(sched);
        const auto a = tokens(100, 64);
        d.add(1, a, 1);
        d.run();
        d.add(3, tokens(6000, 16), 80);              // R, need 6
        d.run();
        ASSERT_TRUE(d.running(3));
        d.add(5, tokens(9000, 48), 16);              // N, need 4
        d.add(4, concat(a, tokens(8000, 96)), 16);   // B, need 11
        d.run();
        EXPECT_TRUE(d.running(5)) << "pool " << pool;
        EXPECT_EQ(sched.get_request(4).status, RequestState::WAITING);
        EXPECT_EQ(sched.num_lpm_holds(), pool == 14 ? 1 : 0);
        EXPECT_EQ(sched.lpm_holds_yielded(), pool == 14 ? 0 : 1);
        d.run_until_done({3, 4, 5});
        EXPECT_EQ(d.preempted, 0);
        EXPECT_EQ(sched.num_lpm_holds(), 0);
        EXPECT_EQ(sched.running_need_blocks(), 0);
        EXPECT_EQ(bm.num_free_blocks(), pool);
    }
}

// ---------------------------------------------------------------------------
// A3
// ---------------------------------------------------------------------------

// C (no hit) arrives before B (hits A's prefix); the priority function makes the
// FCFS order explicit (lower id first). While R runs, Phase 1.5 gives B a cache
// priority. If the cache is then flushed, B's probe finds nothing and A3 puts it
// back behind C. Without the flush, B keeps its hit and goes first.
TEST(LpmA3, PriorityReturnsToFcfsWhenTheHitIsGone) {
    for (bool flush : {false, true}) {
        BlockManager bm(64, kBs, 8, true);
        SchedulerCore sched(bm, 512, 1, kBs, true);
        SchedulerPolicy pol;
        pol.priority_fn = [](const RequestView& v) { return static_cast<double>(v.req_id); };
        sched.set_policy(pol);
        sched.enable_lpm_scheduling(true);
        Driver d(sched);
        const auto a = tokens(100, 64);
        d.add(1, a, 1);
        d.run();
        d.add(2, tokens(6000, 16), 100);  // R keeps the one row busy
        d.run();
        d.add(5, tokens(7000, 32), 1);                 // C, FCFS first
        d.add(6, concat(a, tokens(8000, 16)), 1);      // B, has a hit
        d.run();                                       // Phase 1.5: B ranks first
        if (flush) bm.reset_prefix_cache();
        d.run();                                       // Phase 1.5 probes again
        d.run({2});                                    // R ends
        d.run_until_done({5, 6});
        if (flush) {
            EXPECT_LT(d.first_step.at(5), d.first_step.at(6)) << "B lost its hit and its place";
            EXPECT_EQ(d.first_cached.at(6), 0);
        } else {
            EXPECT_LT(d.first_step.at(6), d.first_step.at(5));
            EXPECT_EQ(d.first_cached.at(6), 64);
        }
    }
}


// ---------------------------------------------------------------------------
// Fit cap output reservation (observed output)
// ---------------------------------------------------------------------------

// Seeds the output estimate: request `id` (16-token prompt) finishes with
// exactly `out` output tokens.
void seed_output(Driver& d, uint64_t id, int32_t out) {
    d.add(id, tokens(70000 + int32_t(id) * 100, 16), 4096);
    for (int32_t k = 0; k < out - 1; ++k) d.run();
    d.run({id});
    ASSERT_TRUE(d.done.count(id));
}

TEST(FitCapOutput, EstimateStartsAtInitAndFollowsFinishes) {
    BlockManager bm(64, kBs, 8, false);
    SchedulerCore sched(bm, 512, 8, kBs, false);
    sched.set_fit_cap(true);
    EXPECT_DOUBLE_EQ(sched.fit_output_estimate(), SchedulerCore::kFitOutInitTokens);
    EXPECT_EQ(sched.fit_output_reserve(4096), 2 * SchedulerCore::kFitOutInitTokens);
    EXPECT_EQ(sched.fit_output_reserve(16), 16) << "the client cap still bounds the reserve";
    Driver d(sched);
    seed_output(d, 1, 8);
    EXPECT_DOUBLE_EQ(sched.fit_output_estimate(), 8.0) << "first finish sets the estimate";
    EXPECT_EQ(sched.fit_output_reserve(4096), SchedulerCore::kFitOutFloorTokens) << "2 x 8 < floor 64";
    seed_output(d, 2, 16);
    EXPECT_DOUBLE_EQ(sched.fit_output_estimate(), 8.0 + (16.0 - 8.0) / 8.0) << "EMA weight 1/8";
    EXPECT_EQ(sched.fit_output_finishes(), 2);
    // An abort does not feed the estimate.
    d.add(3, tokens(80000, 16), 4096);
    for (int32_t k = 0; k < 40; ++k) d.run();
    sched.abort_request(3);
    EXPECT_EQ(sched.fit_output_finishes(), 2);
    EXPECT_EQ(sched.running_need_blocks(), 0);
}

// Pool 20 blocks. With the estimate at 8 tokens, a request with a 64-token
// prompt and max_output_tokens 4096 reserves blocks(64 + 64) = 8, so two fit
// (16 <= 20). The old rule reserves blocks(64 + 4096) = 260 each: the second
// waits although both fit.
TEST(FitCapOutput, LargeMaxOutputNoLongerBlocksAdmissionsThatFit) {
    for (bool observed : {true, false}) {
        BlockManager bm(20, kBs, 8, false);
        SchedulerCore sched(bm, 512, 8, kBs, false);
        sched.set_fit_cap(true);
        sched.set_fit_observed_output(observed);
        Driver d(sched);
        seed_output(d, 1, 8);
        d.add(2, tokens(1000, 64), 4096);
        d.add(3, tokens(2000, 64), 4096);
        d.run();
        EXPECT_TRUE(d.running(2));
        if (observed) {
            EXPECT_TRUE(d.running(3)) << "8 + 8 blocks fit the 20-block pool";
            EXPECT_EQ(sched.running_need_blocks(), 16);
        } else {
            EXPECT_EQ(sched.get_request(3).status, RequestState::WAITING) << "old rule: 260 blocks each";
        }
        for (int32_t k = 0; k < 4; ++k) d.run({2, 3});
        EXPECT_TRUE(d.done.count(2) && d.done.count(3));
        EXPECT_EQ(sched.running_need_blocks(), 0);
    }
}

// A request that grows past its reservation raises it: the sum never counts
// less than the blocks the running set holds (no caching, so every used block
// belongs to a running request).
TEST(FitCapOutput, OutgrowingRequestRaisesTheSum) {
    BlockManager bm(40, kBs, 8, false);
    SchedulerCore sched(bm, 512, 8, kBs, false);
    sched.set_fit_cap(true);
    Driver d(sched);
    seed_output(d, 1, 8);  // reserve 64 output tokens
    d.add(2, tokens(1000, 16), 4096);
    d.run();
    EXPECT_EQ(sched.running_need_blocks(), 5) << "blocks(16 + 64)";
    for (int32_t k = 0; k < 120; ++k) {
        d.run();
        ASSERT_GE(sched.running_need_blocks(), 40 - bm.num_free_blocks()) << "step " << d.step;
        ASSERT_EQ(sched.running_need_blocks(), sched.get_request(2).fit_need_blocks);
    }
    EXPECT_GE(sched.running_need_blocks(), 8) << "16 + 121 tokens hold 9 blocks";
    d.run({2});
    EXPECT_EQ(sched.running_need_blocks(), 0);
}

// Finish, abort and preemption each return the sum to what the running set
// holds, and to 0 at the end, with reservations below the true output.
TEST(FitCapOutput, AccountingReturnsToZeroOnEveryExit) {
    BlockManager bm(10, kBs, 8, false);
    SchedulerCore sched(bm, 512, 8, kBs, false);
    sched.set_fit_cap(true);
    Driver d(sched);
    seed_output(d, 1, 8);  // reserve 64 output tokens: need 5 blocks each
    d.add(2, tokens(1000, 16), 4096);
    d.add(3, tokens(2000, 16), 4096);
    for (int32_t k = 0; k < 150; ++k) {
        d.run();
        int64_t sum = 0;
        for (uint64_t id : {2, 3})
            if (!d.done.count(id) && d.running(id)) sum += sched.get_request(id).fit_need_blocks;
            else if (!d.done.count(id)) ASSERT_EQ(sched.get_request(id).fit_need_blocks, 0);
        ASSERT_EQ(sched.running_need_blocks(), sum) << "step " << d.step;
        ASSERT_GE(sched.running_need_blocks(), 10 - bm.num_free_blocks()) << "step " << d.step;
    }
    EXPECT_GT(d.preempted, 0) << "two rows growing in 10 blocks must preempt";
    sched.abort_request(3);
    d.run({2});
    d.run_until_done({2});
    EXPECT_EQ(sched.running_need_blocks(), 0);
    EXPECT_EQ(bm.num_free_blocks(), 10);
}

// One step of `sched` with no row reporting finished. Returns what finished.
std::vector<FinishedRequestInfo> step_no_finish(SchedulerCore& sched, int32_t step) {
    const ScheduleResult& r = sched.schedule();
    const int32_t n = r.num_scheduled;
    std::vector<uint64_t> ids(r.req_ids.begin(), r.req_ids.begin() + n);
    std::vector<int32_t> tok(n, 900000 + step);
    std::unique_ptr<bool[]> fin(new bool[n > 0 ? n : 1]());
    sched.update_from_output(ModelOutput{n, ids.data(), nullptr, tok.data(), fin.get()});
    return sched.drain_finished();
}

// A request alone in the pool that grows past the whole pool cannot resume:
// its replay needs more blocks than exist. The scheduler ends it with a
// pool_limit finish instead of preempting and re-admitting it on every step.
TEST(FitCapOutput, ARequestLargerThanThePoolEndsWithAPoolLimitFinish) {
    BlockManager bm(4, kBs, 8, false);  // 64 tokens
    SchedulerCore sched(bm, 512, 8, kBs, false);
    const std::vector<int32_t> prompt = tokens(1000, 16);
    sched.add_request(7, prompt.data(), 16, 4096);
    std::vector<FinishedRequestInfo> fins;
    for (int32_t k = 0; k < 200 && fins.empty(); ++k) fins = step_no_finish(sched, k);
    ASSERT_EQ(fins.size(), 1u) << "the request must end by itself";
    EXPECT_EQ(fins[0].req_id, 7u);
    EXPECT_TRUE(fins[0].pool_limit);
    EXPECT_EQ(fins[0].num_prompt, 16);
    EXPECT_EQ(fins[0].num_gen, 49) << "64 tokens computed: 16 prompt + 48 output, plus the token sampled last";
    EXPECT_EQ(sched.num_running(), 0);
    EXPECT_EQ(sched.num_waiting(), 0);
    EXPECT_EQ(bm.num_free_blocks(), 4);
}

// A request preempted by another while its replay still fits the pool is not
// ended: it resumes and finishes on its own finished flag.
TEST(FitCapOutput, APreemptedRequestThatStillFitsIsNotEnded) {
    BlockManager bm(10, kBs, 8, false);
    SchedulerCore sched(bm, 512, 8, kBs, false);
    Driver d(sched);
    d.add(2, tokens(1000, 16), 4096);
    d.add(3, tokens(2000, 16), 4096);
    for (int32_t k = 0; k < 80 && d.preempted == 0; ++k) d.run();
    ASSERT_GT(d.preempted, 0);
    EXPECT_FALSE(d.done.count(2) || d.done.count(3)) << "both still fit a 160-token pool";
}


// ---------------------------------------------------------------------------
// Stay set
// ---------------------------------------------------------------------------

// Admission as tnd.serve's default sets it: LPM, fit cap, linger 1, and the
// stay set when `stay`.
void default_admission(SchedulerCore& s, bool stay) {
    s.enable_lpm_scheduling(true);
    s.set_fit_cap(true);
    s.set_fit_cap_linger_steps(1);
    s.set_kv_stay_set(stay);
}

// Pool 20. R (16 tokens + 40 output, need 4) runs the whole test. Conversation
// A comes back once (A1 -> A2), so A2's finish makes it a member: 9 blocks
// pinned. N (160 + 16, need 11) arrives: without the stay set the cap sees
// 4 + 11 <= 20 and N's allocation takes 9 never-used blocks and 2 of A's.
// A3 arrives 3 steps after A2's reply (linger 1 has run out). With the stay
// set N also counts the 9 pinned blocks (4 + 9 + 11 > 20) and waits; A3 hits
// all 144 tokens of A2's prompt. Without it A3 hits 96.
TEST(StaySet, AMissNeverTakesPartOfAPinnedConversation) {
    for (bool stay : {false, true}) {
        BlockManager bm(20, kBs, 8, true);
        SchedulerCore sched(bm, 512, 8, kBs, true);
        default_admission(sched, stay);
        Driver d(sched);
        d.add(9, tokens(9000, 16), 40);  // R
        const auto a1 = tokens(100, 128);
        d.add(1, a1, 1);
        d.run();  // R and A1 admitted; A1 ends
        ASSERT_TRUE(d.done.count(1));
        const auto a2 = concat(a1, tokens(7000, 16));
        d.add(2, a2, 1);
        d.run();  // A2 hits 128 and ends: A is a member
        ASSERT_TRUE(d.done.count(2));
        EXPECT_EQ(d.first_cached.at(2), 128);
        if (stay) {
            const auto st = sched.stay_set_stats();
            EXPECT_EQ(st.members, 1);
            EXPECT_EQ(st.pinned_blocks, 9);
        }
        d.add(3, tokens(5000, 160), 16);  // N
        d.run();
        d.run();
        EXPECT_EQ(sched.get_request(3).status, stay ? RequestState::WAITING : RequestState::RUNNING);
        d.add(4, concat(a2, tokens(8000, 16)), 1);  // A3, 3 steps after A2's reply
        d.run_until_done({3, 4, 9});
        // Without the stay set N's allocation took A's last 3 blocks (LRU
        // frees a request's deepest block first).
        EXPECT_EQ(d.first_cached.at(4), stay ? 144 : 96) << "stay " << stay;
        for (int32_t k = 0; k < 40; ++k) d.run();  // idle pins expire
        EXPECT_EQ(sched.stay_set_stats().pinned, 0);
        EXPECT_EQ(bm.num_free_blocks(), 20);
    }
}

// F3.3: the wake-up probe must not report a head the fit cap will refuse, and it
// must never strand a group that has nothing running -- linger and idle pins expire
// only inside schedule(), so a refused head there stops the clock for good.
TEST(StaySet, TheWakeUpProbeCountsPinsItCannotUseButNeverStrandsAnIdleGroup) {
    // (a) R runs (4 blocks), A holds 9 pins, N needs 11: 4 + 11 fits the pool but
    // 4 + 9 + 11 does not, so Phase 2 refuses N while the pins stand.
    {
        BlockManager bm(20, kBs, 8, true);
        SchedulerCore sched(bm, 512, 8, kBs, true);
        default_admission(sched, true);
        Driver d(sched);
        d.add(9, tokens(9000, 16), 60);  // R, runs throughout
        const auto a1 = tokens(100, 128);
        d.add(1, a1, 1);
        d.run();
        d.add(2, concat(a1, tokens(7000, 16)), 1);
        d.run();
        ASSERT_EQ(sched.stay_set_stats().pinned_blocks, 9) << "A did not become a member";
        d.add(3, tokens(5000, 160), 16);  // N, need 11
        d.run();
        ASSERT_EQ(sched.get_request(3).status, RequestState::WAITING);
        EXPECT_FALSE(sched.waiting_head_admissible())
            << "the probe promised a head the fit cap refuses while the pins hold";
    }
    // (b1) Pins fill the pool and NOTHING runs: Phase 2 rotates them in one step,
    // so the probe must say admissible at once. A refusal here stops the group's
    // clock and the pins never expire.
    {
        BlockManager bm(24, kBs, 8, true);
        SchedulerCore sched(bm, 512, 8, kBs, true);
        default_admission(sched, true);
        Driver d(sched);
        const auto a1 = tokens(100, 128), c1 = tokens(3000, 64);
        d.add(1, a1, 1);
        d.add(5, c1, 1);
        d.run();
        d.add(2, concat(a1, tokens(7000, 16)), 1);
        d.add(6, concat(c1, tokens(7100, 16)), 1);
        d.run();
        ASSERT_EQ(sched.stay_set_stats().pinned_blocks, 14) << "A and C did not both become members";
        ASSERT_EQ(sched.running_need_blocks(), 0) << "the rotation case needs an idle engine";
        const int64_t rot0 = sched.stay_set_stats().rotations;
        d.add(3, tokens(5000, 160), 16);  // N, need 11: 14 + 11 > 24
        EXPECT_TRUE(sched.waiting_head_admissible())
            << "an idle group was refused, so its clock would never tick again";
        d.run();
        EXPECT_GT(sched.stay_set_stats().rotations, rot0)
            << "the idle head was admitted without dropping a pin: the pool over-commits";
        EXPECT_EQ(sched.get_request(3).status, RequestState::RUNNING);
    }
    // (b2) The same strand through LINGER, which only expires inside schedule() and
    // which a pinned finish never reserves (`linger_add_` skips pinned). Stay set
    // off, so W2's finish lingers; nothing runs and linger plus N's need exceeds
    // the pool. The probe must still say admissible.
    {
        BlockManager bm(16, kBs, 8, true);
        SchedulerCore sched(bm, 512, 8, kBs, true);
        default_admission(sched, false);  // stay set off: every finish lingers
        Driver d(sched);
        const auto w1 = tokens(100, 128);
        d.add(1, w1, 1);
        d.run();
        d.add(2, concat(w1, tokens(7000, 16)), 1);
        d.run_until_done({1, 2}, 8);
        ASSERT_GT(sched.linger_blocks_total(), 0) << "the strand needs live linger";
        ASSERT_EQ(sched.running_need_blocks(), 0) << "the linger case needs an idle engine";
        d.add(3, tokens(5000, 200), 16);  // N: its need plus linger exceeds the pool
        EXPECT_TRUE(sched.waiting_head_admissible())
            << "linger reserved by finished requests refused the head and stopped the clock";
    }
    // (c) A turn floor keeps the pins of members below it, so a DUE head cannot
    // free them: Phase 2 refuses and the probe must agree.
    {
        BlockManager bm(20, kBs, 8, true);
        SchedulerCore sched(bm, 512, 8, kBs, true);
        default_admission(sched, true);
        sched.set_kv_stay_min_turns(5.0); // A finishes 2 turns: well under the floor
        sched.set_lpm_age_steps(1);       // the head becomes due on its 1st step
        Driver d(sched);
        d.add(9, tokens(9000, 16), 60);  // R
        const auto a1 = tokens(100, 128);
        d.add(1, a1, 1);
        d.run();
        d.add(2, concat(a1, tokens(7000, 16)), 1);
        d.run();
        ASSERT_EQ(sched.stay_set_stats().pinned_blocks, 9);
        d.add(3, tokens(5000, 160), 16);  // N, need 11
        d.run();
        d.run();  // past its due step
        ASSERT_EQ(sched.get_request(3).status, RequestState::WAITING);
        EXPECT_FALSE(sched.waiting_head_admissible())
            << "a floor keeps the pins, so the due head is still refused";
    }
}

// PLAN.md item 5: the LPM hold under a pin refusal. R runs (need 4); A, a
// member, pins 9 of the 20 blocks. N is a DIFFERENT conversation -- its prompt
// is A's first 32 tokens plus 80 new ones, so its last full block is not A's
// key -- and it hits exactly those 2 pinned blocks, so Phase 1.5 takes a hold
// on them (`hold_prefix` needs num_cached > 0). N needs 11: 4 + 11 fits the
// pool, 4 + 9 + 11 does not, so Phase 2 must refuse N on A's pins while the
// hold it just took stays live. A's successor A3 owns the pin, so the cap
// charges it none and admits it beside N. This pins the pin charges at
// scheduler_core.cpp:2228,2233 (Phase 2) and scheduler_core.cpp:871-880 (the
// probe's not-due arm): drop either and N is admitted here.
TEST(StaySet, TheHoldIsTakenForACachedHeadThatAnotherConversationsPinsRefuse) {
    BlockManager bm(20, kBs, 8, true);
    SchedulerCore sched(bm, 512, 8, kBs, true);
    default_admission(sched, true);
    sched.set_lpm_hold(true);  // A2 hold: a waiting hit keeps its blocks
    Driver d(sched);
    d.add(9, tokens(9000, 16), 40);  // R, need 4, runs throughout the pause
    const auto a1 = tokens(100, 128);
    d.add(1, a1, 1);
    d.run();  // R and A1 admitted; A1 ends
    ASSERT_TRUE(d.done.count(1));
    const auto a2 = concat(a1, tokens(7000, 16));
    d.add(2, a2, 1);
    d.run();  // A2 hits 128 and ends: A is a member
    ASSERT_TRUE(d.done.count(2));
    ASSERT_EQ(sched.stay_set_stats().pinned_blocks, 9);
    ASSERT_EQ(sched.running_need_blocks(), 4);

    // N: 112 tokens (2 shared blocks + 80 new), +64 output = 11 blocks.
    const auto n_prompt = concat(tokens(100, 32), tokens(5000, 80));
    d.add(3, n_prompt, 64);
    const int64_t refusals = sched.fit_cap_refusals();
    d.run();
    EXPECT_EQ(sched.get_request(3).status, RequestState::WAITING)
        << "N's need plus A's pins exceed the pool";
    EXPECT_GT(sched.fit_cap_refusals(), refusals) << "Phase 2 refused N on the pins";
    EXPECT_EQ(sched.num_lpm_holds(), 1) << "the hold on N's hit must survive the refusal";
    EXPECT_EQ(sched.held_blocks_total(), 2);
    EXPECT_EQ(sched.stay_set_stats().pinned_blocks, 9);
    EXPECT_FALSE(sched.waiting_head_admissible())
        << "the probe promises a head the pins refuse and wakes a convoy for nothing";

    // A's successor arrives while N waits: its own pins are the room it asks
    // for, so it is admitted; its need then joins the set that refuses N.
    d.add(4, concat(a2, tokens(8000, 16)), 16);
    const int64_t refusals2 = sched.fit_cap_refusals();
    d.run();
    EXPECT_TRUE(d.running(4)) << "the owner of the pins is not charged for them";
    EXPECT_EQ(sched.get_request(3).status, RequestState::WAITING);
    EXPECT_GT(sched.fit_cap_refusals(), refusals2) << "A3's need joins the refusal";
    EXPECT_EQ(sched.num_lpm_holds(), 1) << "A3's admission must not release N's hold";

    // The pin (and R) are what N waits for; when they let go N runs and every
    // submitted request completes, with no reference leaked.
    d.run_until_done({3, 4, 9});
    EXPECT_TRUE(d.done.count(3) && d.done.count(4) && d.done.count(9));
    EXPECT_EQ(sched.num_lpm_holds(), 0);
    EXPECT_EQ(sched.held_blocks_total(), 0);
    for (int32_t k = 0; k < 40; ++k) d.run();  // idle pins expire
    EXPECT_EQ(sched.stay_set_stats().pinned, 0);
    EXPECT_EQ(bm.num_free_blocks(), 20);
}

// Pool 24, R runs throughout (need 4). Members A (9 blocks pinned, joined
// first) and C (5 blocks pinned). N (need 11) does not fit beside the pins
// (4 + 14 + 11 > 24). With the bound at 3 steps (lpm_age_steps replaces B),
// N is due at its 3rd step and the rotation drops A, whole: C keeps all 5
// blocks and its next turn hits all of them. Without rotation N waits for R.
TEST(StaySet, RotationTakesWholeConversationsWithinTheBound) {
    for (int32_t bound : {0, 3}) {
        BlockManager bm(24, kBs, 8, true);
        SchedulerCore sched(bm, 512, 8, kBs, true);
        default_admission(sched, true);
        sched.set_lpm_age_steps(bound);
        Driver d(sched);
        d.add(9, tokens(9000, 16), 60);  // R
        const auto a1 = tokens(100, 128), c1 = tokens(3000, 64);
        d.add(1, a1, 1);
        d.add(5, c1, 1);
        d.run();
        const auto a2 = concat(a1, tokens(7000, 16)), c2 = concat(c1, tokens(7100, 16));
        d.add(2, a2, 1);
        d.run();  // A2 ends: A joins
        d.add(6, c2, 1);
        d.run();  // C2 ends: C joins
        ASSERT_TRUE(d.done.count(2) && d.done.count(6));
        auto st = sched.stay_set_stats();
        ASSERT_EQ(st.members, 2);
        ASSERT_EQ(st.pinned_blocks, 9 + 5);
        const int32_t n_added = d.step;
        d.add(3, tokens(5000, 160), 16);  // N
        for (int32_t k = 0; k < 4; ++k) d.run();
        st = sched.stay_set_stats();
        if (bound > 0) {
            ASSERT_TRUE(d.first_step.count(3));
            EXPECT_LE(d.first_step.at(3) - n_added, bound) << "admitted within the bound";
            EXPECT_EQ(st.rotations, 1);
            EXPECT_EQ(st.members, 1);
            EXPECT_EQ(st.pinned_blocks, 5) << "C keeps its whole chain";
        } else {
            EXPECT_FALSE(d.first_step.count(3));
            EXPECT_EQ(st.rotations, 0);
            EXPECT_EQ(st.pinned_blocks, 14);
        }
        d.add(7, concat(c2, tokens(8100, 16)), 1);  // C3
        d.run_until_done({3, 7, 9});
        EXPECT_EQ(d.first_cached.at(7), 80) << "C3 hits C2's whole prompt";
        for (int32_t k = 0; k < 40; ++k) d.run();
        EXPECT_EQ(bm.num_free_blocks(), 24);
    }
}

// A running row that needs a block when the only reclaimable ones are pinned
// drops one pinned conversation (whole) instead of preempting anyone. R
// reserves 64 output tokens (5 blocks: 5 + 5 pinned <= 12 admits it) and then
// writes 100 (8 blocks), past the 7 unpinned ones. A3 (128 tokens, need 9)
// waits beside R (5 + 9 > 12), so A's pin does not expire meanwhile.
TEST(StaySet, PressureDropsAPinBeforeAnyPreemption) {
    BlockManager bm(12, kBs, 8, true);
    SchedulerCore sched(bm, 512, 8, kBs, true);
    default_admission(sched, true);
    Driver d(sched);
    const auto a1 = tokens(100, 64);
    d.add(1, a1, 1);
    d.run();
    const auto a2 = concat(a1, tokens(7000, 16));
    d.add(2, a2, 1);
    d.run();  // A is a member: 5 blocks pinned
    ASSERT_EQ(sched.stay_set_stats().pinned_blocks, 5);
    d.add(9, tokens(9000, 16), 100);
    d.run();
    ASSERT_TRUE(d.running(9));
    d.add(3, concat(a2, tokens(8000, 48)), 1);  // A3
    d.run_until_done({9, 3}, 300);
    EXPECT_EQ(d.preempted, 0);
    EXPECT_EQ(sched.stay_set_stats().pressure, 1);
    for (int32_t k = 0; k < 40; ++k) d.run();  // A3's pin expires
    EXPECT_EQ(sched.stay_set_stats().pinned, 0);
    EXPECT_EQ(bm.num_free_blocks(), 12);
}

// A closed loop of 6 conversations whose turns need more than the pool: with
// k = 2 rounds every request is admitted within B + 2 turns, where B is the
// largest bound the scheduler reported. With k = 0 and fair admission off
// there is no bound (waits end only when a member's turn ends or the engine
// idles). With k = 0 and fair admission on (the default), k is the measured
// turns per ended session (rule 2) once one has ended, and the same B + 2
// turns holds.
TEST(StaySet, ClosedLoopWaitStaysWithinTheBound) {
    for (int arm : {0, 1, 2}) {  // 0: k = 0, fair off; 1: k = 0, fair on; 2: k = 2
        const double rounds = arm == 2 ? 2.0 : 0.0;
        BlockManager bm(40, kBs, 16, true);
        SchedulerCore sched(bm, 4096, 16, kBs, true);
        default_admission(sched, true);
        sched.set_kv_fair_admission(arm != 0);
        sched.set_kv_stay_rounds(rounds);
        Driver d(sched);
        constexpr int kConv = 6, kTurns = 6, kOut = 8;
        std::vector<std::vector<int32_t>> prompt(kConv);
        std::vector<int> turn(kConv, 0);
        std::map<uint64_t, int> conv_of;
        std::map<uint64_t, int32_t> added_at;
        uint64_t next = 1;
        auto submit = [&](int c) {
            conv_of[next] = c;
            added_at[next] = d.step;
            d.add(next, prompt[c], kOut);
            ++next;
        };
        for (int c = 0; c < kConv; ++c) {
            prompt[c] = tokens(1000 * (c + 1), 160);
            submit(c);
        }
        std::set<uint64_t> seen_done;
        int32_t max_wait = 0;
        int64_t max_bound = -1;
        double turn_steps = 0.0;
        for (int32_t k = 0; k < 4000 && static_cast<int>(seen_done.size()) < kConv * kTurns; ++k) {
            d.run();
            const auto st = sched.stay_set_stats();
            max_bound = std::max(max_bound, st.bound_steps);
            turn_steps = std::max(turn_steps, st.turn_steps);
            for (uint64_t id : d.done) {
                if (seen_done.count(id)) continue;
                seen_done.insert(id);
                const int c = conv_of.at(id);
                max_wait = std::max(max_wait, d.first_step.at(id) - added_at.at(id));
                if (++turn[c] < kTurns) {
                    prompt[c] = concat(concat(prompt[c], tokens(900000, kOut)), tokens(50000 + 100 * turn[c] + c, 16));
                    submit(c);
                }
            }
        }
        ASSERT_EQ(static_cast<int>(seen_done.size()), kConv * kTurns);
        if (arm == 2) {
            ASSERT_GT(max_bound, 0) << "demand exceeds the pool: a bound exists";
            EXPECT_LE(max_wait, max_bound + 2 * static_cast<int32_t>(std::ceil(turn_steps)))
                << "bound " << max_bound << " turn " << turn_steps;
            EXPECT_GT(sched.stay_set_stats().rotations + sched.stay_set_stats().rotation_skips, 0);
        } else if (arm == 1) {
            if (max_bound > 0)
                EXPECT_LE(max_wait, max_bound + 2 * static_cast<int32_t>(std::ceil(turn_steps)))
                    << "bound " << max_bound << " turn " << turn_steps;
        } else {
            EXPECT_EQ(max_bound, -1);
        }
        std::printf("[stay closed loop] arm %d: max wait %d steps, bound %lld, turn %.1f\n", arm,
                    max_wait, static_cast<long long>(max_bound), turn_steps);
        for (int32_t k = 0; k < 200; ++k) d.run();
        EXPECT_EQ(bm.num_free_blocks(), 40);
    }
}

// Overfull pool, every member has a turn waiting: the drop victim is the
// member whose turn was queued last (furthest from admission), not the
// earliest joined (nearest to admission).
//
// Part 1, the victim. Pool 20. A, B, C join in that order (5 blocks pinned
// each) and their next turns (240 tokens, need 16) are queued in that order
// behind R (need 5: 5 + 16 > 20). Demand (3 x 240 tokens) exceeds the pool
// (320). R outgrows its free blocks: the pin dropped is C's, and R's growth
// takes C's blocks. A's turn then hits A's whole chain (80 tokens); C's hits
// nothing. The old order dropped A, the conversation nearest admission.
//
// Part 2, the bound. A closed loop (zero think time: each conversation's next
// turn is queued the step its reply finishes) of 16 conversations on a pool
// that holds about 4 of them. With the host tier on and no
// set_kv_stay_rounds, the scheduler takes k = kStayHostTierRounds and labels
// it UNMEASURED; every request then waits at most B + T steps = k rounds.
// With the host tier off nothing changes: no bound.
TEST(StaySet, ClosedLoopOverfullDropsTheLatestQueued) {
    {
        BlockManager bm(20, kBs, 8, true);
        SchedulerCore sched(bm, 512, 8, kBs, true);
        default_admission(sched, true);
        Driver d(sched);
        std::vector<std::vector<int32_t>> p(3);
        for (int c = 0; c < 3; ++c) {
            p[c] = tokens(1000 * (c + 1), 64);
            d.add(10 + c, p[c], 1);
        }
        d.run();
        for (int c = 0; c < 3; ++c) {  // A, B, C join in that order
            p[c] = concat(p[c], tokens(7000 + 100 * c, 16));
            d.add(20 + c, p[c], 1);
            d.run();
        }
        ASSERT_EQ(sched.stay_set_stats().pinned_blocks, 15);
        d.add(9, tokens(9000, 16), 140);  // R: need 5, grows to 10 blocks
        d.run();
        ASSERT_TRUE(d.running(9));
        for (int c = 0; c < 3; ++c) {  // queued in join order, all blocked by R
            d.add(30 + c, concat(p[c], tokens(8000 + 1000 * c, 160)), 1);
            d.run();
        }
        EXPECT_FALSE(d.first_step.count(30));
        d.run_until_done({9, 30, 31, 32}, 600);
        EXPECT_EQ(d.preempted, 0);
        EXPECT_GE(sched.stay_set_stats().pressure, 1);
        EXPECT_EQ(d.first_cached.at(30), 80) << "A, queued first, keeps its whole chain";
        EXPECT_EQ(d.first_cached.at(32), 0) << "C, queued last, was the victim";
    }
    // Part 3 (2026-11-22, plan section 11): host tier off, wait factor c = 3
    // (set_kv_stay_wait_factor, off by default). A bound exists once a miss
    // has been admitted while the pool is overfull, and waits stay within it
    // plus one turn.
    int32_t no_bound_max_wait = 0;
    for (int arm : {0, 1, 2}) {  // 0 host off, 1 host on, 2 host off + wait factor
        const bool host = arm == 1;
        constexpr int32_t kPool = 48;
        BlockManager bm(kPool, kBs, 16, true);
        if (host) bm.enable_host_tier(4 * kPool, kPool);
        SchedulerCore sched(bm, 4096, 16, kBs, true);
        default_admission(sched, true);
        // Fair admission's own bound (rule 2) would replace the k and c
        // this part pins; StaySet.ClosedLoopWaitStaysWithinTheBound runs it.
        sched.set_kv_fair_admission(false);
        if (arm == 2) sched.set_kv_stay_wait_factor(3.0);
        Driver d(sched);
        constexpr int kConv = 16, kTurns = 6, kOut = 8;
        std::vector<std::vector<int32_t>> prompt(kConv);
        std::vector<int> turn(kConv, 0);
        std::map<uint64_t, int> conv_of;
        std::map<uint64_t, int32_t> added_at;
        uint64_t next = 1;
        auto submit = [&](int c) {
            conv_of[next] = c;
            added_at[next] = d.step;
            d.add(next, prompt[c], kOut);
            ++next;
        };
        for (int c = 0; c < kConv; ++c) {
            prompt[c] = tokens(1000 * (c + 1), 160);
            submit(c);
        }
        std::set<uint64_t> seen_done;
        int32_t max_wait = 0;
        int64_t max_bound = -1;
        double turn_steps = 0.0;
        bool unmeasured = false;
        for (int32_t k = 0; k < 20000 && static_cast<int>(seen_done.size()) < kConv * kTurns; ++k) {
            d.run();
            const auto st = sched.stay_set_stats();
            if (st.bound_steps > max_bound) {
                max_bound = st.bound_steps;
                turn_steps = st.turn_steps;
            }
            if (st.rounds > 0.0) {
                EXPECT_EQ(st.rounds, SchedulerCore::kStayHostTierRounds);
                EXPECT_TRUE(st.rounds_unmeasured);
                unmeasured = true;
            }
            for (uint64_t id : d.done) {
                if (seen_done.count(id)) continue;
                seen_done.insert(id);
                const int c = conv_of.at(id);
                max_wait = std::max(max_wait, d.first_step.at(id) - added_at.at(id));
                if (++turn[c] < kTurns) {
                    prompt[c] = concat(concat(prompt[c], tokens(900000, kOut)), tokens(50000 + 100 * turn[c] + c, 16));
                    submit(c);
                }
            }
        }
        ASSERT_EQ(static_cast<int>(seen_done.size()), kConv * kTurns) << "arm " << arm;
        std::printf("[stay overfull closed loop] arm %d: max wait %d steps, bound %lld, turn %.1f, rotations %lld\n",
                    arm, max_wait, static_cast<long long>(max_bound), turn_steps,
                    static_cast<long long>(sched.stay_set_stats().rotations));
        if (arm == 2) {
            EXPECT_FALSE(unmeasured);
            EXPECT_EQ(sched.stay_set_stats().wait_factor, 3.0);
            ASSERT_GT(max_bound, 0) << "a miss was measured: the wait factor gives a bound";
            EXPECT_LE(max_wait, max_bound + static_cast<int32_t>(std::ceil(turn_steps)));
            EXPECT_LT(max_wait, no_bound_max_wait);
        } else if (host) {
            ASSERT_TRUE(unmeasured) << "host tier on, pool overfull: k = 2 is in force";
            ASSERT_GT(max_bound, 0);
            // B = 2 x round - T, so B + T is 2 rounds.
            EXPECT_LE(max_wait, max_bound + static_cast<int32_t>(std::ceil(turn_steps)))
                << "every turn is admitted within 2 rounds";
        } else {
            EXPECT_FALSE(unmeasured);
            EXPECT_EQ(max_bound, -1) << "no host tier, no set_kv_stay_rounds: no bound, as before";
            no_bound_max_wait = max_wait;
        }
    }
}

// The off switch: a scheduler whose stay set was turned on and off again
// schedules exactly what one that never had it schedules (every step's ids,
// token counts and computed tokens), on a workload where the stay set on
// changes the schedule.
TEST(StaySet, OffSwitchRestoresTodaysOrderExactly) {
    auto fingerprint = [](int mode) {  // 0 never on, 1 on then off, 2 on
        BlockManager bm(24, kBs, 8, true);
        SchedulerCore sched(bm, 512, 8, kBs, true);
        default_admission(sched, mode != 0);
        if (mode == 1) sched.set_kv_stay_set(false);
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
        std::vector<std::vector<int32_t>> prompt(5);
        std::map<uint64_t, int> conv_of;
        std::vector<int> turn(5, 0);
        uint64_t next = 1;
        auto submit = [&](int c) {
            conv_of[next] = c;
            sched.add_request(next, prompt[c].data(), static_cast<int32_t>(prompt[c].size()), 4);
            ++next;
        };
        for (int c = 0; c < 5; ++c) {
            prompt[c] = tokens(1000 * (c + 1), 96 + 16 * c);
            submit(c);
        }
        std::vector<std::pair<int32_t, int>> pending;  // (step, conv): a think gap of 3 steps
        for (int32_t step = 0; step < 600; ++step) {
            for (auto it = pending.begin(); it != pending.end();) {
                if (it->first <= step) { submit(it->second); it = pending.erase(it); } else ++it;
            }
            const ScheduleResult& r = sched.schedule();
            const int32_t n = r.num_scheduled;
            mix(static_cast<uint64_t>(n));
            std::vector<uint64_t> ids(r.req_ids.begin(), r.req_ids.begin() + n);
            std::vector<int32_t> tok(n, 900000 + step);
            std::unique_ptr<bool[]> fin(new bool[n > 0 ? n : 1]());
            for (int32_t i = 0; i < n; ++i) {
                mix(ids[i]);
                mix(static_cast<uint64_t>(r.num_scheduled_tokens[i]));
                mix(static_cast<uint64_t>(r.num_computed_tokens[i]));
            }
            sched.update_from_output(ModelOutput{n, ids.data(), nullptr, tok.data(), fin.get()});
            for (const auto& f : sched.drain_finished()) {
                const int c = conv_of.at(f.req_id);
                if (++turn[c] < 5) {
                    prompt[c] = concat(concat(prompt[c], std::vector<int32_t>(4, 900000)), tokens(60000 + 50 * turn[c] + c, 16));
                    pending.emplace_back(step + 3, c);
                }
            }
        }
        return h;
    };
    const uint64_t never = fingerprint(0), off = fingerprint(1), on = fingerprint(2);
    EXPECT_EQ(never, off);
    EXPECT_NE(never, on) << "the workload must be one the stay set changes";
}

// Arrival order under the host tier (SchedulerCore::set_kv_host_arrival_order). A closed loop of 16
// conversations on a pool that holds four turns: each conversation sends its next turn the step
// its last one finishes, the history as the prompt, capped at 240 tokens so the demand stays
// near 16 x 240 tokens. Pool 48 blocks, host slots `host_mult` x the pool, the spill gate on.
// `arrival` turns the rule on or off.
struct ArrivalRun {
    std::vector<int32_t> waits;        // per turn, steps from add to first scheduled
    std::vector<int32_t> seat_steps;   // first scheduled step, indexed by turn id - 1
    int32_t finished = 0;              // turns finished by the horizon
    int32_t preempted = 0;
    int32_t steps_in_force = 0;        // steps seat_order() was kArrival after the step
    int32_t steps_demand_over = 0;     // steps KvDemand's tokens passed the pool + the host slots
    int32_t steps_rule_disagreed = 0;  // steps in force while KvDemand alone passed pool + host
    int32_t max_members = 0;           // stay-set members at most, over the steps out of force
    int32_t members_in_force = 0;      // stay-set members at most, over the steps in force
    SchedulerCore::StaySetStats stats;
};

ArrivalRun run_closed_loop_with_host_tier(bool arrival, int32_t host_mult, int32_t horizon_steps) {
    constexpr int32_t kPool = 48;
    constexpr int kConv = 16, kTurns = 40, kOut = 8, kPromptCap = 240;
    BlockManager bm(kPool, kBs, 16, true);
    bm.enable_host_tier(host_mult * kPool, kPool);
    SchedulerCore sched(bm, 4096, 16, kBs, true);
    default_admission(sched, true);
    sched.set_host_spill_gate(true);
    sched.set_kv_host_arrival_order(arrival);
    Driver d(sched);
    std::vector<std::vector<int32_t>> prompt(kConv);
    std::vector<int> turn(kConv, 0);
    std::map<uint64_t, int> conv_of;
    std::map<uint64_t, int32_t> added_at;
    uint64_t next = 1;
    auto submit = [&](int c) {
        conv_of[next] = c;
        added_at[next] = d.step;
        d.add(next, prompt[c], kOut);
        ++next;
    };
    for (int c = 0; c < kConv; ++c) {
        prompt[c] = tokens(1000 * (c + 1), 160);
        submit(c);
    }
    ArrivalRun out;
    std::set<uint64_t> seen_done;
    for (int32_t k = 0; k < horizon_steps; ++k) {
        d.run();
        const bool in_force = (sched.seat_order() == SchedulerCore::SeatOrder::kArrival);
        const bool over = sched.kv_demand_stats().tokens >
                          sched.kv_pool_tokens() + int64_t{bm.host_slots().size()} * kBs;
        out.steps_in_force += in_force;
        out.steps_demand_over += over;
        out.steps_rule_disagreed += arrival ? (in_force && over) : 0;
        const int32_t members = sched.stay_set_stats().members;
        if (in_force) out.members_in_force = std::max(out.members_in_force, members);
        else out.max_members = std::max(out.max_members, members);
        for (uint64_t id : d.done) {
            if (seen_done.count(id)) continue;
            seen_done.insert(id);
            const int c = conv_of.at(id);
            if (++turn[c] < kTurns) {
                // The reply plus a new 16-token user message, the oldest tokens dropped past the cap.
                prompt[c] = concat(concat(prompt[c], tokens(900000, kOut)), tokens(50000 + 100 * turn[c] + c, 16));
                if (static_cast<int32_t>(prompt[c].size()) > kPromptCap)
                    prompt[c].erase(prompt[c].begin(), prompt[c].begin() + (prompt[c].size() - kPromptCap));
                submit(c);
            }
        }
    }
    out.seat_steps.assign(next - 1, -1);
    for (const auto& kv : d.first_step) {
        out.waits.push_back(kv.second - added_at.at(kv.first));
        out.seat_steps[kv.first - 1] = kv.second;
    }
    out.finished = static_cast<int32_t>(seen_done.size());
    out.preempted = d.preempted;
    out.stats = sched.stay_set_stats();
    return out;
}

int32_t percentile(std::vector<int32_t> v, double q) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[std::min(v.size() - 1, static_cast<size_t>(q * double(v.size())))];
}

// Turns seated before an earlier-arrived turn: pairs (a < b) with seat(a) > seat(b), counted over
// the turns that were seated.
int32_t seat_inversions(const std::vector<int32_t>& seat) {
    int32_t n = 0;
    for (size_t b = 1; b < seat.size(); ++b) {
        if (seat[b] < 0) continue;
        for (size_t a = 0; a < b; ++a)
            if (seat[a] >= 0 && seat[a] > seat[b]) ++n;
    }
    return n;
}

// Host slots 8 x the pool: the 16 conversations' 3,840 tokens fit the 48 + 384 blocks. seat_order()
// estimates the demand of the conversations in play (waiting first turns included, scaled to the
// conversations in play), so it holds on most steps, not all: 1,512 of 1,800 (2026-12-18). It seats turns in arrival order (no inversion), the p99 wait falls, and the
// turns finished by the horizon stay within 1 %. No row is preempted.
TEST(StaySet, ClosedLoopArrivalOrderCutsTheTailAtTheSameThroughput) {
    const ArrivalRun base = run_closed_loop_with_host_tier(false, 8, 1800);
    const ArrivalRun arr = run_closed_loop_with_host_tier(true, 8, 1800);
    const int32_t p99_base = percentile(base.waits, 0.99), p99_arr = percentile(arr.waits, 0.99);
    std::printf("[arrival order] default arm: p99 wait %d steps, %d turns finished, %d inversions; arrival order: "
                "p99 wait %d steps, %d turns finished, %d inversions, %d steps in force\n",
                p99_base, base.finished, seat_inversions(base.seat_steps), p99_arr, arr.finished,
                seat_inversions(arr.seat_steps), arr.steps_in_force);
    EXPECT_EQ(base.steps_in_force, 0) << "switched off: today's order";
    EXPECT_GT(seat_inversions(base.seat_steps), 0) << "the default arm reorders turns, or the run shows nothing";
    EXPECT_GT(arr.steps_in_force, 1800 / 2) << "the demand fits both tiers on most steps";
    EXPECT_EQ(arr.steps_demand_over, 0);
    EXPECT_EQ(seat_inversions(arr.seat_steps), 0) << "every turn is seated after the ones that arrived before it";
    EXPECT_EQ(arr.members_in_force, 0) << "no pin is held in force";
    EXPECT_LT(p99_arr, p99_base);
    EXPECT_LE(std::abs(arr.finished - base.finished), base.finished / 100) << "turns finished within 1 %";
    EXPECT_EQ(arr.preempted, 0);
    EXPECT_EQ(base.preempted, 0);
}

// Host slots 1 x the pool: 48 + 48 blocks hold 1,536 tokens and the 16 conversations need up to
// 3,840. The rule is never in force on a step where KvDemand alone passes pool + host (its own
// estimate is at least KvDemand's tokens), and out of force the stay set pins again, as today.
// With the in-play estimate it stays out of force for the whole run here (0 of 1,800 steps).
TEST(StaySet, ClosedLoopArrivalOrderStopsWhenDemandPassesPoolPlusHost) {
    const ArrivalRun arr = run_closed_loop_with_host_tier(true, 1, 1800);
    std::printf("[arrival order] host tier of 1 x the pool: demand over the two tiers on %d of 1800 steps, in force on %d "
                "(%lld flips), up to %d stay-set members out of force\n",
                arr.steps_demand_over, arr.steps_in_force, static_cast<long long>(arr.stats.arrival_order_flips),
                arr.max_members);
    EXPECT_GT(arr.steps_demand_over, 0) << "the run must pass the capacity";
    EXPECT_LT(arr.steps_in_force, 1800);
    EXPECT_EQ(arr.steps_rule_disagreed, 0) << "never in force while the demand passes the two tiers";
    EXPECT_EQ(arr.members_in_force, 0);
    EXPECT_GT(arr.max_members, 0) << "out of force the stay set holds members";
    EXPECT_EQ(arr.preempted, 0);
}

// Plan §17: with the host tier enabled, spilling, and sized for the
// conversations in play, waiting turns are seated in arrival order while the
// fit cap and linger remain active, and transitioning from kStaySet to
// kArrival releases all LPM holds and spills/unpins all stay-set pins.
TEST(StaySet, HostTierSeatsWaitingTurnsInArrivalOrder) {
    // (a) Default on, zero flags: arrival order when host tier has room;
    // fit cap and linger stay active while stay pins and LPM reorders stay off.
    {
        BlockManager bm(16, kBs, 8, true);
        bm.enable_host_tier(128, 64);
        SchedulerCore sched(bm, 512, 8, kBs, true);
        default_admission(sched, true);
        sched.set_lpm_hold(true);
        ASSERT_TRUE(sched.kv_host_arrival_order());
        EXPECT_EQ(sched.seat_order(), SchedulerCore::SeatOrder::kArrival);

        Driver d(sched);
        const auto a1 = tokens(100, 96);
        d.add(1, a1, 1);
        d.run();
        ASSERT_TRUE(d.done.count(1));
        EXPECT_GT(sched.linger_blocks_total(), 0) << "linger stays active under kArrival";

        // Second turn of A would pin under kStaySet; under kArrival it must not.
        const auto a2 = concat(a1, tokens(2000, 16));
        d.add(2, a2, 1);
        d.run();
        ASSERT_TRUE(d.done.count(2));
        EXPECT_EQ(sched.stay_set_stats().pinned, 0);
        EXPECT_EQ(sched.stay_set_stats().pinned_blocks, 0);
        EXPECT_EQ(sched.num_lpm_holds(), 0);
        EXPECT_EQ(sched.held_blocks_total(), 0);

        // Expire linger, then run R (need 13 of 16 blocks). Queue W_miss first,
        // then W_hit (which hits A2's 112-token prefix). Under kArrival, W_miss
        // keeps its arrival seat ahead of W_hit despite W_hit's cache hit.
        d.run();
        d.add(3, tokens(3000, 144), 64);  // R: need 13
        d.run();
        ASSERT_TRUE(d.running(3));
        const int64_t refusals0 = sched.fit_cap_refusals();
        d.add(4, tokens(4000, 144), 1);    // W_miss: need 10 (13 + 10 > 16)
        d.add(5, concat(a2, tokens(5000, 16)), 1);  // W_hit: hits 112 tokens, need 9 (10 + 9 > 16)
        d.run();
        EXPECT_EQ(sched.get_request(4).status, RequestState::WAITING);
        EXPECT_EQ(sched.get_request(5).status, RequestState::WAITING);
        EXPECT_GT(sched.fit_cap_refusals(), refusals0) << "fit_cap stays active under kArrival";
        EXPECT_EQ(sched.lpm_reorders(), 0);
        EXPECT_EQ(sched.num_lpm_holds(), 0);

        d.run_until_done({3, 4, 5});
        EXPECT_LT(d.first_step.at(4), d.first_step.at(5))
            << "older W_miss must be seated before newer W_hit in arrival order";
        EXPECT_EQ(d.preempted, 0);
    }

    // (b) Clean transition from kStaySet to kArrival (Trap 2): releases existing
    // LPM holds, spills and unpins stay pins, and restores arrival order on
    // already-queued waiting requests.
    {
        BlockManager bm(20, kBs, 8, true);
        bm.enable_host_tier(128, 64);
        SchedulerCore sched(bm, 512, 8, kBs, true);
        default_admission(sched, true);
        sched.set_lpm_hold(true);
        sched.set_kv_stay_service_order(false);
        sched.set_kv_host_arrival_order(false);
        EXPECT_EQ(sched.seat_order(), SchedulerCore::SeatOrder::kStaySet);

        Driver d(sched);
        d.add(9, tokens(9000, 16), 40);  // R: need 4
        const auto a1 = tokens(100, 128);
        d.add(1, a1, 2);
        d.run();
        d.run();
        ASSERT_TRUE(d.done.count(1));
        const auto a2 = concat(a1, tokens(7000, 16));
        d.add(2, a2, 2);
        d.run();
        d.run();
        ASSERT_TRUE(d.done.count(2));
        ASSERT_EQ(sched.stay_set_stats().pinned_blocks, 9);

        // Queue M_miss before M_hit; under kStaySet, LPM reorders M_hit ahead
        // (80 cached >= 144/2, so fair admission keeps its hit lead) and takes
        // an LPM hold on M_hit's prefix.
        d.add(3, tokens(5000, 144), 64);  // M_miss: need 13
        d.add(4, concat(tokens(100, 80), tokens(6000, 64)), 64);  // M_hit: hits 5 blocks, need 13
        d.run();
        ASSERT_EQ(sched.get_request(3).status, RequestState::WAITING);
        ASSERT_EQ(sched.get_request(4).status, RequestState::WAITING);
        ASSERT_GT(sched.num_lpm_holds(), 0);
        ASSERT_GT(sched.held_blocks_total(), 0);

        sched.set_kv_host_arrival_order(true);
        EXPECT_EQ(sched.seat_order(), SchedulerCore::SeatOrder::kArrival);
        EXPECT_EQ(sched.stay_set_stats().pinned, 0);
        EXPECT_EQ(sched.stay_set_stats().pinned_blocks, 0);
        EXPECT_EQ(sched.num_lpm_holds(), 0);
        EXPECT_EQ(sched.held_blocks_total(), 0);
        EXPECT_GT(sched.stay_set_stats().spilled_blocks, 0);

        d.run_until_done({3, 4, 9});
        EXPECT_LT(d.first_step.at(3), d.first_step.at(4))
            << "transition to kArrival must restore arrival order for waiting requests";
        EXPECT_EQ(sched.stay_set_stats().pinned_blocks, 0);
        EXPECT_EQ(sched.held_blocks_total(), 0);
        EXPECT_EQ(d.preempted, 0);
    }
}

// Plan §17: arrival order is off (kStaySet) when the host tier is disabled, its
// spill gate is closed, or live demand exceeds pool + host capacity (or window
// + host plane slots). Recovery uses live demand rather than HostSlotPool::used().
TEST(StaySet, ArrivalOrderIsOffWhenTheHostTierIsFull) {
    // (a) Host tier off -> kStaySet.
    {
        BlockManager bm(16, kBs, 8, true);
        SchedulerCore sched(bm, 512, 8, kBs, true);
        default_admission(sched, true);
        EXPECT_EQ(sched.seat_order(), SchedulerCore::SeatOrder::kStaySet);
    }

    // (b) Spill gate closed -> kStaySet.
    {
        BlockManager bm(16, kBs, 8, true);
        bm.enable_host_tier(128, 64);
        bm.set_host_spill_open(false);
        SchedulerCore sched(bm, 512, 8, kBs, true);
        default_admission(sched, true);
        EXPECT_EQ(sched.seat_order(), SchedulerCore::SeatOrder::kStaySet);
    }

    // (c) Pool (16 blocks = 256 tok) + host (16 blocks = 256 tok) = 512 tok.
    // 6 conversations x 128 tokens = 768 > 512 -> kStaySet; once those
    // conversations age out of KvDemand's horizon, HostSlotPool::used() remains
    // non-zero yet seat_order() recovers to kArrival (Trap 1).
    {
        BlockManager bm(16, kBs, 16, true);
        bm.enable_host_tier(16, 16);
        SchedulerCore sched(bm, 512, 16, kBs, true);
        default_admission(sched, true);
        Driver d(sched);

        std::vector<std::vector<int32_t>> convs(6);
        uint64_t next_id = 1;
        for (int c = 0; c < 6; ++c) {
            convs[c] = tokens(1000 * (c + 1), 128);
            d.add(next_id++, convs[c], 1);
        }
        // Cold start: 6 waiting requests * need 9 blocks * 16 = 864 > 512.
        EXPECT_EQ(sched.seat_order(), SchedulerCore::SeatOrder::kStaySet);
        d.run_until_done({1, 2, 3, 4, 5, 6}, 200);

        // Second and third turns so KvDemand's stats_due() refresh sees all 6
        // returning conversations (demand_last_.tokens > 512).
        for (int turn = 0; turn < 2; ++turn) {
            std::set<uint64_t> batch;
            for (int c = 0; c < 6; ++c) {
                convs[c] = concat(convs[c], tokens(50000 + 1000 * turn + 100 * c, 16));
                batch.insert(next_id);
                d.add(next_id++, convs[c], 1);
            }
            d.run_until_done(batch, 200);
        }
        EXPECT_EQ(sched.seat_order(), SchedulerCore::SeatOrder::kStaySet);
        EXPECT_GT(bm.host_tier_stats().slots_used, 0u);
        EXPECT_GT(sched.stay_set_stats().pinned + sched.stay_set_stats().rotations +
                      sched.stay_set_stats().expired + sched.stay_set_stats().pressure,
                  0);

        // Advance past KvDemand::kMinHorizon (256 steps) and send 2 turns of 6
        // small conversations (12 arrivals >= live) so demand_check_() runs and
        // drops the expired heavy conversations from demand_last_.
        for (int32_t k = 0; k < 300; ++k) d.run();
        for (int turn = 0; turn < 2; ++turn) {
            std::set<uint64_t> batch;
            for (int c = 0; c < 6; ++c) {
                const auto p = turn == 0
                    ? tokens(80000 + 1000 * c, 48)
                    : concat(tokens(80000 + 1000 * c, 48), tokens(90000 + 100 * c, 16));
                batch.insert(next_id);
                d.add(next_id++, p, 1);
            }
            d.run_until_done(batch, 50);
        }
        ASSERT_GT(bm.host_tier_stats().slots_used, 0u) << "HostSlotPool::used() never shrinks";
        EXPECT_EQ(sched.seat_order(), SchedulerCore::SeatOrder::kArrival)
            << "seat_order() must recover using live demand, not HostSlotPool::used()";
    }

    // (d) Plane-slot capacity check when planes are enabled.
    {
        BlockManager bm(32, kBs, 16, true);
        bm.enable_window_planes(4, kBs);
        bm.enable_host_tier(128, 64, /*num_host_planes=*/2);
        SchedulerCore sched(bm, 512, 16, kBs, true);
        default_admission(sched, true);
        for (int c = 0; c < 4; ++c) {
            const auto t = tokens(1000 * (c + 1), 64);
            sched.add_request(static_cast<uint64_t>(c + 1), t.data(), static_cast<int32_t>(t.size()), 1);
        }
        EXPECT_EQ(sched.seat_order(), SchedulerCore::SeatOrder::kArrival);
        for (int c = 4; c < 7; ++c) {
            const auto t = tokens(1000 * (c + 1), 64);
            sched.add_request(static_cast<uint64_t>(c + 1), t.data(), static_cast<int32_t>(t.size()), 1);
        }
        EXPECT_EQ(sched.seat_order(), SchedulerCore::SeatOrder::kStaySet)
            << "7 conversations in play exceed 4 window planes + 2 host plane slots";
    }
}

// ---------------------------------------------------------------------------
// Fair admission
// ---------------------------------------------------------------------------

// Stale start. Pool 19, prefill budget 64 tokens a step, caching on, the host
// tier off. A (64 tokens) runs and ends: 4 cached blocks. R (256 new tokens)
// and W (A's 64 + 32) arrive; R takes the step's 64 prompt tokens, W is
// fast-forwarded to 64 and then stops (no budget), holding no block. R's
// prefill then needs 16 blocks: 15 free and one of A's. When W is admitted,
// it must start at what is still cached, not at the 64 its first probe found.
// Before 2026-11-23 the probe was redone only with the host tier on, and W
// started past a block that was no longer cached.
TEST(StaleStart, WaitingRequestStartIsRedone) {
    BlockManager bm(19, kBs, 8, true);
    SchedulerCore sched(bm, 512, 8, kBs, true);
    sched.set_prefill_step_budget(64);
    Driver d(sched);
    const auto a = tokens(100, 64);
    d.add(1, a, 1);
    d.run();
    ASSERT_TRUE(d.done.count(1));
    d.add(2, tokens(5000, 256), 1);  // R
    d.add(3, concat(a, tokens(7000, 32)), 1);  // W
    int32_t hit_before_admission = -1;
    for (int32_t k = 0; k < 40 && !d.first_step.count(3); ++k) {
        const auto w = concat(a, tokens(7000, 32));
        BlockHasher h(kBs);
        std::vector<uint64_t> lo(6), hi(6);
        h.append_tokens(w.data(), static_cast<int32_t>(w.size()), lo.data(), hi.data());
        hit_before_admission = bm.prefix_hit_blocks(lo.data(), hi.data(), 6);
        d.run();
    }
    ASSERT_TRUE(d.first_step.count(3));
    EXPECT_LT(hit_before_admission, 4) << "R's prefill must evict one of A's blocks";
    EXPECT_LE(d.first_cached.at(3), hit_before_admission * kBs)
        << "W starts within what is cached when it is admitted";
    d.run_until_done({2, 3});
    EXPECT_EQ(bm.num_free_blocks(), 19);
}

// Rule 1. One running row; every request ends after its prefill. S (system
// prompt 64 tokens + slot header 16 + 16) is served first. O, a first request
// of another slot (system prompt + another header + 200 tokens: hit 64 of
// 280), waits. Each step a new first request of S's slot arrives (S's 80
// tokens of system prompt and header + 200 new: hit 80). Fair admission on:
// O is older and both hits are under half the prompt, so O goes first. Off:
// LPM puts every 80-hit ahead of O, the defect of.
// F3.5: under the convoy, fair admission is priced by the GROUP's round period,
// never by this rank's local gap (the ranks rendezvous, so a local gap prices one
// rank's compute), and it stays off until the layout table turns it on.
TEST(FairAdmission, TheConvoyIsPricedByTheGroupRoundAndStaysOffUntilItsRowSaysOn) {
    BlockManager bm(20, kBs, 8, true);
    SchedulerCore sched(bm, 512, 8, kBs, true);
    default_admission(sched, /*stay=*/false);
    sched.set_ep_convoy(true);
    EXPECT_FALSE(sched.stay_set_stats().fair)
        << "fair admission must stay off under EP until its row says on";
    // The fed value is inert while the switch is off (nothing reads step_ns_ema_:
    // every rule that does requires fair_active_).
    sched.note_group_step_ns(20'000'000);
    EXPECT_DOUBLE_EQ(sched.stay_set_stats().step_ms, 20.0);
    EXPECT_FALSE(sched.stay_set_stats().fair);
    sched.set_kv_fair_admission_ep(true);
    EXPECT_TRUE(sched.stay_set_stats().fair);
    sched.note_group_step_ns(20'000'000);
    EXPECT_NEAR(sched.stay_set_stats().step_ms, 20.0, 1e-9)
        << "the group's round period is the step time under EP";
    // A local gap must NOT overwrite it: schedule() measures nothing under EP.
    Driver d(sched);
    d.add(1, tokens(1, 64), 8);
    d.run();
    d.run();
    EXPECT_NEAR(sched.stay_set_stats().step_ms, 20.0, 1e-9)
        << "a local gap overwrote the group's step time under EP";
}

TEST(FairAdmission, OlderFirstTurnIsNotPassedByLongerSharedHits) {
    for (bool fair : {false, true}) {
        BlockManager bm(256, kBs, 8, true);
        SchedulerCore sched(bm, 512, 1, kBs, true);
        sched.enable_lpm_scheduling(true);
        sched.set_kv_fair_admission(fair);
        Driver d(sched);
        const auto sys = tokens(100, 64);
        const auto hdr_s = tokens(3000, 16), hdr_o = tokens(4000, 16);
        d.add(1, concat(concat(sys, hdr_s), tokens(9000, 16)), 1);  // S
        d.run();
        ASSERT_TRUE(d.done.count(1));
        d.step = 0;
        d.add(2, concat(concat(sys, hdr_o), tokens(5000, 200)), 1);  // O
        std::set<uint64_t> all = {2};
        for (uint64_t id = 10; id < 16; ++id) {
            d.add(id, concat(concat(sys, hdr_s), tokens(static_cast<int32_t>(id) * 1000, 200)), 1);
            all.insert(id);
            d.run();
        }
        d.run_until_done(all);
        EXPECT_EQ(d.first_step.at(2), fair ? 0 : 6) << "fair " << fair;
        EXPECT_EQ(d.first_cached.at(2), 64);
        for (uint64_t id = 10; id < 16; ++id) EXPECT_EQ(d.first_cached.at(id), 80);
        EXPECT_EQ(sched.stay_set_stats().first_turn_fcfs > 0, fair);
    }
}

// A closed loop whose sessions do not end inside the run
// gpt-oss, 120k-token sessions: 9 of 32 slots got no answer in 1,800 s). Zero
// think time: each conversation's next turn is queued the step its reply
// finishes. Pool 40 blocks, 8 conversations of 160 tokens growing 12 a turn,
// so about 3 fit.
struct LongSessions {
    int32_t min_turns = 0, max_turns = 0;
    int64_t share_steps = -1, bound_steps = -1;
    double slack = 0.0, session_turns = -1.0;
    int64_t rotations = 0;
    bool share_in_force = false;
    // The stats of the last step with the fair share in force: derived rule
    // (K x S / sqrt(rho)) or a fixed slack, K, m, and g.
    bool derived = false;
    double turns = 0.0, resident = 0.0, finish_gap = 0.0;
    int32_t convs = 0;
    int64_t last_bound = -1;
};

// slack: set_kv_fair_share_slack (< 0 derived, 0 the bound of L rounds, > 0 fixed). stay_rounds, age and wait_factor
// are the explicit k, --lpm-age-steps and wait factor c, which come before the fair share.
LongSessions run_long_sessions(double slack, bool planes, int kConv = 8, double stay_rounds = 0.0, int32_t age = 0,
                               double wait_factor = 0.0) {
    constexpr int kOut = 8, kSteps = 1500;
    BlockManager bm(40, kBs, 16, true);
    if (planes) bm.enable_window_planes(32, kBs);
    SchedulerCore sched(bm, 4096, 16, kBs, true);
    default_admission(sched, true);
    sched.set_kv_fair_share_slack(slack);
    if (stay_rounds > 0.0) sched.set_kv_stay_rounds(stay_rounds);
    if (age > 0) sched.set_lpm_age_steps(age);
    if (wait_factor > 0.0) sched.set_kv_stay_wait_factor(wait_factor);
    Driver d(sched);
    std::vector<std::vector<int32_t>> prompt(kConv);
    std::vector<int32_t> finished(kConv, 0);
    std::map<uint64_t, int> conv_of;
    std::set<uint64_t> seen;
    uint64_t next = 1;
    auto submit = [&](int c) {
        conv_of[next] = c;
        d.add(next, prompt[c], kOut);
        ++next;
    };
    for (int c = 0; c < kConv; ++c) {
        prompt[c] = tokens(1000 * (c + 1), 160);
        submit(c);
    }
    LongSessions out;
    for (int32_t k = 0; k < kSteps; ++k) {
        d.run();
        const auto st = sched.stay_set_stats();
        if (st.share_in_force) {
            out.share_in_force = true;
            out.bound_steps = st.bound_steps;
            out.share_steps = st.share_steps;
            out.slack = st.rounds;
            out.derived = st.share_derived;
            out.turns = st.share_turns;
            out.resident = st.share_resident;
            out.convs = st.share_convs;
            out.finish_gap = st.finish_gap_steps;
        }
        out.last_bound = st.bound_steps;
        for (uint64_t id : d.done) {
            if (!seen.insert(id).second) continue;
            const int c = conv_of.at(id);
            ++finished[c];
            // 12 tokens a turn (the reply and 4 new ones), capped so the
            // longest conversation still fits the pool (36 blocks).
            if (static_cast<int>(prompt[c].size()) < 400)
                prompt[c] = concat(concat(prompt[c], tokens(900000, kOut)), tokens(50000 + c, 4));
            submit(c);
        }
    }
    out.min_turns = *std::min_element(finished.begin(), finished.end());
    out.max_turns = *std::max_element(finished.begin(), finished.end());
    const auto st = sched.stay_set_stats();
    out.session_turns = st.session_turns;
    out.rotations = st.rotations + st.rotation_skips;
    return out;
}

// The bound of 2026-11-23 (slack 0) is L, the turns per ended session. None
// ends here, so L is never measured, no request becomes due, and the
// conversations that joined first keep the pool: one conversation gets 0
// turns while another gets 186. The fair share (the default) gives every
// conversation at least 10 turns in the same steps; its bound is the derived
// slack x conversations x the steps between two finishes, as the stats report it.
TEST(FairAdmission, ClosedLoopOfLongSessionsRotatesWithoutASessionEnd) {
    const LongSessions old_bound = run_long_sessions(0.0, false);
    const LongSessions share = run_long_sessions(-1.0, false);
    std::printf("[long sessions] bound of L rounds: turns per conversation %d..%d; fair share: %d..%d, share %lld steps, "
                "bound %lld\n",
                old_bound.min_turns, old_bound.max_turns, share.min_turns, share.max_turns,
                static_cast<long long>(share.share_steps), static_cast<long long>(share.bound_steps));
    EXPECT_LT(old_bound.session_turns, 0.0) << "no session ended, so L was never measured";
    EXPECT_FALSE(old_bound.share_in_force);
    EXPECT_LT(old_bound.min_turns, 2) << "the bound of L rounds left a conversation unserved";
    ASSERT_TRUE(share.share_in_force) << "overfull and finishing: the fair share is in force";
    EXPECT_TRUE(share.derived);
    EXPECT_NEAR(share.slack * double(share.share_steps), double(share.bound_steps), 1e-6);
    EXPECT_GT(share.rotations, 0);
    EXPECT_GE(share.min_turns, 10) << "fair share: every conversation was served";
}

// The slack is derived (plan section 14.8): B = K x S / sqrt(rho), rho = N / m
// at least 1, N the conversations in play, m the conversations the pool holds.
// 8 and 16 conversations on one pool: the more overfull one gets the smaller
// slack, and each bound is that formula on the stats it reports. A fixed slack
// (TND_KV_FAIR_SLACK), an explicit k of rounds and --lpm-age-steps each come
// before it, and slack 0 is the bound of L rounds.
TEST(FairAdmission, TheDerivedSlackFallsAsThePoolGetsMoreOverfullAndOverridesWin) {
    const LongSessions eight = run_long_sessions(-1.0, false, 8);
    const LongSessions sixteen = run_long_sessions(-1.0, false, 16);
    std::printf("[derived slack] 8 conversations: m %.0f, slack %.2f, bound %lld; 16: m %.0f, slack %.2f, bound %lld\n",
                eight.resident, eight.slack, static_cast<long long>(eight.bound_steps), sixteen.resident, sixteen.slack,
                static_cast<long long>(sixteen.bound_steps));
    for (const LongSessions *r : {&eight, &sixteen}) {
        ASSERT_TRUE(r->share_in_force);
        EXPECT_TRUE(r->derived);
        EXPECT_EQ(r->turns, SchedulerCore::kFairShareTurns);
        const double n = double(r->convs);
        const double share = n * r->finish_gap;  // S before it is rounded up
        const double rho = std::max(1.0, n / r->resident);
        EXPECT_EQ(r->bound_steps,
                  static_cast<int64_t>(std::ceil(SchedulerCore::kFairShareTurns * share / std::sqrt(rho))));
    }
    EXPECT_LT(sixteen.slack, eight.slack) << "the more overfull pool rotates sooner";

    const LongSessions fixed = run_long_sessions(2.0, false, 8);
    ASSERT_TRUE(fixed.share_in_force);
    EXPECT_FALSE(fixed.derived);
    EXPECT_EQ(fixed.bound_steps, static_cast<int64_t>(std::ceil(2.0 * double(fixed.convs) * fixed.finish_gap)));

    const LongSessions rounds = run_long_sessions(-1.0, false, 8, 3.0);
    EXPECT_FALSE(rounds.share_in_force) << "an explicit k of rounds comes before the fair share";
    EXPECT_GT(rounds.last_bound, 0);
    const LongSessions aged = run_long_sessions(-1.0, false, 8, 0.0, 50);
    EXPECT_EQ(aged.last_bound, 50) << "--lpm-age-steps comes before the fair share";
    const LongSessions factor = run_long_sessions(-1.0, false, 8, 0.0, 0, 4.0);
    EXPECT_FALSE(factor.share_in_force) << "a wait factor comes before the fair share";
}

// With window planes (DeepSeek-V4) the bound of L rounds stays the default:
// the fair share costs 10-23 hit points on the V4 replay shapes (plan section 14.4).
TEST(FairAdmission, TheFairShareDoesNotReachWindowPlanes) {
    const LongSessions v4 = run_long_sessions(-1.0, true);
    EXPECT_FALSE(v4.share_in_force);
    EXPECT_EQ(v4.slack, 0.0);
}

// ---------------------------------------------------------------------------
// Service order and pin pass
// ---------------------------------------------------------------------------

// Four conversations, a pool for three, the host tier on: the j8_2 shape in
// miniature (8 sessions of ~205k tokens on a 1x B200 pool that holds 7).
// Pool 36. A's first prompt is 176 tokens (need 12 with 4 output tokens), B,
// C and L 160 (need 11 with 8): A + B + C = 34 fit, L does not (45 > 36).
// A ends first (4 tokens against 8) and is pinned.
struct FourConversations {
    BlockManager bm;
    SchedulerCore sched;
    Driver d;
    std::vector<int32_t> a1, b1, c1, l1;
    explicit FourConversations(bool service = true, bool pin_pass = true)
        : bm(36, kBs, 16, true), sched(bm, 512, 16, kBs, true), d(sched) {
        bm.enable_host_tier(4 * 36, 36);
        default_admission(sched, true);
        sched.set_kv_host_arrival_order(false);  // pins stay-set service order & pin pass
        sched.set_kv_stay_service_order(service);
        sched.set_kv_stay_pin_pass(pin_pass);
        a1 = tokens(1000, 176);
        b1 = tokens(2000, 160);
        c1 = tokens(3000, 160);
        l1 = tokens(4000, 160);
        d.add(1, a1, 4);
        d.add(2, b1, 8);
        d.add(3, c1, 8);
        d.add(4, l1, 8);
    }
    // A's next turn: its prompt, its 4 reply tokens (Driver: 900000 + step) and 16 new tokens.
    std::vector<int32_t> a2() const {
        const int32_t s0 = d.first_step.at(1);
        std::vector<int32_t> reply;
        for (int32_t k = 0; k < 4; ++k) reply.push_back(900000 + s0 + k);
        return concat(concat(a1, reply), tokens(7000, 16));
    }
};

// The race. L (served 0 turns) waits for room; A (served 1) has just finished
// and its next turn A2 reaches the queue `gap` steps later (0: in the same
// step L is tried again). L takes A's room at the first step after A's finish
// whatever the gap, and A2 waits. Before 2026-11-24 the outcome depended on
// the gap: A2 queued in time ranked first by its hit and kept A's room
// (L was not due), and L waited for B and C to finish -- in j8_2 that order
// cost 850-2,300 decode steps of 40,960 output tokens (plan section 2).
TEST(StayService, TheLatecomerTakesTheFirstFinishersRoomWhateverTheGap) {
    for (int32_t gap : {0, 1, 3}) {
        FourConversations f;
        Driver& d = f.d;
        d.run();
        ASSERT_TRUE(d.running(1) && d.running(2) && d.running(3)) << "gap " << gap;
        ASSERT_FALSE(d.first_step.count(4)) << "L does not fit beside A, B and C";
        while (!d.done.count(1)) d.run();
        ASSERT_FALSE(d.done.count(2) || d.done.count(3));
        const int32_t a_end = d.step;  // the first schedule() that sees A finished
        for (int32_t k = 0; k <= gap; ++k) {
            if (k == gap) d.add(5, f.a2(), 4);
            if (k < gap || gap == 0) d.run();
        }
        if (gap > 0) d.run();
        ASSERT_TRUE(d.first_step.count(4)) << "gap " << gap;
        EXPECT_EQ(d.first_step.at(4), a_end) << "L is admitted at A's finish, gap " << gap;
        EXPECT_GT(d.first_cached.count(5) ? d.first_step.at(5) : d.step, a_end)
            << "A2 waits, gap " << gap;
        const auto st = f.sched.stay_set_stats();
        EXPECT_EQ(st.lag_rotations, 1) << "gap " << gap;
        EXPECT_EQ(st.lag_admissions, 1) << "gap " << gap;
        d.run_until_done({1, 2, 3, 4, 5}, 400);
        EXPECT_EQ(d.preempted, 0);
    }
}

// Behind a refused head that is not due, the requests whose conversation
// holds a pin are still admitted, while a wait bound is in force. After L
// took A's room, B and C finish and their next turns B2 and C2 queue behind
// A2: A2 ranks first by its hit (11 blocks, partly on the host, against 10)
// and is refused only because B's and C's pins count against it (11 + 20 +
// 13 > 36; 11 + 13 <= 36). B2 and C2 bring their own room (their pins already
// count against A2). Boundary: with no bound in force (no host-tier k, no
// --lpm-age-steps; KvDemand has not seen the pool overfull) the queue stops
// at A2 as before, since with no bound A2 would get in only when nothing runs.
TEST(StayPinPass, PinnedMembersPassARefusedHeadOnlyWithinABound) {
    for (int arm : {0, 1, 2}) {  // 0 pass + bound, 1 pass and no bound, 2 bound and the pass off
        FourConversations f(/*service=*/true, /*pin_pass=*/arm != 2);
        if (arm != 1) f.sched.set_lpm_age_steps(1000);  // a bound no request reaches here
        Driver& d = f.d;
        d.run();
        while (!d.done.count(1)) d.run();
        d.add(5, f.a2(), 4);
        d.run();
        ASSERT_TRUE(d.first_step.count(4)) << "arm " << arm << ": L took A's room";
        ASSERT_FALSE(d.first_step.count(5));
        while (!(d.done.count(2) && d.done.count(3))) d.run();
        const auto b2 = concat(concat(f.b1, std::vector<int32_t>(8, 0)), tokens(7100, 16));
        const auto c2 = concat(concat(f.c1, std::vector<int32_t>(8, 0)), tokens(7200, 16));
        // The replies the Driver wrote (900000 + step) make up B's and C's chains.
        std::vector<int32_t> rb, rc;
        for (int32_t k = 0; k < 8; ++k) {
            rb.push_back(900000 + d.first_step.at(2) + k);
            rc.push_back(900000 + d.first_step.at(3) + k);
        }
        d.add(6, concat(concat(f.b1, rb), tokens(7100, 16)), 4);
        d.add(7, concat(concat(f.c1, rc), tokens(7200, 16)), 4);
        (void)b2;
        (void)c2;
        const int32_t at = d.step;
        d.run();
        ASSERT_FALSE(d.first_step.count(5)) << "arm " << arm << ": A2 is refused";
        const bool passed = d.first_step.count(6) && d.first_step.at(6) == at &&
                            d.first_step.count(7) && d.first_step.at(7) == at;
        EXPECT_EQ(passed, arm == 0) << "arm " << arm;
        EXPECT_EQ(f.sched.stay_set_stats().pin_passes, arm == 0 ? 2 : 0) << "arm " << arm;
        d.run_until_done({1, 2, 3, 4, 5, 6, 7}, 600);
        EXPECT_EQ(d.preempted, 0);
    }
}

// A closed loop of equal conversations (no think time, every conversation
// six turns), four on a pool that holds three, the host tier on. With the
// service order (the default) no conversation falls more than one turn behind
// another, so they end within one turn of each other, and the loop takes
// fewer steps than with the rules off (the rule before 2026-11-24: one
// conversation fell 5 turns behind and ended 48 steps after the first). In
// this loop the rows end together, so the lagging request gets its room at
// an idle step; the Phase 1.5 order (lagging first) is what picks it.
TEST(StayService, ClosedLoopOfEqualConversationsEndsTogetherInFewerSteps) {
    struct Out { int32_t steps; int32_t spread; int32_t max_lag; };
    auto run = [](bool on) {
        BlockManager bm(36, kBs, 16, true);
        bm.enable_host_tier(4 * 36, 36);
        SchedulerCore sched(bm, 512, 16, kBs, true);
        default_admission(sched, true);
        sched.set_kv_host_arrival_order(false);  // pins stay-set service order
        sched.set_kv_stay_service_order(on);
        sched.set_kv_stay_pin_pass(on);
        Driver d(sched);
        constexpr int kConv = 4, kTurns = 6, kOut = 8;
        std::vector<std::vector<int32_t>> prompt(kConv);
        std::vector<int> turn(kConv, 0);
        std::vector<int32_t> last_end(kConv, -1);
        std::map<uint64_t, int> conv_of;
        uint64_t next = 1;
        auto submit = [&](int c) {
            conv_of[next] = c;
            d.add(next, prompt[c], kOut);
            ++next;
        };
        for (int c = 0; c < kConv; ++c) {
            prompt[c] = tokens(1000 * (c + 1), 160);
            submit(c);
        }
        std::set<uint64_t> seen;
        int32_t max_lag = 0;
        for (int32_t k = 0; k < 4000 && static_cast<int>(seen.size()) < kConv * kTurns; ++k) {
            d.run();
            for (uint64_t id : d.done) {
                if (seen.count(id)) continue;
                seen.insert(id);
                const int c = conv_of.at(id);
                ++turn[c];
                const auto [lo, hi] = std::minmax_element(turn.begin(), turn.end());
                max_lag = std::max(max_lag, *hi - *lo);
                if (turn[c] < kTurns) {
                    std::vector<int32_t> reply;
                    for (int32_t j = 0; j < kOut; ++j) reply.push_back(900000 + d.first_step.at(id) + j);
                    prompt[c] = concat(concat(prompt[c], reply), tokens(50000 + 100 * turn[c] + c, 16));
                    submit(c);
                } else {
                    last_end[c] = d.step;
                }
            }
        }
        EXPECT_EQ(static_cast<int>(seen.size()), kConv * kTurns) << "on " << on;
        EXPECT_EQ(d.preempted, 0);
        const auto [lo, hi] = std::minmax_element(last_end.begin(), last_end.end());
        return Out{d.step, *hi - *lo, max_lag};
    };
    const Out off = run(false), on = run(true);
    std::printf("[service order closed loop] off: %d steps, ends spread %d, max lag %d turns | "
                "on: %d steps, ends spread %d, max lag %d turns\n",
                off.steps, off.spread, off.max_lag, on.steps, on.spread, on.max_lag);
    EXPECT_LE(on.max_lag, 1) << "no conversation is more than one turn behind another";
    EXPECT_LT(on.steps, off.steps);
    EXPECT_LT(on.spread, off.spread);
}

// Plugin request context: the request context's cache key reaches the prefix hash. Two
// requests with the same tokens and the same key share the cached prefix; a
// different key, or no key, shares nothing.
TEST(RequestCtxCacheKey, DifferentKeysNeverShareAPrefix) {
    tnd_request_ctx a{}, b{};
    for (int i = 0; i < 16; ++i) a.cache_key[i] = b.cache_key[i] = static_cast<uint8_t>(i + 1);
    b.cache_key[15] ^= 0x80;  // differs only in the high word
    EXPECT_EQ(cache_key_lo(a), 0x0807060504030201ull);
    EXPECT_EQ(cache_key_hi(a), 0x100F0E0D0C0B0A09ull);
    EXPECT_EQ(cache_key_lo(b), cache_key_lo(a));
    EXPECT_NE(cache_key_hi(b), cache_key_hi(a));
    const tnd_request_ctx zero{};
    EXPECT_EQ(cache_key_lo(zero), 0u);
    EXPECT_EQ(cache_key_hi(zero), 0u);

    BlockManager bm(64, kBs, 8, true);
    SchedulerCore sched(bm, 512, 8, kBs, true);
    Driver d(sched);
    const auto t = tokens(100, 64);
    auto add = [&](uint64_t id, const tnd_request_ctx& c) {
        sched.add_request(id, t.data(), static_cast<int32_t>(t.size()), 2, TaskType::GENERATE, nullptr, 0,
                          cache_key_lo(c), cache_key_hi(c));
    };
    add(1, a);
    d.run_until_done({1});
    add(2, a);
    d.run_until_done({2});
    add(3, b);
    d.run_until_done({3});
    add(4, zero);
    d.run_until_done({4});
    EXPECT_EQ(d.first_cached[1], 0);
    EXPECT_GT(d.first_cached[2], 0) << "same key: the prefix is shared";
    EXPECT_EQ(d.first_cached[3], 0) << "different key: nothing shared";
    EXPECT_EQ(d.first_cached[4], 0) << "no key: nothing shared with a keyed request";
}

}  // namespace
}  // namespace tnd
