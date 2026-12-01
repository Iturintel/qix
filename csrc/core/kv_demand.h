#pragma once

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace tnd {

// KvDemand: the KV the returning conversations ask the prefix cache to hold.
//
// A conversation is a chain of requests where each prompt extends the one
// before it. The engine knows no session ids, so a request is matched to a
// conversation by its prompt's block hashes: the key of a conversation is the
// hash of the last full block of its latest prompt, and the next turn's prompt
// contains that block. A request whose hashes contain no known key starts a
// new conversation.
//
// demand = the tokens (prompt + output) of every conversation that has come
// back at least once and was active within the horizon. The horizon is
// kHorizonGaps x the mean number of steps between two arrivals of one
// conversation (its turn period), at least kMinHorizon steps. When demand is larger than the pool, about
// pool / demand of the conversations can stay cached and the rest recompute
// their whole prompt every turn; no eviction policy changes that.
//
// Return evidence: the host tier's spill gate needs P(an evicted conversation comes
// back). Only conversations whose key block left the GPU while no turn of them
// ran count. One comes back: the scheduler sees it at the returning turn's
// first admission (note_return). One does not: stats(now, on_gpu) finds it
// idle past the horizon with its key gone from the GPU. Each such conversation
// adds one outcome to a ring of cumulative return counts, and evidence(N)
// reads the last N of them.
//
// A key "left" the GPU only if it was there: a turn that ends before its key
// block reached the GPU prefix map (an abort before its prompt was computed)
// gives no outcome. on_end puts the conversation's previous key back, so a
// retry of that turn matches the key its blocks really extend; a first turn
// aborted that way is forgotten.
//
// Cost: on_arrival looks up at most n hashes (n = prompt blocks; the scheduler
// has just hashed the same n blocks); stats() is O(conversations) and runs once
// per min(kStatsEvery, conversations) arrivals. Nothing runs per scheduler step.
class KvDemand {
public:
    static constexpr int64_t kMinHorizon = 256;
    static constexpr double kHorizonGaps = 4.0;
    static constexpr int32_t kStatsEvery = 32;
    static constexpr double kThinkWeight = 1.0 / 16.0;
    // Outcomes the evidence ring keeps.
    static constexpr int64_t kEvidenceCap = 4096;

    struct Stats {
        int32_t conversations = 0;  // returned at least once, active within the horizon
        int64_t tokens = 0;         // their prompt + output tokens
        int64_t horizon_steps = 0;
        int64_t tracked = 0;        // conversations in the table (all, not only returning)
    };

    // A request arrives with these prompt block hashes (low halves; hash_hi,
    // when given, the high halves, which the return evidence needs). Returns
    // its conversation id (an index into the table), or -1 with no full block.
    int32_t on_arrival(const uint64_t* hash_lo, int32_t n, int32_t prompt_tokens, int64_t step,
                       const uint64_t* hash_hi = nullptr) {
        last_think_ = -1;
        last_key_blocks_ = 0;
        if (n <= 0) return -1;
        int32_t id = -1;
        int32_t at = -1;
        for (int32_t i = n - 1; i >= 0; --i) {
            auto it = by_key_.find(hash_lo[i]);
            if (it == by_key_.end()) continue;
            id = it->second;
            at = i;
            by_key_.erase(it);
            break;
        }
        const uint64_t key = hash_lo[n - 1];
        const uint64_t key_hi = hash_hi != nullptr ? hash_hi[n - 1] : 0;
        if (id >= 0) {
            Conv& c = convs_[static_cast<size_t>(id)];
            // The turn period: arrival to arrival (the gap after a finish is
            // only the client's think time, 0 for a closed-loop client).
            const double gap = static_cast<double>(step - c.arrived_step);
            gap_mean_ += (gap - gap_mean_) / static_cast<double>(++gaps_);
            if (gaps_ > 4096) gaps_ = 4096;  // keeps following a changing workload
            // Think gap: the reply's finish to this arrival, for a follow-up
            // that came after its turn finished (the stay set's pin expiry).
            if (c.inflight == 0 && c.finished_step >= 0) {
                last_think_ = std::max<int64_t>(0, step - c.finished_step);
                // Mean idle gap (finish to the next turn), the clock of an expiry.
                think_mean_ += (double(last_think_) - think_mean_) / static_cast<double>(++thinks_);
                if (thinks_ > 4096) thinks_ = 4096;  // keeps following a changing workload
                // Return evidence: the previous turn ended, its key block was
                // on the GPU, and its outcome is open (or was counted as
                // expired: a late return). Whether its prefix was evicted is
                // known at this turn's first admission: the blocks [0, at] are
                // the previous prompt's.
                if (c.outcome != kOutcomeClosed && c.key_hi_known && c.key_cached)
                    last_key_blocks_ = at + 1;
            }
            // A new key: keep the one it replaces, which on_end puts back if
            // this turn ends before its key block reaches the GPU. A second
            // request with the same key (n samples, a retry of a finished
            // turn) keeps both the key and the saved one.
            if (key != c.key || key_hi != c.key_hi) {
                c.has_prev = true;
                c.prev_key = c.key;
                c.prev_key_hi = c.key_hi;
                c.prev_key_hi_known = c.key_hi_known;
                c.prev_key_cached = c.key_cached;
                c.prev_outcome = c.outcome;
                c.prev_tokens = c.tokens;
                c.key_cached = false;
            }
            ++c.turns;
        } else {
            if (!free_.empty()) {
                id = free_.back();
                free_.pop_back();
            } else {
                id = static_cast<int32_t>(convs_.size());
                convs_.emplace_back();
            }
            convs_[static_cast<size_t>(id)] = Conv{};
            convs_[static_cast<size_t>(id)].live = true;
        }
        Conv& c = convs_[static_cast<size_t>(id)];
        ++c.inflight;
        c.key = key;
        c.key_hi = key_hi;
        c.key_hi_known = hash_hi != nullptr;
        c.outcome = kOutcomeOpen;  // this turn's blocks: open until they come back or expire
        c.tokens = prompt_tokens;
        c.last_step = step;
        c.arrived_step = step;
        // Share of arrivals that continue a conversation (EMA, weight 1/16).
        return_share_ += kThinkWeight * ((c.turns >= 2 ? 1.0 : 0.0) - return_share_);
        // Two live requests with one prompt (n samples, a retry): the newer
        // one owns the key; the older one's conversation stays counted.
        auto [it, inserted] = by_key_.try_emplace(c.key, id);
        if (!inserted) it->second = id;
        ++arrivals_;
        ++since_stats_;
        return id;
    }

    // A request of conversation `id` ended with `total_tokens` in its
    // sequence (prompt + output). key_lo/key_hi: its key, the last full block
    // of its prompt as on_arrival saw it. key_cached: that block is in the GPU
    // prefix map (always for a request that finished: it computed its prompt;
    // for an aborted one, the scheduler looks). Call once per on_arrival that
    // returned id >= 0.
    //
    // key_cached false, the key still the conversation's, and no other
    // request of it in flight: the turn never put its key on the GPU, so
    // nothing of it can be evicted or come back. The arrival is undone: the
    // previous key, its outcome and its tokens come back (a retry matches
    // them), or, for a first turn, the conversation is closed and its key
    // forgotten (a retry starts a new one).
    void on_end(int32_t id, int64_t total_tokens, int64_t step, uint64_t key_lo, uint64_t key_hi,
                bool key_cached) {
        if (id < 0 || static_cast<size_t>(id) >= convs_.size() || !convs_[static_cast<size_t>(id)].live) return;
        Conv& c = convs_[static_cast<size_t>(id)];
        if (c.inflight > 0) --c.inflight;
        c.last_step = std::max(c.last_step, step);
        c.finished_step = step;
        const bool current = c.key == key_lo && (!c.key_hi_known || c.key_hi == key_hi);
        if (key_cached) {
            if (current)
                c.key_cached = true;
            else if (c.has_prev && c.prev_key == key_lo && (!c.prev_key_hi_known || c.prev_key_hi == key_hi))
                c.prev_key_cached = true;  // a newer turn took the key while this one ran
            c.tokens = std::max<int64_t>(c.tokens, total_tokens);
            return;
        }
        if (!current || c.key_cached || c.inflight > 0) return;
        auto it = by_key_.find(c.key);
        if (it != by_key_.end() && it->second == id) by_key_.erase(it);
        if (!c.has_prev) {
            c.outcome = kOutcomeClosed;  // stats() drops it once idle
            return;
        }
        c.key = c.prev_key;
        c.key_hi = c.prev_key_hi;
        c.key_hi_known = c.prev_key_hi_known;
        c.key_cached = c.prev_key_cached;
        c.outcome = c.prev_outcome;
        c.tokens = c.prev_tokens;
        c.has_prev = false;
        if (c.turns > 1) --c.turns;
        by_key_[c.key] = id;  // as on_arrival: the newest owner holds the key
    }
    // The conversation's latest turn finished: on_end with its current key,
    // cached.
    void on_finish(int32_t id, int64_t total_tokens, int64_t step) {
        if (id < 0 || static_cast<size_t>(id) >= convs_.size() || !convs_[static_cast<size_t>(id)].live) return;
        const Conv& c = convs_[static_cast<size_t>(id)];
        on_end(id, total_tokens, step, c.key, c.key_hi, true);
    }

    // Mean steps between two arrivals of one conversation; 0 before any
    // conversation came back.
    double turn_period() const { return gap_mean_; }
    // Steps from the reply's finish to the arrival on_arrival just matched
    // (a follow-up that came after its turn finished); -1 otherwise.
    int64_t last_think() const { return last_think_; }
    // The prompt blocks of the previous turn inside the prompt on_arrival just
    // matched (the key's position + 1), when that turn had finished and its
    // return outcome is still to be counted; 0 otherwise. The scheduler checks
    // them at the request's first admission and calls note_return.
    int32_t last_key_blocks() const { return last_key_blocks_; }
    // The epoch of the outcomes: close_outcomes() bumps it. A request carries
    // the epoch of its arrival; note_return ignores an older one.
    int32_t outcome_epoch() const { return epoch_; }

    // A returning turn of conversation `id` was admitted for the first time.
    // `evicted`: part of the previous prompt was not on the GPU (restored from
    // the host, or recomputed). An evicted return is one outcome "returned";
    // a turn whose prefix stayed on the GPU is no outcome (the host was not
    // needed). `epoch` is outcome_epoch() at the turn's arrival.
    void note_return(int32_t id, bool evicted, int32_t epoch) {
        if (epoch != epoch_ || !evicted) return;
        if (id < 0 || static_cast<size_t>(id) >= convs_.size() || !convs_[static_cast<size_t>(id)].live) return;
        note_outcome_(true);
        ++evicted_returned_;
        // The previous turn's outcome is counted: if on_end undoes this turn,
        // the key it puts back must not count again.
        convs_[static_cast<size_t>(id)].prev_outcome = kOutcomeClosed;
    }

    // reset_prefix_cache wiped every key without an eviction: no conversation
    // live now, and no turn waiting now, gets an outcome from it.
    void close_outcomes() {
        ++epoch_;
        for (Conv& c : convs_)
            if (c.live) c.outcome = c.prev_outcome = kOutcomeClosed;
    }

    // The last min(window, outcomes, kEvidenceCap - 1) outcomes: *returned of
    // *outcomes came back.
    void evidence(int64_t window, int64_t* returned, int64_t* outcomes) const {
        const int64_t n = std::max<int64_t>(0, std::min({window, ev_n_, kEvidenceCap - 1}));
        *outcomes = n;
        *returned = n > 0 ? ev_cum_[static_cast<size_t>(ev_n_ % kEvidenceCap)] -
                                ev_cum_[static_cast<size_t>((ev_n_ - n) % kEvidenceCap)]
                          : 0;
    }
    int64_t outcomes() const { return ev_n_; }
    int64_t evicted_returned() const { return evicted_returned_; }
    int64_t evicted_expired() const { return evicted_expired_; }
    // Share of recent arrivals that continued a conversation (EMA, weight
    // 1/16, starting at 1): about (turns - 1) / turns for multi-turn traffic,
    // 0 for unique single-turn prompts.
    double return_share() const { return return_share_; }
    // Turns of conversation id (1 = never came back), 0 if not live.
    int32_t turns_of(int32_t id) const {
        if (id < 0 || static_cast<size_t>(id) >= convs_.size() || !convs_[static_cast<size_t>(id)].live) return 0;
        return convs_[static_cast<size_t>(id)].turns;
    }
    // Turns of conversation id that have finished: the turns that arrived
    // less the ones still in flight (waiting or running). 0 if not live.
    // The stay set's service order compares conversations by it
    // (SchedulerCore::stay_service_lead_).
    int32_t served_of(int32_t id) const {
        if (id < 0 || static_cast<size_t>(id) >= convs_.size() || !convs_[static_cast<size_t>(id)].live) return 0;
        const Conv& c = convs_[static_cast<size_t>(id)];
        return std::max(0, c.turns - c.inflight);
    }
    // Tokens of conversation id (prompt + output of its latest turn), 0 if
    // the id is not live.
    int64_t tokens_of(int32_t id) const {
        if (id < 0 || static_cast<size_t>(id) >= convs_.size() || !convs_[static_cast<size_t>(id)].live) return 0;
        return convs_[static_cast<size_t>(id)].tokens;
    }

    // True once every min(kStatsEvery, live conversations) arrivals: the
    // caller then reads stats(). With few conversations the sum is cheap and
    // goes stale fast (8 conversations of 8 turns: 32 arrivals is half the
    // run), so it refreshes about once per conversation turn; O(1) amortised
    // per arrival either way.
    bool stats_due() const {
        const int64_t live = static_cast<int64_t>(convs_.size() - free_.size());
        return since_stats_ >= std::max<int64_t>(1, std::min<int64_t>(kStatsEvery, live));
    }

    int64_t horizon() const {
        return std::max<int64_t>(kMinHorizon, static_cast<int64_t>(kHorizonGaps * gap_mean_));
    }
    // How long a finished conversation stays idle before it counts as expired
    // in the return evidence: kHorizonGaps x the mean idle gap of the
    // conversations that did come back (finish to next arrival), at least
    // kMinHorizon steps. Idle time, not the turn period: a turn that waits in
    // the queue or runs is not idle. If idle gaps were exponential, 4 means
    // would call e^-4 = 1.8 % of the returning conversations expired first (a
    // late return still counts, note_return).
    int64_t expiry_horizon() const {
        return std::max<int64_t>(kMinHorizon, static_cast<int64_t>(kHorizonGaps * think_mean_));
    }

    // Drops conversations idle for more than two horizons (none with a request
    // in flight, so an id never changes owner under a running request), then
    // sums the rest.
    Stats stats(int64_t now) {
        return stats(now, [](uint64_t, uint64_t) { return true; });
    }
    // The same, and the return evidence: a conversation idle past
    // expiry_horizon() with nothing in flight, whose turn ended, whose key
    // block was on the GPU and is not now (on_gpu(lo, hi) false), is one
    // outcome "expired". Checked before the drop, so a conversation is
    // counted even when it passes both bounds between two calls.
    template <class OnGpu>
    Stats stats(int64_t now, OnGpu&& on_gpu) {
        Stats s;
        since_stats_ = 0;
        s.horizon_steps = horizon();
        const int64_t expiry = expiry_horizon();
        for (size_t i = 0; i < convs_.size(); ++i) {
            Conv& c = convs_[i];
            if (!c.live) continue;
            const int64_t idle = now - c.last_step;
            if (c.outcome == kOutcomeOpen && c.inflight == 0 && c.finished_step >= 0 &&
                c.key_hi_known && c.key_cached && idle > expiry && !on_gpu(c.key, c.key_hi)) {
                c.outcome = kOutcomeExpired;
                note_outcome_(false);
                ++evicted_expired_;
            }
            if (idle > 2 * s.horizon_steps && c.inflight == 0) {
                auto it = by_key_.find(c.key);
                if (it != by_key_.end() && it->second == static_cast<int32_t>(i)) by_key_.erase(it);
                c.live = false;
                free_.push_back(static_cast<int32_t>(i));
                continue;
            }
            ++s.tracked;
            if (c.turns >= 2 && idle <= s.horizon_steps) {
                ++s.conversations;
                s.tokens += c.tokens;
            }
        }
        return s;
    }

private:
    static constexpr uint8_t kOutcomeOpen = 0;     // no outcome counted for this turn yet
    static constexpr uint8_t kOutcomeExpired = 1;  // counted as expired (a late return still counts)
    static constexpr uint8_t kOutcomeClosed = 2;   // no outcome: a reset wiped the key
    void note_outcome_(bool returned) {
        if (ev_cum_.empty()) ev_cum_.assign(static_cast<size_t>(kEvidenceCap), 0);
        ev_cum_[static_cast<size_t>((ev_n_ + 1) % kEvidenceCap)] =
            ev_cum_[static_cast<size_t>(ev_n_ % kEvidenceCap)] + (returned ? 1 : 0);
        ++ev_n_;
    }
    struct Conv {
        uint64_t key = 0;
        uint64_t key_hi = 0;
        bool key_hi_known = false;
        bool key_cached = false;  // the key block reached the GPU prefix map (on_end)
        uint8_t outcome = kOutcomeOpen;
        // The key the latest arrival replaced, with its state; on_end puts it
        // back when that arrival ends before its key block is cached.
        bool has_prev = false;
        bool prev_key_hi_known = false;
        bool prev_key_cached = false;
        uint8_t prev_outcome = kOutcomeOpen;
        uint64_t prev_key = 0;
        uint64_t prev_key_hi = 0;
        int64_t prev_tokens = 0;
        int64_t tokens = 0;
        int64_t last_step = 0;     // last arrival or finish
        int64_t arrived_step = 0;  // last arrival
        int64_t finished_step = -1;  // last finish, -1 before the first
        int32_t turns = 1;
        int32_t inflight = 0;  // requests of this conversation not yet finished
        bool live = false;
    };
    std::unordered_map<uint64_t, int32_t> by_key_;
    std::vector<Conv> convs_;
    std::vector<int32_t> free_;
    double gap_mean_ = 0.0;
    int64_t gaps_ = 0;
    double think_mean_ = 0.0;  // mean finish-to-next-arrival gap (expiry_horizon)
    int64_t thinks_ = 0;
    int64_t last_think_ = -1;
    // Starts at 1: the first wave of a multi-turn run (8 sessions arriving
    // together) is pinned before any of them came back; unique prompts take
    // it below 1/2 in 11 arrivals (15/16 per arrival).
    double return_share_ = 1.0;
    int64_t arrivals_ = 0;
    int64_t since_stats_ = 0;
    int32_t last_key_blocks_ = 0;
    int32_t epoch_ = 0;
    // Return evidence: ev_cum_[t % kEvidenceCap] = returns among outcomes [0, t).
    std::vector<int64_t> ev_cum_;
    int64_t ev_n_ = 0;
    int64_t evicted_returned_ = 0;
    int64_t evicted_expired_ = 0;
};

}  // namespace tnd
