#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace tnd {

// PromptMemoryBudget: the prompt rows one step may carry, chosen per step from
// the device memory the KV pool does not need now.
//
// The model runner measures what a prompt step of R rows needs free (its
// transient: the memory probe's line, `tnd.memory_probe.step_margin`) and hands
// it over as a ladder of (rows, bytes). It also hands over the room: device
// bytes free beyond the mapped KV pool, the bytes of one KV block, and how many
// blocks the pool may still map.
//
// decide(need, pool) runs in SchedulerCore::schedule(), once per step:
//   * want: the blocks the pool should grow by so it holds `need` blocks,
//     rounded up to `grow_chunk` (one grow costs a device sync, so it grows in
//     large steps), and never so far that the room left is below the floor
//     rung's bytes plus `reserve`: the device bytes serving has taken outside
//     the pool since it settled, measured by the runner
//     (`kv_growth.Grower._grow_for_demand`), left for what serving allocates
//     after the growth;
//   * rows: the largest rung whose bytes fit the room left after that growth.
// The runner grows the pool by `want` at the next forward (the step formed
// with `want` already counted is the step in flight), then hands over the new
// room. Between growths the room is constant, so the choice changes only when
// the need does.
//
// Off (empty ladder, or no block size): decide returns {0, 0} and schedule()
// is unchanged. Pure arithmetic: tests/test_prompt_memory_budget.cpp.
class PromptMemoryBudget {
public:
    struct Decision {
        int32_t rows = 0;          // prompt rows this step may carry; 0 = no bound (off)
        int32_t want_blocks = 0;   // blocks the pool should grow by before the next step
    };

    // (rows, bytes) pairs, any order. Rungs with rows <= 0 or bytes < 0 are
    // dropped; the ladder is kept sorted by rows, ascending, with bytes made
    // non-decreasing (a larger step never needs less). `floor_rows`: the rung
    // the KV growth must leave room for (the smallest rung at or above it;
    // 0 = the smallest rung).
    void set_ladder(std::vector<std::pair<int32_t, int64_t>> rungs, int32_t floor_rows) {
        rungs.erase(std::remove_if(rungs.begin(), rungs.end(),
                                   [](const std::pair<int32_t, int64_t>& r) {
                                       return r.first <= 0 || r.second < 0;
                                   }),
                    rungs.end());
        std::sort(rungs.begin(), rungs.end());
        rungs.erase(std::unique(rungs.begin(), rungs.end(),
                                [](const std::pair<int32_t, int64_t>& a,
                                   const std::pair<int32_t, int64_t>& b) {
                                    return a.first == b.first;
                                }),
                    rungs.end());
        for (size_t i = 1; i < rungs.size(); ++i)
            rungs[i].second = std::max(rungs[i].second, rungs[i - 1].second);
        ladder_ = std::move(rungs);
        floor_bytes_ = 0;
        for (const auto& r : ladder_) {
            if (r.first >= floor_rows) {
                floor_bytes_ = r.second;
                break;
            }
        }
        if (!ladder_.empty() && floor_rows > ladder_.back().first)
            floor_bytes_ = ladder_.back().second;
    }

    // The room, after the runner mapped or measured: `headroom` device bytes
    // free beyond the mapped pool, `block_bytes` per KV block, `grow_room` blocks
    // the pool may still map, `grow_chunk` the least blocks one growth maps,
    // `reserve` the bytes a growth leaves above the floor rung (0: the growth
    // may take the room down to the floor rung exactly). The rung a step takes
    // still reads the whole room: the reserve is for later allocations, and a
    // step may use it until they come.
    void set_room(int64_t headroom, int64_t block_bytes, int64_t grow_room,
                  int64_t grow_chunk, int64_t reserve = 0) {
        headroom_ = std::max<int64_t>(0, headroom);
        block_bytes_ = std::max<int64_t>(0, block_bytes);
        grow_room_ = std::max<int64_t>(0, grow_room);
        grow_chunk_ = std::max<int64_t>(1, grow_chunk);
        reserve_ = std::max<int64_t>(0, reserve);
    }

    bool on() const { return !ladder_.empty() && block_bytes_ > 0; }

    // `need`: KV blocks the engine needs now; `pool`: blocks it has.
    Decision decide(int64_t need, int64_t pool) const {
        Decision d;
        if (!on())
            return d;
        int64_t want = 0;
        if (need > pool && grow_room_ > 0) {
            // what the room above the floor rung and the reserve can give, in
            // whole blocks
            const int64_t spare = (headroom_ - floor_bytes_ - reserve_) / block_bytes_;
            if (spare > 0) {
                const int64_t short_by = need - pool;
                want = ((short_by + grow_chunk_ - 1) / grow_chunk_) * grow_chunk_;
                want = std::min({want, spare, grow_room_});
            }
        }
        const int64_t room = headroom_ - want * block_bytes_;
        d.rows = ladder_.front().first;     // nothing fits: the smallest rung
        for (auto it = ladder_.rbegin(); it != ladder_.rend(); ++it) {
            if (it->second <= room) {
                d.rows = it->first;
                break;
            }
        }
        d.want_blocks = static_cast<int32_t>(std::max<int64_t>(0, want));
        return d;
    }

    // KV blocks the pool may still map: what decide() could ever ask for, the
    // room above the floor rung and the reserve, at most `grow_room`. 0 when the
    // budget is off or the runner said the pool cannot grow (grow_room 0), as
    // for a fixed pool (tensor parallelism, no KV growth).
    int64_t growable_blocks() const {
        if (!on() || grow_room_ <= 0)
            return 0;
        const int64_t spare = (headroom_ - floor_bytes_ - reserve_) / block_bytes_;
        return std::max<int64_t>(0, std::min(spare, grow_room_));
    }

    const std::vector<std::pair<int32_t, int64_t>>& ladder() const { return ladder_; }
    int64_t headroom() const { return headroom_; }
    int64_t floor_bytes() const { return floor_bytes_; }
    int64_t reserve() const { return reserve_; }

private:
    std::vector<std::pair<int32_t, int64_t>> ladder_;
    int64_t floor_bytes_ = 0;
    int64_t headroom_ = 0;
    int64_t block_bytes_ = 0;
    int64_t grow_room_ = 0;
    int64_t grow_chunk_ = 1;
    int64_t reserve_ = 0;
};

}  // namespace tnd
