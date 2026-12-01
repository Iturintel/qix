#pragma once

#include <cassert>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"

namespace tnd {

// Min-heap with O(log N) remove-by-id via index map.
// Supports push, pop, remove, update_priority — all O(log N).
//
// Request priority classes: each entry may carry an
// int32 class, the client's `priority` field. The order is lexicographic:
// the lower class first, then the lower key. Class 0 is the default. While
// every entry has class 0 the queue is "unclassed": it keeps no class array
// and compares keys only, so it orders exactly as it did before classes
// existed. The first push with a non-zero class switches it to classed (every
// earlier entry gets class 0) and it stays classed until clear(). It does not
// switch back when it empties: a running request of a non-zero class may still
// be outranked by the next arrival (SchedulerCore::arrival_preempt_).
class IndexedPriorityQueue {
public:
    void push(double priority, int32_t req_idx, int32_t cls = 0) {
        if (cls != 0 && !classed_) {
            classed_ = true;
            cls_.assign(heap_.size(), 0);
        }
        int32_t pos = static_cast<int32_t>(heap_.size());
        heap_.push_back({priority, req_idx});
        index_map_[req_idx] = pos;
        if (classed_) {
            cls_.push_back(cls);
            sift_up<true>(pos);
        } else {
            sift_up<false>(pos);
        }
    }

    std::pair<double, int32_t> pop() {
        assert(!heap_.empty());
        auto top = heap_[0];
        remove_at(0);
        return top;
    }

    std::pair<double, int32_t> peek() const {
        assert(!heap_.empty());
        return heap_[0];
    }

    void remove(int32_t req_idx) {
        auto it = index_map_.find(req_idx);
        if (it == index_map_.end()) return;
        remove_at(it->second);
    }

    // Changes the key; the entry keeps its class.
    void update_priority(int32_t req_idx, double new_priority) {
        auto it = index_map_.find(req_idx);
        if (it == index_map_.end()) return;
        int32_t pos = it->second;
        double old_priority = heap_[pos].first;
        heap_[pos].first = new_priority;
        if (classed_) [[unlikely]] {
            resift_classed(pos, new_priority < old_priority);
            return;
        }
        if (new_priority < old_priority) {
            sift_up<false>(pos);
        } else {
            sift_down<false>(pos);
        }
    }

    // update_priority with one hash lookup, for a caller that also needs to
    // know whether the key moved (the LPM loop's reorder count, F6). Returns
    // true when req_idx is not queued or its key differs from new_priority
    // (the same test as `priority_of(req_idx) != new_priority`). An equal key
    // leaves the heap as it is: update_priority would sift_down, and
    // sift_down moves an entry only past a strictly smaller child, which the
    // heap invariant rules out. So the order is the same either way.
    bool update_priority_if_changed(int32_t req_idx, double new_priority) {
        auto it = index_map_.find(req_idx);
        if (it == index_map_.end()) return true;
        int32_t pos = it->second;
        double old_priority = heap_[pos].first;
        if (!(old_priority != new_priority)) return false;
        heap_[pos].first = new_priority;
        if (classed_) [[unlikely]] {
            resift_classed(pos, new_priority < old_priority);
            return true;
        }
        if (new_priority < old_priority) {
            sift_up<false>(pos);
        } else {
            sift_down<false>(pos);
        }
        return true;
    }

    // The key req_idx sits under; NaN when it is not queued.
    double priority_of(int32_t req_idx) const {
        auto it = index_map_.find(req_idx);
        if (it == index_map_.end()) return std::numeric_limits<double>::quiet_NaN();
        return heap_[it->second].first;
    }

    // True once any entry had a non-zero class (sticky until clear()).
    bool classed() const { return classed_; }
    // The class of the head entry; 0 when unclassed. The heap must not be empty.
    int32_t peek_class() const {
        assert(!heap_.empty());
        return classed_ ? cls_[0] : 0;
    }

    bool contains(int32_t req_idx) const {
        return index_map_.find(req_idx) != index_map_.end();
    }

    bool empty() const { return heap_.empty(); }
    int32_t size() const { return static_cast<int32_t>(heap_.size()); }

    // Read-only access to entries for iteration (e.g., cache-aware reorder).
    const std::vector<std::pair<double, int32_t>>& entries() const { return heap_; }

    void clear() {
        heap_.clear();
        index_map_.clear();
        cls_.clear();
        classed_ = false;
    }

private:
    template <bool C>
    bool less(int32_t a, int32_t b) const {
        if constexpr (C) {
            if (cls_[a] != cls_[b]) return cls_[a] < cls_[b];
        }
        return heap_[a].first < heap_[b].first;
    }

    // The unclassed path is the pre-class body, kept small so callers inline
    // it as before (the step gate counts the instructions); the classed path
    // is out of line.
    void remove_at(int32_t pos) {
        if (classed_) [[unlikely]] {
            remove_at_classed(pos);
            return;
        }
        remove_at_impl<false>(pos);
    }

#if defined(__GNUC__)
    __attribute__((noinline))
#endif
    void remove_at_classed(int32_t pos) { remove_at_impl<true>(pos); }

#if defined(__GNUC__)
    __attribute__((noinline))
#endif
    void resift_classed(int32_t pos, bool up) {
        if (up) sift_up<true>(pos);
        else sift_down<true>(pos);
    }

    template <bool C>
    void remove_at_impl(int32_t pos) {
        int32_t last = static_cast<int32_t>(heap_.size()) - 1;
        index_map_.erase(heap_[pos].second);
        if (pos == last) {
            heap_.pop_back();
            if constexpr (C) cls_.pop_back();
            return;
        }
        heap_[pos] = heap_[last];
        if constexpr (C) cls_[pos] = cls_[last];
        index_map_[heap_[pos].second] = pos;
        heap_.pop_back();
        if constexpr (C) cls_.pop_back();
        // May need to sift up or down
        if (pos > 0 && less<C>(pos, parent(pos))) {
            sift_up<C>(pos);
        } else {
            sift_down<C>(pos);
        }
    }

    template <bool C>
    void sift_up(int32_t pos) {
        while (pos > 0) {
            int32_t p = parent(pos);
            if (less<C>(pos, p)) {
                swap_entries<C>(pos, p);
                pos = p;
            } else {
                break;
            }
        }
    }

    template <bool C>
    void sift_down(int32_t pos) {
        int32_t n = static_cast<int32_t>(heap_.size());
        while (true) {
            int32_t smallest = pos;
            int32_t l = left(pos);
            int32_t r = right(pos);
            if (l < n && less<C>(l, smallest)) smallest = l;
            if (r < n && less<C>(r, smallest)) smallest = r;
            if (smallest == pos) break;
            swap_entries<C>(pos, smallest);
            pos = smallest;
        }
    }

    template <bool C>
    void swap_entries(int32_t a, int32_t b) {
        index_map_[heap_[a].second] = b;
        index_map_[heap_[b].second] = a;
        std::swap(heap_[a], heap_[b]);
        if constexpr (C) std::swap(cls_[a], cls_[b]);
    }

    static int32_t parent(int32_t i) { return (i - 1) / 2; }
    static int32_t left(int32_t i) { return 2 * i + 1; }
    static int32_t right(int32_t i) { return 2 * i + 2; }

    std::vector<std::pair<double, int32_t>> heap_;
    absl::flat_hash_map<int32_t, int32_t> index_map_;
    std::vector<int32_t> cls_;  // parallel to heap_ while classed_, else empty
    bool classed_ = false;
};

} // namespace tnd
