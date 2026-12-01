#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace tnd {

// A min-heap of ids keyed by (key, depth, id), with lazy deletion.
//
// The LRFU eviction policy keeps one of these over the
// cached blocks that no request holds, and one over the cached window planes.
// pop_min() returns the id to evict next:
//   1. the lowest key;
//   2. on equal keys, the deepest block (a parent never leaves before its child);
//   3. on equal keys and depths, the lowest id (so the order is deterministic).
//
// remove() does not search the heap. It marks the id dead (a per-id stamp moves
// on), and pop_min() skips entries whose stamp is old. When dead entries
// outnumber live ones the heap is rebuilt from the live entries, so its size
// stays within 2 x live + kSlack.
class ScoredHeap {
public:
    // Ids are 0 .. n-1. Growing keeps every live entry.
    void resize(int32_t n) {
        stamp_.resize(static_cast<size_t>(n), 0u);
        live_.resize(static_cast<size_t>(n), 0u);
    }

    int32_t capacity() const { return static_cast<int32_t>(live_.size()); }
    int32_t size() const { return num_live_; }
    bool empty() const { return num_live_ == 0; }

    bool contains(int32_t id) const {
        return id >= 0 && id < capacity() && live_[static_cast<size_t>(id)] != 0;
    }

    // Insert id, or re-key it when it is already in the heap.
    void push(int32_t id, double key, int32_t depth) {
        if (contains(id)) remove(id);
        const size_t i = static_cast<size_t>(id);
        live_[i] = 1;
        ++num_live_;
        heap_.push_back(Entry{key, depth, id, stamp_[i]});
        std::push_heap(heap_.begin(), heap_.end(), &evicted_later);
        if (heap_.size() > 2 * static_cast<size_t>(num_live_) + kSlack) compact();
    }

    // Take id out. No-op when it is not in the heap.
    void remove(int32_t id) {
        if (!contains(id)) return;
        const size_t i = static_cast<size_t>(id);
        live_[i] = 0;
        ++stamp_[i];
        --num_live_;
    }

    // The id to evict next, removed from the heap; -1 when empty.
    int32_t pop_min() {
        while (!heap_.empty()) {
            std::pop_heap(heap_.begin(), heap_.end(), &evicted_later);
            const Entry e = heap_.back();
            heap_.pop_back();
            const size_t i = static_cast<size_t>(e.id);
            if (live_[i] != 0 && stamp_[i] == e.stamp) {
                live_[i] = 0;
                ++stamp_[i];
                --num_live_;
                return e.id;
            }
        }
        return -1;
    }

    // The id pop_min() would return, without removing it; -1 when empty.
    int32_t peek_min() {
        while (!heap_.empty()) {
            const Entry& e = heap_.front();
            const size_t i = static_cast<size_t>(e.id);
            if (live_[i] != 0 && stamp_[i] == e.stamp) return e.id;
            std::pop_heap(heap_.begin(), heap_.end(), &evicted_later);
            heap_.pop_back();
        }
        return -1;
    }

    // Live ids whose key is below `k`. A pruned walk from the root: an entry
    // with key >= k has only keys >= k below it (heap order), so the walk visits
    // the counted entries and their direct children only.
    int32_t count_below(double k) const {
        int32_t n = 0;
        if (heap_.empty()) return 0;
        std::vector<size_t> stack;
        stack.push_back(0);
        while (!stack.empty()) {
            const size_t r = stack.back();
            stack.pop_back();
            const Entry& e = heap_[r];
            if (!(e.key < k)) continue;
            const size_t i = static_cast<size_t>(e.id);
            if (live_[i] != 0 && stamp_[i] == e.stamp) ++n;
            const size_t c = 2 * r + 1;
            if (c < heap_.size()) stack.push_back(c);
            if (c + 1 < heap_.size()) stack.push_back(c + 1);
        }
        return n;
    }

    void clear() {
        for (const Entry& e : heap_) {
            const size_t i = static_cast<size_t>(e.id);
            if (live_[i] != 0 && stamp_[i] == e.stamp) {
                live_[i] = 0;
                ++stamp_[i];
            }
        }
        heap_.clear();
        num_live_ = 0;
    }

    // Heap entries, live and dead (for tests of the compaction bound).
    size_t heap_entries() const { return heap_.size(); }

private:
    static constexpr size_t kSlack = 1024;

    struct Entry {
        double key;
        int32_t depth;
        int32_t id;
        uint32_t stamp;
    };

    // std::*_heap keeps the "largest" element first. "Largest" here is the one
    // evicted first, so the comparator answers "is a evicted after b".
    static bool evicted_later(const Entry& a, const Entry& b) {
        if (a.key != b.key) return a.key > b.key;
        if (a.depth != b.depth) return a.depth < b.depth;
        return a.id > b.id;
    }

    void compact() {
        size_t w = 0;
        for (size_t r = 0; r < heap_.size(); ++r) {
            const Entry& e = heap_[r];
            const size_t i = static_cast<size_t>(e.id);
            if (live_[i] != 0 && stamp_[i] == e.stamp) heap_[w++] = e;
        }
        heap_.resize(w);
        std::make_heap(heap_.begin(), heap_.end(), &evicted_later);
    }

    std::vector<Entry> heap_;
    std::vector<uint32_t> stamp_;  // per id: entries with another stamp are dead
    std::vector<uint8_t> live_;    // per id: 1 while in the heap
    int32_t num_live_ = 0;
};

} // namespace tnd
