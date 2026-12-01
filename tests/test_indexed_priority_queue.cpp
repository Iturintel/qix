#include <gtest/gtest.h>
#include "csrc/core/indexed_priority_queue.h"

namespace tnd {
namespace {

TEST(IndexedPriorityQueueTest, PushAndPop) {
    IndexedPriorityQueue pq;
    pq.push(3.0f, 0);
    pq.push(1.0f, 1);
    pq.push(2.0f, 2);

    auto [p1, i1] = pq.pop();
    EXPECT_EQ(i1, 1);
    EXPECT_FLOAT_EQ(p1, 1.0f);

    auto [p2, i2] = pq.pop();
    EXPECT_EQ(i2, 2);
    EXPECT_FLOAT_EQ(p2, 2.0f);

    auto [p3, i3] = pq.pop();
    EXPECT_EQ(i3, 0);
    EXPECT_FLOAT_EQ(p3, 3.0f);
}

TEST(IndexedPriorityQueueTest, Peek) {
    IndexedPriorityQueue pq;
    pq.push(5.0f, 10);
    pq.push(2.0f, 20);

    auto [p, i] = pq.peek();
    EXPECT_EQ(i, 20);
    EXPECT_FLOAT_EQ(p, 2.0f);
    EXPECT_EQ(pq.size(), 2); // peek doesn't remove
}

TEST(IndexedPriorityQueueTest, Remove) {
    IndexedPriorityQueue pq;
    pq.push(1.0f, 0);
    pq.push(2.0f, 1);
    pq.push(3.0f, 2);

    pq.remove(1); // Remove middle element

    auto [p1, i1] = pq.pop();
    EXPECT_EQ(i1, 0);

    auto [p2, i2] = pq.pop();
    EXPECT_EQ(i2, 2);
}

TEST(IndexedPriorityQueueTest, RemoveNonexistent) {
    IndexedPriorityQueue pq;
    pq.push(1.0f, 0);
    pq.remove(999); // Should be a no-op
    EXPECT_EQ(pq.size(), 1);
}

TEST(IndexedPriorityQueueTest, UpdatePriority) {
    IndexedPriorityQueue pq;
    pq.push(3.0f, 0);
    pq.push(2.0f, 1);
    pq.push(1.0f, 2);

    pq.update_priority(0, 0.5f); // Make 0 highest priority

    auto [p, i] = pq.pop();
    EXPECT_EQ(i, 0);
    EXPECT_FLOAT_EQ(p, 0.5f);
}

TEST(IndexedPriorityQueueTest, Contains) {
    IndexedPriorityQueue pq;
    pq.push(1.0f, 42);
    EXPECT_TRUE(pq.contains(42));
    EXPECT_FALSE(pq.contains(99));

    pq.pop();
    EXPECT_FALSE(pq.contains(42));
}

TEST(IndexedPriorityQueueTest, Empty) {
    IndexedPriorityQueue pq;
    EXPECT_TRUE(pq.empty());
    EXPECT_EQ(pq.size(), 0);

    pq.push(1.0f, 0);
    EXPECT_FALSE(pq.empty());
    EXPECT_EQ(pq.size(), 1);
}

TEST(IndexedPriorityQueueTest, Clear) {
    IndexedPriorityQueue pq;
    pq.push(1.0f, 0);
    pq.push(2.0f, 1);
    pq.clear();
    EXPECT_TRUE(pq.empty());
    EXPECT_FALSE(pq.contains(0));
}

TEST(IndexedPriorityQueueTest, HeapInvariant) {
    IndexedPriorityQueue pq;

    // Insert in random-ish order
    float priorities[] = {5, 3, 8, 1, 9, 2, 7, 4, 6, 0};
    for (int i = 0; i < 10; ++i) {
        pq.push(priorities[i], i);
    }

    // Pop should come out sorted
    float prev = -1.0f;
    while (!pq.empty()) {
        auto [p, _] = pq.pop();
        EXPECT_GE(p, prev);
        prev = p;
    }
}

TEST(IndexedPriorityQueueTest, FCFSSimulation) {
    // Simulate FCFS: priority = arrival time
    IndexedPriorityQueue pq;
    for (int i = 0; i < 50; ++i) {
        pq.push(static_cast<float>(i), i);
    }

    // Remove some from middle (simulating preemption)
    pq.remove(10);
    pq.remove(25);
    pq.remove(40);

    EXPECT_EQ(pq.size(), 47);

    // Pop should give FCFS order, skipping removed
    int prev_idx = -1;
    while (!pq.empty()) {
        auto [p, idx] = pq.pop();
        EXPECT_GT(idx, prev_idx);
        EXPECT_NE(idx, 10);
        EXPECT_NE(idx, 25);
        EXPECT_NE(idx, 40);
        prev_idx = idx;
    }
}

TEST(IndexedPriorityQueueTest, Stress1000) {
    IndexedPriorityQueue pq;

    // Push 1000 elements
    for (int i = 0; i < 1000; ++i) {
        pq.push(static_cast<float>(999 - i), i);
    }
    EXPECT_EQ(pq.size(), 1000);

    // Remove every 3rd
    for (int i = 0; i < 1000; i += 3) {
        pq.remove(i);
    }

    // Update priorities for remaining
    for (int i = 1; i < 1000; i += 3) {
        if (pq.contains(i)) {
            pq.update_priority(i, static_cast<float>(i));
        }
    }

    // Pop all and verify order
    float prev = -1.0f;
    while (!pq.empty()) {
        auto [p, _] = pq.pop();
        EXPECT_GE(p, prev);
        prev = p;
    }
}

} // namespace
} // namespace tnd
