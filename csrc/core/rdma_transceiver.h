#pragma once

#include <cstdint>
#include <vector>
#include <memory>
#include <future>
#include <cuda_runtime.h>

namespace tnd {
namespace core {

/**
 * @brief Interface for transferring KV cache blocks between disaggregated nodes.
 */
class KvCacheTransceiver {
public:
    virtual ~KvCacheTransceiver() = default;

    /**
     * @brief Pushes KV cache blocks from the local node to a remote node.
     * @param request_id Unique identifier for the sequence/request.
     * @param local_src_ptrs List of local GPU pointers to the KV blocks.
     * @param block_size Size of a single block in bytes.
     * @return A future that resolves when the transfer is complete.
     */
    virtual std::future<bool> push_blocks(uint64_t request_id, 
                                          const std::vector<void*>& local_src_ptrs, 
                                          size_t block_size) = 0;

    /**
     * @brief Prepares to receive KV cache blocks from a remote node.
     * @param request_id Unique identifier for the sequence/request.
     * @param local_dst_ptrs List of local GPU pointers where blocks will be written.
     * @param block_size Size of a single block in bytes.
     */
    virtual void expect_blocks(uint64_t request_id, 
                               const std::vector<void*>& local_dst_ptrs, 
                               size_t block_size) = 0;
};

/**
 * @brief GPUDirect RDMA implementation using InfiniBand Verbs.
 */
class KvCacheTransceiverRDMA : public KvCacheTransceiver {
public:
    KvCacheTransceiverRDMA() {
        // Initialization mock
    }

    std::future<bool> push_blocks(uint64_t request_id, 
                                  const std::vector<void*>& local_src_ptrs, 
                                  size_t block_size) override {
        // In reality: 
        // 1. Resolve destination Node IP/QPN via request_id scheduling policy.
        // 2. Out-of-band message to get remote RKey and VAddr.
        // 3. Post IBV_WR_RDMA_WRITE for each block pointer.
        // 4. Return future tied to Completion Queue polling thread.
        std::promise<bool> p;
        p.set_value(true);
        return p.get_future();
    }

    void expect_blocks(uint64_t request_id, 
                       const std::vector<void*>& local_dst_ptrs, 
                       size_t block_size) override {
        // In reality:
        // 1. Wait for out-of-band request for RKey and VAddrs.
        // 2. Respond with our registered memory pointers.
        // 3. Post IBV_WR_RECV immediate data or rely purely on RDMA WRITE with IMM.
    }
};

} // namespace core
} // namespace tnd
