#include <gtest/gtest.h>
#include "csrc/core/tnd_c_api.h"
#include <vector>

TEST(C_API_Test, LifecycleAndStep) {
    // 1. Create Engine (num_blocks, block_size, max_tokens, max_seqs)
    TND_Engine engine = TND_CreateEngine(256, 16, 2048, 64);
    ASSERT_NE(engine, nullptr);

    // 2. Add an embedding request
    std::vector<int32_t> tokens = {101, 2054, 102};
    tnd_engine_add_request_embed(engine, /*req_id=*/1, tokens.data(), tokens.size());

    // 3. Step the engine
    int32_t num_scheduled = TND_Step(engine);
    EXPECT_EQ(num_scheduled, 1);

    // 4. Abort the request
    TND_AbortRequest(engine, 1);

    // 5. Teardown
    TND_DestroyEngine(engine);
}
