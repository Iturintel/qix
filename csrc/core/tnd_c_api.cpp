#include "csrc/core/tnd_c_api.h"
#include "csrc/core/engine_core.h"
#include <vector>

using namespace tnd;

TND_Engine TND_CreateEngine(int32_t num_blocks, int32_t block_size, int32_t max_tokens, int32_t max_seqs) {
    return new EngineCore(num_blocks, block_size, max_seqs, max_tokens, 256, true);
}

void TND_DestroyEngine(TND_Engine engine) {
    delete static_cast<EngineCore*>(engine);
}

void TND_AddRequest(TND_Engine engine, uint64_t req_id, const int32_t* tokens, int32_t num_tokens, int32_t max_new_tokens) {
    static_cast<EngineCore*>(engine)->add_request_raw(req_id, tokens, num_tokens, max_new_tokens);
}

void tnd_engine_add_request_embed(TND_Engine engine, uint64_t req_id,
                                  const int32_t* tokens, int32_t num_tokens) {
    static_cast<EngineCore*>(engine)->add_request_raw(
        req_id, tokens, num_tokens, /*max_output=*/0, TaskType::EMBED);
}

int32_t TND_Step(TND_Engine engine) {
    auto* core = static_cast<EngineCore*>(engine);
    BatchAssembler::AssembledBatch batch{};
    // B5: step_raw's finished out-param is now vector<FinishedRequestInfo>
    // (timing/count snapshots). This C API only needs num_scheduled.
    std::vector<FinishedRequestInfo> finished;
    const auto& result = core->step_raw(0, nullptr, nullptr, nullptr, nullptr, batch, finished);
    return result.num_scheduled;
}

void TND_GetScheduledReqIds(TND_Engine engine, uint64_t* out_req_ids) {
    // This is a bit simplified, ideally we'd return the actual IDs from the last step
}

void TND_AbortRequest(TND_Engine engine, uint64_t req_id) {
    static_cast<EngineCore*>(engine)->abort_request(req_id);
}
