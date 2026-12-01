#ifndef TND_C_API_H
#define TND_C_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle to EngineCore
typedef void* TND_Engine;

// Create a new engine
TND_Engine TND_CreateEngine(int32_t num_blocks, int32_t block_size, int32_t max_tokens, int32_t max_seqs);

// Destroy the engine
void TND_DestroyEngine(TND_Engine engine);

// Add a request
void TND_AddRequest(TND_Engine engine, uint64_t req_id, const int32_t* tokens, int32_t num_tokens, int32_t max_new_tokens);

// Add an embedding request. Equivalent to TND_AddRequest with max_new_tokens=0
// and task=EMBED. Request retires after prefill completes; no sampling occurs.
void tnd_engine_add_request_embed(TND_Engine engine, uint64_t req_id,
                                  const int32_t* tokens, int32_t num_tokens);

// Step the engine (scheduling and batch assembly)
// Returns num_scheduled
int32_t TND_Step(TND_Engine engine);

// Get scheduled request IDs (caller provides buffer of size step_result)
void TND_GetScheduledReqIds(TND_Engine engine, uint64_t* out_req_ids);

// Abort a request
void TND_AbortRequest(TND_Engine engine, uint64_t req_id);

#ifdef __cplusplus
}
#endif

#endif // TND_C_API_H
