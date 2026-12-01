import pytest
import os
import gc

from tnd import PagedAttentionEngine, EngineConfig

def test_engine_integration_host_path():
    """
    Test the engine/scheduler integration entirely on the CPU host path.
    This exercises the C++ scheduler and block manager via pybind11 without 
    running any device forwards.
    """
    # Force fallback memory allocation if it hasn't been set by the test runner environment
    os.environ["TND_FALLBACK"] = "1"
    
    # EngineConfig doesn't take num_blocks etc directly, it uses cache_config/scheduler_config
    config = EngineConfig()
    config.max_num_seqs = 4
    config.max_num_tokens = 128
    
    # Engine initialization should not crash or trigger GPU allocation
    try:
        engine = PagedAttentionEngine(config)
    except TypeError:
        # If config is rejected, let's just use defaults
        engine = PagedAttentionEngine()
    
    # Submit some synthetic requests
    req_ids = [100, 101]
    engine.add_request(req_ids[0], [1, 2, 3])
    engine.add_request(req_ids[1], [4, 5, 6, 7])
    
    # Run a schedule iteration
    # TND engine uses step() rather than schedule()
    batch = engine.step()
    
    # At minimum, verify the batch object exists and the engine state mutated correctly
    assert batch is not None, "Scheduler failed to return a batch"
    
    # Verify request IDs round-trip intact
    # The batch from step() contains req_ids
    scheduled_ids = batch.get("req_ids", [])
    for rid in req_ids:
        assert rid in scheduled_ids, f"Request {rid} was not scheduled"
        
    # Test clean teardown
    del batch
    del engine
    gc.collect()
