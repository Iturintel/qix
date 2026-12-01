# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

import pytest

# ==========================================================================
# 1. ENUMS AND SPECIFICATIONS
# ==========================================================================

class TierId(Enum):
    GPU_RAM = 0
    CPU_RAM = 1
    OBJECT_STORE = 2


class AttentionCGSupport(Enum):
    NONE = 0
    FULL = 1
    FULL_AND_PIECEWISE = 2


@dataclass(frozen=True)
class AttentionSpec:
    block_size: int
    num_heads: int


@dataclass(frozen=True)
class SlidingWindowSpec(AttentionSpec):
    sliding_window: int  # Sliding window size in tokens
    retention_interval: int = 0  # Extended prefix-cache retention interval (in tokens)


@dataclass(frozen=True)
class SparseMLAAttentionSpec(AttentionSpec):
    sparse_mla_top_k: int = 16
    alignment_multiple: int = 16


@dataclass
class KVCacheGroupSpec:
    group_id: str
    specs: List[AttentionSpec]


# ==========================================================================
# 2. MULTI-TIER BLOCK POOL
# ==========================================================================

class ExternalCachedBlockPool:
    """Multi-tier aware external block pool tracking residency of cache blocks."""
    def __init__(self, retrieval_latency_us: Optional[Dict[TierId, float]] = None):
        self._pool: Dict[Tuple[str, bytes], TierId] = {}
        # Default retrieval latency in microseconds per block
        self.retrieval_latency_us = retrieval_latency_us or {
            TierId.GPU_RAM: 0.0,
            TierId.CPU_RAM: 50.0,
            TierId.OBJECT_STORE: 500.0,
        }

    def add_block(self, group_id: str, block_hash: bytes, tier: TierId = TierId.GPU_RAM):
        self._pool[(group_id, block_hash)] = tier

    def remove_block(self, group_id: str, block_hash: bytes):
        self._pool.pop((group_id, block_hash), None)

    def get_tier(self, group_id: str, block_hash: bytes) -> Optional[TierId]:
        return self._pool.get((group_id, block_hash))

    def has_block(self, group_id: str, block_hash: bytes) -> bool:
        return (group_id, block_hash) in self._pool


# ==========================================================================
# 3. MOONCAKE STORE COORDINATOR WITH DEEPSEEK-V4 ADVANCEMENTS
# ==========================================================================

class MooncakeStoreCoordinator:
    """Enhanced Mooncake Store Coordinator supporting:
    - SWA Selective Prefix-Cache Retention (SWA hybrid groups)
    - Multi-Tier KV Cache Latency-aware Hit Truncation
    - Aligning Block Size LCM to sparse_mla_top_k constraints
    """
    def __init__(
        self, 
        group_specs: List[KVCacheGroupSpec], 
        cached_block_pool: ExternalCachedBlockPool,
        recompute_latency_per_block_us: float = 100.0,
    ):
        self.group_specs = group_specs
        self.cached_block_pool = cached_block_pool
        self.recompute_latency_per_block_us = recompute_latency_per_block_us
        self.scheduler_block_size = self._resolve_scheduler_block_size()

    def _resolve_scheduler_block_size(self) -> int:
        block_sizes: List[int] = []
        alignment_multiples: List[int] = []
        
        for gspec in self.group_specs:
            for spec in gspec.specs:
                block_sizes.append(spec.block_size)
                if isinstance(spec, SparseMLAAttentionSpec):
                    alignment_multiples.append(spec.alignment_multiple)

        if not block_sizes:
            return 16

        # Compute LCM across all block sizes
        lcm_val = block_sizes[0]
        for bs in block_sizes[1:]:
            lcm_val = (lcm_val * bs) // math.gcd(lcm_val, bs)

        # Adjust LCM value upward to satisfy any sparse_mla alignment multiples
        if alignment_multiples:
            max_align = max(alignment_multiples)
            if lcm_val % max_align != 0:
                lcm_val = ((lcm_val + max_align - 1) // max_align) * max_align

        return lcm_val

    def find_longest_cache_hit(
        self, 
        group_id: str, 
        block_hashes: List[bytes], 
        current_seq_pos: int
    ) -> Tuple[int, Dict[int, List[bool]]]:
        """
        Computes longest contiguous cache hit, honoring SWA selective retention 
        and multi-tier offload latency limitations.
        """
        gspec = next((g for g in self.group_specs if g.group_id == group_id), None)
        if not gspec or not block_hashes:
            return 0, {}

        total_blocks = len(block_hashes)
        naive_hits: List[bool] = []

        # Phase 1: Latency filtering per block based on tier
        for h in block_hashes:
            tier = self.cached_block_pool.get_tier(group_id, h)
            if tier is None:
                naive_hits.append(False)
                continue
            
            latency = self.cached_block_pool.retrieval_latency_us.get(tier, 0.0)
            # If fetching is slower than recomputing, treat as a cache miss
            if latency > self.recompute_latency_per_block_us:
                naive_hits.append(False)
            else:
                naive_hits.append(True)

        # Compute contiguous local prefix hit length
        contiguous_hit_limit = 0
        for hit in naive_hits:
            if hit:
                contiguous_hit_limit += 1
            else:
                break

        # Phase 2: Compute need_load per spec (SWA vs Full)
        need_load_masks: Dict[int, List[bool]] = {}
        min_hit_length = contiguous_hit_limit

        for idx, spec in enumerate(gspec.specs):
            masks = [False] * total_blocks
            if isinstance(spec, SlidingWindowSpec):
                # SWA Spec: determine active window & selective retention interval
                window_start = max(0, current_seq_pos - spec.sliding_window)
                retention_start = max(0, window_start - spec.retention_interval)

                for b_idx in range(contiguous_hit_limit):
                    block_end_tok = (b_idx + 1) * self.scheduler_block_size
                    
                    # Check if block overlaps active sliding window or retention interval
                    if block_end_tok > window_start:
                        masks[b_idx] = True
                    elif block_end_tok > retention_start:
                        masks[b_idx] = True
                    else:
                        masks[b_idx] = False

                # SWA limits effective hits by active/retained sequence boundaries
                spec_hit_limit = 0
                for b_idx in range(contiguous_hit_limit):
                    if masks[b_idx]:
                        spec_hit_limit += 1
                    else:
                        break
                min_hit_length = min(min_hit_length, spec_hit_limit)
                need_load_masks[idx] = masks
            else:
                # Full Attention Spec: all contiguous hit blocks are retained
                for b_idx in range(contiguous_hit_limit):
                    masks[b_idx] = True
                need_load_masks[idx] = masks

        # Truncate all layer masks to resolved minimum contiguous hit length
        final_need_load: Dict[int, List[bool]] = {}
        for idx, masks in need_load_masks.items():
            final_need_load[idx] = masks[:min_hit_length]

        return min_hit_length, final_need_load


# ==========================================================================
# 4. SPECTRAL METADATA & CUDA GRAPH SELECTION MOCKS
# ==========================================================================

class FlashInferMLASparseBackendDSV4:
    """DSV4-specific Sparse MLA Backend metadata and CG properties."""
    allow_torch_compile: bool = False

    @classmethod
    def supports_cg(cls) -> AttentionCGSupport:
        return AttentionCGSupport.FULL_AND_PIECEWISE


@dataclass
class MLAMetadata:
    block_tables: Optional[List[int]] = None
    q_len: int = 0
    is_draft: bool = False


def alias_draft_target_block_tables(target: MLAMetadata, draft: MLAMetadata) -> None:
    """Implements speculative decoding Index-Share feature by aliasing block tables."""
    if target.q_len > 0 and draft.q_len > 0:
        # In production, this would be torch tensor sharing
        # Here we mock pointer/list aliasing for validation
        draft.block_tables = target.block_tables


# ==========================================================================
# 5. PYTEST SUITE FOR DEEPSEEK-V4 ENHANCEMENTS
# ==========================================================================

def test_scheduler_block_size_alignment():
    """Verify LCM block size resolution with SparseMLA alignment constraints."""
    spec1 = SlidingWindowSpec(block_size=8, num_heads=8, sliding_window=64)
    spec2 = SparseMLAAttentionSpec(block_size=12, num_heads=16, alignment_multiple=16)
    
    group = KVCacheGroupSpec(group_id="ds-v4-group", specs=[spec1, spec2])
    pool = ExternalCachedBlockPool()
    
    # LCM(8, 12) = 24. With alignment_multiple=16, aligned to 32.
    coord = MooncakeStoreCoordinator([group], pool)
    assert coord.scheduler_block_size == 32


def test_swa_selective_retention_hit():
    """Verify SWA prefix blocks within the retention interval are kept in the cache hit."""
    # 1 block = 16 tokens. Sliding window = 32 tokens (2 blocks). Retention = 32 tokens (2 blocks).
    spec = SlidingWindowSpec(block_size=16, num_heads=4, sliding_window=32, retention_interval=32)
    group = KVCacheGroupSpec(group_id="g1", specs=[spec])
    
    pool = ExternalCachedBlockPool()
    # Sequence of 5 blocks, all resident in GPU RAM
    hashes = [b"h0", b"h1", b"h2", b"h3", b"h4"]
    for h in hashes:
        pool.add_block("g1", h, TierId.GPU_RAM)

    coord = MooncakeStoreCoordinator([group], pool)
    
    # Case A: Sequence position is at block 4 (64 tokens)
    # Sliding window starts at token 32 (block 2). Retention starts at token 0 (block 0).
    # All blocks 0, 1, 2, 3 should be within sliding window + retention interval!
    hit_len, masks = coord.find_longest_cache_hit("g1", hashes, current_seq_pos=64)
    assert hit_len == 5
    assert masks[0] == [True, True, True, True, True]

    # Case B: Sequence position is at block 5 (80 tokens)
    # Window starts at 48 (block 3). Retention starts at 16 (block 1).
    # Block 0 (0 to 16 tokens) is outside both window and retention. It should not be loaded.
    hit_len, masks = coord.find_longest_cache_hit("g1", hashes, current_seq_pos=80)
    # Contiguous hit is truncated before block 0 because block 0 mask is False
    assert hit_len == 0


def test_multi_tier_latency_filtering():
    """Verify blocks located on slow tiers (exceeding recompute cost) trigger hit truncation."""
    spec = AttentionSpec(block_size=16, num_heads=4)
    group = KVCacheGroupSpec(group_id="g1", specs=[spec])
    
    pool = ExternalCachedBlockPool()
    # Setup block placement across tiers
    # h0: GPU (0us), h1: CPU (50us), h2: Object Store (500us)
    hashes = [b"h0", b"h1", b"h2", b"h3"]
    pool.add_block("g1", b"h0", TierId.GPU_RAM)
    pool.add_block("g1", b"h1", TierId.CPU_RAM)
    pool.add_block("g1", b"h2", TierId.OBJECT_STORE)
    pool.add_block("g1", b"h3", TierId.GPU_RAM)

    # Set recompute threshold to 100us (fetching h2 is slower than recomputing, so hit truncates at h2)
    coord = MooncakeStoreCoordinator([group], pool, recompute_latency_per_block_us=100.0)
    hit_len, masks = coord.find_longest_cache_hit("g1", hashes, current_seq_pos=64)
    
    assert hit_len == 2
    assert masks[0] == [True, True]


def test_cuda_graph_compile_detachment():
    """Verify DSV4 attention backend detaches from torch.compile wrapping."""
    assert FlashInferMLASparseBackendDSV4.allow_torch_compile is False
    assert FlashInferMLASparseBackendDSV4.supports_cg() == AttentionCGSupport.FULL_AND_PIECEWISE


def test_index_share_speculative_decoding():
    """Verify speculative draft-target index sharing operates with physical aliasing."""
    target_meta = MLAMetadata(block_tables=[100, 101, 102], q_len=4, is_draft=False)
    draft_meta = MLAMetadata(block_tables=None, q_len=1, is_draft=True)
    
    alias_draft_target_block_tables(target_meta, draft_meta)
    assert draft_meta.block_tables is target_meta.block_tables
    assert draft_meta.block_tables == [100, 101, 102]
