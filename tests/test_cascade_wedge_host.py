import sys
from pathlib import Path

# Compute repo root from __file__
repo_root = Path(__file__).resolve().parent.parent
tools_trtllm_path = repo_root / "tools" / "trtllm"
sys.path.insert(0, str(tools_trtllm_path))

import pytest
import numpy as np

# Ensure numpy is installed
pytest.importorskip("numpy")

from tnd_cascade_wedge import find_shared_prefix_blocks, should_cascade, build_block_tables


def test_find_shared_prefix_blocks():
    # Test cases: (input, expected_count, expected_list)
    cases = [
        # all-identical prefix
        ([[1, 2, 3, 4], [1, 2, 3, 5], [1, 2, 3, 6]], 3, [1, 2, 3]),
        # partial divergence at various depths
        ([[1, 2, 3], [1, 4, 5]], 1, [1]),
        ([[1, 2, 3, 4], [1, 2, 5, 6]], 2, [1, 2]),
        ([[1, 2, 3], [1, 2]], 2, [1, 2]),
        # single sequence -> (0, [])
        ([[1, 2, 3]], 0, []),
        # empty list -> (0, [])
        ([], 0, []),
        # empty sequences inside list -> (0, [])
        ([[], []], 0, []),
        # no common leading block -> (0, [])
        ([[1, 2], [3, 4]], 0, []),
        ([[1, 2], [2, 3]], 0, []),
        # fully-identical lists
        ([[1, 2, 3], [1, 2, 3]], 3, [1, 2, 3]),
    ]

    for seqs, expected_count, expected_list in cases:
        count, blocks = find_shared_prefix_blocks(seqs)
        assert count == expected_count
        assert blocks == expected_list
        # verify invariant: returned list length == returned count and equals seq[0][:count]
        assert len(blocks) == count
        if len(seqs) > 0 and count > 0:
            assert blocks == seqs[0][:count]


def test_should_cascade(monkeypatch):
    # Ensure any preexisting env var is cleared for the first check
    monkeypatch.delenv("TND_CASCADE_MIN_PREFIX_BLOCKS", raising=False)

    # 1. Default boundaries: threshold should be 48, _MIN_DECODE_SEQS is 4
    # N in {3, 4} x common in {47, 48}
    assert not should_cascade(3, 47)
    assert not should_cascade(3, 48)
    assert not should_cascade(4, 47)
    assert should_cascade(4, 48)

    # 2. Env override changes the threshold to 10
    monkeypatch.setenv("TND_CASCADE_MIN_PREFIX_BLOCKS", "10")
    assert not should_cascade(3, 9)
    assert not should_cascade(3, 10)
    assert not should_cascade(4, 9)
    assert should_cascade(4, 10)

    # 3. Invalid env override should fall back to 48
    monkeypatch.setenv("TND_CASCADE_MIN_PREFIX_BLOCKS", "abc")
    assert not should_cascade(4, 47)
    assert should_cascade(4, 48)


def test_build_block_tables():
    # 1. Ragged lists right-pad with -1 to max width; int32 dtype; shape [num_seqs, max_blocks]
    seqs = [[1, 2, 3], [4, 5]]
    res = build_block_tables(seqs)
    assert res.dtype == np.int32
    assert res.shape == (2, 3)
    np.testing.assert_array_equal(
        res,
        np.array([[1, 2, 3], [4, 5, -1]], dtype=np.int32)
    )

    # 2. pad_to wider than max pads further
    res_padded = build_block_tables(seqs, pad_to=5)
    assert res_padded.dtype == np.int32
    assert res_padded.shape == (2, 5)
    np.testing.assert_array_equal(
        res_padded,
        np.array([[1, 2, 3, -1, -1], [4, 5, -1, -1, -1]], dtype=np.int32)
    )

    # 3. pad_to smaller than max does not shrink
    res_small_pad = build_block_tables(seqs, pad_to=2)
    assert res_small_pad.dtype == np.int32
    assert res_small_pad.shape == (2, 3)
    np.testing.assert_array_equal(
        res_small_pad,
        np.array([[1, 2, 3], [4, 5, -1]], dtype=np.int32)
    )

    # 4. single-block rows
    single = [[1], [2], [3]]
    res_single = build_block_tables(single)
    assert res_single.dtype == np.int32
    assert res_single.shape == (3, 1)
    np.testing.assert_array_equal(
        res_single,
        np.array([[1], [2], [3]], dtype=np.int32)
    )

    # 5. Empty sequences
    res_empty = build_block_tables([])
    assert res_empty.dtype == np.int32
    assert res_empty.shape == (0, 0)
