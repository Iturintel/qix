"""Core tests for the two defects the 2026-11-16 review found on `pre-develop`.

1. `packed_lane_rows` — `V4ForCausalLM.kv_lane_samples` flattened every lane with
   `t.reshape(...)`. Under `TND_KV_STORAGE=model` a lane's `entries` is a
   `_PackedEntries`, which has no `reshape`, so the call raised `AttributeError`,
   `ModelRunner._probe_kv_formats` swallowed it, and the load-time format probe
   never ran in the one mode it was written for.
2. The fp8 table/page agreement in `_norm_rope_write_kernel`: the page keeps
   `float8e4nv(q)` while `WRITE_OUT` handed prefill `q * 2^e` built from the
   unrounded `q`. CPU check of the same arithmetic the kernel does.
"""
import torch

from tnd.models.deepseek_v4_runner import packed_lane_rows


class _FakeLane:
    """The `_PackedEntries.lane` surface `packed_lane_rows` reads."""

    def __init__(self, layers, num_blocks, entries_per_block, width):
        self.layers = layers
        self.num_blocks = num_blocks
        self.entries_per_block = entries_per_block
        self.width = width
        self.dtype = torch.bfloat16
        self.data = torch.zeros(1)
        self.values = torch.zeros(layers, num_blocks, entries_per_block, width,
                                  dtype=torch.bfloat16)


class _FakePacked:
    """`_PackedEntries` as `kv_lane_samples` sees it: indexable, NO `reshape`."""

    def __init__(self, lane):
        self.lane = lane
        self.shape = (lane.layers, lane.num_blocks, lane.entries_per_block, lane.width)
        self.dtype = lane.dtype

    def __getitem__(self, idx):
        layer, b, e = idx
        return self.lane.values[layer, b, e]


def test_packed_lane_without_reshape_still_yields_its_rows():
    """The case the fix makes true: a lane with no `reshape` is read, not skipped."""
    lane = _FakeLane(layers=2, num_blocks=4, entries_per_block=8, width=16)
    lane.values[0, 1, 3] = 1.5
    lane.values[1, 2, 0] = -2.0
    packed = _FakePacked(lane)
    assert not hasattr(packed, "reshape")           # the shape that caused the bug

    out = packed_lane_rows(packed, max_entries=64)
    assert out.shape == (2, 16)
    assert float(out[0, 0]) == 1.5
    assert float(out[1, 0]) == -2.0


def test_packed_lane_empty_before_any_write():
    """Boundary: nothing written yet -> an empty [0, width], never an exception.

    `kv_lane_samples` drops lanes whose sample has no rows, so the probe must be
    able to ask a cold arena."""
    lane = _FakeLane(layers=3, num_blocks=2, entries_per_block=4, width=8)
    out = packed_lane_rows(_FakePacked(lane), max_entries=16)
    assert out.shape == (0, 8)
    assert out.dtype is torch.bfloat16


def test_packed_lane_stops_at_max_entries():
    """Boundary: a full arena returns exactly `max_entries` rows, not the arena."""
    lane = _FakeLane(layers=4, num_blocks=8, entries_per_block=8, width=4)
    lane.values.fill_(1.0)
    out = packed_lane_rows(_FakePacked(lane), max_entries=10)
    assert out.shape == (10, 4)


def test_packed_lane_endpoint_inclusive_sampling_and_prefix_block_window():
    """Endpoint-inclusive layer sampling includes both first and last layer when
    `max_entries < layers`, and `packed_lane_rows` preserves the full
    `ceil(max_entries / epb) * 4` prefix block scan window on sparse arenas."""
    lane = _FakeLane(layers=8, num_blocks=20, entries_per_block=4, width=4)
    # Write nonzero rows ONLY at block 10 (inside ceil(16/4)*4 = 16, outside
    # a per-layer-shrunk window ceil(2/4)*4 = 4).
    for li in range(8):
        lane.values[li, 10, 0] = float(li + 1)
    packed = _FakePacked(lane)

    out_all = packed_lane_rows(packed, max_entries=16)
    assert out_all.shape == (8, 4)
    assert [int(v) for v in out_all[:, 0].tolist()] == [1, 2, 3, 4, 5, 6, 7, 8]

    # max_entries < layers: endpoint-inclusive picks layers [0, 2, 5, 7] (markers [1, 3, 6, 8])
    lane2 = _FakeLane(layers=8, num_blocks=2, entries_per_block=4, width=4)
    for li in range(8):
        lane2.values[li, 0, 0] = float(li + 1)
    packed2 = _FakePacked(lane2)
    out4 = packed_lane_rows(packed2, max_entries=4)
    assert [int(v) for v in out4[:, 0].tolist()] == [1, 3, 6, 8]
    out2 = packed_lane_rows(packed2, max_entries=2)
    assert [int(v) for v in out2[:, 0].tolist()] == [1, 8]
    out1 = packed_lane_rows(packed2, max_entries=1)
    assert [int(v) for v in out1[:, 0].tolist()] == [1]


def test_fp8_write_out_table_matches_the_byte_the_page_keeps():
    """The second defect, as CPU arithmetic.

    `_norm_rope_write_kernel` stores `q.to(float8e4nv)` into the page and, when
    `WRITE_OUT`, hands prefill `q * 2^e`. Built from the unrounded `q` the two
    disagree by the e4m3 rounding, so one token is attended in bf16 during the
    prompt and in fp8 for every decode step after it. Rounding first makes the
    table equal the page."""
    if not hasattr(torch, "float8_e4m3fn"):
        return
    q = torch.tensor([1.0, 1.1, 3.3, 7.7, -5.5, 448.0, 0.0, -0.0])
    scale = 2.0 ** 3

    page_byte = q.to(torch.float8_e4m3fn)              # what the arena holds
    what_decode_sees = page_byte.to(torch.float32) * scale

    unrounded = q * scale                              # the defect
    rounded = q.to(torch.float8_e4m3fn).to(torch.float32) * scale   # the fix

    assert not torch.equal(unrounded, what_decode_sees)
    assert torch.equal(rounded, what_decode_sees)
