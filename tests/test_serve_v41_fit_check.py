"""DeepSeek-V4.1 refuses a layout that leaves no KV before the weights load.

Placement plan row 1 ("refuse to start when it does not fit") was open on the serve path:
`rank_budget` existed, `tnd.serve` never called it. GPU-free: the weights come from TND's tree on
the meta device, and the GPU's total memory is passed in.

    PYTHONPATH=python python3.11 -m pytest tests/test_serve_v41_fit_check.py -v
"""
import argparse
import json
import os

import pytest

pytest.importorskip("torch")
serve = pytest.importorskip("tnd.serve")

_FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "deepseek_v41",
                    "config.json")
GIB = 2 ** 30
B300 = int(267.69 * GIB)        # total in
B200_180 = 180 * 10 ** 9        # scripts/providers/bench_plan_core.py


def _raw():
    with open(_FIX) as fh:
        return json.load(fh)


def _cfg():
    from tnd.models.deepseek_v41 import V41Config
    return V41Config.from_dict(_raw())


def _args(util=None, max_num_batched_tokens=8192):
    return argparse.Namespace(model="v41-fixture", model_revision=None,
                              gpu_memory_utilization=util, block_size=128,
                              max_num_batched_tokens=max_num_batched_tokens,
                              max_num_seqs=128)


@pytest.fixture
def v41_serve(monkeypatch):
    monkeypatch.setenv("TND_V41_SERVE", "1")
    monkeypatch.delenv("TND_V41_FIT_CHECK", raising=False)
    monkeypatch.delenv("TND_WINDOW_PLANES", raising=False)
    monkeypatch.delenv("TND_V41_ONE_FORWARD", raising=False)
    # Without the V4.1 graph pools in the reserve, the numbers hold on a tree with or without
    # V4.1's graph module (`serve._v41_runtime_reserve`).
    monkeypatch.setenv("TND_V41_DECODE_GRAPHS", "0")
    monkeypatch.setattr(serve, "_read_config_json", lambda model, revision=None: _raw())


def test_ep4_on_b300_boots_with_room_for_millions_of_tokens(v41_serve, monkeypatch):
    monkeypatch.setenv("TND_EP_WORLD_SIZE", "4")
    b = serve._v41_check_fit(_args(), total_bytes=B300)
    assert b.kv_tokens > 2_000_000, b
    assert b.weights < 145 * 10 ** 9, b      # 140.9 GB per GPU at EP4


def test_ep2_on_b300_is_refused_before_load(v41_serve, monkeypatch):
    monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
    with pytest.raises(SystemExit, match="does not fit at EP world 2"):
        serve._v41_check_fit(_args(), total_bytes=B300)


def test_the_refusal_names_the_levers(v41_serve, monkeypatch):
    monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
    with pytest.raises(SystemExit) as e:
        serve._v41_check_fit(_args(util=0.90), total_bytes=B300)
    msg = str(e.value)
    for lever in ("--gpu-memory-utilization", "--max-num-batched-tokens",
                  "TND_V41_WINDOW_PLANES=1", "TND_V41_FIT_CHECK=0"):
        assert lever in msg, msg


def test_ep4_on_b200_needs_planes_and_a_small_step(v41_serve, monkeypatch):
    """At 0.90 of 180 GB the pool is ~340k token slots with an 8192-token step and the
    FP8 window in every slot (about 24 conversations of 14k tokens). Planes plus a 2048-token
    step take it to 3.7M. At 0.85 with planes and an 8192-token step the layout is refused.
    (The reserve is the runtime's own memory, `serve._v41_runtime_reserve`: 4.65 GB here.)"""
    monkeypatch.setenv("TND_EP_WORLD_SIZE", "4")
    plain = serve._v41_check_fit(_args(util=0.90), total_bytes=B200_180)
    assert plain.kv_tokens < 500_000, plain
    monkeypatch.setenv("TND_WINDOW_PLANES", "768")
    lean = serve._v41_check_fit(_args(util=0.90, max_num_batched_tokens=2048),
                                total_bytes=B200_180)
    assert lean.kv_tokens > 3_500_000, lean
    assert lean.plane_pool > 0
    with pytest.raises(SystemExit, match="does not fit at EP world 4"):
        serve._v41_check_fit(_args(util=0.85), total_bytes=B200_180)


def test_the_check_is_off_with_its_switch_and_for_other_models(v41_serve, monkeypatch):
    monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
    monkeypatch.setenv("TND_V41_FIT_CHECK", "0")
    assert serve._v41_check_fit(_args(), total_bytes=B300) is None
    monkeypatch.delenv("TND_V41_FIT_CHECK")
    monkeypatch.setattr(serve, "_read_config_json",
                        lambda model, revision=None: {"model_type": "llama"})
    assert serve._v41_check_fit(_args(), total_bytes=B300) is None


def test_no_serve_flag_means_no_check(monkeypatch):
    monkeypatch.delenv("TND_V41_SERVE", raising=False)
    monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
    assert serve._v41_check_fit(_args(), total_bytes=B300) is None


def test_planes_move_the_window_out_of_every_slot():
    from tnd.models.deepseek_v41_budget import rank_budget, window_plane_pool_bytes
    cfg = _cfg()
    off = rank_budget(cfg, 4, int(B300 * 0.85))
    on = rank_budget(cfg, 4, int(B300 * 0.85), window_planes=768)
    assert on.plane_pool == window_plane_pool_bytes(cfg, 768) > 0
    assert on.kv == off.kv - on.plane_pool
    assert on.kv_tokens > 5 * off.kv_tokens      # 3.3 KB a slot against 24.4 KB


def test_support_matrix_marks_refused_layouts():
    from tnd.models.deepseek_v41_support_matrix import render_markdown, support_matrix
    cells = support_matrix(_cfg(), worlds=(2, 4), utils=(0.90,), max_tokens=(2048,))
    by = {(c.gpu, c.world, c.planes > 0, c.engram_host): c for c in cells}
    assert by[("B300 (267.7 GiB)", 2, False, False)].kv_tokens is None
    assert by[("B300 (267.7 GiB)", 2, False, True)].kv_tokens > 2_000_000     # Engram on the host
    assert by[("B300 (267.7 GiB)", 4, True, False)].kv_tokens > by[("B300 (267.7 GiB)", 4, False, False)].kv_tokens
    table = render_markdown(cells)
    assert "refused" in table and table.count("\n") == len(cells) + 1
