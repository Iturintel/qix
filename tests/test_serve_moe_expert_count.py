"""`tnd.serve._read_n_routed_experts` reads the routed-expert count under all three names (step G5a).

Qwen3-MoE names it ``num_experts``; before 2026-11-15 the reader returned None for it, so an EP width could not be
checked against the expert count. CPU only, no torch: a checkpoint here is a directory holding a config.json.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

import tnd.serve as serve


def _count(cfg: dict):
    with TemporaryDirectory() as d:
        Path(d, "config.json").write_text(json.dumps(cfg))
        return serve._read_n_routed_experts(d)


@pytest.mark.parametrize(
    "cfg, expected",
    [
        ({"model_type": "qwen3_moe", "num_experts": 128}, 128),          # the case this change makes true
        ({"model_type": "gpt_oss", "num_local_experts": 128}, 128),
        ({"model_type": "deepseek_v3", "n_routed_experts": 256}, 256),
        ({"model_type": "deepseek_v41", "text_config": {"n_routed_experts": 256}}, 256),
    ],
)
def test_every_expert_key_gives_the_count(cfg, expected):
    assert _count(cfg) == expected


def test_a_dense_or_malformed_config_has_no_count():
    """Boundary: no key, zero, a boolean and a string all read as no experts, never as a count."""
    assert _count({"model_type": "qwen3"}) is None
    assert _count({"num_experts": 0}) is None
    assert _count({"num_experts": True}) is None
    assert _count({"num_experts": "128"}) is None
    assert serve._read_n_routed_experts("/nonexistent/model/dir") is None
