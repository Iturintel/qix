"""`--kv-eviction` reaches the C++ ServeLoop as TND_KV_EVICTION* (CPU only, no torch).

    PYTHONPATH=python python3 -m pytest tests/test_serve_kv_eviction.py -v
"""
import pytest

serve = pytest.importorskip("tnd.serve")


def _parse(*flags):
    return serve.build_arg_parser().parse_args(["--model", "m", *flags])


def test_default_publishes_nothing_and_lru_stays():
    env = {}
    serve.publish_kv_eviction(_parse(), env)
    assert env == {}


def test_lrfu_with_half_life_and_no_depth():
    env = {}
    serve.publish_kv_eviction(_parse("--kv-eviction", "lrfu", "--kv-eviction-half-life", "65536",
                                     "--no-kv-eviction-depth"), env)
    assert env == {"TND_KV_EVICTION": "lrfu", "TND_KV_EVICTION_HALF_LIFE": "65536.0",
                   "TND_KV_EVICTION_DEPTH": "0"}


def test_operator_env_is_kept_when_the_flag_is_unset():
    env = {"TND_KV_EVICTION": "lrfu"}
    serve.publish_kv_eviction(_parse("--kv-eviction-half-life", "8192"), env)
    assert env["TND_KV_EVICTION"] == "lrfu"
    assert env["TND_KV_EVICTION_HALF_LIFE"] == "8192.0"


def test_lrfu_knobs_without_lrfu_are_refused():
    with pytest.raises(SystemExit, match="add --kv-eviction lrfu"):
        serve.publish_kv_eviction(_parse("--kv-eviction-half-life", "100"), {})
    with pytest.raises(SystemExit, match="add --kv-eviction lrfu"):
        serve.publish_kv_eviction(_parse("--kv-eviction", "lru", "--no-kv-eviction-depth"), {})


def test_lrfu_without_prefix_caching_is_refused():
    with pytest.raises(SystemExit, match="--no-prefix-caching"):
        serve.publish_kv_eviction(_parse("--kv-eviction", "lrfu", "--no-prefix-caching"), {})


@pytest.mark.parametrize("bad", ["0", "-5", "nan", "inf"])
def test_half_life_must_be_positive_and_finite(bad):
    with pytest.raises(SystemExit, match="need a number of steps > 0"):
        serve.publish_kv_eviction(_parse("--kv-eviction", "lrfu", "--kv-eviction-half-life", bad), {})


def test_unknown_policy_is_rejected_by_the_parser():
    with pytest.raises(SystemExit):
        _parse("--kv-eviction", "lfu")
