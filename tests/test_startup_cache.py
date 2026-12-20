"""tnd.startup_cache: load-time measurements kept on disk.

CPU only: every key gets its facts passed in, so no GPU or torch device is read.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time

import pytest

from tnd import startup_cache as sc

FACTS = {"gpu": {"name": "NVIDIA B200", "sms": 148}, "driver": "580.1", "torch": "2.11"}


@pytest.fixture(autouse=True)
def _cache_on(monkeypatch, tmp_path):
    from tnd import gpu_timing
    monkeypatch.delenv(sc.ENV_MODE, raising=False)
    monkeypatch.setenv(sc.ENV_DIR, str(tmp_path / "cache"))
    # the host's own cgroup must not decide a test: no throttling unless a test scripts it
    monkeypatch.setattr(gpu_timing, "throttled_count", lambda: 0)
    sc.reset_outcomes()
    yield
    sc.reset_outcomes()


def _counting(calls, value):
    def measure():
        calls.append(1)
        return value
    return measure


def _code_file(tmp_path, text):
    p = tmp_path / "kernel.py"
    p.write_text(text)
    return str(p)


def test_hit_returns_the_measured_value_and_installs_it(tmp_path):
    """The case the change makes true: a second process start (same key) measures nothing,
    and the decode runs, so a module table is installed from the entry."""
    calls, table = [], {}
    code = [_code_file(tmp_path, "X = 1\n")]

    def decode(js):
        table["from"] = js["from"]
        return js

    a = sc.measured("m", {"D": 4096}, _counting(calls, {"from": 1024}), code=code, facts=FACTS,
                    decode=decode)
    sc._FILE_DIGESTS.clear()                      # a new process reads the files again
    b = sc.measured("m", {"D": 4096}, _counting(calls, {"from": 7}), code=code, facts=FACTS,
                    decode=decode)
    assert a == b == {"from": 1024}
    assert len(calls) == 1 and table == {"from": 1024}


def test_every_key_part_change_misses(tmp_path, monkeypatch):
    """A changed GPU fact, input, code byte or flag the code reads is a miss; a per-run
    flag (where logs go) is not."""
    calls = []
    path = _code_file(tmp_path, 'FLAG = "TND_V4_SOMETHING"\n')

    def run(facts=FACTS, inputs=None):
        sc._FILE_DIGESTS.clear()
        sc._FLAG_NAMES.clear()
        return sc.measured("m", inputs or {"N": 1}, _counting(calls, len(calls)), code=[path],
                           facts=facts)

    run()
    run()
    assert len(calls) == 1                        # same key: hit
    run(facts={**FACTS, "gpu": {"name": "NVIDIA B300", "sms": 148}})
    assert len(calls) == 2                        # another GPU model
    run(inputs={"N": 2})
    assert len(calls) == 3                        # another shape
    monkeypatch.setenv("TND_V4_SOMETHING", "1")
    run()
    assert len(calls) == 4                        # a flag the measuring code reads
    monkeypatch.setenv("TND_SERVE_LOG_DIR", "/elsewhere")
    monkeypatch.setenv("TND_EP_RANK", "3")
    run()
    assert len(calls) == 4                        # per-run names are not in the key
    with open(path, "a") as fh:
        fh.write("# changed\n")
    run()
    assert len(calls) == 5                        # the measuring code changed


def test_corrupt_or_foreign_entry_is_measured_again(tmp_path):
    """The boundary: a torn or hand-edited file must never install; it is measured again and
    replaced by a whole entry."""
    calls = []
    a = sc.measured("m", {"N": 1}, _counting(calls, 5), facts=FACTS)
    key = sc.make_key("m", {"N": 1}, facts=FACTS)
    path = sc.entry_path("m", key)
    with open(path, "w") as fh:
        fh.write('{"format": 1, "value": ')       # torn write
    b = sc.measured("m", {"N": 1}, _counting(calls, 6), facts=FACTS)
    assert (a, b, len(calls)) == (5, 6, 2)
    entry = json.load(open(path))
    assert entry["value"] == 6
    entry["key"]["inputs"]["N"] = 2               # a file whose stored key is not this key
    json.dump(entry, open(path, "w"))
    c = sc.measured("m", {"N": 1}, _counting(calls, 7), facts=FACTS)
    assert (c, len(calls)) == (7, 3)
    # a value that does not install is measured again too
    d = sc.measured("m", {"N": 1}, _counting(calls, 8), facts=FACTS,
                    decode=lambda js: (_ for _ in ()).throw(KeyError("from")))
    assert (d, len(calls)) == (8, 4)


def test_refresh_and_off(tmp_path, monkeypatch):
    calls = []
    sc.measured("m", {"N": 1}, _counting(calls, 1), facts=FACTS)
    monkeypatch.setenv(sc.ENV_MODE, "refresh")
    assert sc.measured("m", {"N": 1}, _counting(calls, 2), facts=FACTS) == 2
    monkeypatch.setenv(sc.ENV_MODE, "0")
    assert sc.measured("m", {"N": 1}, _counting(calls, 3), facts=FACTS) == 3
    monkeypatch.delenv(sc.ENV_MODE)
    assert sc.measured("m", {"N": 1}, _counting(calls, 4), facts=FACTS) == 2
    assert len(calls) == 3


def _worker(root, log, barrier):
    os.environ[sc.ENV_DIR] = root
    barrier.wait()

    def measure():
        with open(log, "a") as fh:
            fh.write(f"{os.getpid()}\n")
        time.sleep(0.3)
        return {"pid": os.getpid()}
    got = sc.measured("m", {"N": 1}, measure, facts=FACTS)
    with open(log + ".got", "a") as fh:
        fh.write(json.dumps(got) + "\n")


def test_four_processes_at_once_measure_once(tmp_path):
    """Replicas and EP ranks start together: one measures under the entry's lock, the others
    wait and read its entry, so all four use one value and no temp file is left."""
    ctx = mp.get_context("fork")
    root, log = str(tmp_path / "shared"), str(tmp_path / "measured.txt")
    barrier = ctx.Barrier(4)
    procs = [ctx.Process(target=_worker, args=(root, log, barrier)) for _ in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(30)
        assert p.exitcode == 0
    assert len(open(log).read().split()) == 1
    got = [json.loads(ln) for ln in open(log + ".got")]
    assert len(got) == 4 and len({g["pid"] for g in got}) == 1
    d = os.path.join(root, "m")
    assert [f for f in os.listdir(d) if f.endswith(".tmp")] == []


GEMM = ("GemmDesc(m={m}, n=4096, k=4096): GemmConfig(layout=Layout(block_m={bm}, block_n=128)), "
        "LayoutInfo(num_waves={w}, last_wave_util={u}, num_cycles=0)")


def test_warm_set_keeps_one_row_count_per_kernel_config():
    """DeepGEMM's config changes at rows 5 and 9; rows 3 and 7 printed no GEMM line (their key
    was met before the sweep, so their config is unknown). The heuristic's LayoutInfo differs
    on every row and is not part of the kernel."""
    per_call = []
    for t in range(1, 13):
        bm = 16 if t < 5 else (32 if t < 9 else 64)
        lines = [] if t in (3, 7) else [GEMM.format(m=t, bm=bm, w=t, u=10 * t)]
        per_call.append((t, lines, []))
    assert sc.warm_set(per_call) == [1, 2, 3, 5, 7, 9]
    # Triton's 1 / multiple-of-16 / other classes are part of a call's identity
    rows = list(range(1, 40))
    per = [(t, [GEMM.format(m=t, bm=16, w=1, u=1)]) for t in rows]
    assert sc.warm_set(per) == [1, 2, 16]
    # no config line at all: nothing can be left out
    assert sc.warm_set([(t, []) for t in (1, 2, 3)]) == [1, 2, 3]


def test_warm_set_reads_mega_mhc_lines_and_extra_parameters():
    mhc = "Mega normal mHC: T={t}, H=4096, splits={s}, IO/Fn/A stages=2/2/2, threads=384, shared memory=1"
    per = [(t, [mhc.format(t=t, s=64 if t < 3 else 32)], [("Sms", "96" if t <= 4 else "148")])
           for t in (1, 2, 3, 4, 5, 6)]
    assert sc.warm_set(per) == [1, 2, 3, 5]
    assert sc.split_config_line("Making TMA desc: global memory: 1 2") == (None, None)


class _Tensorish:
    def __bool__(self):
        raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")


def test_sweep_ignores_a_kernel_output_and_reads_printed_configs():
    """Would have caught the 2026-11-23 B200 start whose `wo_a` warm-up died on its first call
    (the call returned the GEMM's output tensor) and loaded three DeepGEMM kernels in served
    steps: a call may return anything; the config lines written to fd 1 are attributed to it."""
    def call(t):
        os.write(1, (GEMM.format(m=t, bm=16 if t < 3 else 32, w=1, u=1) + "\n").encode())
        os.write(1, b"Making 3D TMA desc: global memory: 1 2 3\n")
        return _Tensorish()
    per = sc.sweep_configs([1, 2, 3, 4], call)
    assert [len(lines) for _, lines, _ in per] == [1, 1, 1, 1]
    assert sc.warm_set(per) == [1, 2, 3]


def test_a_probe_from_the_cache_keeps_what_the_measured_start_held(tmp_path, monkeypatch):
    """The memory probe from an entry skips the walk and the probe's captures, which leave
    state on a measured start (1x B200: about 1.2 GiB). Before the KV growth settles, the
    measured start writes the device memory it uses besides its pool; a start from the entry
    keeps the difference out of the pool (`Grower.keep`), so both end with the same pool."""
    import types
    import torch
    from tnd.model_runner import GenerationModelRunner as R
    GIB = 1 << 30
    now = {"used": 0}
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (100 * GIB - now["used"], 100 * GIB))
    key = sc.make_key("memory_probe", {"rows": 16384}, facts=FACTS)
    path = sc.entry_path("memory_probe", key)
    value = {"setup": 1, "held_at_pool": 3 * GIB}
    sc.write_entry(path, key, value)

    def runner(state, pool):
        grower = types.SimpleNamespace(keep=7, space=types.SimpleNamespace(mapped_bytes=lambda: pool))
        return types.SimpleNamespace(device="cpu", _kv_grower=grower, _probe_cache_state=state)
    # the measured start: 60 GiB in use, 10 of them its pool
    cold = runner({"key": key, "path": path, "value": value, "hit": False, "held0": 0}, 10 * GIB)
    now["used"] = 60 * GIB
    R._settle_probe_cache(cold)
    ok, stored, _ = sc.load_entry(path, key)
    assert ok and stored["nonpool_at_settle"] == 50 * GIB and cold._kv_grower.keep == 7
    # a start from the entry uses 48.5 GiB besides its pool: 1.5 GiB more is kept free
    warm = runner({"key": key, "path": path, "value": stored, "hit": True, "held0": 0}, 10 * GIB)
    now["used"] = 58 * GIB + GIB // 2
    R._settle_probe_cache(warm)
    assert warm._kv_grower.keep == 7 + 3 * GIB // 2
    assert warm._probe_cache_state is None
    # using more than the measured start keeps nothing extra
    warm2 = runner({"key": key, "path": path, "value": stored, "hit": True, "held0": 0}, 10 * GIB)
    now["used"] = 61 * GIB
    R._settle_probe_cache(warm2)
    assert warm2._kv_grower.keep == 7


class _FakeEvent:
    def __init__(self, gpu):
        self.gpu = gpu

    def record(self):
        self.t = self.gpu["clock"]

    def query(self):                      # has the GPU reached this event?
        return self.gpu["reached"].pop(0)

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return self.gpu["ms"]


class _FakeCuda:
    """`gpu_timing._Cuda` without a GPU: ``reached`` scripts, per try, whether the GPU got past
    the pre-roll before the host finished enqueueing (a host-bound run)."""

    def __init__(self, reached, ms=8.0):
        self.gpu = {"reached": list(reached), "ms": ms, "clock": 0.0}
        self.prerolls = []

    def now(self):
        self.gpu["clock"] += 0.001
        return self.gpu["clock"]

    def event(self):
        return _FakeEvent(self.gpu)

    def synchronize(self):
        pass

    def sleep_ms(self, ms):
        self.prerolls.append(ms)


def test_a_host_bound_timer_is_retried_flagged_and_never_cached(tmp_path):
    """The 2026-11-22 4x B300 defect: an eager timing under a throttled quota measured the host
    (mHC step 0.325 against 0.062 ms) and turned `mega_mhc` off. `gpu_ms` lengthens its pre-roll
    until the host finishes enqueueing first; a timing never proven GPU-bound is flagged, and
    `measured` neither stores it nor a value measured with it."""
    from tnd import gpu_timing
    fake = _FakeCuda([True, True, False])          # host-bound twice, then proven GPU-bound
    t = gpu_timing.gpu_ms(lambda: None, 8, backend=fake)
    assert t.gpu_bound and t.tries == 3 and t.ms == 1.0
    assert fake.prerolls[1] > fake.prerolls[0] and fake.prerolls[2] > fake.prerolls[1]

    calls = []

    def measure():                               # every try of every measurement host-bound
        calls.append(1)
        return {"ms": gpu_timing.gpu_ms(lambda: None, 8, backend=_FakeCuda([True] * 9)).ms}
    got = sc.measured("m", {"N": 1}, measure, facts=FACTS)
    assert got == {"ms": 1.0} and len(calls) == sc.MEASURE_TRIES
    key = sc.make_key("m", {"N": 1}, facts=FACTS)
    assert not os.path.exists(sc.entry_path("m", key))
    sc.measured("m", {"N": 1}, measure, facts=FACTS)
    assert len(calls) == 2 * sc.MEASURE_TRIES      # nothing was kept: measured again


def test_an_eager_price_is_the_median_and_is_kept(tmp_path):
    """`gpu_timing.eager_ms`: a step that waits on the
    device inside its launch (a V4 mixed step) cannot be timed GPU-bound; its price is the median
    of host-inclusive calls after one synchronized warm call, reported as kind ``eager``, so
    `measured` keeps it (the throttle check still applies)."""
    from tnd import gpu_timing
    fake = _FakeCuda([])
    times = iter([30.0, 10.0, 20.0])

    class _Ev:
        def record(self):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return next(times)
    fake.event = _Ev
    calls = []
    t = gpu_timing.eager_ms(lambda: calls.append(1), 3, backend=fake)
    assert (t.ms, t.kind, t.gpu_bound, len(calls)) == (20.0, "eager", None, 4)

    def measure():
        return {"ms": gpu_timing.eager_ms(lambda: None, 1, backend=_FakeCuda([], ms=5.0)).ms}
    assert sc.measured("e", {"N": 1}, measure, facts=FACTS) == {"ms": 5.0}
    entry = json.load(open(sc.entry_path("e", sc.make_key("e", {"N": 1}, facts=FACTS))))
    assert (entry["evidence"]["eager"], entry["evidence"]["gpu"]) == (1, 0)


def test_a_throttle_delta_alone_keeps_the_measurement(tmp_path, monkeypatch):
    """The cgroup throttled the process during the measurement (``nr_throttled`` rose) but every
    GPU timing is proven GPU-bound: the quota is a property of the node, so the first try is kept
    and written with the throttled periods as its evidence ( walked three times
    and wrote nothing). A try that is not GPU-bound is still measured again (`test_a_host_bound_timer_is_retried_flagged_and_never_cached`)."""
    from tnd import gpu_timing
    counts = iter([100, 104, 200, 204, 300, 304, 400, 404])
    monkeypatch.setattr(gpu_timing, "throttled_count", lambda: next(counts))
    calls = []

    def measure():
        calls.append(1)
        gpu_timing.note(gpu_timing.Timing(0.05, True, enqueue_ms=0.2, preroll_ms=1.0))
        return 7
    # No cgroup quota: the throttling is contention, not a property of the node; measured again.
    monkeypatch.setattr(sc, "_fixed_cpu_quota", lambda: False)
    assert sc.measured("m", {"N": 2}, measure, facts=FACTS) == 7
    assert len(calls) == sc.MEASURE_TRIES
    calls.clear()
    monkeypatch.setattr(sc, "_fixed_cpu_quota", lambda: True)
    assert sc.measured("m", {"N": 1}, measure, facts=FACTS) == 7
    assert len(calls) == 1
    key = sc.make_key("m", {"N": 1}, facts=FACTS)
    ok, _, _ = sc.load_entry(sc.entry_path("m", key), key)
    entry = json.load(open(sc.entry_path("m", key)))
    assert ok and entry["evidence"]["throttled_periods"] == 4
    assert entry["evidence"]["gpu"] == entry["evidence"]["gpu_bound"] == 1


def test_cpu_throttled_count_sums_the_cgroup_path(tmp_path):
    from tnd.cpu_quota import cpu_throttled_count
    (tmp_path / "kubepods" / "pod1").mkdir(parents=True)
    (tmp_path / "cpu.stat").write_text("usage_usec 9\nnr_periods 50\nnr_throttled 3\n")
    (tmp_path / "kubepods" / "pod1" / "cpu.stat").write_text("nr_periods 40\nnr_throttled 5\n")
    proc = tmp_path / "cgroup"
    proc.write_text("0::/kubepods/pod1\n")
    assert cpu_throttled_count(str(tmp_path), str(proc)) == 8
    assert cpu_throttled_count(str(tmp_path / "none"), str(proc)) is None


IDENT = dict(gpus={"NVIDIA H100 80GB HBM3": 2}, driver="570.86", package="iturai-qix 0.4.0",
             torch_version="2.11.0", torch_cuda="12.8")


def test_the_root_holds_the_entries_and_the_compiler_caches_unless_set(tmp_path):
    """QIX_CACHE_DIR roots everything; a compiler cache variable the operator set is kept; the
    default root is the user cache directory."""
    env = {"QIX_CACHE_DIR": str(tmp_path / "q"), "TRITON_CACHE_DIR": "/mine/triton"}
    assert sc.cache_dir(env) == str(tmp_path / "q" / "startup")
    got = {n: (v, src) for n, v, src in sc.point_compiler_caches(env)}
    assert got["TRITON_CACHE_DIR"] == ("/mine/triton", "operator")
    assert got["FLASHINFER_WORKSPACE_BASE"] == (str(tmp_path / "q" / "flashinfer"), "qix cache")
    assert env["TORCHINDUCTOR_CACHE_DIR"] == str(tmp_path / "q" / "inductor")
    assert sc.cache_root({"XDG_CACHE_HOME": "/x"}) == "/x/qix"
    assert sc.cache_dir({"XDG_CACHE_HOME": "/x", sc.ENV_DIR: "/y"}) == "/y"
    blocker = tmp_path / "file"
    blocker.write_text("")                       # a root that cannot be a directory
    env2 = {"QIX_CACHE_DIR": str(blocker / "q")}
    assert {src for _, _, src in sc.point_compiler_caches(env2)} == {"unwritable root"}
    assert "TRITON_CACHE_DIR" not in env2


def test_run_identity_keys_gpu_driver_model_and_version(tmp_path):
    """Each part of the identity changes the run record; a local checkpoint is its path and
    the digest of its config.json; a hub snapshot directory names the revision."""
    a = sc.run_identity("org/m", "abc123", **IDENT)
    assert a["model"] == {"id": "org/m", "revision": "abc123"}
    assert sc.run_identity("org/m", None, "/hf/models--org--m/snapshots/def456",
                           **IDENT)["model"]["revision"] == "def456"
    digests = {sc.key_digest(a)}
    for change in ({"gpus": {"NVIDIA H100 80GB HBM3": 4}}, {"driver": "575.1"},
                   {"package": "iturai-qix 0.5.0"}, {"torch_cuda": "13.0"}):
        digests.add(sc.key_digest(sc.run_identity("org/m", "abc123", **{**IDENT, **change})))
    digests.add(sc.key_digest(sc.run_identity("org/m", "other", **IDENT)))
    assert len(digests) == 6
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"hidden_size": 8}')
    b = sc.run_identity(str(ckpt), **IDENT)
    (ckpt / "config.json").write_text('{"hidden_size": 16}')
    sc._FILE_DIGESTS.clear()
    c = sc.run_identity(str(ckpt), **IDENT)
    assert b["model"]["path"] == c["model"]["path"] and b != c


def test_the_start_line_names_reuse_and_survives_a_torn_record(tmp_path):
    """Start 1 measures and keeps a run record; start 2 reuses and says so; a torn entry or a
    torn record means measure again, never a failed start."""
    ident = sc.run_identity("org/m", "abc123", **IDENT)
    sc.measured("mhc_tile", {"N": 1}, lambda: 1, facts=FACTS, describe="rows 1")
    sc.measured("mhc_tile", {"N": 2}, lambda: 2, facts=FACTS, describe="rows 2")
    line = sc.start_report(ident)
    assert line.startswith("auto-config: start-up cache = reused 0 of 2 entries; measured mhc_tile")
    assert "first start" in line
    sc.reset_outcomes()                           # the next start, a new process
    sc.measured("mhc_tile", {"N": 1}, lambda: 9, facts=FACTS, describe="rows 1")
    sc.measured("mhc_tile", {"N": 2}, lambda: 9, facts=FACTS, describe="rows 2")
    line = sc.start_report(ident)
    assert "reused 2 of 2 entries (mhc_tile x2)" in line and "previous start" in line
    with open(sc.run_record_path(ident), "w") as fh:
        fh.write('{"identity": ')                 # torn record
    path = sc.entry_path("mhc_tile", sc.make_key("mhc_tile", {"N": 1}, facts=FACTS))
    with open(path, "w") as fh:
        fh.write("not json")                      # torn entry
    sc.reset_outcomes()
    assert sc.measured("mhc_tile", {"N": 1}, lambda: 3, facts=FACTS, describe="rows 1") == 3
    line = sc.start_report(ident)
    assert "reused 0 of 1 entries; measured mhc_tile (unreadable" in line
    assert "first start" in line                  # the torn record counts as no record
    assert list(json.load(open(sc.run_record_path(ident)))["measured"]) == ["mhc_tile"]


def test_an_unwritable_cache_directory_never_stops_a_start(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv(sc.ENV_DIR, str(blocker / "cache"))
    assert sc.measured("m", {"N": 1}, lambda: 4, facts=FACTS) == 4
    line = sc.start_report(sc.run_identity("org/m", "r", **IDENT))
    assert "measured m" in line and "run record not written" in line


def test_the_tally_counts_each_entry_once_per_key(tmp_path):
    """One name looked up for several shapes is several entries (the `warmed_rows` pattern:
    `lookup` then `store` per shape), and a peek `lookup` before a `measured` of the same key
    (the mixed-route price) is one entry, not two."""
    def start():
        sc.reset_outcomes()
        for n in (1, 2, 3):
            key, path, value = sc.lookup("dg_warm", {"N": n}, facts=FACTS)
            if value is None:
                sc.store("dg_warm", key, path, {"rows": [n]})
        for c in (8, 16):
            sc.lookup("mrp", {"C": c}, facts=FACTS)
        for c in (8, 16):
            sc.measured("mrp", {"C": c}, lambda: 1, facts=FACTS, describe=f"ctx {c}")
        return sc.start_report()
    assert "reused 0 of 5 entries; measured dg_warm (absent), mrp (" in start()
    assert "reused 5 of 5 entries (dg_warm x3, mrp x2)" in start()


def test_the_default_root_is_the_user_cache_not_the_weights_disk():
    """No QIX_CACHE_DIR: ${XDG_CACHE_HOME:-~/.cache}/qix, whatever HF_HOME or HF_HUB_CACHE say;
    an explicit root (a resolved --cache-dir) wins over all of them."""
    assert sc.cache_root({"HF_HOME": "/data/hf", "XDG_CACHE_HOME": "/x"}) == "/x/qix"
    home = os.path.join(os.path.expanduser("~"), ".cache", "qix")
    assert sc.cache_root({"HF_HUB_CACHE": "/data/hf/hub/"}) == home
    assert sc.cache_root({}) == home
    assert sc.cache_root({"QIX_CACHE_DIR": "/q", "HF_HOME": "/data/hf"}) == "/q"


def test_the_explicit_root_puts_every_compiler_cache_under_it(tmp_path):
    env = {"QIX_CACHE_DIR": str(tmp_path / "env")}
    sc.point_compiler_caches(env, root=str(tmp_path / "flag"))
    for name, sub in sc.COMPILER_CACHES:
        assert env[name] == str(tmp_path / "flag" / sub)


def test_serve_reports_the_cache_after_every_cached_measurement_and_points_caches_after_handoff():
    """`start_report` runs after the KV-growth attach (the served-step warms and probes) and the
    mixed-route price, before readiness; `point_compiler_caches` runs after the tnd-serve
    hand-off, so ranks do not inherit the chosen paths as operator settings."""
    src = open(os.path.join(os.path.dirname(__file__), "..", "python", "tnd", "serve.py"),
               encoding="utf-8").read()
    report = src.index("_sc.start_report(")
    assert src.index("_attach(server.grow_kv_blocks") < report
    assert src.index("        _price()\n") < report < src.index("compile_log.mark_ready()")
    assert "model_revision_uri" in src[report:report + 300]
    main = src.index("def main(")
    assert (src.index("_auto_config_layout(args, ", main)
            < src.index("_sc.point_compiler_caches()", main)
            < src.index('os.environ["CUTE_DSL_CACHE_DIR"]', main))
