"""Sleep and wake, the Python memory side (`tnd.sleep_mode`), CPU only.

A fake runner stands in for `GenerationModelRunner`: CPU tensors play the GPU's.
"""
import torch

from tnd.sleep_mode import SleepHandler, sleep_unavailable_reason


class _Net(torch.nn.Module):
    def __init__(self, seed: int):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.a = torch.nn.Linear(8, 4)
        self.b = torch.nn.Linear(4, 2)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g))
        self.register_buffer("scale", torch.arange(3, dtype=torch.float32))
        # A view that shares the first layer's weight storage, as fused layers do.
        self.view = self.a.weight[1:3]


class _FakeRunner:
    def __init__(self):
        self.model = _Net(0)
        self.calls = []

    def release_kv_for_sleep(self):
        self.calls.append("release_kv")
        return 7

    def rebuild_kv_after_sleep(self):
        self.calls.append("rebuild_kv")


def _snapshot(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def test_level1_frees_weights_and_restores_them_from_host_and_level2_reloads():
    runner = _FakeRunner()
    before = _snapshot(runner.model)
    view_before = runner.model.view.detach().clone()
    weight_obj = runner.model.a.weight
    reloads = []

    def reload():
        reloads.append(1)
        return _Net(0)  # the same source gives the same weights

    h = SleepHandler(runner, reload=reload)

    h.release(1)
    assert runner.calls == ["release_kv"]
    assert all(p.untyped_storage().nbytes() == 0 for p in runner.model.parameters())
    assert runner.model.scale.untyped_storage().nbytes() == 0
    h.restore(1)
    assert runner.calls == ["release_kv", "rebuild_kv"]
    assert reloads == []
    assert runner.model.a.weight is weight_obj  # same Parameter, no rebinding
    for k, v in _snapshot(runner.model).items():
        assert torch.equal(v, before[k]), k
    assert torch.equal(runner.model.view, view_before)  # views follow the storage

    h.release(2)
    assert all(p.untyped_storage().nbytes() == 0 for p in runner.model.parameters())
    h.restore(2)
    assert reloads == [1]
    for k, v in _snapshot(runner.model).items():
        assert torch.equal(v, before[k]), k
    assert runner.calls == ["release_kv", "rebuild_kv", "release_kv", "rebuild_kv"]


def test_level2_without_a_reload_refuses_before_freeing_and_the_reasons_name_the_cause():
    runner = _FakeRunner()
    h = SleepHandler(runner, reload=None)
    try:
        h.release(2)
        raise AssertionError("level 2 with no reload must raise")
    except RuntimeError as e:
        assert "level 1" in str(e)
    assert runner.calls == []
    assert all(p.untyped_storage().nbytes() > 0 for p in runner.model.parameters())

    assert sleep_unavailable_reason(runner, tp_size=1, ep=False) is None
    assert "tensor parallelism" in sleep_unavailable_reason(runner, tp_size=2, ep=False)
    assert "expert parallelism" in sleep_unavailable_reason(runner, tp_size=1, ep=True)
    runner.kv_host_tier = object()
    assert "host tier" in sleep_unavailable_reason(runner, tp_size=1, ep=False)
    assert "no sleep hooks" in sleep_unavailable_reason(object(), tp_size=1, ep=False)


class _Prepared(torch.nn.Module):
    """A layer that keeps a repacked copy of its weight as a plain attribute, as a
    prepared expert GEMM does."""

    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)
        self.lin.packed = self.lin.weight.detach().t().contiguous()


class Fp8BlockLinear(torch.nn.Module):  # the name of the DeepSeek-V4 layer with address keys
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(2, 2))


def test_models_with_unparked_tensors_or_address_keyed_caches_cannot_sleep():
    from tnd.sleep_mode import unparked_state_reason

    net = _Net(0)
    net.alias = net.a.weight[0]  # a view of a parameter's storage follows it: fine
    assert unparked_state_reason(net) is None

    prepared = _Prepared()
    why = unparked_state_reason(prepared)
    assert why is not None and "lin.packed" in why

    runner = _FakeRunner()
    runner.model = prepared
    assert "lin.packed" in sleep_unavailable_reason(runner, tp_size=1, ep=False)

    why = unparked_state_reason(torch.nn.Sequential(Fp8BlockLinear()))
    assert why is not None and "device addresses" in why

    # A cache built after start-up: release refuses before it frees anything, and
    # the C++ undo (restore) then rebuilds nothing.
    runner = _FakeRunner()
    h = SleepHandler(runner, reload=None)
    runner.model.b.scale_cache = torch.ones(3)
    try:
        h.release(1)
        raise AssertionError("release must refuse a model holding an unparked tensor")
    except RuntimeError as e:
        assert "b.scale_cache" in str(e)
    h.restore(1)
    assert runner.calls == []
    assert all(p.untyped_storage().nbytes() > 0 for p in runner.model.parameters())


def test_a_growable_kv_pool_is_unmapped_on_sleep_and_rebuilt_through_a_new_space():
    """`GenerationModelRunner.release_kv_for_sleep` / `rebuild_kv_after_sleep` with a
    `KvSpace` over a fake mapping library: the old reservation is released (its last
    view died), and wake maps a new one of the same capacity with every block the
    engine counts, which the same grower then holds."""
    import gc
    import types
    import weakref

    import numpy as np

    from tnd.kv_growth import KvSpace
    from tnd.model_runner import GenerationModelRunner

    class Lib:
        def __init__(self):
            self.next, self.live, self.committed = 1 << 40, set(), {}

        def reserve(self, device, nbytes):
            base, self.next = self.next, self.next + nbytes + 4096
            self.live.add(base)
            self.committed[base] = 0
            return base, 4096

        def commit(self, base, offset, nbytes):
            self.committed[base] = max(self.committed[base], offset + nbytes)

        def wrap(self, base, nbytes, device):
            # `torch.from_numpy` keeps the array alive until the storage dies, as
            # `torch.as_tensor` keeps `VmmLib.wrap`'s array-interface object alive.
            arr = np.zeros(nbytes, dtype=np.uint8)
            weakref.finalize(arr, self.live.discard, base)
            return torch.from_numpy(arr)

    lib = Lib()
    block = (2, 8)  # [2 slabs][capacity blocks][8 entries]

    r = object.__new__(GenerationModelRunner)
    r.device = torch.device("cpu")
    r.model = torch.nn.Linear(2, 2)
    r._use_cuda_graph = False
    built = []

    def build(n, space=None):
        built.append((n, None if space is None else id(space)))
        r.kv_cache = (space.tensor((block[0], n * block[1]), 1, torch.float16, unit=block[1])
                      if space is not None else torch.zeros(n))

    def release():
        r.kv_cache = None
        gc.collect()

    r._build_kv_cache = build
    r._release_kv = release
    r._register_kv_for_rdma = lambda: None
    first = KvSpace(64, 10, "cpu", lib)
    build(64, space=first)
    r._kv_grower = types.SimpleNamespace(space=first, refused=123)
    grower = r._kv_grower
    r.num_gpu_blocks = 24  # the pool grew after start-up; the engine counts 24
    first.blocks = 24
    old_base = first.arrays[0].base
    del first

    assert r.release_kv_for_sleep() == 24
    assert grower.space is None and r.kv_cache is None
    assert old_base not in lib.live, "the sleeping pool is still mapped"

    r.rebuild_kv_after_sleep()
    n, space_id = built[-1]
    space = grower.space
    assert n == 64 and space_id == id(space) and r._kv_grower is grower
    assert space.capacity == 64 and space.blocks == 24 and r.num_gpu_blocks == 24
    assert grower.refused is None
    assert lib.live == {space.arrays[0].base}  # one reservation, not two


class _FakeServer:
    def __init__(self):
        self.remote = None
        self.unavailable = None
        self.handler = None

    def set_sleep_remote(self, allow):
        self.remote = allow

    def set_sleep_unavailable(self, why):
        self.unavailable = why

    def set_sleep_handler(self, release, restore):
        self.handler = (release, restore)


def test_sleep_remote_is_off_by_default_and_reaches_the_server_even_when_sleep_is_refused():
    from tnd.serve import attach_sleep_handler, build_arg_parser

    p = build_arg_parser()
    assert p.parse_args(["--model", "m"]).sleep_remote is False
    assert p.parse_args(["--model", "m", "--sleep-remote"]).sleep_remote is True

    # A rank that can sleep: loopback only unless the operator opted in.
    for remote in (False, True):
        srv = _FakeServer()
        assert attach_sleep_handler(srv, _FakeRunner(), tp_size=1, ep=False, remote=remote) is None
        assert srv.remote is remote and srv.handler is not None
    # A rank that cannot sleep (tensor parallelism): the peer rule is still set,
    # so a remote peer gets 403 before it learns the 501 reason.
    srv = _FakeServer()
    why = attach_sleep_handler(srv, _FakeRunner(), tp_size=2, ep=False)
    assert why and srv.unavailable == why and srv.remote is False and srv.handler is None
