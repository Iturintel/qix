"""The dummy DeepSeek-V4 checkpoint (`scripts/make_dummy_v4.py`) on the CPU.

What runs here, on the model the server would build from the directory (the
loader's sequence: meta build, `to_empty`, derived tables, then
`load_v4_weights_for_model`), driven through `V4ForCausalLM.forward` the way the
model runner lays a step out:

  * the build is deterministic (two builds, the same bytes) and the load fills
    every parameter, the MTP block included;
  * fp32: the MTP loop (verify steps on the model's own drafts) emits the plain
    greedy tokens, 48 of 48, and both the accept and the reject paths run (the
    head's live rows and `mtp_follows` make a draft right about half the time);
  * fp32: a 300-token prompt cut into chunks of 128 gives the unchunked prompt's
    last-row logits (to 1e-4, the chunk-road tolerance of
    tests/test_v4_chunk_prefill_road.py) and the same next 8 tokens, plain and
    with MTP on.

THE SAME MODEL ON EVERY HOST. A V4 model picks its kernel routes from the host:
on an sm_100 machine a default load puts the experts in the layout of
FlashInfer's trtllm kernel, which has no CPU route, and 3 of these 5 tests then
failed there (B300, 2026-11-12). `make_dummy_v4.load` now pins the CPU routes
(`CPU_ROUTES`) for a CPU load and every forward here holds the same pins, so the
file tests one model, the CPU one, with or without a GPU in the machine.
`CpuLoadOnAnSm100HostTest` checks that on a host without a GPU by answering the
route probes as an sm_100 host answers them.

`EngineCachesTest`: the shared workaround for the engine's process-lifetime
`v4_mhc_fused._F32` cache (`make_dummy_v4.clear_engine_caches`, `release_gpu`).

Not here (GPU only, `benchmarks/v4_dummy_flow.py`): the `LLM` API and the
server, graph capture, the startup memory walk, the prefix cache, bf16 kernels.

    PYTHONPATH=python python tests/test_v4_dummy_model.py
"""
from __future__ import annotations

import contextlib
import gc
import hashlib
import os
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_REPO, "python"))
sys.path.insert(0, os.path.join(_REPO, "scripts"))

import torch  # noqa: E402

torch.set_grad_enabled(False)

import make_dummy_v4 as D  # noqa: E402

BS = 128
TOL = 1e-4
# One request per forward (no ragged roads), on the routes the model was loaded with.
ENV = {"TND_V4_MTP_RAGGED": "0", "TND_V4_RAGGED": "0", **D.CPU_ROUTES}
_DIR = None


def setUpModule():
    global _DIR
    _DIR = tempfile.TemporaryDirectory()
    D.write(_DIR.name)


def tearDownModule():
    _DIR.cleanup()


class _Cache:
    num_blocks, block_size = 16, BS


BT = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)


def slot(p: int) -> int:
    return int(BT[0, p // BS]) * BS + p % BS


def forward(m, toks, p0, verify=False):
    """One step of request 0 (slot 0): ``toks`` from position ``p0``; a verify
    row when ``verify`` (the emitted token and a placeholder for the draft)."""
    n = len(toks)
    pos = torch.arange(p0, p0 + n)
    kw = {"spec_verify_mask": torch.tensor([True]), "num_verify": 1} if verify else {}
    with mock.patch.dict(os.environ, ENV):
        return m(torch.tensor(toks), pos, kv_cache=_Cache(),
                 slot_mapping=torch.tensor([slot(int(p)) for p in pos]), block_table=BT,
                 query_start_loc=torch.tensor([0, n]), num_prefills=int(n > 1),
                 num_decodes=int(n == 1), max_seq_len=p0 + n,
                 spec_slots=torch.tensor([0], dtype=torch.int32), **kw)


def load(mtp: bool):
    # A second model in one process: drop the engine-defect cache first
    # (`D.clear_engine_caches`). An fp32 CPU model never fills it (`_f32` returns an
    # fp32 tensor as it is), so this clears nothing here today.
    D.clear_engine_caches()
    m, rep, _ = D.load(_DIR.name, mtp=mtp)
    m.set_spec_slot_space(D.KNOBS["max_num_seqs"])
    return m, rep


def prompt(n: int, seed: int = 1) -> list:
    return torch.randint(2, 258, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


def plain_chain(m, toks, n_new, p):
    """Greedy decode of ``n_new`` tokens after ``toks[-1]`` at position ``p``."""
    out = list(toks)
    while len(out) < len(toks) + n_new:
        out.append(int(forward(m, [out[-1]], p)[0].argmax()))
        p += 1
    return out[len(toks):]


def mtp_chain(m, first: int, p: int, n: int):
    """The MTP loop from the first generated token ``first`` at position ``p``;
    ``(tokens, accepted, steps)``."""
    out, acc, steps = [first], 0, 0
    while len(out) < n:
        o = forward(m, [out[-1], 0], p, verify=True)
        d = int(m.take_spec_drafts()[0])
        a1, a2 = int(o[0].argmax()), int(o[1].argmax())
        steps += 1
        if a1 == d:
            out += [a1, a2]
            acc += 1
            p += 2
        else:
            out.append(a1)
            p += 1
    return out[:n], acc, steps


def _sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class BuildAndLoadTest(unittest.TestCase):

    def test_two_builds_are_the_same_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            D.write(d)
            for f in ("model.safetensors", "tokenizer.json", "config.json"):
                self.assertEqual(_sha(os.path.join(d, f)), _sha(os.path.join(_DIR.name, f)), f)

    def test_the_load_fills_every_parameter_and_the_mtp_block(self):
        m, rep = load(mtp=True)
        self.assertEqual([], rep["unfilled"])
        self.assertEqual([], rep["errors"])
        self.assertEqual([], rep["no_target"])
        self.assertIsNotNone(m.stack.mtp)
        self.assertEqual(sorted({0, 4, 128}), sorted(set(m.stack.ratios)))


class CpuLoadOnAnSm100HostTest(unittest.TestCase):
    """A CPU load takes the CPU routes on a host whose defaults are the GPU's."""

    def _sm100_host(self):
        """The route probes answer as on a B200/B300 with the libraries a TND
        install has: CUDA present, sm_100, FlashInfer's trtllm MoE importable,
        the mx GEMM runnable (it needs Triton, `mx_gemm_supported`) and DeepGEMM's
        probe passed (`deepgemm_default_ok`). Without the last two, a host with
        no Triton or DeepGEMM (this repo's PC) resolved the dense GEMM and `wo_a`
        defaults to bf16 on its own, and dropping `TND_V4_FP8_GEMM` or
        `TND_V4_WO_A` from `D.CPU_ROUTES` passed. Without the pins in `D.load`
        each of the three makes a GPU layout, as on the real host."""
        from tnd.models import deepseek_v4_fp8_linear as FL
        from tnd.models import deepseek_v4_stacked_experts as SE
        return (mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)),
                mock.patch.object(SE, "_trtllm_unavailable", return_value=""),
                mock.patch.object(FL, "mx_gemm_supported", return_value=True),
                mock.patch.object(FL, "deepgemm_default_ok", return_value=True))

    def test_the_experts_are_in_a_layout_the_cpu_reads(self):
        from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear
        with contextlib.ExitStack() as host:
            for patch in self._sm100_host():
                host.enter_context(patch)
            m, rep = load(mtp=True)
        self.assertEqual([], rep["unfilled"])
        stacks = [blk.ffn.experts_stacked for blk in m.stack.blocks] + [
            m.stack.mtp.ffn.experts_stacked]
        self.assertEqual([False] * len(stacks), [s.trtllm_layout for s in stacks])
        # each pin alone: TND_V4_FP8_GEMM keeps the dense projections bf16, TND_V4_WO_A
        # keeps `wo_a` bf16 (an Fp8BlockLinear either way when the pin is missing)
        self.assertEqual([], [n for n, mod in m.named_modules()
                              if isinstance(mod, Fp8BlockLinear)])
        self.assertEqual([], [n for n, mod in m.named_modules() if getattr(mod, "wo_a_fp8", False)])
        # and the model runs: the unit prompt's first token, as on a plain CPU load
        want, _ = load(mtp=True)
        p = prompt(40)
        self.assertTrue(torch.equal(forward(m, p, 0)[-1], forward(want, p, 0)[-1]))


class EngineCachesTest(unittest.TestCase):
    """`D.clear_engine_caches` and `D.release_gpu`, the workaround for the
    process-lifetime `v4_mhc_fused._F32` cache, shared by the flow and the GPU
    tests."""

    def test_the_cache_is_left_empty(self):
        from tnd.kernels import v4_mhc_fused as MF
        saved = dict(MF._F32)
        self.addCleanup(lambda: (MF._F32.clear(), MF._F32.update(saved)))
        MF._F32[(1, torch.bfloat16, 3)] = torch.zeros(3)
        MF._F32[(2, torch.float32, 24, "bf16")] = torch.zeros(24)
        self.assertEqual(2 + len(saved), D.clear_engine_caches())
        self.assertEqual({}, MF._F32)
        self.assertEqual(0, D.clear_engine_caches())

    def test_release_collects_clears_and_empties_the_allocator_cache(self):
        from tnd.kernels import v4_mhc_fused as MF
        saved = dict(MF._F32)
        self.addCleanup(lambda: (MF._F32.clear(), MF._F32.update(saved)))
        MF._F32[(1, torch.bfloat16, 3)] = torch.zeros(3)
        calls = []
        with mock.patch.object(gc, "collect", lambda: calls.append("gc")),                 mock.patch.object(torch.cuda, "is_available", return_value=True),                 mock.patch.object(torch.cuda, "empty_cache", lambda: calls.append("empty")):
            D.release_gpu()
        self.assertEqual(["gc", "empty"], calls)
        self.assertEqual({}, MF._F32)


class MtpEqualsPlainTest(unittest.TestCase):

    def test_mtp_emits_the_plain_tokens_and_both_paths_run(self):
        p = prompt(40)
        plain, _ = load(mtp=False)
        first = int(forward(plain, p, 0)[-1].argmax())
        want = [first] + plain_chain(plain, p + [first], 47, len(p))
        m, _ = load(mtp=True)
        self.assertEqual(first, int(forward(m, p, 0)[-1].argmax()))
        got, acc, steps = mtp_chain(m, first, len(p), 48)
        self.assertEqual(want, got)
        self.assertGreater(acc, 0, "the accept path ran")
        self.assertLess(acc, steps, "the reject path ran")


class ChunkedPromptTest(unittest.TestCase):
    """A 300-token prompt in chunks of 128 equals the prompt in one forward."""

    CUTS = (0, 128, 256, 300)

    def _run(self, mtp, chunked):
        m, _ = load(mtp)
        p = prompt(self.CUTS[-1], 5)
        cuts = self.CUTS if chunked else (0, self.CUTS[-1])
        for lo, hi in zip(cuts, cuts[1:]):
            last = forward(m, p[lo:hi], lo)[-1]
        first = int(last.argmax())
        if mtp:
            return last, mtp_chain(m, first, len(p), 8)[0]
        return last, [first] + plain_chain(m, p + [first], 7, len(p))

    def _check(self, mtp):
        lg_c, t_c = self._run(mtp, True)
        lg_w, t_w = self._run(mtp, False)
        torch.testing.assert_close(lg_c, lg_w, rtol=TOL, atol=TOL)
        self.assertEqual(t_w, t_c)

    def test_plain(self):
        self._check(False)

    def test_mtp(self):
        self._check(True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
