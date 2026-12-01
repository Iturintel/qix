"""The flash-width preset of the dummy DeepSeek-V4 checkpoint (`scripts/make_dummy_v4.py`)
on the CPU.

Terms: the **tiny** preset is the 28.5 MiB dummy (hidden 512); **flash-width** has V4-Flash's
per-layer widths with fewer layers and experts (`make_dummy_v4.flash_width`). The **cycle
construction** (`make_dummy_v4.FlashValues`) makes the main model walk the letters a -> b ->
... -> f -> a and the MTP block draft right on "a" and "c" only, so 1 of 2 drafts is accepted.

What runs here:

  * `FlashWidthConfigTest` (no weights): the resolved config equals V4-Flash's config.json
    (docs/models/reference/deepseek-v4-flash) except the layer and expert counts; the
    ratios keep V4-Flash's order (an even layer count is refused); the size table and the
    key set at 43 layers x 256 experts equal V4-Flash's own index (``total_size`` read from
    the vendored gzip, 69,187 keys), and the default is 8 to 10 GiB; the byte-level
    tokenizer has V4-Flash's 129,280 ids with EOS and "a".."g" where V4-Flash has them; CLI
    options the preset would ignore are refused; `cycle_walk` gives the CPU's 16 of 31.
  * `NarrowFlashTest`: the same code path (`write_streamed`, the cycle construction, the
    byte tokenizer, real vocabulary 129,280) at a narrower width, `NARROW`: hidden 1,024,
    16 heads, ranks 256, expert width 256; head dim, rope, index dims, top-k, hc and the
    quantisation block as V4-Flash. 5 main layers [0, 0, 4, 128, 4], 8 experts. Checked: the
    size table equals the bytes written, per part; two builds have the same sha256 per
    shard; three written tensors equal a fresh draw in the reverse order, in this process
    and in a subprocess under another PYTHONHASHSEED; the loader fills every parameter; a
    40-token prompt's greedy text, MTP off and on in fp32, is the same 48 tokens, it is
    the cycle from "a", and the accept count is `cycle_walk`'s (16 of 31).
  * `FullWidthFlashTest`, only with ``TND_DUMMY_FULL_WIDTH=1`` (about 4 GB of RAM in bf16):
    the same at hidden 4,096, 5 main layers, 8 experts.

    PYTHONPATH=python python -m unittest test_v4_dummy_flash_width   (from tests/)
"""
from __future__ import annotations

import functools
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_REPO, "python"))
sys.path.insert(0, os.path.join(_REPO, "scripts"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

torch.set_grad_enabled(False)

import make_dummy_v4 as D  # noqa: E402
import test_v4_dummy_model as T  # noqa: E402  (the one-request forward and the two chains)

_REF = os.path.join(_REPO, "docs", "models", "reference", "deepseek-v4-flash")
REAL = os.path.join(_REF, "config.json")
REAL_INDEX = os.path.join(_REF, "model.safetensors.index.json.gz")
NARROW = {"hidden_size": 1024, "num_attention_heads": 16, "o_groups": 2, "o_lora_rank": 256,
          "q_lora_rank": 256, "index_n_heads": 16, "moe_intermediate_size": 256}
LAYERS, EXPERTS = 5, 8
# Tensors the seeding tests rebuild alone: fp8 + scale, int64 drawn by argsort, packed fp4.
PROBE_KEYS = ("layers.4.attn.wq_b.weight", "layers.1.ffn.gate.tid2eid",
              "layers.2.ffn.experts.3.w1.weight")


def _sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _digest(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().flatten().view(torch.uint8).numpy().tobytes()).hexdigest()


def narrow_preset():
    return D.flash_width(LAYERS, EXPERTS, NARROW, tokenizer="bytes")


def fresh_digests(preset, keys) -> dict:
    """sha256 of the stored tensors of ``keys`` from a new `FlashValues`, drawn in the
    reverse of ``keys``' order and with no other tensor drawn first."""
    shapes = D.param_shapes(preset.config)
    paths = {D.checkpoint_key(p): p for p in shapes}
    values = D.FlashValues(preset.config, 0)
    out = {}
    for key in reversed(keys):
        p = paths[key]
        out.update({k: _digest(t) for k, t in
                    D._entries(p, values.value(p, shapes[p]), preset.fp8).items()})
    return out


def _written_digests(out: str, keys) -> dict:
    from safetensors import safe_open
    with open(os.path.join(out, "model.safetensors.index.json")) as f:
        where = json.load(f)["weight_map"]
    wanted = set(keys) | {k[:-len("weight")] + "scale" for k in keys if k.endswith(".weight")}
    got = {}
    for k in sorted(wanted & set(where)):
        with safe_open(os.path.join(out, where[k]), framework="pt") as f:
            got[k] = _digest(f.get_tensor(k))
    return got


@functools.lru_cache(maxsize=None)
def _full_depth_shapes() -> dict:
    """The parameter shapes at V4-Flash's 43 layers x 256 experts (meta device)."""
    return D.param_shapes(D.flash_width(43, 256).config)


def _stored_keys(preset, shapes: dict) -> set:
    """The checkpoint keys `write` stores: each key, and a ``.scale`` beside a quantised one."""
    keys = set()
    for path in shapes:
        key = D.checkpoint_key(path)
        keys.add(key)
        if ".ffn.experts." in path or path.endswith(preset.fp8):
            keys.add(key[:-len(".weight")] + ".scale")
    return keys


def _written_parts(out: str) -> dict:
    """``{part: bytes}`` read back from the shards' headers."""
    from safetensors import safe_open
    table = dict.fromkeys(D.PARTS, 0)
    for name in sorted(os.listdir(out)):
        if name.endswith(".safetensors"):
            with safe_open(os.path.join(out, name), framework="pt") as f:
                for k in f.keys():
                    t = f.get_tensor(k)
                    table[D.part_of(k)] += t.numel() * t.element_size()
    return table


class FlashWidthConfigTest(unittest.TestCase):

    def test_the_widths_are_v4_flashs(self):
        with open(REAL) as f:
            real = json.load(f)
        got = D.flash_width().config
        changed = {k for k in real if got[k] != real[k]}
        self.assertEqual({"num_hidden_layers", "n_routed_experts", "compress_ratios"}, changed)
        self.assertEqual(set(real), set(got))
        self.assertEqual((D.FLASH_LAYERS, D.FLASH_EXPERTS),
                         (got["num_hidden_layers"], got["n_routed_experts"]))

    def test_the_ratios_keep_v4_flashs_order(self):
        with open(REAL) as f:
            self.assertEqual(json.load(f)["compress_ratios"], D.flash_ratios(43))
        self.assertEqual([0, 0, 4, 128, 4, 0], D.flash_ratios(5))
        self.assertEqual(D.FLASH_LAYERS + 1, len(D.flash_width().config["compress_ratios"]))

    def test_layer_and_expert_floors_are_refused(self):
        # (6, 32): an even count would end the ratios 4, 4, 0, out of V4-Flash's order
        for layers, experts in ((4, 32), (6, 32), (0, 32), (11, 6), (11, 10)):
            with self.assertRaises(ValueError):
                D.flash_width(layers, experts)
        for over in ({"layers": 5}, {"experts": 0}, {"tokenizer": "bytes"}):
            with self.assertRaises(ValueError):
                D.resolve("tiny", **over)
        with self.assertRaises(ValueError):
            D.resolve("flash-width", layers=0)

    def test_cli_options_the_preset_would_ignore_are_refused(self):
        for argv in (["--head-gain", "2", "--preset", "flash-width"],
                     ["--preset", "tiny", "--tokenizer-dir", "x"],
                     ["--preset", "flash-width", "--tokenizer", "bytes", "--tokenizer-dir", "x"],
                     ["--preset", "tiny", "--tokenizer", "bytes"],
                     ["--preset", "tiny", "--layers", "0"]):
            with self.assertRaises(SystemExit, msg=argv), mock.patch("sys.stderr"):
                D.main(["--out", "unused"] + argv)

    def test_the_size_table_at_v4_flashs_depth_is_v4_flashs_checkpoint(self):
        """V4-Flash's model.safetensors.index.json (vendored, gzip): the ``total_size``
        and the key set."""
        with gzip.open(REAL_INDEX) as f:
            index = json.load(f)
        preset = D.flash_width(43, 256)
        self.assertEqual(index["metadata"]["total_size"], sum(D.size_table(preset).values()))
        self.assertEqual(set(index["weight_map"]), _stored_keys(preset, _full_depth_shapes()))

    def test_the_default_fits_a_32_gb_card_with_room(self):
        total = sum(D.size_table(D.flash_width()).values())
        self.assertTrue(8 * 2**30 <= total <= 10 * 2**30, total / 2**30)

    def test_the_byte_tokenizer_has_v4_flashs_ids(self):
        tok, conf = D.bytes_tokenizer(D.FLASH_CONFIG["vocab_size"])
        vocab = tok["model"]["vocab"]
        self.assertEqual(list(range(129_280)), sorted(vocab.values()))
        D.check_live_ids(tok)
        self.assertEqual([1, 67, 68, 69, 70, 71, 72, 73], list(D.FLASH_LIVE))
        self.assertEqual(D.REAL_SPECIALS[1], conf["eos_token"])

    def test_tokenizer_files_that_are_not_v4_flashs_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            for name in D.REAL_TOKENIZER:
                with open(os.path.join(d, name), "w") as f:
                    f.write("{}")
            with self.assertRaises(ValueError):
                D.real_tokenizer(d)
        tok, _ = D.bytes_tokenizer(D.FLASH_CONFIG["vocab_size"])
        tok["model"]["vocab"]["a"] = 99
        with self.assertRaises(ValueError):
            D.check_live_ids(tok)

    def test_the_cycle_walk_accepts_one_draft_in_two(self):
        good = {D.FLASH_CYCLE.index(t) for t in D.FLASH_GOOD}
        self.assertEqual(0.5, D.cycle_acceptance(len(D.FLASH_CYCLE), good))
        self.assertEqual(0.4, D.cycle_acceptance(7, {0, 3}))

    def test_the_walk_of_48_tokens_is_the_cpus_count(self):
        """16 of 31: measured on the CPU at 5 and 11 layers (plan §9.5). A right draft
        at the cap is cut to one token and counts no accept, as the worker counts."""
        good = {D.FLASH_CYCLE.index(t) for t in D.FLASH_GOOD}
        self.assertEqual((16, 31), D.cycle_walk(len(D.FLASH_CYCLE), good, 47))
        self.assertEqual((0, 1), D.cycle_walk(6, {0}, 1))


class _FlashDirTest(unittest.TestCase):
    """Builds one flash-width directory for the class (``OVERRIDES``, ``DTYPE``)."""

    OVERRIDES: dict | None = NARROW
    DTYPE = torch.float32

    @classmethod
    def setUpClass(cls):
        cls._dir = tempfile.TemporaryDirectory()
        cls.preset = D.flash_width(LAYERS, EXPERTS, cls.OVERRIDES, tokenizer="bytes")
        cls.cycle = [D.FLASH_CYCLE[i % len(D.FLASH_CYCLE)] for i in range(48)]
        cls.meta = D.write(cls._dir.name, 0, preset=cls.preset)

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def _load(self, mtp: bool):
        D.clear_engine_caches()
        m, rep, _ = D.load(self._dir.name, mtp=mtp, dtype=self.DTYPE)
        self.assertEqual(([], [], []), (rep["unfilled"], rep["errors"], rep["no_target"]))
        m.set_spec_slot_space(self.preset.knobs["max_num_seqs"])
        return m

    def check_mtp_against_plain(self, exact: bool):
        p = T.prompt(40)
        plain = self._load(False)
        first = int(T.forward(plain, p, 0)[-1].argmax())
        want = [first] + T.plain_chain(plain, p + [first], 47, len(p))
        del plain
        m = self._load(True)
        got, acc, steps = T.mtp_chain(m, int(T.forward(m, p, 0)[-1].argmax()), len(p), 48)
        print(f"\n  {self.__class__.__name__}: {acc} of {steps} drafts accepted; text {want[:12]}")
        if exact:
            self.assertEqual(want, got)
        self.assertGreater(acc, 0, "the accept path ran")
        self.assertLess(acc, steps, "the reject path ran")
        # the cycle construction's exact claims: the text is the cycle from "a", and the
        # accept count is the walk's
        self.assertEqual(self.cycle, got)
        good = {D.FLASH_CYCLE.index(t) for t in D.FLASH_GOOD}
        self.assertEqual(D.cycle_walk(len(D.FLASH_CYCLE), good, 47), (acc, steps))


class NarrowFlashTest(_FlashDirTest):

    def test_the_size_table_is_the_bytes_written(self):
        self.assertEqual(self.meta["size"], _written_parts(self._dir.name))
        self.assertEqual(self.meta["bytes"], sum(self.meta["size"].values()))

    def test_two_builds_are_the_same_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            D.write(d, 0, preset=self.preset)
            names = sorted(n for n in os.listdir(d) if n != "dummy_v4.json")
            self.assertEqual(sorted(n for n in os.listdir(self._dir.name) if n != "dummy_v4.json"),
                             names)
            for n in names:
                self.assertEqual(_sha(os.path.join(d, n)), _sha(os.path.join(self._dir.name, n)), n)

    def test_a_tensor_does_not_depend_on_what_was_drawn_before_it(self):
        """Per-tensor seeds: the written bytes equal a fresh draw of the same tensors
        in the reverse order with nothing drawn first (one shared generator fails)."""
        got = _written_digests(self._dir.name, PROBE_KEYS)
        self.assertEqual(5, len(got), got)      # wq_b + scale, tid2eid, w1 + scale
        self.assertEqual(got, fresh_digests(self.preset, PROBE_KEYS))

    def test_a_tensor_does_not_depend_on_pythons_hash_seed(self):
        """The same draw in a fresh process under another PYTHONHASHSEED (a seed taken
        from ``hash(path)`` fails)."""
        seed = "2" if os.environ.get("PYTHONHASHSEED") == "1" else "1"
        code = ("import json, test_v4_dummy_flash_width as W; "
                "print(json.dumps(W.fresh_digests(W.narrow_preset(), W.PROBE_KEYS)))")
        # The caller's PYTHONPATH stays last: torch may be installed only there.
        paths = [os.path.join(_REPO, "python"), _HERE, os.environ.get("PYTHONPATH", "")]
        env = dict(os.environ, PYTHONHASHSEED=seed,
                   PYTHONPATH=os.pathsep.join(p for p in paths if p))
        out = subprocess.run([sys.executable, "-c", code], cwd=_HERE, env=env, check=True,
                             capture_output=True, text=True).stdout
        self.assertEqual(_written_digests(self._dir.name, PROBE_KEYS),
                         json.loads(out.strip().splitlines()[-1]))

    def test_the_structure_is_v4_flashs_in_miniature(self):
        m = self._load(True)
        self.assertEqual([0, 0, 4, 128, 4], list(m.stack.ratios))
        self.assertIsNotNone(m.stack.mtp)
        # one shard per main layer, the MTP block, the embedding, the head
        self.assertEqual(LAYERS + 3, len([n for n in os.listdir(self._dir.name)
                                          if n.endswith(".safetensors")]))

    def test_mtp_emits_the_plain_tokens_and_both_paths_run(self):
        self.check_mtp_against_plain(exact=True)


@unittest.skipUnless(os.environ.get("TND_DUMMY_FULL_WIDTH") == "1",
                     "TND_DUMMY_FULL_WIDTH=1: hidden 4,096 on the CPU, about 4 GB of RAM in bf16")
class FullWidthFlashTest(_FlashDirTest):

    OVERRIDES = None
    DTYPE = torch.bfloat16

    def test_both_paths_run_at_v4_flashs_width(self):
        self.check_mtp_against_plain(exact=False)


del _FlashDirTest            # the base class has no tests of its own

if __name__ == "__main__":
    unittest.main(verbosity=2)
