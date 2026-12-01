"""The tiny dummy built for an acceptance rate (`make_dummy_v4.py --mtp-accept`,
`scripts/dummy_v4_mtp.py`), on the CPU.

THREE KINDS OF TEST, cheapest first:

  * `ValuesTest`, `FitTest`, `OptionTest`: no model runs. They read the values the
    construction writes (on a small stand-in set of tensors) and the arithmetic of
    the fit. They prove the parts the rate is made of: every live token's
    embedding scores its successor's head row and no other live row's random
    part; the EOS row is zero; the MTP block reads the next token; the fitted
    gain is the one where the departure rate on given hidden states equals
    ``1 - accept``; the default build does not come here.
  * `BuiltDummyTest`, ONLY WITH ``TND_DUMMY_MTP_BUILD=1`` (about 3 minutes on the
    CPU; skipped otherwise, as `tests/test_v4_dummy_flash_width.py` gates its slow
    test): builds the real directory with ``--mtp-accept 0.8`` (the fit runs one
    2,048-token CPU prefill, about 40 s) and runs it through
    `V4ForCausalLM.forward` as `scripts/dummy_v4_probe.py` does. In fp32 the MTP
    loop emits the plain greedy tokens, 70 % to 90 % of 280 drafts are accepted,
    both paths run, no EOS, and one changed prompt token changes the text.

Not here (GPU only, `benchmarks/v4_dummy_flow.py`): the same dummy through the
`LLM` API and the server in bf16, where the flow checks the acceptance against
the built rate.

    PYTHONPATH=python python tests/test_v4_dummy_mtp_accept.py
    TND_DUMMY_MTP_BUILD=1 PYTHONPATH=python python tests/test_v4_dummy_mtp_accept.py
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
for _d in ("python", "scripts", "benchmarks", "tests"):
    sys.path.insert(0, os.path.join(_REPO, _d))

import torch  # noqa: E402

torch.set_grad_enabled(False)

import dummy_v4_mtp as R  # noqa: E402
import make_dummy_v4 as D  # noqa: E402

DIM, VOCAB, GAIN = 128, 512, 6.0
ACCEPT = 0.8
TOKENS = 256                        # generated per prompt in `BuiltDummyTest`


def stand_in(seed: int = 0) -> dict:
    """The tensors `R.predicts` reads and writes, at hidden `DIM`: random values, the
    norm weights 1, as `make_dummy_v4._values` draws them."""
    g = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, generator=g)
    vals = {"embed.weight": rand(VOCAB, DIM), "lm_head.weight": rand(VOCAB, DIM) * 0.3,
            "hc_head_fn": rand(4, 4 * DIM), "hc_head_base": rand(4), "hc_head_scale": rand(1),
            "mtp.hc_head_fn": rand(4, 4 * DIM), "mtp.hc_head_base": rand(4),
            "mtp.hc_head_scale": rand(1), "mtp.e_proj.weight": rand(DIM, DIM),
            "mtp.h_proj.weight": rand(DIM, DIM), "mtp.attn.wo_b.weight": rand(DIM, 8),
            "mtp.attn.kv_norm_weight": torch.ones(DIM),
            "mtp.ffn.shared_experts.w2.weight": rand(DIM, 8)}
    for i in range(2):
        vals[f"blocks.{i}.attn.kv_norm_weight"] = torch.ones(DIM)
        vals[f"blocks.{i}.attn.wo_b.weight"] = rand(DIM, 8)
        vals[f"blocks.{i}.ffn.shared_experts.w2.weight"] = rand(DIM, 8)
    return vals


class ValuesTest(unittest.TestCase):
    """What `R.predicts` writes, read from the tensors."""

    @classmethod
    def setUpClass(cls):
        cls.before = stand_in()
        cls.vals = {k: v.clone() for k, v in cls.before.items()}
        R.predicts(cls.vals, GAIN)
        live = list(R.LIVE)
        emb = cls.vals["embed.weight"].double()[live]
        cls.zhat = emb / emb.norm(dim=1, keepdim=True)          # [57, D]
        cls.head = cls.vals["lm_head.weight"].double()

    def test_the_successors_are_one_cycle_over_the_alphabet(self):
        succ, seen, t = R.successors(), [], R.LIVE[0]
        for _ in R.LIVE:
            seen.append(t)
            t = succ[t]
        self.assertEqual(t, R.LIVE[0])
        self.assertEqual(sorted(seen), sorted(R.LIVE))
        self.assertEqual(57, len(set(R.LIVE)))
        self.assertEqual("ABC", "".join(chr(i - 2) for i in seen[:3]))

    def test_a_tokens_embedding_scores_its_successor_highest_by_the_gain(self):
        scores = self.zhat @ self.head.T * math.sqrt(DIM)       # [57, vocab]: rms-1 states
        succ = R.successors()
        want = torch.tensor([succ[t] for t in R.LIVE])
        self.assertTrue(torch.equal(scores.argmax(1), want))
        top = scores.gather(1, want[:, None])[:, 0]
        torch.testing.assert_close(top, torch.full_like(top, GAIN), atol=1e-4, rtol=0)

    def test_the_random_part_of_a_live_row_does_not_score_a_live_embedding(self):
        rand = (self.head - GAIN * R.matched(self.vals["embed.weight"]))[list(R.LIVE)]
        self.assertLess(float((rand @ self.zhat.T).abs().max()), 1e-6)
        torch.testing.assert_close(rand.norm(dim=1), torch.ones(57, dtype=torch.float64),
                                   atol=1e-5, rtol=0)

    def test_the_special_rows_are_zero_and_the_other_rows_are_small(self):
        self.assertEqual(0.0, float(self.head[list(R.SPECIALS)].abs().max()))
        dead = [i for i in range(VOCAB) if i not in R.LIVE and i not in R.SPECIALS]
        torch.testing.assert_close(
            self.head[dead].norm(dim=1),
            torch.full((len(dead),), R.GAINS["dead_row"], dtype=torch.float64), atol=1e-6, rtol=0)

    def test_the_main_layers_attention_is_sharpened_and_the_mtp_blocks_is_not(self):
        for i in range(2):
            self.assertTrue(torch.equal(self.vals[f"blocks.{i}.attn.kv_norm_weight"],
                                        torch.full((DIM,), 8.0)))
            torch.testing.assert_close(self.vals[f"blocks.{i}.attn.wo_b.weight"],
                                       self.before[f"blocks.{i}.attn.wo_b.weight"] / 8)
            key = f"blocks.{i}.ffn.shared_experts.w2.weight"
            self.assertTrue(torch.equal(self.vals[key], self.before[key]))
        self.assertTrue(torch.equal(self.vals["mtp.attn.kv_norm_weight"], torch.ones(DIM)))

    def test_the_mtp_block_reads_the_next_token(self):
        v, b = self.vals, self.before
        self.assertTrue(torch.equal(v["mtp.e_proj.weight"], torch.eye(DIM)))
        torch.testing.assert_close(v["mtp.h_proj.weight"], 0.1 * torch.eye(DIM))
        for key in ("mtp.attn.wo_b.weight", "mtp.ffn.shared_experts.w2.weight"):
            torch.testing.assert_close(v[key], b[key] * 0.1)
        for leaf in ("hc_head_fn", "hc_head_base", "hc_head_scale"):
            self.assertTrue(torch.equal(v[f"mtp.{leaf}"], v[leaf]))

    def test_no_merge_of_the_tokenizer_holds_an_alphabet_character(self):
        tok, _ = D.tokenizer_files(D.VOCAB)
        vocab = tok["model"]["vocab"]
        self.assertEqual(list(R.LIVE), [vocab[c] for c in R.ALPHABET])
        merged = set("".join(tok["model"]["merges"]))
        self.assertEqual(set(), merged & set(R.ALPHABET))


class FitTest(unittest.TestCase):
    """The fit's arithmetic, on hidden states made here: the token's unit embedding
    x ``cos`` plus noise, each of rms 1."""

    def _states(self, tokens, embed, cos: float):
        g = torch.Generator().manual_seed(3)
        zhat = embed[tokens].double()
        zhat = zhat / zhat.norm(dim=1, keepdim=True) * math.sqrt(DIM)
        noise = torch.randn(len(tokens), DIM, generator=g, dtype=torch.float64)
        return cos * zhat + math.sqrt(1 - cos * cos) * noise

    def _rate(self, accept: float):
        vals = stand_in()
        tokens = R.teacher_text(3000, accept, seed=0)
        states = self._states(tokens, vals["embed.weight"], cos=0.6)
        filt = R.matched(vals["embed.weight"])
        base = R.head(vals["lm_head.weight"], vals["embed.weight"], 0.0).double()
        return R.departure_rate(states, tokens, base, filt)

    def test_the_teacher_text_follows_the_successors_and_jumps_at_the_departure_rate(self):
        succ, text = R.successors(), R.teacher_text(4000, ACCEPT, seed=0)
        self.assertEqual(text, R.teacher_text(4000, ACCEPT, seed=0))
        self.assertNotEqual(text, R.teacher_text(4000, ACCEPT, seed=1))
        self.assertLessEqual(set(text), set(R.LIVE))
        jumps = sum(succ[a] != b for a, b in zip(text, text[1:])) / (len(text) - 1)
        # a jump lands on the successor 1 time in 57
        self.assertAlmostEqual((1 - ACCEPT) * 56 / 57, jumps, delta=0.02)

    def test_a_larger_gain_departs_less_often(self):
        rate = self._rate(ACCEPT)
        rates = [rate(g) for g in (0.0, 4.0, 8.0, 16.0, 32.0)]
        self.assertEqual(rates, sorted(rates, reverse=True))
        self.assertGreater(rates[0], 0.9)
        self.assertLess(rates[-1], 0.01)

    def test_the_fitted_gain_is_where_the_departure_rate_is_one_minus_accept(self):
        for accept in (0.6, 0.8, 0.9):
            rate = self._rate(accept)
            gain = R.solve_gain(rate, accept)
            self.assertLessEqual(rate(gain), 1 - accept)
            self.assertGreater(rate(gain - 0.05), 1 - accept - 0.01)
            self.assertGreater(rate(gain - 0.5), 1 - accept)

    def test_a_higher_acceptance_takes_a_larger_gain(self):
        gains = [R.solve_gain(self._rate(a), a) for a in (0.6, 0.8, 0.9)]
        self.assertEqual(gains, sorted(gains))
        self.assertLess(gains[0], gains[-1])

    def test_a_rate_no_gain_reaches_is_refused(self):
        with self.assertRaises(ValueError):
            R.solve_gain(lambda gain: 0.5, ACCEPT)


class OptionTest(unittest.TestCase):
    """The builder's option: where it applies, and that the default build is not
    touched by it."""

    def _args(self, **kw):
        base = dict(preset="tiny", layers=None, experts=None, tokenizer=None,
                    tokenizer_dir=None, head_gain=None, mtp_accept=None)
        return argparse.Namespace(**dict(base, **kw))

    def test_the_default_preset_asks_for_no_gain(self):
        self.assertIsNone(D.TINY.mtp_accept)
        self.assertIsNone(R.start_gain("tiny", None))
        self.assertIsNone(R.start_gain("flash-width", None))
        self.assertEqual({"mode": "follows", "head_gain": 4.0,
                          "live_tokens": list(D.LIVE_TOKENS)}, D._mtp_meta(D.TINY, 4.0))

    def test_no_gain_is_the_copy_construction(self):
        self.assertIs(D.mtp_follows, R.follows)
        before = stand_in()
        vals = {k: v.clone() for k, v in before.items()}
        R.apply(vals, None)
        self.assertTrue(torch.equal(vals["mtp.h_proj.weight"], torch.eye(DIM)))
        for key in ("mtp.e_proj.weight", "mtp.attn.wo_b.weight",
                    "mtp.ffn.shared_experts.w2.weight"):
            self.assertTrue(R.damped(key), key)
            torch.testing.assert_close(vals[key], before[key] * 0.1)
        same = ("lm_head.weight", "embed.weight", "blocks.0.attn.kv_norm_weight",
                "blocks.0.attn.wo_b.weight")
        self.assertEqual([], [k for k in same if not torch.equal(vals[k], before[k])])

    def test_the_default_build_does_not_use_the_construction(self):
        boom = mock.Mock(side_effect=AssertionError("the default build came here"))
        with mock.patch.object(R, "predicts", boom), mock.patch.object(R, "fit_gain", boom), \
                tempfile.TemporaryDirectory() as d:
            meta = D.write(d)
        self.assertEqual("follows", meta["mtp"]["mode"])

    def test_the_option_starts_from_the_start_gain(self):
        preset = dataclasses.replace(D.TINY, mtp_accept=ACCEPT)
        self.assertEqual(R.START_GAIN, R.start_gain(preset.name, preset.mtp_accept))
        meta = D._mtp_meta(preset, 4.0, 7.5)
        self.assertEqual(("predicts", ACCEPT, 7.5, list(R.LIVE)),
                         (meta["mode"], meta["accept"], meta["succ_gain"], meta["live_tokens"]))
        self.assertEqual({"start_gain": R.START_GAIN, "tokens": R.FIT_TOKENS,
                          "skip": R.FIT_SKIP, "torch": torch.__version__}, meta["fit"])

    def test_a_fit_that_fails_leaves_no_description_of_another_build(self):
        """The first write is done when the fit runs. An earlier build's dummy_v4.json
        left beside those weights would describe them as that build."""
        with tempfile.TemporaryDirectory() as d:
            D.write(d)
            self.assertTrue(os.path.exists(os.path.join(d, "dummy_v4.json")))
            with mock.patch.object(R, "fit_gain", side_effect=ValueError("no gain")), \
                    self.assertRaises(ValueError):
                D.write(d, preset=dataclasses.replace(D.TINY, mtp_accept=ACCEPT))
            self.assertFalse(os.path.exists(os.path.join(d, "dummy_v4.json")))

    def test_a_rate_outside_the_fitted_range_is_refused(self):
        for accept in (0.3, 0.99):
            with self.assertRaises(ValueError):
                R.start_gain("tiny", accept)
            with self.assertRaises(argparse.ArgumentTypeError):
                R.rate(str(accept))
        with self.assertRaises(argparse.ArgumentTypeError):
            R.rate("often")
        self.assertEqual(ACCEPT, R.rate("0.8"))

    def test_the_option_is_refused_on_flash_width_and_with_head_gain(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "fw")
            with self.assertRaises(ValueError):
                D.write(out, preset=dataclasses.replace(D.flash_width(), mtp_accept=ACCEPT))
            self.assertFalse(os.path.exists(out), "refused before anything is written")
        self.assertIsNone(D._ignored_options(self._args(mtp_accept=ACCEPT)))
        for bad in (self._args(mtp_accept=ACCEPT, preset="flash-width"),
                    self._args(mtp_accept=ACCEPT, head_gain=4.0)):
            self.assertIn("--mtp-accept", D._ignored_options(bad))


def _sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@unittest.skipUnless(os.environ.get("TND_DUMMY_MTP_BUILD") == "1",
                     "builds and runs the dummy, about 3 minutes on the CPU: "
                     "set TND_DUMMY_MTP_BUILD=1")
class BuiltDummyTest(unittest.TestCase):
    """The real directory, built for 80 %, run on the CPU in fp32."""

    @classmethod
    def setUpClass(cls):
        import dummy_v4_probe as P
        cls.P = P
        cls._dir = tempfile.TemporaryDirectory()
        cls.preset = dataclasses.replace(D.TINY, mtp_accept=ACCEPT)
        cls.meta = D.write(cls._dir.name, preset=cls.preset)
        cls.route = P.Route(cls._dir.name, torch.float32, "cpu", 0.0)
        cls.prompts = [P.unit_prompt(40, seed=s) for s in (1, 2)]
        cls.measured = P.measure(cls.route, cls.prompts, TOKENS)

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def test_the_directory_names_the_construction_and_its_fitted_gain(self):
        mtp = self.meta["mtp"]
        self.assertEqual(("predicts", ACCEPT), (mtp["mode"], mtp["accept"]))
        self.assertTrue(2.0 < mtp["succ_gain"] < 32.0, mtp["succ_gain"])
        self.assertEqual("tiny", self.meta["preset"])
        self.assertEqual(D.KNOBS, self.meta["knobs"])

    def test_two_builds_are_the_same_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            again = D.write(d, preset=self.preset)
            self.assertEqual(self.meta["mtp"], again["mtp"])
            for f in ("model.safetensors", "model.safetensors.index.json", "config.json"):
                self.assertEqual(_sha(os.path.join(d, f)), _sha(os.path.join(self._dir.name, f)), f)

    def test_the_config_tokenizer_and_index_are_the_default_builds(self):
        with tempfile.TemporaryDirectory() as d:
            D.write(d)
            for f in ("config.json", "tokenizer.json", "tokenizer_config.json",
                      "model.safetensors.index.json"):
                self.assertEqual(_sha(os.path.join(d, f)), _sha(os.path.join(self._dir.name, f)), f)

    def test_the_load_fills_every_parameter(self):
        _, rep, _ = D.load(self._dir.name, mtp=True)
        self.assertEqual(([], [], []), (rep["unfilled"], rep["errors"], rep["no_target"]))

    def test_mtp_emits_the_plain_tokens(self):
        self.assertEqual([True, True], [r["mtp_equals_plain"] for r in self.measured["rows"]])

    def test_the_acceptance_is_near_the_built_rate_and_both_paths_run(self):
        rows = self.measured["rows"]
        steps, accepted = sum(r["steps"] for r in rows), sum(r["accepted"] for r in rows)
        # about 285 verify rows: one standard deviation of the count is 2.4 points
        self.assertTrue(0.70 <= accepted / steps <= 0.90, f"{accepted} of {steps}")
        for r in rows:
            self.assertTrue(0 < r["accepted"] < r["steps"], f"{r['accepted']} of {r['steps']}")

    def test_the_text_is_live_tokens_without_eos(self):
        for r in self.measured["rows"]:
            self.assertLessEqual(set(r["plain"]), set(R.LIVE))
            self.assertEqual(TOKENS, len(r["plain"]))

    def test_one_changed_prompt_token_changes_the_text(self):
        prompt = list(self.prompts[0])
        prompt[5] = prompt[5] + 1 if prompt[5] < 257 else 2
        toks, _ = self.route.load(mtp=False).plain(prompt, TOKENS)
        self.assertNotEqual(self.measured["rows"][0]["plain"], toks)


if __name__ == "__main__":
    unittest.main(verbosity=2)
