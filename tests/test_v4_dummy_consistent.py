"""The ``consistent`` dummy V4 (`make_dummy_v4.py --preset consistent`,
`scripts/dummy_v4_program.py`), on the CPU.

The preset writes a program into the weights: the next token is an exact function of the
context (`dummy_v4_program.Machine` computes it in plain Python), and the MTP block drafts
it right on a set share of positions. So the model's tokens can be checked token for token
against the machine, and the acceptance count is known in advance.

FOUR KINDS OF TEST, cheapest first:

  * `MachineTest`: no model. The machine's acceptance on random prompts sits in
    `ACCEPT_BAND`, its texts depend on the prompt, it emits EOS at a nonzero rate that
    ``eos_cells`` sets, its tables are a function of the seed, and `reference` stops at EOS.
  * `BuilderTest`: no model. The checked-in RoPE patterns are exactly the set the narrow and
    full configs read, and a missing one is an error, not a redesign; the context cap; the
    narrow width is one definition; the CLI's refusals (``--width`` included); the live
    tokens " a" .. " p" are read from the tokenizer, and a tokenizer that splits one of them,
    or a live set whose replies do not re-encode to themselves, is refused.
  * `NarrowBuildTest`: builds the preset at the narrow width from the command line
    (``--width narrow``, `make_dummy_v4.CONSISTENT_WIDTHS`: hidden 512, vocabulary 1,024,
    8 experts; about 5 s) and runs it through `V4ForCausalLM.forward`. Pins the build's
    sha256 and that the definition built in code gives the same bytes; every row of a
    300-token prefill (past the first complete 128-token block, so the ratio-128 compressor
    is read) is the machine's token with a top-two gap of at least `MIN_GAP`; a zeroed
    ratio-128 compressor changes rows at that length; the MTP loop past 128 tokens emits the
    plain tokens and accepts exactly as many drafts as the machine predicts; the build records
    its width, and a dummy_v4.json written before ``--width`` still loads, with a note; a
    reply decoded and appended to the prompt text re-encodes to exactly the generated ids;
    the reference refuses a request past the 32,768 cap.
  * `NarrowCap262144BuildTest`: the narrow build with ``--max-ctx 262144`` (about 20 s): its
    pinned bytes, the cap recorded and read back, its smallest stored tap margin (computed over
    offsets to +-262,144), the same prefill and MTP checks, and the reference's pinned ids on a
    40,000-token prompt with its refusal past the cap (the model does not run past 32,767 here).
  * `FullBuildTest`, ONLY WITH ``TND_DUMMY_CONSISTENT_BUILD=1`` (4.04 GiB written per build,
    about 2 minutes each, at both caps): the real build's size, sha256 and smallest stored tap
    margin with the bytes tokenizer; with ``TND_DUMMY_TOKENIZER_DIR`` (V4-Flash's tokenizer.json and
    tokenizer_config.json) also the build a server runs.

    PYTHONPATH=python python tests/test_v4_dummy_consistent.py
    TND_DUMMY_CONSISTENT_BUILD=1 PYTHONPATH=python python tests/test_v4_dummy_consistent.py
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import io
import json
import os
import shutil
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

import dummy_v4_program as P  # noqa: E402
import make_dummy_v4 as D  # noqa: E402

NARROW_VOCAB = D.CONSISTENT_WIDTHS["narrow"][0]["vocab_size"]
ACCEPT_BAND = (0.75, 0.85)      # the machine's acceptance on random prompts (measured 0.78-0.81)
MIN_GAP = 12.0                  # the top-two logit gap (16 by construction, less the head noise)
PREFILL = 300                   # past 128 + 127: the newest-128-block register is filled
# sha256 over the safetensors shards (`_digest`), seed 0, measured 2026-11-23 in WSL (context cap
# 32,768; live tokens " a" .. " p") (torch 2.10.0+cpu). Another machine is not measured. FULL_SHA
# is the bytes tokenizer's build; FULL_REAL_SHA V4-Flash's tokenizer's (other live ids, so other
# bytes).
NARROW_SHA = "b4330030ddd5fedae7a9e5467472c2779b70c064c41318d54804319b85207df2"
FULL_SHA = "f003eb77d6d6391b36eadccd276d81cc74f77fd316c3105b3eb2389c13a7a644"
FULL_REAL_SHA = "55c4956f039c68c1a0a62ee040c0bfee3adaae0037eb79cf1c1d2ad27208052b"
# The same three builds with ``--max-ctx 262144`` (measured 2026-11-24 in WSL, torch 2.10.0+cpu;
# each built twice from the command line with equal digests): only the two length-dependent RoPE
# patterns differ, so only layers 2 to 4's attention tensors that carry them differ (wq_b, the sink
# and the compressor's wkv, wgate and ape: 15 of 504 tensors at the narrow width).
NARROW_CTX262144_SHA = "6433dd399b1c998fe754aa9024623c9d7f0ed50539f4d4075ec949459d328b14"
FULL_CTX262144_SHA = "9c5e6bf17f74683c8ef5701b41acb4802b84a6c7c624a652326cd8d4b51c3bc8"
FULL_REAL_CTX262144_SHA = "eb68b0be9b96a7fa1c51a10faf55f1f423b81eea7a38ab1f213e8f96f007d8d4"
# The smallest stored tap margin in logits per cap (`summarize_margins`, `mtp.tap_margins_logits`
# in dummy_v4.json; plan §11.2): 12.5 at 32,768 (blocks.4.E.win) and 12.7 at 262,144
# (blocks.4.E.nth), read 2026-11-24 from the WSL builds consistent_sp, consistent_bytes_sp and
# consistent_narrow_sp and their _ctx262144 twins; both widths give the same value. The 262,144
# margins cover every offset to +-262,144, so they are the one check past position 32,767 that
# runs in seconds.
MIN_STORED_MARGIN = {32768: 12.5, 262144: 12.7}
machine_accepts = P.machine_accepts


def _min_stored_margin(meta: dict) -> float:
    return min(s for _, s in meta["mtp"]["tap_margins_logits"].values())


def _random_prompts(n: int, lens: list, vocab: int, seed: int = 5) -> list:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(2, vocab, (lens[i % len(lens)],), generator=g).tolist() for i in range(n)]


def _digest(out: str) -> str:
    h = hashlib.sha256()
    for name in sorted(f for f in os.listdir(out) if f.endswith(".safetensors")):
        with open(os.path.join(out, name), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
    return h.hexdigest()


def _split_space_a_tokenizer() -> dict:
    """The narrow bytes tokenizer.json with the merge that makes " a" one token removed."""
    tok, _ = D.bytes_tokenizer(NARROW_VOCAB)
    sp = D._bytes_to_unicode()[ord(" ")]
    tok["model"]["merges"] = [m for m in tok["model"]["merges"] if m != f"{sp} a"]
    return tok


def _cli_build(out: str) -> None:
    """`make_dummy_v4.py --out OUT --preset consistent --width narrow`, as typed."""
    with contextlib.redirect_stdout(io.StringIO()):
        D.main(["--out", out, "--preset", "consistent", "--width", "narrow"])


class MachineTest(unittest.TestCase):
    """The program as plain Python: no model."""

    def setUp(self):
        self.tb = P.Tables(1024, 0)

    def test_acceptance_on_random_prompts_is_in_the_band(self):
        acc = steps = 0
        for prompt in _random_prompts(16, [40, 120, 300, 600], 1024):
            _, m = P.generate(self.tb, prompt, 300)
            a, s = machine_accepts(m, len(prompt), 300)
            acc, steps = acc + a, steps + s
        self.assertGreaterEqual(acc / steps, ACCEPT_BAND[0], (acc, steps))
        self.assertLessEqual(acc / steps, ACCEPT_BAND[1], (acc, steps))

    def test_the_text_depends_on_the_prompt(self):
        prompts = _random_prompts(16, [40, 300], 1024)
        texts = {tuple(P.generate(self.tb, p, 50)[0]) for p in prompts}
        self.assertEqual(len(texts), 16)
        # one changed token one back, and a changed 128-token stretch 256 back
        p = prompts[1]
        self.assertNotEqual(P.generate(self.tb, p, 50)[0],
                            P.generate(self.tb, p[:-2] + [p[-2] + 1] + p[-1:], 50)[0])
        changed = sum(
            P.generate(self.tb, q, 64)[0]
            != P.generate(self.tb, q[:-256] + [(t + 7) % 1000 + 2 for t in q[-256:-128]]
                          + q[-128:], 64)[0]
            for q in _random_prompts(8, [600], 1024, seed=9))
        self.assertGreaterEqual(changed, 6)

    def test_eos_is_emitted_at_a_rate_eos_cells_sets(self):
        def eos_rate(cells):
            tb = P.Tables(1024, 0, eos_cells=cells)
            outs = [P.generate(tb, p, 400)[0] for p in _random_prompts(8, [100], 1024)]
            return sum(t == tb.eos_id for o in outs for t in o) / (400 * len(outs))
        self.assertEqual(eos_rate(0), 0.0)
        self.assertGreater(eos_rate(2), 0.0)
        self.assertGreater(eos_rate(8), eos_rate(2))

    def test_eos_cells_outside_the_hard_cells_are_refused(self):
        hard = P.Tables.hard_cells()
        self.assertEqual(hard, 54)
        P.Tables(1024, 0, eos_cells=hard)
        for bad in (-1, -50, hard + 1, 100):
            with self.assertRaises(ValueError, msg=bad):
                P.Tables(1024, 0, eos_cells=bad)

    def test_the_tables_are_a_function_of_the_seed(self):
        a, b, c = P.Tables(1024, 0), P.Tables(1024, 0), P.Tables(1024, 1)
        self.assertEqual(a.T, b.T)
        self.assertEqual(a.addr, b.addr)
        self.assertNotEqual(a.T, c.T)

    def test_the_block_addresses_are_the_documented_ones(self):
        c = [n for _, n in self.tb.addr["C"]]
        e = [n for kd, n in self.tb.addr["E"] if kd == "comp"]
        self.assertEqual(c, [0, 1, 2, 4, 7, 12, 20, 33] + list(range(77, 372, 42)))
        self.assertEqual(e, [0, 1, 3, 8, 21, 55] + list(range(87, 248, 32)))


class BuilderTest(unittest.TestCase):
    """The builder's inputs and refusals: no model runs."""

    def test_the_checked_in_patterns_are_exactly_the_ones_read(self):
        """Every RoPE pattern the narrow and the full preset need at every supported context
        cap is checked in, under its readable name, and no other file is
        (`dummy_v4_program.kernel_configs`): four that do not depend on the cap, and an
        ``nth`` and a ``recent`` pattern per cap."""
        read = set()
        for cfg in P.kernel_configs():
            with mock.patch.object(torch.optim, "LBFGS", side_effect=AssertionError("designed")):
                prog = P.Program(cfg, 0)
                for cx in prog.ctx + [prog.mtp]:
                    prog.attn(cx)
            read |= prog.kernels_read
        files = {f[:-len(".json")] for f in os.listdir(P.KERNEL_DIR) if f.endswith(".json")}
        self.assertEqual(files, read)
        self.assertEqual(P.supported_caps(), [32768, 262144])
        self.assertEqual(len(files), 4 + 2 * len(P.supported_caps()))

    def test_an_unsupported_context_cap_is_refused(self):
        """``--max-ctx`` takes only a cap whose patterns are checked in; the refusal names
        `--regenerate-kernels`. The default stays 32,768."""
        self.assertEqual(D.consistent(width="narrow").config["max_position_embeddings"], 32768)
        for cap in (16384, 65536, 262143, 1 << 20):
            with self.assertRaisesRegex(ValueError, "--regenerate-kernels"):
                D.consistent(width="narrow", max_ctx=cap)
        for argv in (["--max-ctx", "65536"], ["--max-ctx", "x"],
                     ["--preset", "tiny", "--max-ctx", "262144"],
                     ["--preset", "flash-width", "--max-ctx", "262144"]):
            with self.assertRaises(SystemExit, msg=argv), mock.patch("sys.stderr"):
                D.main(["--out", "unused"] + argv)

    def test_a_missing_pattern_is_an_error_not_a_redesign(self):
        cfg = D.consistent(width="narrow").config
        with tempfile.TemporaryDirectory() as empty:
            prog = P.Program(cfg, 0, cache_dir=empty)
            with mock.patch.object(torch.optim, "LBFGS", side_effect=AssertionError("designed")):
                with self.assertRaisesRegex(FileNotFoundError, "r0-win-rope64"):
                    prog.attn(prog.ctx[0])
            self.assertEqual(os.listdir(empty), [])

    def test_the_context_cap_is_the_design_range(self):
        """The program reads its length-dependent patterns for the cap in the config."""
        cfg = D.consistent(tokenizer="bytes").config
        self.assertEqual(cfg["max_position_embeddings"], P.MAX_CTX)
        self.assertLessEqual(D.consistent(tokenizer="bytes").knobs["max_model_len"], P.MAX_CTX)
        with self.assertRaisesRegex(ValueError, "max_position_embeddings"):
            P.Program(dict(cfg, max_position_embeddings=2 * P.MAX_CTX), 0)
        for cap in P.supported_caps():
            prog = P.Program(D.consistent(tokenizer="bytes", max_ctx=cap).config, 0)
            self.assertEqual(prog.max_ctx, cap)
            for ratio, kind in ((4, "nth"), (128, "recent")):
                self.assertTrue(prog.kernel_problem(ratio, kind)["name"].endswith(f"-ctx{cap}"))

    def test_config_values_the_construction_rests_on_are_checked(self):
        cfg = D.consistent(width="narrow").config
        for over in ({"scoring_func": "softmax"}, {"swiglu_limit": 0.0},
                     {"routed_scaling_factor": 0.0}, {"n_shared_experts": 2}):
            with self.assertRaises(ValueError, msg=over):
                P.Program(dict(cfg, **over), 0)

    def test_cli_refusals_are_usage_errors(self):
        for argv in (["--eos-cells", "-1"], ["--eos-cells", "55"], ["--eos-cells", "x"],
                     ["--experts", "7"], ["--layers", "7"], ["--width", "wide"],
                     ["--width", "narrow", "--tokenizer", "real"],
                     ["--width", "narrow", "--tokenizer-dir", "x"]):
            with self.assertRaises(SystemExit, msg=argv), mock.patch("sys.stderr"):
                D.main(["--out", "unused", "--preset", "consistent"] + argv)
        for argv in (["--preset", "tiny", "--eos-cells", "3"],          # not tiny's options
                     ["--preset", "tiny", "--width", "narrow"],
                     ["--preset", "flash-width", "--width", "narrow"]):
            with self.assertRaises(SystemExit, msg=argv), mock.patch("sys.stderr"):
                D.main(["--out", "unused"] + argv)

    def test_the_command_line_builds_consistent_when_no_preset_is_named(self):
        """`make_dummy_v4.py --out DIR` is the consistent build at its full width
        (`DEFAULT_PRESET`). The tiny-only options do not pick the tiny preset: they are
        refused until ``--preset tiny`` is given."""
        self.assertEqual(D.DEFAULT_PRESET, "consistent")
        meta = {"tensors": 0, "bytes": 0, "seconds": 0, "size": {}}

        def preset_of(argv):
            with mock.patch.object(D, "write", return_value=meta) as write, \
                    mock.patch.object(D, "format_size_table", return_value=""), \
                    mock.patch("sys.stdout"):
                D.main(["--out", "unused"] + argv)
            return write.call_args.args[3]

        preset = preset_of(["--tokenizer", "bytes"])
        self.assertEqual((preset.name, preset.width), ("consistent", "full"))
        self.assertEqual(preset.config["hidden_size"], D.FLASH_CONFIG["hidden_size"])
        for argv in (["--mtp-accept", "0.8"], ["--head-gain", "2"]):
            with self.assertRaises(SystemExit, msg=argv), mock.patch("sys.stderr"):
                D.main(["--out", "unused"] + argv)
        self.assertEqual(preset_of(["--preset", "tiny", "--mtp-accept", "0.8"]).name, "tiny")

    def test_the_live_tokens_are_space_letters_read_from_the_tokenizer(self):
        """The live ids are " a" .. " p" under the tokenizer (one token each, decoding to its
        text); the machine's default (`default_live`, read from the bytes tokenizer's vocab
        table without encoding) agrees with the encoder's ids; and the plain letters "a" .. "p"
        are refused by the re-encode check (a run of letters merges)."""
        from tokenizers import Tokenizer
        tok_json = json.dumps(D.bytes_tokenizer(NARROW_VOCAB)[0])
        tok = Tokenizer.from_str(tok_json)
        ids = D.live_tokens(tok_json)
        self.assertEqual([tok.decode([i]) for i in ids], [" " + c for c in "abcdefghijklmnop"])
        self.assertEqual(P.Tables(NARROW_VOCAB, 0).live, ids)       # two derivations agree
        letters = [tok.encode(c, add_special_tokens=False).ids[0] for c in "abcdefghijklmnop"]
        with self.assertRaisesRegex(ValueError, "does not re-encode"):
            D.check_reencode(tok, letters)
        with self.assertRaisesRegex(ValueError, "no single token"):
            P.default_live(270)                     # " l" .. " p" sit at 270 to 274

    def test_the_tables_refuse_bad_live_ids(self):
        live = P.default_live(NARROW_VOCAB)
        for bad, why in ((live[:-1] + [1], "EOS among them"), (live[:-1] + live[:1], "repeated"),
                         (live[:-1] + [NARROW_VOCAB], "outside the vocabulary")):
            with self.assertRaises(ValueError, msg=why):
                P.Tables(NARROW_VOCAB, 0, live=bad)

    def test_a_tokenizer_without_one_token_per_live_text_is_refused(self):
        """A tokenizer that splits " a" into two tokens: the build is refused, naming it,
        before the output path is created (`NarrowBuildTest` checks a refusal over a built
        directory)."""
        tok = _split_space_a_tokenizer()
        with self.assertRaisesRegex(ValueError, "live token ' a'"):
            D.live_tokens(json.dumps(tok))
        with tempfile.TemporaryDirectory() as tmp:
            fresh = os.path.join(tmp, "fresh")
            with mock.patch.object(D, "bytes_tokenizer", return_value=(tok, {})), \
                    self.assertRaisesRegex(ValueError, "live token ' a'"):
                D.write(fresh, 0, preset=D.consistent(width="narrow"))
            self.assertFalse(os.path.exists(fresh))

    def test_a_preset_naming_other_live_ids_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "x")
            pre = dataclasses.replace(D.consistent(width="narrow"), live=tuple(range(67, 83)))
            with self.assertRaisesRegex(ValueError, "differ from the ids"):
                D.write(out, 0, preset=pre)
            self.assertFalse(os.path.exists(out))

    def test_the_narrow_width_is_one_definition(self):
        """The CLI, the pattern configs and these tests read `CONSISTENT_WIDTHS`; the narrow
        build keeps every width the program reads that is not in it at V4-Flash's."""
        over, experts, tok = D.CONSISTENT_WIDTHS["narrow"]
        pre = D.consistent(width="narrow")
        self.assertEqual((pre.width, pre.tokenizer, pre.config["n_routed_experts"]),
                         ("narrow", tok, experts))
        self.assertEqual({k: pre.config[k] for k in over}, over)
        self.assertIn(pre.config, P.kernel_configs())
        for k in ("head_dim", "qk_rope_head_dim", "index_head_dim", "index_topk",
                  "sliding_window", "num_experts_per_tok", "num_hash_layers", "hc_mult"):
            self.assertEqual(pre.config[k], D.FLASH_CONFIG[k], k)


class _NarrowRuns:
    """A narrow build in ``cls.out`` (``cls.tb`` its tables) run on the CPU in fp32."""

    def _request(self, mtp: bool, out: str | None = None):
        import dummy_v4_probe as PR
        D.clear_engine_caches()
        m, rep, _ = D.load(out or self.out, mtp=mtp)
        self.assertEqual((rep["unfilled"], rep["errors"], rep["no_target"]), ([], [], []))
        if mtp:
            m.set_spec_slot_space(D.KNOBS["max_num_seqs"])
        return PR.Request(m, D.route_env("cpu"), PR.Noise(0.0))

    def _rows(self, out=None):
        import dummy_v4_probe as PR
        prompt = PR.unit_prompt(PREFILL, seed=3)
        mach = P.Machine(self.tb)
        want = [mach.push(t) for t in prompt]
        return self._request(False, out).forward(prompt, 0), want

    def _check_rows(self):
        logits, want = self._rows()
        top = logits.topk(2, dim=-1).values
        self.assertEqual(logits.argmax(-1).tolist(), want)
        self.assertGreaterEqual(float((top[:, 0] - top[:, 1]).min()), MIN_GAP)

    def _check_mtp(self):
        import dummy_v4_probe as PR
        prompt, n = PR.unit_prompt(120, seed=1), 24          # positions up to 143: past 128
        want, m = P.generate(self.tb, prompt, n)
        plain, _ = self._request(False).plain(prompt, n)
        rec = self._request(True).mtp(prompt, n)
        self.assertEqual(plain, want)
        self.assertEqual(rec["tokens"], plain)
        self.assertEqual((rec["accepted"], rec["steps"]), machine_accepts(m, len(prompt), n))


class NarrowBuildTest(_NarrowRuns, unittest.TestCase):
    """The preset at the narrow width (``--width narrow``), built once from the command line
    and run on the CPU in fp32."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = os.path.join(cls.tmp.name, "a")
        cls.preset = D.consistent(width="narrow")
        _cli_build(cls.out)
        cls.tb = P.tables_of(cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_bytes_are_pinned_and_repeat(self):
        """The command-line build has the pinned bytes, and the definition built in code
        (`consistent(width="narrow")`, what the CLI resolves to) gives the same."""
        digest = _digest(self.out)
        other = os.path.join(self.tmp.name, "b")
        D.write(other, 0, preset=self.preset)
        self.assertEqual(_digest(other), digest)
        self.assertEqual(digest, NARROW_SHA)

    def test_the_build_records_its_tables_cap_and_width(self):
        with open(os.path.join(self.out, "config.json")) as f:
            self.assertEqual(json.load(f)["max_position_embeddings"], P.MAX_CTX)
        self.assertEqual((P.max_ctx_of(self.out), self.tb.max_ctx), (32768, 32768))
        self.assertEqual(self.tb.T, P.Tables(NARROW_VOCAB, 0).T)
        with open(os.path.join(self.out, "dummy_v4.json")) as f:
            meta = json.load(f)
        over, experts, _ = D.CONSISTENT_WIDTHS["narrow"]
        width = meta["width"]
        self.assertEqual(width["name"], "narrow")
        self.assertEqual({k: width["differs_from_v4_flash"][k]["build"] for k in over}, over)
        self.assertEqual(width["differs_from_v4_flash"]["n_routed_experts"]["build"], experts)
        self.assertEqual(D.width_of(self.out), "narrow")

    def test_a_reply_re_encodes_to_the_generated_ids(self):
        """The machine's live ids (dummy_v4.json) are the ids the build's own tokenizer.json
        gives " a" .. " p", and the machine's replies, decoded and appended to the prompt text
        as a chat client does (leading space kept, next text starting with "\\n"), re-encode to
        the prompt's ids followed by exactly the generated ids: for replies of 1, 64 and 300
        tokens, after "assistant:\\n" and after "x.", then a second turn."""
        from tokenizers import Tokenizer
        path = os.path.join(self.out, "tokenizer.json")
        tok = Tokenizer.from_file(path)
        with open(path, "rb") as f:
            self.assertEqual(self.tb.live, D.live_tokens(f.read()))

        def enc(text):
            return tok.encode(text, add_special_tokens=False).ids
        for n in (1, 64, 300):
            for head in ("user: hello there\nassistant:\n", "user: x."):
                ids = enc(head)
                reply = P.reference(self.out, ids, n)
                reply = reply[:-1] if reply[-1] == self.tb.eos_id else reply
                text = head + tok.decode(reply)
                self.assertEqual(enc(text), ids + reply, (n, head))
                turn = text + "\nuser: and then?\nassistant:\n"
                again = P.reference(self.out, enc(turn), n)
                again = again[:-1] if again[-1] == self.tb.eos_id else again
                self.assertEqual(enc(turn + tok.decode(again)), enc(turn) + again, (n, head))
                self.assertEqual(enc(turn)[:len(ids) + len(reply)], ids + reply, (n, head))

    def test_a_refused_build_leaves_an_earlier_build_as_it_was(self):
        """A refused live set over a copy of this build: its dummy_v4.json and shards stay."""
        copy = os.path.join(self.tmp.name, "refused_over")
        shutil.copytree(self.out, copy)
        with open(os.path.join(copy, "dummy_v4.json"), "rb") as f:
            before = f.read()
        with mock.patch.object(D, "bytes_tokenizer",
                               return_value=(_split_space_a_tokenizer(), {})), \
                self.assertRaisesRegex(ValueError, "live token ' a'"):
            D.write(copy, 0, preset=self.preset)
        with open(os.path.join(copy, "dummy_v4.json"), "rb") as f:
            self.assertEqual(f.read(), before)
        self.assertEqual(_digest(copy), _digest(self.out))

    def test_a_description_from_before_the_width_option_still_loads(self):
        """A dummy_v4.json without ``width`` (written before ``--width``): the reference
        machine loads as before, and the width is read from the config with a note."""
        old = os.path.join(self.tmp.name, "old")
        os.makedirs(old)
        shutil.copy(os.path.join(self.out, "config.json"), old)
        with open(os.path.join(self.out, "dummy_v4.json")) as f:
            meta = json.load(f)
        del meta["width"]
        with open(os.path.join(old, "dummy_v4.json"), "w") as f:
            json.dump(meta, f)
        self.assertEqual(P.tables_of(old).T, self.tb.T)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(D.width_of(old), "narrow")
        self.assertIn("no width entry", err.getvalue())

    def test_every_prefill_row_is_the_machines_token_with_a_wide_gap(self):
        self._check_rows()

    def test_a_zeroed_ratio_128_compressor_changes_rows(self):
        """Layer 3 (ratio 128) reads the newest complete 128-block; at `PREFILL` tokens a
        zeroed compressor `wkv` there must change tokens (0 rows change below 128 + 127)."""
        orig = P.ProgramValues.value

        def broken(self_, path, shape):
            t = orig(self_, path, shape)
            return torch.zeros_like(t) if path == "blocks.3.attn.compressor.wkv.weight" else t
        out = os.path.join(self.tmp.name, "zeroed128")
        with mock.patch.object(P.ProgramValues, "value", broken):
            D.write(out, 0, preset=self.preset)
        logits, want = self._rows(out)
        self.assertGreater(sum(a != b for a, b in zip(logits.argmax(-1).tolist(), want)), 0)

    def test_mtp_emits_the_plain_text_and_the_predicted_accept_count(self):
        self._check_mtp()

    def test_reference_refuses_a_request_past_the_cap(self):
        prompt = _random_prompts(1, [32768 - 16], NARROW_VOCAB)[0]
        self.assertIn(len(P.reference(self.out, prompt, 16)), range(1, 17))     # may stop at EOS
        with self.assertRaisesRegex(ValueError, "past the context cap 32768"):
            P.reference(self.out, prompt, 17)

    def test_reference_stops_at_eos(self):
        tb = P.Tables(NARROW_VOCAB, 0, eos_cells=P.Tables.hard_cells())
        with mock.patch.object(P, "tables_of", return_value=tb):
            for prompt in _random_prompts(8, [60], NARROW_VOCAB):
                ref = P.reference(self.out, prompt, 200)
                full, _ = P.generate(tb, prompt, 200)
                if tb.eos_id in full:
                    self.assertEqual(ref, full[:full.index(tb.eos_id) + 1])
                    self.assertIsNone(P.first_difference(self.out, prompt, ref, 200))
                    self.assertEqual(P.first_difference(self.out, prompt, full, 200), len(ref))
                    return
        self.fail("no prompt reached EOS with every hard cell an EOS cell")


class NarrowCap262144BuildTest(_NarrowRuns, unittest.TestCase):
    """The narrow build with ``--max-ctx 262144``: other bytes than the default (two of its
    RoPE patterns differ), the cap recorded and read back, and the same machine on the same
    prompts as `NarrowBuildTest`. No model row past position 32,767 runs here: the CPU
    model prefills about 9 tokens per second at this width."""

    CAP = 262144

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = os.path.join(cls.tmp.name, "a")
        with contextlib.redirect_stdout(io.StringIO()):
            D.main(["--out", cls.out, "--width", "narrow", "--max-ctx", str(cls.CAP)])
        cls.tb = P.tables_of(cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_bytes_are_pinned_and_repeat(self):
        other = os.path.join(self.tmp.name, "b")
        D.write(other, 0, preset=D.consistent(width="narrow", max_ctx=self.CAP))
        self.assertEqual(_digest(other), _digest(self.out))
        self.assertEqual(_digest(self.out), NARROW_CTX262144_SHA)

    def test_the_build_records_its_cap(self):
        with open(os.path.join(self.out, "dummy_v4.json")) as f:
            meta = json.load(f)
        self.assertEqual(meta["config"]["max_position_embeddings"], self.CAP)
        self.assertEqual(meta["mtp"]["max_ctx"], self.CAP)
        self.assertEqual(sum(n.endswith(f"-ctx{self.CAP}") for n in meta["mtp"]["kernel_files"]), 2)
        self.assertEqual((P.max_ctx_of(self.out), self.tb.max_ctx), (self.CAP, self.CAP))
        self.assertEqual(self.tb.T, P.Tables(NARROW_VOCAB, 0).T)    # the cap moves no table

    def test_the_stored_margins_hold_to_the_cap(self):
        """The taps' smallest stored margin, computed over offsets to +-262,144, is the
        recorded one (`MIN_STORED_MARGIN`)."""
        with open(os.path.join(self.out, "dummy_v4.json")) as f:
            self.assertGreaterEqual(_min_stored_margin(json.load(f)), MIN_STORED_MARGIN[self.CAP])

    def test_every_prefill_row_is_the_machines_token_with_a_wide_gap(self):
        self._check_rows()

    def test_mtp_emits_the_plain_text_and_the_predicted_accept_count(self):
        self._check_mtp()

    def test_the_reference_answers_past_32768_and_refuses_past_the_cap(self):
        """A 40,000-token prompt: the reference of this build answers it with the pinned ids,
        and refuses a request past 262,144. The ids are the machine's own (taken from a run of
        `reference` on WSL ~/dummy_v4/consistent_narrow_sp_ctx262144, 2026-11-24, equal to
        `generate` on `Tables(1024, 0)`); the pin catches a change to the machine or to
        `reference`, not a model error: no model row past 32,767 runs here."""
        prompt = _random_prompts(1, [40000], NARROW_VOCAB)[0]
        self.assertEqual(P.reference(self.out, prompt, 16),
                         [269, 267, 270, 270, 271, 264, 269, 273, 271, 269, 262, 267, 262, 264,
                          264, 266])
        with self.assertRaisesRegex(ValueError, "past the context cap 262144"):
            P.reference(self.out, prompt, self.CAP - len(prompt) + 1)


@unittest.skipUnless(os.environ.get("TND_DUMMY_CONSISTENT_BUILD") == "1",
                     "writes 4.04 GiB: set TND_DUMMY_CONSISTENT_BUILD=1")
class FullBuildTest(unittest.TestCase):

    def test_the_full_build_has_its_size_and_bytes(self):
        for cap, sha in ((32768, FULL_SHA), (262144, FULL_CTX262144_SHA)):
            preset = D.consistent(tokenizer="bytes", max_ctx=cap)
            with tempfile.TemporaryDirectory() as tmp:
                meta = D.write(tmp, 0, preset=preset)
                self.assertEqual(meta["bytes"], sum(D.size_table(preset).values()))
                self.assertEqual(meta["bytes"], 4_335_327_992)
                self.assertEqual(_digest(tmp), sha, cap)
                self.assertGreaterEqual(_min_stored_margin(meta), MIN_STORED_MARGIN[cap], cap)

    @unittest.skipUnless(os.environ.get("TND_DUMMY_TOKENIZER_DIR"),
                         "needs V4-Flash's tokenizer files: set TND_DUMMY_TOKENIZER_DIR")
    def test_the_full_build_with_v4_flashs_tokenizer_has_its_bytes(self):
        """`make_dummy_v4.py --out DIR --tokenizer-dir DIR [--max-ctx 262144]`, the dummy V4 a
        server runs: its live ids are V4-Flash's " a" .. " p", so its bytes differ from the
        bytes build's."""
        for cap, sha in ((32768, FULL_REAL_SHA), (262144, FULL_REAL_CTX262144_SHA)):
            preset = dataclasses.replace(D.consistent(max_ctx=cap),
                                         tokenizer_dir=os.environ["TND_DUMMY_TOKENIZER_DIR"])
            with tempfile.TemporaryDirectory() as tmp:
                meta = D.write(tmp, 0, preset=preset)
                self.assertEqual(meta["bytes"], 4_335_327_992)
                self.assertEqual(_digest(tmp), sha, cap)
                self.assertGreaterEqual(_min_stored_margin(meta), MIN_STORED_MARGIN[cap], cap)


if __name__ == "__main__":
    unittest.main(verbosity=2)
