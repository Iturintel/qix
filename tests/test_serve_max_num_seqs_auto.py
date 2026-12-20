"""--max-num-seqs auto derivation + explicit-value guardrail.

Pins the arithmetic measured on A100-40 / Qwen2.5-7B 2026-08-02:
a 295,408-token pool at ~1,225 tokens/seq sustains ~241 rows; 320 regressed.

CPU only, and deliberately so: every GPU here is a mocked device profile, and
the one Hopper cell below (H100 80 GB, cc 9.0, 3,350 GB/s) is the card this
file's contract is for. Nothing runs a kernel. `transformers` is NOT imported:
the model config comes through TND's own seam, `serve._v41_hf_config`, which
`_apply_auto_config` reads before it would fall back to `AutoConfig`. That is
what lets this file sit in `tests/CORE_TESTS.txt`, where the GPU-free job
installs pytest, numpy and cpu torch and nothing else, and where a skip fails
the job.
"""
import os
import types
import unittest
from unittest import mock

from tnd.serve import (
    _AUTO_MAX_NUM_SEQS_PROVISIONAL,
    _boot_expected_seq_len,
    _resolve_max_num_seqs,
    _sustainable_max_num_seqs,
)


def _no_chunk_env():
    """Run with TND_MAX_PREFILL_TOKENS guaranteed unset, and restore after.

    `_apply_auto_config` publishes the derived budget straight into os.environ
    and also defers to a pre-set one. Without this, the first test to derive a
    budget leaves the variable set for the rest of the process and every later
    test silently takes the defer path instead of the branch it means to cover.
    """
    env = {k: v for k, v in os.environ.items()
           if k != "TND_MAX_PREFILL_TOKENS"}
    return mock.patch.dict(os.environ, env, clear=True)


def _args(max_num_seqs, expected_seq_len):
    return types.SimpleNamespace(
        max_num_seqs=max_num_seqs, expected_seq_len=expected_seq_len,
    )


class SustainableRows(unittest.TestCase):
    def test_measured_a100_cell(self):
        # The real pool line the server logged: 18463 blocks x 16 tokens.
        self.assertEqual(_sustainable_max_num_seqs(295_408, 1_225), 241)

    def test_zero_inputs_are_unknown_not_one(self):
        self.assertEqual(_sustainable_max_num_seqs(0, 1_225), 0)
        self.assertEqual(_sustainable_max_num_seqs(295_408, 0), 0)

    def test_never_returns_zero_rows_for_a_real_pool(self):
        # A pool smaller than one sequence still has to admit one row.
        self.assertEqual(_sustainable_max_num_seqs(100, 1_225), 1)


class BootExpectedSeqLen(unittest.TestCase):
    """`_boot_expected_seq_len`: the tokens per row the pool is divided by when the operator
    gave none. The row cap it gives equals the cap 1,225-token rows gave: the ceiling where
    the pool feeds the ceiling's rows, the pool's rows at 1,225 where it does not. Only the
    length the start log names changes, and the log names the rule, with UNMEASURED where no
    run backs the length."""

    def test_the_value_and_its_rule_for_each_node_and_model(self):
        cases = (
            # (name, flag, pool, rows ceiling, per-seq cap, tokens expected, word in the rule)
            ("operator wins", 4096, 199_705, 1024, 131_072, 4096, "operator"),
            # gpt-oss-120b, 1x H100: the pool does not feed 1,024 rows at more than 1,225.
            ("gpt-oss H100", 0, 199_705, 1024, 131_072, 1225, "UNMEASURED"),
            # DeepSeek-V4-Flash, 1x B300: 9,925,120 / 128 rows, declared window 1,048,576.
            ("V4-Flash B300", 0, 9_925_120, 128, 1_048_576, 77_540, "ceiling"),
            # a sequence cannot be longer than the cap, and a window below 1,225 is the cap
            ("share over the cap", 0, 9_925_120, 128, 65_536, 65_536, "per-sequence cap"),
            ("window under 1,225", 0, 295_408, 1024, 512, 512, "per-sequence cap"),
            ("no pool known", 0, 0, 1024, 131_072, 1225, "UNMEASURED"),
        )
        for name, flag, pool, ceiling, cap, tokens, word in cases:
            with self.subTest(name):
                got, rule = _boot_expected_seq_len(_args(64, flag), pool, ceiling, cap)
                self.assertEqual(got, tokens)
                self.assertIn(word, rule)
        # The rows: the ceiling's rows wherever the pool feeds them, the pool's rows otherwise.
        v4, _ = _boot_expected_seq_len(_args(64, 0), 9_925_120, 128, 1_048_576)
        self.assertEqual(_sustainable_max_num_seqs(9_925_120, v4), 128)
        old = _sustainable_max_num_seqs(9_925_120, 1225)
        self.assertGreater(old, 128, "at 1,225 the pool fed far more than the 128-row ceiling")
        a100, _ = _boot_expected_seq_len(_args(64, 0), 295_408, 1024, 32_768)
        self.assertEqual(_sustainable_max_num_seqs(295_408, a100), 241, "the measured A100 cell")


class AutoDerivation(unittest.TestCase):
    def test_derives_from_pool_but_graph_buckets_bind_first(self):
        # KV pool sustains 241 rows, but the top capture bucket is 128, so the
        # derived cap is 128. Raising it past the bucket would move decode to
        # the eager path -- a deoptimization, not a win.
        a = _args(_AUTO_MAX_NUM_SEQS_PROVISIONAL, 1_225)
        self.assertEqual(_sustainable_max_num_seqs(295_408, 1_225), 241)
        self.assertEqual(
            _resolve_max_num_seqs(a, 295_408, auto=True),
            min(241, _AUTO_MAX_NUM_SEQS_PROVISIONAL),
        )

    def test_never_exceeds_captured_graph_buckets(self):
        # A huge pool must not push the cap past the top capture bucket, or
        # decode silently drops to the eager path (measured 12,283ms -> 423ms).
        a = _args(_AUTO_MAX_NUM_SEQS_PROVISIONAL, 16)
        self.assertEqual(
            _resolve_max_num_seqs(a, 10_000_000, auto=True),
            _AUTO_MAX_NUM_SEQS_PROVISIONAL,
        )

    def test_provisional_is_the_csr_row_limit_not_the_bucket_ladder(self):
        """The ceiling is the CSR single-block kernel's row limit, 1,024.

        It was `_max_graph_bucket()` (128) until 2026-08-11, when the FlashInfer
        workspace bug that 128 worked around was fixed and the KV pool became
        the real bound (`serve.py:_MAX_SUPPORTED_ROWS`). The two older
        assertions here still read 128 and had failed on `develop` ever since --
        three months in which this file was red and no pull request ran it,
        because it is not in `tests/CORE_TESTS.txt`.
        """
        from tnd import serve as S
        self.assertEqual(_AUTO_MAX_NUM_SEQS_PROVISIONAL, S._MAX_SUPPORTED_ROWS)
        self.assertEqual(_AUTO_MAX_NUM_SEQS_PROVISIONAL, 1_024)

    def test_the_ceiling_sits_above_the_top_captured_bucket(self):
        """The ceiling is off-ladder by construction, and that is the live gap.

        `cuda_graph.py` builds its ladder as {rungs <= cap} + {cap}, so a
        derived cap between 129 and 1,023 becomes a bucket of its own and every
        decode batch above the top rung pads up to it. The V4 branch of
        `_apply_auto_config` snaps through `_graph_bucket_at_most`; the generic
        branch does not. The cost of that padding on Hopper is UNMEASURED -- the
        A/B is a Hopper run of the generic row cap. This
        test pins the asymmetry so a third silent drift is impossible; it does
        not bless it.
        """
        from tnd import serve as S
        from tnd.cuda_graph import _DEFAULT_BUCKETS
        self.assertEqual(_DEFAULT_BUCKETS[-1], 128)
        self.assertGreater(_AUTO_MAX_NUM_SEQS_PROVISIONAL, _DEFAULT_BUCKETS[-1])
        self.assertEqual(S._graph_bucket_at_most(_AUTO_MAX_NUM_SEQS_PROVISIONAL),
                         _DEFAULT_BUCKETS[-1])


class ExplicitGuardrail(unittest.TestCase):
    def test_explicit_value_is_never_silently_changed(self):
        a = _args(320, 1_225)
        # 320 > 241 sustainable: warn, but honour the operator's number.
        self.assertEqual(_resolve_max_num_seqs(a, 295_408, auto=False), 320)

    def test_within_pool_is_unchanged(self):
        a = _args(128, 1_225)
        self.assertEqual(_resolve_max_num_seqs(a, 295_408, auto=False), 128)

    def test_no_expected_len_means_no_guardrail(self):
        a = _args(320, 0)
        self.assertEqual(_resolve_max_num_seqs(a, 295_408, auto=False), 320)


class AutoConfigRespectsExplicitFlag(unittest.TestCase):
    """`_apply_auto_config` must not overwrite an operator-supplied cap.

    Regression guard for two bugs found on H100 2026-08-04:

      A. `args.max_num_seqs = min(rows, 512)` ran unconditionally, so
         `--max-num-seqs N` was silently ignored whenever auto-config was on
         (the default) — contradicting the function's own docstring and
         `docs/serving/ARCHITECTURE.md`.
      B. The cap was a hardcoded 512, taken from a sweep row whose own note
         says it was measured with an unshipped graph-bucket overlay and is
         "Not a shippable number". On a stock ladder that sends decode batches
         of 129..511 up to the 512 bucket. Measured same-rig, same-run:
         n=128+cp512 12.86 req/s > n=128 unchunked 12.53 > n=512+cp1024 12.32.
    """

    def _prof_args(self, max_num_seqs):
        return types.SimpleNamespace(
            max_num_seqs=max_num_seqs,
            expected_seq_len=1_225,
            max_prefill_tokens=None,
            quantization="skip",   # non-None: skip the quant branch
            model="unused",
            model_revision=None,
            trust_remote_code=False,
            gpu_memory_utilization=0.85,
        )

    def test_explicit_cap_survives_auto_config(self):
        from tnd import serve as S

        a = self._prof_args(96)
        with _no_chunk_env(), mock.patch.object(S, "_device_profile", return_value={
            "name": "NVIDIA H100 80GB HBM3", "vram_gb": 80.0,
            "bandwidth_gbs": 3350.0, "sms": 132, "cc": "9.0",
        }), mock.patch.object(S, "_estimate_pool_tokens", return_value=900_000), \
             mock.patch.object(S, "_v41_hf_config",
                        return_value=types.SimpleNamespace(
                            num_hidden_layers=28, num_key_value_heads=4,
                            num_attention_heads=28, hidden_size=3584,
                            intermediate_size=18944, vocab_size=152064)):
            S._apply_auto_config(a, explicit_max_num_seqs=True)
        self.assertEqual(a.max_num_seqs, 96, "explicit --max-num-seqs was overwritten")

    def test_derived_cap_is_bound_by_the_pool_on_hopper(self):
        """On one 80 GB H100 the pool binds, and the result is off-ladder.

        900,000 tokens / 1,225 per row = 734 sustainable rows, under the 1,024
        ceiling, so the cap is 734 -- not a rung of the decode ladder, whose top
        is 128. This assertion read `assertLessEqual(cap, 128)` until today,
        which was the pre-2026-08-11 contract.
        """
        from tnd import serve as S

        a = self._prof_args(None)
        a.max_num_seqs = 64
        with _no_chunk_env(), mock.patch.object(S, "_device_profile", return_value={
            "name": "NVIDIA H100 80GB HBM3", "vram_gb": 80.0,
            "bandwidth_gbs": 3350.0, "sms": 132, "cc": "9.0",
        }), mock.patch.object(S, "_estimate_pool_tokens", return_value=900_000), \
             mock.patch.object(S, "_v41_hf_config",
                        return_value=types.SimpleNamespace(
                            num_hidden_layers=28, num_key_value_heads=4,
                            num_attention_heads=28, hidden_size=3584,
                            intermediate_size=18944, vocab_size=152064)):
            S._apply_auto_config(a, explicit_max_num_seqs=False)
        self.assertEqual(a.max_num_seqs, S._sustainable_max_num_seqs(900_000, 1_225))
        self.assertEqual(a.max_num_seqs, 734)
        self.assertLess(a.max_num_seqs, _AUTO_MAX_NUM_SEQS_PROVISIONAL,
                        "the pool is meant to bind here, not the ceiling")
        self.assertEqual(S._graph_bucket_at_most(a.max_num_seqs), 128,
                         "734 is off-ladder: batches of 129..733 pad up to it")

    def test_pairs_the_measured_best_cell_on_hopper(self):
        """n<=128 + >2000 GB/s must yield cp512 — the best measured H100 cell."""
        from tnd.serve import _auto_chunk_budget
        self.assertEqual(_auto_chunk_budget(128, 3350.0), 512)

    def test_a_model_split_over_gpus_takes_the_step_budget(self):
        """TP/EP > 1: the one-GPU chunk table does not apply (8xH200 GLM-5.2-FP8,
        2026-09-28: 512-token chunks at ~135 ms a step held output to 61 tok/s)."""
        from tnd.serve import _auto_chunk_budget
        self.assertEqual(_auto_chunk_budget(128, 4800.0, ranks=8, step_tokens=8192), 8192)
        self.assertEqual(_auto_chunk_budget(16, 4800.0, ranks=2, step_tokens=4096), 4096)
        # one GPU keeps the measured table, whatever the step budget
        self.assertEqual(_auto_chunk_budget(128, 4800.0, ranks=1, step_tokens=8192), 512)
        # no step budget known: the table again, never 0
        self.assertEqual(_auto_chunk_budget(128, 4800.0, ranks=8, step_tokens=0), 512)


class AutoConfigPublishesChunkBudget(unittest.TestCase):
    """A derived chunk budget must reach the engine, not just `args`.

    Bug found on H100 2026-08-04: serve.py exports TND_MAX_PREFILL_TOKENS (read
    by the C++ ServeLoop) ~120 lines BEFORE _apply_auto_config runs, so every
    auto-derived budget was written to `args` after the export and silently
    dropped. auto-config logged `max_prefill_tokens=512` while the engine served
    unchunked: 12.40 req/s @ ITL 21.58 ms, matching the unchunked arm
    (12.53 @ 21.45) rather than the chunked arm (12.86 @ 31.36).
    """

    def test_derived_budget_is_exported_to_the_env(self):
        from tnd import serve as S

        a = types.SimpleNamespace(
            max_num_seqs=128, expected_seq_len=1_225, max_prefill_tokens=None,
            quantization="skip", model="unused", model_revision=None,
            trust_remote_code=False,
            gpu_memory_utilization=0.85,
        )
        with _no_chunk_env(), \
             mock.patch.object(S, "_device_profile", return_value={
                 "name": "NVIDIA H100 80GB HBM3", "vram_gb": 80.0,
                 "bandwidth_gbs": 3350.0, "sms": 132, "cc": "9.0"}), \
             mock.patch.object(S, "_estimate_pool_tokens", return_value=900_000), \
             mock.patch.object(S, "_v41_hf_config",
                        return_value=types.SimpleNamespace(
                            num_hidden_layers=28, num_key_value_heads=4,
                            num_attention_heads=28, hidden_size=3584,
                            intermediate_size=18944, vocab_size=152064)):
            S._apply_auto_config(a, explicit_max_num_seqs=True)
            self.assertEqual(a.max_prefill_tokens, 512)
            self.assertEqual(os.environ.get("TND_MAX_PREFILL_TOKENS"), "512",
                             "derived chunk budget never reached the engine")

    def _gpt_oss_chunk(self, cc="9.0", *, flag=None, env=None, ranks=1, cap=8192,
                       hf_over=None):
        """`_apply_auto_config` on a gpt-oss-120b config (1x GPU of compute capability ``cc``,
        128 rows). Returns ``(args, TND_MAX_PREFILL_TOKENS after the call, the log text)``."""
        from tnd import serve as S
        hf = dict(model_type="gpt_oss", architectures=["GptOssForCausalLM"],
                  num_hidden_layers=36, num_key_value_heads=8, num_attention_heads=64,
                  head_dim=64, hidden_size=2880, intermediate_size=2880,
                  vocab_size=201088, sliding_window=128,
                  layer_types=["sliding_attention", "full_attention"] * 18)
        hf.update(hf_over or {})
        a = types.SimpleNamespace(
            max_num_seqs=128, expected_seq_len=1_225, max_prefill_tokens=flag,
            max_num_batched_tokens=cap, quantization="skip", model="unused",
            model_revision=None, trust_remote_code=False, gpu_memory_utilization=0.85)
        with _no_chunk_env(), self.assertLogs("tnd.serve", level="INFO") as logs, \
             mock.patch.object(S, "_device_profile", return_value={
                 "name": "NVIDIA H100 80GB HBM3", "vram_gb": 80.0,
                 "bandwidth_gbs": 3350.0, "sms": 132, "cc": cc}), \
             mock.patch.object(S, "_estimate_pool_tokens", return_value=213_504), \
             mock.patch.object(S, "_serving_ranks", return_value=ranks), \
             mock.patch.object(S, "_v41_hf_config", return_value=types.SimpleNamespace(**hf)):
            os.environ.update(env or {})
            S._apply_auto_config(a, explicit_max_num_seqs=True)
            published = os.environ.get("TND_MAX_PREFILL_TOKENS")
        return a, published, "\n".join(logs.output)

    def test_gpt_oss_chunk_is_derived_with_its_measurement_and_others_keep_the_table(self):
        """gpt-oss on one GPU gets the 8,192-token chunk (Jira +16 % requests on
        1x H100), and the log line names that measurement. A card other than the H100 gets the
        same value labelled UNMEASURED. A dense Qwen2.5 config keeps the dense table."""
        a, published, log = self._gpt_oss_chunk()
        self.assertEqual((a.max_prefill_tokens, published), (8192, "8192"))
        self.assertIn("max_prefill_tokens=8192", log)
        self.assertIn("8,192 gave +17% requests", log)
        self.assertNotIn("UNMEASURED on cc", log)
        a, _, log = self._gpt_oss_chunk("10.0")
        self.assertEqual(a.max_prefill_tokens, 8192)
        self.assertIn("UNMEASURED on cc 10.0", log)
        # Qwen2.5-7B shapes: the table of `_auto_chunk_budget`, unchanged (512 at 128 rows
        # on a >2,000 GB/s card, 1,024 from 256 rows)
        a, _, log = self._gpt_oss_chunk(hf_over=dict(model_type="qwen2", architectures=[
            "Qwen2ForCausalLM"], layer_types=None, sliding_window=None))
        self.assertEqual(a.max_prefill_tokens, 512)
        self.assertNotIn("8,192 gave +17% requests", log)
        from tnd.serve import _auto_chunk_budget
        self.assertEqual(_auto_chunk_budget(512, 3350.0), 1024)

    def test_gpt_oss_chunk_yields_to_the_operator_the_step_cap_and_extra_gpus(self):
        """The flag and a pre-set `TND_MAX_PREFILL_TOKENS` win over the derived chunk; a step
        cap below the chunk holds it; a model on 2+ GPUs does not take the one-GPU value."""
        a, published, log = self._gpt_oss_chunk(flag=2048)
        self.assertEqual((a.max_prefill_tokens, published), (2048, None))
        self.assertNotIn("8,192 gave +17% requests", log)
        a, published, _ = self._gpt_oss_chunk(env={"TND_MAX_PREFILL_TOKENS": "3000"})
        self.assertEqual((a.max_prefill_tokens, published), (None, "3000"))
        a, published, log = self._gpt_oss_chunk(cap=4096)
        self.assertEqual((a.max_prefill_tokens, published), (4096, "4096"))
        self.assertIn("held to --max-num-batched-tokens 4096", log)
        a, _, log = self._gpt_oss_chunk(ranks=2)
        self.assertEqual(a.max_prefill_tokens, 8192)        # the step budget, by the generic rule
        self.assertNotIn("8,192 gave +17% requests", log)
        self.assertIn("the model spans 2 GPUs", log)

    def _v4(self, flag=None, **env):
        """`begin_auto_prefill_budget` then `_apply_auto_config` on a DeepSeek-V4
        config with the prefill flag ``flag`` (None = absent) and the extra
        environment ``env``, as `serve.main` runs them. Returns the args, with the
        runner's chunk-graph sizes read inside that environment as ``graph_rows``."""
        from tnd import serve as S
        from tnd.models.deepseek_v4_runner import chunk_graph_rows
        a = types.SimpleNamespace(
            max_num_seqs=128, expected_seq_len=1_225, max_prefill_tokens=flag,
            max_num_batched_tokens=8192,
            quantization="skip", model="unused", model_revision=None,
            trust_remote_code=False, gpu_memory_utilization=0.85,
        )
        with _no_chunk_env(), \
             mock.patch.object(S, "_device_profile", return_value={
                 "name": "NVIDIA B300 SXM6 AC", "vram_gb": 275.0,
                 "bandwidth_gbs": 8000.0, "sms": 148, "cc": "10.3"}), \
             mock.patch.object(S, "_estimate_pool_tokens", return_value=1_400_000), \
             mock.patch.object(S, "_v41_hf_config",
                        return_value=types.SimpleNamespace(
                            num_hidden_layers=43, num_key_value_heads=1,
                            num_attention_heads=64, hidden_size=4096,
                            intermediate_size=2048, vocab_size=129280)), \
             mock.patch("tnd.kv_cache.v4_ratios_sliced",
                        return_value=[0, 0, 0] + [4, 128] * 20):
            # The real `AutoConfig`, behind the seam patched above, DROPS
            # `compress_ratios`; `v4_ratios_sliced`
            # reads it back from config.json. The namespace above has no such
            # attribute on purpose -- a check on the attribute passed this test
            # and still served 512 on the B300 (2026-09-16).
            for k, v in env.items():                 # None = unset; restored on exit
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
            S.begin_auto_prefill_budget(a)
            S._apply_auto_config(a, explicit_max_num_seqs=True)
            a.published = os.environ.get("TND_MAX_PREFILL_TOKENS")
            a.graph_rows = chunk_graph_rows()
        return a

    def test_v4_config_gets_the_measured_context_prefill_budget(self):
        """DeepSeek-V4 attends its own chunked prefill rows; its per-step budget
        was measured at 8,192 against 2,048 on 4 B300 replicas (2026-10-14:
        +7.6 / +14.3 / +13.2 / +23.8 / +22.3 % output tok/s at 4-64 requests per
        replica). The generic joint choice (512 on a high-bandwidth card) cost it
        38-52 % of served throughput on 2026-09-16, so a config carrying
        `compress_ratios` with no flag and no env takes the measured default, not
        auto mode -- the flag or the env still override it -- and the step cap
        (argparse default 8,192) grows to hold it plus the decode rows."""
        from tnd import serve as S
        a = self._v4()
        self.assertEqual(a.max_prefill_tokens, S._V4_PREFILL_DEFAULT_BUDGET)
        self.assertEqual(a.published, str(S._V4_PREFILL_DEFAULT_BUDGET))
        self.assertFalse(a.auto_prefill_budget, "nothing given is not auto mode on V4")
        # the step cap holds the 8,192-token chunk plus every decode row
        self.assertEqual(a.max_num_batched_tokens, S._V4_PREFILL_DEFAULT_BUDGET + a.max_num_seqs)

    def test_v4_default_keeps_the_measured_chunk_graphs(self):
        """``TND_V4_CHUNK_GRAPHS=1`` (the runner's own default) with no budget given:
        the 8,192 default was measured with 2,048-row chunk graphs only, so the
        8,192 / 4,096 / 2,048 sizes auto mode asks for must not survive into the
        runner. ``auto`` keeps them."""
        from tnd import serve as S
        on = {"TND_V4_CHUNK_GRAPHS": "1", "TND_V4_CHUNK_GRAPH_ROWS": None}
        a = self._v4(**on)
        self.assertEqual(a.max_prefill_tokens, S._V4_PREFILL_DEFAULT_BUDGET)
        self.assertEqual(a.graph_rows, (2048,))
        self.assertEqual(self._v4(S.AUTO_PREFILL_BUDGET, **on).graph_rows, (8192, 4096, 2048))
        # an operator's own sizes are theirs
        self.assertEqual(self._v4(**dict(on, TND_V4_CHUNK_GRAPH_ROWS="4096")).graph_rows, (4096,))

    def test_v4_auto_keeps_the_auto_mode(self):
        """`--max-prefill-tokens auto` is #870's auto mode: 2,048 before the runner
        build, raised afterwards to the largest captured chunk graph
        (`publish_auto_prefill_budget`)."""
        from tnd import serve as S
        a = self._v4(S.AUTO_PREFILL_BUDGET)
        self.assertEqual(a.max_prefill_tokens, S._CONTEXT_PREFILL_DEFAULT_BUDGET)
        self.assertEqual(a.published, str(S._CONTEXT_PREFILL_DEFAULT_BUDGET))
        self.assertTrue(a.auto_prefill_budget)
        self.assertEqual(a.max_num_batched_tokens, 8192)


class AutoConfigNeverQuantizes(unittest.TestCase):
    """Quantization is MANUAL ONLY. auto-config must never set it.

    Every knob auto-config touches (max_num_seqs, chunk budget, KV pool sizing)
    is lossless — it rearranges work and cannot change an emitted token. INT8
    W8A8 costs a measured +3.06% perplexity. There is deliberately NO auto path
    for it: `--quantization` is the only way to turn it on.
    """

    def _run(self):
        from tnd import serve as S

        a = types.SimpleNamespace(
            max_num_seqs=128, expected_seq_len=1_225, max_prefill_tokens=None,
            quantization=None, model="unused", model_revision=None,
            trust_remote_code=False,
            gpu_memory_utilization=0.85,
        )
        # A100-class: 1,555 GB/s is below the 2,000 threshold, so the heuristic
        # WANTS int8_w8a8 here. That is exactly the case that must stay manual.
        with _no_chunk_env(), mock.patch.object(S, "_device_profile", return_value={
                 "name": "NVIDIA A100-SXM4-40GB", "vram_gb": 40.0,
                 "bandwidth_gbs": 1555.0, "sms": 108, "cc": "8.0"}), \
             mock.patch.object(S, "_estimate_pool_tokens", return_value=295_408), \
             mock.patch.object(S, "_available_kernels",
                               return_value={"int8_w8a8_linear"}), \
             mock.patch.object(S, "_v41_hf_config",
                        return_value=types.SimpleNamespace(
                            num_hidden_layers=28, num_key_value_heads=4,
                            num_attention_heads=28, hidden_size=3584,
                            intermediate_size=18944, vocab_size=152064)):
            S._apply_auto_config(a, explicit_max_num_seqs=True)
        return a

    def test_model_stays_at_native_precision(self):
        self.assertIsNone(
            self._run().quantization,
            "auto-config quantized the model (+3.06% perplexity) on its own")

    def test_no_auto_quantization_flag_exists(self):
        """There must be no auto path at all -- not even an opt-in one."""
        from tnd.serve import build_arg_parser
        opts = {a for act in build_arg_parser()._actions for a in act.option_strings}
        self.assertNotIn("--auto-quantization", opts)
        self.assertIn("--quantization", opts)

    def test_lossless_knobs_are_still_tuned(self):
        # Declining to quantize must not disable the rest of auto-config.
        self.assertEqual(self._run().max_prefill_tokens, 1024)  # A100 optimum


if __name__ == "__main__":
    unittest.main()
