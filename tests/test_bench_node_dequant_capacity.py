"""The dequant capacity prune in scripts/bench-node.sh, executed for real.

WHY THIS FILE EXISTS. The prune that stops `tnd_serve` from being handed a
checkpoint it cannot hold was dead three ways at once:

  1. `_model_bytes` was only ever READ, never assigned on-node.
  2. `TND_DEQUANT_EXPAND` defaulted to 1.0 and nothing set it.
  3. `gpu_mem_gb_for_alias` was CALLED at the prune and never defined anywhere
     in the script.

One `[ -n "${_model_bytes:-}" ]` short-circuit hid all three: bash never
evaluated the body, so the missing function never raised. The cost of the silence
is concrete -- GLM-5.2-FP8 on 8xB200 needs 176 GiB/GPU after bf16 expansion
against a 111 GiB budget, and instead of a first-second skip you get a 755 GB
download and ~40 minutes of load before the OOM.

So these tests EXECUTE the shell functions rather than grepping for them. A test
that greps proves the text exists; only running it proves the arithmetic. Every
helper is extracted from the real script by name and run in bash.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_BENCH = os.path.join(_REPO, "scripts", "bench-node.sh")
_PYTHON_DIR = os.path.join(_REPO, "python")
sys.path.insert(0, _PYTHON_DIR)


def _extract(fn_name: str) -> str:
    """The shell source of one function, sliced out of the real script.

    Slices `name() {` to the first column-0 `}` -- the script's own layout. If the
    function is absent the slice is empty and every test using it fails loudly,
    which is the point: this is how a deleted or renamed helper gets caught.
    """
    with open(_BENCH) as f:
        lines = f.read().splitlines()
    out: list[str] = []
    inside = False
    for ln in lines:
        if not inside and ln.startswith(f"{fn_name}()"):
            inside = True
        if inside:
            out.append(ln)
            if ln == "}":
                break
    return "\n".join(out)


def _run(script: str) -> str:
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"bash failed ({r.returncode}): {r.stderr.strip()}")
    return r.stdout.strip()


class GpuMemTableTest(unittest.TestCase):
    """The function that did not exist."""

    def test_the_function_is_defined_at_all(self):
        self.assertIn("gpu_mem_gb_for_alias()", _extract("gpu_mem_gb_for_alias"),
                      "gpu_mem_gb_for_alias is called by the prune; it must exist")

    def test_it_returns_per_gpu_vram_for_every_known_label(self):
        fn = _extract("gpu_mem_gb_for_alias")
        for label, want in (("l4", 24), ("a100-40", 40), ("a100-80", 80),
                            ("h100", 80), ("h100-mega", 80), ("h200", 141),
                            ("b200", 180), ("b300", 270)):
            got = _run(f"{fn}\ngpu_mem_gb_for_alias {label}")
            self.assertEqual(str(want), got, f"{label} should be {want} GiB")

    def test_b300_is_the_provider_figure_not_the_spec_sheet(self):
        """270, not 288. NVIDIA quotes 288 GB HBM3e; Nebius -- the only cloud this
        card is dispatchable on -- reports 270. TP sizing must fit what we are
        given, and 288 would under-size TP. This exact confusion put a 'fits by
        1 GiB' verdict on a topology that is short by 10."""
        fn = _extract("gpu_mem_gb_for_alias")
        self.assertEqual("270", _run(f"{fn}\ngpu_mem_gb_for_alias b300"))
        self.assertNotEqual("288", _run(f"{fn}\ngpu_mem_gb_for_alias b300"))

    def test_an_unknown_label_yields_zero_so_the_gate_is_skipped(self):
        """0 makes the caller's `-gt 0` test fail and the gate stand down. A
        guessed capacity is worse than no capacity check."""
        fn = _extract("gpu_mem_gb_for_alias")
        self.assertEqual("0", _run(f"{fn}\ngpu_mem_gb_for_alias gh200-nonexistent"))


class PlannerTableContractTest(unittest.TestCase):
    @staticmethod
    def _planner_vram_gib() -> dict:
        """VRAM_GIB read out of the planner's SOURCE with ast.

        bench_plan_core does not import standalone (heavy deps), and skipping on
        ImportError is how a contract test quietly stops testing the contract.
        Parsing the literal needs no imports and still reads the real value.
        """
        import ast
        src = os.path.join(_REPO, "scripts", "providers", "bench_plan_core.py")
        with open(src) as f:
            tree = ast.parse(f.read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id == "VRAM_GIB":
                        return ast.literal_eval(node.value)
        raise AssertionError("VRAM_GIB not found in bench_plan_core.py")

    def test_shell_table_matches_bench_plan_core_vram_gib(self):
        """One contract, two files: the planner's table sizes TP, the shell
        function gates capacity. Drift means TP is sized against one number and
        checked against another -- which is how a 10 GiB shortfall reads as a
        1 GiB surplus."""
        table = self._planner_vram_gib()
        self.assertIn("b300", table, "b300 must be in the planner table")
        fn = _extract("gpu_mem_gb_for_alias")
        for alias, want in table.items():
            got = _run(f"{fn}\ngpu_mem_gb_for_alias {alias}")
            self.assertEqual(str(want), got,
                             f"{alias}: shell says {got}, planner says {want}")

    def test_the_planner_table_itself_says_270_for_b300(self):
        self.assertEqual(270, self._planner_vram_gib()["b300"])


class DequantVerdictTest(unittest.TestCase):
    """The comparison the prune turns on."""

    def setUp(self):
        self.fn = _extract("_dequant_verdict")
        self.assertTrue(self.fn, "_dequant_verdict must exist")

    def _verdict(self, need: int, budget: int) -> str:
        return _run(f"{self.fn}\n_dequant_verdict {need} {budget}")

    def test_glm52_fp8_on_8xb200_is_over(self):
        """755 GB x2 / 8 = 176 GiB/GPU against 180*0.88*0.70 = 111. This is the
        case that silently OOMed."""
        self.assertEqual("over", self._verdict(176, 111))

    def test_glm52_fp8_on_8xb300_is_also_over(self):
        """270*0.88*0.70 = 166, and 176 > 166 -- short by 10 GiB, NOT the 'fits by
        1 GiB' that using the 288 spec-sheet figure produces."""
        self.assertEqual("over", self._verdict(176, 166))

    def test_glm52_fp8_on_16_gpus_fits(self):
        """TP=16 halves the per-GPU weight to 88 GiB, under both budgets."""
        self.assertEqual("fits", self._verdict(88, 111))
        self.assertEqual("fits", self._verdict(88, 166))

    def test_exactly_at_budget_fits(self):
        """`-gt`, not `-ge`: spending the whole budget is allowed."""
        self.assertEqual("fits", self._verdict(111, 111))

    def test_one_gib_over_is_over(self):
        self.assertEqual("over", self._verdict(112, 111))


class DequantExpandResolutionTest(unittest.TestCase):
    """The factor, resolved from config.json with huggingface_hub stubbed out.

    No network: a fake `huggingface_hub` module on PYTHONPATH returns a config we
    control, so this asserts the parsing, which is the part that can be wrong.
    """

    def _resolve(self, config_json: str) -> str:
        import json
        import tempfile
        fn = _extract("_resolve_dequant_expand")
        self.assertTrue(fn, "_resolve_dequant_expand must exist")
        with tempfile.TemporaryDirectory() as td:
            cfg = os.path.join(td, "config.json")
            with open(cfg, "w") as f:
                f.write(config_json)
            stub = os.path.join(td, "huggingface_hub.py")
            with open(stub, "w") as f:
                f.write(textwrap.dedent(f"""
                    def hf_hub_download(repo, filename, **kw):
                        if filename != "config.json":
                            raise FileNotFoundError(filename)
                        return {cfg!r}
                    class HfApi:
                        def model_info(self, *a, **k):
                            raise RuntimeError("not used here")
                """))
            return _run(f"export PYTHONPATH={td}\n{fn}\n_resolve_dequant_expand some/model")

    def test_fp8_expands_by_two(self):
        self.assertEqual("2.0", self._resolve(
            '{"quantization_config": {"quant_method": "fp8", "fmt": "e4m3"}}'))

    def test_nvfp4_expands_by_four(self):
        """NVFP4 packs two 4-bit values per byte, so bf16 is 4x. This is the
        format that produced 'checkpoint has 1024' for a 2048-wide expert."""
        self.assertEqual("4.0", self._resolve(
            '{"quantization_config": {"quant_method": "modelopt", "fmt": "nvfp4"}}'))

    def test_a_four_bit_num_bits_is_also_nvfp4_shaped(self):
        self.assertEqual("4.0", self._resolve(
            '{"quantization_config": {"quant_method": "awq", "num_bits": 4}}'))

    def test_an_unquantised_checkpoint_does_not_expand(self):
        self.assertEqual("1.0", self._resolve('{"torch_dtype": "bfloat16"}'))

    def test_an_unknown_method_does_not_expand(self):
        """1.0 leaves the prune inert. A wrong block is worse than no block."""
        self.assertEqual("1.0", self._resolve(
            '{"quantization_config": {"quant_method": "some-future-thing"}}'))

    def test_malformed_config_does_not_expand(self):
        self.assertEqual("1.0", self._resolve("{not json"))


class ModelBytesResolutionTest(unittest.TestCase):
    """The size, read from the safetensors index rather than the weights."""

    def _resolve(self, index_json: str | None, siblings: list[tuple[str, int]] | None = None) -> str:
        import tempfile
        fn = _extract("_resolve_model_bytes")
        self.assertTrue(fn, "_resolve_model_bytes must exist")
        with tempfile.TemporaryDirectory() as td:
            idx_path = "None"
            if index_json is not None:
                idx = os.path.join(td, "index.json")
                with open(idx, "w") as f:
                    f.write(index_json)
                idx_path = repr(idx)
            sibs = siblings or []
            stub = os.path.join(td, "huggingface_hub.py")
            with open(stub, "w") as f:
                f.write(textwrap.dedent(f"""
                    _IDX = {idx_path}
                    def hf_hub_download(repo, filename, **kw):
                        if filename == "model.safetensors.index.json" and _IDX:
                            return _IDX
                        raise FileNotFoundError(filename)
                    class _S:
                        def __init__(self, n, s): self.rfilename, self.size = n, s
                    class _Info:
                        siblings = [_S(n, s) for n, s in {sibs!r}]
                    class HfApi:
                        def model_info(self, *a, **k): return _Info()
                """))
            return _run(f"export PYTHONPATH={td}\n{fn}\n_resolve_model_bytes some/model")

    def test_it_reads_total_size_from_the_index(self):
        """GLM-5.2-FP8's real shape: one small JSON gives the exact total, so this
        runs before a single weight byte is fetched."""
        self.assertEqual("755000000000",
                         self._resolve('{"metadata": {"total_size": 755000000000}}'))

    def test_it_falls_back_to_summing_safetensors_for_a_single_shard_model(self):
        self.assertEqual("3000", self._resolve(
            None, [("model.safetensors", 3000), ("tokenizer.json", 17)]))

    def test_the_fallback_ignores_non_weight_files(self):
        """Summing tokenizer/config bytes would inflate the estimate and skip an
        arm that fits."""
        self.assertEqual("500", self._resolve(
            None, [("model.safetensors", 500), ("README.md", 999999)]))

    def test_no_metadata_at_all_yields_empty_so_the_prune_stays_inert(self):
        self.assertEqual("", self._resolve(None, []))


class PruneIsWiredTest(unittest.TestCase):
    """The prune must actually consume what the resolvers produce."""

    def setUp(self):
        with open(_BENCH) as f:
            self.src = f.read()

    def test_model_bytes_is_assigned_and_not_only_read(self):
        """The original defect in one assertion: the variable was read in three
        places and assigned in none."""
        self.assertIn('_model_bytes:=$(_resolve_model_bytes', self.src)

    def test_the_expand_factor_is_assigned_on_node(self):
        self.assertIn('TND_DEQUANT_EXPAND:=$(_resolve_dequant_expand', self.src)

    def test_the_prune_calls_the_verdict_function(self):
        """Anchored on the CALL, not on the definition -- asserting a function is
        defined proves nothing about whether anything invokes it."""
        self.assertIn('"$(_dequant_verdict "$_expanded_per_gpu" "$_vram_budget")" = "over"',
                      self.src)

    def test_the_override_exists_and_defaults_to_off(self):
        """The budget is a dense-model heuristic and cannot see that MLA KV is
        small, so an operator needs a way to overrule it -- defaulting to off."""
        self.assertIn('TND_ALLOW_DEQUANT_OVERSUBSCRIBE:-0', self.src)
        self.assertIn("OVERSUBSCRIBED", self.src)

    def test_the_skip_message_tells_the_operator_how_to_override(self):
        self.assertIn("Set TND_ALLOW_DEQUANT_OVERSUBSCRIBE=1 to run it anyway.", self.src)

    def test_the_stale_inert_comment_is_gone(self):
        """The old comment documented the bug as if it were a design decision."""
        self.assertNotIn("_model_bytes is empty and the prune is inert", self.src)

    def test_the_script_still_parses(self):
        r = subprocess.run(["bash", "-n", _BENCH], capture_output=True, text=True)
        self.assertEqual(0, r.returncode, r.stderr)


if __name__ == "__main__":
    unittest.main()


class BackstopShapeTest(unittest.TestCase):
    """The guard is a BACKSTOP now: the planner (bench_plan_core.capacity_prune
    / resolve_serving_plan) decides before the node is bought, and the node
    firing means they disagreed. Three properties of the rewrite, asserted on
    the executable text the way PruneIsWiredTest does."""

    def setUp(self):
        with open(_BENCH) as f:
            self.src = f.read()

    def test_the_planner_bytes_win_over_the_on_node_refetch(self):
        """MODEL_BYTES is the manifest read every other sizing decision used;
        re-deriving the same datum over the network is how one datum gets two
        values. The resolver stays, as the fallback for a direct node run."""
        self.assertIn('[ "${MODEL_BYTES:-0}" -gt 0 ]', self.src)
        self.assertLess(self.src.index('MODEL_BYTES:-0}" -gt 0'),
                        self.src.index('_model_bytes:=$(_resolve_model_bytes'),
                        "the planner's bytes must be consulted BEFORE the "
                        "on-node resolver, or the resolver always wins")

    def test_the_gate_no_longer_requires_a_quantised_checkpoint(self):
        """bf16 GLM-5.2 is 175.4 GiB/GPU at TP=8 against b200's 158.4 usable:
        an unquantised checkpoint can also exceed the card, and the old
        `TND_DEQUANT_EXPAND != 1.0` clause was blind to exactly that case."""
        self.assertNotIn('[[ "${TND_DEQUANT_EXPAND:-1.0}" != "1.0" ]]',
                         self.src)

    def test_oversubscribe_cannot_override_a_physical_overflow(self):
        """Two verdicts now: over-BUDGET (KV reserve, operator may override)
        and over-USABLE (the weights alone do not fit -- no flag may buy a
        guaranteed OOM). The physical check must consult the flag never."""
        self.assertIn('"$(_dequant_verdict "$_expanded_per_gpu" "$_vram_usable")" = "over"',
                      self.src)
        self.assertIn("BACKSTOP SKIP (planner missed this)", self.src)
        physical = self.src.index("BACKSTOP SKIP")
        override = self.src.index('TND_ALLOW_DEQUANT_OVERSUBSCRIBE:-0')
        self.assertLess(physical, override,
                        "the physical gate must be decided before the "
                        "override branch is reachable")

    def test_the_hf_resolvers_are_time_boxed(self):
        """An unbounded HF call at node start is the defect a slow CDN already
        exploited once (PR #705). Both fallback resolvers carry a timeout."""
        self.assertEqual(2, self.src.count('timeout 90 python3 - "$1"'))

    def test_the_headroom_is_computed_in_gib_not_gb(self):
        """The first version printed `vram * 2**30 / 10**9 * 0.88` -- GB->GiB
        inverted -- overstating headroom ~23 GiB/GPU on b200, on the exact
        number an operator reads before setting the override."""
        self.assertNotIn("2**30 / 10**9", self.src)


class BackstopArithmeticTest(unittest.TestCase):
    """The two-verdict decision, executed with the real helper."""

    def setUp(self):
        self.fn = _extract("_dequant_verdict")
        self.assertTrue(self.fn, "_dequant_verdict must exist")

    def _verdict(self, need: int, cap: int) -> str:
        return _run(f"{self.fn}\n_dequant_verdict {need} {cap}")

    def test_glm52_fp8_on_b200_is_over_usable_not_just_over_budget(self):
        """176 GiB/GPU vs 158 usable: the case where the override must not
        run. (budget 111 < usable 158 < need 176)"""
        self.assertEqual("over", self._verdict(176, 158))

    def test_glm52_fp8_on_b300_is_over_budget_but_under_usable(self):
        """176 vs budget 166 -> over; 176 vs usable 238 -> fits. This is the
        legitimate override zone: weights fit, KV pool is thinner."""
        self.assertEqual("over", self._verdict(176, 166))
        self.assertEqual("fits", self._verdict(176, 238))

    def test_bf16_glm52_on_b200_is_caught_without_expansion(self):
        """175 GiB/GPU at expand 1.0 vs 158 usable -- the hole the expand-gated
        version had."""
        self.assertEqual("over", self._verdict(175, 158))


class PlannerAdmittedTest(unittest.TestCase):
    """The node must not re-litigate a call the planner already took."""

    def setUp(self):
        with open(_BENCH) as f:
            self.src = f.read()

    def test_the_budget_share_is_the_planners_not_a_literal(self):
        """GLM-5.2 bf16 is 175 GiB/GPU on 8xB300 and the planner admits it at
        share 0.74 (WEIGHTS_SHARE_OVERRIDE); a hardcoded 0.70 here skipped the
        arm the plan job promised. The node imports the one table."""
        self.assertIn("from bench_plan_core import weights_share", self.src)
        self.assertNotIn('print(round($_vram_gib * 0.88 * 0.70))', self.src)

    def test_planner_shipped_bytes_downgrade_the_budget_skip_to_a_warning(self):
        """MODEL_BYTES set = capacity_prune ran on these exact bytes and still
        shipped the arm (often after climbing to b300 so it could run).
        Weights fit usable; only the KV pool is thin -- warn, run."""
        self.assertIn("PLANNER-ADMITTED (thin KV)", self.src)
        admitted = self.src.index("PLANNER-ADMITTED")
        skip = self.src.index("Set TND_ALLOW_DEQUANT_OVERSUBSCRIBE=1 to run it anyway.")
        self.assertLess(admitted, skip,
                        "the planner-admitted branch must be tried before "
                        "the conservative direct-run skip")

    def test_budget_arithmetic_matches_the_planner_for_the_gcs_pair(self):
        """The two checkpoints staged from object storage: both must clear the node
        budget on b300 at TP=8 with the shared table."""
        import importlib
        sys.path.insert(0, os.path.join(_REPO, "scripts", "providers"))
        core = importlib.import_module("bench_plan_core")
        for model, disk_gib in (("zai-org/GLM-5.2", 1403),
                                ("moonshotai/Kimi-K3", 1454)):
            with self.subTest(model=model):
                budget = round(270 * core.USABLE_FRACTION
                               * core.weights_share(model))
                self.assertLessEqual(round(disk_gib / 8), budget,
                                     f"{model} must clear the b300 budget "
                                     f"the planner sized it against")


class TndServeExtraArgsTest(unittest.TestCase):
    """`tnd_serve` could not field an FP8 arm, so the comparison was unfair.

    The accel arms rename themselves `*_accel_fp8` on a dense checkpoint because
    the wedge quantizes bf16 weights to FP8. A five-arm table on Qwen2.5-7B was
    therefore TWO FP8 arms ranked against THREE bf16 arms:

        vllm_accel_fp8   2,122   FP8
        sglang_accel_fp8 2,130   FP8
        sglang           2,050   bf16
        vllm             2,026   bf16
        tnd_serve        1,696   bf16

    `tnd.serve` has accepted `--quantization fp8_e4m3fn` the whole time
    (serve.py:851). The harness had no way to pass it -- SGLang had
    SGLANG_EXTRA_ARGS, tnd_serve had nothing -- so our engine was the only one
    that could not enter the FP8 tier. That is a property of the harness, not of
    the engine, and it made every cross-precision row of that table misleading.
    """

    def setUp(self):
        with open(_BENCH) as f:
            self.src = f.read()

    def test_the_passthrough_exists(self):
        self.assertIn('TND_SERVE_EXTRA_ARGS="${TND_SERVE_EXTRA_ARGS:-}"', self.src)

    def test_it_reaches_every_tnd_serve_launch_site(self):
        """A missed site is worse than no passthrough: one arm would silently
        run a different configuration from the other, under the same label."""
        launches = [ln for ln in self.src.splitlines()
                    if "_tnd_serve_cmd)" in ln and "--engine tnd" in ln]
        self.assertGreaterEqual(len(launches), 2, "expected both launch sites")
        for ln in launches:
            self.assertIn("TND_SERVE_EXTRA_ARGS", ln,
                          f"launch site without the passthrough: {ln.strip()[:90]}")

    def test_a_typo_is_refused_before_the_server_starts(self):
        """Validated against --help so a bad flag fails the arm with a named
        cause, rather than exiting at argparse and reading as capacity."""
        self.assertIn("is not advertised by this build's tnd.serve --help", self.src)

    def test_validation_uses_a_herestring_not_a_pipe(self):
        """`--help | grep -q` returns 141 under pipefail when the flag IS
        found -- the writer gets SIGPIPE and the match reads as a miss. The
        SGLang validator carries the same note for the same reason."""
        i = self.src.index("_TND_ARGS_HELP=")
        j = self.src.index("TND_SERVE_EXTRA_ARGS validated", i)
        window = self.src[i:j]
        self.assertIn('<<<"$_TND_ARGS_HELP"', window)
        self.assertNotIn("| grep -q", window)

    def test_empty_is_a_no_op(self):
        """Unset must leave every existing arm byte-identical."""
        self.assertIn('if [ -n "${TND_SERVE_EXTRA_ARGS:-}" ]; then', self.src)
