"""Which token ids end a sequence, and where they come from.

The defect these tests pin: TND read `eos_token_id` from two different places
depending on which code path you stood in (`config.eos_token_id` in the model
runner, `tokenizer.eos_token_id` in the launcher) and from
`generation_config.json` nowhere at all. Hugging Face and vLLM read
`generation_config.json` first, and Qwen2.5-Instruct names two ids there where
`config.json` names one — so a checkpoint's second stop id was unreachable.

Torch-free: run with a python that has no torch.
    ~/.py-venv/bin/python3.11 -m pytest tests/test_eos_token_ids.py -q
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest

from tnd.generation_config import (
    EosIds,
    _coerce_eos_ids,
    read_checkpoint_eos_ids,
    resolve_eos_token_ids,
)


class _Obj:
    """Stand-in for an HF config or a tokenizer — both are just attribute bags."""

    def __init__(self, eos_token_id=None):
        if eos_token_id is not None:
            self.eos_token_id = eos_token_id


def _checkpoint(**fields) -> str:
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "generation_config.json"), "w") as f:
        json.dump(fields, f)
    return d


class CoerceTest(unittest.TestCase):
    def test_a_scalar_becomes_a_one_element_list(self):
        self.assertEqual(_coerce_eos_ids(151645), [151645])

    def test_a_list_is_kept_in_order(self):
        self.assertEqual(_coerce_eos_ids([151645, 151643]), [151645, 151643])

    def test_none_is_empty(self):
        self.assertEqual(_coerce_eos_ids(None), [])

    def test_a_bool_is_not_a_token_id(self):
        # bool subclasses int, so True would silently become id 1 -- a real
        # token on DeepSeek-V4, where eos_token_id IS 1.
        self.assertEqual(_coerce_eos_ids(True), [])
        self.assertEqual(_coerce_eos_ids([True, 5]), [5])

    def test_non_integers_and_negatives_are_dropped(self):
        self.assertEqual(_coerce_eos_ids(["a", 1.5, None, -3, 7]), [7])

    def test_deepseek_eos_id_one_survives(self):
        # The guard against bools must not take the legitimate id 1 with it.
        self.assertEqual(_coerce_eos_ids(1), [1])


class ReadCheckpointTest(unittest.TestCase):
    def test_reads_a_scalar(self):
        self.assertEqual(read_checkpoint_eos_ids(_checkpoint(eos_token_id=1)), [1])

    def test_reads_a_list(self):
        d = _checkpoint(eos_token_id=[151645, 151643])
        self.assertEqual(read_checkpoint_eos_ids(d), [151645, 151643])

    def test_a_missing_file_is_empty_not_an_error(self):
        self.assertEqual(read_checkpoint_eos_ids(tempfile.mkdtemp()), [])

    def test_a_missing_directory_is_empty_not_an_error(self):
        self.assertEqual(read_checkpoint_eos_ids("/nonexistent/path/xyz"), [])

    def test_broken_json_is_empty_not_an_error(self):
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "generation_config.json"), "w") as f:
            f.write("{not json")
        self.assertEqual(read_checkpoint_eos_ids(d), [])

    def test_a_file_without_the_key_is_empty(self):
        self.assertEqual(read_checkpoint_eos_ids(_checkpoint(temperature=0.7)), [])


class ResolveTest(unittest.TestCase):
    def test_the_qwen_case_takes_both_ids_not_just_the_config_one(self):
        # config.json says 151645; generation_config.json says both. Reading
        # only the config drops <|endoftext|>.
        d = _checkpoint(eos_token_id=[151645, 151643])
        got = resolve_eos_token_ids(
            model_dir=d, config=_Obj(151645), tokenizer=_Obj(151645),
        )
        self.assertEqual(sorted(got.ids), [151643, 151645])

    def test_generation_config_alone_is_enough(self):
        d = _checkpoint(eos_token_id=[151645, 151643])
        self.assertEqual(sorted(resolve_eos_token_ids(model_dir=d).ids),
                         [151643, 151645])

    def test_config_alone_still_works_when_no_directory_is_known(self):
        # The runner is often handed a repo id, not a path. It must not lose
        # the ids the config already carries.
        got = resolve_eos_token_ids(config=_Obj([154820, 154827, 154829]))
        self.assertEqual(sorted(got.ids), [154820, 154827, 154829])

    def test_no_sources_at_all_is_empty_not_an_error(self):
        self.assertEqual(resolve_eos_token_ids().ids, [])

    def test_ids_are_deduplicated_and_first_occurrence_ordered(self):
        d = _checkpoint(eos_token_id=[7, 9])
        got = resolve_eos_token_ids(model_dir=d, config=_Obj([9, 7, 11]))
        self.assertEqual(got.ids, [7, 9, 11])

    def test_a_source_that_names_nothing_contributes_nothing(self):
        got = resolve_eos_token_ids(config=_Obj(5), tokenizer=_Obj())
        self.assertEqual(got.ids, [5])

    def test_provenance_names_the_file_each_id_came_from(self):
        d = _checkpoint(eos_token_id=151643)
        got = resolve_eos_token_ids(model_dir=d, config=_Obj(151645))
        self.assertEqual(got.provenance["generation_config.json"], [151643])
        self.assertEqual(got.provenance["config"], [151645])

    def test_describe_is_readable_and_names_every_contributing_source(self):
        d = _checkpoint(eos_token_id=151643)
        text = resolve_eos_token_ids(model_dir=d, config=_Obj(151645)).describe()
        self.assertIn("151643", text)
        self.assertIn("151645", text)
        self.assertIn("generation_config.json", text)

    def test_describe_says_so_when_nothing_named_an_id(self):
        self.assertIn("none", resolve_eos_token_ids().describe())

    def test_the_result_is_a_plain_list_the_caller_may_iterate_twice(self):
        # The graph runners iterate it once at capture and the eager sampler
        # iterates it every step; a generator would be empty the second time.
        got = resolve_eos_token_ids(config=_Obj([1, 2]))
        self.assertIsInstance(got, EosIds)
        self.assertEqual(list(got.ids), list(got.ids))


class BenchmarkMatrixTest(unittest.TestCase):
    """The union must not narrow any cell the benchmark actually serves.

    Values read from the Hub on 2026-09-21 and pinned here, so a future change
    to the merge rule has to confront each real checkpoint rather than a
    hypothetical one.
    """

    CELLS = {
        "Qwen/Qwen2.5-1.5B-Instruct": (151645, [151645, 151643]),
        "Qwen/Qwen2.5-7B-Instruct": (151645, [151645, 151643]),
        "zai-org/GLM-5.2-FP8": (
            [154820, 154827, 154829], [154820, 154827, 154829],
        ),
        "deepseek-ai/DeepSeek-V4-Flash": (1, 1),
        "deepseek-ai/DeepSeek-V4-Pro": (1, 1),
        "moonshotai/Kimi-K2.7-Code": (163586, 163586),
    }

    def test_every_cell_resolves_to_a_superset_of_what_its_config_names(self):
        for model, (cfg_eos, gen_eos) in self.CELLS.items():
            with self.subTest(model=model):
                d = _checkpoint(eos_token_id=gen_eos)
                got = resolve_eos_token_ids(model_dir=d, config=_Obj(cfg_eos))
                self.assertTrue(
                    set(_coerce_eos_ids(cfg_eos)).issubset(set(got.ids)),
                    f"{model}: union dropped an id config.json names",
                )
                self.assertTrue(
                    set(_coerce_eos_ids(gen_eos)).issubset(set(got.ids)),
                    f"{model}: union dropped an id generation_config.json names",
                )

    def test_every_cell_resolves_to_at_least_one_id(self):
        # A cell with no stop id can only ever end on the length cap -- which
        # is the field failure this whole change exists to remove.
        for model, (cfg_eos, gen_eos) in self.CELLS.items():
            with self.subTest(model=model):
                d = _checkpoint(eos_token_id=gen_eos)
                got = resolve_eos_token_ids(model_dir=d, config=_Obj(cfg_eos))
                self.assertGreater(len(got.ids), 0, f"{model}: no eos id")

    def test_the_qwen_cells_gain_an_id_they_did_not_have_before(self):
        # The regression guard proper: reading config.json alone gives one id,
        # the resolver gives two. If this ever equalises, the merge broke.
        for model in ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct"):
            with self.subTest(model=model):
                cfg_eos, gen_eos = self.CELLS[model]
                d = _checkpoint(eos_token_id=gen_eos)
                got = resolve_eos_token_ids(model_dir=d, config=_Obj(cfg_eos))
                self.assertEqual(len(_coerce_eos_ids(cfg_eos)), 1)
                self.assertEqual(len(got.ids), 2)


if __name__ == "__main__":
    unittest.main()
