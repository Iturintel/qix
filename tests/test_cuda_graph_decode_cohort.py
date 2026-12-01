"""The decode-graph gate is no stricter than what the eager sampler applies.

`decode_graph_cohort` decides whether a decode step replays the captured
greedy graph, a captured sampling-cohort graph, or runs eager. Since
`--generation-config auto` (#664), tnd_serve fills omitted request fields from
the checkpoint. For Qwen2.5 a `temperature=0` request then carries top_p=0.8,
top_k=20 and repetition_penalty=1.05. The old gate sent that to eager decode on
every step (c1 ITL 17.1 ms against 7.5 ms graphed, H100), although:

- at temperature 0 the sampler takes the argmax, so top_p/top_k/min_p cannot
  change the token;
- the sampler applies penalties only when `output_token_ids` is given, and the
  C++ server passes None, so the penalty changed nothing either.

CPU only: the gate is a pure function, and the sampler checks run on CPU logits.
"""
import unittest

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None
if torch is not None:
    from tnd.model_runner import decode_graph_cohort
    from tnd.sampler import Sampler, SamplingParams

QWEN25 = dict(temperature=0.0, top_p=0.8, top_k=20, repetition_penalty=1.05)


@unittest.skipIf(torch is None, "needs torch")
class DecodeGraphCohortTest(unittest.TestCase):
    def test_qwen_defaults_from_the_server_take_the_greedy_graph(self):
        sp = SamplingParams(**QWEN25)
        self.assertEqual(decode_graph_cohort(sp, None), (True, None))

    def test_top_p_top_k_min_p_do_not_block_greedy(self):
        sp = SamplingParams(temperature=0.0, top_p=0.5, top_k=5, min_p=0.1)
        self.assertEqual(decode_graph_cohort(sp, [[1, 2]]), (True, None))

    def test_a_penalty_with_history_still_runs_eager(self):
        # LLM.generate / worker.py pass history, so the penalty is real there.
        sp = SamplingParams(**QWEN25)
        self.assertEqual(decode_graph_cohort(sp, [[1, 2]]), (False, None))
        sp = SamplingParams(temperature=0.7, frequency_penalty=0.5)
        self.assertEqual(decode_graph_cohort(sp, [[1]]), (False, None))

    def test_sampling_cohort_key(self):
        sp = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, min_p=0.05,
                            repetition_penalty=1.05)
        self.assertEqual(decode_graph_cohort(sp, None),
                         (False, (0.7, 0.8, 20, 0.05)))

    def test_default_greedy_unchanged(self):
        self.assertEqual(decode_graph_cohort(SamplingParams(temperature=0.0), None),
                         (True, None))

    def test_negative_temperature_never_forms_a_cohort(self):
        # The eager sampler guards scaling with `temperature > 0` and the
        # captured graph divides logits by the temperature, so a negative
        # temperature must run eager: a captured cohort would sample from
        # the sign-inverted distribution.
        sp = SamplingParams(temperature=-1.0, top_p=0.8, top_k=20)
        self.assertEqual(decode_graph_cohort(sp, None), (False, None))
        self.assertEqual(decode_graph_cohort(sp, [[1]]), (False, None))



@unittest.skipIf(torch is None, "needs torch")
class EagerSamplerAgreesTest(unittest.TestCase):
    """The premises: what the eager path would have produced is the argmax."""

    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.logits = torch.randn(4, 64, generator=g)
        self.argmax = self.logits.argmax(dim=-1)

    def test_greedy_ignores_top_p_top_k_min_p(self):
        sp = SamplingParams(temperature=0.0, top_p=0.1, top_k=1, min_p=0.9)
        tok, _ = Sampler.sample(self.logits, sp)
        self.assertTrue(torch.equal(tok, self.argmax))

    def test_penalty_without_history_is_not_applied(self):
        sp = SamplingParams(temperature=0.0, repetition_penalty=50.0)
        tok, _ = Sampler.sample(self.logits, sp, None)
        self.assertTrue(torch.equal(tok, self.argmax))
        # With history the same penalty does move the argmax, so the eager
        # path in that case is load-bearing.
        hist = [[int(t)] for t in self.argmax]
        tok, _ = Sampler.sample(self.logits, sp, hist)
        self.assertFalse(torch.equal(tok, self.argmax))


if __name__ == "__main__":
    unittest.main()
