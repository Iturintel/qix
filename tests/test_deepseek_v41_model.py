"""TND's DeepSeek-V4.1 model (``tnd.models.deepseek_v41_model.V41Model``) against
DeepSeek's reference, end to end on a CPU.

The reference is the vendored, unmodified ``model.py`` (see
``tests/deepseek_v41_reference.py``). Weights are copied by name from the reference
into TND's model, so these tests also check that the two trees name every
parameter the same way.

ONE KNOWN DIFFERENCE, deliberate. In the reference's ``Indexer.forward``, a layer
that owns its index keys publishes them to the shared slot only when its
compressor produced a new entry (``if self.owns_k and latent is not None``). On a
decode step where a ratio-2 group is still filling there is no new entry. The layer
then scores its queries against whatever keys the slot last held: the ratio-1
layer's, from the previous step. On V4.1-Flash, that means layers 2, 8 and 14 score
against layer 20's keys on every other decode step. The reference's own comments
say an owner reads its own cache, and TND does that. ``test_the_reference_reads_
another_layers_keys`` pins the reference's behaviour. The decode test corrects that
one line with a wrapper, leaving the vendored file unchanged, and then requires
equality.

    python3 -m pytest tests/test_deepseek_v41_model.py -v
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def _pair(**over):
    """(reference module, reference args, reference model, TND model), same weights."""
    from deepseek_v41_reference import tiny_hf_config, tiny_reference
    from tnd.models.deepseek_v41 import V41Config
    from tnd.models.deepseek_v41_engram import EngramLayout, NgramHasher
    from tnd.models.deepseek_v41_model import V41Model

    model, args, tr = tiny_reference(**over)
    cfg = V41Config.from_dict(tiny_hf_config(**over))
    hasher = NgramHasher(EngramLayout.from_config(cfg), list(range(args.vocab_size)),
                         args.engram_pad_id, args.engram_compressed_vocab_size)
    mine = V41Model(cfg, hasher, args.max_batch_size, args.max_seq_len)
    res = mine.load_state_dict(tr.state_dict(), strict=False)
    assert res.missing_keys == [], res.missing_keys
    assert all(k.startswith("mtp.") for k in res.unexpected_keys), res.unexpected_keys
    return model, args, tr, mine


@contextlib.contextmanager
def _owners_read_their_own_keys(model):
    """The reference with the one line corrected: an owning indexer publishes its
    own key cache even on a step that adds no entry."""
    orig = model.Indexer.forward

    def fixed(self, x, qr, latent, start_pos, offset):
        if self.owns_k and latent is None:
            model.shared_attn.index_k = self.k_cache
        return orig(self, x, qr, latent, start_pos, offset)

    model.Indexer.forward = fixed
    try:
        yield
    finally:
        model.Indexer.forward = orig


@unittest.skipIf(torch is None, "torch not installed")
class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.model, self.args, self.tr, self.mine = _pair()
        self.x = torch.randint(0, self.args.vocab_size, (2, 40),
                               generator=torch.Generator().manual_seed(3))

    def test_prefill_equals_the_reference(self):
        with torch.inference_mode():
            _, want, _ = self.tr(self.x, 0)
            got = self.mine(self.x, 0)
        self.assertTrue(torch.equal(got, want))

    def test_decode_equals_the_reference_with_owner_keys_corrected(self):
        with _owners_read_their_own_keys(self.model), torch.inference_mode():
            tok, want, _ = self.tr(self.x, 0)
            self.assertTrue(torch.equal(self.mine(self.x, 0), want))
            for p in range(40, 60):
                nxt, want, _ = self.tr(tok.unsqueeze(1), p)
                got = self.mine(tok.unsqueeze(1), p)
                self.assertTrue(torch.equal(got, want), f"decode position {p}")
                tok = nxt

    def test_the_reference_reads_another_layers_keys(self):
        """Layer 1 (ratio 2, owns its keys) at decode position 40, where its group
        is still filling: the reference's selection equals scoring against layer
        3's keys, not layer 1's own."""
        from tnd.models.deepseek_v41_layers import V41Indexer
        cap = {}
        attn = self.tr.layers[1].attn
        orig = attn._compress_topk_idxs

        def spy(x, qr, latent, start, off, clen):
            out = orig(x, qr, latent, start, off, clen)
            cap.update(sel=out.clone(), x=x.clone(), qr=qr.clone())
            return out

        attn._compress_topk_idxs = spy
        with torch.inference_mode():
            tok, _, _ = self.tr(self.x, 0)
            self.mine(self.x, 0)
            self.tr(tok.unsqueeze(1), 40)
        ix, f = self.mine.layers[1].attn.indexer, self.mine.freqs_compressed[40:41]
        with torch.inference_mode():
            wrong = V41Indexer.select(ix.scores(cap["x"], cap["qr"], f, self.mine.keys[3][:2, :20]),
                                      20, self.args.index_topk, 20, self.args.window_size)
            own = V41Indexer.select(ix.scores(cap["x"], cap["qr"], f, self.mine.keys[1][:2, :20]),
                                    20, self.args.index_topk, 20, self.args.window_size)
        self.assertTrue(torch.equal(wrong, cap["sel"]))
        self.assertFalse(torch.equal(own, cap["sel"]))


@unittest.skipIf(torch is None, "torch not installed")
class CheckpointCoversTheTndTree(unittest.TestCase):
    """`deepseek_v41_loader.coverage` against TND's own V4.1 tree on the real
    43-layer layout (tiny widths): every parameter is a checkpoint key. The only
    checkpoint keys without a destination are the DSpark draft stages (`mtp.*`),
    which this tree does not build yet."""

    def test_real_layout(self):
        from test_deepseek_v41_loader import _checkpoint_keys
        from tnd.models.deepseek_v41 import V41Config
        from tnd.models.deepseek_v41_engram import (
            EngramLayout, NgramHasher, _next_unused_prime)
        from tnd.models.deepseek_v41_loader import SKIP_VISION, SKIP_VL_BIAS, coverage
        from tnd.models.deepseek_v41_model import V41Model

        with open(os.path.join(_HERE, "fixtures", "deepseek_v41", "config.json")) as fh:
            raw = json.load(fh)
        t = raw["text_config"]
        # Tiny Engram tables whose row counts are the sums of their primes.
        seen, rows = set(), []
        for _ in t["engram_layer_ids"]:
            total = 0
            for _ in range(t["engram_max_ngram_size"] - 1):
                cur = 99
                for _ in range(t["engram_n_heads"]):
                    cur = _next_unused_prime(cur, seen)
                    seen.add(cur)
                    total += cur
            rows.append(total)
        t.update(hidden_size=64, moe_intermediate_size=32, q_lora_rank=32, o_lora_rank=16,
                 head_dim=64, qk_rope_head_dim=16, index_head_dim=32, index_n_heads=4,
                 num_attention_heads=4, engram_vocab_size=100, engram_head_dim=32,
                 engram_num_embeddings=rows, vocab_size=512, engram_compressed_vocab_size=512)
        cfg = V41Config.from_dict(raw)
        hasher = NgramHasher(EngramLayout.from_config(cfg), list(range(512)), 2, 512)
        tree = V41Model(cfg, hasher, max_batch_size=1, max_seq_len=64)
        rep = coverage(_checkpoint_keys(), (n for n, _ in tree.named_parameters()))
        self.assertEqual(rep["unfilled"], [])
        self.assertTrue(rep["unmapped"])
        self.assertTrue(all(k.startswith("mtp.") for k in rep["unmapped"]), rep["unmapped"][:5])
        self.assertEqual(rep["skipped"], {SKIP_VISION: 266, SKIP_VL_BIAS: 43})


if __name__ == "__main__":
    unittest.main()
