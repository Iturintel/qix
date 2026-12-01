"""The DeepSeek-V4.1 reference model as a CPU oracle, and TND's V4.1 code against it.

``tests/reference/deepseek_v41`` holds the reference ``model.py`` and ``engram.py``
unchanged. A torch ``kernel.py`` built from TND's ops replaces the tilelang one
(see that folder's README). These tests build the reference from its own classes,
on a CPU, and compare TND with it:

1. The vendored files are byte-identical to upstream commit ``2cba9e4``.
2. ``tnd.models.deepseek_v41.layer_roles`` equals the attributes of the
   reference's own ``Attention`` / ``Indexer`` / ``Block`` objects. This runs on a
   small model and on the real 43-layer layout of V4.1-Flash, at tiny widths.
3. ``tnd.models.deepseek_v41_engram.NgramHasher`` equals the reference model's
   ``engram_hash`` over a prefill and decode steps.
4. The oracle runs prefill, decode and DSpark drafting on a CPU, deterministically
   at temperature 0.

    python3 -m pytest tests/test_deepseek_v41_reference_oracle.py -v
"""
from __future__ import annotations

import hashlib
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

_PINNED = {
    "model.py": "4e9ae23620edc8028ccc5d5fef552ab7fdc7dcd6f79608754fe9f67644056f65",
    "engram.py": "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897",
}


class VendoredFilesAreUpstream(unittest.TestCase):
    def test_sha256(self):
        from deepseek_v41_reference import REF_DIR
        for name, want in _PINNED.items():
            with open(os.path.join(REF_DIR, name), "rb") as fh:
                self.assertEqual(hashlib.sha256(fh.read()).hexdigest(), want, name)


@unittest.skipIf(torch is None, "torch not installed")
class RolesEqualTheReferenceModules(unittest.TestCase):
    def _compare(self, over: dict):
        from tnd.models.deepseek_v41 import V41Config, layer_roles
        from deepseek_v41_reference import tiny_hf_config, tiny_reference

        _, args, tr = tiny_reference(**over)
        roles = layer_roles(V41Config.from_dict(tiny_hf_config(**over)))
        self.assertEqual(len(roles), args.n_layers + args.n_mtp_layers)
        for i, layer in enumerate(tr.layers):
            r, a = roles[i], layer.attn
            self.assertEqual(a.compress_ratio, r.ratio, i)
            self.assertEqual(a.is_kv_source, r.kv_source, i)
            self.assertEqual(a.is_index_source, r.index_source, i)
            if a.indexer is not None:
                self.assertEqual(a.indexer.owns_k, r.index_keys_from == i, i)
                self.assertEqual(a.indexer.is_candidate_source, r.candidate_source, i)
                self.assertEqual(a.indexer.uses_candidates, r.uses_candidates, i)
            else:
                self.assertFalse(r.candidate_source or r.uses_candidates, i)
            self.assertEqual(layer.engram is not None, r.engram, i)
        for j, stage in enumerate(tr.mtp):
            r = roles[args.n_layers + j]
            self.assertTrue(r.is_draft)
            self.assertEqual(stage.attn.compress_ratio, 0)
            self.assertIsNone(r.kv_from)

    def test_small_model(self):
        self._compare({})

    def test_the_real_layout_at_tiny_width(self):
        with open(os.path.join(_HERE, "fixtures", "deepseek_v41", "config.json")) as fh:
            t = json.load(fh)["text_config"]
        over = dict(n_layers=40, n_mtp_layers=3, compress_ratios=tuple(t["compress_ratios"]),
                    kv_source_layers=tuple(t["kv_source_layer_ids"]),
                    index_source_layers=tuple(t["index_source_layer_ids"]),
                    candidate_source_layer=t["candidate_source_layer_id"],
                    engram_layer_ids=(1, 14), engram_num_embeddings=(420, 452),
                    dspark_target_layer_ids=(37, 38, 39), dim=64, moe_inter_dim=32,
                    n_routed_experts=4, dspark_n_routed_experts=4, q_lora_rank=32,
                    o_lora_rank=16, max_seq_len=64, max_batch_size=1)
        self._compare(over)


@unittest.skipIf(torch is None, "torch not installed")
class EngramHashEqualsTheReferenceModel(unittest.TestCase):
    def test_prefill_then_decode(self):
        from tnd.models.deepseek_v41 import V41Config
        from tnd.models.deepseek_v41_engram import EngramLayout, NgramHasher
        from deepseek_v41_reference import tiny_hf_config, tiny_reference

        _, args, tr = tiny_reference()
        cfg = V41Config.from_dict(tiny_hf_config())
        h = NgramHasher(EngramLayout.from_config(cfg), list(range(args.vocab_size)),
                        args.engram_pad_id, args.engram_compressed_vocab_size)
        x = torch.randint(0, args.vocab_size, (2, 30), generator=torch.Generator().manual_seed(5))
        K = h.lookback
        with torch.inference_mode():
            ref = tr.engram_hash(x[:, :24], 0)
            mine = h.hash_ids(torch.cat([torch.zeros(2, K, dtype=torch.int64), x[:, :24]], 1), 0)
            self.assertTrue(torch.equal(ref, mine))
            for p in range(24, 30):
                ref = tr.engram_hash(x[:, p:p + 1], p)
                mine = h.hash_ids(x[:, p - K:p + 1], p)
                self.assertTrue(torch.equal(ref, mine), p)


@unittest.skipIf(torch is None, "torch not installed")
class TheOracleRuns(unittest.TestCase):
    def _generate(self):
        from deepseek_v41_reference import tiny_reference

        _, args, tr = tiny_reference()
        x = torch.randint(0, args.vocab_size, (2, 40), generator=torch.Generator().manual_seed(3))
        toks, drafts = [], None
        with torch.inference_mode():
            out, logits, mh = tr(x, 0)
            self.assertTrue(torch.isfinite(logits).all())
            self.assertIsNone(tr.forward_spec(out, mh, 0))  # prefill only seeds the draft window
            # The reference's own order (model.py __main__): run decode step p,
            # then draft from that step's main hidden state.
            for p in range(40, 46):
                toks.append(out)
                out, logits, mh = tr(out.unsqueeze(1), p)
                self.assertTrue(torch.isfinite(logits).all(), p)
                drafts = tr.forward_spec(out, mh, p)
        return torch.stack(toks, 1), drafts, args

    def test_prefill_decode_and_drafting(self):
        toks, drafts, args = self._generate()
        self.assertEqual(tuple(toks.shape), (2, 6))
        ids, logits, conf = drafts
        self.assertEqual(tuple(ids.shape), (2, args.dspark_block_size + 1))
        self.assertEqual(tuple(logits.shape), (2, args.dspark_block_size, args.vocab_size))
        self.assertEqual(tuple(conf.shape), (2, args.dspark_block_size))

    def test_deterministic_at_temperature_zero(self):
        a, _, _ = self._generate()
        b, _, _ = self._generate()
        self.assertTrue(torch.equal(a, b))


@unittest.skipIf(torch is None, "torch not installed")
class GateEqualsTheReference(unittest.TestCase):
    """TND's torch `V4Gate` against the reference `Gate` at V4.1's 384 experts,
    top-6, route scale 1.5: same experts per token, same weights."""

    def test_384_experts_top6(self):
        from deepseek_v41_reference import tiny_reference
        from tnd.models.deepseek_v4_moe import V4Gate

        model, args, _ = tiny_reference()
        args = model.ModelArgs(**{**args.__dict__, "n_routed_experts": 384,
                                  "n_activated_experts": 6, "route_scale": 1.5})
        g = torch.Generator().manual_seed(4)
        ref = model.Gate(0, args)
        mine = V4Gate(0, args.dim, 384, 6, args.vocab_size, num_hash_layers=0,
                      route_scale=1.5, dtype=torch.float32)
        with torch.no_grad():
            w = torch.randn(384, args.dim, generator=g) * 0.05
            bias = torch.randn(384, generator=g) * 0.1
            ref.weight.copy_(w.to(ref.weight.dtype))
            ref.bias.copy_(bias)
            mine.weight.copy_(ref.weight.float())
            mine.bias.copy_(bias)
            x = torch.randn(32, args.dim, generator=g).to(torch.bfloat16)
            w_ref, i_ref = ref(x)
            w_mine, i_mine = mine(x)
        for r in range(32):
            self.assertEqual(sorted(i_mine[r].tolist()), sorted(i_ref[r].tolist()), r)
            want = dict(zip(i_ref[r].tolist(), w_ref[r].tolist()))
            for e, wv in zip(i_mine[r].tolist(), w_mine[r].tolist()):
                self.assertAlmostEqual(wv, want[e], delta=1e-5 * (1 + abs(want[e])))


@unittest.skipIf(torch is None, "torch not installed")
class EngramLayerEqualsTheReference(unittest.TestCase):
    """`tnd.models.deepseek_v41_layers.V41Engram` against the reference `Engram`:
    weights copied by name (strict), random per-row-group scales, a token mask,
    and a table split over 4 row shards."""

    def setUp(self):
        from deepseek_v41_reference import tiny_reference
        from tnd.models.deepseek_v41_layers import V41Engram

        _, self.args, self.tr = tiny_reference()
        self.ref = self.tr.layers[1].engram
        g = torch.Generator().manual_seed(8)
        with torch.no_grad():
            e = torch.randint(120, 134, self.ref.embed.scale.shape, generator=g)
            self.ref.embed.scale.copy_(e.to(torch.uint8).view(torch.float8_e8m0fnu))
        self.n_cols = (self.args.engram_max_ngram_size - 1) * self.args.engram_n_heads

        def build(shard=(0, 1)):
            m = V41Engram(self.args.dim, self.args.hc_mult, self.ref.embed.num_embeddings,
                          self.n_cols, self.args.engram_head_dim, self.args.norm_eps, shard=shard)
            return m

        self.build = build
        self.ids = torch.randint(0, self.args.vocab_size, (2, 12), generator=g)
        with torch.inference_mode():
            self.hash = self.tr.engram_hash(self.ids, 0)[:, :, 0, :].clone()
        self.x = (torch.randn(2, 12, self.args.hc_mult, self.args.dim, generator=g)).to(torch.bfloat16)
        self.mask = torch.ones(2, 12, dtype=torch.bool)
        self.mask[0, 3:6] = False

    def test_whole_table(self):
        mine = self.build()
        mine.load_state_dict(self.ref.state_dict(), strict=True)
        with torch.inference_mode():
            want = self.ref(self.x, self.hash, self.mask)
            got = mine(self.x, self.hash, self.mask)
        self.assertTrue(torch.equal(got, want))
        self.assertTrue(torch.equal(got[0, 3:6], self.x[0, 3:6]), "a masked token changed")

    def test_four_row_shards_sum_to_the_whole_table(self):
        full = self.ref.state_dict()
        shards = []
        for r in range(4):
            m = self.build((r, 4))
            sd = dict(full)
            lo, hi = m.embed.lo, min(m.embed.hi, m.embed.num_embeddings)
            w = torch.zeros(m.embed.part, self.args.engram_head_dim, dtype=torch.float8_e4m3fn)
            s = torch.ones(m.embed.part, self.args.engram_head_dim // 32).to(torch.float8_e8m0fnu)
            w[: hi - lo] = full["embed.weight"][lo:hi]
            s[: hi - lo] = full["embed.scale"][lo:hi]
            sd["embed.weight"], sd["embed.scale"] = w, s
            m.load_state_dict(sd, strict=True)
            shards.append(m)

        def all_reduce(_v):
            return sum(sh.embed(self.hash) for sh in shards)

        with torch.inference_mode():
            want = self.ref(self.x, self.hash, self.mask)
            got = [sh(self.x, self.hash, self.mask, reduce=all_reduce) for sh in shards]
        for r, g in enumerate(got):
            self.assertTrue(torch.equal(g, want), f"shard {r}")

    def test_a_shard_without_reduce_is_refused(self):
        with self.assertRaises(ValueError):
            self.build((1, 4))(self.x, self.hash)


@unittest.skipIf(torch is None, "torch not installed")
class CompressorEqualsTheReference(unittest.TestCase):
    """`V41Compressor` (stateless: the caller keeps the partial group) against the
    reference `Compressor` (stateful), over a prefill whose length is not a whole
    number of groups followed by decode steps. Ratio 2 is layer 1 of the small
    model, ratio 1 is layer 3."""

    def _run(self, layer: int):
        from deepseek_v41_reference import tiny_reference
        from tnd.models.deepseek_v41_layers import V41Compressor

        _, args, tr = tiny_reference()
        ref = tr.layers[layer].attn.compressor
        ratio = ref.compress_ratio
        mine = V41Compressor(args.dim, args.head_dim, ratio, args.norm_eps)
        mine.load_state_dict(ref.state_dict(), strict=True)
        g = torch.Generator().manual_seed(11 + layer)
        x = (torch.randn(2, 12, args.dim, generator=g)).to(torch.bfloat16)
        pre = 7                                           # 3 groups of 2 + 1 left over
        with torch.inference_mode():
            want = [ref(x[:, :pre], 0)] + [ref(x[:, p:p + 1], p) for p in range(pre, 12)]
            kv, score = mine.project(x)
            got = []
            whole = pre - pre % ratio
            got.append(mine.pool(kv[:, :whole], None if score is None else score[:, :whole],
                                 x.dtype))
            for p in range(pre, 12):
                if (p + 1) % ratio:
                    got.append(None)                      # the group is still filling
                    continue
                lo = p + 1 - ratio
                got.append(mine.pool(kv[:, lo:p + 1],
                                     None if score is None else score[:, lo:p + 1], x.dtype))
        self.assertEqual(len(got), len(want))
        for i, (a, b) in enumerate(zip(got, want)):
            if b is None:
                self.assertIsNone(a, i)
            else:
                self.assertTrue(torch.equal(a, b), f"call {i}")

    def test_ratio_two(self):
        self._run(1)

    def test_ratio_one(self):
        self._run(3)

    def test_a_partial_group_is_refused(self):
        from tnd.models.deepseek_v41_layers import V41Compressor
        c = V41Compressor(16, 32, 2, 1e-20)
        kv, score = c.project(torch.randn(3, 16))
        with self.assertRaises(ValueError):
            c.pool(kv, score, torch.bfloat16)


@unittest.skipIf(torch is None, "torch not installed")
class CandidateBlocksEqualTheReference(unittest.TestCase):
    def test_prefill_and_decode(self):
        from deepseek_v41_reference import load_reference
        from tnd.models.deepseek_v41_layers import select_candidate_blocks

        ref = load_reference().select_candidate_blocks
        g = torch.Generator().manual_seed(12)
        S, n, bs, k = 23, 23, 4, 3
        logits = torch.randn(2, S, n, generator=g)
        lens = (torch.arange(1, S + 1) // 1).unsqueeze(-1)            # ratio 1
        logits = logits.masked_fill(torch.arange(n) >= lens, float("-inf"))
        self.assertTrue(torch.equal(select_candidate_blocks(logits, lens, k, bs),
                                    ref(logits, lens, k, bs)))
        dec = torch.randn(2, 1, 40, generator=g)
        dec[..., 37:] = float("-inf")
        self.assertTrue(torch.equal(select_candidate_blocks(dec, 37, k, bs),
                                    ref(dec, 37, k, bs)))
        # fewer reachable blocks than topk_blocks: the -inf picks are dropped
        few = torch.full((1, 1, 12), float("-inf"))
        few[..., :3] = 1.0
        got = select_candidate_blocks(few, 3, 5, 4)
        self.assertTrue(torch.equal(got, ref(few, 3, 5, 4)))
        self.assertEqual(int(got.sum()), 4)


@unittest.skipIf(torch is None, "torch not installed")
class IndexerEqualsTheReference(unittest.TestCase):
    """`V41Indexer` against the reference `Indexer` in its three roles, over a
    20-token prefill and one decode step:

    - layer 1: ratio 2, owns its keys, plain top-k;
    - layer 3: ratio 1, owns its keys, picks the candidate blocks;
    - layer 5: ratio 1, reads layer 3's keys, picks inside layer 3's candidates.

    Compared: the keys each owner publishes, layer 3's candidate mask, and every
    layer's selected entries."""

    def test_three_roles_prefill_then_decode(self):
        from deepseek_v41_reference import load_reference, tiny_reference
        from tnd.models.deepseek_v41_layers import (
            V41Indexer, prefill_visibility, select_candidate_blocks)

        model, args, tr = tiny_reference()
        shared = model.shared_attn
        g = torch.Generator().manual_seed(13)
        B, S, off = 2, 20, 20
        x = torch.randn(B, S + 1, args.dim, generator=g).to(torch.bfloat16)
        qr = torch.randn(B, S + 1, args.q_lora_rank, generator=g).to(torch.bfloat16)
        mine, freqs = {}, {}
        for L in (1, 3, 5):
            a = tr.layers[L].attn
            a.indexer.freqs_cis = a.freqs_cis
            freqs[L] = a.freqs_cis
            m = V41Indexer(args.dim, args.q_lora_rank, args.head_dim, args.index_n_heads,
                           args.index_head_dim, args.rope_head_dim, a.indexer.owns_k,
                           args.norm_eps)
            m.load_state_dict(a.indexer.state_dict(), strict=False)
            missing = set(a.indexer.state_dict()) - set(m.state_dict())
            self.assertEqual(missing, set(), "a reference parameter has no TND counterpart")
            mine[L] = m
        lat = {1: torch.randn(B, S // 2, args.head_dim, generator=g).to(torch.bfloat16),
               3: torch.randn(B, S + 1, args.head_dim, generator=g).to(torch.bfloat16)}

        with torch.inference_mode():
            # ---- prefill, positions 0..S-1
            want = {}
            for L in (1, 3, 5):
                latent = {1: lat[1], 3: lat[3][:, :S], 5: None}[L]
                want[L] = tr.layers[L].attn.indexer(x[:, :S], qr[:, :S], latent, 0, off)
                if L == 3:
                    want_cand = shared.candidates.clone()
                    k3_ref = shared.index_k[:B, :S].clone()
                if L == 1:
                    k1_ref = shared.index_k[:B, : S // 2].clone()

            k1 = mine[1].keys(lat[1], freqs[1][: S - S % 2 : 2])
            k3 = mine[3].keys(lat[3][:, :S], freqs[3][:S])
            self.assertTrue(torch.equal(k1, k1_ref), "layer 1 keys")
            self.assertTrue(torch.equal(k3, k3_ref), "layer 3 keys")

            lens2, hid2 = prefill_visibility(S, 2)
            s1 = mine[1].scores(x[:, :S], qr[:, :S], freqs[1][:S], k1).masked_fill(hid2, float("-inf"))
            got1 = V41Indexer.select(s1, lens2, args.index_topk, S // 2, off)
            self.assertTrue(torch.equal(got1, want[1]), "layer 1 selection")

            lens1, hid1 = prefill_visibility(S, 1)
            s3 = mine[3].scores(x[:, :S], qr[:, :S], freqs[3][:S], k3).masked_fill(hid1, float("-inf"))
            cand = select_candidate_blocks(s3, lens1, args.candidate_topk_blocks,
                                           args.candidate_block_size)
            self.assertTrue(torch.equal(cand, want_cand), "layer 3 candidates")
            self.assertTrue(torch.equal(V41Indexer.select(s3, lens1, args.index_topk, S, off),
                                        want[3]), "layer 3 selection")
            s5 = mine[5].scores(x[:, :S], qr[:, :S], freqs[5][:S], k3).masked_fill(hid1, float("-inf"))
            s5 = s5.masked_fill(~cand, float("-inf"))
            self.assertTrue(torch.equal(V41Indexer.select(s5, lens1, args.index_topk, S, off),
                                        want[5]), "layer 5 selection")

            # ---- decode, position S (ratio 1 layers: a new entry every step)
            want3 = tr.layers[3].attn.indexer(x[:, S:], qr[:, S:], lat[3][:, S:], S, off)
            want_cand = shared.candidates.clone()
            want5 = tr.layers[5].attn.indexer(x[:, S:], qr[:, S:], None, S, off)
            k3 = torch.cat([k3, mine[3].keys(lat[3][:, S:], freqs[3][S:S + 1])], dim=1)
            s3 = mine[3].scores(x[:, S:], qr[:, S:], freqs[3][S:S + 1], k3)
            cand = select_candidate_blocks(s3, S + 1, args.candidate_topk_blocks,
                                           args.candidate_block_size)
            self.assertTrue(torch.equal(cand, want_cand), "decode candidates")
            self.assertTrue(torch.equal(V41Indexer.select(s3, S + 1, args.index_topk, S + 1, off),
                                        want3), "decode layer 3")
            s5 = mine[5].scores(x[:, S:], qr[:, S:], freqs[5][S:S + 1], k3).masked_fill(
                ~cand, float("-inf"))
            self.assertTrue(torch.equal(V41Indexer.select(s5, S + 1, args.index_topk, S + 1, off),
                                        want5), "decode layer 5")

    def test_a_reader_has_no_keys(self):
        from tnd.models.deepseek_v41_layers import V41Indexer
        m = V41Indexer(64, 32, 64, 4, 32, 16, owns_keys=False, eps=1e-20)
        with self.assertRaises(RuntimeError):
            m.keys(torch.zeros(1, 2, 64), torch.ones(2, 8, dtype=torch.complex64))


if __name__ == "__main__":
    unittest.main()
