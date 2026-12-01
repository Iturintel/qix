"""DeepSeek-V4.1 Engram: the n-gram hash ids, exactly as the reference computes them.

Engram adds a table lookup to the residual stream at two layers (1 and 14 on
V4.1-Flash). Each token looks up rows keyed by hashes of the 2-, 3- and 4-grams
ending at it. This module computes those row ids. The table lookup and the gate
that mixes the rows into the stream are model plan Phase 5's next step.

How a row id is computed (reference ``inference/engram.py``, ``NgramHashState``):

1. Every token id is mapped to a smaller "compressed" id. Tokens that normalise to
   the same text (" The", "the", "THE") get the same compressed id.
2. For each position, the compressed ids of the token and of its 3 predecessors
   are taken. A predecessor before the start of the sequence, or after a dead
   token (an image span), is replaced by the pad token's compressed id.
3. Each of the 4 ids is multiplied by a per-layer odd constant. The products are
   XOR-ed together one by one: after 2 ids that is the 2-gram hash, after 3 the
   3-gram hash, after 4 the 4-gram hash.
4. Each n-gram hash is reduced modulo 8 different primes, one per head. Each
   (n-gram, head) pair owns a disjoint row range of the layer's table, so its
   prime's offset is added.

A table has as many rows as the sum of its 24 primes. On V4.1-Flash that is
384,006,168 and 384,016,682, the ``engram_num_embeddings`` in ``config.json``. A
wrong prime, or primes in the wrong order, changes those sums, and
``EngramLayout.from_config`` refuses.

Part of the V4.1-Flash model port, Phase 5.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

if TYPE_CHECKING:
    import torch

    from tnd.models.deepseek_v41 import V41Config

__all__ = [
    "DEAD",
    "EngramLayout",
    "NgramHasher",
    "compressed_token_map",
    "hash_multipliers",
    "is_prime",
]

# A compressed id that takes no part in any n-gram (the reference caches image
# positions as -1). Look-back stops at it.
DEAD = -1

_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin; exact for every n below 3.3e24.

    The reference uses ``sympy.isprime``. This removes the sympy dependency; the
    table-size check in ``EngramLayout.from_config`` confirms the two agree.
    """
    if n < 2:
        return False
    for p in _MR_BASES:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in _MR_BASES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _next_unused_prime(start: int, seen: set[int]) -> int:
    """The smallest prime above ``start`` not already handed out (reference ``find_next_prime``)."""
    c = start + 1
    while not is_prime(c) or c in seen:
        c += 1
    return c


def hash_multipliers(layer_ids: Sequence[int], max_ngram_size: int,
                     compressed_vocab_size: int) -> np.ndarray:
    """One odd multiplier per (Engram layer, look-back), shape ``[layers, max_ngram_size]``.

    Drawn from NumPy's default generator seeded ``10007 * layer_id``, below
    ``(int64 max // compressed_vocab_size) // 2``, then made odd. That bound keeps
    ``compressed id * multiplier`` inside int64 (reference
    ``compute_hash_multipliers``).
    """
    if compressed_vocab_size <= 0:
        raise ValueError(f"compressed_vocab_size must be positive, got {compressed_vocab_size}")
    max_long = np.iinfo(np.int64).max
    bound = max(1, (max_long // compressed_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        g = np.random.default_rng(10007 * int(layer_id))
        v = g.integers(low=0, high=bound, size=(max_ngram_size,), dtype=np.int64)
        rows.append(v * 2 + 1)
    return np.stack(rows)


@dataclass(frozen=True)
class EngramLayout:
    """The bucket layout of the Engram tables.

    ``primes[layer][ngram][head]`` is the modulus of one (n-gram size, head) pair;
    n-gram index 0 is the 2-gram. ``offsets[layer]`` is where each pair's rows
    start, in (n-gram, head) order.
    """

    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]
    max_ngram_size: int
    n_heads: int
    head_dim: int
    primes: tuple[tuple[tuple[int, ...], ...], ...]

    @property
    def n_hash_cols(self) -> int:
        return (self.max_ngram_size - 1) * self.n_heads

    def offsets(self) -> np.ndarray:
        rows = []
        for per_layer in self.primes:
            flat = [p for per_ngram in per_layer for p in per_ngram]
            rows.append(np.cumsum([0, *flat[:-1]], dtype=np.int64))
        return np.stack(rows)

    @classmethod
    def from_config(cls, cfg: "V41Config") -> "EngramLayout | None":
        """Build the layout, or None when the config has no Engram layers.

        Raises ``ValueError`` when a table's row count is not the sum of its
        primes: that means the primes differ from the ones the tables were
        trained with, and every lookup would read the wrong rows.
        """
        layer_ids = tuple(cfg.engram_layer_ids)
        if not layer_ids:
            return None
        if len(cfg.engram_num_embeddings) != len(layer_ids):
            raise ValueError(
                f"engram_num_embeddings has {len(cfg.engram_num_embeddings)} entries for "
                f"{len(layer_ids)} Engram layers")
        if cfg.engram_max_ngram_size < 2 or cfg.engram_n_heads < 1:
            raise ValueError(
                f"Engram needs max_ngram_size >= 2 and n_heads >= 1, got "
                f"{cfg.engram_max_ngram_size} and {cfg.engram_n_heads}")
        seen: set[int] = set()
        primes = []
        for _ in layer_ids:
            per_layer = []
            for _ in range(cfg.engram_max_ngram_size - 1):
                cur = cfg.engram_vocab_size - 1
                heads = []
                for _ in range(cfg.engram_n_heads):
                    cur = _next_unused_prime(cur, seen)
                    seen.add(cur)
                    heads.append(cur)
                per_layer.append(tuple(heads))
            primes.append(tuple(per_layer))
        layout = cls(layer_ids=layer_ids,
                     num_embeddings=tuple(cfg.engram_num_embeddings),
                     max_ngram_size=cfg.engram_max_ngram_size,
                     n_heads=cfg.engram_n_heads,
                     head_dim=cfg.engram_head_dim,
                     primes=tuple(primes))
        for layer, per_layer, rows in zip(layer_ids, layout.primes, layout.num_embeddings):
            total = sum(p for per_ngram in per_layer for p in per_ngram)
            if total != rows:
                raise ValueError(
                    f"Engram layer {layer}: its {len(per_layer) * cfg.engram_n_heads} "
                    f"primes sum to {total:,} rows, the config says {rows:,}")
        return layout


def compressed_token_map(backend_tokenizer: Any, vocab_len: int) -> tuple[list[int], int]:
    """Map every token id to its compressed id (reference ``build_compressed_token_map``).

    ``backend_tokenizer`` is a ``tokenizers.Tokenizer`` (``tokenizer.backend_tokenizer``
    of a fast Hugging Face tokenizer); ``vocab_len`` is ``len(tokenizer)``, added
    tokens included. Each token is decoded alone and normalised: NFKC, NFD, accents
    stripped, lower case, runs of whitespace to one space, then trimmed. A token
    that is exactly one space survives as " ". A token that decodes to a partial
    UTF-8 byte sequence is keyed by its raw vocabulary string. Compressed ids are
    handed out in token-id order.

    Returns the map and the compressed vocabulary size. Every hash multiplier is
    derived from that size, so callers check it against the config.
    """
    from tokenizers import Regex, normalizers

    sentinel = ""
    norm = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    key_to_new: dict[str, int] = {}
    lookup = [0] * vocab_len
    for tid in range(vocab_len):
        text = backend_tokenizer.decode([tid], skip_special_tokens=False)
        if "�" in text:
            key = backend_tokenizer.id_to_token(tid)
        else:
            n = norm.normalize_str(text)
            key = n if n else text
        new = key_to_new.get(key)
        if new is None:
            new = len(key_to_new)
            key_to_new[key] = new
        lookup[tid] = new
    return lookup, len(key_to_new)


class NgramHasher:
    """Row ids of the Engram tables for a run of new tokens.

    State-free on purpose. A row id at position p depends only on the compressed
    ids at p-3..p, so the caller passes the up-to-3 ids before the first new token
    together with the new ones. Nothing is carried between calls, so the prefix
    cache needs no Engram state: the block's token ids already determine it.
    """

    def __init__(self, layout: EngramLayout, token_map: Sequence[int],
                 pad_token_id: int, compressed_vocab_size: int, device: Any = None):
        import torch

        if not 0 <= pad_token_id < len(token_map):
            raise ValueError(f"engram pad token id {pad_token_id} is outside the "
                             f"{len(token_map)}-entry token map")
        self.layout = layout
        self.lookback = layout.max_ngram_size - 1
        self.token_map = torch.as_tensor(np.asarray(token_map, dtype=np.int64), device=device)
        self.pad = int(token_map[pad_token_id])
        self.multipliers = torch.as_tensor(
            hash_multipliers(layout.layer_ids, layout.max_ngram_size, compressed_vocab_size),
            device=device)
        # [layers, n-gram sizes - 1, heads] and [layers, cols]
        self.primes = torch.as_tensor(np.asarray(layout.primes, dtype=np.int64), device=device)
        self.offsets = torch.as_tensor(layout.offsets(), device=device)

    def compress(self, token_ids: "torch.Tensor", check: bool = True) -> "torch.Tensor":
        """Token ids to compressed ids. Raises on an id outside the vocabulary.

        ``check=False`` (the paged decode road, whose ids come from TND's own sampler)
        reads nothing back from the GPU: the ids are clamped into the vocabulary
        instead of checked."""
        import torch

        ids = token_ids.to(torch.int64)
        if not check:
            return self.token_map[ids.clamp(0, self.token_map.numel() - 1)]
        if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= self.token_map.numel()):
            raise ValueError(f"token id outside the {self.token_map.numel()}-entry vocabulary")
        return self.token_map[ids]

    def hash_ids(self, compressed: "torch.Tensor", start_pos: "torch.Tensor | int") -> "torch.Tensor":
        """Row ids for the last ``L`` positions of ``compressed``.

        ``compressed``: ``[B, lookback + L]`` int64. The first ``lookback`` columns
        are the compressed ids of the tokens just before the first new token; a
        column whose position is before the sequence start is ignored, whatever
        it holds. ``DEAD`` marks a token no n-gram may cross.
        ``start_pos``: the position of the first new token, an int or ``[B]``.

        Returns ``[B, L, n_engram_layers, (max_ngram_size - 1) * n_heads]`` int64,
        offsets added, ready to index the tables.
        """
        import torch

        if compressed.dim() != 2 or compressed.size(1) <= self.lookback:
            raise ValueError(f"compressed must be [B, {self.lookback} + L] with L >= 1, "
                             f"got {tuple(compressed.shape)}")
        B, T = compressed.shape
        L = T - self.lookback
        dev = compressed.device
        start = torch.as_tensor(start_pos, dtype=torch.int64, device=dev).reshape(-1, 1)
        positions = (start + torch.arange(L, device=dev)).expand(B, L)
        cols = torch.arange(self.lookback, T, device=dev)
        blocked = torch.zeros(B, L, dtype=torch.bool, device=dev)
        tokens = []
        for shift in range(self.layout.max_ngram_size):
            src = compressed[:, cols - shift]
            blocked = blocked | (positions < shift) | (src == DEAD)
            tokens.append(torch.where(blocked, torch.full_like(src, self.pad), src))
        tok = torch.stack(tokens, dim=-1)                      # [B, L, max_ngram]
        products = tok.unsqueeze(2) * self.multipliers         # [B, L, layers, max_ngram]
        rolling = products[..., 0]
        out = []
        for i in range(1, self.layout.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            out.append(torch.remainder(rolling.unsqueeze(-1), self.primes[:, i - 1]))
        return torch.cat(out, dim=-1) + self.offsets
