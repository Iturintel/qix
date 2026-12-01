"""The ``consistent`` dummy V4 (`make_dummy_v4.py --preset consistent`): a program written
into the weights of a DeepSeek-V4 checkpoint. The model is a table-driven machine over K
symbols whose next token is an exact, discrete function of the context, and the MTP block
computes the easy part of that function. Designed 2026-11-22 (the seeded salt of every
choice is the string "fable", the name it was designed under).

`ProgramValues` (end of this file) is what the builder calls: the `Program` values with the
hidden coordinates, the experts, the expert neurons and the attention heads moved by seeded
permutations (`Scramble`), and small seeded noise on every head row.

TERMS. A *register* is K coordinates of the residual stream that hold a one-hot symbol (or
nothing: the *empty* symbol, written K). ``ONE`` is one coordinate that is 1 on every row.
A *tap* is an attention head that copies one register from one other row, chosen by
position alone (RoPE). A *table* is a lookup ``out = T[rho][b]`` of two registers, computed
by the MoE: the experts are picked by ``rho`` (through ``tid2eid`` in a hash-routed layer,
through the router's weight in a score-routed one) and one neuron per (rho, b) pair fires.

THE MACHINE (`Machine` runs it in plain Python; `Program` writes it as weights). At position p,
with ``X`` the class of the token (its index among the live tokens, else a hash of its id):

  layer 0 (window)      A1 = X@(p-1), A2 = X@(p-2)
                        V  = Te[X][A2]          S1  = T1[X][A1]
  layer 1 (window)      B1 = S1@(p-3), B2 = S1@(p-far)
                        S2 = T2[X][B1]          S2f = T2f[X][B2]
  layer 2 (ratio 4)     C  = S2 @ a 4-block chosen by S1 (an address), Cw = S2f@(p-7)
                        S3 = T3[X][C]           S3b = T3b[X][Cw]
  layer 3 (ratio 128)   Dk = S3 @ the newest complete 128-block, Dw = S3b@(p-11)
                        M  = T4[S3][Dk]         Q   = T4b[S3b][Dw]
  layer 4 (ratio 4)     E  = M @ an address chosen by Q: most of Q's values name the n-th
                             newest complete 4-block, the others a window row
                        token = OUT[V][E]

A compressed entry of a block holds the registers of ONE row of it, chosen by the gate:
the block's last row, or (when that row's class has z = 0 and the alternative's has z = 1)
the previous block's last row (ratio 4) / row 63 of the block (ratio 128).

``OUT[v][e]`` is ``v`` itself on a chosen share ``accept`` of its cells (the *easy* cells),
another live token on the rest, EOS on ``eos_cells`` of those. The MTP block computes
``Te[class of the next token][X@(p-1)]``, which is the next position's ``V``: its draft is
right exactly on the easy cells.

See `Program` for how each piece becomes weights and why the margins are wide.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re

import torch

import dummy_v4_kern as kern

# The designed RoPE query patterns (`dummy_v4_kern.design`), checked in so the bytes do not
# depend on an L-BFGS run (fp64, but its path may differ across torch versions).
KERNEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dummy_v4_kernels")

# The context cap of the default build: the longest context its two length-dependent RoPE
# patterns (``nth`` and ``recent``, `Program.kernel_problem`) are designed for. A build's
# config.json carries its cap as max_position_embeddings (`make_dummy_v4.consistent`, its
# ``--max-ctx``), so an engine refuses a longer request, and `Program` reads the cap back from
# there. The caps a build may take are the ones whose two patterns are checked in
# (`supported_caps`); another cap needs `--regenerate-kernels --max-ctx N` and its margins read.
MAX_CTX = 32768
HEAD_DIM = 512
# The checked-in files of the two length-dependent patterns: ``r4-nth-...-ctxN.json`` and
# ``r128-recent-...-ctxN.json``.
_CAP_FILE = re.compile(r"^r(4-nth|128-recent)-.*-ctx(\d+)\.json$")


def supported_caps(cache_dir: str = KERNEL_DIR) -> list:
    """The context caps a consistent build may take: every N for which both length-dependent
    patterns (``r4-nth-...-ctxN`` and ``r128-recent-...-ctxN``) are checked in. The files are
    the one list; nothing else names the caps."""
    found = {}
    for name in os.listdir(cache_dir):
        if m := _CAP_FILE.match(name):
            found.setdefault(int(m.group(2)), set()).add(m.group(1))
    return sorted(n for n, kinds in found.items() if kinds == {"4-nth", "128-recent"})


def check_cap(max_ctx: int, cache_dir: str = KERNEL_DIR) -> None:
    """Refuse a context cap whose RoPE patterns are not checked in, naming the ones that are
    and the command that designs another."""
    caps = supported_caps(cache_dir)
    if max_ctx not in caps:
        raise ValueError(
            f"context cap (max_position_embeddings) {max_ctx}: the RoPE patterns are checked in "
            f"for {', '.join(str(c) for c in caps)} only. Another cap needs its two patterns "
            f"designed (`python3 scripts/dummy_v4_program.py --regenerate-kernels --max-ctx "
            f"{max_ctx}`), checked in, and their margins read (`--margins`)")


def _check_config(cfg: dict, max_ctx: int) -> None:
    """Refuse a config the construction does not compute right on: the identities it rests
    on are read from the config, so a changed V4 config fails here, not in the tokens."""
    need = {"scoring_func": "sqrtsoftplus", "norm_topk_prob": True, "n_shared_experts": 1,
            "hc_mult": 4, "head_dim": HEAD_DIM, "sliding_window": 128}
    bad = {k: cfg.get(k) for k, v in need.items() if cfg.get(k) != v}
    if bad:
        raise ValueError(f"the program needs {need}; the config has {bad}")
    if not cfg.get("swiglu_limit", 0) > 0:
        raise ValueError("the tables saturate at the SwiGLU clamp: needs swiglu_limit > 0")
    if not cfg.get("routed_scaling_factor", 0) > 0:
        raise ValueError("needs routed_scaling_factor > 0")
    if cfg.get("max_position_embeddings", max_ctx) > max_ctx:
        raise ValueError(f"max_position_embeddings {cfg['max_position_embeddings']} is past the "
                         f"{max_ctx} tokens the RoPE patterns are designed for")
MAIN_REGS = ("X", "A1", "A2", "V", "S1", "B1", "B2", "S2", "S2f", "C", "Cw", "S3", "S3b",
             "Dk", "Dw", "M", "Q", "E")
ATTN_REGS = ("A1", "A2", "B1", "B2", "C", "Cw", "Dk", "Dw", "E")


def pow2ceil(x: float) -> float:
    return 2.0 ** math.ceil(math.log2(x))


def pow2round(x: float) -> float:
    return 2.0 ** round(math.log2(x))


_DEFAULT_LIVE = {}


def default_live(vocab: int, K: int = 16) -> list:
    """The live ids a machine takes when none are given: the ids of " a" .. (K texts of
    `make_dummy_v4.LIVE_TEXTS`) in the vocabulary of the builder's bytes tokenizer at ``vocab``
    ids, read from its vocab table (no `tokenizers` library needed; the builder runs the full
    `live_tokens` check on what it ships). Raises ValueError when ``vocab`` is too small to hold
    them (the bytes tokenizer places " a" .. " p" at 259 to 274, so under 275 ids). A build
    records its own ids (``live_tokens`` in dummy_v4.json, read by `tables_of`); with
    V4-Flash's tokenizer they are other ids."""
    if (vocab, K) not in _DEFAULT_LIVE:
        import make_dummy_v4 as D
        table = D.bytes_tokenizer(vocab)[0]["model"]["vocab"]
        sp = D._bytes_to_unicode()
        keys = ["".join(sp[b] for b in t.encode()) for t in D.LIVE_TEXTS[:K]]
        missing = [t for t, k in zip(D.LIVE_TEXTS[:K], keys) if k not in table]
        if missing:
            raise ValueError(f"a vocabulary of {vocab} ids has no single token for {missing}: "
                             f"the bytes tokenizer needs more ids for {K} live tokens")
        _DEFAULT_LIVE[vocab, K] = [table[k] for k in keys]
    return list(_DEFAULT_LIVE[vocab, K])


class Tables:
    """Every seeded choice of the machine: the tables, the classes, the gate bits, the
    addresses. Plain integers, no model. ``live``: the K token ids the machine emits (None:
    `default_live`, the bytes tokenizer's ids read from its vocab table; it needs no
    `tokenizers` library and refuses a vocabulary under 275 ids). Refuses live ids that repeat,
    fall outside the vocabulary or include EOS. ``max_ctx``: the build's context cap (`tables_of`
    reads it from the directory; None: no cap known). No table depends on it: the machine runs
    at any length, and `reference` refuses a request past the cap, as an engine does."""

    def __init__(self, vocab: int, seed: int = 0, K: int = 16, accept: float = 0.8,
                 eos_cells: int = 2, far: int = 100, live=None, eos_id: int = 1,
                 max_ctx: int | None = None):
        self.vocab, self.seed, self.K, self.far, self.eos_id = vocab, seed, K, far, eos_id
        self.max_ctx = max_ctx
        self.live = list(live) if live is not None else default_live(vocab, K)
        if (len(self.live) != K or len(set(self.live)) != K or max(self.live) >= vocab
                or min(self.live) < 0 or eos_id in self.live):
            raise ValueError(f"needs {K} distinct live token ids below the vocabulary size "
                             f"{vocab}, EOS ({eos_id}) not among them; got {self.live}")
        t = torch.arange(vocab, dtype=torch.int64)
        cls = ((t * 2654435761) >> 11) % K
        cls[self.live] = torch.arange(K)
        self.cls = cls.tolist()
        self.z = [0] * K
        for i in self.perm(K, "z")[:K // 2]:
            self.z[i] = 1
        self.T = {name: self._latin(name) for name in ("Te", "T1", "T2", "T2f", "T3", "T3b",
                                                       "T4", "T4b")}
        self.accept, self.n_easy = accept, round(accept * K * (K + 1))
        self.eos_cells = eos_cells
        self.T["OUT"] = self._out()
        # The addresses. E (layer 4): three quarters of Q's values name a 4-block (how many
        # blocks back from the newest complete one), a quarter a window row. C (layer 2):
        # every value of S1 names a 4-block. Past the first few, E's blocks are 32 apart
        # (0 to 247 back) and C's 42 apart (0 to 371 back; `_lags` shrinks the step of 44 to
        # stay within 377), so every 128-token stretch of the last ~1,000 tokens holds one of E's.
        n_win = K // 4
        self.addr = {
            "E": ([("comp", n) for n in self._lags(K - n_win, [0, 1, 3, 8, 21, 55], 32)]
                  + [("win", n) for n in [1, 2, 5, 13, 34, 89][:n_win]]),
            "C": [("comp", n) for n in self._lags(K, [0, 1, 2, 4, 7, 12, 20, 33], 44)],
        }
        self.offs = {"A1": 1, "A2": 2, "B1": 3, "B2": far, "Cw": 7, "Dw": 11}

    @staticmethod
    def _lags(count: int, head: list, step: int, last: int = 377) -> list:
        """``count`` block distances: ``head``, then every ``step`` blocks, none past ``last``."""
        out = head[:count]
        tail = count - len(out)
        if tail > 0:
            start = head[-1] + step
            step = min(step, (last - start) // max(tail - 1, 1))
            if step < 1:
                raise ValueError("too many addresses for the indexer's reach")
            out += [start + i * step for i in range(tail)]
        return out

    def gen(self, *key) -> torch.Generator:
        h = hashlib.sha256(repr((self.seed, "fable") + key).encode()).digest()
        return torch.Generator().manual_seed(int.from_bytes(h[:8], "little") >> 1)

    def perm(self, n: int, *key) -> list:
        return torch.randperm(n, generator=self.gen(*key)).tolist()

    def _latin(self, name: str) -> list:
        """``[K][K + 1]``: a Latin square over the K symbols (every row and every column a
        permutation), plus a permutation for the empty symbol's column."""
        K = self.K
        s1, s2, s3, s4 = (self.perm(K, name, i) for i in range(4))
        return [[s3[(s1[i] + s2[j]) % K] for j in range(K)] + [s4[i]] for i in range(K)]

    def _out(self) -> list:
        """``OUT[v][e]``: ``v`` on the easy cells, EOS (K) on ``eos_cells`` hard cells,
        ``v + d`` (d in 1..K-1) on the other hard cells. The easy cells are ``n_easy`` of the
        K x (K + 1) cells (the empty column included), spread so that every column holds
        the same count to within one and every row too: the share of easy cells is then
        about the same whichever symbols V and E favour."""
        K, g = self.K, self.gen("OUT")
        cols = self.perm(K + 1, "OUT", "cols")
        per_col = [self.n_easy // (K + 1) + (cols.index(e) < self.n_easy % (K + 1))
                   for e in range(K + 1)]
        count, easy = [0] * K, set()
        for e in cols:                              # fill the rows that hold the fewest so far
            order = sorted(range(K), key=lambda v: (count[v], self.perm(K, "OUT", "tie", e)[v]))
            for v in order[:per_col[e]]:
                easy.add((v, e))
                count[v] += 1
        out, hard = [], []
        for v in range(K):
            row = []
            for e in range(K + 1):
                if (v, e) in easy:
                    row.append(v)
                else:
                    row.append((v + 1 + int(torch.randint(K - 1, (1,), generator=g))) % K)
                    hard.append((v, e))
            out.append(row)
        if not 0 <= self.eos_cells <= len(hard):
            raise ValueError(f"eos_cells {self.eos_cells}: takes 0 to {len(hard)} (the hard "
                             f"cells of the {K} x {K + 1} output table)")
        for i in self.perm(len(hard), "OUT", "eos")[:self.eos_cells]:
            v, e = hard[i]
            out[v][e] = K
        return out

    def token(self, sym: int) -> int:
        return self.eos_id if sym == self.K else self.live[sym]

    @staticmethod
    def cells(K: int = 16) -> int:
        """The cells of the output table ``OUT[v][e]``: K symbols x (K symbols + empty)."""
        return K * (K + 1)

    @staticmethod
    def hard_cells(K: int = 16, accept: float = 0.8) -> int:
        """The cells of the output table that are not easy: the most ``eos_cells`` can take."""
        return Tables.cells(K) - round(accept * Tables.cells(K))


class Machine:
    """The machine over one token sequence, one position at a time (`push`)."""

    def __init__(self, tb: Tables):
        self.tb = tb
        self.r = {name: [] for name in MAIN_REGS}
        self.out = []                   # the symbol emitted after each position (K = EOS)

    def _at(self, name: str, j: int) -> int:
        return self.r[name][j] if j >= 0 else self.tb.K

    def _sel4(self, m: int) -> int:
        X, z = self.r["X"], self.tb.z
        if m >= 1 and z[X[4 * m - 1]] == 1 and z[X[4 * m + 3]] == 0:
            return 4 * m - 1
        return 4 * m + 3

    def _sel128(self, m: int) -> int:
        X, z = self.r["X"], self.tb.z
        if z[X[128 * m + 63]] == 1 and z[X[128 * m + 127]] == 0:
            return 128 * m + 63
        return 128 * m + 127

    def _fetch(self, name: str, addr: tuple, p: int) -> int:
        """Register ``name`` at an address seen from position p: the n-th newest complete
        4-block's chosen row, or the window row n back; empty when it does not exist."""
        kind, n = addr
        if kind == "win":
            return self._at(name, p - n)
        m = (p + 1) // 4 - 1 - n
        return self.r[name][self._sel4(m)] if m >= 0 else self.tb.K

    def push(self, token: int) -> int:
        """Append ``token``; returns the next token id."""
        tb, r, K = self.tb, self.r, self.tb.K
        T, o = tb.T, tb.offs
        p = len(r["X"])
        x = tb.cls[token]
        r["X"].append(x)
        a1, a2 = self._at("X", p - o["A1"]), self._at("X", p - o["A2"])
        v, s1 = T["Te"][x][a2], T["T1"][x][a1]
        r["A1"].append(a1), r["A2"].append(a2), r["V"].append(v), r["S1"].append(s1)
        b1, b2 = self._at("S1", p - o["B1"]), self._at("S1", p - o["B2"])
        s2, s2f = T["T2"][x][b1], T["T2f"][x][b2]
        r["B1"].append(b1), r["B2"].append(b2), r["S2"].append(s2), r["S2f"].append(s2f)
        c = self._fetch("S2", tb.addr["C"][s1], p)
        cw = self._at("S2f", p - o["Cw"])
        s3, s3b = T["T3"][x][c], T["T3b"][x][cw]
        r["C"].append(c), r["Cw"].append(cw), r["S3"].append(s3), r["S3b"].append(s3b)
        m128 = (p + 1) // 128 - 1
        dk = r["S3"][self._sel128(m128)] if m128 >= 0 else K
        dw = self._at("S3b", p - o["Dw"])
        mm, q = T["T4"][s3][dk], T["T4b"][s3b][dw]
        r["Dk"].append(dk), r["Dw"].append(dw), r["M"].append(mm), r["Q"].append(q)
        e = self._fetch("M", tb.addr["E"][q], p)
        r["E"].append(e)
        self.out.append(T["OUT"][v][e])
        return tb.token(self.out[-1])

    def easy(self, p: int) -> bool:
        """Position p emitted its own ``V`` (what the MTP block drafts for it)."""
        return self.out[p] == self.r["V"][p]

    def draft(self, p: int, next_token: int) -> int:
        """The MTP block's draft at position p given the token emitted for p + 1."""
        tb = self.tb
        return tb.token(tb.T["Te"][tb.cls[next_token]][self._at("X", p - 1)])


def generate(tb: Tables, prompt: list, n_new: int) -> tuple[list, Machine]:
    """Greedy text of the machine after ``prompt`` (the plain loop's tokens). It does not
    stop at EOS (as the probe's loops, which ignore EOS); `reference` does."""
    m = Machine(tb)
    for t in prompt[:-1]:
        m.push(t)
    out, t = [], prompt[-1]
    for _ in range(n_new):
        t = m.push(t)
        out.append(t)
    return out, m


def machine_accepts(m: Machine, p0: int, n: int) -> tuple[int, int]:
    """``(accepted drafts, verify rows)`` of an MTP loop (`dummy_v4_probe.Request.mtp`) over
    ``n`` tokens generated after a prompt of ``p0`` tokens, ``m`` the machine that generated
    them. The first generated token sits at position ``p0``. A verify row whose last emitted
    token sits at position p accepts when the token after p is p's own ``V`` (`Machine.easy`),
    and then moves two positions, else one."""
    p, acc, steps = p0, 0, 0
    while p < p0 + n - 1:
        steps += 1
        if m.easy(p):
            acc, p = acc + 1, p + 2
        else:
            p += 1
    return acc, steps


def max_ctx_of(model_dir: str) -> int:
    """The context cap of a built ``consistent`` directory: config.json's
    max_position_embeddings (what an engine reads). Refuses a directory whose dummy_v4.json
    records another cap (``mtp.max_ctx``, written by every consistent build)."""
    with open(os.path.join(model_dir, "config.json")) as f:
        cap = json.load(f)["max_position_embeddings"]
    with open(os.path.join(model_dir, "dummy_v4.json")) as f:
        rec = json.load(f)["mtp"].get("max_ctx", cap)
    if rec != cap:
        raise ValueError(f"{model_dir}: config.json max_position_embeddings {cap} but "
                         f"dummy_v4.json records max_ctx {rec}")
    return cap


def tables_of(model_dir: str) -> Tables:
    """The machine's tables of a built ``consistent`` directory, from its config.json and
    dummy_v4.json (the seed, K, the table's accept share, ``eos_cells``, the far offset, the
    live tokens, the context cap `max_ctx_of`)."""
    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)
    with open(os.path.join(model_dir, "dummy_v4.json")) as f:
        d = json.load(f)["mtp"]
    if d.get("mode") != "program":
        raise ValueError(f"{model_dir} is not a consistent build (mtp.mode {d.get('mode')!r})")
    return Tables(cfg["vocab_size"], d["seed"], d["K"], d["table_accept"], d["eos_cells"],
                  d["far"], d["live_tokens"], cfg.get("eos_token_id", 1), max_ctx_of(model_dir))


def reference(model_dir: str, prompt: list, max_tokens: int) -> list:
    """The token ids a greedy engine must return for ``prompt`` (ids) on the build in
    ``model_dir``, as an engine that stops at EOS returns them: up to ``max_tokens``, the EOS
    included when it comes first. Refuses a request past the build's context cap (prompt plus
    ``max_tokens`` over `max_ctx_of`): the program defines no token there, and an engine
    refuses it."""
    tb = tables_of(model_dir)
    if tb.max_ctx is not None and len(prompt) + max_tokens > tb.max_ctx:
        raise ValueError(f"{len(prompt)} prompt + {max_tokens} new tokens is past the context "
                         f"cap {tb.max_ctx} of {model_dir}")
    out, _ = generate(tb, prompt, max_tokens)
    return out[:out.index(tb.eos_id) + 1] if tb.eos_id in out else out


def first_difference(model_dir: str, prompt: list, got: list, max_tokens: int) -> int | None:
    """Where ``got`` (an engine's greedy ids for ``prompt``, at most ``max_tokens``) first
    leaves `reference`; None when they are equal."""
    want = reference(model_dir, prompt, max_tokens)
    for i, (a, b) in enumerate(zip(got, want)):
        if a != b:
            return i
    return None if len(got) == len(want) else min(len(got), len(want))


class _Ctx:
    """One block's wiring: where its registers live, their nominal amplitudes, what its
    attention fetches and its MoE computes."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


class Program:
    """The machine as weights for config ``cfg`` (`value` gives one tensor, dense fp32).

    HOW A PIECE BECOMES WEIGHTS.
      * mHC: ``hc_*_fn`` and ``hc_*_base`` are 0, so the four stream copies stay equal and a
        block is ``s' = s + f(norm(s))``.
      * The norms before each sublayer weigh a register by 1 / its nominal amplitude, so
        every filled register reaches the sublayer at one common amplitude U.
      * A tap: the key carries a constant carrier on rope pairs (``wkv`` from ONE, 16 x the
        content, key norm weight ``pos_gain`` on the rope dims); the query is a fixed rope
        pattern (`kern.design`). The score depends on the offset only. The head's sink sits
        between the wanted offset's score and every other, so a missing row gives nothing
        (the empty symbol). Window rows and compressed rows use disjoint rope pairs.
      * A table: neuron (i, j) has gate ``G (rho_i + b_j - 1.5 ONE)``, positive only when
        both hold, and up ``G ONE``; both saturate at the clamp (10), so a firing neuron
        outputs silu(10) x 10 whatever the amplitudes. The top-k experts are k/2 pairs; a
        pair's first expert writes the result plus a +-2P mask, its second the opposite
        mask, and the shared expert cancels a third mask: every selected expert is needed.
      * Routing: one expert per group; the group's router rows are +w on the rho symbols
        the expert serves and -w on the others (a hash layer: ``tid2eid`` by class, router
        on ONE), so the selection score is sqrt(softplus(+-w U)).
    """

    def __init__(self, cfg: dict, seed: int = 0, K: int = 16, accept: float = 0.8,
                 eos_cells: int = 2, far: int = 100, pos_gain: float = 8.0,
                 carrier: float = 16.0, max_ctx: int | None = None, live=None,
                 top_logit: float = 16.0, cache_dir: str = KERNEL_DIR, design: bool = False):
        # The cap the patterns are read for: config.json's max_position_embeddings unless
        # given. Reading the checked-in set (not designing), it must be a checked-in cap
        # (`check_cap`); another ``cache_dir`` reports a missing file when a pattern is read.
        if max_ctx is None:
            max_ctx = cfg.get("max_position_embeddings", MAX_CTX)
        if not design and cache_dir == KERNEL_DIR:
            check_cap(max_ctx)
        self.cfg, self.seed, self.K = cfg, seed, K
        self.D, self.H = cfg["hidden_size"], cfg["num_attention_heads"]
        self.rd = cfg["qk_rope_head_dim"]
        self.M, self.k = cfg["n_routed_experts"], cfg["num_experts_per_tok"]
        self.inter = cfg["moe_intermediate_size"]
        self.L, self.ratios = cfg["num_hidden_layers"], list(cfg["compress_ratios"])
        self.pos_gain, self.cc, self.max_ctx, self.cache_dir = pos_gain, carrier, max_ctx, cache_dir
        self.design, self.kernels_read = design, set()
        self.top_logit = top_logit
        _check_config(cfg, max_ctx)
        # A firing neuron outputs silu(lim) x lim (gate and up both at the SwiGLU clamp); the
        # MoE output of one selected expert is scaled by routed_scaling_factor / top-k.
        lim, self.rs = float(cfg["swiglu_limit"]), float(cfg["routed_scaling_factor"])
        self.sat = lim * lim / (1.0 + math.exp(-lim))
        if self.ratios[:self.L] != [0, 0, 4, 128, 4] or self.ratios[self.L] != 0:
            raise ValueError("the program is written for ratios [0, 0, 4, 128, 4] + MTP 0")
        if cfg["num_hash_layers"] > 3:
            raise ValueError("layers 3 and 4 route by a computed register: at most 3 hash layers")
        if self.k % 2 or cfg["head_dim"] != HEAD_DIM or cfg["sliding_window"] != 128:
            raise ValueError("needs an even top-k, head_dim 512 and a 128-token window")
        self.tb = Tables(cfg["vocab_size"], seed, K, accept, eos_cells, far, live,
                         cfg.get("eos_token_id", 1))
        # the stream: ONE, ONEh (MTP only), the registers, HEAD (K live symbols + EOS)
        self.R = {"ONE": (0, 1), "ONEh": (1, 1)}
        at = 2
        for name in MAIN_REGS:
            self.R[name] = (at, K)
            at += K
        self.R["HEAD"] = (at, K + 1)
        if at + K + 1 > self.D:
            raise ValueError(f"hidden {self.D} is too narrow for {len(MAIN_REGS)} registers of {K}")
        self.Rm = {"ONE": (0, 1), "ONEh": (1, 1), "Xh": self.R["X"], "XN": self.R["A1"],
                   "Ah": self.R["A2"], "HEAD": self.R["HEAD"]}
        self.P = pow2round(1.0 / (self.rs / self.k * self.sat))
        self.amp_moe = self.rs / self.k * self.sat * self.P
        self._kern = {}
        self._build_ctx()
        self._cache = (None, None)
        self._expert_cache = (None, None)

    # ---- seeded pieces --------------------------------------------------------

    def _mask(self, *key, width: int) -> torch.Tensor:
        g = self.tb.gen("mask", *key)
        return torch.randint(0, 2, (self.K, self.K + 1, width), generator=g).float() * 2 - 1

    # ---- the wiring of every block ------------------------------------------------

    def _kvc(self, nf: int) -> float:
        """A stored register's amplitude after the key norm (content weight 1)."""
        return math.sqrt(HEAD_DIM / (self.cc ** 2 + nf))

    def _build_ctx(self) -> None:
        tb, K = self.tb, self.K
        o = tb.offs
        spec = [
            dict(win=["X"], comp=[], fetch=[("A1", "X", "win", ("off", o["A1"])),
                                            ("A2", "X", "win", ("off", o["A2"]))],
                 tables=[("V", "X", "A2", "Te"), ("S1", "X", "A1", "T1")]),
            dict(win=["S1"], comp=[], fetch=[("B1", "S1", "win", ("off", o["B1"])),
                                             ("B2", "S1", "win", ("off", o["B2"]))],
                 tables=[("S2", "X", "B1", "T2"), ("S2f", "X", "B2", "T2f")]),
            dict(win=["S2f"], comp=["S2"], fetch=[("C", "S2", "addr", ("addr", "S1")),
                                                  ("Cw", "S2f", "win", ("off", o["Cw"]))],
                 tables=[("S3", "X", "C", "T3"), ("S3b", "X", "Cw", "T3b")]),
            dict(win=["S3b"], comp=["S3"], fetch=[("Dk", "S3", "comp", ("recent",)),
                                                  ("Dw", "S3b", "win", ("off", o["Dw"]))],
                 tables=[("M", "S3", "Dk", "T4"), ("Q", "S3b", "Dw", "T4b")]),
            dict(win=["M"], comp=["M"], fetch=[("E", "M", "addr", ("addr", "Q"))],
                 tables=[("HEAD", "V", "E", "OUT")]),
        ]
        amps = {"ONE": 1.0, "X": 1.0}
        always, maybe = ["ONE", "X"], []
        self.ctx = []
        for li, sp in enumerate(spec):
            cx = _Ctx(prefix=f"blocks.{li}", layer=li, R=self.R, ratio=self.ratios[li],
                      hash=li < self.cfg["num_hash_layers"], one="ONE", car="ONE", **sp)
            cx.c_ob = {}
            for fam, regs in (("win", sp["win"]), ("comp", sp["comp"])):
                if regs:
                    cx.c_ob[fam] = pow2round(1.0 / self._kvc(len(regs)))
            cx.e_attn = self._energy(amps, always, maybe)
            for out, _src, fam, _how in sp["fetch"]:
                f = self._family(cx, out, fam)
                amps[out] = self._kvc(len(sp[f])) * cx.c_ob[f]
                maybe.append(out)
            cx.e_ffn = self._energy(amps, always, maybe)
            for out, *_ in sp["tables"]:
                amps[out] = self.amp_moe
                always.append(out)
            cx.amps = dict(amps)
            self.ctx.append(cx)
        self.amps = amps
        self.e_final = self._energy(amps, always, maybe)
        # the MTP block: its stream is e_proj(next token) + h_proj(main stream)
        D = self.D
        self.ce = pow2round(1.0 / math.sqrt(D / 2))                 # e side: ONE, XN at ~1
        amp_e = self.ce * math.sqrt(D / 2)
        u_lo, u_hi = (math.sqrt(D / e) for e in reversed(self.e_final))  # hnorm'd X, ONE
        self.ch = pow2round(1.0 / math.sqrt(u_lo * u_hi))
        mamps = {"ONE": amp_e, "XN": amp_e, "Xh": self.ch * math.sqrt(u_lo * u_hi),
                 "ONEh": self.ch * math.sqrt(u_lo * u_hi)}
        cx = _Ctx(prefix="mtp", layer=self.L, R=self.Rm, ratio=0, hash=False, one="ONE",
                  car="ONEh", win=["Xh"], comp=[],
                  fetch=[("Ah", "Xh", "win", ("off", 1))], tables=[("HEAD", "XN", "Ah", "Te")])
        cx.c_ob = {"win": pow2round(1.0 / self._kvc(1))}
        e_h = [2 * (self.ch * u) ** 2 for u in (u_lo, u_hi)]
        cx.e_attn = (2 * amp_e ** 2 + e_h[0], 2 * amp_e ** 2 + e_h[1])
        mamps["Ah"] = self._kvc(1) * cx.c_ob["win"]
        cx.e_ffn = (cx.e_attn[0], cx.e_attn[1] + mamps["Ah"] ** 2)
        mamps["HEAD"] = self.amp_moe
        cx.amps = mamps
        self.mtp = cx
        for cx in self.ctx + [self.mtp]:
            self._moe_plan(cx)

    def _family(self, cx, out: str, fam: str) -> str:
        """The key family whose amplitude a fetch's output has. An address head that reads
        both families needs them to hold the same number of registers."""
        if fam != "addr":
            return fam
        kinds = {kd for kd, _ in self.tb.addr[out]}
        if len(kinds) == 2 and len(cx.win) != len(cx.comp):
            raise ValueError("an address head reads two key families of different sizes")
        return "comp" if "comp" in kinds else "win"

    @staticmethod
    def _energy(amps, always, maybe) -> tuple[float, float]:
        """``(least, most)`` sum of squared amplitudes of the filled registers."""
        lo = sum(amps[r] ** 2 for r in always)
        return lo, lo + sum(amps[r] ** 2 for r in maybe)

    def _u(self, e: tuple[float, float]) -> tuple[float, float]:
        """``(least, most)`` common amplitude after a norm, from the energy range."""
        return math.sqrt(self.D / e[1]), math.sqrt(self.D / e[0])

    def _moe_plan(self, cx) -> None:
        """Groups (one selected expert each), the expert a rho symbol goes to in each
        group, and the gains."""
        K, k, M = self.K, self.k, self.M
        sizes = [M // k + (g < M % k) for g in range(k)]
        cx.sizes, cx.offs = sizes, [sum(sizes[:g]) for g in range(k)]
        cx.idx = [[s % sizes[g] for s in self.tb.perm(K, "route", cx.prefix, g)]
                  for g in range(k)]
        u_min, _ = self._u(cx.e_ffn)
        cx.gw = pow2ceil(64.0 / u_min)
        cx.wr = pow2ceil(12.0 / u_min)
        need = max(sum(1 for i in range(K) if cx.idx[0][i] == e) for e in range(sizes[0]))
        cx.shared = 2 * need * (K + 1) <= self.inter and K * (K + 1) <= self.inter
        if max(sum(1 for i in range(K) if cx.idx[g][i] == e)
               for g in range(k) for e in range(sizes[g])) * (K + 1) > self.inter:
            raise ValueError(f"expert width {self.inter} is too small for K = {K}")

    def group_of(self, cx, e: int) -> tuple[int, int]:
        for g in range(self.k):
            if e < cx.offs[g] + cx.sizes[g]:
                return g, e - cx.offs[g]
        raise IndexError(e)

    def experts_for(self, cx, sym: int) -> list:
        """The k experts a rho symbol selects (one per group), in group order."""
        return [cx.offs[g] + cx.idx[g][sym] for g in range(self.k)]

    # ---- the kernels ------------------------------------------------------------

    def _freq_sets(self, ratio: int) -> dict:
        if ratio == 0:
            return {"win": list(range(16))}
        if ratio == 4:
            return {"win": list(range(0, 16, 2)), "comp": list(range(1, 16, 2)) + list(range(16, 26))}
        return {"win": list(range(8)), "comp": list(range(8, 26))}

    def kernel_problem(self, ratio: int, kind: str) -> dict:
        """The design problem of one family of heads (`dummy_v4_kern.design`): its name (the
        checked-in file's name: every input that defines the problem, readable), the rope
        frequencies, the rope pairs it uses (``idx``), and the offset sets. Kinds: ``win`` (one
        window offset, centred at 0), ``nth`` (one 4-block, centred at its start + 4.5),
        ``recent`` (the newest complete block, ratio 128), ``index`` (the indexer's scoring
        head: recent blocks outrank every block 2,040 or more tokens back)."""
        th_all = kern.thetas(self.rd, ratio != 0, self.cfg)
        fam = "win" if kind == "win" else "comp"
        idx = list(range(26)) if kind == "index" else self._freq_sets(ratio)[fam]
        n = self.max_ctx
        p = {"idx": idx, "th": th_all[idx], "th_all": th_all, "pairs": (), "center": None,
             "zero_rows": True}
        name = f"r{ratio}-{kind}-" + kern.rope_name(self.rd, ratio != 0, self.cfg)
        if kind == "index":
            # every 4-block within reach of an address outranks every block 2,040 or more
            # tokens back, so the top 512 hold the blocks the taps read
            reach = 4 * max(n_ for a in self.tb.addr.values() for kd, n_ in a if kd == "comp") + 6
            if reach + 100 >= 2040:
                raise ValueError("an address reaches past the indexer's top-k")
            p.update(pos=list(range(3, reach + 100)),
                     neg=list(range(2040, 20000, 3)) + list(range(20000, 1 << 20, 211)))
            name += f"-reach{reach}"
        elif kind == "win":
            p.update(pos=[0.0], neg=[float(x) for x in range(-127, 128) if x != 0],
                     zero_rows=ratio != 0, center=0.0)
        elif kind == "nth":
            pos = [-1.5, -0.5, 0.5, 1.5]
            p.update(pos=pos, neg=[x + 0.5 for x in range(-n, n) if x + 0.5 not in pos],
                     center=0.0)
            name += f"-ctx{n}"
        else:
            lo = ratio - 1
            pos = list(range(lo, lo + ratio))
            p.update(pos=pos, neg=(),
                     pairs=[(t, t + ratio * j) for t in pos for j in range(1, n // ratio)])
            name += f"-ctx{n}"
        p["name"] = name
        return p

    def kernel(self, ratio: int, kind: str):
        """``(c [rd/2] complex over every rope pair, s, m, thetas)`` of a family of heads,
        read from ``cache_dir``/<name>.json (`kernel_problem`). A missing file is an error:
        `write` never designs. ``python3 scripts/dummy_v4_program.py --regenerate-kernels``
        designs the set again (`regenerate_kernels`)."""
        key = (ratio, kind)
        if key in self._kern:
            return self._kern[key]
        p = self.kernel_problem(ratio, kind)
        path = os.path.join(self.cache_dir, p["name"] + ".json")
        self.kernels_read.add(p["name"])
        if os.path.exists(path):
            c, s, m = kern.load(path)
        elif self.design:
            c, s, m = kern.design(p["th"], p["pos"], p["neg"], p["pairs"], p["zero_rows"],
                                  p["center"])
            kern.save(path, c, s, m, p["name"])
        else:
            raise FileNotFoundError(
                f"no checked-in RoPE pattern {p['name']!r} in {self.cache_dir}. The program needs "
                f"it for this config (ratio {ratio}, kind {kind}). Design it with "
                f"`python3 scripts/dummy_v4_program.py --regenerate-kernels` and check it in.")
        full = torch.zeros(self.rd // 2, dtype=torch.complex128)
        full[p["idx"]] = c
        self._kern[key] = (full, s, m, p["th_all"])
        return self._kern[key]

    def head_slots(self, cx) -> list:
        """The attention heads the block's fetches use, in fetch order: seeded places among
        all heads, so the used heads are not the first ones (a kernel that handles only the
        first heads of a group, or only some groups, then changes the tokens)."""
        if len(cx.fetch) > self.H:
            raise ValueError("more fetches than attention heads")
        return self.tb.perm(self.H, "heads", cx.prefix)[:len(cx.fetch)]

    def carrier_norm(self, nf: int) -> float:
        """A: the carrier's norm after the key norm (``pos_gain`` on the rope dims)."""
        return math.sqrt(HEAD_DIM) * self.pos_gain * self.cc / math.sqrt(self.cc ** 2 + nf)

    def _query(self, cx, how, out: str = "") -> tuple[torch.Tensor, float]:
        """``(patterns [n, rd] real, sink in units of A)`` of one fetch: one rope pattern
        (a fixed tap) or K of them (an address register)."""
        def rot(c, th, d):                       # centre the kernel at offset d
            return c * torch.polar(torch.ones_like(th), -d * th)

        def unit(c):                             # u_f = c_f / sqrt(|c_f|) as [rd] (re, im)
            u = torch.where(c.abs() > 0, c / c.abs().clamp_min(1e-300).sqrt(), c)
            return torch.view_as_real(u).flatten()
        if how[0] == "off":
            c, s, _m, th = self.kernel(cx.ratio, "win")
            return unit(rot(c, th, how[1]))[None], s
        if how[0] == "recent":
            c, s, _m, th = self.kernel(cx.ratio, "recent")
            return unit(c)[None], s
        addr = self.tb.addr[out]
        cn, sn, mn, th = self.kernel(cx.ratio, "nth")
        cw, sw, mw = cn, sn, mn
        if any(kind == "win" for kind, _ in addr):
            cw, sw, mw, _ = self.kernel(cx.ratio, "win")
        rows = [unit(rot(cn, th, 4 * n + 4.5)) if kind == "comp" else unit(rot(cw, th, n))
                for kind, n in addr]
        lo, hi = max(sw - mw, sn - mn), min(sw + mw, sn + mn)
        if hi <= lo:
            raise ValueError("the address head's two kernels have no common sink")
        return torch.stack(rows), (lo + hi) / 2

    def _carrier(self, cx, fam: str) -> torch.Tensor:
        """``v_f = sqrt(|c_f|)`` on the real part of each rope pair, ``[rd]``."""
        kinds = {h[3][0] for h in cx.fetch}
        if fam == "win":
            c = self.kernel(cx.ratio, "win")[0]
        else:
            c = self.kernel(cx.ratio, "nth" if "addr" in kinds else "recent")[0]
        v = torch.zeros(self.rd, dtype=torch.float64)
        v[0::2] = c.abs().sqrt()
        return v

    # ---- one block's attention --------------------------------------------------

    def _norm_w(self, cx, names=None) -> torch.Tensor:
        w = torch.zeros(self.D)
        for name, amp in cx.amps.items():
            if names is None or name in names:
                lo, n = cx.R[name]
                w[lo:lo + n] = 1.0 / amp
        return w

    def attn(self, cx) -> dict:
        """Every tensor of the block's attention, by leaf name."""
        cfg, D, H, K, rd = self.cfg, self.D, self.H, self.K, self.rd
        ql, ol, G = cfg["q_lora_rank"], cfg["o_lora_rank"], cfg["o_groups"]
        hpg, nope = H // G, HEAD_DIM - rd
        one, car = cx.R[cx.one][0], cx.R[cx.car][0]
        wq_a, wq_b = torch.zeros(ql, D), torch.zeros(H * HEAD_DIM, ql)
        wkv = torch.zeros(HEAD_DIM, D)
        wo_a, wo_b = torch.zeros(G * ol, hpg * HEAD_DIM), torch.zeros(D, G * ol)
        sink = torch.full((H,), 40.0)
        kvw = torch.ones(HEAD_DIM)
        kvw[nope:] = self.pos_gain
        wq_a[0, one] = 1.0
        # the window keys: the stored registers, then the carrier on the rope dims
        for si, name in enumerate(cx.win):
            lo, n = cx.R[name]
            wkv[si * K + torch.arange(n), lo + torch.arange(n)] = 1.0
        wkv[nope:, car] = (self.cc * self._carrier(cx, "win")).float()
        used = [0] * G
        slots = self.head_slots(cx)
        for fi, (out, src, fam, how) in enumerate(cx.fetch):
            h = slots[fi]
            g, hl = h // hpg, h % hpg
            pat, s = self._query(cx, how, out)
            rows = h * HEAD_DIM + nope + torch.arange(rd)
            if how[0] == "addr":
                lo, n = cx.R[how[1]]
                wq_a[1 + torch.arange(n), lo + torch.arange(n)] = 1.0
                wq_b[rows[:, None], 1 + torch.arange(n)[None]] = pat.t().float()
                f = self._family(cx, out, fam)
                slot = getattr(cx, f).index(src)
                if {kd for kd, _ in self.tb.addr[out]} == {"comp", "win"} and \
                        cx.win.index(src) != cx.comp.index(src):
                    raise ValueError("an address head reads one slot in both key families")
            else:
                wq_b[rows, 0] = pat[0].float()
                f = "comp" if fam == "comp" else "win"
                slot = getattr(cx, f).index(src)
            nf = len(getattr(cx, f))
            sink[h] = self.carrier_norm(nf) * s
            lo, n = cx.R[out]
            mid = g * ol + used[g] + torch.arange(n)
            used[g] += n
            wo_a[mid, hl * HEAD_DIM + slot * K + torch.arange(n)] = 1.0
            wo_b[lo + torch.arange(n), mid] = cx.c_ob[f]
        if max(used) > ol or len(cx.fetch) > H or 1 + K > ql:
            raise ValueError("the attention ranks are too small for this program")
        out = {"attn_sink": sink, "kv_norm_weight": kvw, "q_norm_weight": torch.ones(ql),
               "wq_a.weight": wq_a, "wq_b.weight": wq_b, "wkv.weight": wkv,
               "wo_a.weight": wo_a, "wo_b.weight": wo_b}
        if cx.ratio:
            out.update(self._compressor(cx, kvw))
        return out

    def _compressor(self, cx, kvw) -> dict:
        """The compressor: both halves of a ratio-4 ``wkv`` hold the same projection; the
        gate takes the block's last row, or the alternative row (see the module text)."""
        D, K, rd, r = self.D, self.K, self.rd, cx.ratio
        coff, nope = (2 if r == 4 else 1), HEAD_DIM - rd
        wkv, wgate = torch.zeros(coff * HEAD_DIM, D), torch.zeros(coff * HEAD_DIM, D)
        ape = torch.zeros(r, coff * HEAD_DIM)
        car = (self.cc * self._carrier(cx, "comp")).float()
        u_min, u_max = self._u(cx.e_attn)
        gg, c0 = pow2ceil(32.0 / u_min), 16.0
        big = u_max * gg + c0 + 30.0
        used = torch.cat([torch.arange(len(cx.comp) * K), nope + torch.nonzero(car).flatten()])
        xlo = cx.R["X"][0]
        zcols = xlo + torch.tensor([i for i in range(K) if self.tb.z[i]])
        for half in range(coff):
            base = half * HEAD_DIM
            for si, name in enumerate(cx.comp):
                lo, n = cx.R[name]
                wkv[base + si * K + torch.arange(n), lo + torch.arange(n)] = 1.0
            wkv[base + nope:base + HEAD_DIM, cx.R[cx.car][0]] = car
            wgate[(base + used)[:, None], zcols[None]] = gg
        if r == 4:                      # first half: the previous block's rows
            ape[3, used] = big
            ape[3, HEAD_DIM + used] = big + c0
        else:
            ape[r // 2 - 1, used] = big
            ape[r - 1, used] = big + c0
        out = {"compressor.wkv.weight": wkv, "compressor.wgate.weight": wgate,
               "compressor.ape": ape, "compressor.norm.weight": kvw.clone()}
        if r == 4:
            out.update(self._indexer(cx))
        return out

    def _indexer(self, cx) -> dict:
        """The indexer of a ratio-4 layer: one head scores a block by how far back it
        starts (`kernel` ``index``), so the newest blocks are the ones selected past
        ``index_topk`` entries. Its own compressor averages a constant carrier."""
        cfg, D = self.cfg, self.D
        hi_, hd = cfg["index_n_heads"], cfg["index_head_dim"]
        c = self.kernel(4, "index")[0]
        v = torch.zeros(self.rd, dtype=torch.float64)
        v[0::2] = c.abs().sqrt()
        u = torch.view_as_real(torch.where(c.abs() > 0, c / c.abs().clamp_min(1e-300).sqrt(), c))
        ih = self.tb.perm(hi_, "index-head", cx.prefix)[0]     # the one scoring head
        wq_b = torch.zeros(hi_ * hd, cfg["q_lora_rank"])
        wq_b[ih * hd + hd - self.rd + torch.arange(self.rd), 0] = u.flatten().float()
        wkv = torch.zeros(2 * hd, D)
        for half in range(2):
            wkv[half * hd + hd - self.rd:(half + 1) * hd, cx.R[cx.car][0]] = v.float()
        wp = torch.zeros(hi_, D)
        wp[ih, cx.R[cx.one][0]] = 1.0
        return {"indexer.wq_b.weight": wq_b, "indexer.compressor.wkv.weight": wkv,
                "indexer.weights_proj.weight": wp}

    # ---- one block's MoE --------------------------------------------------------

    def _neurons(self, cx, w, n0: int, rho: str, b: str, served, out: str, table,
                 mask: torch.Tensor, coef: float) -> int:
        """Fill neurons ``n0..`` of ``w = (w1, w2, w3)``: one per (rho symbol in ``served``,
        b symbol or empty). Each writes ``coef * mask[i, j]`` over ``out``, plus P at
        ``table[i][j]`` when ``table`` is given. Returns the next free neuron."""
        w1, w2, w3 = w
        K, g = self.K, cx.gw
        one = cx.R[cx.one][0]
        rlo, blo, (olo, ow) = cx.R[rho][0], cx.R[b][0], cx.R[out]
        n = n0
        for i in served:
            for j in range(K + 1):
                w1[n, rlo + i] = g
                if j < K:
                    w1[n, blo + j] = g
                    w1[n, one] = -1.5 * g
                else:
                    w1[n, blo:blo + K] = -g
                    w1[n, one] = -0.5 * g
                w3[n, one] = g
                w2[olo:olo + ow, n] = coef * mask[i, j, :ow]
                if table is not None:
                    w2[olo + table[i][j], n] += self.P
                n += 1
        if n > self.inter:
            raise ValueError("an expert ran out of neurons")
        return n

    def expert(self, cx, e: int) -> tuple:
        """``(w1, w2, w3)`` of routed expert ``e``."""
        w = (torch.zeros(self.inter, self.D), torch.zeros(self.D, self.inter),
             torch.zeros(self.inter, self.D))
        g, loc = self.group_of(cx, e)
        pair, plus = g // 2, g % 2 == 0
        ti = pair % len(cx.tables)
        out, rho, b, tname = cx.tables[ti]
        served = [i for i in range(self.K) if cx.idx[g][i] == loc]
        table = self.tb.T[tname] if plus and pair < len(cx.tables) else None
        mask = self._mask(cx.prefix, pair, width=cx.R[out][1])
        n = self._neurons(cx, w, 0, rho, b, served, out, table, mask,
                          2 * self.P if plus else -2 * self.P)
        if g == 0 and cx.shared:
            self._neurons(cx, w, n, rho, b, served, out, None,
                          self._mask(cx.prefix, "shared", width=cx.R[out][1]), 2 * self.P)
        return w

    def shared(self, cx) -> tuple:
        """The shared expert: the opposite of the third mask of table 0, for every rho."""
        w = (torch.zeros(self.inter, self.D), torch.zeros(self.D, self.inter),
             torch.zeros(self.inter, self.D))
        if cx.shared:
            out, rho, b, _ = cx.tables[0]
            self._neurons(cx, w, 0, rho, b, range(self.K), out, None,
                          self._mask(cx.prefix, "shared", width=cx.R[out][1]),
                          -2.0 * self.rs * self.P / self.k)
        return w

    def gate(self, cx) -> dict:
        """The router's weight (and ``tid2eid`` in a hash layer)."""
        W = torch.zeros(self.M, self.D)
        out = {"gate.weight": W}
        if cx.hash:
            W[:, cx.R[cx.one][0]] = cx.wr
            cls = torch.tensor(self.tb.cls)
            table = torch.tensor([self.experts_for(cx, s) for s in range(self.K)])
            out["gate.tid2eid"] = table[cls].to(torch.int64)
            return out
        for g in range(self.k):
            rho = cx.tables[(g // 2) % len(cx.tables)][1]
            lo = cx.R[rho][0]
            for i in range(self.K):
                W[cx.offs[g]:cx.offs[g] + cx.sizes[g], lo + i] = -cx.wr
                W[cx.offs[g] + cx.idx[g][i], lo + i] = cx.wr
        out["gate.bias"] = torch.zeros(self.M)
        return out

    # ---- the embedding, the head, the MTP entry -----------------------------------

    def embed_rows(self, lo: int, hi: int) -> torch.Tensor:
        w = torch.zeros(hi - lo, self.D)
        w[:, self.R["ONE"][0]] = 1.0
        cls = torch.tensor(self.tb.cls[lo:hi])
        w[torch.arange(hi - lo), self.R["X"][0] + cls] = 1.0
        return w

    def head_gain(self) -> float:
        """The live head rows' gain: the winning logit is ``top_logit`` when every register
        is filled (the lowest it gets) on the main head."""
        return self.top_logit / (self.amp_moe * self._u(self.e_final)[0])

    def head_rows(self, lo: int, hi: int) -> torch.Tensor:
        w = torch.zeros(hi - lo, self.D)
        hl = self.R["HEAD"][0]
        for sym in range(self.K + 1):
            t = self.tb.token(sym)
            if lo <= t < hi:
                w[t - lo, hl + sym] = self.head_gain()
        return w

    def _mtp_proj(self) -> dict:
        D, K = self.D, self.K
        e, h = torch.zeros(D, D), torch.zeros(D, D)
        x = self.R["X"][0] + torch.arange(K)
        e[self.Rm["ONE"][0], self.R["ONE"][0]] = self.ce
        e[self.Rm["XN"][0] + torch.arange(K), x] = self.ce
        h[self.Rm["ONEh"][0], self.R["ONE"][0]] = self.ch
        h[self.Rm["Xh"][0] + torch.arange(K), x] = self.ch
        return {"e_proj.weight": e, "h_proj.weight": h}

    # ---- one tensor ---------------------------------------------------------------

    def _block(self, cx) -> dict:
        """The block's attention and gate tensors (cached for the last block asked)."""
        if self._cache[0] != cx.prefix:
            d = {f"attn.{k}": v for k, v in self.attn(cx).items()}
            d.update({f"ffn.{k}": v for k, v in self.gate(cx).items()})
            d["attn_norm_weight"] = self._norm_w(cx)
            d["ffn_norm_weight"] = self._norm_w(cx)
            if cx.prefix == "mtp":
                d.update(self._mtp_proj())
            self._cache = (cx.prefix, d)
        return self._cache[1]

    def value(self, path: str, shape: tuple) -> torch.Tensor:
        """The dense value of module path ``path`` (as `make_dummy_v4.param_shapes` names
        it). Anything the program does not use is 0 (a norm weight or mHC scale: 1)."""
        t = self._value(path, shape)
        if tuple(t.shape) != tuple(shape):
            raise ValueError(f"{path}: built {tuple(t.shape)}, the model has {tuple(shape)}")
        return t

    def _value(self, path: str, shape: tuple) -> torch.Tensor:
        if path == "embed.weight":
            return self.embed_rows(0, shape[0])
        if path == "lm_head.weight":
            return self.head_rows(0, shape[0])
        if path.startswith("blocks."):
            _, li, rest = path.split(".", 2)
            cx = self.ctx[int(li)]
        elif path.startswith("mtp."):
            cx, rest = self.mtp, path[4:]
        else:
            cx, rest = None, path
        leaf = rest.rsplit(".", 1)[-1]
        if cx is not None and ".experts." in rest:
            e, name = rest.split(".experts.")[1].split(".")[:2]
            key = (cx.prefix, int(e))
            if self._expert_cache[0] != key:          # w1, w2, w3 come one after another
                self._expert_cache = (key, self.expert(cx, int(e)))
            return self._expert_cache[1][int(name[1]) - 1]
        if cx is not None and ".shared_experts." in rest:
            return self.shared(cx)[int(rest.split(".shared_experts.")[1][1]) - 1]
        if cx is not None and rest in self._block(cx):
            return self._block(cx)[rest]
        if "tid2eid" in leaf:
            return torch.zeros(shape, dtype=torch.int64)
        if "norm" in rest or leaf.endswith("_scale"):
            return torch.ones(shape)
        return torch.zeros(shape)

    def describe(self) -> dict:
        """For dummy_v4.json: the parameters and the expected rates. `ProgramValues.describe`
        adds the taps' margins as stored."""
        K, tb = self.K, self.tb
        return {"mode": "program", "K": K, "seed": self.seed, "live_tokens": tb.live,
                "accept": tb.n_easy / (K * (K + 1)), "table_accept": tb.accept,
                "eos_cells": tb.eos_cells,
                "eos_rate_per_token": tb.eos_cells / (K * (K + 1)), "far": tb.far,
                "addresses": tb.addr, "offsets": tb.offs,
                "pos_gain": self.pos_gain, "carrier": self.cc, "max_ctx": self.max_ctx,
                "head_gain": self.head_gain(), "kernel_files": sorted(self.kernels_read)}

    def fetch_rows(self, cx) -> list:
        """One record per query pattern of the block: ``(fetch index, head, output register,
        symbol column of wq_b, family, kind, centre offset)``. A fixed tap has one pattern
        (column 0); an address head one per symbol (columns 1..K)."""
        rows = []
        for fi, (out, _src, fam, how) in enumerate(cx.fetch):
            h = self.head_slots(cx)[fi]
            if how[0] == "off":
                rows.append((fi, h, out, 0, "win", "win", float(how[1])))
            elif how[0] == "recent":
                rows.append((fi, h, out, 0, "comp", "recent", 0.0))
            else:
                for sym, (kd, n) in enumerate(self.tb.addr[out]):
                    rows.append((fi, h, out, 1 + sym, "comp" if kd == "comp" else "win",
                                 "nth" if kd == "comp" else "win",
                                 4 * n + 4.5 if kd == "comp" else float(n)))
        return rows


# ---- the scramble: the same program, spread over every coordinate ---------------

# Module-path leaves whose COLUMNS are hidden coordinates (they read the stream), whose ROWS
# are (they write it), and the per-coordinate norm weights. e_proj / h_proj do both.
_READS = ("embed.weight", "lm_head.weight", "attn.wq_a.weight", "attn.wkv.weight",
          "compressor.wkv.weight", "compressor.wgate.weight", "indexer.weights_proj.weight",
          "ffn.gate.weight", "w1.weight", "w3.weight", "e_proj.weight", "h_proj.weight")
_WRITES = ("attn.wo_b.weight", "w2.weight", "e_proj.weight", "h_proj.weight")
_NORMS = ("attn_norm_weight", "ffn_norm_weight", "final_norm_weight", "enorm_weight",
          "hnorm_weight", "mtp.norm_weight")


class Scramble:
    """Seeded permutations that move the program off the first coordinates without changing
    what it computes:

      * hidden: a signed permutation of the D stream coordinates. The stream passes through
        linear maps and RMSNorms only (the mHC mix is constant: ``hc_*_fn`` is 0), and both
        commute with a signed permutation when the norm weights are permuted too;
      * experts: a permutation of each block's routed experts (the router rows, the bias and
        the ``tid2eid`` entries follow);
      * neurons: a permutation of each block's expert-intermediate units (one per block, the
        shared expert included).
    The heads are placed by `Program.head_slots`.

    So the coordinates the program uses are spread over all of D, and the used neurons over
    the whole expert width: a kernel that mishandles a column range, an expert or a tile of
    the intermediate changes the tokens. The unused coordinates, heads and neurons still
    hold exact zeros (see the plan, §11, "not done")."""

    def __init__(self, cfg: dict, seed: int):
        self.D, self.M, self.inter = (cfg["hidden_size"], cfg["n_routed_experts"],
                                      cfg["moe_intermediate_size"])
        self.seed = seed
        g = self.gen("hidden")
        self.perm = torch.randperm(self.D, generator=g)
        self.sign = torch.randint(0, 2, (self.D,), generator=g).float() * 2 - 1

    def gen(self, *key) -> torch.Generator:
        h = hashlib.sha256(repr((self.seed, "scramble") + key).encode()).digest()
        return torch.Generator().manual_seed(int.from_bytes(h[:8], "little") >> 1)

    def experts(self, prefix: str) -> list:
        """``sigma``: logical expert e is stored at index ``sigma[e]``."""
        return torch.randperm(self.M, generator=self.gen("experts", prefix)).tolist()

    def neurons(self, prefix: str) -> torch.Tensor:
        return torch.randperm(self.inter, generator=self.gen("neurons", prefix))

    def cols(self, w: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(w)
        out[..., self.perm] = w * self.sign.to(w.dtype)
        return out

    def rows(self, w: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(w)
        out[self.perm] = w * self.sign.to(w.dtype)[:, None]
        return out

    def norm(self, w: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(w)
        out[self.perm] = w
        return out

    def hidden(self, path: str, t: torch.Tensor) -> torch.Tensor:
        """``t`` (the value of ``path``) in scrambled hidden coordinates."""
        if path.endswith(_NORMS):
            return self.norm(t)
        if path.endswith(_READS):
            t = self.cols(t)
        if path.endswith(_WRITES):
            t = self.rows(t)
        return t


def _block_of(path: str) -> str:
    """``blocks.N`` or ``mtp`` (the prefix `Program`'s contexts use), else ""."""
    if path.startswith("blocks."):
        return ".".join(path.split(".")[:2])
    return "mtp" if path.startswith("mtp.") else ""


class ProgramValues:
    """What the builder writes for the ``consistent`` preset: `Program`'s values under
    `Scramble`, plus seeded noise on every lm_head row (`HEAD_NOISE`).

    THE HEAD NOISE. Without it every head row but the 17 live ones is exactly zero, so the
    LM head and the sampler see a vocabulary of identical logits. Each row gets N(0, s^2)
    entries with s = HEAD_NOISE / sqrt(D): on the final hidden state (rms 1) a row's noise
    logit has standard deviation HEAD_NOISE. The winning logit is at least 16 above the rest
    without it (`Program.top_logit`). With it, `expected_head_gap` gives over 300 positions at
    16: min 14.1, median 14.9 at V4-Flash's 129,280 rows; min 14.4 at 1,024 rows (measured
    through the model at 1,024 rows, full widths: min 14.58).

    The noise is drawn with CPU `torch.randn` from seeded generators. Its bytes on another
    CPU architecture (ARM) are not measured."""

    HEAD_NOISE = 0.25
    EMB_BLOCK = 8192

    def __init__(self, cfg: dict, seed: int = 0, **params):
        self.cfg, self.seed = cfg, seed
        self.program = Program(cfg, seed, **params)
        self.sc = Scramble(cfg, seed)
        self._sigma = {}

    def sigma(self, prefix: str) -> list:
        if prefix not in self._sigma:
            self._sigma[prefix] = self.sc.experts(prefix)
        return self._sigma[prefix]

    def value(self, path: str, shape: tuple) -> torch.Tensor:
        if path == "embed.weight":
            return self._rows(shape, self.program.embed_rows, noise=False)
        if path == "lm_head.weight":
            return self._rows(shape, self.program.head_rows, noise=True)
        prefix = _block_of(path)
        if ".ffn.experts." in path:
            head, rest = path.split(".ffn.experts.")
            e, leaf = rest.split(".", 1)
            logical = self.sigma(prefix).index(int(e))
            t = self.program.value(f"{head}.ffn.experts.{logical}.{leaf}", shape)
        else:
            t = self.program.value(path, shape)
        if path.endswith(("ffn.gate.weight", "ffn.gate.bias")):
            out = torch.empty_like(t)
            out[self.sigma(prefix)] = t
            t = out
        elif path.endswith("ffn.gate.tid2eid"):
            t = torch.tensor(self.sigma(prefix), dtype=torch.int64)[t]
        if path.endswith(("w1.weight", "w3.weight", "w2.weight")) and ".ffn." in path:
            nu = self.sc.neurons(prefix)
            out = torch.empty_like(t)
            if path.endswith("w2.weight"):
                out[:, nu] = t
            else:
                out[nu] = t
            t = out
        return self.sc.hidden(path, t)

    def _rows(self, shape: tuple, rows, noise: bool) -> torch.Tensor:
        """The embedding or the head, built and stored in bf16 one block of rows at a time
        (the full fp32 matrix is 2.1 GB at V4-Flash's vocabulary)."""
        out = torch.empty(shape, dtype=torch.bfloat16)
        s = self.HEAD_NOISE / math.sqrt(shape[1])
        for bi, lo in enumerate(range(0, shape[0], self.EMB_BLOCK)):
            hi = min(lo + self.EMB_BLOCK, shape[0])
            w = rows(lo, hi)
            if noise:
                w = w + s * torch.randn(w.shape, generator=self.sc.gen("head-noise", bi))
            out[lo:hi] = self.sc.cols(w).to(torch.bfloat16)
        return out

    def describe(self, fp8: tuple | None = None) -> dict:
        """For dummy_v4.json. ``fp8``: the module-path suffixes the build stores as FP8 (the
        preset's); with it, the taps' margins as designed and as stored (`tap_margins`)."""
        # The margins first: they read every pattern, so ``kernel_files`` then names them.
        margins = summarize_margins(tap_margins(self, fp8)) if fp8 is not None else None
        d = self.program.describe()
        d["scramble"] = {"hidden": "signed permutation", "experts": "per block",
                         "neurons": "per block", "heads": "per block"}
        d["head_noise_logit_sd"] = self.HEAD_NOISE
        if margins is not None:
            d["tap_margins_logits"] = margins
        return d


# ---- the taps' margins, as designed and as stored --------------------------------

def _dequant(path: str, t: torch.Tensor, fp8: tuple) -> torch.Tensor:
    """``t`` as the checkpoint stores it and the loader reads it back: FP8 E4M3 with a
    power-of-two scale per 128 x 128 block when ``path`` is in ``fp8``, else bf16."""
    if not path.endswith(fp8):
        return t.to(torch.bfloat16).float()
    import make_dummy_v4 as D
    q, s = D.quant_fp8_block(t)
    s = s.float() if s.dtype != torch.uint8 else torch.exp2(s.float() - 127)
    s = s.repeat_interleave(D.FP8_BLOCK, 0)[:t.shape[0]].repeat_interleave(D.FP8_BLOCK, 1)
    return q.float() * s[:, :t.shape[1]]


def tap_margins(pv: ProgramValues, fp8: tuple) -> list:
    """For every query pattern of every block (`Program.fetch_rows`): the margin in logits
    between its head's sink and the scores of the rows it must take and must not take, on
    the dense values (``designed``) and on the values as stored (``stored``: the query
    pattern in ``wq_b`` and the key carrier in ``wkv`` / ``compressor.wkv`` after the
    checkpoint's rounding, `_dequant`).

    The score of a key row ``delta`` positions back is ``Re sum_f q_f conj(k_f)
    exp(i delta theta_f)`` (the query is RMS-normalised per head and the 1/sqrt(512) score
    scale cancels its norm; the key is the carrier after the key norm, content weight 1 and
    rope weight ``pos_gain``, with one content register filled). ``margin`` is the smallest
    of: wanted score - sink, sink - every unwanted score (and - 0, the rows of the other key
    family), and half the gap of each (wanted, later row) pair of the ``recent`` kernel."""
    import make_dummy_v4 as D
    prog, out = pv.program, []
    nope = HEAD_DIM - prog.rd
    shapes = D.param_shapes(prog.cfg)

    def dense(path):
        return prog.value(path, shapes[path])

    def stored(path):
        return _dequant(path, pv.value(path, shapes[path]), fp8)
    for cx in prog.ctx + [prog.mtp]:
        wq_path = f"{cx.prefix}.attn.wq_b.weight"
        wq = {"designed": dense(wq_path), "stored": stored(wq_path)}
        sink = pv.value(f"{cx.prefix}.attn.attn_sink", shapes[f"{cx.prefix}.attn.attn_sink"])
        car = cx.R[cx.car][0]
        col, sign = int(pv.sc.perm[car]), float(pv.sc.sign[car])
        keys = {}
        for fam, path in (("win", f"{cx.prefix}.attn.wkv.weight"),
                          ("comp", f"{cx.prefix}.attn.compressor.wkv.weight")):
            if getattr(cx, fam):
                keys[fam] = {"designed": dense(path)[nope:HEAD_DIM, car].double(),
                             "stored": stored(path)[nope:HEAD_DIM, col].double() * sign,
                             "nf": len(getattr(cx, fam))}
        for fi, h, reg, qcol, fam, kind, centre in prog.fetch_rows(cx):
            p = prog.kernel_problem(cx.ratio, kind)
            th = p["th_all"]
            rec = {"block": cx.prefix, "register": reg, "head": h, "kind": kind,
                   "centre": centre, "sink": float(sink[h])}
            for which in ("designed", "stored"):
                q = wq[which][h * HEAD_DIM + nope:(h + 1) * HEAD_DIM, qcol].double()
                w, nf = keys[fam][which], keys[fam]["nf"]
                k = prog.pos_gain * w / math.sqrt((float(w @ w) + nf) / HEAD_DIM)
                qc = torch.view_as_complex((q / q.norm()).reshape(-1, 2).contiguous())
                kc = torch.view_as_complex(k.reshape(-1, 2).contiguous())
                amp = qc * kc.conj()

                def score(deltas):
                    d = torch.as_tensor(list(deltas), dtype=torch.float64)
                    if not len(d):
                        return d
                    return (amp[None] * torch.polar(torch.ones_like(th)[None],
                                                    d[:, None] * th[None])).real.sum(1)
                shift = centre
                parts = [float(score([x + shift for x in p["pos"]]).min()) - rec["sink"]]
                neg = score([x + shift for x in p["neg"]])
                losers = ([float(neg.max())] if len(neg) else []) + [0.0] * p["zero_rows"]
                if losers:
                    parts.append(rec["sink"] - max(losers))
                if p["pairs"]:
                    a = score([x for x, _ in p["pairs"]])
                    b = score([y for _, y in p["pairs"]])
                    parts.append(float((a - b).min()) / 2)
                rec[which] = min(parts)
            out.append(rec)
    return out


def summarize_margins(rows: list) -> dict:
    """``{block.register.kind: [designed, stored]}``, the smallest margin over the register's
    patterns of that kind, in logits, rounded to 0.1."""
    out = {}
    for r in rows:
        key = f"{r['block']}.{r['register']}.{r['kind']}"
        d, s = out.get(key, [math.inf, math.inf])
        out[key] = [min(d, round(r["designed"], 1)), min(s, round(r["stored"], 1))]
    return out


def expected_head_gap(vocab: int, rows: int = 300, top: float = 16.0, seed: int = 0) -> dict:
    """The top-two logit gap the head noise leaves, by Monte Carlo: per position, ``top`` plus
    the winner's own noise minus the largest of the other ``vocab - 1`` noise logits, each
    N(0, HEAD_NOISE^2) (exact in distribution: the noise rows are i.i.d. Gaussian and the final
    hidden state has rms 1). ``top`` is the program's gap before noise (16 at its lowest).
    Returns the min, 1st percentile and median over ``rows`` positions."""
    g = torch.Generator().manual_seed(seed)
    s = ProgramValues.HEAD_NOISE
    gaps = []
    for _ in range(rows):
        n = torch.randn(vocab, generator=g) * s
        gaps.append(top + float(n[0]) - float(n[1:].max()))
    gaps.sort()
    return {"min": gaps[0], "p1": gaps[max(0, rows // 100 - 1)], "median": gaps[rows // 2]}


# ---- maintenance: design the RoPE patterns again ------------------------------------

def regenerate_kernels(configs: list) -> list:
    """Design every RoPE pattern ``configs`` read and write it to `KERNEL_DIR` (a file that
    exists is kept: delete it first to design it again). Returns the names read."""
    names = set()
    for cfg in configs:
        prog = Program(cfg, 0, design=True)
        for cx in prog.ctx + [prog.mtp]:
            prog.attn(cx)
        names |= prog.kernels_read
    return sorted(names)


def kernel_configs(caps: list | None = None) -> list:
    """The configs whose patterns are checked in: the preset at full width and at the narrow
    width (`make_dummy_v4.py --preset consistent --width narrow`, the tests' build), at every
    cap in ``caps`` (None: `supported_caps`, the checked-in ones). A cap that is not checked
    in yet gives the configs `regenerate_kernels` designs its patterns for."""
    import make_dummy_v4 as D
    base = [D.consistent(tokenizer="bytes").config, D.consistent(width="narrow").config]
    return [dict(cfg, max_position_embeddings=cap)
            for cap in (supported_caps() if caps is None else caps) for cfg in base]


def main(argv=None) -> int:
    import argparse
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="Maintenance of the consistent dummy's program.")
    ap.add_argument("--regenerate-kernels", action="store_true",
                    help=f"design the missing RoPE patterns into {KERNEL_DIR}")
    ap.add_argument("--margins", action="store_true",
                    help="print the taps' margins (designed and as stored) at full width")
    ap.add_argument("--model", help="with --margins: a built consistent directory, whose config "
                                    "(its context cap included), seed, eos_cells and live tokens "
                                    "are used")
    ap.add_argument("--max-ctx", type=int,
                    help=f"with --regenerate-kernels: design the patterns of this context cap "
                         f"(default: the checked-in caps, {supported_caps()}); with --margins "
                         f"and no --model: the build at this cap (default {MAX_CTX})")
    a = ap.parse_args(argv)
    if a.model and not a.margins:
        ap.error("--model goes with --margins")
    if a.max_ctx is not None and (a.model or not (a.margins or a.regenerate_kernels)):
        ap.error("--max-ctx goes with --regenerate-kernels, or with --margins without --model "
                 "(a built directory carries its own cap)")
    if a.regenerate_kernels:
        caps = None if a.max_ctx is None else [a.max_ctx]
        for name in regenerate_kernels(kernel_configs(caps)):
            print(name)
    if a.margins:
        import make_dummy_v4 as D
        try:
            pre = D.consistent(tokenizer="bytes", max_ctx=a.max_ctx)
        except ValueError as e:
            ap.error(str(e))
        cfg, seed, params = pre.config, 0, {}
        if a.model:
            with open(os.path.join(a.model, "config.json")) as f:
                cfg = json.load(f)
            tb = tables_of(a.model)
            seed, params = tb.seed, {"eos_cells": tb.eos_cells, "live": tb.live}
            print(f"{a.model}: live tokens {tb.live}")
        cap = cfg.get("max_position_embeddings", MAX_CTX)
        if a.model and cap not in supported_caps():
            ap.error(f"{a.model} has context cap {cap}, and no RoPE patterns are checked in for "
                     f"it (checked in: {supported_caps()}). Rebuild the directory with "
                     f"make_dummy_v4.py (--max-ctx one of those), or design its patterns with "
                     f"--regenerate-kernels --max-ctx {cap}")
        print(f"context cap {cap} (the nth and recent patterns' design range)")
        for k, (d, s) in summarize_margins(
                tap_margins(ProgramValues(cfg, seed, **params), pre.fp8)).items():
            print(f"{k:32s} designed {d:6.1f}  stored {s:6.1f}")
        for vocab in (1024, pre.config["vocab_size"]):
            print(f"expected top-two gap, vocabulary {vocab}: {expected_head_gap(vocab)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
