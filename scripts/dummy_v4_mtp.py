"""What the tiny dummy's MTP block drafts (`scripts/make_dummy_v4.py`): the copy
construction of the default build, and the predicting construction of
``--mtp-accept RATE``.

THE COPY CONSTRUCTION (`follows`, the default; its bytes are pinned). The MTP
block repeats the main model's last token, so a draft is right only where the
text repeats a token: 2.5 % to 47 % of drafts by prompt.

THE PREDICTING CONSTRUCTION (`predicts`, the rest of this text). It makes the
share of right drafts a parameter, about the same on every prompt, and keeps
what the tiny preset is for: the main model's tokens still depend on the
context. It changes values only (the same tensors, shapes and storage formats),
so the checkpoint loads through the same engine code.

TERMS. A *draft* is the MTP block's guess for the token after the next one. A
*verify row* feeds the last emitted token and the draft; the draft is *accepted*
when the main model's next token equals it. *Acceptance* is accepted drafts per
verify row.

THE CONSTRUCTION, three parts (`predicts`):

  1. A SUCCESSOR FOR EVERY LIVE TOKEN (`head`). 57 head rows can win: the tokens
     of `ALPHABET` (A-Z, 0-9, 21 punctuation marks). Each has a successor, the
     next character of `ALPHABET` ("$" goes back to "A"). The successor's head
     row holds ``gain / sqrt(D)`` x the unit embedding of the token (`matched`),
     so the final hidden state, which carries the current token's embedding,
     scores the successor ``gain x cos`` higher. ``cos`` is the cosine between
     the final hidden state and that embedding: 0.40 on average, measured.
     Every live row also holds a unit random direction, made orthogonal to the
     57 embeddings: it scores the context, not the token. The EOS and BOS rows
     are zero, the other rows x 0.05.
  2. A CONTEXT THAT CAN OUTVOTE THE SUCCESSOR (`_sharpen`). In the default draw
     the attention averages many window tokens, so its output hardly changes
     from one position to the next, and the next token is nearly a function of
     the current token alone. Here every main layer's ``kv_norm`` weight is 8.
     The attention scores are then 8 times wider and the softmax picks a few
     entries; ``wo_b`` x 1/8 keeps the output's size. Measured on unit-norm
     final hidden states: the part that changes with the context is 0.70 rms
     (0.27 in the default draw), and two visits of one token share 0.12 of it
     (0.44). Where a live row's context score beats the successor's, the main
     model emits that token instead: a *departure*.
     WHAT THIS COSTS: the compressed entries keep their own norm weight of 1
     (``attn.compressor.norm.weight``). In a ratio-4 or ratio-128 layer the window
     keys are then 8 times larger than the compressed keys, so the softmax
     rarely picks a compressed entry, and what it does take reaches the output
     x 1/8. A defect in the compressor path changes fewer tokens here than on the
     default build: use the default build for compressor content checks.
  3. AN MTP BLOCK THAT READS THE NEXT TOKEN (`_mtp`). ``e_proj`` is the
     identity, ``h_proj`` 0.1 x the identity, the block's attention and FFN
     outputs x 0.1, its head reduction the main model's. Its input is then the
     next token's embedding, and the shared head scores that token's successor
     highest: the draft is the successor of the next token.

WHAT SETS THE RATE. The draft is right when the main model emits the successor
and wrong at a departure. So acceptance = 1 - the departure rate, and ``gain``
sets the departure rate: a larger gain needs a larger context score to beat it.

THE GAIN IS FITTED TO THE BUILT WEIGHTS (`fit_gain`), not taken from a table.
``cos`` differs by a few percent from seed to seed, and at one fixed gain three
seeds accepted 80 %, 75 % and 74 %. So the builder writes the checkpoint with
`START_GAIN`, loads it on the CPU, runs one prefill forward over `FIT_TOKENS`
tokens of a text that follows the successors and jumps to a random live token at
the wanted departure rate (`teacher_text`), and keeps every final hidden state.
The logits are linear in the gain, so the departure rate on that text is a
function of the gain alone; a bisection finds the gain where it equals
``1 - accept``. The builder then writes the weights again with that gain.

EOS. The EOS row is zero, so its logit is exactly 0. It wins only if every other
logit is negative. In 9,728 tokens measured on the CPU no token outside the 57
was emitted. So EOS is not emitted: every request ends at ``max_tokens``.

RE-ENCODING. No merge of the tiny tokenizer holds an `ALPHABET` character (its
merges join lower-case letters and the space), so a reply made of these tokens
encodes back to the same ids. A chat's next turn then re-sends the reply as the
tokens that were generated.
"""
from __future__ import annotations

import argparse
import math
import os
from unittest import mock

import torch

# The live tokens in successor order. Tiny ids: 2 + the byte.
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,;:!?-+=*/#@%()_~^|$"
LIVE = tuple(2 + ord(c) for c in ALPHABET)
SPECIALS = (0, 1)                   # BOS, EOS: zero head rows
# Recorded in dummy_v4.json. ``kv_norm`` and ``wo_b`` are the main layers' (part 2),
# ``mtp_damp`` and ``h_proj`` the MTP block's (part 3).
GAINS = {"kv_norm": 8.0, "wo_b": 0.125, "live_row": 1.0, "dead_row": 0.05,
         "mtp_damp": 0.1, "h_proj": 0.1}
ACCEPT_MIN, ACCEPT_MAX = 0.5, 0.95  # the option's range; measured at 0.7, 0.8, 0.9 (plan 10.4)
START_GAIN = 8.0                    # the gain of the first write, before the fit
GAIN_MAX = 64.0                     # the bisection's upper end
# The fit's text: 2,048 tokens in one prefill forward, the first 128 left out (their
# window is not full). 1,920 positions put the fitted rate within about 1 point.
FIT_TOKENS, FIT_SKIP, BLOCK = 2048, 128, 128
# One request per forward: the ragged (many-request) roads off, as the dummy's tests run.
STEP_ENV = {"TND_V4_MTP_RAGGED": "0", "TND_V4_RAGGED": "0"}


def follows(vals: dict, damp: float = 0.1) -> None:
    """The copy construction. Make the MTP block repeat the main model's
    prediction, roughly: its input is the main stream (``h_proj`` the identity,
    ``e_proj`` damped), its attention and FFN outputs are damped by ``damp``, and
    its head reduction is the main one. So its draft for p+2 is mostly the main
    model's token for p+1, which a random model that repeats tokens often
    confirms: both accept and reject paths run. Without this a random MTP block
    drafts tokens the main model never emits, and no draft is ever accepted
    (measured: 0 of 47)."""
    for leaf in ("hc_head_fn", "hc_head_base", "hc_head_scale"):
        vals[f"mtp.{leaf}"] = vals[leaf].clone()
    d = vals["mtp.h_proj.weight"].shape[0]
    vals["mtp.h_proj.weight"] = torch.eye(d)
    for path in [p for p in vals if damped(p)]:
        vals[path] = vals[path] * damp


def damped(path: str) -> bool:
    """An MTP-block weight that is damped: ``e_proj``, the attention's output
    projection, every FFN down projection. `make_dummy_v4.FlashValues` builds
    ``e_proj`` itself."""
    return path.startswith("mtp.") and path.endswith(
        ("e_proj.weight", "attn.wo_b.weight", "w2.weight"))


def rate(text: str) -> float:
    """The value of ``--mtp-accept`` (its argparse type): a rate from `ACCEPT_MIN`
    to `ACCEPT_MAX`."""
    try:
        return _in_range(float(text))
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def _in_range(accept: float) -> float:
    if not ACCEPT_MIN <= accept <= ACCEPT_MAX:
        raise ValueError(f"an acceptance of {accept}: takes {ACCEPT_MIN} to {ACCEPT_MAX}")
    return accept


def begin(out: str, preset: str, accept: float | None) -> float | None:
    """What the builder does before it writes into ``out``: `start_gain` (which
    refuses a wrong option before anything changes), then the removal of an
    earlier build's dummy_v4.json. The builder writes that file last, so a build
    that fails part-way leaves none, and the flow cannot read the new weights
    under the old description."""
    gain = start_gain(preset, accept)
    stale = os.path.join(out, "dummy_v4.json")
    if os.path.exists(stale):
        os.remove(stale)
    return gain


def start_gain(preset: str, accept: float | None) -> float | None:
    """The matched-filter gain of the builder's first write when the preset asks
    for an acceptance (`START_GAIN`), else None. Refuses the option on a preset
    other than tiny and a rate outside `ACCEPT_MIN` to `ACCEPT_MAX`."""
    if accept is None:
        return None
    if preset != "tiny":
        raise ValueError("--mtp-accept applies to --preset tiny only")
    _in_range(accept)
    return START_GAIN


def successors() -> dict:
    """``{token id: its successor's id}`` over `LIVE`."""
    return dict(zip(LIVE, LIVE[1:] + LIVE[:1]))


def describe(accept: float, gain: float) -> dict:
    """The ``mtp`` entry of dummy_v4.json for this construction. ``fit`` holds what
    the fitted gain depends on besides the weights, so that another gain on another
    machine can be told from another fit."""
    fit = {"start_gain": START_GAIN, "tokens": FIT_TOKENS, "skip": FIT_SKIP,
           "torch": torch.__version__}
    return {"mode": "predicts", "accept": accept, "succ_gain": gain, "gains": GAINS,
            "fit": fit, "live_tokens": list(LIVE), "alphabet": ALPHABET}


def apply(vals: dict, gain: float | None) -> None:
    """Rewrite the dense values ``vals`` (``{module path: tensor}``, as
    `make_dummy_v4._values` draws them) in place: the copy construction when
    ``gain`` is None (`follows`), else the predicting one at that gain."""
    if gain is None:
        follows(vals)
    else:
        predicts(vals, gain)


def predicts(vals: dict, gain: float) -> None:
    """The predicting construction: the head with the matched filter at ``gain``,
    the main layers' attention sharpness, the MTP block."""
    _sharpen(vals)
    vals["lm_head.weight"] = head(vals["lm_head.weight"], vals["embed.weight"], gain)
    _mtp(vals)


def _unit(rows: torch.Tensor) -> torch.Tensor:
    return rows / rows.norm(dim=-1, keepdim=True)


def _sharpen(vals: dict) -> None:
    """Part 2: every main layer's ``kv_norm`` weight x ``kv_norm`` (wider scores, a
    softmax that picks) and ``wo_b`` x ``wo_b`` (the output's size is kept)."""
    for path in [p for p in vals if p.startswith("blocks.")]:
        if path.endswith("attn.kv_norm_weight"):
            vals[path] = vals[path] * GAINS["kv_norm"]
        elif path.endswith("attn.wo_b.weight"):
            vals[path] = vals[path] * GAINS["wo_b"]


def matched(embed: torch.Tensor) -> torch.Tensor:
    """The matched filter per unit gain, ``[vocab, D]`` fp64: the row of each live
    token's successor holds that token's unit embedding / sqrt(D); every other row
    is zero. A hidden state of rms 1 along the embedding scores 1."""
    live = list(LIVE)
    succ = successors()
    out = torch.zeros(embed.shape, dtype=torch.float64)
    out[[succ[t] for t in live]] = _unit(embed[live].double()) / math.sqrt(embed.shape[1])
    return out


def head(drawn: torch.Tensor, embed: torch.Tensor, gain: float) -> torch.Tensor:
    """Part 1: the head. Every row starts as the drawn row's direction (unit norm,
    so a row scores ~ N(0, 1) on a normalised hidden state). Live rows: orthogonal
    to the live embeddings, x ``live_row``. Specials: zero. The rest: x
    ``dead_row``. Then ``gain`` x the matched filter."""
    live = list(LIVE)
    basis, _ = torch.linalg.qr(embed[live].double().T)       # [D, 57], spans the embeddings
    out = _unit(drawn.double()) * GAINS["dead_row"]
    rows = _unit(drawn[live].double())
    out[live] = _unit(rows - (rows @ basis) @ basis.T) * GAINS["live_row"]
    out[list(SPECIALS)] = 0.0
    return (out + gain * matched(embed)).float()


def _mtp(vals: dict) -> None:
    """Part 3: the MTP block reads the next token's embedding and reduces its
    stream as the main model does."""
    for leaf in ("hc_head_fn", "hc_head_base", "hc_head_scale"):
        vals[f"mtp.{leaf}"] = vals[leaf].clone()
    d = vals["mtp.e_proj.weight"].shape[0]
    vals["mtp.e_proj.weight"] = torch.eye(d)
    vals["mtp.h_proj.weight"] = GAINS["h_proj"] * torch.eye(d)
    for path in [p for p in vals if p.startswith("mtp.")]:
        if path.endswith(("attn.wo_b.weight", "w2.weight")):
            vals[path] = vals[path] * GAINS["mtp_damp"]


# ---- the fit ----------------------------------------------------------------

def teacher_text(n: int, accept: float, seed: int) -> list:
    """``n`` live tokens that follow the successors and, at a rate of
    ``1 - accept``, jump to a random live token instead: the text a model with
    that departure rate writes."""
    g = torch.Generator().manual_seed(seed)
    jump = (torch.rand(n, generator=g) < 1.0 - accept).tolist()
    to = torch.randint(len(LIVE), (n,), generator=g).tolist()
    succ, out = successors(), [LIVE[0]]
    for i in range(1, n):
        out.append(LIVE[to[i]] if jump[i] else succ[out[-1]])
    return out


class _Cache:
    num_blocks, block_size = FIT_TOKENS // BLOCK + 2, BLOCK


def final_states(model, env: dict, tokens: list) -> torch.Tensor:
    """The main model's final hidden state at every position of ``tokens``
    (``[n, D]`` fp64): one prefill forward of request 0 on the CPU, the head's
    input kept by a hook. ``env`` is the route environment the model was loaded
    with (`make_dummy_v4.route_env`)."""
    n, seen = len(tokens), []
    hook = model.stack.lm_head.register_forward_pre_hook(lambda mod, args: seen.append(args[0]))
    pos = torch.arange(n)
    try:
        with torch.no_grad(), mock.patch.dict(os.environ, {**STEP_ENV, **env}):
            model(torch.tensor(tokens), pos, kv_cache=_Cache(), slot_mapping=pos + BLOCK,
                  block_table=torch.arange(1, n // BLOCK + 2, dtype=torch.int32)[None],
                  query_start_loc=torch.tensor([0, n]), num_prefills=1, num_decodes=0,
                  max_seq_len=n, spec_slots=torch.tensor([0], dtype=torch.int32))
    finally:
        hook.remove()
    return seen[-1].double().reshape(n, -1)


def departure_rate(states: torch.Tensor, tokens: list, base: torch.Tensor,
                   filt: torch.Tensor):
    """``rate(gain)``: the share of positions where the head ``base + gain x filt``
    does not score the token's successor highest. ``states`` ``[n, D]`` are the
    final hidden states at ``tokens``."""
    succ = successors()
    want = torch.tensor([succ[t] for t in tokens])
    fixed, per_gain = states @ base.T, states @ filt.T

    def rate(gain: float) -> float:
        return float(((fixed + gain * per_gain).argmax(1) != want).double().mean())
    return rate


def solve_gain(rate, accept: float) -> float:
    """The gain where ``rate(gain)`` falls to ``1 - accept``: a bisection, rounded up
    to 3 decimals. Two machines whose sums differ in the last bits then write the
    same gain, unless the step falls within those bits of a 0.001 boundary (this
    PC's WSL and an RTX 5090 node both gave 8.119 for seed 0 at 0.8)."""
    lo, hi = 0.0, GAIN_MAX
    if rate(hi) > 1.0 - accept:
        raise ValueError(f"no gain up to {GAIN_MAX} reaches an acceptance of {accept}")
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if rate(mid) > 1.0 - accept else (lo, mid)
    return math.ceil(hi * 1000) / 1000


def fit_gain(model, env: dict, accept: float, seed: int) -> float:
    """The matched-filter gain at which ``model`` (the checkpoint written with
    `START_GAIN`, loaded on the CPU without its MTP block) departs from the
    successor at a rate of ``1 - accept`` on `teacher_text`."""
    tokens = teacher_text(FIT_TOKENS, accept, seed)
    states = final_states(model, env, tokens)[FIT_SKIP:]
    filt = matched(model.stack.embed.weight.detach())
    base = model.stack.lm_head.weight.detach().double() - START_GAIN * filt
    return solve_gain(departure_rate(states, tokens[FIT_SKIP:], base, filt), accept)
