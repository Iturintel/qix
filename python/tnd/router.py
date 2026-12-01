"""Cascade-aware OpenAI-compatible router: send each workload to the engine that wins it.

TND's server has a decode-time acceleration TRT-LLM structurally lacks —
**cascade shared-prefix attention** (up to 3.27x tok/s / -68% J/token on
concurrent long-shared-prefix batches; PR #248). TRT-LLM cannot match it: its KV
manager does not share physical pages across identical-prefix requests (D-026).
Conversely TRT-LLM is a strong, well-tuned general decoder for diverse traffic.

This router fronts BOTH as one OpenAI endpoint and routes per request:

  * A request whose **shared prefix is long** (>= ``--min-prefix-tokens``, default
    768 = TND's 48-block cascade floor) AND that belongs to a **concurrent cohort**
    of >= ``--min-shared-seqs`` (default 4) requests carrying the SAME prefix
    -> **TND server** (the cohort co-decodes and cascade engages).
  * Everything else (unique prompts, short prefixes, low concurrency) -> **TRT-LLM**.

The gate mirrors TND's engine-authoritative cascade gate
(``csrc/core/batch_assembler.cpp``: ``num_cascade_blocks >= 48`` tokens/16,
``4 <= num_decodes <= 64``) so the router only diverts traffic that will actually
cascade.

The routing POLICY (:class:`RouterPolicy`) is pure-stdlib and unit-testable with
no network/framework. The HTTP proxy (:func:`serve`) lazily imports ``aiohttp``.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Prefix signature — what makes two requests "share a prefix".
# ---------------------------------------------------------------------------
# For chat: the shared context is every message EXCEPT the final turn (the
# system prompt + retrieved context + history the cohort has in common; the
# last user turn is the per-request "question"). For a single-message chat or a
# raw completion, the whole prompt is the candidate prefix. Token count is
# estimated at ~4 chars/token (tokenizer-free by design so the router stays a
# thin, model-agnostic proxy).

_CHARS_PER_TOKEN = 4


def prefix_signature(payload: dict[str, Any]) -> tuple[str, int]:
    """Return ``(prefix_key, est_prefix_tokens)`` for an OpenAI request body.

    ``prefix_key`` is a hash: two requests sharing the same leading context
    hash to the same key. ``est_prefix_tokens`` estimates that shared prefix's
    length. Unparseable / empty -> ``("", 0)`` (routes to TRT-LLM).
    """
    msgs = payload.get("messages")
    if isinstance(msgs, list) and msgs:
        # Shared prefix = all but the final turn (>=2 turns), else the whole thing.
        shared = msgs[:-1] if len(msgs) > 1 else msgs
        text = "\n".join(
            f"{m.get('role', '')}:{m.get('content', '')}"
            for m in shared
            if isinstance(m, dict)
        )
    else:
        prompt = payload.get("prompt", "")
        if isinstance(prompt, list):  # OpenAI allows an array of prompts/tokens
            prompt = "\n".join(str(p) for p in prompt)
        text = str(prompt)
    if not text:
        return "", 0
    key = hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()
    return key, len(text) // _CHARS_PER_TOKEN


# ---------------------------------------------------------------------------
# Session key — which conversation a request belongs to.
# ---------------------------------------------------------------------------
# prefix_signature hashes every turn but the last. In a multi-turn agent
# conversation that text grows every turn, so its key changes every turn, and
# a prefix-affine router sends each turn to a different rank, away from the KV
# that rank already holds. The session key hashes only what stays fixed for the
# life of a conversation: a session id the client sends, else the ``user``
# field plus the first system message and the first user message.
# csrc/distributed/node_router.cpp:node_session_key implements the same rule,
# and the tests pin both to the same values.

SESSION_HEADER = "x-session-id"
_SESSION_PROMPT_CHARS = 4096
_SEP = "\x1f"


def _compact_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True,
                      ensure_ascii=False)


def canon_content(content: Any) -> str:
    """One string for a chat ``content`` value, the same in Python and C++.

    A string stays as it is. A list joins with ``\\n`` its string parts and
    the ``text`` of each ``{"type": "text"}`` part; any other part (an image,
    a tool result) becomes compact JSON with sorted keys. ``None`` is ``""``.
    Any other value is compact JSON.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif (isinstance(part, dict) and part.get("type") == "text"
                  and isinstance(part.get("text"), str)):
                parts.append(part["text"])
            else:
                parts.append(_compact_json(part))
        return "\n".join(parts)
    return _compact_json(content)


def _header(headers: Mapping[str, str] | None, name: str) -> str:
    if not headers:
        return ""
    for k, v in headers.items():
        if k.lower() == name:
            return v.strip() if isinstance(v, str) else ""
    return ""


def session_key(payload: dict[str, Any],
                headers: Mapping[str, str] | None = None) -> tuple[str, int]:
    """Return ``(session_key, est_prompt_tokens)`` for an OpenAI request body.

    In order of priority:

    1. the ``x-session-id`` header;
    2. for chat: sha1 of the ``user`` field, the first system (or developer)
       message and the first user message. These never change as the
       conversation grows;
    3. for completions: sha1 of the ``user`` field and the first 4,096
       characters of the prompt (the first prompt of a list).

    ``("", 0)`` when the request carries none of these.
    """
    sid = _header(headers, SESSION_HEADER)
    user = payload.get("user")
    user = user if isinstance(user, str) else ""
    msgs = payload.get("messages")
    est_chars = 0
    if isinstance(msgs, list) and msgs:
        first_system = first_user = None
        for m in msgs:
            if not isinstance(m, dict):
                continue
            c = m.get("content")
            est_chars += len(c) if isinstance(c, str) else 0
            role = m.get("role")
            if first_system is None and role in ("system", "developer"):
                first_system = c
            elif first_user is None and role == "user":
                first_user = c
        text = ""
        if first_system is not None or first_user is not None or user:
            text = (f"user={user}{_SEP}system={canon_content(first_system)}"
                    f"{_SEP}first_user={canon_content(first_user)}")
    else:
        prompt = payload.get("prompt")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else None
        if prompt is None:
            head = ""
        elif isinstance(prompt, str):
            head = prompt[:_SESSION_PROMPT_CHARS]
            est_chars = len(prompt)
        else:
            head = _compact_json(prompt)[:_SESSION_PROMPT_CHARS]
        text = f"user={user}{_SEP}prompt={head}" if (head or user) else ""
    if sid:
        text = f"session-id={sid}"
    if not text:
        return "", 0
    key = hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()
    return key, est_chars // _CHARS_PER_TOKEN


# ---------------------------------------------------------------------------
# Cohort tracker — how many concurrent requests share a prefix right now.
# ---------------------------------------------------------------------------


@dataclass
class _KeyState:
    inflight: int = 0            # requests currently proxied under this key
    arrivals: list[float] = field(default_factory=list)  # recent arrival times
    hot_until: float = 0.0       # sticky: routed-to-TND window end


class RouterPolicy:
    """Decides ``"tnd"`` vs ``"trtllm"`` per request; thread-safe.

    A prefix is cascade-favorable when it is long enough AND enough same-prefix
    requests are co-resident. ``window_s`` bounds "concurrent": arrivals older
    than the window are pruned. Once a key crosses the cohort threshold it is
    pinned to TND for ``sticky_s`` (a sustained RAG/agentic load keeps landing on
    TND even as the instantaneous count fluctuates, which is exactly when its KV
    pages stay shared and cascade keeps firing).
    """

    def __init__(
        self,
        min_prefix_tokens: int = 768,
        min_shared_seqs: int = 4,
        max_shared_seqs: int = 64,
        window_s: float = 2.0,
        sticky_s: float = 5.0,
    ) -> None:
        self.min_prefix_tokens = min_prefix_tokens
        self.min_shared_seqs = min_shared_seqs
        self.max_shared_seqs = max_shared_seqs
        self.window_s = window_s
        self.sticky_s = sticky_s
        self._keys: dict[str, _KeyState] = {}
        self._lock = threading.Lock()

    def _live_count(self, st: _KeyState, now: float) -> int:
        st.arrivals = [t for t in st.arrivals if now - t <= self.window_s]
        # Concurrency = still-in-flight + those that arrived within the window.
        return max(st.inflight, len(st.arrivals))

    def decide(self, key: str, est_tokens: int, now: float | None = None) -> str:
        """Route decision. Records the arrival; call :meth:`release` when done."""
        if now is None:
            now = time.monotonic()
        if not key or est_tokens < self.min_prefix_tokens:
            return "trtllm"
        with self._lock:
            st = self._keys.setdefault(key, _KeyState())
            st.arrivals.append(now)
            st.inflight += 1
            live = self._live_count(st, now)
            hot = now < st.hot_until
            # Engage TND for a forming/hot cohort within cascade's concurrency band.
            if (live >= self.min_shared_seqs or hot) and live <= self.max_shared_seqs:
                st.hot_until = now + self.sticky_s
                return "tnd"
            return "trtllm"

    def release(self, key: str) -> None:
        """Mark a request done (decrement in-flight)."""
        if not key:
            return
        with self._lock:
            st = self._keys.get(key)
            if st and st.inflight > 0:
                st.inflight -= 1

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"tracked_keys": len(self._keys),
                    "inflight": sum(s.inflight for s in self._keys.values())}


# ---------------------------------------------------------------------------
# HTTP proxy (aiohttp) — thin streaming passthrough around the policy.
# ---------------------------------------------------------------------------


def serve(
    tnd_url: str,
    trtllm_url: str,
    host: str = "127.0.0.1",
    port: int = 8080,
    policy: RouterPolicy | None = None,
) -> None:
    """Run the router: an OpenAI-compatible server that proxies to tnd/trtllm."""
    import aiohttp
    from aiohttp import web

    policy = policy or RouterPolicy()
    upstreams = {"tnd": tnd_url.rstrip("/"), "trtllm": trtllm_url.rstrip("/")}

    async def _proxy(request: "web.Request") -> "web.StreamResponse":
        try:
            payload = await request.json()
        except Exception:
            return web.json_response({"error": "invalid JSON body"}, status=400)
        key, est = prefix_signature(payload)
        dest = policy.decide(key, est)
        target = f"{upstreams[dest]}{request.rel_url.path}"
        session: aiohttp.ClientSession = request.app["session"]
        try:
            async with session.post(target, json=payload) as up:
                out = web.StreamResponse(status=up.status)
                # Preserve content-type (text/event-stream for SSE, else json).
                ct = up.headers.get("Content-Type")
                if ct:
                    out.content_type = ct.split(";")[0]
                out.headers["X-TND-Route"] = dest
                out.headers["X-TND-Prefix-Tokens"] = str(est)
                await out.prepare(request)
                async for chunk in up.content.iter_any():
                    await out.write(chunk)
                await out.write_eof()
                return out
        except aiohttp.ClientError as e:
            return web.json_response(
                {"error": f"upstream {dest} ({target}) unreachable: {e}"}, status=502)
        finally:
            policy.release(key)

    async def _models(request: "web.Request") -> "web.Response":
        session: aiohttp.ClientSession = request.app["session"]
        try:
            async with session.get(f"{upstreams['trtllm']}/v1/models") as up:
                return web.json_response(await up.json(), status=up.status)
        except aiohttp.ClientError:
            return web.json_response({"object": "list", "data": []})

    async def _health(_: "web.Request") -> "web.Response":
        return web.json_response({"status": "ok", **policy.stats()})

    async def _on_startup(app: "web.Application") -> None:
        app["session"] = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, sock_read=None))

    async def _on_cleanup(app: "web.Application") -> None:
        await app["session"].close()

    app = web.Application()
    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)
    app.router.add_post("/v1/chat/completions", _proxy)
    app.router.add_post("/v1/completions", _proxy)
    app.router.add_get("/v1/models", _models)
    app.router.add_get("/health", _health)
    print(f"[tnd.router] cascade-aware router on {host}:{port} | "
          f"tnd={upstreams['tnd']} trtllm={upstreams['trtllm']} | "
          f"gate: prefix>={policy.min_prefix_tokens}tok, "
          f"{policy.min_shared_seqs}<=cohort<={policy.max_shared_seqs}")
    if host in ("localhost", "::1") or host.startswith("127."):
        print("[tnd.router] listening on loopback only; pass --host 0.0.0.0 to listen on "
              "every interface")
    web.run_app(app, host=host, port=port, print=None)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Cascade-aware OpenAI router (tnd vs trtllm).")
    p.add_argument("--tnd-url", default=os.environ.get("TND_ROUTER_TND_URL", "http://127.0.0.1:8000"),
                   help="TND server OpenAI base URL (cascade shared-prefix path).")
    p.add_argument("--trtllm-url", default=os.environ.get("TND_ROUTER_TRTLLM_URL", "http://127.0.0.1:8001"),
                   help="TRT-LLM (trtllm-serve) OpenAI base URL.")
    p.add_argument("--host", default="127.0.0.1",
                   help="Bind address (default 127.0.0.1, this host only; 0.0.0.0 "
                        "listens on every interface).")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--min-prefix-tokens", type=int, default=768,
                   help="Route to TND only when the shared prefix is at least this "
                        "many tokens (default 768 = TND's 48-block cascade floor).")
    p.add_argument("--min-shared-seqs", type=int, default=4,
                   help="Min concurrent same-prefix requests to divert to TND (cascade floor).")
    p.add_argument("--max-shared-seqs", type=int, default=64,
                   help="Above this cohort size, keep on TRT-LLM (cascade smem ceiling).")
    args = p.parse_args()
    policy = RouterPolicy(min_prefix_tokens=args.min_prefix_tokens,
                          min_shared_seqs=args.min_shared_seqs,
                          max_shared_seqs=args.max_shared_seqs)
    serve(args.tnd_url, args.trtllm_url, host=args.host, port=args.port, policy=policy)


if __name__ == "__main__":
    main()
