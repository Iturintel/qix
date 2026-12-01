"""EP DP request router: prefix-affine consistent-hash routing over N TND ranks.

Phase 1 (T7) of the EP capacity plan
(the EP phase 1 capacity design §7): N per-rank
``tnd.serve`` processes (each with ``TND_EP_WORLD_SIZE=N``, ``TND_EP_RANK=r``,
one GPU) sit behind this thin CPU-only proxy, which fronts them as ONE
OpenAI-compatible endpoint.

Routing policy (:class:`DPRouterPolicy`) — pure stdlib, no network:

  * **Prefix affinity.** The request's prefix signature
    (:func:`tnd.router.prefix_signature` — sha1 of the shared leading context)
    is mapped to a rank by rendezvous (HRW) consistent hashing, so same-prefix
    requests land on the rank already holding that prefix's KV — the
    precondition for per-rank prefix-cache hits and cascade decode (the
    cascade gate needs the cohort co-resident on ONE rank). HRW hashes over
    the FULL rank set always: a dead rank is never removed from the ring, so
    a death remaps nobody, and adding/removing a rank moves only ~1/N keys.
  * **Least-inflight fallback.** When the affine rank is loaded past the
    watermark — its inflight count exceeds ``watermark`` x the live-rank
    median AND is at least ``shed_floor`` (default 8, so a forming cascade
    cohort on an idle group is never split) — the request falls back to the
    least-inflight live rank.
  * **Dead-rank semantics — v1 FAILS THE GROUP LOUDLY (explicit Note).** A
    dead rank cannot be isolated (its NCCL peers hang/abort in the next
    collective regardless) and its in-flight KV lives in its own BlockManager
    — EP has no KV transfer, so NO request migration exists. The router
    therefore: excludes dead ranks from fallback selection, and returns **502
    naming the rank** for requests affine to a dead rank — NO silent rerouting
    of prefix-affine traffic, NO migration. In-flight requests on the dead
    rank fail. The OPERATOR restarts the group. Rank failover/migration is a
    non-goal (plan §Non-goals).

The proxy (:func:`serve_dp` / :func:`build_server`) is stdlib-only
(``http.server`` + threads + ``http.client``): routes ``/v1/chat/completions``
and ``/v1/completions`` per the policy, streams SSE token deltas back as
chunked pass-through (no completion buffering), fans in ``/v1/models`` from
the first live rank, and aggregates ``/health`` (per-rank probe -> group
status JSON). A background monitor probes ranks and marks dead/alive
transitions loudly.

Session routing (``--route-key session``, ``TND_ROUTE_KEY=session``; the default since
2026-11-25; ``--route-key prefix`` is everything above). The prefix signature hashes every turn
but the last, so in a multi-turn agent conversation it changes every turn and
each turn lands on a different rank, away from the KV that rank holds. With
``session`` the key is :func:`tnd.router.session_key` (``x-session-id``, else
the ``user`` field + first system + first user message), and placement is
sticky: a new conversation goes to the less loaded of its top
``--session-choices`` HRW ranks and stays pinned there in a session table (idle
TTL, LRU cap). A pinned rank past the shed watermark re-pins the conversation
to the least-loaded live rank, once, instead of bouncing every turn.
Plan: the session router design.

Observability: one grep-able line per routed request —
``[TND-DP] route req=<id> prefix=<hash12> rank=<r> reason=<hash|fallback|dead-excluded>``
(``session=<hash12>`` and ``reason=<session|session-new|session-repin|...>`` in
session mode).
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import itertools
import json
import os
import statistics
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from tnd.router import prefix_signature, session_key

_LOG_PREFIX = "[TND-DP]"
_READ_CHUNK = 65536


def _log(msg: str) -> None:
    print(f"{_LOG_PREFIX} {msg}", flush=True)


# ---------------------------------------------------------------------------
# Policy — rendezvous-hash prefix affinity + least-inflight fallback.
# ---------------------------------------------------------------------------


@dataclass
class RouteDecision:
    """Outcome of :meth:`DPRouterPolicy.decide`."""

    rank: int | None        # chosen upstream rank; None => request must 502
    reason: str             # "hash" | "fallback" | "dead-excluded" |
                            # "session" | "session-new" | "session-repin"
    hashed_rank: int        # rank the prefix is affine to (named in 502 errors)
    prefix_key: str         # prefix signature ("" for unparseable payloads)
    prefix_tokens: int      # estimated shared-prefix tokens (observability)
    inflight: int           # post-decision inflight count on the chosen rank


class DPRouterPolicy:
    """Maps requests to EP ranks; thread-safe.

    ``decide()`` records the arrival (increments the chosen rank's inflight);
    call :meth:`release` when the request finishes. Deaths are reported via
    :meth:`mark_dead` (health probe / upstream connect failure) and never
    remap the hash ring — affine requests 502 loudly instead of rerouting.
    """

    def __init__(self, world_size: int, watermark: float = 2.0,
                 shed_floor: int = 8, spread: float = 0.25,
                 session_choices: int = 2, session_ttl_s: float = 1800.0,
                 session_cap: int = 1_000_000) -> None:
        if world_size < 1:
            raise ValueError("world_size must be >= 1")
        if session_choices < 1:
            raise ValueError("session_choices must be >= 1")
        if session_cap < 1:
            raise ValueError("session_cap must be >= 1")
        self.world_size = world_size
        self.watermark = watermark
        self.shed_floor = shed_floor
        # Shed also when the affine rank carries more than (1 + spread) x the
        # live MEAN. The median watermark alone never fires when half the
        # ranks are hot: 2026-10-10, 128 salted agent clients on 8 copies sat
        # at inflight [62, 59, 58, 10, 1, 63, 1, 2] (median 34, 2x = 68) and
        # three GPUs idled while four queued.
        self.spread = spread
        self.session_choices = session_choices
        self.session_ttl_s = session_ttl_s
        self.session_cap = session_cap
        self._inflight = [0] * world_size
        self._dead: dict[int, str] = {}   # rank -> why it is down
        # session key -> [rank, last_seen]; oldest first (LRU order).
        self._sessions: OrderedDict[str, list] = OrderedDict()
        self._lock = threading.Lock()

    def hash_of(self, key: str) -> int:
        """Rendezvous (HRW) hash of a prefix key over ALL ranks (dead included).

        Deterministic across processes (sha1, no PYTHONHASHSEED dependence).
        Removing rank k from the world moves only keys that were on k; a rank
        DEATH moves nothing (the ring is fixed; the router 502s instead).
        """
        best_rank, best_score = 0, -1
        for r in range(self.world_size):
            h = hashlib.sha1(f"{key}#{r}".encode("utf-8")).digest()
            score = int.from_bytes(h[:8], "big")
            if score > best_score:
                best_rank, best_score = r, score
        return best_rank

    def top_ranks(self, key: str, k: int) -> list[int]:
        """The ``k`` ranks with the highest HRW scores for ``key``, best first.

        ``top_ranks(key, 1) == [hash_of(key)]``.
        """
        scored = []
        for r in range(self.world_size):
            h = hashlib.sha1(f"{key}#{r}".encode("utf-8")).digest()
            scored.append((-int.from_bytes(h[:8], "big"), r))
        scored.sort()
        return [r for _, r in scored[:k]]

    def _over_watermark_locked(self, rank: int, live: list[int]) -> bool:
        """Is ``rank`` loaded enough to shed from? Past the median watermark OR
        past ``(1 + spread) x`` the live mean (the median alone never fires
        when half the ranks are hot; see ``__init__``)."""
        median = statistics.median(self._inflight[r] for r in live)
        mean = sum(self._inflight[r] for r in live) / len(live)
        return (self._inflight[rank] >= self.shed_floor
                and (self._inflight[rank] > self.watermark * median
                     or self._inflight[rank] > (1.0 + self.spread) * mean))

    def _pin_locked(self, key: str, rank: int, now: float) -> None:
        self._sessions[key] = [rank, now]
        self._sessions.move_to_end(key)
        while len(self._sessions) > self.session_cap:
            self._sessions.popitem(last=False)

    def decide_session(self, key: str, est_tokens: int = 0,
                       now: float | None = None) -> RouteDecision:
        """Choose a rank for a request of conversation ``key`` (sticky).

        A pinned, live, not-overloaded rank is returned as is ("session"). An
        overloaded pinned rank re-pins the conversation to the least-loaded
        live rank ("session-repin"). A new or expired conversation goes to the
        less loaded of its top ``session_choices`` HRW ranks, or to the least
        loaded live rank when that one carries fewer in flight ("session-new").
        A pinned rank that died gets dp_router's group-fail answer
        ("dead-excluded", 502). An empty key routes as :meth:`decide` does.
        """
        if not key:
            return self.decide(key, est_tokens)
        now = time.monotonic() if now is None else now
        with self._lock:
            top = self.top_ranks(key, self.session_choices)
            hashed = top[0]
            live = [r for r in range(self.world_size) if r not in self._dead]
            entry = self._sessions.get(key)
            if entry is not None and now - entry[1] > self.session_ttl_s:
                del self._sessions[key]
                entry = None
            if entry is not None:
                rank = entry[0]
                if rank in self._dead:
                    return RouteDecision(None, "dead-excluded", rank, key,
                                         est_tokens, 0)
                reason = "session"
                if self._over_watermark_locked(rank, live):
                    least = min(live, key=lambda r: (self._inflight[r], r))
                    if self._inflight[least] < self._inflight[rank]:
                        rank, reason = least, "session-repin"
            else:
                candidates = [r for r in top if r not in self._dead]
                if not candidates:
                    return RouteDecision(None, "dead-excluded", hashed, key,
                                         est_tokens, 0)
                rank = min(candidates,
                           key=lambda r: (self._inflight[r], top.index(r)))
                # Nothing is cached for a new conversation anywhere: a live rank
                # with fewer in flight than the HRW choice takes it, the first in
                # HRW order among equals (node_router.cpp decide_session).
                order = self.top_ranks(key, self.world_size)
                least = min(live, key=lambda r: (self._inflight[r], order.index(r)))
                if self._inflight[least] < self._inflight[rank]:
                    rank = least
                reason = "session-new"
            self._pin_locked(key, rank, now)
            self._inflight[rank] += 1
            return RouteDecision(rank, reason, hashed, key, est_tokens,
                                 self._inflight[rank])

    def decide(self, key: str, est_tokens: int = 0) -> RouteDecision:
        """Choose a rank for a request with the given prefix signature."""
        with self._lock:
            hashed = self.hash_of(key)
            if hashed in self._dead:
                return RouteDecision(None, "dead-excluded", hashed, key,
                                     est_tokens, 0)
            live = [r for r in range(self.world_size) if r not in self._dead]
            rank, reason = hashed, "hash"
            if self._over_watermark_locked(hashed, live):
                least = min(live, key=lambda r: (self._inflight[r], r))
                if self._inflight[least] < self._inflight[hashed]:
                    rank, reason = least, "fallback"
            self._inflight[rank] += 1
            return RouteDecision(rank, reason, hashed, key, est_tokens,
                                 self._inflight[rank])

    def release(self, rank: int | None) -> None:
        """Mark a proxied request done (decrement that rank's inflight)."""
        if rank is None:
            return
        with self._lock:
            if 0 <= rank < self.world_size and self._inflight[rank] > 0:
                self._inflight[rank] -= 1

    def mark_dead(self, rank: int, detail: str = "") -> bool:
        """Record a rank as down. Returns True only on a live->dead change."""
        with self._lock:
            if rank in self._dead:
                return False
            self._dead[rank] = detail or "unknown"
            return True

    def mark_alive(self, rank: int) -> bool:
        """Record a rank as back up. Returns True only on a dead->live change."""
        with self._lock:
            return self._dead.pop(rank, None) is not None

    def is_alive(self, rank: int) -> bool:
        with self._lock:
            return rank not in self._dead

    def stats(self) -> dict[str, Any]:
        with self._lock:
            ranks = [{"rank": r,
                      "alive": r not in self._dead,
                      "inflight": self._inflight[r],
                      "detail": self._dead.get(r, "")}
                     for r in range(self.world_size)]
        live = sum(1 for r in ranks if r["alive"])
        status = "ok" if live == self.world_size else ("degraded" if live else "down")
        return {"status": status,
                "world": self.world_size,
                "live": live,
                "inflight_total": sum(self._inflight),
                "ranks": ranks}

    def session_count(self) -> int:
        """Conversations pinned right now (session routing)."""
        with self._lock:
            return len(self._sessions)


# ---------------------------------------------------------------------------
# Upstream probing (health monitor + /health aggregation).
# ---------------------------------------------------------------------------


def probe_rank(url: str, timeout_s: float) -> tuple[bool, str]:
    """GET ``<url>/health``. Returns ``(alive, detail)``."""
    parsed = urlparse(url)
    try:
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 80,
                                          timeout=timeout_s)
        conn.request("GET", "/health", headers={"Connection": "close"})
        resp = conn.getresponse()
        resp.read()
        conn.close()
        if 200 <= resp.status < 300:
            return True, "ok"
        return False, f"http {resp.status}"
    except (OSError, http.client.HTTPException) as e:
        return False, f"{type(e).__name__}: {e}"


class _RouterState:
    def __init__(self, upstreams: list[str], policy: DPRouterPolicy,
                 probe_timeout_s: float, connect_timeout_s: float,
                 health_interval_s: float, route_key: str = "session") -> None:
        if route_key not in _ROUTE_KEYS:
            raise ValueError(f"route_key must be one of {_ROUTE_KEYS}, got {route_key!r}")
        self.upstreams = upstreams
        self.policy = policy
        self.route_key = route_key
        self.probe_timeout_s = probe_timeout_s
        self.connect_timeout_s = connect_timeout_s
        self.health_interval_s = health_interval_s
        self.req_ids = itertools.count(1)
        self.stop_event = threading.Event()
        self.monitor_thread: threading.Thread | None = None

    def health_sweep(self) -> None:
        """Probe every rank (in parallel); log and record live/dead changes."""
        with ThreadPoolExecutor(max_workers=len(self.upstreams)) as ex:
            results = list(ex.map(
                lambda r: probe_rank(self.upstreams[r], self.probe_timeout_s),
                range(len(self.upstreams))))
        for r, (alive, detail) in enumerate(results):
            if not alive and self.policy.mark_dead(r, detail):
                _log(f"health rank={r} DOWN ({detail}) — v1 group-fail: "
                     f"rank-{r}-affine requests now 502; no rerouting, no "
                     f"migration; operator restarts the group")
            elif alive and self.policy.mark_alive(r):
                _log(f"health rank={r} UP")

    def _monitor_loop(self) -> None:
        while not self.stop_event.wait(self.health_interval_s):
            self.health_sweep()

    def start_monitor(self) -> None:
        self.monitor_thread = threading.Thread(
            target=self._monitor_loop, name="tnd-dp-health", daemon=True)
        self.monitor_thread.start()

    def stop_monitor(self) -> None:
        self.stop_event.set()
        if self.monitor_thread is not None:
            self.monitor_thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# HTTP proxy — thin streaming passthrough around the policy.
# ---------------------------------------------------------------------------

_PROXY_PATHS = ("/v1/chat/completions", "/v1/completions")
_ROUTE_KEYS = ("prefix", "session")
_FWD_HEADERS = ("content-type", "authorization", "accept")


class _DPHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr: tuple[str, int], state: _RouterState) -> None:
        self.dp_state = state
        super().__init__(addr, _DPHandler)


class _DPHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    # Route lines are our request logging; silence the default access log.
    def log_message(self, fmt: str, *args: Any) -> None:
        return

    @property
    def _st(self) -> _RouterState:
        return self.server.dp_state  # type: ignore[attr-defined]

    # -- helpers ------------------------------------------------------------

    def _send_json(self, status: int, obj: dict[str, Any]) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_502_dead(self, req_id: int, dec: RouteDecision) -> None:
        detail = self._st.policy.stats()["ranks"][dec.hashed_rank]["detail"]
        self._send_json(502, {"error": {
            "message": f"{_LOG_PREFIX} rank {dec.hashed_rank} is DOWN "
                       f"({detail}); v1 group-fail semantics: this request is "
                       f"prefix-affine to the dead rank and is NOT silently "
                       f"rerouted or migrated — restart the rank/group",
            "type": "tnd_dp_rank_dead",
            "rank": dec.hashed_rank,
            "prefix": dec.prefix_key[:12],
            "req": req_id,
        }})

    # -- routed completions -------------------------------------------------

    def do_POST(self) -> None:
        if self.path not in _PROXY_PATHS:
            self._send_json(404, {"error": f"unknown path {self.path}"})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send_json(400, {"error": "missing/invalid Content-Length"})
            return
        body = self.rfile.read(length)
        try:
            payload = json.loads(body)
            if not isinstance(payload, dict):
                raise ValueError("body is not a JSON object")
        except (ValueError, UnicodeDecodeError):
            self._send_json(400, {"error": "invalid JSON body"})
            return

        st = self._st
        if st.route_key == "session":
            key, est = session_key(payload, self.headers)
            dec = st.policy.decide_session(key, est)
            kind = "session"
        else:
            key, est = prefix_signature(payload)
            dec = st.policy.decide(key, est)
            kind = "prefix"
        req_id = next(st.req_ids)
        _log(f"route req={req_id} {kind}={key[:12] or '-'} rank={dec.hashed_rank} "
             f"reason={dec.reason}" +
             (f" chosen={dec.rank} inflight={dec.inflight}"
              if dec.rank is not None else ""))
        if dec.rank is None:
            self._send_502_dead(req_id, dec)
            return

        url = urlparse(st.upstreams[dec.rank])
        conn = http.client.HTTPConnection(url.hostname, url.port or 80,
                                          timeout=st.connect_timeout_s)
        try:
            headers = {k: v for k, v in self.headers.items()
                       if k.lower() in _FWD_HEADERS}
            headers["Content-Length"] = str(len(body))
            conn.request("POST", self.path, body=body, headers=headers)
            if conn.sock is not None:
                conn.sock.settimeout(None)  # no read timeout on long generations
            up = conn.getresponse()
        except (OSError, http.client.HTTPException) as e:
            detail = f"{type(e).__name__}: {e}"
            if st.policy.mark_dead(dec.rank, detail):
                _log(f"upstream rank={dec.rank} unreachable ({detail}) — "
                     f"marking DOWN; v1 group-fail: no rerouting, no migration")
            st.policy.release(dec.rank)
            conn.close()
            self._send_502_dead(req_id, dec)
            return

        try:
            self.send_response(up.status)
            ct = up.headers.get("Content-Type")
            if ct:
                self.send_header("Content-Type", ct)
            self.send_header("X-TND-Route", f"rank{dec.rank}")
            self.send_header("X-TND-DP-Reason", dec.reason)
            self.send_header("X-TND-Prefix-Tokens", str(est))
            # Chunked pass-through: SSE token deltas stream back as they
            # arrive; completions are never buffered.
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            while True:
                data = up.read1(_READ_CHUNK)
                if not data:
                    break
                self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            _log(f"req={req_id} client disconnected mid-stream (rank={dec.rank})")
        finally:
            st.policy.release(dec.rank)
            conn.close()

    # -- fan-in + health aggregation -----------------------------------------

    def do_GET(self) -> None:
        if self.path == "/health":
            self._health()
        elif self.path == "/v1/models":
            self._models()
        else:
            self._send_json(404, {"error": f"unknown path {self.path}"})

    def _health(self) -> None:
        st = self._st
        st.health_sweep()  # fresh probe doubles as the dead/alive source
        status = st.policy.stats()
        for entry in status["ranks"]:
            entry["url"] = st.upstreams[entry["rank"]]
        status["policy"] = {"watermark": st.policy.watermark,
                            "shed_floor": st.policy.shed_floor}
        if st.route_key == "session":   # prefix mode keeps the old shape
            status["policy"].update(route_key=st.route_key,
                                    session_choices=st.policy.session_choices)
            status["sessions"] = st.policy.session_count()
        self._send_json(200, status)

    def _models(self) -> None:
        st = self._st
        for r in range(len(st.upstreams)):
            if not st.policy.is_alive(r):
                continue
            url = urlparse(st.upstreams[r])
            try:
                conn = http.client.HTTPConnection(
                    url.hostname, url.port or 80, timeout=st.probe_timeout_s)
                conn.request("GET", "/v1/models",
                             headers={"Connection": "close"})
                resp = conn.getresponse()
                body = resp.read()
                conn.close()
                if 200 <= resp.status < 300:
                    self._send_json(200, json.loads(body))
                    return
            except (OSError, http.client.HTTPException, ValueError) as e:
                st.policy.mark_dead(r, f"{type(e).__name__}: {e}")
        self._send_json(503, {"error": f"{_LOG_PREFIX} no live ranks to "
                                       f"serve /v1/models"})


def _is_loopback(host: str) -> bool:
    """True when ``host`` binds the loopback interface only."""
    return host in ("localhost", "::1") or host.startswith("127.")


def build_server(upstreams: list[str], host: str = "127.0.0.1", port: int = 8080,
                 policy: DPRouterPolicy | None = None,
                 probe_timeout_s: float = 1.5,
                 connect_timeout_s: float = 5.0,
                 health_interval_s: float = 2.0,
                 route_key: str = "prefix") -> _DPHTTPServer:
    """Build (but not start) the DP router HTTP server."""
    ups = [u.rstrip("/") for u in upstreams]
    policy = policy or DPRouterPolicy(len(ups))
    if policy.world_size != len(ups):
        raise ValueError("policy world_size must match number of upstreams")
    state = _RouterState(ups, policy, probe_timeout_s, connect_timeout_s,
                         health_interval_s, route_key)
    return _DPHTTPServer((host, port), state)


def serve_dp(upstreams: list[str], host: str = "127.0.0.1", port: int = 8080,
             policy: DPRouterPolicy | None = None,
             probe_timeout_s: float = 1.5,
             connect_timeout_s: float = 5.0,
             health_interval_s: float = 2.0,
             route_key: str = "prefix") -> None:
    """Run the DP router (blocking): proxy + background health monitor."""
    server = build_server(upstreams, host, port, policy, probe_timeout_s,
                          connect_timeout_s, health_interval_s, route_key)
    st = server.dp_state
    _log(f"dp router on {host}:{server.server_address[1]} | "
         f"world={len(st.upstreams)} upstreams={st.upstreams} | "
         f"route_key={st.route_key} session_choices={st.policy.session_choices} | "
         f"watermark={st.policy.watermark} shed_floor={st.policy.shed_floor} | "
         f"v1 group-fail: dead rank => loud 502, no rerouting, no migration")
    if _is_loopback(host):
        _log("listening on loopback only; pass --host 0.0.0.0 to listen on every interface")
    st.start_monitor()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        st.stop_monitor()
        server.server_close()


def main() -> None:
    p = argparse.ArgumentParser(
        prog="tnd-dp-router",
        description="EP DP request router: prefix-affine consistent-hash "
                    "proxy over N per-rank tnd.serve OpenAI endpoints.")
    p.add_argument("--upstreams",
                   default=os.environ.get("TND_DP_UPSTREAMS", ""),
                   help="Comma-separated upstream base URLs in rank order "
                        "(or set TND_DP_UPSTREAMS).")
    p.add_argument("--host", default="127.0.0.1",
                   help="Bind address (default 127.0.0.1, this host only; 0.0.0.0 "
                        "listens on every interface).")
    p.add_argument("--port", type=int,
                   default=int(os.environ.get("TND_DP_PORT", "8080")))
    p.add_argument("--watermark", type=float, default=2.0,
                   help="Shed when the affine rank's inflight exceeds "
                        "watermark x live-rank median (default 2.0).")
    p.add_argument("--shed-floor", type=int, default=8,
                   help="...and is at least this many inflight (default 8; "
                        "keeps forming cascade cohorts affine on idle groups).")
    p.add_argument("--route-key", choices=_ROUTE_KEYS,
                   default=os.environ.get("TND_ROUTE_KEY", "session"),
                   help="prefix: hash all turns but the last (default). "
                        "session: keep each conversation on one rank "
                        "(x-session-id, else user + first system + first "
                        "user message). Or set TND_ROUTE_KEY.")
    p.add_argument("--session-choices", type=int, default=2,
                   help="A new conversation goes to the least loaded of its "
                        "top-k HRW ranks (default 2; world size = global "
                        "least-loaded).")
    p.add_argument("--session-ttl", type=float, default=1800.0,
                   help="Seconds a conversation stays pinned after its last "
                        "request (default 1800).")
    p.add_argument("--session-cap", type=int, default=1_000_000,
                   help="Most pinned conversations kept (LRU; default 1M).")
    p.add_argument("--health-interval", type=float, default=2.0,
                   help="Seconds between background rank health probes.")
    p.add_argument("--probe-timeout", type=float, default=1.5,
                   help="Per-rank /health probe timeout (seconds).")
    p.add_argument("--connect-timeout", type=float, default=5.0,
                   help="Upstream connect timeout (seconds).")
    args = p.parse_args()
    upstreams = [u.strip() for u in args.upstreams.split(",") if u.strip()]
    if not upstreams:
        p.error("--upstreams (or TND_DP_UPSTREAMS) is required")
    if args.route_key not in _ROUTE_KEYS:
        p.error(f"--route-key / TND_ROUTE_KEY must be one of {_ROUTE_KEYS}")
    policy = DPRouterPolicy(len(upstreams), watermark=args.watermark,
                            shed_floor=args.shed_floor,
                            session_choices=args.session_choices,
                            session_ttl_s=args.session_ttl,
                            session_cap=args.session_cap)
    serve_dp(upstreams, host=args.host, port=args.port, policy=policy,
             probe_timeout_s=args.probe_timeout,
             connect_timeout_s=args.connect_timeout,
             health_interval_s=args.health_interval,
             route_key=args.route_key)


if __name__ == "__main__":
    main()
