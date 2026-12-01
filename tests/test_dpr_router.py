"""T7 DP-router tests: policy determinism/affinity/fallback/dead semantics,
inflight accounting, health aggregation shape, SSE pass-through chunking.

Stdlib + mock http.server upstreams only — runs anywhere (no GPU, no aiohttp).
"""
import http.client
import io
import json
import sys
import os
import threading
import time
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Prepend the repo python/ dir to sys.path at the top
python_dir = os.path.join(os.path.dirname(__file__), '..', 'python')
sys.path.insert(0, python_dir)

from tnd.dp_router import DPRouterPolicy, build_server, prefix_signature  # noqa: E402


def _chat_payload(tag: str) -> dict:
    # NB: prefix_signature takes all but the FINAL turn as the shared prefix,
    # so the tag must live in the shared (system) turn to vary the key.
    return {"messages": [
        {"role": "system", "content": f"You are a helpful assistant. ctx {tag}"},
        {"role": "user", "content": "question"},
    ]}


def _key_for(policy: DPRouterPolicy, rank: int, start: int = 0) -> str:
    """Deterministically find a prefix key that hashes to `rank`."""
    i = start
    while True:
        key = prefix_signature(_chat_payload(f"k{i}"))[0]
        if policy.hash_of(key) == rank:
            return key
        i += 1


# ---------------------------------------------------------------------------
# Policy: determinism + affinity stability
# ---------------------------------------------------------------------------

class TestAffinity(unittest.TestCase):
    def test_same_prefix_same_rank_deterministic(self):
        key, est = prefix_signature(_chat_payload("a"))
        self.assertTrue(key)
        self.assertGreater(est, 0)
        p = DPRouterPolicy(8)
        ranks = set()
        for _ in range(3):
            d = p.decide(key, est)
            ranks.add(d.rank)
            self.assertEqual(d.reason, "hash")
            self.assertEqual(d.hashed_rank, d.rank)
            p.release(d.rank)
        self.assertEqual(len(ranks), 1, "same prefix must pin one rank")
        # Process-stable (sha1-based): a fresh policy agrees.
        self.assertEqual(DPRouterPolicy(8).hash_of(key), ranks.pop())

    def test_distinct_prefixes_spread_over_ranks(self):
        p = DPRouterPolicy(8)
        seen = {p.hash_of(prefix_signature(_chat_payload(f"s{i}"))[0])
                for i in range(64)}
        self.assertGreaterEqual(len(seen), 4, "hash should spread the ring")

    def test_affinity_stable_under_rank_count_change(self):
        keys = [prefix_signature(_chat_payload(f"m{i}"))[0] for i in range(400)]
        p8, p7 = DPRouterPolicy(8), DPRouterPolicy(7)
        m8 = {k: p8.hash_of(k) for k in keys}
        m7 = {k: p7.hash_of(k) for k in keys}
        moved = [k for k in keys if m8[k] != m7[k]]
        # HRW property: shrinking the world only remaps keys that WERE on the
        # removed rank; every other key keeps its rank exactly.
        self.assertTrue(all(m8[k] == 7 for k in moved),
                        "only keys on the removed rank may move")
        self.assertGreater(len(moved), 0, "sanity: some keys must sit on rank 7")
        self.assertLessEqual(len(moved), len(keys) // 8 * 3,
                             "roughly 1/8 of keys move, not a global reshuffle")


# ---------------------------------------------------------------------------
# Policy: least-inflight fallback past the watermark
# ---------------------------------------------------------------------------

class TestFallback(unittest.TestCase):
    def test_below_watermark_stays_affine(self):
        p = DPRouterPolicy(4, watermark=2.0, shed_floor=2)
        key = _key_for(p, 0)
        d = p.decide(key)          # inflight 0 -> 1 (< floor): hash
        self.assertEqual((d.rank, d.reason), (0, "hash"))
        d = p.decide(key)          # inflight 1 -> 2 (< floor): still hash
        self.assertEqual((d.rank, d.reason), (0, "hash"))

    def test_past_watermark_falls_back_to_least_inflight(self):
        p = DPRouterPolicy(4, watermark=2.0, shed_floor=2)
        key = _key_for(p, 0)
        p.decide(key)
        p.decide(key)              # rank0 inflight now 2
        d = p.decide(key)          # 2 >= floor and 2 > 2.0 * median(2,0,0,0)=0
        self.assertEqual(d.reason, "fallback")
        self.assertNotEqual(d.rank, 0)
        self.assertEqual(d.hashed_rank, 0)
        # Least-inflight among live ranks, lowest-index tie-break: ranks 1..3
        # all sit at 0 inflight, so rank 1 wins.
        self.assertEqual(d.rank, 1)
        self.assertEqual(p.stats()["ranks"][1]["inflight"], 1)

    def test_loaded_group_respects_median(self):
        # Every rank at inflight 2 -> median 2 -> threshold 2*2=4: a rank at
        # 2 is NOT past the watermark, so the request stays affine.
        p = DPRouterPolicy(4, watermark=2.0, shed_floor=2)
        for r in range(4):
            for n in range(2):
                p.decide(_key_for(p, r, start=100 * r + n * 7))
        key = _key_for(p, 0, start=999)
        d = p.decide(key)
        self.assertEqual((d.rank, d.reason), (0, "hash"))


    def test_half_hot_group_sheds_on_the_mean(self):
        # 2026-10-10, 8 copies, 128 salted agent clients: inflight
        # [62, 59, 58, 10, 1, 63, 1, 2]. Median 34 -> 2x = 68, so the
        # median watermark never fired and three ranks idled. The mean is
        # 32; 62 > 1.25 * 32, so an arrival affine to a hot rank sheds to the
        # least-loaded live rank.
        p = DPRouterPolicy(8, watermark=2.0, shed_floor=8, spread=0.25)
        p._inflight = [62, 59, 58, 10, 1, 63, 1, 2]
        key = _key_for(p, 0)
        d = p.decide(key)
        self.assertEqual(d.reason, "fallback")
        self.assertEqual(d.hashed_rank, 0)
        self.assertEqual(d.rank, 4)                       # least inflight (1), lowest index
        # a rank near the mean stays affine
        key3 = _key_for(p, 3)
        d = p.decide(key3)
        self.assertEqual((d.rank, d.reason), (3, "hash"))

    def test_even_group_never_sheds_on_the_mean(self):
        p = DPRouterPolicy(8, watermark=2.0, shed_floor=8, spread=0.25)
        p._inflight = [16] * 8
        for r in range(8):
            d = p.decide(_key_for(p, r, start=500 + r))
            self.assertEqual((d.rank, d.reason), (r, "hash"))


# ---------------------------------------------------------------------------
# Policy: dead-rank exclusion + 502 (group-fail) semantics
# ---------------------------------------------------------------------------

class TestDeadRanks(unittest.TestCase):
    def test_affine_to_dead_rank_502s_loudly_no_reroute(self):
        p = DPRouterPolicy(4)
        key = _key_for(p, 2)
        self.assertTrue(p.mark_dead(2, "probe timeout"))
        d = p.decide(key)
        self.assertIsNone(d.rank, "dead-affine requests 502; never rerouted")
        self.assertEqual(d.reason, "dead-excluded")
        self.assertEqual(d.hashed_rank, 2, "the 502 must NAME the dead rank")
        self.assertEqual(p.stats()["inflight_total"], 0,
                         "rejected requests never count as inflight")
        # Idempotency + revival via a later successful probe.
        self.assertFalse(p.mark_dead(2, "still down"))
        self.assertTrue(p.mark_alive(2))
        d = p.decide(key)
        self.assertEqual((d.rank, d.reason), (2, "hash"))

    def test_fallback_excludes_dead_ranks(self):
        p = DPRouterPolicy(4, watermark=1.0, shed_floor=1)
        p.mark_dead(1, "connection refused")
        key = _key_for(p, 0)
        p.decide(key)              # rank0 inflight 1
        for _ in range(6):         # keep shedding; rank 1 must never appear
            d = p.decide(key)
            self.assertEqual(d.reason, "fallback")
            self.assertIn(d.rank, (2, 3))
            p.release(d.rank)

    def test_all_dead_rejects_everything(self):
        p = DPRouterPolicy(2)
        p.mark_dead(0, "x")
        p.mark_dead(1, "y")
        self.assertIsNone(p.decide("anything").rank)
        self.assertEqual(p.stats()["status"], "down")


# ---------------------------------------------------------------------------
# Policy: inflight accounting
# ---------------------------------------------------------------------------

class TestInflight(unittest.TestCase):
    def test_decide_release_accounting(self):
        p = DPRouterPolicy(2)
        key = _key_for(p, 0)
        p.decide(key)
        p.decide(key)
        st = p.stats()
        self.assertEqual(st["inflight_total"], 2)
        self.assertEqual(st["ranks"][0]["inflight"], 2)
        self.assertEqual(st["ranks"][1]["inflight"], 0)
        p.release(0)
        p.release(0)
        p.release(0)               # never goes negative
        p.release(None)            # rejected request: no-op
        p.release(7)               # out of range: no-op
        self.assertEqual(p.stats()["inflight_total"], 0)

    def test_stats_shape(self):
        p = DPRouterPolicy(3)
        p.mark_dead(1, "boom")
        st = p.stats()
        self.assertEqual(st["status"], "degraded")
        self.assertEqual((st["world"], st["live"]), (3, 2))
        self.assertEqual(len(st["ranks"]), 3)
        entry = st["ranks"][1]
        self.assertEqual(set(entry), {"rank", "alive", "inflight", "detail"})
        self.assertEqual((entry["alive"], entry["detail"]), (False, "boom"))


# ---------------------------------------------------------------------------
# Proxy: mock upstreams (SSE streamer + health + models)
# ---------------------------------------------------------------------------

_SSE_LINES = [b'data: {"choices":[{"delta":{"content":"tok%d"}}]}\n\n' % i
              for i in range(5)] + [b"data: [DONE]\n\n"]


class _MockUpstream(BaseHTTPRequestHandler):
    """Minimal OpenAI-ish upstream: SSE-streaming completions, /health, /v1/models."""
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def _json(self, status, obj):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": "mock-model"}]})
        else:
            self._json(404, {"error": "nope"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        self.rfile.read(n)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for line in _SSE_LINES:
            self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
            self.wfile.flush()
            time.sleep(0.05)  # spaced deltas: buffering would coalesce reads
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


def _start_http(server: ThreadingHTTPServer) -> threading.Thread:
    t = threading.Thread(target=server.serve_forever,
                         kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    return t


class _ProxyFixture(unittest.TestCase):
    """Proxy with 2 upstreams: rank0 = live mock, rank1 = closed port (dead)."""

    def setUp(self):
        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstream)
        _start_http(self.upstream)
        self.up_port = self.upstream.server_address[1]
        # Find a guaranteed-closed port for the dead rank.
        probe = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstream)
        self.dead_port = probe.server_address[1]
        probe.server_close()
        self.policy = DPRouterPolicy(2)
        self.server = build_server(
            [f"http://127.0.0.1:{self.up_port}",
             f"http://127.0.0.1:{self.dead_port}"],
            host="127.0.0.1", port=0, policy=self.policy)
        _start_http(self.server)
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.upstream.shutdown()
        self.upstream.server_close()

    def _post(self, payload: dict) -> http.client.HTTPResponse:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("POST", "/v1/chat/completions", body=json.dumps(payload),
                     headers={"Content-Type": "application/json"})
        return conn.getresponse()


class TestProxy(_ProxyFixture):
    def test_sse_passthrough_chunking_and_route_log(self):
        payload = _chat_payload("stream")
        # Make sure this payload is affine to the LIVE rank.
        while self.policy.hash_of(prefix_signature(payload)[0]) != 0:
            payload = _chat_payload(f"stream-{time.time_ns()}")
        out = io.StringIO()
        with redirect_stdout(out):
            resp = self._post(payload)
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers.get("X-TND-Route"), "rank0")
            self.assertEqual(resp.headers.get("X-TND-DP-Reason"), "hash")
            self.assertIn("text/event-stream",
                          resp.headers.get("Content-Type", ""))
            reads, buf = 0, b""
            while True:
                data = resp.read1(65536)
                if not data:
                    break
                reads += 1
                buf += data
        self.assertGreaterEqual(reads, 3,
                                "SSE must pass through as chunks, not one blob")
        for line in _SSE_LINES:
            self.assertIn(line, buf)
        # Wave-2 grep contract: one route line with prefix/rank/reason.
        self.assertIn("[TND-DP] route req=", out.getvalue())
        self.assertIn("rank=0 reason=hash", out.getvalue())

    def test_dead_rank_502_group_fail_loud(self):
        payload = _chat_payload("d0")
        while self.policy.hash_of(prefix_signature(payload)[0]) != 1:
            payload = _chat_payload(f"d{time.time_ns()}")
        self.policy.mark_dead(1, "simulated death")
        resp = self._post(payload)
        self.assertEqual(resp.status, 502)
        body = json.loads(resp.read())
        msg = body["error"]["message"]
        self.assertIn("rank 1", msg)
        self.assertIn("group-fail", msg)
        self.assertIn("NOT silently rerouted", msg)
        self.assertEqual(body["error"]["rank"], 1)
        # The dead rank stays pinned: killing it must not remap the prefix.
        self.assertEqual(self.policy.hash_of(prefix_signature(payload)[0]), 1)

    def test_health_aggregation_shape(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/health")
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        st = json.loads(resp.read())
        self.assertEqual(st["status"], "degraded")
        self.assertEqual((st["world"], st["live"]), (2, 1))
        self.assertIn("inflight_total", st)
        self.assertEqual(st["policy"], {"watermark": 2.0, "shed_floor": 8})
        self.assertEqual(len(st["ranks"]), 2)
        r0, r1 = st["ranks"]
        self.assertEqual(set(r0),
                         {"rank", "alive", "inflight", "detail", "url"})
        self.assertTrue(r0["alive"])
        self.assertEqual(r0["url"], f"http://127.0.0.1:{self.up_port}")
        self.assertFalse(r1["alive"])
        self.assertTrue(r1["detail"], "dead rank must say WHY")
        # The probe also marked rank1 dead in the policy.
        self.assertFalse(self.policy.is_alive(1))

    def test_models_fan_in_from_live_rank(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        self.assertEqual(json.loads(resp.read())["data"][0]["id"], "mock-model")


# ---------------------------------------------------------------------------
# Session routing
# ---------------------------------------------------------------------------

class TestSessionPolicy(unittest.TestCase):
    def test_top_ranks_starts_with_the_hrw_rank(self):
        p = DPRouterPolicy(8)
        for i in range(50):
            key = f"k{i}"
            top = p.top_ranks(key, 3)
            self.assertEqual(top[0], p.hash_of(key))
            self.assertEqual(len(set(top)), 3)

    def test_a_new_session_goes_to_the_less_loaded_of_its_top_two(self):
        p = DPRouterPolicy(8)
        first, second = p.top_ranks("conv", 2)
        p._inflight[first] = 3
        dec = p.decide_session("conv", now=0.0)
        self.assertEqual((dec.rank, dec.reason), (second, "session-new"))
        self.assertEqual(dec.hashed_rank, first)

    def test_a_session_stays_pinned_below_the_watermark(self):
        p = DPRouterPolicy(4)
        rank = p.decide_session("conv", now=0.0).rank
        p.release(rank)
        p._inflight[rank] = 5                  # busier than the others, below the floor
        for t in range(1, 10):
            dec = p.decide_session("conv", now=float(t))
            self.assertEqual((dec.rank, dec.reason), (rank, "session"))
            p.release(rank)

    def test_an_overloaded_pinned_rank_repins_once(self):
        p = DPRouterPolicy(4)
        rank = p.decide_session("conv", now=0.0).rank
        p.release(rank)
        p._inflight[rank] = 20                 # >= shed_floor and > 2 x median (0)
        dec = p.decide_session("conv", now=1.0)
        self.assertEqual(dec.reason, "session-repin")
        self.assertNotEqual(dec.rank, rank)
        p.release(dec.rank)
        again = p.decide_session("conv", now=2.0)
        self.assertEqual((again.rank, again.reason), (dec.rank, "session"))

    def test_an_idle_session_expires_and_is_placed_again(self):
        p = DPRouterPolicy(4, session_ttl_s=10.0)
        rank = p.decide_session("conv", now=0.0).rank
        p.release(rank)
        self.assertEqual(p.decide_session("conv", now=5.0).reason, "session")
        p.release(rank)
        self.assertEqual(p.decide_session("conv", now=20.0).reason, "session-new")

    def test_the_table_is_capped_least_recent_first(self):
        p = DPRouterPolicy(4, session_cap=2)
        for i, key in enumerate(("a", "b", "c")):
            p.release(p.decide_session(key, now=float(i)).rank)
        self.assertEqual(p.session_count(), 2)
        self.assertEqual(p.decide_session("a", now=3.0).reason, "session-new")

    def test_a_dead_pinned_rank_fails_the_group_loudly(self):
        p = DPRouterPolicy(4)
        rank = p.decide_session("conv", now=0.0).rank
        p.release(rank)
        p.mark_dead(rank, "boom")
        dec = p.decide_session("conv", now=1.0)
        self.assertIsNone(dec.rank)
        self.assertEqual((dec.reason, dec.hashed_rank), ("dead-excluded", rank))

    def test_a_new_session_skips_dead_choices(self):
        p = DPRouterPolicy(8)
        first, second = p.top_ranks("conv", 2)
        p.mark_dead(first, "boom")
        self.assertEqual(p.decide_session("conv", now=0.0).rank, second)

    def test_choices_equal_to_world_is_global_least_loaded(self):
        p = DPRouterPolicy(4, session_choices=4)
        for r in range(4):
            p._inflight[r] = 10
        p._inflight[2] = 0
        self.assertEqual(p.decide_session("conv", now=0.0).rank, 2)

    def test_a_new_session_takes_a_less_loaded_rank_outside_its_top_two(self):
        # 4x B300 replicas 2026-11-24: the top-two rule left the copies at
        # 119/130/131/132 of 512 requests; nothing is cached for a new session.
        p = DPRouterPolicy(4)
        order = p.top_ranks("conv", 4)
        p._inflight[order[0]], p._inflight[order[1]] = 3, 2
        p._inflight[order[2]], p._inflight[order[3]] = 1, 0
        dec = p.decide_session("conv", now=0.0)
        self.assertEqual((dec.rank, dec.reason, dec.hashed_rank),
                         (order[3], "session-new", order[0]))
        q = DPRouterPolicy(4)                 # equals: HRW order decides
        o = q.top_ranks("conv", 4)
        q._inflight[o[0]] = q._inflight[o[1]] = 1
        self.assertEqual(q.decide_session("conv", now=0.0).rank, o[2])

    def test_an_empty_key_routes_like_decide(self):
        a, b = DPRouterPolicy(4), DPRouterPolicy(4)
        self.assertEqual(a.decide_session("", now=0.0).rank, b.decide("").rank)
        self.assertEqual(a.session_count(), 0)

    def test_bad_arguments_are_refused(self):
        with self.assertRaises(ValueError):
            DPRouterPolicy(4, session_choices=0)
        with self.assertRaises(ValueError):
            DPRouterPolicy(4, session_cap=0)


class TestSessionProxy(unittest.TestCase):
    """route_key='session': a growing conversation stays on one rank."""

    def setUp(self):
        self.ups = [ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstream) for _ in range(4)]
        for u in self.ups:
            _start_http(u)
        self.policy = DPRouterPolicy(4)
        self.server = build_server(
            [f"http://127.0.0.1:{u.server_address[1]}" for u in self.ups],
            host="127.0.0.1", port=0, policy=self.policy, route_key="session")
        _start_http(self.server)
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        for u in self.ups:
            u.shutdown()
            u.server_close()

    def _post(self, payload: dict, headers: dict | None = None) -> tuple[str, str]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("POST", "/v1/chat/completions", body=json.dumps(payload),
                     headers={"Content-Type": "application/json", **(headers or {})})
        resp = conn.getresponse()
        resp.read()
        return resp.headers.get("X-TND-Route"), resp.headers.get("X-TND-DP-Reason")

    def test_every_turn_of_a_conversation_lands_on_one_rank(self):
        msgs = [{"role": "system", "content": "agent"},
                {"role": "user", "content": "task 1"}]
        with redirect_stdout(io.StringIO()):
            route, reason = self._post({"messages": msgs})
            self.assertEqual(reason, "session-new")
            for i in range(6):
                msgs = msgs + [{"role": "assistant", "content": f"a{i}"},
                               {"role": "user", "content": f"obs{i}"}]
                self.assertEqual(self._post({"messages": msgs}), (route, "session"))

    def test_the_session_header_is_forwarded_to_the_key(self):
        with redirect_stdout(io.StringIO()):
            r1, _ = self._post({"messages": [{"role": "user", "content": "x"}]},
                               {"X-Session-Id": "abc"})
            r2, reason = self._post({"messages": [{"role": "user", "content": "y"}]},
                                    {"X-Session-Id": "abc"})
        self.assertEqual((r2, reason), (r1, "session"))

    def test_health_reports_session_mode(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/health")
        st = json.loads(conn.getresponse().read())
        self.assertEqual(st["policy"]["route_key"], "session")
        self.assertEqual(st["policy"]["session_choices"], 2)
        self.assertIn("sessions", st)


if __name__ == "__main__":
    unittest.main()
