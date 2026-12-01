"""Session key (tnd.router.session_key): one key per conversation, not per turn.

The golden values below are also pinned in tests/test_distributed_node_router.cpp
(NodeRouterPolicy.SessionKeyMatchesThePythonRouter), so a conversation lands on
the same rank whichever router fronts the node.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd.dp_router import DPRouterPolicy  # noqa: E402
from tnd.router import canon_content, prefix_signature, session_key  # noqa: E402

_SYSTEM = {"role": "system", "content": "You are a coding agent."}
_TASK = {"role": "user", "content": "Fix the failing test in tests/test_x.py"}


def _turn(n: int) -> dict:
    """The request an agent sends on turn n: the whole history so far."""
    msgs = [_SYSTEM, _TASK]
    for i in range(n):
        msgs.append({"role": "assistant", "content": f"step {i}: run a tool"})
        msgs.append({"role": "user", "content": f"tool output {i}"})
    return {"user": "alice", "messages": msgs}


# name -> (payload, headers, key, est_tokens, top-2 HRW ranks at world 8)
GOLDEN = {
    "chat_turns": ({"user": "alice", "messages": [
        _SYSTEM, _TASK,
        {"role": "assistant", "content": "Running pytest."},
        {"role": "user", "content": "exit code 1"}]}, None,
        "5439799ef8782c5a069ca279c298055c42473997", 22, [7, 3]),
    "header": ({"messages": [{"role": "user", "content": "anything"}]},
               {"X-Session-Id": "conv-42"},
               "b701f2c5cea37cec77d6249ebfac96de1a7267b9", 2, [0, 1]),
    "multipart": ({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "Look at this"},
        {"type": "image_url", "image_url": {"url": "http://x/y.png", "detail": "low"}}]}]},
        None, "a77298e9cb22c51b52ba578f986d8b5f7ac74853", 0, [7, 5]),
    "completion": ({"prompt": "def f():\n    return 1"}, None,
                   "4e167ad901b0c4ce3138a816bfb11ed329dd24fb", 5, [6, 4]),
    "completion_ids": ({"prompt": [[1, 2, 3], [4]]}, None,
                       "52780d535fff6af648aa34a6b1f60fa1d4f01e8a", 0, [3, 2]),
    "developer": ({"messages": [{"role": "developer", "content": "Be terse."},
                                {"role": "user", "content": "hi"}]}, None,
                  "c27ce4740926f78379fc512a905655c06b1e9396", 2, [7, 6]),
    "unicode": ({"messages": [{"role": "user", "content": "héllo — 你好"}]}, None,
                "af8490773a99a0c38b01d9096fafa92415913101", 2, [0, 5]),
    "long_prompt": ({"prompt": "é" * 5000}, None,
                    "ef9548932099ddbac0010c6108f432f5a2154594", 1250, [4, 5]),
}


class TestSessionKey(unittest.TestCase):
    def test_golden_values(self):
        p8 = DPRouterPolicy(8)
        for name, (payload, headers, key, est, top2) in GOLDEN.items():
            with self.subTest(name=name):
                self.assertEqual(session_key(payload, headers), (key, est))
                self.assertEqual(p8.top_ranks(key, 2), top2)

    def test_key_is_stable_as_the_conversation_grows(self):
        keys = {session_key(_turn(n))[0] for n in range(0, 40, 7)}
        self.assertEqual(len(keys), 1)

    def test_prefix_signature_changes_every_turn(self):
        # The defect session routing fixes: today's key differs on every turn.
        keys = {prefix_signature(_turn(n))[0] for n in range(1, 6)}
        self.assertEqual(len(keys), 5)

    def test_header_wins_and_is_case_insensitive(self):
        a = session_key(_turn(1), {"x-session-id": "s1"})[0]
        b = session_key(_turn(9), {"X-SESSION-ID": " s1 "})[0]
        c = session_key({"prompt": "unrelated"}, {"X-Session-Id": "s1"})[0]
        self.assertEqual(a, b)
        self.assertEqual(a, c)
        self.assertNotEqual(a, session_key(_turn(1))[0])

    def test_user_and_first_messages_separate_conversations(self):
        base = session_key(_turn(2))[0]
        other_user = dict(_turn(2), user="bob")
        other_task = _turn(2)
        other_task["messages"] = [_SYSTEM, {"role": "user", "content": "another task"}]
        self.assertNotEqual(base, session_key(other_user)[0])
        self.assertNotEqual(base, session_key(other_task)[0])

    def test_completions_use_the_first_4096_characters(self):
        head = "x" * 4096
        self.assertEqual(session_key({"prompt": head + "turn one"})[0],
                         session_key({"prompt": head + "turn two, longer"})[0])
        self.assertNotEqual(session_key({"prompt": "a" + head})[0],
                            session_key({"prompt": "b" + head})[0])

    def test_nothing_usable_is_empty(self):
        self.assertEqual(session_key({}), ("", 0))
        self.assertEqual(session_key({"messages": []}), ("", 0))
        self.assertEqual(session_key({"messages": [{"role": "assistant", "content": "x"}]}),
                         ("", 0))

    def test_canon_content(self):
        self.assertEqual(canon_content("plain"), "plain")
        self.assertEqual(canon_content(None), "")
        self.assertEqual(canon_content(["a", {"type": "text", "text": "b"}]), "a\nb")
        self.assertEqual(
            canon_content([{"type": "image_url", "image_url": {"url": "u", "detail": "low"}},
                           "s", None]),
            '{"image_url":{"detail":"low","url":"u"},"type":"image_url"}\ns\nnull')


if __name__ == "__main__":
    unittest.main()
