"""`tnd.serve.raise_open_file_limit`: each server process raises its soft open-file
limit to the hard limit at start. On 4x B300 a Vast container gave 1,024; tnd-node-router ran out at 506
streams in flight and answered 502 for 6 of 512 requests. The C++ twin is
csrc/distributed/fd_limit.h (tests/test_fd_limit.cpp).

No GPU, no torch: a fake ``resource`` module records what was asked.
"""
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "python"))

from tnd.serve import raise_open_file_limit  # noqa: E402

INF = -1


def fake_resource(soft, hard, refuse=False):
    calls = []

    def getrlimit(which):
        return soft, hard

    def setrlimit(which, limits):
        calls.append(limits)
        if refuse:
            raise ValueError("not allowed")

    mod = types.SimpleNamespace(RLIMIT_NOFILE=7, RLIM_INFINITY=INF,
                                getrlimit=getrlimit, setrlimit=setrlimit)
    return mod, calls


class RaiseOpenFileLimitTest(unittest.TestCase):

    def test_the_container_default_is_raised_to_the_hard_limit(self):
        mod, calls = fake_resource(1024, 524288)
        self.assertEqual(raise_open_file_limit(resource_mod=mod), (1024, 524288, 524288))
        self.assertEqual(calls, [(524288, 524288)], "the hard limit is kept as it was")

    def test_an_unlimited_hard_limit_stops_at_the_ceiling(self):
        mod, calls = fake_resource(1024, INF)
        self.assertEqual(raise_open_file_limit(resource_mod=mod), (1024, 1 << 20, 1 << 20))
        self.assertEqual(calls, [(1 << 20, INF)])

    def test_never_lowered_and_a_refusal_keeps_the_old_limit(self):
        mod, calls = fake_resource(65536, 65536)
        self.assertEqual(raise_open_file_limit(resource_mod=mod), (65536, 65536, 65536))
        self.assertEqual(calls, [], "already at the hard limit: no call")
        mod, calls = fake_resource(1024, 4096, refuse=True)
        self.assertEqual(raise_open_file_limit(resource_mod=mod), (1024, 1024, 4096))


if __name__ == "__main__":
    unittest.main()
