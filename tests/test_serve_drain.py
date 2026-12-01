"""SIGTERM drains before it stops; every other shutdown stops at once.

`tnd.serve.drain_then_stop` is the Python half of the graceful drain. The C++ half is
pinned by `HttpMetricsTest.ADrainFinishesTheOpenStreamAndRefusesNewRequests`. Here a fake
server records the calls, so the order and the signal rule are checked without a GPU or
the extension module.
"""
import os
import signal
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd.serve import drain_then_stop  # noqa: E402


class FakeServer:
    def __init__(self, result=(True, True, 0.25, 0)):
        self.calls = []
        self._result = result

    def drain(self):
        self.calls.append("drain")
        return self._result

    def stop(self):
        self.calls.append("stop")


class OldServer:
    """An extension module built before Server.drain existed."""

    def __init__(self):
        self.calls = []

    def stop(self):
        self.calls.append("stop")


def test_sigterm_drains_then_stops():
    s = FakeServer()
    assert drain_then_stop(s, signal.SIGTERM) == (True, True, 0.25, 0)
    assert s.calls == ["drain", "stop"]


def test_a_drain_that_hits_the_cap_still_stops():
    s = FakeServer(result=(True, False, 10.0, 3))
    assert drain_then_stop(s, signal.SIGTERM) == (True, False, 10.0, 3)
    assert s.calls == ["drain", "stop"]


def test_sigint_and_a_dead_serve_loop_stop_at_once():
    for sig in (signal.SIGINT, None):
        s = FakeServer()
        assert drain_then_stop(s, sig) is None
        assert s.calls == ["stop"]


def test_a_server_without_drain_stops_at_once():
    s = OldServer()
    assert drain_then_stop(s, signal.SIGTERM) is None
    assert s.calls == ["stop"]


class RaisingServer(FakeServer):
    def drain(self):
        self.calls.append("drain")
        raise RuntimeError("drain failed")


def test_a_drain_that_fails_still_stops():
    s = RaisingServer()
    assert drain_then_stop(s, signal.SIGTERM) is None
    assert s.calls == ["drain", "stop"]
    # A result that is not (began, drained, waited_s, left) is the same case.
    s = FakeServer(result=(True, True))
    assert drain_then_stop(s, signal.SIGTERM) is None
    assert s.calls == ["drain", "stop"]
