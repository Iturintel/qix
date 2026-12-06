"""A read-only Python view of ``tnd_request_ctx`` (include/tnd/plugin/request.h).

The request context is the 96-byte C struct every plugin kind reads (D39 §3.2). The ADMISSION
stages write it while a request is admitted; after that it is frozen. v1 still samples in Python
for DeepSeek-V4, so the Python sampler needs to read it too (D46 §3, "Python plug points").

:class:`RequestCtx` wraps a copy of the 96 bytes and exposes each field as a read-only property.
It never writes back: the context is frozen by the time the sampler sees it, and a Python write
would be invisible to every C++ reader anyway.

The layout below is the header's, field for field. ``tests/test_python_request_ctx.py`` checks
every offset against the numbers ``tests/test_plugin_abi.cpp`` asserts on the C side, so a
header change that moved a field fails both tests. It checks the flag values the same way: a
C compiler prints every ``TND_REQ_*`` macro of the header and the values must equal ``FLAGS``.

Nothing here runs per step until a caller asks; a later step carries the context to the scheduler
and the forward bridge, and decides how the sampler receives the bytes.
"""
from __future__ import annotations

import ctypes

SIZE = 96

# flags: the low 16 bits belong to the identity stage, the high 16 bits to the engine.
IDENTITY_MASK = 0x0000FFFF
HAS_TOKEN_POLICY = 0x00000001  # a TOKEN_POLICY provider masks this request
AUDIT = 0x00000002             # write security events for this request
NO_RETAIN = 0x00000004         # never register its blocks in the prefix map
TRUSTED_ROUTER = 0x00000008    # reserved
ENGINE_MASK = 0xFFFF0000
DETERMINISTIC = 0x00010000     # batch-invariant mode

#: Every ``TND_REQ_*`` macro of request.h and its value here. ``tests/test_python_request_ctx.py``
#: reads the header and fails when a macro is missing from this table or differs in value.
FLAGS = {
    "TND_REQ_IDENTITY_MASK": IDENTITY_MASK,
    "TND_REQ_HAS_TOKEN_POLICY": HAS_TOKEN_POLICY,
    "TND_REQ_AUDIT": AUDIT,
    "TND_REQ_NO_RETAIN": NO_RETAIN,
    "TND_REQ_TRUSTED_ROUTER": TRUSTED_ROUTER,
    "TND_REQ_ENGINE_MASK": ENGINE_MASK,
    "TND_REQ_DETERMINISTIC": DETERMINISTIC,
}


class _CRequestCtx(ctypes.Structure):
    """``tnd_request_ctx`` as the C compiler lays it out (no implicit padding: the header writes
    its two padding words out as reserved0 and reserved1)."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("req_id", ctypes.c_uint64),
        ("tenant_id", ctypes.c_uint64),
        ("cache_key", ctypes.c_uint8 * 16),
        ("policy_id", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("trace_id", ctypes.c_uint8 * 16),
        ("policy_version", ctypes.c_uint32),
        ("reserved1", ctypes.c_uint32),
        ("sched_tag", ctypes.c_double),
        ("priority", ctypes.c_int32),
        ("slo_class", ctypes.c_uint32),
        ("deadline_ns", ctypes.c_uint64),
    ]


assert ctypes.sizeof(_CRequestCtx) == SIZE, "tnd_request_ctx is 96 bytes"  # D39 §3.2


class RequestCtx:
    """A frozen copy of one request's context. Build it with :meth:`from_bytes` or :meth:`zero`."""

    __slots__ = ("_c",)

    def __init__(self, c: _CRequestCtx) -> None:
        object.__setattr__(self, "_c", c)

    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview) -> "RequestCtx":
        """Copy a context from ``data``. ``data`` holds at least ``struct_size`` bytes; a context
        from a later minor that appended fields is read up to the fields this version knows."""
        data = bytes(data)
        if len(data) < SIZE:
            raise ValueError(f"tnd_request_ctx needs {SIZE} bytes, got {len(data)}")
        return cls(_CRequestCtx.from_buffer_copy(data[:SIZE]))

    @classmethod
    def zero(cls) -> "RequestCtx":
        """The context of a request no ADMISSION stage touched: today's behaviour."""
        c = _CRequestCtx()
        c.struct_size = SIZE
        return cls(c)

    def __setattr__(self, name, value):
        raise AttributeError("RequestCtx is read-only: the context is frozen after admission")

    def to_bytes(self) -> bytes:
        return bytes(self._c)

    # ---- fields ---------------------------------------------------------------
    struct_size = property(lambda self: self._c.struct_size)
    req_id = property(lambda self: self._c.req_id)
    tenant_id = property(lambda self: self._c.tenant_id)
    cache_key = property(lambda self: bytes(self._c.cache_key))
    policy_id = property(lambda self: self._c.policy_id)
    flags = property(lambda self: self._c.flags)
    trace_id = property(lambda self: bytes(self._c.trace_id))
    policy_version = property(lambda self: self._c.policy_version)
    sched_tag = property(lambda self: self._c.sched_tag)
    priority = property(lambda self: self._c.priority)  # lower runs first
    slo_class = property(lambda self: self._c.slo_class)
    deadline_ns = property(lambda self: self._c.deadline_ns)  # absolute CLOCK_MONOTONIC; 0 = none

    # ---- flag helpers -----------------------------------------------------------
    identity_flags = property(lambda self: self._c.flags & IDENTITY_MASK)
    engine_flags = property(lambda self: self._c.flags & ENGINE_MASK)
    has_token_policy = property(lambda self: bool(self._c.flags & HAS_TOKEN_POLICY))
    audit = property(lambda self: bool(self._c.flags & AUDIT))
    no_retain = property(lambda self: bool(self._c.flags & NO_RETAIN))
    deterministic = property(lambda self: bool(self._c.flags & DETERMINISTIC))

    def __repr__(self) -> str:
        return (f"RequestCtx(req_id={self.req_id}, tenant_id={self.tenant_id}, "
                f"policy_id={self.policy_id}, flags=0x{self.flags:08x}, priority={self.priority}, "
                f"slo_class={self.slo_class}, deadline_ns={self.deadline_ns})")


#: Field offsets, for the layout test and for a C caller that packs the bytes by hand.
OFFSETS = {name: getattr(_CRequestCtx, name).offset for name, _ in _CRequestCtx._fields_}
