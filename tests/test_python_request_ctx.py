"""The read-only Python view of tnd_request_ctx (python/tnd/request_ctx.py)."""
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd import request_ctx as R  # noqa: E402

# The offsets tests/test_plugin_abi.cpp asserts on the C side (D39 §3.2).
C_OFFSETS = {"struct_size": 0, "req_id": 8, "tenant_id": 16, "cache_key": 24, "policy_id": 40,
             "flags": 44, "trace_id": 48, "policy_version": 64, "sched_tag": 72, "priority": 80,
             "slo_class": 84, "deadline_ns": 88}


def test_the_layout_is_the_headers():
    assert R.SIZE == 96
    for name, off in C_OFFSETS.items():
        assert R.OFFSETS[name] == off, name


def header_flag_names():
    """Every TND_REQ_* macro request.h defines, in file order."""
    path = os.path.join(os.path.dirname(__file__), "..", "include", "tnd", "plugin", "request.h")
    return re.findall(r"^#define\s+(TND_REQ_[A-Z0-9_]+)\s", open(path).read(), re.M)


def test_every_header_flag_has_a_python_value():
    """A flag added to the header and not to request_ctx.FLAGS fails here, with no compiler."""
    names = header_flag_names()
    assert len(names) >= 7 and sorted(names) == sorted(R.FLAGS)
    assert R.IDENTITY_MASK | R.ENGINE_MASK == 0xFFFFFFFF and R.IDENTITY_MASK & R.ENGINE_MASK == 0


def test_it_reads_every_field_and_is_read_only():
    raw = bytearray(96)
    struct.pack_into("<IIQQ", raw, 0, 96, 0, 7, 42)
    raw[24:40] = bytes(range(16))
    struct.pack_into("<II", raw, 40, 5, R.AUDIT | R.DETERMINISTIC)
    raw[48:64] = b"t" * 16
    struct.pack_into("<IIdiIQ", raw, 64, 3, 0, 1.5, -2, 9, 123456789)
    ctx = R.RequestCtx.from_bytes(raw)
    assert (ctx.req_id, ctx.tenant_id, ctx.policy_id, ctx.policy_version) == (7, 42, 5, 3)
    assert ctx.cache_key == bytes(range(16)) and ctx.trace_id == b"t" * 16
    assert (ctx.sched_tag, ctx.priority, ctx.slo_class, ctx.deadline_ns) == (1.5, -2, 9, 123456789)
    assert ctx.audit and ctx.deterministic and not ctx.no_retain and not ctx.has_token_policy
    assert ctx.identity_flags == R.AUDIT and ctx.engine_flags == R.DETERMINISTIC
    assert ctx.to_bytes() == bytes(raw)
    with pytest.raises(AttributeError):
        ctx.priority = 0
    raw[80] = 99  # the view is a copy: changing the source changes nothing
    assert ctx.priority == -2


def test_a_zero_context_is_todays_behaviour_and_a_short_one_is_refused():
    z = R.RequestCtx.zero()
    assert z.struct_size == 96 and z.priority == 0 and z.deadline_ns == 0 and z.cache_key == bytes(16)
    with pytest.raises(ValueError):
        R.RequestCtx.from_bytes(b"\0" * 95)
    # A later minor appends fields: the 96 bytes this version knows still read.
    assert R.RequestCtx.from_bytes(z.to_bytes() + b"\xff" * 8).priority == 0


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_the_offsets_match_a_c_compiler_reading_the_header():
    inc = os.path.join(os.path.dirname(__file__), "..", "include")
    src = "#include <stddef.h>\n#include <stdio.h>\n#include \"tnd/plugin/request.h\"\nint main(void){\n"
    src += f'printf("size %zu\\n", sizeof(tnd_request_ctx));\n'
    for name in C_OFFSETS:
        src += f'printf("{name} %zu\\n", offsetof(tnd_request_ctx, {name}));\n'
    src += "return 0;}\n"
    with tempfile.TemporaryDirectory() as d:
        c, exe = os.path.join(d, "o.c"), os.path.join(d, "o")
        open(c, "w").write(src)
        subprocess.run(["cc", "-std=c99", "-I", inc, c, "-o", exe], check=True)
        got = dict(line.split() for line in subprocess.run([exe], capture_output=True, text=True,
                                                           check=True).stdout.splitlines())
    assert int(got.pop("size")) == R.SIZE
    assert {k: int(v) for k, v in got.items()} == {k: R.OFFSETS[k] for k in C_OFFSETS}


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_the_flag_values_match_a_c_compiler_reading_the_header():
    """The flag values, checked the way the offsets are: C prints each macro of request.h."""
    inc = os.path.join(os.path.dirname(__file__), "..", "include")
    names = header_flag_names()
    src = "#include <stdio.h>\n#include \"tnd/plugin/request.h\"\nint main(void){\n"
    for name in names:
        src += f'printf("{name} %lu\\n", (unsigned long)({name}));\n'
    src += "return 0;}\n"
    with tempfile.TemporaryDirectory() as d:
        c, exe = os.path.join(d, "f.c"), os.path.join(d, "f")
        open(c, "w").write(src)
        subprocess.run(["cc", "-std=c99", "-I", inc, c, "-o", exe], check=True)
        out = subprocess.run([exe], capture_output=True, text=True, check=True).stdout
    got = {k: int(v) for k, v in (line.split() for line in out.splitlines())}
    assert got == R.FLAGS
