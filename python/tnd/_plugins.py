"""Plugins on the rank.

The plugin host is C++ code compiled into ``libtnd_paged_core.so``
(``csrc/plugin_host/plugin_host.h``). This module reaches it through ctypes, in
the copy of the library ``tnd._paged_core`` already loaded, so the process has one
registry.

:func:`start` runs once per process image, early in ``tnd.serve.main``, before
the first read of the model:

* With no config (no ``--plugin-config``, ``TND_PLUGIN_CONFIG`` unset) it returns
  at once: no import, no file read, no library call. The rank behaves as before.
* With a config it loads the plugins as a rank, logs the provider table, and opens
  a configured MODEL_SOURCE. On success ``args.model`` becomes the local root the
  provider returned, so every later read (config, tokenizer, weights) takes the
  local-directory branch; ``args.model_uri`` keeps the name the operator asked for,
  which the server reports as the model id and the ranks compare.
* Any failure stops the process with exit 2. A configured model source has no
  fallback to the builtin reader.

``tnd-serve`` has already opened the model in its own image; this image opens it
again for itself and trusts no root handed to it (A15).

This module calls no provider. Every provider call it causes (today: MODEL_SOURCE
``open``) is made inside ``tnd_ph_model_open``, which counts it with
``tnd_ph_count_call`` before the call (P14). Code that later calls a provider
table from Python must count the same way first.
"""
from __future__ import annotations

import ctypes
import logging
import os
import sys

logger = logging.getLogger("tnd.serve")

ROLE_RANK = 3
OK, OPENED, FATAL = 0, 1, 2
COUNT_PROVIDER_CALLS = 2  # TND_PH_COUNT_PROVIDER_CALLS: calls into any provider (P14)
_WHY = 1024
_ROOT = 4096

_lib = None

# Local root -> (uri, revision) for every model this process's MODEL_SOURCE opened.
# ``model_root`` hands a root it finds here straight back: a second in-process caller
# (``LLM.embed()`` builds an ``Embedder`` from the root ``LLM`` already opened) must not
# give the provider its own root as a uri. An allow-list provider refuses that, and the
# caller stopped with exit 2 (#1090 finding, #1035). Only roots the provider returned in
# this process are kept, so no name skips the provider's check.
_opened_roots: dict[str, tuple[str, str | None]] = {}


def config_path(args) -> str:
    """The plugin config this process uses: the flag, else TND_PLUGIN_CONFIG, else ""."""
    return getattr(args, "plugin_config", "") or os.environ.get("TND_PLUGIN_CONFIG", "")


def _loaded_core_path() -> str | None:
    """The path of the libtnd_paged_core.so this process already mapped, if any."""
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as maps:
            for line in maps:
                parts = line.split(maxsplit=5)  # address perms offset dev inode [path]
                if len(parts) == 6 and parts[5].strip().endswith("/libtnd_paged_core.so"):
                    return parts[5].strip()
    except OSError:
        return None
    return None


def library():
    """The plugin host's C API, in the core library ``tnd._paged_core`` loaded.

    Importing ``tnd._paged_core`` maps libtnd_paged_core.so; opening that same path
    again returns the same handle, so this module and the engine share one
    registry. Raises ImportError or OSError when the core cannot be loaded.
    """
    global _lib
    if _lib is not None:
        return _lib
    import tnd._paged_core  # noqa: F401  (maps libtnd_paged_core.so)
    path = _loaded_core_path() or "libtnd_paged_core.so"
    _lib = bind(ctypes.CDLL(path))
    return _lib


def bind(lib):
    """Declare the C signatures on a loaded core library (tests bind a build tree's copy)."""
    lib.tnd_ph_load.argtypes = [ctypes.c_uint32, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.tnd_ph_load.restype = ctypes.c_int
    lib.tnd_ph_table.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.tnd_ph_table.restype = ctypes.c_size_t
    lib.tnd_ph_model_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
                                      ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    lib.tnd_ph_model_open.restype = ctypes.c_int
    lib.tnd_ph_instance_id.argtypes = []
    lib.tnd_ph_instance_id.restype = ctypes.c_uint64
    lib.tnd_ph_counter.argtypes = [ctypes.c_uint32]
    lib.tnd_ph_counter.restype = ctypes.c_uint64
    lib.tnd_ph_reset_for_test.argtypes = []
    lib.tnd_ph_reset_for_test.restype = None
    return lib


def table(lib) -> str:
    need = lib.tnd_ph_table(None, 0)
    buf = ctypes.create_string_buffer(need + 1)
    lib.tnd_ph_table(buf, need + 1)
    return buf.value.decode("utf-8", "replace")


def _stop(msg: str, *a) -> None:
    logger.error("plugins: " + msg, *a)
    raise SystemExit(2)


def start(args, *, preload_guard=None) -> None:
    """Load this rank's plugins and open a configured model source; see the module doc.

    ``preload_guard`` is ``tnd.serve._libstdcxx_preload_guard``: libtnd_paged_core.so
    needs a newer libstdc++ than a conda interpreter carries, and the guard re-execs
    with the system one preloaded. It runs here, before the first import of the
    core, and only when a config is set, so the default path keeps today's order.
    """
    if not hasattr(args, "model_uri"):
        args.model_uri = getattr(args, "model", None)
        args.model_revision_uri = getattr(args, "model_revision", None)
    path = config_path(args)
    if not path:
        return
    if preload_guard is not None:
        preload_guard()
    try:
        lib = library()
    except (ImportError, OSError) as e:
        _stop("%s is configured and the engine core cannot be loaded (%s); start-up stops, "
              "because a configured model source has no fallback", path, e)
    why = ctypes.create_string_buffer(_WHY)
    rc = lib.tnd_ph_load(ROLE_RANK, path.encode(), why, _WHY)
    for line in table(lib).splitlines():
        logger.info("%s", line)
    if rc != OK:
        _stop("%s", why.value.decode("utf-8", "replace"))
    model = getattr(args, "model", None)
    if not model:
        return
    revision = getattr(args, "model_revision", None) or ""
    root = ctypes.create_string_buffer(_ROOT)
    rc = lib.tnd_ph_model_open(model.encode(), revision.encode(), root, _ROOT, why, _WHY)
    if rc == FATAL:
        _stop("%s", why.value.decode("utf-8", "replace"))
    if rc == OPENED:
        local = root.value.decode()
        logger.info("model source: opened %s%s -> %s", model,
                    f" (revision {revision})" if revision else "", local)
        args.model_uri, args.model_revision_uri = model, getattr(args, "model_revision", None)
        args.model, args.model_revision = local, None
        _opened_roots[local] = (model, args.model_revision_uri)


def model_root(model: str, revision: str | None = None) -> tuple[str, str | None]:
    """The (model, revision) an in-process caller (``tnd.LLM``) should read.

    With no plugin config: unchanged. With one: loads the plugins once in this
    process and returns the model source's root, or raises SystemExit(2) when the
    configured source refuses. A root the source already returned in this process
    comes back as it is, with no second open (see ``_opened_roots``).
    """
    if model in _opened_roots:
        return model, None
    ns = type("Args", (), {})()
    ns.model, ns.model_revision, ns.plugin_config = model, revision, ""
    if not config_path(ns):
        return model, revision
    start(ns)
    return ns.model, ns.model_revision


if __name__ == "__main__":  # pragma: no cover
    print(table(library()), file=sys.stderr)
