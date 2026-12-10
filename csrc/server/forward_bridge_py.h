#ifndef TND_SERVER_FORWARD_BRIDGE_PY_H
#define TND_SERVER_FORWARD_BRIDGE_PY_H

// pybind-facing factory for the Python forward+sample bridge. Kept separate
// from forward_bridge.h so that GPU-free / pybind-free translation units
// (serve_loop.cpp, the gtest suite) can include forward_bridge.h without
// dragging in pybind11. Only py_module.cpp and forward_bridge.cpp include this.
//

#include <cstdint>

#include <pybind11/pybind11.h>

#include "csrc/server/forward_bridge.h"

namespace tnd {
namespace server {

// Build a ForwardSampleFn that crosses once per step into the Python callback:
//   forward_cb(batch_dict, sp_dict, output_token_ids) -> dict
// See forward_bridge.cpp for the dict-shape contract.
//
// Explicit default visibility: forward_bridge.cpp links pybind11::module, whose
// interface compile options force -fvisibility=hidden (+ inlines-hidden). That
// hides this symbol in libtnd_server.so, so the _tnd_server pybind module fails
// to resolve it at load. The attribute pins it visible regardless of flag order.
#if defined(_WIN32)
#define TND_SERVER_EXPORT
#else
#define TND_SERVER_EXPORT __attribute__((visibility("default")))
#endif

TND_SERVER_EXPORT ForwardSampleFn make_python_forward_bridge(
    pybind11::object forward_cb, int32_t max_blocks_per_seq,
    int32_t vocab_size = 0);

// The async bridge: `launch_cb(batch_dict, sp_dict, slot)` and
// `collect_cb(slot) -> {"req_ids", "tokens", "finished"}`. Same batch dict and
// sp dict as the synchronous bridge. `mark_cb(slot, rows)` (None: absent) is
// AsyncForwardFns::mark_cut: the rollback mark for the cut rows that survive
// the fold (`rows`: int32 array of row indices into the collected step).
TND_SERVER_EXPORT AsyncForwardFns make_python_async_bridge(
    pybind11::object launch_cb, pybind11::object collect_cb,
    int32_t max_blocks_per_seq, int32_t vocab_size = 0,
    pybind11::object mark_cb = pybind11::none());

// Detached async host-tier restore-ahead callbacks:
//   poll_cb() -> list[int] of completed req_ids (non-blocking)
//   enqueue_cb(jobs: list[dict]) -> None (non-blocking)
TND_SERVER_EXPORT HostRestoreFns make_python_host_restore_bridge(
    pybind11::object poll_cb, pybind11::object enqueue_cb);

}  // namespace server
}  // namespace tnd

#endif  // TND_SERVER_FORWARD_BRIDGE_PY_H
