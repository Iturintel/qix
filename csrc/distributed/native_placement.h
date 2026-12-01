#pragma once

// NativePlacement — the host-only seam through which the server asks the native
// backend to bind a thread to its rank's CUDA device + cpuset, WITHOUT
// tnd_paged_core ever seeing a CUDA/hwloc/ibverbs header.
//
// Why a seam: `ServeLoop::driver_main` (csrc/server/serve_loop.cpp, in
// tnd_paged_core / tnd_server, both CUDA-free) is the thread that actually does
// engine work, so it is the thread that must be bound. tnd_paged_core cannot
// link CUDA to call `cuCtxSetCurrent`/`cudaSetDevice` or hwloc to call
// `hwloc_set_cpubind`. So the core calls through two function pointers:
//
//   * tnd_distributed_native (TND_ENABLE_RDMA=ON, Linux+CUDA+hwloc) registers
//   the
//     real bind/unbind at pybind module init via register_native_placement().
//   * The default CPU/macOS build registers nothing: get_native_placement()
//     returns an inactive placement whose bind == nullptr, and every call site
//     treats "inactive" as a no-op (byte-identical to the pre-RDMA behaviour).
//
// Fail-closed rule at the call site (owned by the server integration, stated
// here because it is the contract this seam exists for): when
// TND_DISTRIBUTED_MANIFEST is set but the placement is INACTIVE, the server
// raises instead of proceeding. An operator who asked for distributed placement
// must never get a silently unbound thread — that is the wrong-device path
// (tp_group.h / ep_dispatcher.cpp validate whatever CUDA device happens to be
// current). Inactive is a valid state ONLY for the CPU-only default where no
// manifest was requested.
//
// Host-only, zero vendor includes, header-only: no translation unit, no global
// initializer order hazard. State lives in an inline function-local static, so
// every TU of every library shares ONE slot — but ONLY if the symbol stays
// visible. C++'s "one entity per inline function" is a language-level promise
// implemented by the linker unifying the symbol, and that unification is
// DEFEATED by hidden visibility: the native module is built with
// -fvisibility=hidden (+ -fvisibility-inlines-hidden, pulled in by
// pybind11::module / the pybind interface options) exactly as
// csrc/server/forward_bridge_py.h:24-32 documents for libtnd_server, and under
// those flags each DSO that instantiates `slot()` gets its OWN copy of the
// static. register_native_placement() called from tnd_distributed_native would
// then write a different object than the get_native_placement() the server
// (libtnd_paged_core / libtnd_server, default visibility) reads — placement
// stays silently INACTIVE, which is precisely the fail-open failure this seam
// must not have. The attribute below pins the seam entities to default
// visibility regardless of flag order, so the dynamic linker interposes one
// copy process-wide (same fix as TND_SERVER_EXPORT).

#include <mutex>

#include "csrc/distributed/rank_context.h"

// Pinned default visibility for the seam symbols. Empty on _WIN32 (matching
// TND_SERVER_EXPORT): Windows shares state across DLLs by import/export
// decoration, not by ELF interposition, and this backend is Linux-only.
#ifndef TND_DISTRIBUTED_API
#if defined(_WIN32)
#define TND_DISTRIBUTED_API
#else
#define TND_DISTRIBUTED_API __attribute__((visibility("default")))
#endif
#endif

namespace tnd::distributed {

// Host-only placement interface.
struct NativePlacement {
  // Bind the CALLING thread to the rank's CUDA device + cpuset. Returns an
  // opaque handle the caller must hand back to unbind() on the same thread.
  using BindFn = void *(*)(const RankContext &);
  using UnbindFn = void (*)(void *handle);

  BindFn bind = nullptr;
  UnbindFn unbind = nullptr;

  bool active() const { return bind != nullptr; }
};

namespace native_placement_detail {

struct PlacementSlot {
  std::mutex mu;
  NativePlacement
      impl; // default-initialized: inactive (bind == unbind == nullptr)
};

// One slot per process, shared by every TU AND every DSO (inline-function
// static, symbol pinned default-visible — see the header comment).
TND_DISTRIBUTED_API inline PlacementSlot &slot() {
  static PlacementSlot s;
  return s;
}

} // namespace native_placement_detail

// Install the native implementation. Called once by the native backend's module
// init (csrc/distributed/distributed_bindings.cpp) before any thread binds.
// Mutex-guarded: registration happens on the importing thread while
// get_native_placement() may be read from the serving thread.
TND_DISTRIBUTED_API inline void
register_native_placement(NativePlacement impl) {
  auto &s = native_placement_detail::slot();
  std::lock_guard<std::mutex> lock(s.mu);
  s.impl = impl;
}

// Snapshot the current implementation. Default (nothing registered) is
// inactive.
TND_DISTRIBUTED_API inline NativePlacement get_native_placement() {
  auto &s = native_placement_detail::slot();
  std::lock_guard<std::mutex> lock(s.mu);
  return s.impl;
}

} // namespace tnd::distributed
