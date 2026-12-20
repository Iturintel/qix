// Python forward+sample bridge for the TND C++ OpenAI server.
//
//
// make_python_forward_bridge() returns a ForwardSampleFn that, per engine step,
// crosses ONCE into Python: it builds a numpy batch dict that EXACTLY mirrors
// engine_core.cpp's step() dict (so the existing GenerationModelRunner.forward
// consumes it unchanged) plus the per-row sampling arrays, a sampling-params
// dict holding the step's shared settings, and the output_token_ids arg (None). It calls the Python callback and parses the
// returned dict's "req_ids"/"tokens"/"finished" numpy arrays into the
// caller-owned output buffers.
//
// GIL discipline: the driver runs GIL-free; this bridge is the one place that
// re-acquires the GIL (py::gil_scoped_acquire). NO torch include/link — the
// batch is wrapped as numpy and the Python side converts to torch.
//
// M2-P2 (cut the ~340 µs/step bridge overhead). The closure is now STATEFUL:
//   1. sp_dict — rebuilt only when a ServerSamplingParams field changes,
//      reused as the same py::dict object.
//   2. numpy array wrappers — the BatchAssembler's pinned buffers are max-sized
//      and reused across steps, so their data pointers are STABLE. We create the
//      11 py::array views ONCE (bound to those stable pointers) and, on each
//      step, only re-view them to the current shape (num_reqs / num_tokens),
//      which is a cheap header-only slice over the same buffer — no fresh
//      allocation, no recopy. The batch_dict itself is reused; only the scalar
//      entries and the (possibly re-sliced) array entries are updated.
// The forward contract is preserved EXACTLY: runner.forward sees the same keys,
// dtypes, shapes and data, plus the per-row sampling keys.

#include "csrc/server/forward_bridge_py.h"
#include "csrc/server/ragged_check.h"
#include "csrc/core/host_tier_py.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace tnd {
namespace server {

namespace {

// M3: the `gil_hold` phase of python/tnd/step_profile.py.
// TND_STEP_PROFILE is read once, when the library loads, the same variable
// tnd.step_profile reads at import. With it unset, each bridge site pays one
// branch on this constant before the acquire and one in each of GilHoldMark's
// constructor and destructor: no clock read, no Python call.
const bool kStepProfile = [] {
    const char* v = std::getenv("TND_STEP_PROFILE");
    return v != nullptr && std::strcmp(v, "1") == 0;
}();

using GilClock = std::chrono::steady_clock;

inline GilClock::time_point gil_request_time() {
    return kStepProfile ? GilClock::now() : GilClock::time_point{};
}

// Milliseconds inside the open GilHoldMarks of this thread that belong to no
// open mark's own hold: a nested mark's whole span (it records its own hold),
// plus the waits a callback reported with the GIL released. A mark subtracts
// what this counter grew by while it was open. Thread-local: the serve loop's
// driver thread is the only caller of a bridge site, and a nested site (the
// early collect inside a launch, `tnd.step_hooks`) runs on that same thread.
thread_local double tls_gil_excluded_ms = 0.0;

// Declared right AFTER `py::gil_scoped_acquire`, so its destructor runs while
// the GIL is still held. It hands STEP_PROFILE.record_gil(site, rows, wait_ms,
// hold_ms) one acquisition: wait = request to acquired; hold = acquired to
// this destructor, minus the time the GIL was not held by this site:
// - `add_released_ms`: a wait the Python callback reported doing with the GIL
//   released (`forward_collect`'s `ev.synchronize()`, key `gil_released_ms`).
// Before 2026-12-17 that wait was counted as hold: had
//   gil_hold_collect p90 = 25.60 ms, the same as bridge_collect p90 = 25.60 ms.
// - a nested GilHoldMark's span (the early collect inside a launch), which that
//   mark records itself.
// The GPU wait itself stays visible as `bridge_collect` (model_runner.py).
// A failure inside the instrument is swallowed: it never breaks or masks a step.
class GilHoldMark {
  public:
    GilHoldMark(const char* site, GilClock::time_point requested, int32_t rows)
        : site_(site), requested_(requested), rows_(rows) {
        if (kStepProfile) {
            acquired_ = GilClock::now();
            excluded_at_open_ = tls_gil_excluded_ms;
        }
    }
    GilHoldMark(const GilHoldMark&) = delete;
    GilHoldMark& operator=(const GilHoldMark&) = delete;

    void set_rows(int32_t rows) { rows_ = rows; }

    // Time the callback spent with the GIL released (it reports it; a C++ timer
    // cannot see a release inside Python). Ignored when negative or not finite.
    void add_released_ms(double ms) {
        if (kStepProfile && ms > 0.0 && ms < 1e12) released_ms_ += ms;
    }

    ~GilHoldMark() {
        if (!kStepProfile) return;
        const auto released = GilClock::now();
        using Ms = std::chrono::duration<double, std::milli>;
        const double span_ms = Ms(released - requested_).count();
        const double nested_ms = tls_gil_excluded_ms - excluded_at_open_;
        // To the enclosing mark, if any, this whole span is excluded: this mark
        // files its own hold. Set before any early return, so an error path
        // still keeps the enclosing mark's count right.
        tls_gil_excluded_ms = excluded_at_open_ + span_ms;
        // A pending Python error belongs to the step; do not clobber it.
        if (PyErr_Occurred() != nullptr) return;
        const double wait_ms = Ms(acquired_ - requested_).count();
        double hold_ms = Ms(released - acquired_).count() - nested_ms - released_ms_;
        if (hold_ms < 0.0) hold_ms = 0.0;
        try {
            // Leaked on purpose: a py::object destroyed at process exit would
            // need the GIL after the interpreter is gone.
            static py::object* record_gil = nullptr;
            if (record_gil == nullptr) {
                record_gil = new py::object(py::module_::import("tnd.step_profile")
                                                .attr("STEP_PROFILE")
                                                .attr("record_gil"));
            }
            (*record_gil)(site_, rows_, wait_ms, hold_ms);
        } catch (py::error_already_set& e) {
            e.discard_as_unraisable("tnd step profile gil_hold");
        } catch (...) {
        }
    }

  private:
    const char* site_;
    GilClock::time_point requested_;
    GilClock::time_point acquired_{};
    int32_t rows_;
    double excluded_at_open_ = 0.0;
    double released_ms_ = 0.0;
};

// Wrap a raw pinned pointer as a numpy array WITHOUT copying or owning the
// memory. The dummy base keeps pybind from attaching a deleter; the buffer is
// owned by the BatchAssembler's reused pinned-buffer set and stays valid until
// the next step_*_raw call (the forward consumes it before then, §4.4).
template <typename T>
py::array_t<T> wrap_1d(T* ptr, py::ssize_t n) {
    // Non-owning view: a dummy py::handle base keeps pybind from attaching a
    // deleter (mirrors engine_core.cpp's py::cast(this) base for the same
    // reused pinned buffers).
    return py::array_t<T>({n}, ptr, py::cast(0));
}

template <typename T>
py::array_t<T> wrap_2d(T* ptr, py::ssize_t rows, py::ssize_t cols) {
    return py::array_t<T>({rows, cols}, ptr, py::cast(0));
}

// One cached numpy wrapper bound to a stable pinned pointer. Across decode
// steps the BatchAssembler reuses its max-sized pinned buffers, so the data
// pointer is invariant; only the logical [num_reqs]/[num_tokens] extent moves.
// We hold the py::array object and rebuild it ONLY when the pointer or the
// requested shape changes (pointer change = first call or buffer reallocation;
// shape change = num_reqs/num_tokens moved). Steady state hits neither branch,
// so the per-step cost is a single dict[key]=cached_obj store — no py::array
// construction, no data allocation, no recopy.
struct CachedArray {
    py::object obj;             // the cached py::array_t<T> (as a generic object)
    const void* ptr = nullptr;  // pinned pointer the cached array views
    py::ssize_t s0 = -1;        // cached extent dim0
    py::ssize_t s1 = -1;        // cached extent dim1 (-1 => 1-D)

    template <typename T>
    py::object& view_1d(T* p, py::ssize_t n) {
        if (ptr != static_cast<const void*>(p) || s1 != -1 || s0 != n) {
            obj = wrap_1d<T>(p, n);
            ptr = p;
            s0 = n;
            s1 = -1;
        }
        return obj;
    }

    // One optional per-row int32 array under `key`. The dict is reused across
    // steps, so a batch without the array deletes the key: a stale array
    // would describe the previous step's rows.
    template <typename T>
    void put_or_drop(py::dict& d, const char* key, T* p, py::ssize_t n) {
        if (p != nullptr) {
            d[key] = view_1d<T>(p, n);
        } else if (d.contains(key)) {
            PyDict_DelItemString(d.ptr(), key);
        }
    }

    template <typename T>
    py::object& view_2d(T* p, py::ssize_t rows, py::ssize_t cols) {
        if (ptr != static_cast<const void*>(p) || s0 != rows || s1 != cols) {
            obj = wrap_2d<T>(p, rows, cols);
            ptr = p;
            s0 = rows;
            s1 = cols;
        }
        return obj;
    }
};

// Persistent per-closure batch-dict state: the reused dict + the 11 cached
// array wrappers, rebuilt-on-change only. Lives for the closure's lifetime.
struct BatchDictCache {
    py::dict d;
    CachedArray block_table, slot_mapping, seq_lens, query_start_loc;
    CachedArray window_plane_table;
    CachedArray window_block_table, window_seq_lens, window_slot_mapping;
    CachedArray token_ids, positions, sample_indices, req_ids, req_indices;
    CachedArray logit_bitmasks;
    CachedArray seeds;
    CachedArray temperature, top_p, top_k, min_p, ignore_eos;
    CachedArray row_token_in_flight;
    CachedArray spec_k, spec_slots, row_shift_from_carry;
    CachedArray req_slot;
    CachedArray slot_owner;
    CachedArray ckpt_restore_plane;
    CachedArray ckpt_save_plane;
    CachedArray graph_plan, row_plans;
    bool host_keys = false;  // the dict holds the host tier's copy lists
    bool initialized = false;
};

// The per-row speculative arrays. `spec_k`: draft tokens at the end of each
// row; Python takes its verify rows from spec_k > 0. `spec_slots`: the row of
// the model's speculative state each row reads and writes (-1: no drafting).
// `row_shift_from_carry`: 1 for a verify row behind a verify frame on the
// async loop (BatchAssembler::AssembledBatch); absent on every other step.
void put_spec_rows(BatchDictCache& c, const tnd::BatchAssembler::AssembledBatch& b) {
    c.spec_k.put_or_drop(c.d, "spec_k", b.spec_k, b.num_reqs);
    c.spec_slots.put_or_drop(c.d, "spec_slots", b.spec_slots, b.num_reqs);
    c.row_shift_from_carry.put_or_drop(c.d, "row_shift_from_carry",
                                       b.row_shift_from_carry, b.num_reqs);
}

void fill_batch_dict(BatchDictCache& c,
                     const tnd::BatchAssembler::AssembledBatch& b,
                     int32_t max_blocks_per_seq, int32_t vocab_size,
                     const RowSampling* rows) {
    py::dict& d = c.d;
    // Scalars — mirrors engine_core.cpp batch_to_dict_(). Cheap to overwrite.
    d["num_reqs"] = b.num_reqs;
    d["num_tokens"] = b.num_tokens;
    d["num_decodes"] = b.num_decodes;
    d["num_prefills"] = b.num_prefills;
    d["num_decode_tokens"] = b.num_decode_tokens;
    d["num_spec_rows"] = b.num_spec_rows;
    d["max_seq_len"] = b.max_seq_len;
    // EP convoy agreement (python/tnd/_ep_runner.py:plan_from_batch). The
    // dict is reused across steps, so a non-convoy step must clear it.
    if (b.ep_lockstep_valid) {
        // (tokens, multi_rows, has_single, has_prefill, route, context_rows):
        // route and context_rows are convoy wire v7 (EpLockstepPlan.route).
        d["ep_lockstep"] = py::make_tuple(b.ep_group_tokens, b.ep_group_multi_rows,
                                          b.ep_group_has_single,
                                          b.ep_group_has_prefill,
                                          b.ep_lockstep_route,
                                          b.ep_group_context_rows);
    } else {
        d["ep_lockstep"] = py::none();
    }

    // Zero-copy views over the (stable, reused) pinned AssembledBatch fields.
    // Each store rebinds the dict slot to the cached array object; the array is
    // re-viewed only when its pointer/shape changed (see CachedArray).
    d["block_table"] =
        c.block_table.view_2d<int32_t>(b.block_table, b.num_reqs, max_blocks_per_seq);
    // Window planes (DeepSeek-V4.1): the plane of each block_table entry. Only
    // present when the engine runs planes; the dict is reused, so clear it.
    if (b.window_plane_table != nullptr) {
        d["window_plane_table"] = c.window_plane_table.view_2d<int32_t>(
            b.window_plane_table, b.num_reqs, max_blocks_per_seq);
    } else if (d.contains("window_plane_table")) {
        PyDict_DelItemString(d.ptr(), "window_plane_table");
    }
    // Window ring (gpt-oss's window layers, EngineCore::set_window_ring): the
    // ring's block table, lengths and slot mapping. Only present when the
    // engine runs the ring; the ring is set once before serve(), so the keys
    // never come and go between steps. Mirrors engine_core.cpp batch_to_dict_.
    if (b.window_block_table != nullptr) {
        d["window_block_table"] = c.window_block_table.view_2d<int32_t>(
            b.window_block_table, b.num_reqs, b.window_ring_blocks);
        d["window_seq_lens"] = c.window_seq_lens.view_1d<int32_t>(b.window_seq_lens, b.num_reqs);
        d["window_slot_mapping"] =
            c.window_slot_mapping.view_1d<int32_t>(b.window_slot_mapping, b.num_tokens);
    } else if (d.contains("window_block_table")) {
        PyDict_DelItemString(d.ptr(), "window_block_table");
        PyDict_DelItemString(d.ptr(), "window_seq_lens");
        PyDict_DelItemString(d.ptr(), "window_slot_mapping");
    }
    d["slot_mapping"] = c.slot_mapping.view_1d<int32_t>(b.slot_mapping, b.num_tokens);
    d["seq_lens"] = c.seq_lens.view_1d<int32_t>(b.seq_lens, b.num_reqs);
    d["query_start_loc"] =
        c.query_start_loc.view_1d<int32_t>(b.query_start_loc, b.num_reqs + 1);
    d["token_ids"] = c.token_ids.view_1d<int32_t>(b.token_ids, b.num_tokens);
    d["positions"] = c.positions.view_1d<int32_t>(b.positions, b.num_tokens);
    d["sample_indices"] = c.sample_indices.view_1d<int32_t>(b.sample_indices, b.num_reqs);
    d["req_ids"] = c.req_ids.view_1d<uint64_t>(b.req_ids, b.num_reqs);
    d["req_indices"] = c.req_indices.view_1d<int32_t>(b.req_indices, b.num_reqs);
    // Async serve loop: rows whose input token is still on the device. Always
    // all-zero on the synchronous path.
    if (b.row_token_in_flight != nullptr) {
        d["row_token_in_flight"] =
            c.row_token_in_flight.view_1d<uint8_t>(b.row_token_in_flight, b.num_reqs);
    } else if (d.contains("row_token_in_flight")) {
        PyDict_DelItemString(d.ptr(), "row_token_in_flight");
    }
    put_spec_rows(c, b);
    // Each row's request slot (BatchAssembler::AssembledBatch), null unless
    // the engine hands them out. The dict is reused, so clear a key that
    // would otherwise go stale.
    if (b.req_slot != nullptr) {
        d["req_slots"] = c.req_slot.view_1d<int32_t>(b.req_slot, b.num_reqs);
    } else if (d.contains("req_slots")) {
        PyDict_DelItemString(d.ptr(), "req_slots");
    }
    // The slot owner table (BatchAssembler::set_slot_owner_table), one entry
    // per request slot; null unless enabled.
    if (b.slot_owner != nullptr) {
        d["slot_owner"] = c.slot_owner.view_1d<int32_t>(b.slot_owner, b.slot_owner_len);
    } else if (d.contains("slot_owner")) {
        PyDict_DelItemString(d.ptr(), "slot_owner");
    }
    // The checkpoint plane each row restores before the forward (state
    // checkpoints on, SchedulerCore admission), -1 for none.
    if (b.ckpt_restore_plane != nullptr) {
        d["ckpt_restore_plane"] =
            c.ckpt_restore_plane.view_1d<int32_t>(b.ckpt_restore_plane, b.num_reqs);
    } else if (d.contains("ckpt_restore_plane")) {
        PyDict_DelItemString(d.ptr(), "ckpt_restore_plane");
    }
    // The checkpoint plane each row's slot is copied into before the forward
    // (SchedulerCore::hand_restore_planes_), -1 for none.
    if (b.ckpt_save_plane != nullptr) {
        d["ckpt_save_plane"] =
            c.ckpt_save_plane.view_1d<int32_t>(b.ckpt_save_plane, b.num_reqs);
    } else if (d.contains("ckpt_save_plane")) {
        PyDict_DelItemString(d.ptr(), "ckpt_save_plane");
    }

    // The step's CUDA-graph plan (csrc/core/graph_planner.h), raw bytes for
    // tnd/graph_family.py. Mirrors engine_core.cpp batch_to_dict_().
    if (b.plan != nullptr) {
        d["graph_plan"] = c.graph_plan.view_1d<uint8_t>(
            reinterpret_cast<uint8_t*>(b.plan), sizeof(tnd::graphs::StepPlan));
        d["row_plans"] = c.row_plans.view_2d<uint8_t>(
            reinterpret_cast<uint8_t*>(b.row_plans), b.plan->n_row_plans,
            sizeof(tnd::graphs::RowPlan));
    } else if (d.contains("graph_plan")) {
        PyDict_DelItemString(d.ptr(), "graph_plan");
        PyDict_DelItemString(d.ptr(), "row_plans");
    }

    // Host tier: the step's copy lists (mirrors engine_core.cpp batch_to_dict_).
    // The dict is reused, so a batch without them clears the keys.
    if (b.host_copies != nullptr) {
        tnd::put_host_copies(d, *b.host_copies);
        c.host_keys = true;
    } else if (c.host_keys) {
        tnd::drop_host_copies(d);
        c.host_keys = false;
    }

    // logit_bitmasks — REQUIRED for the CUDA-graph fast path. The C++ engine
    // BatchAssembler always populates this (0xFF = all tokens allowed when no
    // grammar is active), and CUDAGraphBuffers::populate() ensure()s a non-None
    // int32 bitmask. Without this key the runner's batch.get("logit_bitmasks")
    // is None, populate() throws "logit_bitmasks must be int32", and EVERY
    // decode step silently falls back to eager — the ~4.5x server per-step gap.
    // Mirrors engine_core.cpp batch_to_dict_() (it exposes the same uint32 view).
    if (b.logit_bitmasks != nullptr && vocab_size > 0) {
        const int32_t bitmask_size = (vocab_size + 31) / 32;
        d["logit_bitmasks"] = c.logit_bitmasks.view_2d<uint32_t>(
            b.logit_bitmasks, b.num_reqs, bitmask_size);
        // Rows whose mask a grammar wrote; 0 = every row all ones.
        d["grammar_rows"] = b.num_grammar_rows;
    }

    // Per-row sampling settings. PER-ROW data belongs in the batch dict, not
    // the sp_dict: the sp_dict is cached across steps, so a per-row array
    // placed there goes stale the moment the batch changes.
    //
    // The serve loop publishes these arrays on EVERY non-empty step (seeds
    // all-(-1) included), so an absent `seeds` key means "no server-side row
    // information" and nothing else -- the in-process engine's dict, where the
    // scalar seed is authoritative. The keys are deleted rather than set to
    // None when there is no row information, because the dict is reused across
    // steps and a stale entry would outlive the batch that owned it.
    //
    // `sampling_uniform` is 1 when every row shares the batch-wide sampling
    // settings (then sp_dict holds them and the scalar path runs as before),
    // and 0 when the Python side must sample each row with its own settings.
    static const char* kRowKeys[] = {"seeds", "temperature", "top_p", "top_k",
                                     "min_p", "ignore_eos", "sampling_uniform"};
    if (rows != nullptr) {
        const py::ssize_t n = b.num_reqs;
        d["seeds"] = c.seeds.view_1d<int64_t>(const_cast<int64_t*>(rows->seeds), n);
        d["temperature"] =
            c.temperature.view_1d<float>(const_cast<float*>(rows->temperature), n);
        d["top_p"] = c.top_p.view_1d<float>(const_cast<float*>(rows->top_p), n);
        d["top_k"] = c.top_k.view_1d<int32_t>(const_cast<int32_t*>(rows->top_k), n);
        d["min_p"] = c.min_p.view_1d<float>(const_cast<float*>(rows->min_p), n);
        d["ignore_eos"] =
            c.ignore_eos.view_1d<uint8_t>(const_cast<uint8_t*>(rows->ignore_eos), n);
        d["sampling_uniform"] = rows->uniform ? 1 : 0;
    } else {
        for (const char* key : kRowKeys) {
            if (d.contains(key)) PyDict_DelItemString(d.ptr(), key);
        }
    }
}

// Fields that compose the sp_dict: the step's shared settings (the first real
// row's when the step is mixed). The dict is rebuilt only when one of these
// changes. The serve loop forces `seed` to -1 and `ignore_eos` to false here:
// both are per row, and the batch dict's arrays are authoritative for them.
// max_new_tokens is the first row's; only the speculative path reads it.
bool sp_unchanged(const ServerSamplingParams& a, const ServerSamplingParams& b) {
    return a.temperature == b.temperature && a.top_p == b.top_p &&
           a.top_k == b.top_k && a.min_p == b.min_p &&
           a.repetition_penalty == b.repetition_penalty &&
           a.frequency_penalty == b.frequency_penalty &&
           a.presence_penalty == b.presence_penalty &&
           a.max_new_tokens == b.max_new_tokens && a.seed == b.seed &&
           a.logprobs == b.logprobs && a.ignore_eos == b.ignore_eos;
}

void fill_sp_dict(py::dict& d, const ServerSamplingParams& sp) {
    d["temperature"] = sp.temperature;
    d["top_p"] = sp.top_p;
    d["top_k"] = sp.top_k;
    d["min_p"] = sp.min_p;
    d["repetition_penalty"] = sp.repetition_penalty;
    d["frequency_penalty"] = sp.frequency_penalty;
    d["presence_penalty"] = sp.presence_penalty;
    d["max_new_tokens"] = sp.max_new_tokens;
    d["seed"] = sp.seed;
    d["logprobs"] = sp.logprobs;
    d["ignore_eos"] = sp.ignore_eos;
}


// One attribute of a Python ForwardOutOfMemory, or `fallback` when it is
// absent, None or not of type T. Called with the GIL held, before the error is
// cleared.
template <typename T>
T oom_attr(py::error_already_set& e, const char* name, T fallback) {
    try {
        py::object v = e.value();
        if (!v || !py::hasattr(v, name))
            return fallback;
        py::object f = v.attr(name);
        if (f.is_none())
            return fallback;
        return f.cast<T>();
    } catch (...) {
        return fallback;
    }
}

// The C++ ForwardOutOfMemory for a Python one: the `fit_fraction` tnd.serve
// measured from the allocator's numbers, and, when `lockstep` is allowed,
// whether the rank kept the EP lockstep (`lockstep_kept`, with
// `drained_exchanges` and `drain_ms`). A collect never drains: its
// out-of-memory comes after the step's exchanges are all on the GPU, and it
// stays fatal.
ForwardOutOfMemory oom_from_python(py::error_already_set& e, const std::string& what,
                                   bool lockstep) {
    const double fit = oom_attr<double>(e, "fit_fraction", 0.0);
    if (!lockstep)
        return ForwardOutOfMemory(what, fit);
    return ForwardOutOfMemory(what, fit, oom_attr<bool>(e, "lockstep_kept", false),
                              oom_attr<int32_t>(e, "drained_exchanges", 0),
                              oom_attr<double>(e, "drain_ms", 0.0));
}

// The serve loop's speculative output buffers: accepted count per row, the
// rows' tokens flat, and each row's offset into them (`off` may be null).
// `ids_cap`: how many ints `ids` holds; -1 when the caller does not say (the
// synchronous crossing), and then nothing is checked, as before. `rows_cap`:
// how many rows `acc` holds (`off` holds one more); -1 = not said, not checked.
struct RaggedOut {
    int32_t* acc;
    int32_t* ids;
    int32_t* off;
    int64_t ids_cap = -1;
    int64_t rows_cap = -1;
};

// A result without `accepted_counts` on a speculative server: one token per
// row. A self-drafting model's server takes the plain callback (M1a), which
// returns only the plain keys on a step without verify rows; the serve loop
// still folds and streams through the ragged buffers.
void one_token_per_row(py::ssize_t n, const int32_t* tok, const RaggedOut& o) {
    check_ragged_fits(n, o.ids_cap);
    for (py::ssize_t i = 0; i < n; ++i) {
        o.acc[i] = 1;
        o.ids[i] = tok[i];
        if (o.off != nullptr) o.off[i] = static_cast<int32_t>(i);
    }
    if (o.off != nullptr) o.off[n] = static_cast<int32_t>(n);
}

// `emitted_token_ids` as a list of per-row sequences (the host-side
// proposers' callback): each row's tokens go to its offset.
void copy_emitted_list(const py::list& emitted, py::ssize_t n,
                       const int32_t* out_off, int32_t* out_ids, int64_t cap) {
    if (static_cast<py::ssize_t>(emitted.size()) != n) {
        throw std::runtime_error(
            "forward bridge: emitted_token_ids length mismatch");
    }
    for (py::ssize_t i = 0; i < n; ++i) {
        py::sequence row = emitted[i].cast<py::sequence>();
        const py::ssize_t row_len = row.size();
        const int32_t off_beg =
            out_off ? out_off[i] : static_cast<int32_t>(i);
        check_ragged_fits(static_cast<int64_t>(off_beg) + row_len, cap);
        for (py::ssize_t j = 0; j < row_len; ++j) {
            out_ids[off_beg + j] = row[j].cast<int32_t>();
        }
    }
}

// `emitted_token_ids` as one flat int32 array, the rows' tokens in row order
// (a self-drafting model, plan-2026-11-09 M1a): one copy. Its length must be
// the offsets' total.
void copy_emitted_array(const py::handle& emitted, py::ssize_t n,
                        const int32_t* out_off, int32_t* out_ids, int64_t cap) {
    auto arr = py::array_t<int32_t, py::array::c_style | py::array::forcecast>::ensure(emitted);
    const py::ssize_t total = out_off ? out_off[n] : n;
    const bool shape_ok = arr && arr.ndim() == 1 && arr.size() == total;
    if (!shape_ok) {
        throw std::runtime_error(
            "forward bridge: emitted_token_ids array length mismatch");
    }
    check_ragged_fits(total, cap);
    std::memcpy(out_ids, arr.data(), static_cast<size_t>(total) * sizeof(int32_t));
}

// The speculative (ragged) outputs into the serve loop's buffers.
void copy_ragged(const py::dict& result, py::ssize_t n, const int32_t* tok,
                 const RaggedOut& o) {
    // n counts and n + 1 offsets, on either road below. The async collect
    // checked already (collect_into); a capacity the sync crossing does not
    // give (-1) is not checked.
    check_ragged_rows(n, o.rows_cap);
    if (!result.contains("accepted_counts")) {
        one_token_per_row(n, tok, o);
        return;
    }
    auto acc_arr = result["accepted_counts"].cast<py::array_t<int32_t>>();
    if (acc_arr.size() != n) {
        throw std::runtime_error(
            "forward bridge: accepted_counts length mismatch");
    }
    std::memcpy(o.acc, acc_arr.data(), n * sizeof(int32_t));
    if (result.contains("new_token_offsets")) {
        auto off_arr =
            result["new_token_offsets"].cast<py::array_t<int32_t>>();
        if (off_arr.size() != n + 1) {
            throw std::runtime_error(
                "forward bridge: new_token_offsets length mismatch");
        }
        std::memcpy(o.off, off_arr.data(), (n + 1) * sizeof(int32_t));
    }
    if (!result.contains("emitted_token_ids")) return;
    py::object emitted = result["emitted_token_ids"];
    if (py::isinstance<py::list>(emitted)) {
        copy_emitted_list(emitted.cast<py::list>(), n, o.off, o.ids, o.ids_cap);
    } else {
        copy_emitted_array(emitted, n, o.off, o.ids, o.ids_cap);
    }
}

// The verify rows the EOS cut lowered (serve.py `_async_step_finisher`):
// `spec_cut_rows` (row indices) and `spec_cut_slots` (the spec slot each ran
// on), present only on a step that has such a row. Read into `cut`.
void copy_spec_cut(const py::dict& result, py::ssize_t n, SpecCutOut& cut) {
    auto rows = py::array_t<int32_t, py::array::c_style | py::array::forcecast>::ensure(
        result["spec_cut_rows"]);
    auto slots = py::array_t<int32_t, py::array::c_style | py::array::forcecast>::ensure(
        result["spec_cut_slots"]);
    if (!rows || !slots || rows.ndim() != 1 || slots.ndim() != 1 ||
        rows.size() != slots.size() || rows.size() > n) {
        throw std::runtime_error(
            "async forward collect: spec_cut_rows/spec_cut_slots shape mismatch");
    }
    const int32_t* r = rows.data();
    for (py::ssize_t i = 0; i < rows.size(); ++i) {
        if (r[i] < 0 || r[i] >= n)
            throw std::runtime_error("async forward collect: spec_cut_rows out of range");
    }
    std::memcpy(cut.rows, r, static_cast<size_t>(rows.size()) * sizeof(int32_t));
    std::memcpy(cut.slots, slots.data(), static_cast<size_t>(rows.size()) * sizeof(int32_t));
    cut.n = static_cast<int32_t>(rows.size());
}

// One async collect: `collect_cb(slot)`'s result into the serve loop's buffers,
// and into its ragged buffers when `ragged` is given (the speculative collect),
// with the EOS cut's rows into `cut` when given.
// A Python error leaves as a plain C++ exception, converted under the GIL.
int32_t collect_into(const py::object& collect_cb, int32_t slot, uint64_t* out_req_ids,
                     int32_t* out_tokens, bool* out_finished, const RaggedOut* ragged,
                     SpecCutOut* cut = nullptr) {
    const auto gil_requested = gil_request_time();
    py::gil_scoped_acquire gil;
    GilHoldMark gil_mark("collect", gil_requested, 0);
    try {
        py::dict result = collect_cb(slot).cast<py::dict>();
        // The callback's wait with the GIL released (`forward_collect`); sent
        // only under TND_STEP_PROFILE, so the lookup runs only then.
        if (kStepProfile && result.contains("gil_released_ms"))
            gil_mark.add_released_ms(result["gil_released_ms"].cast<double>());
        auto req_ids_arr = result["req_ids"].cast<py::array_t<uint64_t>>();
        auto tokens_arr = result["tokens"].cast<py::array_t<int32_t>>();
        auto finished_arr = result["finished"].cast<py::array_t<bool>>();
        const py::ssize_t n = req_ids_arr.size();
        if (tokens_arr.size() != n || finished_arr.size() != n) {
            throw std::runtime_error(
                "async forward collect: req_ids/tokens/finished length mismatch");
        }
        // Before any write: on the speculative collect the loop sizes every
        // per-row buffer (out_req_ids, out_tokens, out_finished: batch rows;
        // the accepted counts: rows_cap, never more) to hold rows_cap rows, so
        // one check covers them all. The plain collect has no capacity to
        // check against (AsyncForwardFns::collect takes none).
        if (ragged != nullptr)
            check_ragged_rows(n, ragged->rows_cap);
        const uint64_t* rid = req_ids_arr.data();
        const int32_t* tok = tokens_arr.data();
        const bool* fin = finished_arr.data();
        for (py::ssize_t i = 0; i < n; ++i) {
            out_req_ids[i] = rid[i];
            out_tokens[i] = tok[i];
            out_finished[i] = fin[i];
        }
        if (ragged != nullptr) {
            check_ragged_keys(result.contains("accepted_counts"),
                              result.contains("new_token_offsets"),
                              result.contains("emitted_token_ids"));
            copy_ragged(result, n, tok, *ragged);
        }
        if (cut != nullptr) {
            // One key lookup per collected step; the arrays only on a step
            // that has a cut row.
            cut->n = 0;
            if (result.contains("spec_cut_rows"))
                copy_spec_cut(result, n, *cut);
        }
        gil_mark.set_rows(static_cast<int32_t>(n));
        return static_cast<int32_t>(n);
    } catch (py::error_already_set& e) {
        std::string msg = e.what();
        const bool oom = e.matches(PyExc_MemoryError);
        if (oom) {
            // Already logged and cleaned up by tnd.serve; no second traceback.
            ForwardOutOfMemory err =
                oom_from_python(e, "python forward collect failed: " + msg, false);
            e.restore();
            PyErr_Clear();
            throw err;
        }
        e.discard_as_unraisable("tnd async forward collect");
        throw std::runtime_error("python forward collect failed: " + msg);
    }
}

}  // namespace

ForwardSampleFn make_python_forward_bridge(py::object forward_cb,
                                           int32_t max_blocks_per_seq,
                                           int32_t vocab_size) {
    // Persistent per-closure state (rebuilt-on-change). Held by shared_ptr so the
    // resulting std::function stays copyable; created lazily under the GIL on the
    // first step (py::dict construction needs the GIL held).
    struct State {
        BatchDictCache batch;
        py::dict sp_dict;
        ServerSamplingParams last_sp;
        bool sp_initialized = false;
    };
    auto state = std::make_shared<State>();

    return [forward_cb, max_blocks_per_seq, vocab_size, state](
               const tnd::BatchAssembler::AssembledBatch& batch,
               const ServerSamplingParams& step,
               const std::vector<std::vector<int32_t>>* /*output_token_ids*/,
               const RowSampling* rows,
               uint64_t* out_req_ids, int32_t* out_tokens, bool* out_finished,
               int32_t* out_accepted_counts, int32_t* out_new_token_ids,
               int32_t* out_new_token_offsets) -> int32_t {
        // The driver released the GIL for engine work; re-acquire it here.
        const auto gil_requested = gil_request_time();
        py::gil_scoped_acquire gil;
        GilHoldMark gil_mark("step", gil_requested, batch.num_reqs);
        // Everything below this point touches Python. A failure used to escape
        // as pybind11::error_already_set and, with no catch anywhere between
        // this lambda and ServeLoop's driver thread, reach std::terminate — one
        // bad request killed the server. Convert it to a plain C++ exception
        // HERE, while the GIL is still held by `gil` above: error_already_set
        // owns Python objects whose destructor needs the GIL, so letting it
        // cross the GIL boundary is itself a crash. The whole body is covered
        // rather than the callback call alone — a missing result key raises
        // KeyError and a bad element type raises TypeError just as readily as
        // the forward pass raises.
        try {
            // Reused batch dict: only the changed scalars + re-sliced array views
            // are updated (the pinned data pointers are stable across steps).
            if (!state->batch.initialized) {
                state->batch.d = py::dict();
                state->batch.initialized = true;
            }
            fill_batch_dict(state->batch, batch, max_blocks_per_seq, vocab_size,
                            rows);
            py::dict& batch_dict = state->batch.d;

            // Reused sp dict: rebuilt only when the step's settings change.
            if (!state->sp_initialized || !sp_unchanged(state->last_sp, step)) {
                state->sp_dict = py::dict();
                fill_sp_dict(state->sp_dict, step);
                state->last_sp = step;
                state->sp_initialized = true;
            }
            py::dict& sp_dict = state->sp_dict;

            // M1: output_token_ids = None (penalties history threaded in M2).
            py::dict result =
                forward_cb(batch_dict, sp_dict, py::none()).cast<py::dict>();

            auto req_ids_arr =
                result["req_ids"].cast<py::array_t<uint64_t>>();
            auto tokens_arr =
                result["tokens"].cast<py::array_t<int32_t>>();
            auto finished_arr =
                result["finished"].cast<py::array_t<bool>>();

            const py::ssize_t n = req_ids_arr.size();
            if (tokens_arr.size() != n || finished_arr.size() != n) {
                throw std::runtime_error(
                    "forward bridge: req_ids/tokens/finished length mismatch");
            }

            const uint64_t* rid = req_ids_arr.data();
            const int32_t* tok = tokens_arr.data();
            const bool* fin = finished_arr.data();
            for (py::ssize_t i = 0; i < n; ++i) {
                out_req_ids[i] = rid[i];
                out_tokens[i] = tok[i];
                out_finished[i] = fin[i];
            }

            if (out_accepted_counts != nullptr) {
                copy_ragged(result, n, tok,
                            RaggedOut{out_accepted_counts, out_new_token_ids,
                                      out_new_token_offsets});
            }
            return static_cast<int32_t>(n);
        } catch (py::error_already_set& e) {
            std::string msg = e.what();
            // Clear the Python error indicator and drop the exception's own
            // Python references while we still hold the GIL. Past this line no
            // Python-owned state is alive in the propagating exception.
            const bool oom = e.matches(PyExc_MemoryError);
            if (oom) {
                // Already logged and cleaned up by tnd.serve; no second traceback.
                ForwardOutOfMemory err =
                    oom_from_python(e, "python forward bridge failed: " + msg, true);
                e.restore();
                PyErr_Clear();
                throw err;
            }
            e.discard_as_unraisable("tnd forward bridge");
            throw std::runtime_error("python forward bridge failed: " + msg);
        }
    };
}

AsyncForwardFns make_python_async_bridge(py::object launch_cb,
                                         py::object collect_cb,
                                         int32_t max_blocks_per_seq,
                                         int32_t vocab_size,
                                         py::object mark_cb) {
    struct State {
        BatchDictCache batch;
        py::dict sp_dict;
        ServerSamplingParams last_sp;
        bool sp_initialized = false;
    };
    auto state = std::make_shared<State>();

    AsyncForwardFns fns;
    fns.launch = [launch_cb, max_blocks_per_seq, vocab_size, state](
                     const tnd::BatchAssembler::AssembledBatch& batch,
                     const ServerSamplingParams& step, const RowSampling* rows,
                     int32_t slot) {
        const auto gil_requested = gil_request_time();
        py::gil_scoped_acquire gil;
        GilHoldMark gil_mark("launch", gil_requested, batch.num_reqs);
        try {
            if (!state->batch.initialized) {
                state->batch.d = py::dict();
                state->batch.initialized = true;
            }
            fill_batch_dict(state->batch, batch, max_blocks_per_seq, vocab_size,
                            rows);
            if (!state->sp_initialized || !sp_unchanged(state->last_sp, step)) {
                state->sp_dict = py::dict();
                fill_sp_dict(state->sp_dict, step);
                state->last_sp = step;
                state->sp_initialized = true;
            }
            launch_cb(state->batch.d, state->sp_dict, slot);
        } catch (py::error_already_set& e) {
            std::string msg = e.what();
            const bool oom = e.matches(PyExc_MemoryError);
            if (oom) {
                // Already logged and cleaned up by tnd.serve; no second traceback.
                ForwardOutOfMemory err =
                    oom_from_python(e, "python forward launch failed: " + msg, true);
                e.restore();
                PyErr_Clear();
                throw err;
            }
            e.discard_as_unraisable("tnd async forward launch");
            throw std::runtime_error("python forward launch failed: " + msg);
        }
    };
    fns.collect = [collect_cb](int32_t slot, uint64_t* out_req_ids,
                               int32_t* out_tokens, bool* out_finished) -> int32_t {
        return collect_into(collect_cb, slot, out_req_ids, out_tokens, out_finished,
                            nullptr);
    };
    // The speculative collect (phase A5): the same result, plus its ragged keys
    // (`accepted_counts`, `new_token_offsets`, `emitted_token_ids`, from
    // serve.py's async collect), or one token per row when it has none.
    fns.collect_spec = [collect_cb](int32_t slot, uint64_t* out_req_ids,
                                    int32_t* out_tokens, bool* out_finished,
                                    int32_t* out_acc, int32_t* out_ids,
                                    int32_t* out_off, int32_t ids_capacity,
                                    SpecCutOut* cut) -> int32_t {
        const RaggedOut ragged{out_acc, out_ids, out_off, ids_capacity,
                               cut != nullptr ? cut->rows_cap : -1};
        return collect_into(collect_cb, slot, out_req_ids, out_tokens, out_finished,
                            &ragged, cut);
    };
    // The rollback mark of the cut rows that survive the fold (SpecCutOut).
    // Called only on a step with such a row.
    if (!mark_cb.is_none()) {
        fns.mark_cut = [mark_cb](int32_t slot, const int32_t* rows, int32_t n) {
            py::gil_scoped_acquire gil;
            try {
                py::array_t<int32_t> arr(n);
                std::memcpy(arr.mutable_data(), rows, static_cast<size_t>(n) * sizeof(int32_t));
                mark_cb(slot, arr);
            } catch (py::error_already_set& e) {
                std::string msg = e.what();
                e.discard_as_unraisable("tnd async spec rollback mark");
                throw std::runtime_error("python spec rollback mark failed: " + msg);
            }
        };
    }
    return fns;
}

HostRestoreFns make_python_host_restore_bridge(py::object poll_cb,
                                               py::object enqueue_cb) {
    HostRestoreFns fns;
    if (poll_cb.is_none() || enqueue_cb.is_none()) return fns;
    fns.poll_completed = [poll_cb]() -> std::vector<int64_t> {
        py::gil_scoped_acquire gil;
        try {
            py::object res = poll_cb();
            if (res.is_none()) return {};
            std::vector<int64_t> out;
            py::sequence seq = res.cast<py::sequence>();
            out.reserve(static_cast<size_t>(py::len(seq)));
            for (py::handle h : seq) {
                out.push_back(h.cast<int64_t>());
            }
            return out;
        } catch (py::error_already_set& e) {
            std::string msg = e.what();
            e.discard_as_unraisable("tnd host restore poll");
            throw std::runtime_error("python host restore poll failed: " + msg);
        }
    };
    fns.enqueue = [enqueue_cb](const std::vector<tnd::PendingRestoreJob>& jobs) {
        if (jobs.empty()) return;
        py::gil_scoped_acquire gil;
        try {
            py::list py_jobs;
            for (const auto& job : jobs) {
                py_jobs.append(tnd::pending_restore_job_to_dict(job));
            }
            enqueue_cb(py_jobs);
        } catch (py::error_already_set& e) {
            std::string msg = e.what();
            e.discard_as_unraisable("tnd host restore enqueue");
            throw std::runtime_error("python host restore enqueue failed: " + msg);
        }
    };
    return fns;
}

}  // namespace server
}  // namespace tnd
