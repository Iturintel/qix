#pragma once

// The host tier's copy lists as numpy arrays in a batch dict. Shared by the
// in-process engine (csrc/core/engine_core.cpp batch_to_dict_) and the C++
// serve bridge (csrc/server/forward_bridge.cpp fill_batch_dict), so the two
// dicts carry the same keys. Needs pybind11; include only from binding code.

#include <cstring>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "csrc/core/host_tier.h"

namespace tnd {

// Keys, in pairs (source, destination): see HostTierCopies for the order the
// runner keeps.
inline constexpr const char* kHostTierKeys[] = {
    "spill_blocks", "spill_slots", "restore_slots", "restore_blocks",
    "spill_planes", "spill_plane_slots", "restore_plane_slots", "restore_planes",
    "rotate_blocks", "rotate_slots", "rotate_lens", "rotate_flush"};
inline constexpr int kNumHostTierKeys = 12;

// Each list becomes an int32 numpy array that owns a copy (the lists are a few
// hundred entries at most, and a copy outlives the next step's lists).
inline void put_host_copies(pybind11::dict& d, const HostTierCopies& c) {
    const std::vector<int32_t>* lists[] = {
        &c.spill_blocks, &c.spill_slots, &c.restore_slots, &c.restore_blocks,
        &c.spill_planes, &c.spill_plane_slots, &c.restore_plane_slots, &c.restore_planes,
        &c.rotate_blocks, &c.rotate_slots, &c.rotate_lens, &c.rotate_flush};
    for (int k = 0; k < kNumHostTierKeys; ++k) {
        const std::vector<int32_t>& v = *lists[k];
        pybind11::array_t<int32_t> a(static_cast<pybind11::ssize_t>(v.size()));
        if (!v.empty()) std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(int32_t));
        d[kHostTierKeys[k]] = std::move(a);
    }
}

// Remove the keys from a reused dict (the tier is off for this batch).
inline void drop_host_copies(pybind11::dict& d) {
    for (const char* key : kHostTierKeys)
        if (d.contains(key)) PyDict_DelItemString(d.ptr(), key);
}

// Convert one PendingRestoreJob to a Python dict with int32 numpy arrays.
inline pybind11::dict pending_restore_job_to_dict(const PendingRestoreJob& job) {
    auto to_arr = [](const std::vector<int32_t>& v) {
        pybind11::array_t<int32_t> a(static_cast<pybind11::ssize_t>(v.size()));
        if (!v.empty()) std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(int32_t));
        return a;
    };
    pybind11::dict d;
    d["req_id"] = job.req_id;
    d["restore_slots"] = to_arr(job.restore_slots);
    d["restore_blocks"] = to_arr(job.restore_blocks);
    d["restore_plane_slots"] = to_arr(job.restore_plane_slots);
    d["restore_planes"] = to_arr(job.restore_planes);
    if (job.has_prereq_spills()) {
        pybind11::dict p;
        if (!job.prereq_spill_blocks.empty()) {
            p["spill_blocks"] = to_arr(job.prereq_spill_blocks);
            p["spill_slots"] = to_arr(job.prereq_spill_slots);
        }
        if (!job.prereq_spill_planes.empty()) {
            p["spill_planes"] = to_arr(job.prereq_spill_planes);
            p["spill_plane_slots"] = to_arr(job.prereq_spill_plane_slots);
        }
        if (!job.prereq_rotate_blocks.empty()) {
            p["rotate_blocks"] = to_arr(job.prereq_rotate_blocks);
            p["rotate_slots"] = to_arr(job.prereq_rotate_slots);
            p["rotate_lens"] = to_arr(job.prereq_rotate_lens);
        }
        if (!job.prereq_rotate_flush.empty()) {
            p["rotate_flush"] = to_arr(job.prereq_rotate_flush);
        }
        d["prereq"] = std::move(p);
    }
    return d;
}

}  // namespace tnd
