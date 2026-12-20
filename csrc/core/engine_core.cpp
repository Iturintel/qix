#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "csrc/core/engine_core.h"
#include "csrc/core/host_tier_py.h"
#include "csrc/distributed/tp_batch_channel.h"
#include "csrc/sampling/grammar_state.h"

namespace py = pybind11;

namespace tnd {

namespace {
// Map Python task string ("generate" | "embed") to the C++ enum.
// task=="embed" with max_output>0 is silently coerced to max_output=0 and
// triggers a one-shot stderr warning per process (R8 in design 2026-05-13).
TaskType parse_task_and_coerce(const std::string& task, int32_t& max_output) {
    if (task == "embed") {
        if (max_output > 0) {
            static std::atomic<bool> warned{false};
            bool was_warned = warned.exchange(true);
            if (!was_warned) {
                std::fprintf(stderr,
                    "[tnd] warning: task='embed' with max_new_tokens=%d; "
                    "coercing to 0 (further warnings suppressed)\n",
                    max_output);
            }
            max_output = 0;
        }
        return TaskType::EMBED;
    }
    return TaskType::GENERATE;
}
}  // namespace

// Wrapper class for pybind11 to handle numpy and GIL management
class EngineCorePy : public EngineCore {
public:
    using EngineCore::EngineCore;

    void add_request(uint64_t req_id, py::array_t<int32_t> token_ids,
                     int32_t max_output,
                     const std::string& task = "generate",
                     std::shared_ptr<GrammarState> grammar = nullptr,
                     int32_t num_spec_tokens = 0,
                     uint64_t extra_key_lo = 0, uint64_t extra_key_hi = 0,
                     int32_t eos_floor = 0) {
        auto buf = token_ids.request();
        auto* ptr = static_cast<int32_t*>(buf.ptr);
        int32_t n = static_cast<int32_t>(buf.size);
        TaskType t = parse_task_and_coerce(task, max_output);

        py::gil_scoped_release release;
        add_request_raw(req_id, ptr, n, max_output, t, std::move(grammar),
                        num_spec_tokens, extra_key_lo, extra_key_hi, eos_floor);
    }

    void load_tokenizer_py(const std::string& path) {
        py::gil_scoped_release release;
        this->load_tokenizer(path);
    }

    void add_request_string_py(uint64_t req_id, const std::string& prompt,
                               int32_t max_output,
                               const std::string& task = "generate",
                               std::shared_ptr<GrammarState> grammar = nullptr,
                               int32_t num_spec_tokens = 0) {
        TaskType t = parse_task_and_coerce(task, max_output);
        py::gil_scoped_release release;
        this->add_request_string(req_id, prompt, max_output, t,
                                 std::move(grammar), num_spec_tokens);
    }

    // The per-row speculative arrays, zero-copy: `spec_k` (draft tokens at the
    // end of each row) and `spec_slots` (the row of the model's speculative
    // state each row reads and writes; -1 for a row that does not draft).
    void add_spec_rows_(py::dict& result, const BatchAssembler::AssembledBatch& batch) {
        if (batch.spec_k != nullptr) {
            result["spec_k"] = py::array_t<int32_t>(
                {batch.num_reqs}, batch.spec_k, py::cast(this));
        }
        if (batch.spec_slots != nullptr) {
            result["spec_slots"] = py::array_t<int32_t>(
                {batch.num_reqs}, batch.spec_slots, py::cast(this));
        }
        // Only on an async verify step (set_spec_overlap_ok); absent otherwise.
        // With it the in-flight flags, so a test that drives this dict through
        // the model runner feeds a row behind a frame from the last-token store
        // (plan-2026-11-15 §5). Other steps keep today's dict.
        if (batch.row_shift_from_carry != nullptr) {
            result["row_shift_from_carry"] = py::array_t<uint8_t>(
                {batch.num_reqs}, batch.row_shift_from_carry, py::cast(this));
            result["row_token_in_flight"] = py::array_t<uint8_t>(
                {batch.num_reqs}, batch.row_token_in_flight, py::cast(this));
        }
    }

    // Build the Python batch dict from an assembled batch. Shared by step(),
    // step_initial(), and step_begin() so the (large) zero-copy array wiring lives
    // in one place. `finished_arr` is the flat uint64 finished-id array for this
    // call (empty for the schedule-only entry points).
    py::dict batch_to_dict_(BatchAssembler::AssembledBatch& batch,
                            const ScheduleResult* sched_ptr,
                            py::array_t<uint64_t> finished_arr) {
        if (sched_ptr->num_scheduled == 0) {
            py::dict result;
            result["num_reqs"] = 0;
            result["num_tokens"] = 0;
            result["finished_ids"] = finished_arr;
            result["preempted_req_ids"] = py::array_t<uint64_t>(
                {static_cast<py::ssize_t>(sched_ptr->num_preempted)},
                sched_ptr->preempted_req_ids.data(), py::cast(this));
            return result;
        }

        py::dict result;
        result["num_reqs"] = batch.num_reqs;
        result["num_tokens"] = batch.num_tokens;
        result["num_decodes"] = batch.num_decodes;
        result["num_prefills"] = batch.num_prefills;
        result["num_decode_tokens"] = batch.num_decode_tokens;
        result["num_spec_rows"] = batch.num_spec_rows;
        result["num_cascade_blocks"] = batch.num_cascade_blocks;
        result["should_cascade"] = batch.should_cascade;

        if (batch.logit_bitmasks) {
            int32_t bitmask_size = (vocab_size() + 31) / 32;
            result["logit_bitmasks"] = py::array_t<uint32_t>(
                {batch.num_reqs, bitmask_size},
                batch.logit_bitmasks, py::cast(this));
            // Rows whose mask a grammar wrote; 0 = all ones.
            result["grammar_rows"] = batch.num_grammar_rows;
        }

        result["block_table"] = py::array_t<int32_t>(
            {batch.num_reqs, max_blocks_per_seq()},
            batch.block_table, py::cast(this));
        result["slot_mapping"] = py::array_t<int32_t>(
            {batch.num_tokens},
            batch.slot_mapping, py::cast(this));
        result["seq_lens"] = py::array_t<int32_t>(
            {batch.num_reqs},
            batch.seq_lens, py::cast(this));
        result["query_start_loc"] = py::array_t<int32_t>(
            {batch.num_reqs + 1},
            batch.query_start_loc, py::cast(this));
        result["token_ids"] = py::array_t<int32_t>(
            {batch.num_tokens},
            batch.token_ids, py::cast(this));
        result["req_ids"] = py::array_t<uint64_t>(
            {batch.num_reqs},
            batch.req_ids, py::cast(this));
        result["req_indices"] = py::array_t<int32_t>(
            {batch.num_reqs},
            batch.req_indices, py::cast(this));
        // Each row's request slot, when the engine hands them out
        // (set_request_slots).
        if (batch.req_slot != nullptr) {
            result["req_slots"] = py::array_t<int32_t>(
                {batch.num_reqs}, batch.req_slot, py::cast(this));
        }
        // The checkpoint plane each row restores before the forward
        // (state checkpoints on), -1 for none.
        if (batch.ckpt_restore_plane != nullptr) {
            result["ckpt_restore_plane"] = py::array_t<int32_t>(
                {batch.num_reqs}, batch.ckpt_restore_plane, py::cast(this));
        }
        // The checkpoint plane each row's slot is copied into before the
        // forward (state checkpoints on), -1 for none.
        if (batch.ckpt_save_plane != nullptr) {
            result["ckpt_save_plane"] = py::array_t<int32_t>(
                {batch.num_reqs}, batch.ckpt_save_plane, py::cast(this));
        }
        // The slot owner table (set_slot_owner_table), one entry per slot.
        if (batch.slot_owner != nullptr) {
            result["slot_owner"] = py::array_t<int32_t>(
                {batch.slot_owner_len}, batch.slot_owner, py::cast(this));
        }
        // Each row's window plane per block column (-1 = none), when window
        // planes are on (set_window_planes). The serving bridge sends the same
        // table (forward_bridge.cpp); without it here an in-process model that
        // keeps its window in planes had no table to bind.
        if (batch.window_plane_table != nullptr) {
            result["window_plane_table"] = py::array_t<int32_t>(
                {batch.num_reqs, max_blocks_per_seq()},
                batch.window_plane_table, py::cast(this));
        }
        // Window ring (set_window_ring): the window layers' block table,
        // lengths and slot mapping. Absent with the ring off, so a batch
        // without the ring is the dict it was before. The serving bridge
        // sends the same three (forward_bridge.cpp).
        if (batch.window_block_table != nullptr) {
            result["window_block_table"] = py::array_t<int32_t>(
                {batch.num_reqs, batch.window_ring_blocks},
                batch.window_block_table, py::cast(this));
            result["window_seq_lens"] = py::array_t<int32_t>(
                {batch.num_reqs}, batch.window_seq_lens, py::cast(this));
            result["window_slot_mapping"] = py::array_t<int32_t>(
                {batch.num_tokens}, batch.window_slot_mapping, py::cast(this));
        }
        result["positions"] = py::array_t<int32_t>(
            {batch.num_tokens},
            batch.positions, py::cast(this));
        result["sample_indices"] = py::array_t<int32_t>(
            {batch.num_reqs},
            batch.sample_indices, py::cast(this));
        add_spec_rows_(result, batch);
        result["num_embed_reqs"] = batch.num_embed_reqs;
        if (batch.num_embed_reqs > 0) {
            result["embed_token_starts"] = py::array_t<int32_t>(
                {batch.num_embed_reqs},
                batch.embed_token_starts, py::cast(this));
            result["embed_token_ends"] = py::array_t<int32_t>(
                {batch.num_embed_reqs},
                batch.embed_token_ends, py::cast(this));
            result["embed_req_indices"] = py::array_t<int32_t>(
                {batch.num_embed_reqs},
                batch.embed_req_indices, py::cast(this));
            result["embed_req_ids"] = py::array_t<uint64_t>(
                {batch.num_embed_reqs},
                batch.embed_req_ids, py::cast(this));
        }
        result["max_seq_len"] = batch.max_seq_len;
        // The step's CUDA-graph plan (graph_planner.h): raw bytes, read by
        // tnd/graph_family.py with one struct.unpack_from. Zero-copy views of the
        // assembler's buffer set.
        if (batch.plan != nullptr) {
            result["graph_plan"] = py::array_t<uint8_t>(
                {static_cast<py::ssize_t>(sizeof(graphs::StepPlan))},
                reinterpret_cast<uint8_t*>(batch.plan), py::cast(this));
            result["row_plans"] = py::array_t<uint8_t>(
                {static_cast<py::ssize_t>(batch.plan->n_row_plans),
                 static_cast<py::ssize_t>(sizeof(graphs::RowPlan))},
                reinterpret_cast<uint8_t*>(batch.row_plans), py::cast(this));
        }
        result["finished_ids"] = finished_arr;
        // Host tier: the copies this step needs before its forward. Only a
        // non-empty batch carries them (an empty step's copies wait).
        if (batch.host_copies != nullptr) put_host_copies(result, *batch.host_copies);
        // A3.3: preemption victims of THIS schedule call. The vLLM adapter
        // forwards them in SchedulerOutput.preempted_req_ids and arms the
        // resumed-request contract for their next appearance.
        result["preempted_req_ids"] = py::array_t<uint64_t>(
            {static_cast<py::ssize_t>(sched_ptr->num_preempted)},
            sched_ptr->preempted_req_ids.data(), py::cast(this));
        return result;
    }

    py::dict step(py::array_t<uint64_t> out_req_ids,
                  py::array_t<int32_t> out_tokens,
                  py::array_t<bool> out_finished,
                  std::optional<py::array_t<int32_t>> out_req_indices = std::nullopt,
                  std::optional<py::array_t<int32_t>> accepted_counts = std::nullopt,
                  std::optional<py::array_t<int32_t>> new_token_offsets = std::nullopt) {
        auto req_buf = out_req_ids.request();
        auto tok_buf = out_tokens.request();
        auto fin_buf = out_finished.request();
        int32_t* indices_ptr = out_req_indices ? static_cast<int32_t*>(out_req_indices->request().ptr) : nullptr;
        // #7 spec-decode ragged output. Both must be present together; either
        // absent => nullptr => legacy single-token path (default).
        const int32_t* accepted_ptr = accepted_counts
            ? static_cast<const int32_t*>(accepted_counts->request().ptr) : nullptr;
        const int32_t* offsets_ptr = new_token_offsets
            ? static_cast<const int32_t*>(new_token_offsets->request().ptr) : nullptr;

        const int32_t n_prev = static_cast<int32_t>(req_buf.size);
        auto* req_ptr = static_cast<uint64_t*>(req_buf.ptr);
        auto* tok_ptr = static_cast<int32_t*>(tok_buf.ptr);
        auto* fin_ptr = static_cast<bool*>(fin_buf.ptr);

        BatchAssembler::AssembledBatch batch{};
        std::vector<FinishedRequestInfo> finished_info_local;
        const ScheduleResult* sched_ptr = nullptr;

        {
            py::gil_scoped_release release;
            sched_ptr = &step_raw(n_prev, req_ptr, tok_ptr, fin_ptr, indices_ptr, batch,
                                  finished_info_local, accepted_ptr, offsets_ptr);
        }

        // Back-compat: result["finished_ids"] stays a flat uint64 array. Extract
        // the ids from the info snapshots (the FinishedRequestInfo vector also
        // carries timing, exposed separately via drain_finished_info()).
        py::array_t<uint64_t> finished_arr({static_cast<py::ssize_t>(finished_info_local.size())});
        if (!finished_info_local.empty()) {
            auto* dst = finished_arr.mutable_data();
            for (size_t k = 0; k < finished_info_local.size(); ++k) {
                dst[k] = finished_info_local[k].req_id;
            }
        }

        return batch_to_dict_(batch, sched_ptr, finished_arr);
    }

    py::dict step_initial() {
        BatchAssembler::AssembledBatch batch{};
        const ScheduleResult* sched_ptr = nullptr;
        {
            py::gil_scoped_release release;
            sched_ptr = &step_initial_raw(batch);
        }
        py::array_t<uint64_t> empty_finished({static_cast<py::ssize_t>(0)});
        return batch_to_dict_(batch, sched_ptr, empty_finished);
    }

    // --- Overlap / schedule-ahead (#3 P2) split entry points ---
    // step_begin(): schedule + assemble the NEXT batch (and commit the schedule-time
    // num_computed advance in overlap mode) WITHOUT folding any prior output — the
    // driver calls this while the current batch is still on the GPU. Returns the same
    // batch dict shape as step()/step_initial(); finished_ids is always empty (finish
    // is reported by step_end). For decode-only overlap the driver checks num_prefills
    // == 0 and falls back to the synchronous step() otherwise.
    py::dict step_begin() {
        BatchAssembler::AssembledBatch batch{};
        const ScheduleResult* sched_ptr = nullptr;
        {
            py::gil_scoped_release release;
            sched_ptr = &step_begin_raw(batch);
        }
        py::array_t<uint64_t> empty_finished({static_cast<py::ssize_t>(0)});
        return batch_to_dict_(batch, sched_ptr, empty_finished);
    }

    // step_end(): fold the just-returned sampled tokens of the current batch
    // (update_from_output + drain_finished). Returns {"finished_ids": [...]}. No
    // schedule/assemble happens here — that was done by the preceding step_begin().
    py::dict step_end(py::array_t<uint64_t> out_req_ids,
                      py::array_t<int32_t> out_tokens,
                      py::array_t<bool> out_finished,
                      std::optional<py::array_t<int32_t>> out_req_indices = std::nullopt,
                      std::optional<py::array_t<int32_t>> accepted_counts = std::nullopt,
                      std::optional<py::array_t<int32_t>> new_token_offsets = std::nullopt) {
        auto req_buf = out_req_ids.request();
        auto tok_buf = out_tokens.request();
        auto fin_buf = out_finished.request();
        int32_t* indices_ptr = out_req_indices
            ? static_cast<int32_t*>(out_req_indices->request().ptr) : nullptr;
        // #7 spec-decode ragged output (mirrors step()). Default nullptr => legacy.
        const int32_t* accepted_ptr = accepted_counts
            ? static_cast<const int32_t*>(accepted_counts->request().ptr) : nullptr;
        const int32_t* offsets_ptr = new_token_offsets
            ? static_cast<const int32_t*>(new_token_offsets->request().ptr) : nullptr;

        const int32_t n_prev = static_cast<int32_t>(req_buf.size);
        auto* req_ptr = static_cast<uint64_t*>(req_buf.ptr);
        auto* tok_ptr = static_cast<int32_t*>(tok_buf.ptr);
        auto* fin_ptr = static_cast<bool*>(fin_buf.ptr);

        std::vector<FinishedRequestInfo> finished_info_local;
        {
            py::gil_scoped_release release;
            step_end_raw(n_prev, req_ptr, tok_ptr, fin_ptr, indices_ptr,
                         finished_info_local, accepted_ptr, offsets_ptr);
        }

        py::array_t<uint64_t> finished_arr({static_cast<py::ssize_t>(finished_info_local.size())});
        if (!finished_info_local.empty()) {
            auto* dst = finished_arr.mutable_data();
            for (size_t k = 0; k < finished_info_local.size(); ++k) {
                dst[k] = finished_info_local[k].req_id;
            }
        }
        py::dict result;
        result["finished_ids"] = finished_arr;
        return result;
    }

    // Stub out unimplemented policy/defrag hooks; the real
    // num_free_blocks / num_running / num_waiting / drain_finished /
    // set_eviction_policy / enable_lpm_scheduling / lpm_scheduling_enabled
    // accessors live on EngineCore and are inherited (the eviction/LPM no-op
    // shims that used to live here were removed so the bindings reach the real
    // implementations — B3).
    void set_priority_fn(py::function fn) {}
    // Chunked prefill knob — real since the GENERATE no-emit gate landed;
    // delegates to EngineCore::set_max_prefill_tokens (CAP-semantics
    // chunk_fn). Previously a no-op stub.
    // (inherited EngineCore::set_max_prefill_tokens is used directly)
    bool fork_request(uint64_t parent_req_id, uint64_t child_req_id) { return false; }
    float fragmentation_score() const { return 0.0f; }
    py::list plan_defrag() { return py::list(); }
    void apply_defrag() {}

    // Back-compat: list[int] of finished req-ids (unchanged shape).
    py::list drain_finished_py() {
        std::vector<uint64_t> ids;
        {
            py::gil_scoped_release release;
            ids = EngineCore::drain_finished();
        }
        py::list out;
        for (uint64_t id : ids) out.append(id);
        return out;
    }

    // New (B5): list[dict] with per-request timing + token counts. Keys match
    // the worker.py consumer contract exactly:
    //   {req_id, arrival_ns, first_token_ns, finished_ns,
    //    num_prompt_tokens, num_output_tokens}
    // first_token_ns == 0 means no first token (EMBED / aborted pre-decode).
    py::list drain_finished_info_py() {
        std::vector<FinishedRequestInfo> info;
        {
            py::gil_scoped_release release;
            info = EngineCore::drain_finished_info();
        }
        py::list out;
        for (const auto& f : info) {
            py::dict d;
            d["req_id"] = f.req_id;
            d["arrival_ns"] = f.arrival_ns;
            d["first_token_ns"] = f.first_token_ns;
            d["finished_ns"] = f.finished_ns;
            d["num_prompt_tokens"] = f.num_prompt;
            d["num_output_tokens"] = f.num_gen;
            d["pool_limit"] = f.pool_limit;
            out.append(std::move(d));
        }
        return out;
    }
};

namespace {

// TP serving marshalling. publish() reads the serve bridge's own batch dict
// (csrc/server/forward_bridge.cpp fill_batch_dict) through the buffer
// protocol, one copy per array; follow() rebuilds a dict with the same keys,
// dtypes and shapes, so the forward takes the same path on every rank.
template <typename T>
std::vector<T> tp_copy_array(const py::dict& batch, const char* key,
                             int32_t* cols = nullptr) {
    auto a = batch[key].cast<py::array_t<T, py::array::c_style | py::array::forcecast>>();
    if (cols != nullptr) {
        if (a.ndim() != 2) {
            throw std::runtime_error(std::string("tnd_tp_batch publish: '") + key +
                                     "' must be 2-D");
        }
        *cols = static_cast<int32_t>(a.shape(1));
    }
    return std::vector<T>(a.data(), a.data() + a.size());
}

bool tp_has(const py::dict& batch, const char* key) {
    return batch.contains(key) && !batch[key].is_none();
}

void tp_frame_from_batch(const py::dict& b, TpBatchFrame& f) {
    f.num_reqs = b["num_reqs"].cast<int32_t>();
    f.num_tokens = b["num_tokens"].cast<int32_t>();
    f.num_decodes = b["num_decodes"].cast<int32_t>();
    f.num_prefills = b["num_prefills"].cast<int32_t>();
    f.max_seq_len = b["max_seq_len"].cast<int32_t>();
    f.block_table = tp_copy_array<int32_t>(b, "block_table", &f.block_table_cols);
    f.slot_mapping = tp_copy_array<int32_t>(b, "slot_mapping");
    f.seq_lens = tp_copy_array<int32_t>(b, "seq_lens");
    f.query_start_loc = tp_copy_array<int32_t>(b, "query_start_loc");
    f.token_ids = tp_copy_array<int32_t>(b, "token_ids");
    f.positions = tp_copy_array<int32_t>(b, "positions");
    f.sample_indices = tp_copy_array<int32_t>(b, "sample_indices");
    f.req_ids = tp_copy_array<uint64_t>(b, "req_ids");
    f.req_indices = tp_copy_array<int32_t>(b, "req_indices");
    // Request slots: a dict without the key sends an empty vector, and the
    // follower then omits the key too.
    if (tp_has(b, "req_slots"))
        f.req_slot = tp_copy_array<int32_t>(b, "req_slots");
    f.has_seeds = tp_has(b, "seeds");
    if (f.has_seeds) f.seeds = tp_copy_array<int64_t>(b, "seeds");
    // Per-row sampling settings (forward_bridge.cpp fill_batch_dict). The
    // serve bridge publishes all six keys together or none of them.
    f.has_row_sampling = tp_has(b, "temperature");
    if (f.has_row_sampling) {
        f.temperature = tp_copy_array<float>(b, "temperature");
        f.top_p = tp_copy_array<float>(b, "top_p");
        f.top_k = tp_copy_array<int32_t>(b, "top_k");
        f.min_p = tp_copy_array<float>(b, "min_p");
        f.ignore_eos = tp_copy_array<uint8_t>(b, "ignore_eos");
        f.sampling_uniform = b["sampling_uniform"].cast<int32_t>() != 0;
    }
    f.has_bitmask = tp_has(b, "logit_bitmasks");
    if (f.has_bitmask) {
        auto m = b["logit_bitmasks"].cast<py::array>();
        if (m.ndim() != 2) {
            throw std::runtime_error("tnd_tp_batch publish: 'logit_bitmasks' must be 2-D");
        }
        f.bitmask_words = static_cast<int32_t>(m.shape(1));
    }
}

template <typename T>
py::array_t<T> tp_array(const std::vector<T>& v) {
    py::array_t<T> a(static_cast<py::ssize_t>(v.size()));
    if (!v.empty()) std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(T));
    return a;
}

py::dict tp_batch_from_frame(const TpBatchFrame& f) {
    const size_t want = static_cast<size_t>(f.num_reqs) *
                        static_cast<size_t>(f.block_table_cols);
    if (f.block_table.size() != want) {
        throw std::runtime_error(
            "tnd_tp_batch follow: block_table has " +
            std::to_string(f.block_table.size()) + " entries, expected " +
            std::to_string(f.num_reqs) + " x " + std::to_string(f.block_table_cols));
    }
    py::dict d;
    d["num_reqs"] = f.num_reqs;
    d["num_tokens"] = f.num_tokens;
    d["num_decodes"] = f.num_decodes;
    d["num_prefills"] = f.num_prefills;
    d["max_seq_len"] = f.max_seq_len;
    d["ep_lockstep"] = py::none();  // follower mode never runs under the EP convoy
    py::array_t<int32_t> bt({static_cast<py::ssize_t>(f.num_reqs),
                             static_cast<py::ssize_t>(f.block_table_cols)});
    if (want > 0) std::memcpy(bt.mutable_data(), f.block_table.data(), want * sizeof(int32_t));
    d["block_table"] = bt;
    d["slot_mapping"] = tp_array(f.slot_mapping);
    d["seq_lens"] = tp_array(f.seq_lens);
    d["query_start_loc"] = tp_array(f.query_start_loc);
    d["token_ids"] = tp_array(f.token_ids);
    d["positions"] = tp_array(f.positions);
    d["sample_indices"] = tp_array(f.sample_indices);
    d["req_ids"] = tp_array(f.req_ids);
    d["req_indices"] = tp_array(f.req_indices);
    if (!f.req_slot.empty()) d["req_slots"] = tp_array(f.req_slot);
    if (f.has_bitmask) {
        // All tokens allowed. The serve path attaches no grammar
        // (csrc/server/serve_loop.cpp admit_one), so BatchAssembler fills
        // rank 0's rows with all ones too.
        py::array_t<uint32_t> m({static_cast<py::ssize_t>(f.num_reqs),
                                 static_cast<py::ssize_t>(f.bitmask_words)});
        std::memset(m.mutable_data(), 0xFF, static_cast<size_t>(m.size()) * sizeof(uint32_t));
        d["logit_bitmasks"] = m;
    }
    if (f.has_seeds) d["seeds"] = tp_array(f.seeds);
    if (f.has_row_sampling) {
        d["temperature"] = tp_array(f.temperature);
        d["top_p"] = tp_array(f.top_p);
        d["top_k"] = tp_array(f.top_k);
        d["min_p"] = tp_array(f.min_p);
        d["ignore_eos"] = tp_array(f.ignore_eos);
        d["sampling_uniform"] = f.sampling_uniform ? 1 : 0;
    }
    return d;
}

}  // namespace


namespace {

graphs::Kind parse_kind(const std::string& k) {
    if (k == "decode") return graphs::Kind::Decode;
    if (k == "chunk") return graphs::Kind::Chunk;
    if (k == "prompt") return graphs::Kind::Prompt;
    if (k == "verify") return graphs::Kind::Verify;
    throw std::invalid_argument("GraphPlanner: kind must be decode, chunk, prompt or verify, got " + k);
}

py::tuple work_tuple(const graphs::GraphPlanner::Work& w) {
    static const char* names[] = {"need_room", "capture", "drop_then_capture", "refused"};
    py::list drops;
    for (auto& d : w.drops) drops.append(py::make_tuple(d.first, d.second));
    // [9:12] why a load-time refusal leaves the want open (GraphPlanner::kWhy*), and
    // the worth rule's two shares (set_kv_bytes)
    return py::make_tuple(names[w.type], w.id, w.fam, w.slot, w.rows, w.need_bytes, w.warm,
                          w.after_version, drops, w.why, w.save_frac, w.byte_frac);
}

py::tuple entry_tuple(const graphs::PlanEntry& e) {
    py::list rec;
    for (int i = 0; i < e.npieces; ++i) rec.append(e.rec[i]);
    return py::make_tuple(e.route, rec, e.rec_up == graphs::kNone ? -1 : int(e.rec_up),
                          e.alt, e.cover_ms);
}

}  // namespace

// The CUDA-graph planner (csrc/core/graph_planner.h). Python registers families
// and recordings at load, then only calls begin/end around each timed step part
// and, when a batch's plan says work waits, the capture protocol.
void bind_graph_planner(py::module_& m) {
    using GP = graphs::GraphPlanner;
    using GilRelease = py::call_guard<py::gil_scoped_release>;
    py::class_<GP>(m, "GraphPlanner")
        .def(py::init<>())
        .def("add_family",
             [](GP& p, const std::string& kind, int32_t ctx_limit, int32_t quantum,
                int32_t max_rows, bool split_ok, bool pad_ok, bool adapt, int32_t min_start,
                int32_t start_align) {
                 graphs::FamilySpec s;
                 s.kind = parse_kind(kind);
                 s.ctx_limit = ctx_limit;
                 s.quantum = quantum;
                 s.max_rows = max_rows;
                 s.split_ok = split_ok;
                 s.pad_ok = pad_ok;
                 s.adapt = adapt;
                 s.min_start = min_start;
                 s.start_align = start_align;
                 return p.add_family(s);
             },
             py::arg("kind"), py::arg("ctx_limit"), py::arg("quantum"), py::arg("max_rows"),
             py::kw_only(), py::arg("split_ok") = true, py::arg("pad_ok") = true,
             py::arg("adapt") = true, py::arg("min_start") = 0, py::arg("start_align") = 1)
        .def("add_recording", &GP::add_recording, py::arg("fam"), py::arg("rows"),
             py::arg("capture_ms") = 0.0, py::arg("warm_ms") = 0.0, py::arg("nbytes") = 0)
        .def("seed", &GP::seed, py::arg("fam"), py::arg("slots"), py::arg("real_rows"),
             py::arg("ms"))
        .def("use_cuda_events",
             [](GP& p) {
                 auto ev = graphs::cuda_driver_events();
                 if (!ev) return false;
                 p.set_event_source(std::move(ev));
                 return true;
             },
             "Time steps with CUDA events of the context current on this thread; False "
             "when libcuda is not loaded (the planner then plans from the load seeds only).")
        .def("set_adapt", &GP::set_adapt)
        .def("set_overlap", &GP::set_overlap)
        .def("hold_events", &GP::hold_events, py::arg("on"), GilRelease{},
             "True before a capture, False after: the planner thread makes no CUDA call "
             "in between (a query from another thread invalidates a global-mode capture).")
        .def("start", &GP::start, py::arg("threaded") = true, GilRelease{})
        .def("stop", &GP::stop, GilRelease{})
        .def("tick", &GP::tick, GilRelease{})
        .def("begin", &GP::begin, py::arg("ring"), py::arg("stream") = 0)
        .def("end", &GP::end, py::arg("ring"), py::arg("stream") = 0, py::arg("clean") = true,
             py::arg("route") = -1)
        .def("discard", &GP::discard)
        .def("take_work",
             [](GP& p) {
                 py::list out;
                 for (auto& w : p.take_work()) out.append(work_tuple(w));
                 return out;
             })
        .def("room", [](GP& p, uint32_t id, int64_t room) { return work_tuple(p.room(id, room)); },
             py::arg("req"), py::arg("room_bytes"))
        .def("recording_ready", &GP::recording_ready, py::arg("req"), py::arg("ok"),
             py::arg("capture_ms"), py::arg("warm_ms"), py::arg("nbytes"), py::arg("pad_ms"),
             py::arg("real_ms"))
        .def("recording_dropped", &GP::recording_dropped, py::arg("fam"), py::arg("slot"))
        // load-time captures
        .def("want", &GP::want, py::arg("fam"), py::arg("rows"), py::arg("need_bytes") = 0)
        .def("load_next",
             [](GP& p, int fam, int64_t room) {
                 py::list out;
                 for (auto& w : p.load_next(fam, room)) out.append(work_tuple(w));
                 return out;
             },
             py::arg("fam"), py::arg("room_bytes"))
        .def("set_kv_bytes", &GP::set_kv_bytes, py::arg("kv_bytes"),
             "The worth rule: >= 0 the bytes the KV pool "
             "holds if no more graphs record; load_next then records a size only when the "
             "share of prefill time it saves beats the share of that pool its bytes take. "
             "-1: every want that fits.")
        .def("defer",
             [](GP& p, int fam) {
                 py::list out;
                 for (auto& w : p.defer(fam)) out.append(work_tuple(w));
                 return out;
             },
             py::arg("fam"))
        .def("plan", [](const GP& p, int fam, int32_t rows) { return entry_tuple(p.plan(fam, rows)); },
             py::arg("fam"), py::arg("rows"))
        .def("family_for",
             [](const GP& p, const std::string& kind, int32_t ctx) {
                 const uint8_t f = p.family_for(parse_kind(kind), ctx);
                 return f == graphs::kNone ? -1 : int(f);
             })
        .def("slot_rows", &GP::slot_rows)
        .def("costs",
             [](const GP& p, int fam) {
                 const auto c = p.costs(fam);
                 py::dict d;
                 py::dict D;
                 for (auto& kv : c.D) D[py::int_(kv.first)] = kv.second;
                 d["D"] = D;
                 d["F"] = c.F; d["p"] = c.p; d["rho"] = c.rho;
                 d["E0"] = c.E0; d["Fe"] = c.Fe; d["a"] = c.a;
                 d["n_graph"] = c.n_graph; d["n_floor"] = c.n_floor; d["n_line"] = c.n_line;
                 d["cap_ms"] = c.cap_ms;
                 return d;
             })
        .def("report",
             [](const GP& p) {
                 const auto r = p.report();
                 py::dict d;
                 d["samples"] = r.samples; d["clean"] = r.clean; d["stale"] = r.stale;
                 d["rebuilds"] = r.rebuilds; d["publishes"] = r.publishes;
                 d["ring_full"] = r.ring_full; d["explores"] = r.explores;
                 d["requests"] = r.requests; d["captures"] = r.captures; d["drops"] = r.drops;
                 d["refused"] = r.refused; d["outliers"] = r.outliers;
                 d["rebuild_us"] = r.rebuilds ? r.rebuild_us / r.rebuilds : 0.0;
                 d["capture_ms"] = r.capture_ms; d["warm_ms"] = r.warm_ms;
                 py::list routes;
                 for (auto& s : r.routes)
                     routes.append(py::make_tuple(s.fam, s.route, s.clean, s.n, s.pred, s.meas,
                                                  s.abs_err));
                 d["routes"] = routes;
                 py::list dearer;
                 for (auto& x : r.dearer)
                     dearer.append(py::make_tuple(x.fam, x.route, x.alt, x.fired, x.priced, x.n,
                                                  x.ms, x.pred, x.alt_ms, x.margin, x.version));
                 d["dearer"] = dearer;
                 return d;
             })
        .def_property_readonly("version", &GP::version)
        .def_property_readonly("n_families", &GP::n_families)
        // The pointer, for the other pybind modules (EngineCore here, the C++
        // server's Server): a capsule, so the modules need not share a type registry.
        .def("handle", [](GP& p) { return py::capsule(&p, "tnd.GraphPlanner"); })
        // One driver lookup without an engine (tests): -> (StepPlan bytes, RowPlan bytes)
        .def("plan_step",
             [](GP& p, int32_t num_decodes, py::array_t<int32_t, py::array::c_style> qsl,
                py::array_t<int32_t, py::array::c_style> positions, int32_t max_seq_len,
                int32_t num_draft_rows) {
                 const int32_t nr = static_cast<int32_t>(qsl.size()) - 1;
                 graphs::StepPlan sp;
                 std::vector<graphs::RowPlan> rows(std::max(1, nr));
                 p.plan_step(num_decodes, nr, max_seq_len, qsl.data(), positions.data(), sp,
                             rows.data(), static_cast<int32_t>(rows.size()), num_draft_rows);
                 return py::make_tuple(
                     py::bytes(reinterpret_cast<const char*>(&sp), sizeof sp),
                     py::bytes(reinterpret_cast<const char*>(rows.data()),
                               sizeof(graphs::RowPlan) * sp.n_row_plans));
             },
             py::arg("num_decodes"), py::arg("query_start_loc"), py::arg("positions"),
             py::arg("max_seq_len"), py::arg("num_draft_rows") = 0);
}

graphs::GraphPlanner* graph_planner_from(py::object handle) {
    if (handle.is_none()) return nullptr;
    auto* p = static_cast<graphs::GraphPlanner*>(PyCapsule_GetPointer(handle.ptr(), "tnd.GraphPlanner"));
    if (p == nullptr) throw py::error_already_set();
    return p;
}

} // namespace tnd

PYBIND11_MODULE(_paged_core, m) {
    m.doc() = "TensorNativeDriver Paged Attention C++ Core";
    // Tail planes per request (BlockManager::set_plane_tail_blocks) when
    // TND_PLANE_TAIL_BLOCKS is unset: the host tier sizes its plane slots from
    // it (tnd.kv_host_tier.plane_tail_blocks), so the value has one source.
    m.attr("DEFAULT_PLANE_TAIL_BLOCKS") = tnd::BlockManager::kDefaultPlaneTailBlocks;

    using GilRelease = py::call_guard<py::gil_scoped_release>;

    py::class_<tnd::GrammarState, std::shared_ptr<tnd::GrammarState>>(m, "GrammarState")
        .def_static("from_serialized", &tnd::GrammarState::from_serialized,
                    py::arg("compiled_grammar_json"), py::arg("tokenizer_info_json"))
        .def("is_completed", &tnd::GrammarState::is_completed)
        .def("is_terminated", &tnd::GrammarState::is_terminated);

    py::class_<tnd::EngineCorePy>(m, "EngineCore")
        .def(py::init<int32_t, int32_t, int32_t, int32_t, int32_t, bool, int32_t, int32_t>(),
             py::arg("num_blocks"), py::arg("block_size"),
             py::arg("max_num_seqs"), py::arg("max_num_tokens"),
             py::arg("max_blocks_per_seq"), py::arg("enable_caching") = true,
             py::arg("sliding_window") = 0, py::arg("vocab_size") = 0)
        .def("add_request", &tnd::EngineCorePy::add_request,
             py::arg("req_id"), py::arg("token_ids"), py::arg("max_output"),
             py::arg("task") = "generate", py::arg("grammar") = py::none(),
             py::arg("num_spec_tokens") = 0,
             py::arg("extra_key_lo") = 0, py::arg("extra_key_hi") = 0,
             // the min_tokens floor of a request that honours EOS
             // (SchedulerCore held_by_eos_floor); 0 = none, as before
             py::arg("eos_floor") = 0)
        .def("load_tokenizer", &tnd::EngineCorePy::load_tokenizer_py)
        .def("add_request_string", &tnd::EngineCorePy::add_request_string_py,
             py::arg("req_id"), py::arg("prompt"), py::arg("max_output"),
             py::arg("task") = "generate", py::arg("grammar") = py::none(),
             py::arg("num_spec_tokens") = 0)
        .def("step", &tnd::EngineCorePy::step,
             py::arg("out_req_ids"), py::arg("out_tokens"),
             py::arg("out_finished"), py::arg("out_req_indices") = py::none(),
             py::arg("accepted_counts") = py::none(),
             py::arg("new_token_offsets") = py::none())
        .def("step_initial", &tnd::EngineCorePy::step_initial)
        // Overlap / schedule-ahead (#3 P2) split entry points + mode toggle.
        .def("set_overlap_mode", &tnd::EngineCore::set_overlap_mode, GilRelease{})
        // Overlap mode with drafting requests, the trash block of the async
        // verify rows, and T4's test hook (plan-2026-11-15 §7 A3).
        .def("set_spec_overlap_ok", &tnd::EngineCore::set_spec_overlap_ok,
             py::arg("ok"), GilRelease{})
        .def("set_trash_block", &tnd::EngineCore::set_trash_block,
             py::arg("block_id"), GilRelease{})
        .def("set_pad_decode_rows", &tnd::EngineCore::set_pad_decode_rows,
             py::arg("on"), GilRelease{})
        .def("set_short_reservation_for_test",
             &tnd::EngineCore::set_short_reservation_for_test, py::arg("on"),
             GilRelease{})
        // Attach a GraphPlanner (its .handle(); None detaches). Every batch dict
        // then carries "graph_plan" and "row_plans".
        .def("set_graph_planner",
             [](tnd::EngineCorePy& e, py::object handle) {
                 e.set_graph_planner(tnd::graph_planner_from(handle));
             },
             py::arg("handle"))
        // Hand every admitted request a slot below max_num_seqs
        // (batch["req_slots"]), for a model that keeps state per request.
        .def("set_request_slots", &tnd::EngineCore::set_request_slots,
             py::arg("enable"), GilRelease{})
        // Every batch carries batch["slot_owner"] (int32[max_num_seqs]): the
        // key KV block of each request slot, -1 for none.
        .def("set_slot_owner_table", &tnd::EngineCore::set_slot_owner_table,
             py::arg("enable"), GilRelease{})
        // Window ring (EngineCore::set_window_ring): a ring of R KV blocks per
        // request for the window layers; every batch then carries
        // window_block_table / window_seq_lens / window_slot_mapping. Returns R.
        .def("set_window_ring", &tnd::EngineCore::set_window_ring,
             py::arg("window_tokens"), py::arg("max_step_tokens") = 1,
             py::arg("window_layers") = 0, GilRelease{})
        .def("window_ring_enabled", &tnd::EngineCore::window_ring_enabled, GilRelease{})
        .def("num_finishing", &tnd::EngineCore::num_finishing, GilRelease{})
        .def("debug_validate_block_refs", &tnd::EngineCore::debug_validate_block_refs, GilRelease{})
        .def("stale_frames_dropped", &tnd::EngineCore::stale_frames_dropped, GilRelease{})
        // L1-A phase-decoupled scheduling (decode steps stay graphed; prefill is
        // routed to its own PREFILL_ONLY steps). Mirrors the set_overlap_mode binding.
        .def("set_phase_decouple", &tnd::EngineCore::set_phase_decouple,
             py::arg("enable"), py::arg("stride"), GilRelease{})
        // Cold-burst decode hold.
        .def("set_decode_gap_bound_ms", &tnd::EngineCore::set_decode_gap_bound_ms,
             py::arg("ms"), GilRelease{})
        .def("decode_gap_bound_ms", &tnd::EngineCore::decode_gap_bound_ms, GilRelease{})
        .def("decode_held_steps", &tnd::EngineCore::decode_held_steps, GilRelease{})
        .def("step_begin", &tnd::EngineCorePy::step_begin)
        .def("step_end", &tnd::EngineCorePy::step_end,
             py::arg("out_req_ids"), py::arg("out_tokens"), py::arg("out_finished"),
             py::arg("out_req_indices") = std::nullopt,
             py::arg("accepted_counts") = std::nullopt,
             py::arg("new_token_offsets") = std::nullopt)
        .def("abort_request", &tnd::EngineCorePy::abort_request, GilRelease{})
        .def("fork_request", &tnd::EngineCorePy::fork_request, GilRelease{})
        // B3: bind the real inherited EngineCore impls (the no-op EngineCorePy
        // shims that shadowed these were removed). enable_lpm_scheduling now
        // actually reaches SchedulerCore's working cache-aware reorder.
        .def("set_eviction_policy", &tnd::EngineCore::set_eviction_policy, GilRelease{})
        .def("eviction_policy", &tnd::EngineCore::eviction_policy, GilRelease{})
        .def("set_eviction_half_life", &tnd::EngineCore::set_eviction_half_life, GilRelease{})
        .def("eviction_half_life", &tnd::EngineCore::eviction_half_life, GilRelease{})
        .def("set_eviction_depth", &tnd::EngineCore::set_eviction_depth, GilRelease{})
        .def("eviction_depth", &tnd::EngineCore::eviction_depth, GilRelease{})
        .def("set_eviction_plane_trim", &tnd::EngineCore::set_eviction_plane_trim, GilRelease{})
        .def("eviction_plane_trim", &tnd::EngineCore::eviction_plane_trim, GilRelease{})
        .def("set_eviction_plane_protect", &tnd::EngineCore::set_eviction_plane_protect, GilRelease{})
        .def("eviction_plane_protect", &tnd::EngineCore::eviction_plane_protect, GilRelease{})
        .def("dead_weight_blocks", &tnd::EngineCore::dead_weight_blocks, GilRelease{})
        .def("set_chain_tree_stats", &tnd::EngineCore::set_chain_tree_stats, GilRelease{})
        .def("set_plane_classes", &tnd::EngineCore::set_plane_classes, GilRelease{})
        .def("plane_classes", &tnd::EngineCore::plane_classes, GilRelease{})
        .def("set_plane_tail_blocks", &tnd::EngineCore::set_plane_tail_blocks, py::arg("n"),
             GilRelease{})
        .def("plane_tail_blocks", &tnd::EngineCore::plane_tail_blocks, GilRelease{})
        // Window planes (BlockManager::enable_window_planes), for CPU replays of
        // DeepSeek-V4's prefix-hit rule (benchmarks/bench_kv_eviction_replay.py).
        .def("set_window_planes", &tnd::EngineCore::set_window_planes,
             py::arg("num_planes"), py::arg("window_tokens"), GilRelease{})
        // State checkpoint planes of a hybrid model: the model copies its
        // linear-attention state into the plane checkpoint_block returns and out of
        // the plane restore_checkpoint returns (-1: no plane), then release_checkpoint.
        .def("set_state_checkpoints", &tnd::EngineCore::set_state_checkpoints,
             py::arg("num_planes"), GilRelease{})
        .def("planes_enabled", &tnd::EngineCore::planes_enabled, GilRelease{})
        .def("state_checkpoints_enabled", &tnd::EngineCore::state_checkpoints_enabled,
             GilRelease{})
        .def("checkpoint_block", &tnd::EngineCore::checkpoint_block,
             py::arg("req_idx"), py::arg("num_tokens"), py::arg("turn_end") = false,
             GilRelease{})
        .def("restore_checkpoint", &tnd::EngineCore::restore_checkpoint,
             py::arg("req_idx"), py::arg("num_tokens"), GilRelease{})
        .def("release_checkpoint", &tnd::EngineCore::release_checkpoint,
             py::arg("req_idx"), py::arg("num_tokens"), GilRelease{})
        .def("window_plane_stats",
             [](tnd::EngineCorePy& e) {
                 const auto s = e.window_plane_stats();
                 py::dict d;
                 d["free"] = s.free;
                 d["cached"] = s.cached;
                 d["held"] = s.held;
                 d["evicted"] = s.evicted;
                 d["coverage_misses"] = s.coverage_misses;
                 d["starved"] = s.starved;
                 d["protected_leaf"] = s.protected_leaf;
                 d["dead_trimmed"] = s.dead_trimmed;
                 d["trim_cuts"] = s.trim_cuts;
                 d["trim_cut_blocks"] = s.trim_cut_blocks;
                 d["ends_taken"] = s.ends_taken;
                 d["cached_end"] = s.cached_end;
                 d["tails_marked"] = s.tails_marked;
                 return d;
             })
        // Host tier of the prefix cache (BlockManager::enable_host_tier).
        .def("enable_host_tier", &tnd::EngineCore::enable_host_tier,
             py::arg("num_host_slots"), py::arg("max_spill_per_step"),
             py::arg("num_host_planes") = -1, py::arg("max_plane_spill_per_step") = -1,
             GilRelease{})
        .def("arm_host_tier_on_demand", &tnd::EngineCore::arm_host_tier_on_demand,
             py::arg("num_host_slots"), py::arg("max_spill_per_step"),
             py::arg("num_host_planes") = -1, py::arg("max_plane_spill_per_step") = -1,
             GilRelease{})
        .def("host_tier_arm_pending", &tnd::EngineCore::host_tier_arm_pending, GilRelease{})
        .def("take_host_tier_armed",
             [](tnd::EngineCorePy& e) -> py::object {
                 tnd::KvDemand::Stats s;
                 if (!e.take_host_tier_armed(&s)) return py::none();
                 py::dict d;
                 d["conversations"] = s.conversations;
                 d["tokens"] = s.tokens;
                 d["horizon_steps"] = s.horizon_steps;
                 d["pool_tokens"] = e.kv_pool_tokens();
                 return d;
             })
        .def("set_host_spill_gate", &tnd::EngineCore::set_host_spill_gate, py::arg("on"),
             GilRelease{})
        .def("set_host_spill_cost", &tnd::EngineCore::set_host_spill_cost,
             py::arg("us_per_block"), GilRelease{})
        .def("set_host_copy_cost", &tnd::EngineCore::set_host_copy_cost,
             py::arg("us_per_block"), GilRelease{})
        .def("set_host_recompute_floor", &tnd::EngineCore::set_host_recompute_floor,
             py::arg("us_per_block"), GilRelease{})
        .def("host_spill_gate_stats",
             [](tnd::EngineCorePy& e) {
                 const auto g = e.host_spill_gate_stats();
                 py::dict d;
                 d["on"] = g.on;
                 d["open"] = g.open;
                 d["measured"] = g.measured;
                 d["p"] = g.p;
                 d["p_star"] = g.p_star;
                 d["window"] = g.window;
                 d["returned"] = g.returned;
                 d["outcomes"] = g.outcomes;
                 d["evicted_returned"] = g.evicted_returned;
                 d["evicted_expired"] = g.evicted_expired;
                 d["recompute_us"] = g.recompute_us;
                 d["copy_us"] = g.copy_us;
                 d["spill_host_us"] = g.spill_host_us;
                 d["recompute_from"] = g.recompute_from;
                 d["copy_from"] = g.copy_from;
                 d["flips"] = g.flips;
                 return d;
             })
        .def("set_host_restore_cost", &tnd::EngineCore::set_host_restore_cost,
             py::arg("us_per_block"), GilRelease{})
        .def("host_restore_cost", &tnd::EngineCore::host_restore_cost, GilRelease{})
        .def("host_tier_enabled", &tnd::EngineCore::host_tier_enabled, GilRelease{})
        .def("host_tier_stats",
             [](tnd::EngineCorePy& e) {
                 const auto s = e.host_tier_stats();
                 py::dict d;
                 d["num_slots"] = s.num_slots;
                 d["slots_used"] = s.slots_used;
                 d["num_plane_slots"] = s.num_plane_slots;
                 d["plane_slots_used"] = s.plane_slots_used;
                 d["spilled"] = s.spilled;
                 d["spill_present"] = s.spill_present;
                 d["dropped_no_slot"] = s.dropped_no_slot;
                 d["dropped_bound"] = s.dropped_bound;
                 d["dropped"] = s.dropped_no_slot + s.dropped_bound;
                 d["dropped_gate"] = s.dropped_gate;
                 d["plane_dropped_gate"] = s.plane_dropped_gate;
                 d["rotate_gated"] = s.rotate_gated;
                 d["host_hits"] = s.host_hits;
                 d["restored"] = s.restored;
                 d["refused_no_gpu"] = s.refused_no_gpu;
                 d["host_evictions"] = s.host_evictions;
                 d["restores_cancelled"] = s.restores_cancelled;
                 d["plane_spilled"] = s.plane_spilled;
                 d["plane_live_kept"] = s.plane_live_kept;
                 d["plane_spill_present"] = s.plane_spill_present;
                 d["plane_unsaved_skipped"] = s.plane_unsaved_skipped;
                 d["plane_dropped"] = s.plane_dropped;
                 d["plane_dropped_bound"] = s.plane_dropped_bound;
                 d["plane_restored"] = s.plane_restored;
                 d["plane_restore_failed"] = s.plane_restore_failed;
                 d["plane_host_evictions"] = s.plane_host_evictions;
                 d["plane_host_evictions_reuse_first"] = s.plane_host_evictions_reuse_first;
                 d["plane_interior_copied"] = s.plane_interior_copied;
                 d["plane_interior_skipped"] = s.plane_interior_skipped;
                 d["plane_slots_retired"] = s.plane_slots_retired;
                 d["max_spills_step"] = s.max_spills_step;
                 d["max_restores_step"] = s.max_restores_step;
                 d["max_plane_spills_step"] = s.max_plane_spills_step;
                 d["max_plane_restores_step"] = s.max_plane_restores_step;
                 d["restore_ahead_jobs"] = s.restore_ahead_jobs;
                 d["restore_ahead_blocks"] = s.restore_ahead_blocks;
                 d["restore_ahead_planes"] = s.restore_ahead_planes;
                 d["restore_ahead_completed"] = s.restore_ahead_completed;
                 d["restore_ahead_aborted"] = s.restore_ahead_aborted;
                 d["restore_ahead_cap_waits"] = s.restore_ahead_cap_waits;
                 return d;
             })
        .def("set_host_restore_ahead", &tnd::EngineCore::set_host_restore_ahead,
             py::arg("on"), GilRelease{})
        .def("host_restore_ahead", &tnd::EngineCore::host_restore_ahead, GilRelease{})
        .def("set_host_restore_caps", &tnd::EngineCore::set_host_restore_caps,
             py::arg("max_restoring_reqs"), py::arg("max_restoring_blocks"), GilRelease{})
        .def("max_restoring_reqs", &tnd::EngineCore::max_restoring_reqs, GilRelease{})
        .def("max_restoring_blocks", &tnd::EngineCore::max_restoring_blocks, GilRelease{})
        .def("complete_restores", &tnd::EngineCore::complete_restores,
             py::arg("req_ids"), GilRelease{})
        .def("take_pending_restores",
             [](tnd::EngineCorePy& e) {
                 auto jobs = e.take_pending_restores();
                 py::list out;
                 for (const auto& j : jobs)
                     out.append(tnd::pending_restore_job_to_dict(j));
                 return out;
             })
        .def("num_restoring", &tnd::EngineCore::num_restoring, GilRelease{})
        .def("num_restoring_inflight", &tnd::EngineCore::num_restoring_inflight, GilRelease{})
        .def("num_restored_ready", &tnd::EngineCore::num_restored_ready, GilRelease{})
        .def("restoring_blocks", &tnd::EngineCore::restoring_blocks, GilRelease{})
        .def("fragmentation_score", &tnd::EngineCorePy::fragmentation_score, GilRelease{})
        .def("apply_defrag", &tnd::EngineCorePy::apply_defrag, GilRelease{})
        .def("enable_lpm_scheduling", &tnd::EngineCore::enable_lpm_scheduling, GilRelease{})
        .def("lpm_scheduling_enabled", &tnd::EngineCore::lpm_scheduling_enabled, GilRelease{})
        .def("set_score_gate", &tnd::EngineCore::set_score_gate, py::arg("on"),
             py::arg("max_wait_steps"), py::arg("protect_half_lives") = 1.0, GilRelease{})
        .def("score_gate_holds", &tnd::EngineCore::score_gate_holds, GilRelease{})
        .def("set_fit_cap", &tnd::EngineCore::set_fit_cap, py::arg("on"), GilRelease{})
        .def("fit_cap", &tnd::EngineCore::fit_cap, GilRelease{})
        .def("running_need_blocks", &tnd::EngineCore::running_need_blocks, GilRelease{})
        .def("fit_cap_refusals", &tnd::EngineCore::fit_cap_refusals, GilRelease{})
        .def("kv_demand_stats",
             [](tnd::EngineCorePy& e) {
                 const auto s = e.kv_demand_stats();
                 py::dict d;
                 d["conversations"] = s.conversations;
                 d["tokens"] = s.tokens;
                 d["horizon_steps"] = s.horizon_steps;
                 d["tracked"] = s.tracked;
                 d["pool_tokens"] = e.kv_pool_tokens();
                 return d;
             })
        .def("take_kv_demand_warning",
             [](tnd::EngineCorePy& e) -> py::object {
                 tnd::KvDemand::Stats s;
                 if (!e.take_kv_demand_warning(&s)) return py::none();
                 py::dict d;
                 d["conversations"] = s.conversations;
                 d["tokens"] = s.tokens;
                 d["horizon_steps"] = s.horizon_steps;
                 return d;
             })
        .def("set_fit_observed_output", &tnd::EngineCore::set_fit_observed_output, py::arg("on"), GilRelease{})
        .def("fit_output_estimate", &tnd::EngineCore::fit_output_estimate, GilRelease{})
        .def("set_fit_cap_linger_steps", &tnd::EngineCore::set_fit_cap_linger_steps, py::arg("steps"), GilRelease{})
        .def("fit_cap_linger_steps", &tnd::EngineCore::fit_cap_linger_steps, GilRelease{})
        .def("held_blocks_total", &tnd::EngineCore::held_blocks_total, GilRelease{})
        .def("set_lpm_age_steps", &tnd::EngineCore::set_lpm_age_steps, py::arg("steps"), GilRelease{})
        .def("lpm_age_steps", &tnd::EngineCore::lpm_age_steps, GilRelease{})
        .def("set_lpm_hold", &tnd::EngineCore::set_lpm_hold, py::arg("on"), GilRelease{})
        .def("lpm_hold", &tnd::EngineCore::lpm_hold, GilRelease{})
        .def("set_kv_stay_set", &tnd::EngineCore::set_kv_stay_set, py::arg("on"), GilRelease{})
        .def("kv_stay_set", &tnd::EngineCore::kv_stay_set, GilRelease{})
        .def("set_kv_stay_rounds", &tnd::EngineCore::set_kv_stay_rounds, py::arg("k"), GilRelease{})
        .def("set_kv_stay_wait_factor", &tnd::EngineCore::set_kv_stay_wait_factor, py::arg("c"), GilRelease{})
        .def("stay_set_stats",
             [](tnd::EngineCorePy& e) {
                 const auto s = e.stay_set_stats();
                 py::dict d;
                 d["members"] = s.members;
                 d["pinned"] = s.pinned;
                 d["pinned_blocks"] = s.pinned_blocks;
                 d["rotations"] = s.rotations;
                 d["rotation_skips"] = s.rotation_skips;
                 d["expired"] = s.expired;
                 d["pressure"] = s.pressure;
                 d["bound_steps"] = s.bound_steps;
                 d["turn_steps"] = s.turn_steps;
                 d["rounds"] = s.rounds;
                 d["rounds_unmeasured"] = s.rounds_unmeasured;
                 d["wait_factor"] = s.wait_factor;
                 d["miss_wait_steps"] = s.miss_wait_steps;
                 d["fair"] = s.fair;
                 d["session_turns"] = s.session_turns;
                 d["finish_gap_steps"] = s.finish_gap_steps;
                 d["share_steps"] = s.share_steps;
                 d["share_in_force"] = s.share_in_force;
                 d["share_derived"] = s.share_derived;
                 d["share_convs"] = s.share_convs;
                 d["share_resident"] = s.share_resident;
                 d["share_turns"] = s.share_turns;
                 d["first_turn_fcfs"] = s.first_turn_fcfs;
                 d["due_admissions"] = s.due_admissions;
                 d["fit_cap_skips"] = s.fit_cap_skips;
                 d["deadline_dues"] = s.deadline_dues;
                 d["step_ms"] = s.step_ms;
                 d["lag_admissions"] = s.lag_admissions;
                 d["lag_rotations"] = s.lag_rotations;
                 d["lag_skips"] = s.lag_skips;
                 d["pin_passes"] = s.pin_passes;
                 d["spilled_blocks"] = s.spilled_blocks;
                 return d;
             })
        .def("set_kv_fair_admission", &tnd::EngineCore::set_kv_fair_admission, py::arg("on"), GilRelease{})
        .def("set_fit_cap_pass_refused", &tnd::EngineCore::set_fit_cap_pass_refused, py::arg("on"), GilRelease{})
        .def("set_kv_stay_min_turns", &tnd::EngineCore::set_kv_stay_min_turns, py::arg("q"), GilRelease{})
        .def("set_kv_stay_service_order", &tnd::EngineCore::set_kv_stay_service_order, py::arg("on"), GilRelease{})
        .def("kv_stay_service_order", &tnd::EngineCore::kv_stay_service_order, GilRelease{})
        .def("set_kv_stay_pin_pass", &tnd::EngineCore::set_kv_stay_pin_pass, py::arg("on"), GilRelease{})
        .def("kv_stay_pin_pass", &tnd::EngineCore::kv_stay_pin_pass, GilRelease{})
        .def("kv_fair_admission", &tnd::EngineCore::kv_fair_admission, GilRelease{})
        .def("set_kv_fair_share_slack", &tnd::EngineCore::set_kv_fair_share_slack, py::arg("s"), GilRelease{})
        .def("kv_fair_share_slack", &tnd::EngineCore::kv_fair_share_slack, GilRelease{})
        .def("set_kv_fair_share_turns", &tnd::EngineCore::set_kv_fair_share_turns, py::arg("k"), GilRelease{})
        .def("set_kv_fair_share_floor", &tnd::EngineCore::set_kv_fair_share_floor, py::arg("on"), GilRelease{})
        .def("set_request_wait_budget_steps", &tnd::EngineCore::set_request_wait_budget_steps,
             py::arg("req_id"), py::arg("steps"), GilRelease{})
        .def("num_lpm_holds", &tnd::EngineCore::num_lpm_holds, GilRelease{})
        .def("lpm_holds_taken", &tnd::EngineCore::lpm_holds_taken, GilRelease{})
        .def("lpm_holds_yielded", &tnd::EngineCore::lpm_holds_yielded, GilRelease{})
        .def("num_running", &tnd::EngineCore::num_running, GilRelease{})
        .def("num_waiting", &tnd::EngineCore::num_waiting, GilRelease{})
        .def("num_free_blocks", &tnd::EngineCore::num_free_blocks, GilRelease{})
        .def("num_total_blocks", &tnd::EngineCore::num_total_blocks, GilRelease{})
        .def("probe_prefix_hit_blocks", [](tnd::EngineCorePy& self, py::array_t<int32_t> tokens) {
            auto buf = tokens.request();
            return self.probe_prefix_hit_blocks(static_cast<const int32_t*>(buf.ptr),
                                                static_cast<int32_t>(buf.size));
        })
        // KV growth.
        .def("grow_blocks", &tnd::EngineCore::grow_blocks,
             py::arg("new_num_blocks"), GilRelease{})
        .def("set_prefill_memory_cap", &tnd::EngineCore::set_prefill_memory_cap,
             py::arg("rows"), GilRelease{})
        // The prompt budget per step from the memory the KV pool leaves.
        .def("set_prompt_memory_ladder", &tnd::EngineCore::set_prompt_memory_ladder,
             py::arg("rungs"), py::arg("floor_rows"), GilRelease{})
        .def("set_prompt_memory_room", &tnd::EngineCore::set_prompt_memory_room,
             py::arg("headroom"), py::arg("block_bytes"), py::arg("grow_room"),
             py::arg("grow_chunk"), py::arg("reserve") = 0, GilRelease{})
        .def("prompt_memory_decision", &tnd::EngineCore::prompt_memory_decision, GilRelease{})
        // A forward that ran out of GPU memory.
        .def("undo_failed_rows", [](tnd::EngineCorePy& self, py::array_t<uint64_t> ids,
                                    py::array_t<int32_t> num_tokens, py::array_t<uint8_t> requeue) {
            auto a = ids.request(), b = num_tokens.request(), c = requeue.request();
            if (a.size != b.size || a.size != c.size)
                throw std::invalid_argument("undo_failed_rows: ids, num_tokens, requeue differ in length");
            self.undo_failed_rows(static_cast<const uint64_t*>(a.ptr),
                                  static_cast<const int32_t*>(b.ptr),
                                  static_cast<const uint8_t*>(c.ptr), static_cast<int32_t>(a.size));
        }, py::arg("req_ids"), py::arg("num_tokens"), py::arg("requeue"))
        .def("set_oom_prefill_cap", &tnd::EngineCore::set_oom_prefill_cap,
             py::arg("rows"), GilRelease{})
        .def("set_priority_fn", &tnd::EngineCorePy::set_priority_fn)
        .def("set_max_prefill_tokens", &tnd::EngineCorePy::set_max_prefill_tokens)
        .def("set_max_prefill_seqs", &tnd::EngineCorePy::set_max_prefill_seqs)
        .def("max_prefill_seqs", &tnd::EngineCorePy::max_prefill_seqs)
        // Prefill chunk buckets (L1 `cut`) and the per-step adaptive budget
        // (L2).
        .def("set_prefill_chunk_buckets", &tnd::EngineCore::set_prefill_chunk_buckets,
             py::arg("buckets"), GilRelease{})
        .def("prefill_chunk_buckets", &tnd::EngineCore::prefill_chunk_buckets, GilRelease{})
        .def("set_prefill_itl_target_ms", &tnd::EngineCore::set_prefill_itl_target_ms,
             py::arg("target_ms"), GilRelease{})
        .def("prefill_itl_target_ms", &tnd::EngineCore::prefill_itl_target_ms, GilRelease{})
        .def("observe_prefill_step", &tnd::EngineCore::observe_prefill_step,
             py::arg("prefill_tokens"), py::arg("decode_rows"), py::arg("step_ms"),
             GilRelease{})
        .def("plan_defrag", &tnd::EngineCorePy::plan_defrag)
        .def("drain_finished", &tnd::EngineCorePy::drain_finished_py)
        // B5: new method — list[dict] with timing + token counts (back-compat
        // drain_finished above is unchanged).
        .def("drain_finished_info", &tnd::EngineCorePy::drain_finished_info_py)
        // Gap 5: prefix-cache hit-rate stats + runtime flush.
        .def("reset_prefix_cache", &tnd::EngineCore::reset_prefix_cache, GilRelease{})
        .def("prefix_cache_stats", [](tnd::EngineCorePy& self) {
            auto s = self.prefix_cache_stats();
            py::dict d;
            d["queries"] = s.queries;
            d["hits"] = s.hits;
            return d;
        })
        // Model-agnostic C++ n-gram speculative proposer + online adaptive-K
        // governor (Track C PR 1).
        .def("enable_ngram_proposer",
             [](tnd::EngineCorePy& self, int32_t min_ngram, int32_t max_ngram,
                int32_t max_spec_tokens, int32_t slot_table_entries,
                bool shared_pool_enabled, int32_t shared_pool_entries,
                bool governor_enabled) {
                 py::gil_scoped_release release;
                 self.enable_ngram_proposer(
                     min_ngram, max_ngram, max_spec_tokens, slot_table_entries,
                     shared_pool_enabled, shared_pool_entries, governor_enabled);
             },
             py::arg("min_ngram") = 1, py::arg("max_ngram") = 4,
             py::arg("max_spec_tokens") = 4, py::arg("slot_table_entries") = 16384,
             py::arg("shared_pool_enabled") = false,
             py::arg("shared_pool_entries") = 65536,
             py::arg("governor_enabled") = true)
        .def("disable_ngram_proposer", &tnd::EngineCore::disable_ngram_proposer, GilRelease{})
        .def("ngram_proposer_enabled", &tnd::EngineCore::ngram_proposer_enabled, GilRelease{})
        .def("observe_spec_accepts",
             [](tnd::EngineCorePy& self, const std::vector<int32_t>& pos_drafted,
                const std::vector<int32_t>& pos_accepted) {
                 const int32_t k = static_cast<int32_t>(
                     std::min(pos_drafted.size(), pos_accepted.size()));
                 if (k <= 0) return;
                 py::gil_scoped_release release;
                 self.observe_spec_accepts(pos_drafted.data(), pos_accepted.data(), k);
             },
             py::arg("pos_drafted"), py::arg("pos_accepted"))
        .def("observe_spec_step_time", &tnd::EngineCore::observe_spec_step_time,
             py::arg("num_decodes"), py::arg("num_decode_tokens"),
             py::arg("step_ms"), GilRelease{})
        .def("spec_proposer_stats", [](tnd::EngineCorePy& self) {
            const auto s = self.spec_proposer_stats();
            py::dict d;
            d["max_num_seqs"] = s.max_num_seqs;
            d["min_ngram"] = s.min_ngram;
            d["max_ngram"] = s.max_ngram;
            d["max_spec_tokens"] = s.max_spec_tokens;
            d["slot_table_entries"] = s.slot_table_entries;
            d["shared_pool_enabled"] = s.shared_pool_enabled;
            d["proposals"] = s.proposals;
            d["slot_hits"] = s.slot_hits;
            d["shared_hits"] = s.shared_hits;
            d["misses"] = s.misses;
            d["hash_collisions_rejected"] = s.hash_collisions_rejected;
            d["total_draft_tokens"] = s.total_draft_tokens;
            d["tokens_ingested"] = s.tokens_ingested;
            return d;
        })
        .def("spec_governor_stats", [](tnd::EngineCorePy& self) {
            const auto s = self.spec_governor_stats();
            py::dict d;
            d["k_max"] = s.k_max;
            d["last_k"] = s.last_k;
            d["disabled"] = s.disabled;
            d["time_model_ready"] = s.time_model_ready;
            d["time_a"] = s.time_a;
            d["time_b"] = s.time_b;
            d["time_samples"] = s.time_samples;
            d["total_verify_rows"] = s.total_verify_rows;
            d["disabled_steps"] = s.disabled_steps;
            d["reprobe_count"] = s.reprobe_count;
            d["alpha"] = s.alpha;
            return d;
        });

    // ---------------------------------------------------------------------
    // TP Phase 0 — rank-0 batch broadcast + capture barrier (plan task T4/T6).
    //
    // The channel is torch-free host TCP living in this same CUDA-free core
    // library, so it binds here rather than in the TND_ENABLE_TP-gated CUDA
    // extension: a box with no GPU build still gets the barrier, which is what
    // the parity rig needs to coordinate capture. Frames marshal as plain
    // dicts of int lists — the CSR values BatchAssembler already produces —
    // so no second schema is introduced on the Python side.
    // ---------------------------------------------------------------------
    py::class_<tnd::TpBatchChannel>(m, "TpBatchChannel")
        .def(py::init([](int32_t world_size, int32_t rank, int32_t timeout_ms,
                         bool assert_equal, std::string master_addr,
                         int32_t port, int32_t follow_wait_ms) {
                 tnd::TpBatchChannelConfig cfg;
                 cfg.world_size = world_size;
                 cfg.rank = rank;
                 cfg.timeout_ms = timeout_ms;
                 cfg.follow_wait_ms = follow_wait_ms;
                 cfg.assert_equal = assert_equal;
                 cfg.master_addr = std::move(master_addr);
                 cfg.port = port;
                 return std::make_unique<tnd::TpBatchChannel>(std::move(cfg));
             }),
             py::arg("world_size"), py::arg("rank"), py::arg("timeout_ms") = 30000,
             py::arg("assert_equal") = false, py::arg("master_addr") = std::string(),
             py::arg("port") = 0, py::arg("follow_wait_ms") = 0)
        .def("barrier", &tnd::TpBatchChannel::barrier, py::arg("tag"),
             py::arg("deadline_ms") = 0, GilRelease{})
        .def("broadcast",
             [](tnd::TpBatchChannel& self, int64_t step_id, const py::dict& local) {
                 tnd::TpBatchFrame f;
                 auto geti = [&](const char* k) {
                     return local.contains(k) ? local[k].cast<int32_t>() : 0;
                 };
                 auto getv = [&](const char* k) {
                     return local.contains(k) ? local[k].cast<std::vector<int32_t>>()
                                              : std::vector<int32_t>{};
                 };
                 f.num_reqs = geti("num_reqs");
                 f.num_tokens = geti("num_tokens");
                 f.num_decodes = geti("num_decodes");
                 f.num_prefills = geti("num_prefills");
                 f.max_seq_len = geti("max_seq_len");
                 f.token_ids = getv("token_ids");
                 f.positions = getv("positions");
                 f.slot_mapping = getv("slot_mapping");
                 f.block_table = getv("block_table");
                 f.seq_lens = getv("seq_lens");
                 f.query_start_loc = getv("query_start_loc");
                 f.sample_indices = getv("sample_indices");
                 tnd::TpBatchFrame out;
                 {
                     py::gil_scoped_release release;
                     out = self.broadcast(step_id, f);
                 }
                 py::dict d;
                 d["num_reqs"] = out.num_reqs;
                 d["num_tokens"] = out.num_tokens;
                 d["num_decodes"] = out.num_decodes;
                 d["num_prefills"] = out.num_prefills;
                 d["max_seq_len"] = out.max_seq_len;
                 d["token_ids"] = out.token_ids;
                 d["positions"] = out.positions;
                 d["slot_mapping"] = out.slot_mapping;
                 d["block_table"] = out.block_table;
                 d["seq_lens"] = out.seq_lens;
                 d["query_start_loc"] = out.query_start_loc;
                 d["sample_indices"] = out.sample_indices;
                 return d;
             },
             py::arg("step_id"), py::arg("local"))
        // The determinism question the plan refused to assume: how often did
        // rank r's own assembly differ from rank 0's authoritative one.
        .def("compare_count", &tnd::TpBatchChannel::compare_count)
        .def("mismatch_count", &tnd::TpBatchChannel::mismatch_count)
        // TP serving: rank 0 publishes each step's forward inputs and every
        // other rank follows them (python/tnd/_tp_runner.py). `batch` is the
        // serve bridge's batch dict, or None for a control frame. Returns each
        // rank's follow() report, indexed by rank.
        .def("publish",
             [](tnd::TpBatchChannel& self, int64_t step_id, int32_t control,
                const py::object& batch, const py::bytes& params, int32_t deadline_ms) {
                 tnd::TpBatchFrame f;
                 f.control = control;
                 const std::string p = params;
                 f.params.assign(p.begin(), p.end());
                 if (!batch.is_none()) tnd::tp_frame_from_batch(batch.cast<py::dict>(), f);
                 std::vector<int32_t> reports;
                 {
                     py::gil_scoped_release release;
                     reports = self.publish(step_id, f, deadline_ms);
                 }
                 return reports;
             },
             py::arg("step_id"), py::arg("control"), py::arg("batch"),
             py::arg("params") = py::bytes(), py::arg("deadline_ms") = 0)
        // -> (control, batch dict or None, params bytes). The dict is rebuilt
        // only for a step frame.
        .def("follow",
             [](tnd::TpBatchChannel& self, int64_t step_id, int32_t report) {
                 tnd::TpBatchFrame f;
                 {
                     py::gil_scoped_release release;
                     f = self.follow(step_id, report);
                 }
                 py::object batch = py::none();
                 if (f.control == tnd::kTpControlStep) batch = tnd::tp_batch_from_frame(f);
                 return py::make_tuple(
                     f.control, batch,
                     py::bytes(reinterpret_cast<const char*>(f.params.data()),
                               f.params.size()));
             },
             py::arg("step_id"), py::arg("report") = 0);

    m.def("tp_batch_env_present", &tnd::tp_batch_env_present);

    tnd::bind_graph_planner(m);
}
