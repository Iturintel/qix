#pragma once
// One-shot all-reduce over peer-mapped device buffers (D2 of
// the V4 TP finishing work, F6).
//
// Why: a DeepSeek-V4 decode step issues 86 NCCL all-reduces of [B, 4096] bf16
// (0.5 MiB at B = 64) at ~18 us each = 1.5 ms of a 12.2 ms step. A ring
// all-reduce of that size is latency, not bandwidth: every rank can read every
// peer's payload directly over NVLink and sum it in one kernel (~5 us).
//
// How: at init every rank allocates one device buffer, exports it with
// cudaIpcGetMemHandle, the handles are all-gathered over the group's NCCL
// communicator, and each rank opens its peers' (cudaIpcOpenMemHandle with
// lazy peer access). The buffer holds two payload slots and one 64-bit flag.
// A call with sequence number s (a device counter, so a captured graph's
// replays advance it): copy my payload into slot s & 1; the last block to
// finish copying publishes flag = s + 1 (system-scope release); every block
// then spins until every peer's flag >= s + 1 and sums the N slots in fp32,
// rank order (bitwise the same on every rank), writing the result in place.
// Two slots suffice: a rank writes slot (s & 1) again at call s + 2 only after
// seeing every flag >= s + 2, which each peer publishes after finishing call
// s + 1, hence after finishing its reads of call s.
//
// Grid: at most 128 blocks of 512 threads, always co-resident on 132+ SMs,
// so a block spinning on a flag never starves the block that must set it.
// Payloads: contiguous bf16/fp16/fp32 of at most `max_bytes` (1 MiB default,
// TND_TP_ONE_SHOT_MAX_BYTES); larger ones stay on NCCL. TND_TP_ONE_SHOT=0
// disables the path; any init failure (no IPC, no peer access) logs once and
// leaves NCCL in place. Single node only: IPC handles do not cross hosts.
#ifdef TND_ENABLE_TP
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <nccl.h>

namespace tnd {

class TpOneShot {
public:
  // Builds the IPC ring for `world` ranks; `comm` is used once, to exchange
  // the handles (an all-gather on `stream`, synchronised before return).
  // Throws std::runtime_error on any CUDA/IPC failure; the caller catches it
  // and keeps NCCL.
  TpOneShot(int32_t world, int32_t rank, ncclComm_t comm, size_t max_bytes,
            cudaStream_t stream);
  ~TpOneShot();
  TpOneShot(const TpOneShot &) = delete;
  TpOneShot &operator=(const TpOneShot &) = delete;

  bool fits(size_t nbytes) const { return nbytes <= max_bytes_; }
  size_t max_bytes() const { return max_bytes_; }

  // In-place sum of `count` elements of `dtype` (ncclBfloat16 / ncclFloat16 /
  // ncclFloat32) at `x` across the group, on `stream`. Capturable.
  void all_reduce(void *x, size_t count, ncclDataType_t dtype, cudaStream_t stream);

private:
  int32_t world_ = 0;
  int32_t rank_ = 0;
  size_t max_bytes_ = 0;
  size_t slot_bytes_ = 0;      // max_bytes_ rounded up to 256
  void *buf_ = nullptr;        // own: [slot0][slot1][flag]
  void *peers_host_[8] = {};   // every rank's buffer as mapped here
  void **peers_dev_ = nullptr; // the same array on the device
  uint64_t *seq_ = nullptr;    // the call counter, device
  uint32_t *done_ = nullptr;   // two block counters, device
  bool opened_[8] = {};
};

} // namespace tnd
#endif // TND_ENABLE_TP
