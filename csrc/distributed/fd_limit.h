// fd_limit.h -- the open-file limit of a process that proxies streams
// (the router's descriptor limit on 4x B300).
//
// tnd-node-router holds two descriptors for every stream it proxies: the
// client's socket and the copy's. On 4x B300 (Vast container, 2026-11-22) the
// q_nc4 c512 cell failed 6 of 512 requests with 502 "no copy accepted the
// request" when 506 streams were in flight: 1,012 sockets plus the listen
// socket, stdio and the probes reach the default soft limit of 1,024. The
// failed connects took 0-25 ms (`total_ms` in router.log), which is a local
// socket() refused with EMFILE, not a copy that was down; the router marked all
// four copies DOWN on it. Each process now raises its soft limit to the hard
// limit at start (children of tnd-serve inherit it).
//
// The raise alone did not end the 502s: it turned EMFILE into sockets numbered
// 1,024 and above, and cpp-httplib built with select() refuses those with the
// same "Could not establish connection". Every httplib build now uses poll()
// (CMake target tnd_httplib, csrc/server/tnd_httplib.h),
// so the raised limit is
// usable.
//
// Header-only, POSIX: tests/test_fd_limit.cpp.

#ifndef TND_DISTRIBUTED_FD_LIMIT_H
#define TND_DISTRIBUTED_FD_LIMIT_H

#include <sys/resource.h>

#include <cerrno>
#include <cstdint>

namespace tnd::distributed {

struct FdLimit {
    std::uint64_t before = 0;  // soft limit found
    std::uint64_t after = 0;   // soft limit now
    std::uint64_t hard = 0;    // hard limit (RLIM_INFINITY reads as kNoFileCeiling)
    int err = 0;               // errno of a refused setrlimit, else 0
};

/// The most descriptors one process asks for when the hard limit is unlimited:
/// Linux refuses a soft RLIMIT_NOFILE above fs.nr_open (1,048,576 by default).
constexpr std::uint64_t kNoFileCeiling = std::uint64_t(1) << 20;

/// Raise the soft RLIMIT_NOFILE to min(`want`, the hard limit, kNoFileCeiling).
/// Never lowers it. A refused setrlimit leaves the limit as it was and reports
/// its errno; the process carries on with the old limit.
inline FdLimit raise_open_file_limit(std::uint64_t want = kNoFileCeiling) {
    FdLimit out;
    rlimit rl{};
    if (getrlimit(RLIMIT_NOFILE, &rl) != 0) {
        out.err = errno;
        return out;
    }
    const auto as_u64 = [](rlim_t v) {
        return v == RLIM_INFINITY ? kNoFileCeiling : static_cast<std::uint64_t>(v);
    };
    out.before = as_u64(rl.rlim_cur);
    out.hard = as_u64(rl.rlim_max);
    out.after = out.before;
    std::uint64_t target = want < out.hard ? want : out.hard;
    if (target > kNoFileCeiling) target = kNoFileCeiling;
    if (target <= out.before) return out;
    rlimit next = rl;
    next.rlim_cur = static_cast<rlim_t>(target);
    if (setrlimit(RLIMIT_NOFILE, &next) != 0) {
        out.err = errno;
        return out;
    }
    out.after = target;
    return out;
}

/// Streams a proxy can hold open within a soft limit of `soft` descriptors: two
/// sockets each, after `reserve` for the listen socket, stdio, logs and probes.
/// At least 1. 1,024 holds 480: fewer than the 512 a c512 cell opens.
inline std::uint64_t streams_within_fd_limit(std::uint64_t soft, std::uint64_t reserve = 64) {
    return soft > reserve + 2 ? (soft - reserve) / 2 : 1;
}

}  // namespace tnd::distributed

#endif  // TND_DISTRIBUTED_FD_LIMIT_H
