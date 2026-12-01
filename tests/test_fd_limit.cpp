// The open-file limit of the router and the launcher (csrc/distributed/fd_limit.h),
// on the CPU. The router's descriptor limit:
// 506 streams in flight hit the 1,024 soft limit of a Vast container and the
// router answered 502 for 6 of 512 requests.

#include "csrc/distributed/fd_limit.h"

#include <gtest/gtest.h>
#include <sys/resource.h>

#include <algorithm>

using tnd::distributed::kNoFileCeiling;
using tnd::distributed::raise_open_file_limit;
using tnd::distributed::streams_within_fd_limit;

namespace {

// Puts the soft limit back as it was when the test ends.
struct RestoreNoFile {
    rlimit saved{};
    RestoreNoFile() { getrlimit(RLIMIT_NOFILE, &saved); }
    ~RestoreNoFile() { setrlimit(RLIMIT_NOFILE, &saved); }
};

}  // namespace

// The case the fix makes true: a process started at a low soft limit leaves
// raise_open_file_limit() with the hard limit (or the ceiling), and the
// limit getrlimit reports afterwards is that number.
TEST(FdLimit, ALowSoftLimitIsRaisedToTheHardLimit) {
    RestoreNoFile restore;
    rlimit rl{};
    ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &rl), 0);
    const rlim_t hard = rl.rlim_max;
    if (hard != RLIM_INFINITY && hard < 512) GTEST_SKIP() << "hard limit below 512";
    rl.rlim_cur = 256;  // what a container may hand the router
    ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &rl), 0);

    const auto lim = raise_open_file_limit();
    EXPECT_EQ(lim.before, 256u);
    const std::uint64_t want =
        hard == RLIM_INFINITY ? kNoFileCeiling : std::min<std::uint64_t>(hard, kNoFileCeiling);
    if (lim.err == 0) {
        EXPECT_EQ(lim.after, want);
        ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &rl), 0);
        EXPECT_EQ(static_cast<std::uint64_t>(rl.rlim_cur), want);
    } else {
        EXPECT_EQ(lim.after, 256u) << "a refused setrlimit keeps the old limit";
    }
}

// Boundary: never lowered, and a target below the current soft limit is a no-op.
TEST(FdLimit, ItNeverLowersTheLimit) {
    RestoreNoFile restore;
    rlimit rl{};
    ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &rl), 0);
    const auto lim = raise_open_file_limit(/*want=*/16);
    EXPECT_EQ(lim.err, 0);
    EXPECT_EQ(lim.after, lim.before);
    rlimit now{};
    ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &now), 0);
    EXPECT_EQ(now.rlim_cur, rl.rlim_cur);
}

// The arithmetic behind the 4x B300 failure: 1,024 descriptors hold fewer
// than the 512 streams of a c512 cell; the raised limit holds them.
TEST(FdLimit, TheDefaultLimitHoldsFewerStreamsThanAC512Cell) {
    EXPECT_EQ(streams_within_fd_limit(1024), 480u);
    EXPECT_LT(streams_within_fd_limit(1024), 512u);
    EXPECT_GE(streams_within_fd_limit(65536), 512u);
    EXPECT_EQ(streams_within_fd_limit(10), 1u) << "never 0";
}
