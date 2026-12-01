// stop_deadlines: the stop deadlines of one node, each named once, and the time
// a rank may spend finishing its in-flight requests, computed from them.
//
// Three processes take part in a stop. The supervisor (tnd-serve, launch.cpp)
// sends SIGTERM to every process and sends SIGKILL to what is left after its
// stop wait. The node router (node_router_main.cpp) exits by itself when its
// stop has not finished by its stop deadline. A rank (python -m tnd.serve) must
// be gone before both. Header-only and free of dependencies, so the supervisor,
// the router and the server include the same numbers.
//
// Part of the C++ server's graceful drain on SIGTERM.
#ifndef TND_SERVE_AUTO_STOP_DEADLINES_H
#define TND_SERVE_AUTO_STOP_DEADLINES_H

namespace tnd {
namespace stop {

// The supervisor polls its children this often between SIGTERM and SIGKILL.
constexpr int kSupervisorStopPollMs = 100;
// It polls this many times, then sends SIGKILL (launch.cpp, stop_all).
constexpr int kSupervisorStopPolls = 300;
// So a process has this long after SIGTERM: 300 x 100 ms = 30 s.
constexpr int kSupervisorStopWaitMs = kSupervisorStopPolls * kSupervisorStopPollMs;

// The node router leaves this long after SIGTERM, whatever is still open
// (node_router_main.cpp; the reason for 20 s is recorded there).
constexpr int kRouterStopDeadlineS = 20;
constexpr int kRouterStopDeadlineMs = kRouterStopDeadlineS * 1000;

// The earlier of the two: after it, a client that came through the router has
// lost its connection, and after the later one the rank is killed.
constexpr int kOuterStopBoundMs = kSupervisorStopWaitMs < kRouterStopDeadlineMs
                                      ? kSupervisorStopWaitMs
                                      : kRouterStopDeadlineMs;

// Time kept back for the rank's own teardown after the drain: stop HTTP, join
// the driver, flush the step profile, stop tensor-parallel followers, leave
// the interpreter. UNMEASURED. It is the gap between the two bounds above: the
// supervisor already allows that long between "the router is gone" and SIGKILL.
// Measuring the real teardown is listed under NOT done in the plan.
constexpr int kTeardownMarginMs =
    (kSupervisorStopWaitMs > kRouterStopDeadlineMs)
        ? kSupervisorStopWaitMs - kRouterStopDeadlineMs
        : kRouterStopDeadlineMs - kSupervisorStopWaitMs;

// The longest a rank waits for its in-flight requests after SIGTERM. What is
// still in flight then is aborted by the normal stop. 20 s - 10 s = 10 s.
constexpr int kDrainGraceCapMs = kOuterStopBoundMs - kTeardownMarginMs;

static_assert(kTeardownMarginMs > 0,
              "the two stop bounds are equal: the teardown margin needs another source");
static_assert(kDrainGraceCapMs > 0,
              "no time is left to finish in-flight requests before the outer stop bound");
static_assert(kDrainGraceCapMs + kTeardownMarginMs <= kOuterStopBoundMs,
              "drain plus teardown must end before the earliest stop deadline");

} // namespace stop
} // namespace tnd

#endif // TND_SERVE_AUTO_STOP_DEADLINES_H
