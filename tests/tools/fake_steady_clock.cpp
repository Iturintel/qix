/* LD_PRELOAD shim for the step-2 gate replay (scripts/plugin_abi/step_gate.sh).
 *
 * The serve loop times its steps and feeds the times to the scheduler's step-time
 * model, so with a real clock the schedule depends on how fast the machine ran,
 * and callgrind (about 50x slower) would schedule differently from a plain run.
 * This shim makes CLOCK_MONOTONIC (and its RAW/COARSE/BOOTTIME forms) a counter
 * that advances 1 microsecond per call, so a run's schedule depends only on its
 * own calls. Other clocks pass through to the kernel.
 */
#if defined(__linux__)
#include <stdint.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static uint64_t fake_ns = 1000000000ull;

extern "C" int clock_gettime(clockid_t id, struct timespec *ts) noexcept {
  if (id == CLOCK_MONOTONIC || id == CLOCK_MONOTONIC_RAW || id == CLOCK_MONOTONIC_COARSE ||
      id == CLOCK_BOOTTIME) {
    uint64_t t = __atomic_add_fetch(&fake_ns, 1000ull, __ATOMIC_RELAXED);
    ts->tv_sec = (time_t)(t / 1000000000ull);
    ts->tv_nsec = (long)(t % 1000000000ull);
    return 0;
  }
  return (int)syscall(SYS_clock_gettime, id, ts);
}
#endif
