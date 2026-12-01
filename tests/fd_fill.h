// fd_fill: hold the low descriptor numbers so every socket a test opens next is
// numbered `from` or above. Linux gives a new descriptor the lowest free number,
// so a test that wants sockets past 1,024 (FD_SETSIZE, the select() ceiling;
// the burst-connect fix) fills the gap below it
// with copies of /dev/null. The destructor closes them.
#pragma once

#include <fcntl.h>
#include <unistd.h>

#include <vector>

#include "csrc/distributed/fd_limit.h"

namespace tnd_test {

class LowFdsHeld {
public:
  // `room`: descriptors the test still needs above `from`. ok() is false when
  // the hard RLIMIT_NOFILE does not allow from + room.
  explicit LowFdsHeld(int from, int room = 4096) {
    const auto lim = tnd::distributed::raise_open_file_limit();
    if (lim.after < static_cast<std::uint64_t>(from + room))
      return;
    const int null_fd = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
    if (null_fd < 0)
      return;
    held_.push_back(null_fd);
    for (;;) {
      const int fd = ::fcntl(null_fd, F_DUPFD_CLOEXEC, 0); // the lowest free number
      if (fd < 0)
        return;
      if (fd >= from) {
        ::close(fd);
        ok_ = true;
        return;
      }
      held_.push_back(fd);
    }
  }
  ~LowFdsHeld() {
    for (const int fd : held_)
      ::close(fd);
  }
  LowFdsHeld(const LowFdsHeld &) = delete;
  LowFdsHeld &operator=(const LowFdsHeld &) = delete;
  bool ok() const { return ok_; }

private:
  std::vector<int> held_;
  bool ok_ = false;
};

} // namespace tnd_test
