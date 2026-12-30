// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace sirius::op::scan::paimon_parquet {
inline void write_records(char const* path, std::string_view remaining)
{
  if (remaining.empty()) return;
  // Other scan and SQL workers append to the same local file. Retry EINTR,
  // and only continue partial writes that ended cleanly on a record newline.
  int fd;
  do {
    fd = ::open(path, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW, 0600);
  } while (fd < 0 && errno == EINTR);
  if (fd < 0) throw std::system_error(errno, std::generic_category(), "Open Paimon trace");
  struct stat info{};
  int status;
  do {
    status = ::fstat(fd, &info);
  } while (status < 0 && errno == EINTR);
  if (status < 0 || !S_ISREG(info.st_mode)) {
    int const error = status < 0 ? errno : EINVAL;
    ::close(fd);
    throw std::system_error(error, std::generic_category(), "Expected regular Paimon trace");
  }
  int write_errno  = 0;
  bool short_write = false;
  while (!remaining.empty()) {
    ssize_t bytes;
    do {
      bytes = ::write(fd, remaining.data(), remaining.size());
    } while (bytes < 0 && errno == EINTR);
    if (bytes < 0) {
      write_errno = errno;
      break;
    }
    auto const count = static_cast<size_t>(bytes);
    if (count == 0 || (count < remaining.size() && remaining[count - 1] != '\n')) {
      short_write = true;
      break;
    }
    remaining.remove_prefix(count);
  }
  int const closed      = ::close(fd);
  int const close_errno = closed < 0 ? errno : 0;
  if (write_errno)
    throw std::system_error(write_errno, std::generic_category(), "Write Paimon trace");
  if (short_write) throw std::runtime_error("Short Paimon trace write");
  if (closed < 0)
    throw std::system_error(close_errno, std::generic_category(), "Close Paimon trace");
}
}  // namespace sirius::op::scan::paimon_parquet
