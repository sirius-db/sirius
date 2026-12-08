// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "utils/parquet_fixture_utils.hpp"

#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <stdexcept>
#include <string>

namespace sirius::test::lake_peer {
class server {
 public:
  server(std::string const& file, std::string const& tag, std::string extra_path = {})
    : extra_path_(std::move(extra_path))
  {
    publish(file, tag);
    std::string script = std::string(SIRIUS_PROJECT_ROOT) + "/test/cpp/utils/lake_range_peer.py";
    int fd[2];
    if (::pipe(fd) != 0) throw std::runtime_error("peer pipe");
    child_ = ::fork();
    if (child_ == 0) {
      ::close(fd[0]);
      if (::dup2(fd[1], STDOUT_FILENO) < 0) ::_exit(126);
      ::close(fd[1]);
      ::execlp(
        "python3", "python3", "-B", script.c_str(), manifest_.c_str(), static_cast<char*>(nullptr));
      ::_exit(127);
    }
    ::close(fd[1]);
    pollfd wait{fd[0], POLLIN, 0};
    char buf[16]{};
    auto n = child_ > 0 && ::poll(&wait, 1, 10000) > 0 ? ::read(fd[0], buf, sizeof(buf) - 1) : 0;
    ::close(fd[0]);
    if (n < 2 || buf[n - 1] != '\n') {
      stop();
      throw std::runtime_error("range peer did not announce its port");
    }
    endpoint_ = "http://127.0.0.1:" + std::string(buf, n - 1);
  }
  ~server() { stop(); }
  server(server const&)            = delete;
  server& operator=(server const&) = delete;
  std::string const& endpoint() const { return endpoint_; }
  std::size_t probes() const
  {
    std::ifstream in(dir_.file("state.probes"));
    std::size_t n = 0;
    for (std::string line; std::getline(in, line);)
      ++n;
    return n;
  }
  bool body_get(std::string const& match, std::string const& observed, int status) const
  {
    std::ifstream in(dir_.file("state.gets"));
    auto prefix = match + "\t" + observed + "\t" + std::to_string(status) + "\tbytes=";
    for (std::string line; std::getline(in, line);)
      if (line.starts_with(prefix)) return true;
    return false;
  }
  void publish(std::string const& file, std::string const& tag, int body_status = 206)
  {
    auto tmp = manifest_ + ".next";
    {
      std::ofstream out(tmp);
      out.exceptions(std::ios::badbit | std::ios::failbit);
      out << "{\"file\":" << std::quoted(file) << ",\"tag\":" << std::quoted(tag)
          << ",\"body_status\":" << body_status
          << ",\"paths\":[\"/lake-peer/object\",\"/lake-peer/second\"";
      if (!extra_path_.empty()) out << ',' << std::quoted(extra_path_);
      out << "]}\n";
      out.close();
    }
    std::filesystem::rename(tmp, manifest_);
  }

 private:
  std::string extra_path_;
  void stop() noexcept
  {
    if (child_ > 0) {
      ::kill(child_, SIGTERM);
      while (::waitpid(child_, nullptr, 0) < 0 && errno == EINTR) {}
      child_ = -1;
    }
  }
  scratch_dir dir_{"lake_range_peer"};
  std::string manifest_{dir_.file("state.json")}, endpoint_;
  pid_t child_ = -1;
};

class gate {
 public:
  void arrive()
  {
    std::unique_lock lock(mutex_);
    arrived_ = true;
    cv_.notify_all();
    if (!cv_.wait_for(lock, std::chrono::seconds(15), [&] { return released_; }))
      throw std::runtime_error("lake test gate release timed out");
  }
  bool wait()
  {
    std::unique_lock lock(mutex_);
    return cv_.wait_for(lock, std::chrono::seconds(10), [&] { return arrived_; });
  }
  void release()
  {
    std::lock_guard lock(mutex_);
    released_ = true;
    cv_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool arrived_ = false, released_ = false;
};
struct release_guard {
  gate& g;
  ~release_guard() { g.release(); }
};
}  // namespace sirius::test::lake_peer
