/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * @file test_host_or_ownership.cpp
 * @brief Tests of when a `sirius_memory_reservation_manager` creates `host_or_workers`, on which
 * CPUs their helper threads run, and that the threads end with the manager.
 *
 * Helper threads are observed through the workers themselves: one job whose parts wait for each
 * other runs on every thread of the workers, and each part reports the thread it ran on. Nothing is
 * counted by thread name, so helper threads of other managers in the process do not matter.
 */

#include "catch.hpp"
#include "memory/host_or.hpp"
#include "memory/peer_islands.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"

#include <cuda_runtime_api.h>

#include <cucascade/exec/thread_util.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/config.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <sched.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace {
using cucascade::memory::Tier;
using sirius::memory::host_or_workers;
using manager_type = sirius::memory::sirius_memory_reservation_manager;
using clock_type   = std::chrono::steady_clock;

/// Longest any wait in this file lasts; far above what a thread needs to start, wake up or exit.
constexpr std::chrono::seconds patience{10};

/// The CPUs the calling thread may run on.
std::vector<int> cpus_of_caller()
{
  cpu_set_t set;
  CPU_ZERO(&set);
  REQUIRE(sched_getaffinity(0, sizeof(set), &set) == 0);
  std::vector<int> cpus;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (CPU_ISSET(cpu, &set)) { cpus.push_back(cpu); }
  }
  return cpus;
}

/// One helper thread as a part of a job saw it.
struct helper_thread {
  pid_t id;               ///< Kernel thread id
  std::vector<int> cpus;  ///< The CPUs it may run on
};

/// The helper threads of @p workers that take part in a job of `max_parts()` parts. Every part
/// waits until all parts have started, so no thread runs two of them; a helper that does not turn
/// up within `patience` is missing from the result.
std::vector<helper_thread> helpers_of(host_or_workers& workers)
{
  auto const parts    = workers.max_parts();
  auto const caller   = std::this_thread::get_id();
  auto const deadline = clock_type::now() + patience;
  std::atomic<unsigned> started{0};
  std::mutex mutex;
  std::vector<helper_thread> helpers;
  workers.run(parts, [&](unsigned) noexcept {
    started.fetch_add(1);
    while (started.load() < parts && clock_type::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    if (std::this_thread::get_id() == caller) { return; }
    cpu_set_t set;
    CPU_ZERO(&set);
    (void)sched_getaffinity(0, sizeof(set), &set);
    helper_thread helper{static_cast<pid_t>(::syscall(SYS_gettid)), {}};
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (CPU_ISSET(cpu, &set)) { helper.cpus.push_back(cpu); }
    }
    std::lock_guard lock{mutex};
    helpers.push_back(std::move(helper));
  });
  return helpers;
}

/// Whether the thread @p id of this process has ended, waiting up to `patience` for it: joining a
/// thread returns a moment before the kernel forgets it.
bool ended(pid_t id)
{
  auto const gone = [&] {
    return ::syscall(SYS_tgkill, ::getpid(), id, 0) == -1 && errno == ESRCH;
  };
  for (auto const deadline = clock_type::now() + patience; !gone();) {
    if (clock_type::now() >= deadline) { return false; }
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  return true;
}

/// A manager with one small GPU space on each of @p devices and nothing else.
std::unique_ptr<manager_type> make_manager(std::span<int const> devices)
{
  std::vector<cucascade::memory::memory_space_config> configs;
  for (auto const device : devices) {
    cucascade::memory::gpu_memory_space_config config;
    config.device_id       = device;
    config.memory_capacity = 16ULL << 20;
    configs.emplace_back(config);
  }
  return std::make_unique<manager_type>(configs);
}

/// The visible GPUs listed island by island, found with a manager over all of them that is gone
/// again when this returns.
std::vector<std::vector<int>> visible_islands()
{
  int count = 0;
  REQUIRE(cudaGetDeviceCount(&count) == cudaSuccess);
  std::vector<int> devices(static_cast<std::size_t>(count));
  for (int device = 0; device < count; ++device) {
    devices[static_cast<std::size_t>(device)] = device;
  }
  auto const probe  = make_manager(devices);
  auto const spaces = probe->get_memory_spaces_for_tier(Tier::GPU);
  auto const ids    = sirius::memory::peer_islands(spaces);
  std::vector<std::vector<int>> islands;
  for (std::size_t index = 0; index < ids.size(); ++index) {
    if (ids[index] >= islands.size()) { islands.resize(ids[index] + std::size_t{1}); }
    islands[ids[index]].push_back(spaces[index]->get_device_id());
  }
  return islands;
}

/// Requires that a manager over @p devices creates no host OR workers.
void require_no_workers(std::span<int const> devices)
{
  auto const manager = make_manager(devices);
  auto const spaces  = manager->get_memory_spaces_for_tier(Tier::GPU);
  REQUIRE(spaces.size() == devices.size());
  for (auto const* space : spaces) {
    CHECK(manager_type::host_or_workers_of(*space) == nullptr);
  }
}
}  // namespace

TEST_CASE("a memory manager over one GPU creates no host OR workers",
          "[host_or][host_or_ownership]")
{
  int count = 0;
  REQUIRE(cudaGetDeviceCount(&count) == cudaSuccess);
  REQUIRE(count > 0);
  // The last GPU as well as the first: the decision does not depend on which GPU it is.
  for (auto const device : {0, count - 1}) {
    CAPTURE(device);
    require_no_workers(std::vector{device});
  }
}

TEST_CASE("a memory manager over GPUs that all reach each other creates no host OR workers",
          "[host_or][host_or_ownership][multi_gpu]")
{
  auto const islands = visible_islands();
  auto const island =
    std::ranges::find_if(islands, [](auto const& members) { return members.size() >= 2; });
  if (island == islands.end()) {
    WARN("no two visible GPUs reach each other's pools; skipping");
    return;
  }
  CAPTURE(*island);
  require_no_workers(*island);
}

TEST_CASE(
  "a memory manager over GPUs in several islands owns host OR helper threads on the CPUs of "
  "the thread that built it",
  "[host_or][host_or_ownership][multi_gpu]")
{
  auto const islands = visible_islands();
  if (islands.size() < 2) {
    WARN("every visible GPU reaches every other, or there is one GPU; skipping");
    return;
  }
  // At most twelve of this thread's CPUs: fewer than it may use on a large machine, so that a
  // manager which read the wrong CPUs is told apart, and enough for more than one thread per OR.
  auto const all_cpus = cpus_of_caller();
  auto const few      = std::span{all_cpus}.first(std::min<std::size_t>(12, all_cpus.size()));
  auto const budget   = host_or_workers::thread_budget(few.size());
  if (budget < 2) {
    WARN("too few CPUs for a host OR helper thread; skipping");
    return;
  }
  // One GPU of each island.
  std::vector<int> devices;
  for (auto const& members : islands) {
    devices.push_back(members.front());
  }
  CAPTURE(devices, few.size());
  std::unique_ptr<manager_type> manager;
  {
    // As the engine builds its manager while it holds its startup affinity.
    cucascade::exec::thread_util::scoped_thread_affinity const bound{few};
    manager = make_manager(devices);
  }
  REQUIRE(cpus_of_caller() == all_cpus);
  // Copied: the addresses are looked up again after the manager is gone.
  auto const listed = manager->get_memory_spaces_for_tier(Tier::GPU);
  std::vector<cucascade::memory::memory_space const*> const spaces{listed.begin(), listed.end()};
  REQUIRE(spaces.size() == devices.size());
  auto* const workers = manager_type::host_or_workers_of(*spaces.front());
  REQUIRE(workers != nullptr);
  for (auto const* space : spaces) {
    CHECK(manager_type::host_or_workers_of(*space) == workers);
  }
  CHECK(workers->max_parts() == budget);
  auto const helpers = helpers_of(*workers);
  CHECK(helpers.size() == budget - 1);
  for (auto const& helper : helpers) {
    CAPTURE(helper.id);
    CHECK(std::ranges::equal(helper.cpus, few));
  }
  manager.reset();
  for (auto const* space : spaces) {
    CHECK(manager_type::host_or_workers_of(*space) == nullptr);
  }
  for (auto const& helper : helpers) {
    CAPTURE(helper.id);
    CHECK(ended(helper.id));
  }
}
