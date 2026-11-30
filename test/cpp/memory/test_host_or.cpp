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

#include "catch.hpp"
#include "memory/host_or.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <span>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace {
using sirius::memory::host_or;
using sirius::memory::host_or_workers;

std::vector<std::byte> random_bytes(std::size_t size, std::uint32_t seed)
{
  std::mt19937 engine{seed};
  std::vector<std::byte> bytes(size);
  for (auto& value : bytes) {
    value = static_cast<std::byte>(engine() & 0xFF);
  }
  return bytes;
}
}  // namespace

TEST_CASE("host_or equals a byte-wise OR for every size, alignment and input count", "[host_or]")
{
  constexpr std::size_t guard = 96;
  auto const size =
    GENERATE(std::size_t{0}, 1, 7, 8, 63, 64, 65, 96, 127, 128, 1000, 4096, 4097, 262147);
  auto const input_count = GENERATE(std::size_t{1}, 2, 3, 5);
  auto const shift       = GENERATE(std::size_t{0}, 1, 31, 63);

  std::vector<std::vector<std::byte>> sources;
  std::vector<std::span<std::byte const>> inputs;
  for (std::size_t index = 0; index < input_count; ++index) {
    // Inputs start at their own odd offsets and are longer than the output.
    sources.push_back(
      random_bytes(size + index + 3, static_cast<std::uint32_t>(17 * index + size)));
    inputs.emplace_back(sources.back().data() + index, size + 3);
  }
  std::vector<std::byte> expected(size);
  for (std::size_t index = 0; index < size; ++index) {
    for (auto const& input : inputs) {
      expected[index] |= input[index];
    }
  }
  // Bytes around the output must stay untouched.
  std::vector<std::byte> storage(guard + shift + size + guard, std::byte{0xA5});
  std::span<std::byte> const out{storage.data() + guard + shift, size};
  host_or(inputs, out);
  CHECK(std::ranges::equal(out, expected));
  CHECK(std::ranges::all_of(std::span{storage}.first(guard + shift),
                            [](std::byte value) { return value == std::byte{0xA5}; }));
  CHECK(std::ranges::all_of(std::span{storage}.last(guard),
                            [](std::byte value) { return value == std::byte{0xA5}; }));
}

TEST_CASE("host_or_workers budgets a quarter of the CPUs, between 1 and 8", "[host_or]")
{
  CHECK(host_or_workers::thread_budget(0) == 1);
  CHECK(host_or_workers::thread_budget(2) == 1);
  CHECK(host_or_workers::thread_budget(7) == 1);
  CHECK(host_or_workers::thread_budget(8) == 2);
  CHECK(host_or_workers::thread_budget(16) == 4);
  CHECK(host_or_workers::thread_budget(31) == 7);
  CHECK(host_or_workers::thread_budget(32) == 8);
  CHECK(host_or_workers::thread_budget(96) == 8);
}

TEST_CASE("host_or_workers runs every part exactly once", "[host_or]")
{
  auto const threads = GENERATE(1U, 2U, 8U);
  host_or_workers workers{threads};
  CHECK(workers.max_parts() == threads);
  for (unsigned parts : {0U, 1U, 2U, 5U, 8U, 33U}) {
    std::vector<std::atomic<int>> calls(parts);
    for (int round = 0; round < 200; ++round) {
      workers.run(parts, [&](unsigned part) noexcept { calls[part].fetch_add(1); });
    }
    CHECK(std::ranges::all_of(calls, [](auto const& count) { return count.load() == 200; }));
  }
}

TEST_CASE("host_or_workers counts the jobs it offers to its helpers", "[host_or]")
{
  auto body = [](unsigned) noexcept {};
  host_or_workers alone{1};
  alone.run(8, body);
  CHECK(alone.shared_jobs() == 0);
  host_or_workers workers{3};
  CHECK(workers.shared_jobs() == 0);
  // One part stays on the submitter.
  workers.run(0, body);
  workers.run(1, body);
  CHECK(workers.shared_jobs() == 0);
  workers.run(2, body);
  workers.run(33, body);
  CHECK(workers.shared_jobs() == 2);
}

TEST_CASE("host_or_workers shares its helpers between concurrent submitters", "[host_or]")
{
  constexpr unsigned submitters = 12;
  constexpr unsigned parts      = 6;
  constexpr int rounds          = 300;
  host_or_workers workers{4};
  std::vector<std::atomic<int>> calls(submitters * parts);
  {
    std::vector<std::jthread> threads;
    for (unsigned submitter = 0; submitter < submitters; ++submitter) {
      threads.emplace_back([&, submitter] {
        for (int round = 0; round < rounds; ++round) {
          workers.run(
            parts, [&](unsigned part) noexcept { calls[submitter * parts + part].fetch_add(1); });
        }
      });
    }
  }
  CHECK(std::ranges::all_of(calls, [](auto const& count) { return count.load() == rounds; }));
}

TEST_CASE("destroying idle host_or_workers stops and joins the helpers promptly", "[host_or]")
{
  using clock = std::chrono::steady_clock;
  // Helpers that never saw a job, helpers that just finished one, and helpers that have been idle
  // since.
  auto const idle = GENERATE(
    std::chrono::milliseconds{-1}, std::chrono::milliseconds{0}, std::chrono::milliseconds{20});
  CAPTURE(idle.count());
  auto workers = std::make_unique<host_or_workers>(8);
  if (idle.count() >= 0) {
    std::atomic<int> calls{0};
    workers->run(8, [&](unsigned) noexcept { calls.fetch_add(1); });
    REQUIRE(calls.load() == 8);
    std::this_thread::sleep_for(idle);
  }
  auto const started = clock::now();
  workers.reset();
  CHECK(clock::now() - started < std::chrono::seconds{1});
}

#if defined(__linux__)
namespace {
/// The CPUs the calling thread may run on.
cpu_set_t affinity_of_caller()
{
  cpu_set_t cpus;
  CPU_ZERO(&cpus);
  REQUIRE(pthread_getaffinity_np(pthread_self(), sizeof(cpus), &cpus) == 0);
  return cpus;
}

/// The first two CPUs of @p cpus, or fewer if it has fewer.
std::vector<int> first_two(cpu_set_t const& cpus)
{
  std::vector<int> two;
  for (int cpu = 0; cpu < CPU_SETSIZE && two.size() < 2; ++cpu) {
    if (CPU_ISSET(cpu, &cpus)) { two.push_back(cpu); }
  }
  return two;
}

/// Runs jobs on @p workers until a helper took a part and requires every helper that did to run
/// on exactly the CPUs of @p want.
void require_helpers_on(host_or_workers& workers, std::span<int const> want)
{
  cpu_set_t wanted;
  CPU_ZERO(&wanted);
  for (auto const cpu : want) {
    CPU_SET(cpu, &wanted);
  }
  auto const caller = std::this_thread::get_id();
  std::atomic<int> helped{0};
  std::atomic<int> elsewhere{0};
  // Parts that outlast a helper's wake-up, so that helpers take some.
  for (int round = 0; round < 50 && helped.load() == 0; ++round) {
    workers.run(workers.max_parts(), [&](unsigned) noexcept {
      std::this_thread::sleep_for(std::chrono::milliseconds{2});
      if (std::this_thread::get_id() == caller) { return; }
      cpu_set_t mine;
      CPU_ZERO(&mine);
      (void)pthread_getaffinity_np(pthread_self(), sizeof(mine), &mine);
      if (!CPU_EQUAL(&mine, &wanted)) { elsewhere.fetch_add(1); }
      helped.fetch_add(1);
    });
  }
  REQUIRE(helped.load() > 0);
  CHECK(elsewhere.load() == 0);
}
}  // namespace

TEST_CASE("host_or_workers helpers run on the CPUs of the thread that starts them", "[host_or]")
{
  // Two CPUs of the process: fewer than it may use, and more than one.
  auto const two = first_two(affinity_of_caller());
  if (two.size() < 2) { return; }
  std::unique_ptr<host_or_workers> workers;
  std::jthread{[&] {
    cpu_set_t bound;
    CPU_ZERO(&bound);
    CPU_SET(two[0], &bound);
    CPU_SET(two[1], &bound);
    REQUIRE(pthread_setaffinity_np(pthread_self(), sizeof(bound), &bound) == 0);
    workers = std::make_unique<host_or_workers>(3);
  }}.join();
  require_helpers_on(*workers, two);
}
#endif
