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

#include "memory/runtime_event_pool.hpp"
#include "op/dynamic_filter/detail/accumulated_bloom_builder.hpp"
#include "op/dynamic_filter/detail/union_transfer.hpp"
#include "sirius/exception.hpp"
#include "unite_test_utils.hpp"
#include "utils/child_process_environment.hpp"
#include "utils/cuda_status_fault.hpp"
#include "utils/stream_gate.hpp"

#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>
#include <cucascade/error.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace {
namespace acc = sirius::test::accumulation;
namespace ut  = sirius::test::unite;
using fault   = sirius::test::scoped_cuda_status_fault;
using sirius::op::detail::union_report;

constexpr std::size_t kib = 1024;

enum class topology_kind : std::uint8_t { REAL, PAIRS, SEPARATE };

/// One way the four GPUs take part in a call.
struct participation {
  char const* name;
  topology_kind topology;
  unsigned mask;
  std::size_t root;
  bool refuse_root_scratch = false;  ///< Exercises degraded zero-scratch or host-OR fallback
  bool unmapped_host       = false;  ///< Uses unmapped host pool to force calling-thread host OR
};

/// Every stage combination: reduce-scatter, cross-island GPU-OR, and all-gather together; the
/// cross-island GPU-OR alone; degraded zero-scratch Stage 2 and unmapped host-OR fallbacks; and a
/// single contributing island.
std::vector<participation> participations(std::span<std::uint8_t const> real)
{
  std::vector<participation> result{
    {"the machine's islands, all contribute, root 0", topology_kind::REAL, 0b1111, 0, false},
    {"the machine's islands, all contribute, root 3", topology_kind::REAL, 0b1111, 3, false},
    {"separate GPUs, all contribute", topology_kind::SEPARATE, 0b1111, 1, false},
    {"separate GPUs, degraded onto zero-scratch Stage 2", topology_kind::SEPARATE, 0b1111, 0, true},
    {"separate GPUs, unmapped host, degraded onto host OR",
     topology_kind::SEPARATE,
     0b1111,
     0,
     true,
     true},
    {"the machine's islands, only the root's pair contributes",
     topology_kind::REAL,
     0b0011,
     0,
     false},
    {"the machine's islands, only the second pair contributes",
     topology_kind::REAL,
     0b1100,
     0,
     false},
    {"the machine's islands, single contributor", topology_kind::REAL, 0b0001, 0, false},
    {"separate GPUs, one contributes", topology_kind::SEPARATE, 0b0100, 0, false},
    {"separate GPUs, two contribute (non-contributing owners OR on retry)",
     topology_kind::SEPARATE,
     0b0101,
     0,
     false}};
  if (real.size() >= 4 && real[0] == real[1] && real[2] == real[3]) {
    result.push_back({"two pairs {0,1} and {2,3}, refused root scratch (zero-scratch kernels)",
                      topology_kind::PAIRS,
                      0b1111,
                      0,
                      true});
  }
  if (real.size() >= 4 && real[0] == real[1] && real[2] == real[3] && real[0] != real[2]) {
    result.push_back(
      {"the machine's islands, one contributor per pair", topology_kind::REAL, 0b0110, 0, false});
  }
  if (real.size() >= 4 && std::ranges::equal(real, std::array<std::uint8_t, 4>{0, 0, 0, 0})) {
    result.push_back({"two pairs {0,1} and {2,3}, all contribute, root 0",
                      topology_kind::PAIRS,
                      0b1111,
                      0,
                      false});
    result.push_back({"two pairs {0,1} and {2,3}, one contributor per pair",
                      topology_kind::PAIRS,
                      0b0110,
                      0,
                      false});
    result.push_back({"two pairs {0,1} and {2,3}, only pair 1 contributes",
                      topology_kind::PAIRS,
                      0b1100,
                      0,
                      false});
  }
  return result;
}

/// How a call that met an injected failure ended.
enum class outcome { RETURNED, CUDA_ERROR_AFTER_JOIN, EVENT_ERROR, STREAM_ERROR, OTHER };

constexpr std::uint8_t pair_gpus[]{0, 0, 1, 1};
constexpr std::uint8_t separate_gpus[]{0, 1, 2, 3};

std::span<std::uint8_t const> resolve_islands(topology_kind kind,
                                              std::span<std::uint8_t const> real)
{
  switch (kind) {
    case topology_kind::REAL: return real;
    case topology_kind::PAIRS: return pair_gpus;
    case topology_kind::SEPARATE: return separate_gpus;
  }
  return real;
}

constexpr char const* k_unjoined_child_env = "SIRIUS_UNITE_UNJOINED_CHILD";

bool is_unjoined_child_process()
{
  auto const* child_env = std::getenv(k_unjoined_child_env);
  return child_env != nullptr && std::string{child_env} == "1";
}

struct isolated_child_result {
  bool timed_out = false;
  int exit_code  = -1;
  int signal     = -1;
  std::string output;
};

isolated_child_result run_isolated_fault_child(
  std::string const& test_name,
  std::vector<sirius::test::child_process_environment::override> extra_env = {})
{
  namespace fs = std::filesystem;
  static std::atomic<unsigned> next_id{0};
  auto const output_path =
    fs::temp_directory_path() / ("sirius_unite_unjoined_child_" + std::to_string(::getpid()) + "_" +
                                 std::to_string(next_id.fetch_add(1)) + ".log");
  auto const fd = ::open(output_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
  REQUIRE(fd >= 0);

  std::vector<std::string> arguments{"sirius_cuda_fault_test", test_name, "--reporter", "compact"};
  std::vector<char*> argv;
  argv.reserve(arguments.size() + 1);
  for (auto& argument : arguments) {
    argv.push_back(argument.data());
  }
  argv.push_back(nullptr);

  std::vector<sirius::test::child_process_environment::override> overrides{
    {k_unjoined_child_env, "1"}};
  overrides.insert(overrides.end(), extra_env.begin(), extra_env.end());
  sirius::test::child_process_environment environment(std::move(overrides));

  posix_spawn_file_actions_t actions;
  REQUIRE(::posix_spawn_file_actions_init(&actions) == 0);
  REQUIRE(::posix_spawn_file_actions_adddup2(&actions, fd, STDOUT_FILENO) == 0);
  REQUIRE(::posix_spawn_file_actions_adddup2(&actions, fd, STDERR_FILENO) == 0);
  REQUIRE(::posix_spawn_file_actions_addclose(&actions, fd) == 0);

  pid_t pid{};
  auto const spawn_result =
    ::posix_spawn(&pid, "/proc/self/exe", &actions, nullptr, argv.data(), environment.data());
  (void)::posix_spawn_file_actions_destroy(&actions);
  (void)::close(fd);
  REQUIRE(spawn_result == 0);

  int status      = 0;
  bool timed_out  = true;
  bool wait_error = false;
  auto const stop = std::chrono::steady_clock::now() + std::chrono::seconds{60};
  while (std::chrono::steady_clock::now() < stop) {
    auto const waited = ::waitpid(pid, &status, WNOHANG);
    if (waited == pid) {
      timed_out = false;
      break;
    }
    if (waited < 0 && errno != EINTR) {
      timed_out  = false;
      wait_error = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{25});
  }
  if (timed_out) {
    (void)::kill(pid, SIGKILL);
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
  }

  std::ifstream input(output_path);
  std::ostringstream output;
  output << input.rdbuf();
  std::error_code remove_error;
  fs::remove(output_path, remove_error);
  return {timed_out,
          !timed_out && !wait_error && WIFEXITED(status) ? WEXITSTATUS(status) : -1,
          !timed_out && !wait_error && WIFSIGNALED(status) ? WTERMSIG(status) : -1,
          output.str()};
}
}  // namespace

TEST_CASE(
  "a CUDA failure at any call of a unite is joined, releases its workspace and can be "
  "retried",
  "[dynamic_filter][unite][cuda_status_fault][multi_gpu]")
{
  if (acc::visible_gpus() < 4) {
    WARN("test needs 4 GPUs; skipping");
    return;
  }
  acc::fixture fixture({.devices = 4});
  auto const real = ut::real_islands(fixture);
  // Two arrays of three chunks, the last one short: scratch buffers and window slots are reused.
  ut::gpu_arrays data{
    fixture, {{2 * 256 * kib + 32, 256 * kib}, {2 * 256 * kib + 32, 256 * kib}}, 9};
  auto const operation = GENERATE(fault::copy_peer,
                                  fault::wait_event,
                                  fault::record_event,
                                  fault::enqueue_copy_batch,
                                  fault::synchronize_event,
                                  fault::synchronize_stream,
                                  fault::synchronize_stream_unjoined,
                                  fault::create_event,
                                  fault::acquire_stream);
  // Events and streams are acquired before anything is submitted; their errors are cuCascade's
  // and RMM's.
  bool const preparation = operation == fault::create_event || operation == fault::acquire_stream;
  auto const expected_failed = [&] {
    if (operation == fault::create_event) { return outcome::EVENT_ERROR; }
    if (operation == fault::acquire_stream) { return outcome::STREAM_ERROR; }
    return outcome::CUDA_ERROR_AFTER_JOIN;
  }();
  ut::unmapped_host_upstream_mr unmapped_upstream{};
  constexpr std::size_t unmapped_block = 256 * kib;
  constexpr std::size_t pool_blocks    = 64;
  constexpr std::size_t capacity       = unmapped_block * pool_blocks;
  cucascade::memory::fixed_size_host_memory_resource unmapped_host{
    0, unmapped_upstream, capacity, capacity, unmapped_block, pool_blocks, 1};
  for (auto const& entry : participations(real)) {
    auto const islands        = resolve_islands(entry.topology, real);
    auto const want           = data.expected(entry.mask);
    auto* const host_override = entry.unmapped_host ? &unmapped_host : nullptr;
    auto* const host          = host_override != nullptr ? host_override : data.host(entry.root);
    // Fails the first call of the operation, then the second, until the unite makes fewer calls.
    for (std::size_t call = 0;; ++call) {
      CAPTURE(static_cast<int>(operation), entry.name, call);
      REQUIRE(call <= 2000);
      // Install fresh empty event pools per call index when sweeping create_event faults so that
      // the previous iteration's retry cannot warm the pool and skip subsequent fault indices.
      std::vector<sirius::memory::runtime_event_pool::registration> fresh_event_pools;
      if (operation == fault::create_event) {
        fresh_event_pools.reserve(fixture.devices);
        for (std::size_t d = 0; d < fixture.devices; ++d) {
          fresh_event_pools.push_back(
            sirius::memory::runtime_event_pool::install(fixture.gpu(static_cast<int>(d))));
        }
      }
      data.reset(entry.mask);
      auto const baseline    = fixture.allocated_bytes();
      auto const host_before = host->get_total_allocated_bytes();
      auto ended             = outcome::RETURNED;
      bool consumed          = false;
      bool joined            = false;
      std::optional<union_report> report;
      {
        auto refusing_task =
          entry.refuse_root_scratch ? data.acquire_refusing_root_scratch(entry.root) : std::nullopt;
        if (entry.refuse_root_scratch) { REQUIRE(refusing_task); }
        fault injection{operation, cudaErrorInvalidValue, call};
        try {
          report = data.unite(islands, entry.mask, entry.root, host_override);
        } catch (sirius::op::detail::accumulation_cuda_error const&) {
          ended = outcome::CUDA_ERROR_AFTER_JOIN;
        } catch (cucascade::cuda_error const&) {
          ended = outcome::EVENT_ERROR;
        } catch (rmm::cuda_error const&) {
          ended = outcome::STREAM_ERROR;
        } catch (std::exception const&) {
          ended = outcome::OTHER;
        }
        consumed = injection.consumed();
        joined   = injection.all_submitted_streams_joined() && !injection.invalid_join();
      }
      if (!consumed) {
        // The unite made no such call any more: it ran undisturbed.
        if (operation == fault::create_event) { CHECK(call >= 4); }
        REQUIRE(ended == outcome::RETURNED);
        REQUIRE(report);
        if (entry.unmapped_host && entry.refuse_root_scratch) {
          CHECK(report->degraded);
          CHECK(report->device_scratch_bytes == std::vector<std::size_t>{0, 0, 0, 0});
        }
        CHECK(data.difference(want) == "");
        break;
      }
      CHECK(ended == expected_failed);
      CHECK(joined);
      // A preparation failure can leave the caller's asynchronous reset in flight.
      if (!preparation) { CHECK(data.member_streams_idle()); }
      CHECK(fixture.allocated_bytes() == baseline);
      CHECK(host->get_total_allocated_bytes() == host_before);
      // Whatever the failed call left in the arrays, a second call completes the union.
      auto const again = data.unite(islands, entry.mask, entry.root, host_override);
      REQUIRE(again);
      CHECK(data.difference(want) == "");
    }
  }
}

TEST_CASE("delaying any single submitted call of a unite never changes the union",
          "[dynamic_filter][unite][cuda_status_fault][multi_gpu]")
{
  if (acc::visible_gpus() < 4) {
    WARN("test needs 4 GPUs; skipping");
    return;
  }
  acc::fixture fixture({.devices = 4});
  auto const real = ut::real_islands(fixture);
  ut::gpu_arrays data{fixture, {{4 * 256 * kib + 32, 256 * kib}, {16 * 5, 16}}, 11};
  auto const operation = GENERATE(fault::copy_peer,
                                  fault::wait_event,
                                  fault::record_event,
                                  fault::enqueue_copy_batch,
                                  fault::launch_kernel);
  ut::unmapped_host_upstream_mr unmapped_upstream{};
  constexpr std::size_t unmapped_block = 256 * kib;
  constexpr std::size_t pool_blocks    = 64;
  constexpr std::size_t capacity       = unmapped_block * pool_blocks;
  cucascade::memory::fixed_size_host_memory_resource unmapped_host{
    0, unmapped_upstream, capacity, capacity, unmapped_block, pool_blocks, 1};
  for (auto const& entry : participations(real)) {
    auto const islands        = resolve_islands(entry.topology, real);
    auto const want           = data.expected(entry.mask);
    auto* const host_override = entry.unmapped_host ? &unmapped_host : nullptr;
    // Delays the first call of the operation, then the second, until the unite makes fewer calls.
    for (std::size_t call = 0;; ++call) {
      CAPTURE(static_cast<int>(operation), entry.name, call);
      REQUIRE(call <= 2000);
      data.reset(entry.mask);
      bool consumed = false;
      std::optional<union_report> report;
      {
        auto refusing_task =
          entry.refuse_root_scratch ? data.acquire_refusing_root_scratch(entry.root) : std::nullopt;
        if (entry.refuse_root_scratch) { REQUIRE(refusing_task); }
        fault injection{operation, cudaSuccess, call, nullptr, std::chrono::milliseconds{4}};
        report   = data.unite(islands, entry.mask, entry.root, host_override);
        consumed = injection.consumed();
      }
      REQUIRE(report);
      CHECK(data.member_streams_idle());
      CHECK(data.difference(want) == "");
      if (!consumed) { break; }
    }
  }
}

TEST_CASE("failure cleanup joins a non-root member's device-relative stream on its own GPU",
          "[dynamic_filter][unite][cuda_status_fault][multi_gpu]")
{
  if (acc::visible_gpus() < 2) {
    WARN("test needs 2 GPUs; skipping");
    return;
  }
  auto const non_root_stream = GENERATE(cudaStream_t{nullptr}, cudaStreamPerThread);
  acc::fixture fixture({.devices = 2});
  constexpr std::size_t bytes = 256 * kib;
  std::vector<std::byte> init0(bytes, std::byte{0x5A});
  std::vector<std::byte> init1(bytes, std::byte{0xA5});
  std::vector<std::byte> expected(bytes, std::byte{0xFF});

  rmm::device_buffer buf0{
    bytes, fixture.publication_stream(0), fixture.gpu(0).get_default_allocator()};
  auto buf1 = [&] {
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{1}};
    return rmm::device_buffer{
      bytes, ::cuda::stream_ref{non_root_stream}, fixture.gpu(1).get_default_allocator()};
  }();

  auto const reset_buffers = [&] {
    {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{0}};
      REQUIRE(cudaMemcpyAsync(buf0.data(),
                              init0.data(),
                              bytes,
                              cudaMemcpyHostToDevice,
                              fixture.publication_stream(0).get()) == cudaSuccess);
      REQUIRE(cudaStreamSynchronize(fixture.publication_stream(0).get()) == cudaSuccess);
    }
    {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{1}};
      REQUIRE(cudaMemcpyAsync(
                buf1.data(), init1.data(), bytes, cudaMemcpyHostToDevice, non_root_stream) ==
              cudaSuccess);
      REQUIRE(cudaStreamSynchronize(non_root_stream) == cudaSuccess);
    }
  };
  reset_buffers();

  std::array<std::byte*, 1> ptr0{static_cast<std::byte*>(buf0.data())};
  std::array<std::byte*, 1> ptr1{static_cast<std::byte*>(buf1.data())};
  std::array<sirius::op::detail::union_member, 2> const members{
    sirius::op::detail::union_member{&fixture.gpu(0), fixture.publication_stream(0), ptr0, true},
    sirius::op::detail::union_member{
      &fixture.gpu(1), ::cuda::stream_ref{non_root_stream}, ptr1, true}};
  std::array<std::uint8_t, 2> const separate{0, 1};
  std::array<sirius::op::detail::union_shape, 1> const shapes{
    sirius::op::detail::union_shape{bytes, bytes / 2}};
  auto* const host = fixture.spaces[0]
                       .get_host_staging_space()
                       .get_memory_resource_of<cucascade::memory::Tier::HOST>();
  auto const baseline    = fixture.allocated_bytes();
  auto const host_before = host->get_total_allocated_bytes();

  // Queue a delayed host callback on GPU 1's device-relative stream. GPU 0's default stream is
  // idle, so cleanup only observes `non_root_done == true` if it switches to GPU 1 before joining.
  std::atomic<bool> non_root_done{false};
  struct stream_sync_guard {
    int device;
    cudaStream_t stream;
    ~stream_sync_guard() noexcept
    {
      int previous = 0;
      if (cudaGetDevice(&previous) == cudaSuccess) {
        if (previous != device) { (void)cudaSetDevice(device); }
        (void)cudaStreamSynchronize(stream);
        if (previous != device) { (void)cudaSetDevice(previous); }
      }
    }
  };
  {
    stream_sync_guard const drain_non_root{1, non_root_stream};
    {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{1}};
      REQUIRE(cudaLaunchHostFunc(
                non_root_stream,
                [](void* flag) {
                  std::this_thread::sleep_for(std::chrono::milliseconds{40});
                  static_cast<std::atomic<bool>*>(flag)->store(true, std::memory_order_release);
                },
                &non_root_done) == cudaSuccess);
    }

    rmm::cuda_set_device_raii root_guard{rmm::cuda_device_id{0}};
    bool threw_cuda_error = false;
    bool consumed         = false;
    {
      fault injection{fault::record_event, cudaErrorInvalidValue, 1};
      try {
        (void)sirius::op::detail::unite({members,
                                         separate,
                                         shapes,
                                         0,
                                         fixture.publication_stream(0),
                                         fixture.gpu(0).get_default_allocator(),
                                         host});
      } catch (sirius::op::detail::accumulation_cuda_error const&) {
        threw_cuda_error = true;
      }
      consumed = injection.consumed();
    }
    CHECK(consumed);
    CHECK(threw_cuda_error);
    CHECK(non_root_done.load(std::memory_order_acquire));
  }
  CHECK(fixture.allocated_bytes() == baseline);
  CHECK(host->get_total_allocated_bytes() == host_before);

  rmm::cuda_set_device_raii retry_root_guard{rmm::cuda_device_id{0}};
  // Retry succeeds and yields the exact union on both GPUs.
  auto const retry = sirius::op::detail::unite({members,
                                                separate,
                                                shapes,
                                                0,
                                                fixture.publication_stream(0),
                                                fixture.gpu(0).get_default_allocator(),
                                                host});
  REQUIRE(retry);
  std::vector<std::byte> out0(bytes);
  std::vector<std::byte> out1(bytes);
  REQUIRE(cudaMemcpy(out0.data(), buf0.data(), bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
  {
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{1}};
    REQUIRE(cudaMemcpy(out1.data(), buf1.data(), bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
  }
  CHECK(out0 == expected);
  CHECK(out1 == expected);
}

TEST_CASE(
  "failed cleanup of a pending unite transfer quarantines workspace and detaches scratch "
  "reservations",
  "[dynamic_filter][unite][cuda_status_fault][multi_gpu]")
{
  bool const is_child = is_unjoined_child_process();
  if (auto const visible = acc::visible_gpus(); visible < 2) {
    if (is_child) {
      std::cerr << "FAIL: isolated child expected at least 2 visible GPUs, found " << visible
                << '\n';
      std::fflush(stderr);
      std::_Exit(1);
    }
    WARN("test needs 2 GPUs; skipping");
    return;
  }

  if (!is_child) {
    // Single-error control: gate the first accepted download and fail the second enqueue without
    // failing cleanup synchronization. Cleanup must wait for the gated stream, return device
    // scratch and pinned host blocks to baseline, and leave retry working.
    // Use > 256 KiB so normal Stage 2 device scratch is allocated and quarantined.
    constexpr std::size_t quarantine_bytes = 512 * kib;
    {
      acc::fixture fixture({.devices = 2});
      ut::gpu_arrays data{fixture, {{quarantine_bytes, quarantine_bytes}}, 789};
      std::array<std::uint8_t, 2> const separate{0, 1};
      auto const want = data.expected(0b11);
      // Warm up CUDA kernels and runtime state before enqueuing behind a stream_gate.
      data.reset(0b11);
      REQUIRE(data.unite(separate, 0b11, 0));
      REQUIRE(data.difference(want) == "");

      auto* const host         = data.host(0);
      auto const baseline      = fixture.allocated_bytes();
      auto const host_before   = host->get_total_allocated_bytes();
      auto const active_before = fixture.allocator(1).get_active_reservation_count();

      data.reset(0b11);
      std::optional<sirius::test::stream_gate> gate;
      std::atomic<bool> gate_ready{false};
      std::atomic<bool> second_enqueue_failed{false};
      std::atomic<bool> unite_finished{false};

      auto releaser = std::async(std::launch::async, [&] {
        auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
        while (!second_enqueue_failed.load(std::memory_order_acquire) &&
               !unite_finished.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() < deadline) {
          std::this_thread::sleep_for(std::chrono::milliseconds{2});
        }
        if (unite_finished.load(std::memory_order_acquire)) { return false; }
        std::this_thread::sleep_for(std::chrono::milliseconds{40});
        bool const waited_on_gate = !unite_finished.load(std::memory_order_acquire);
        if (gate_ready.load(std::memory_order_acquire)) { gate->open(); }
        return waited_on_gate;
      });

      struct releaser_unblocker {
        std::atomic<bool>& finished;
        std::atomic<bool>& ready;
        std::optional<sirius::test::stream_gate>& gate;
        ~releaser_unblocker() noexcept
        {
          finished.store(true, std::memory_order_release);
          if (ready.load(std::memory_order_acquire)) { gate->open(); }
        }
      };

      bool threw_cuda_error = false;
      cudaError_t cuda_code = cudaSuccess;
      bool consumed         = false;
      bool joined           = false;
      {
        releaser_unblocker const unblock{unite_finished, gate_ready, gate};
        std::optional<fault> injection;
        injection.emplace(
          fault::enqueue_copy_batch, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, [&] {
            auto const blocked_stream = injection->matched_stream();
            try {
              gate.emplace(::cuda::stream_ref{blocked_stream});
              gate_ready.store(true, std::memory_order_release);
            } catch (...) {
            }
            injection->rearm(fault::enqueue_copy_batch,
                             cudaErrorInvalidValue,
                             0,
                             nullptr,
                             std::chrono::milliseconds{},
                             [&] { second_enqueue_failed.store(true, std::memory_order_release); });
          });
        try {
          (void)data.unite(separate, 0b11, 0);
        } catch (sirius::op::detail::accumulation_cuda_error const& error) {
          threw_cuda_error = true;
          cuda_code        = error.code();
        }
        consumed = injection->consumed();
        joined   = injection->all_submitted_streams_joined() && !injection->invalid_join();
      }
      CHECK(gate_ready.load(std::memory_order_acquire));
      CHECK(releaser.get());
      CHECK(consumed);
      CHECK(joined);
      CHECK(threw_cuda_error);
      CHECK(cuda_code == cudaErrorInvalidValue);
      REQUIRE(gate);
      CHECK_FALSE(gate->timed_out());
      CHECK(gate->passed());
      CHECK(fixture.allocated_bytes() == baseline);
      CHECK(host->get_total_allocated_bytes() == host_before);
      CHECK(fixture.allocator(1).get_active_reservation_count() == active_before);

      auto const retry = data.unite(separate, 0b11, 0);
      REQUIRE(retry);
      CHECK(data.difference(want) == "");
    }

    // Run the fatal failed-cleanup quarantine check in an isolated child process so intentionally
    // abandoned workspace (run.release()) never perturbs fixture teardown or subsequent tests.
    auto const child = run_isolated_fault_child(Catch::getResultCapture().getCurrentTestName());
    INFO(child.output);
    REQUIRE_FALSE(child.timed_out);
    REQUIRE(child.signal == -1);
    REQUIRE(child.exit_code == 0);
    return;
  }

  // Isolated child: gate the first accepted download, reject the second enqueue, and fail cleanup
  // synchronization only on the blocked stream so real cudaStreamQuery observes cudaErrorNotReady.
  std::optional<sirius::test::stream_gate> gate;
  bool ok           = true;
  auto const expect = [&](bool condition, char const* what) {
    if (!condition) {
      std::cerr << "FAIL: " << what << '\n';
      ok = false;
    }
  };
  try {
    constexpr std::size_t quarantine_bytes = 512 * kib;
    acc::fixture fixture({.devices = 2});
    ut::gpu_arrays data{fixture, {{quarantine_bytes, quarantine_bytes}}, 789};
    std::array<std::uint8_t, 2> const separate{0, 1};
    auto const want = data.expected(0b11);
    data.reset(0b11);
    expect(data.unite(separate, 0b11, 0).has_value(), "warmup unite succeeded");
    expect(data.difference(want).empty(), "warmup union exact");

    auto* const host         = data.host(0);
    auto const baseline      = fixture.allocated_bytes();
    auto const host_before   = host->get_total_allocated_bytes();
    auto const active_before = fixture.allocator(1).get_active_reservation_count();

    data.reset(0b11);
    cudaStream_t blocked_download = nullptr;
    int blocked_device            = -1;
    bool second_enqueue_failed    = false;
    bool cleanup_fault_fired      = false;
    bool observed_busy_at_cleanup = false;
    bool threw_unjoined           = false;
    bool nested_cuda_error        = false;
    std::string unexpected_error;

    {
      std::optional<fault> injection;
      injection.emplace(
        fault::enqueue_copy_batch, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, [&] {
          blocked_download = injection->matched_stream();
          (void)cudaGetDevice(&blocked_device);
          try {
            gate.emplace(::cuda::stream_ref{blocked_download});
          } catch (...) {
          }
          injection->rearm(fault::enqueue_copy_batch,
                           cudaErrorInvalidValue,
                           0,
                           nullptr,
                           std::chrono::milliseconds{},
                           [&] {
                             second_enqueue_failed = true;
                             injection->rearm(fault::synchronize_stream_unjoined,
                                              cudaErrorInvalidValue,
                                              0,
                                              blocked_download,
                                              std::chrono::milliseconds{},
                                              [&] {
                                                cleanup_fault_fired = true;
                                                observed_busy_at_cleanup =
                                                  cudaStreamQuery(blocked_download) ==
                                                  cudaErrorNotReady;
                                                (void)cudaGetLastError();
                                              });
                           });
        });

      try {
        (void)data.unite(separate, 0b11, 0);
      } catch (sirius::unjoined_gpu_work const& error) {
        threw_unjoined = true;
        try {
          std::rethrow_if_nested(error);
        } catch (sirius::op::detail::accumulation_cuda_error const& nested) {
          nested_cuda_error = nested.code() == cudaErrorInvalidValue;
        } catch (...) {
        }
      } catch (std::exception const& other) {
        unexpected_error = other.what();
      }
      expect(injection->consumed(), "cleanup unjoined fault consumed");
    }

    // Observe quarantine state while the accepted download is still held behind the gate.
    bool const gate_created    = gate.has_value();
    bool const gate_still_held = gate_created && !gate->passed();
    cudaError_t post_query     = cudaSuccess;
    if (blocked_download != nullptr && blocked_device >= 0) {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{blocked_device}};
      post_query = cudaStreamQuery(blocked_download);
      (void)cudaGetLastError();
    }
    auto const after_bytes  = fixture.allocated_bytes();
    auto const host_after   = host->get_total_allocated_bytes();
    auto const active_after = fixture.allocator(1).get_active_reservation_count();

    // Release the gate and drain the accepted download before exiting.
    if (gate) { gate->open(); }
    cudaError_t drain_status = cudaErrorInvalidValue;
    if (blocked_download != nullptr && blocked_device >= 0) {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{blocked_device}};
      drain_status = cudaStreamSynchronize(blocked_download);
    }
    bool const gate_healthy = gate_created && !gate->timed_out();

    if (!unexpected_error.empty()) {
      std::cerr << "FAIL: unexpected exception: " << unexpected_error << '\n';
      ok = false;
    }
    expect(gate_created, "stream_gate installed on first download stream");
    expect(second_enqueue_failed, "second enqueue failure fired");
    expect(cleanup_fault_fired, "cleanup synchronize_stream_unjoined fired on blocked stream");
    expect(observed_busy_at_cleanup,
           "real cudaStreamQuery observed cudaErrorNotReady during failed cleanup");
    expect(threw_unjoined, "unite threw sirius::unjoined_gpu_work");
    expect(nested_cuda_error,
           "unjoined_gpu_work nested original accumulation_cuda_error(cudaErrorInvalidValue)");
    expect(gate_still_held, "blocked download remained pending when unite exited");
    expect(post_query == cudaErrorNotReady,
           "blocked download stream still reported cudaErrorNotReady after catch");
    expect(after_bytes.size() == 2 && after_bytes[0] > baseline[0] && after_bytes[1] > baseline[1],
           "device scratch bytes retained on both GPUs");
    expect(host_after > host_before, "pinned host window bytes retained");
    expect(active_after == active_before,
           "non-root active reservation count restored by detach_scratch_reservations");
    expect(gate_healthy, "stream_gate did not time out");
    expect(drain_status == cudaSuccess, "blocked download drained cleanly after opening gate");
    if (!ok) {
      std::cerr << "diagnostic: gpu0=" << after_bytes[0] << "/" << baseline[0]
                << " gpu1=" << after_bytes[1] << "/" << baseline[1] << " host=" << host_after << "/"
                << host_before << " active=" << active_after << "/" << active_before << '\n';
    }
  } catch (std::exception const& error) {
    if (gate) { gate->open(); }
    std::cerr << "FAIL: child setup/teardown threw: " << error.what() << '\n';
    ok = false;
  }
  std::fflush(stdout);
  std::fflush(stderr);
  std::_Exit(ok ? 0 : 1);
}

TEST_CASE(
  "wait explicitly selects and checks the root device before joining a device-relative root "
  "stream",
  "[dynamic_filter][unite][cuda_status_fault][multi_gpu]")
{
  bool const is_child = is_unjoined_child_process();
  if (auto const visible = acc::visible_gpus(); visible < 2) {
    if (is_child) {
      std::cerr << "FAIL: isolated child expected at least 2 visible GPUs, found " << visible
                << '\n';
      std::fflush(stderr);
      std::_Exit(1);
    }
    WARN("test needs 2 GPUs; skipping");
    return;
  }

  // Use > 256 KiB so normal Stage 2 device scratch is allocated and retained on quarantine.
  constexpr std::size_t bytes = 512 * kib;
  std::vector<std::byte> const init0(bytes, std::byte{0x5A});
  std::vector<std::byte> const init1(bytes, std::byte{0xA5});
  std::vector<std::byte> const expected(bytes, std::byte{0xFF});

  auto const run_root_switch_cases = [&](cudaStream_t root_stream) {
    acc::fixture fixture({.devices = 2});
    rmm::device_buffer buf0{
      bytes, fixture.publication_stream(0), fixture.gpu(0).get_default_allocator()};
    auto buf1 = [&] {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{1}};
      return rmm::device_buffer{
        bytes, fixture.publication_stream(1), fixture.gpu(1).get_default_allocator()};
    }();
    auto const reset_buffers = [&] {
      {
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{0}};
        REQUIRE(cudaMemcpyAsync(buf0.data(),
                                init0.data(),
                                bytes,
                                cudaMemcpyHostToDevice,
                                fixture.publication_stream(0).get()) == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(fixture.publication_stream(0).get()) == cudaSuccess);
      }
      {
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{1}};
        REQUIRE(cudaMemcpyAsync(buf1.data(),
                                init1.data(),
                                bytes,
                                cudaMemcpyHostToDevice,
                                fixture.publication_stream(1).get()) == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(fixture.publication_stream(1).get()) == cudaSuccess);
      }
    };
    auto const check_exact = [&] {
      std::vector<std::byte> out0(bytes);
      std::vector<std::byte> out1(bytes);
      {
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{0}};
        REQUIRE(cudaMemcpyAsync(out0.data(),
                                buf0.data(),
                                bytes,
                                cudaMemcpyDeviceToHost,
                                fixture.publication_stream(0).get()) == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(fixture.publication_stream(0).get()) == cudaSuccess);
      }
      {
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{1}};
        REQUIRE(cudaMemcpyAsync(out1.data(),
                                buf1.data(),
                                bytes,
                                cudaMemcpyDeviceToHost,
                                fixture.publication_stream(1).get()) == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(fixture.publication_stream(1).get()) == cudaSuccess);
      }
      CHECK(out0 == expected);
      CHECK(out1 == expected);
    };

    std::array<std::byte*, 1> ptr0{static_cast<std::byte*>(buf0.data())};
    std::array<std::byte*, 1> ptr1{static_cast<std::byte*>(buf1.data())};
    std::array<sirius::op::detail::union_member, 2> const members{
      sirius::op::detail::union_member{&fixture.gpu(0), fixture.publication_stream(0), ptr0, true},
      sirius::op::detail::union_member{&fixture.gpu(1), fixture.publication_stream(1), ptr1, true}};
    std::array<std::uint8_t, 2> const separate{0, 1};
    std::array<sirius::op::detail::union_shape, 1> const shapes{
      sirius::op::detail::union_shape{bytes, bytes}};
    auto* const host = fixture.spaces[0]
                         .get_host_staging_space()
                         .get_memory_resource_of<cucascade::memory::Tier::HOST>();
    auto const call_unite = [&] {
      rmm::cuda_set_device_raii root_guard{rmm::cuda_device_id{0}};
      return sirius::op::detail::unite({members,
                                        separate,
                                        shapes,
                                        0,
                                        ::cuda::stream_ref{root_stream},
                                        fixture.gpu(0).get_default_allocator(),
                                        host});
    };

    // Warm up and count `cudaEventRecord` calls so we can arm right on the final completion
    // event record (which runs on GPU 1) without hardcoding an internal call count.
    reset_buffers();
    std::size_t total_records = 0;
    {
      std::optional<fault> counter;
      std::function<void()> count_next;
      count_next = [&] {
        ++total_records;
        counter->rearm(
          fault::record_event, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, count_next);
      };
      counter.emplace(
        fault::record_event, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, count_next);
      REQUIRE(call_unite());
    }
    REQUIRE(total_records >= 2);
    check_exact();

    struct stream_sync_guard {
      int device;
      cudaStream_t stream;
      ~stream_sync_guard() noexcept
      {
        int previous = 0;
        if (cudaGetDevice(&previous) == cudaSuccess) {
          if (previous != device) { (void)cudaSetDevice(device); }
          (void)cudaStreamSynchronize(stream);
          if (previous != device) { (void)cudaSetDevice(previous); }
        }
      }
    };

    // Case 1: if restoring GPU 0 at the end of the completion-record loop fails, the explicit
    // `cudaSetDevice(root_device)` in `wait()` switches back from GPU 1 to GPU 0 so
    // `cudaStreamSynchronize(root_stream)` waits for GPU 0's independent pending work.
    {
      reset_buffers();
      auto const baseline    = fixture.allocated_bytes();
      auto const host_before = host->get_total_allocated_bytes();
      std::atomic<bool> root_done{false};
      stream_sync_guard const drain_root{0, root_stream};

      cudaError_t host_func_status  = cudaErrorInvalidValue;
      int device_at_last_record     = -1;
      int device_at_explicit_root   = -1;
      bool explicit_root_seen       = false;
      bool wait_sync_seen           = false;
      cudaStream_t wait_sync_stream = nullptr;
      int wait_sync_device          = -1;
      bool root_done_at_wait_sync   = false;
      std::optional<union_report> report;
      {
        std::optional<fault> injection;
        injection.emplace(
          fault::record_event,
          cudaSuccess,
          total_records - 1,
          nullptr,
          std::chrono::milliseconds{},
          [&] {
            (void)cudaGetDevice(&device_at_last_record);
            // Queue independent work on GPU 0's `root_stream` after submission has finished so no
            // member stream transitively waits for it via `root_scratch_ready`.
            {
              rmm::cuda_set_device_raii guard{rmm::cuda_device_id{0}};
              host_func_status = cudaLaunchHostFunc(
                root_stream,
                [](void* flag) {
                  std::this_thread::sleep_for(std::chrono::milliseconds{40});
                  static_cast<std::atomic<bool>*>(flag)->store(true, std::memory_order_release);
                },
                &root_done);
            }
            // Fail the guard destructor's restore to GPU 0 so GPU 1 remains current, then observe
            // the explicit `cudaSetDevice(root_device)` recovering back to GPU 0 and synchronizing
            // `root_stream` on GPU 0.
            injection->rearm(
              fault::select_device,
              cudaErrorInvalidValue,
              0,
              nullptr,
              std::chrono::milliseconds{},
              [&] {
                injection->rearm(
                  fault::select_device, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, [&] {
                    (void)cudaGetDevice(&device_at_explicit_root);
                    explicit_root_seen = true;
                    injection->rearm(fault::synchronize_stream,
                                     cudaSuccess,
                                     0,
                                     nullptr,
                                     std::chrono::milliseconds{},
                                     [&] {
                                       wait_sync_seen   = true;
                                       wait_sync_stream = injection->matched_stream();
                                       (void)cudaGetDevice(&wait_sync_device);
                                       root_done_at_wait_sync =
                                         root_done.load(std::memory_order_acquire);
                                     });
                  });
              });
          });
        report = call_unite();
      }
      REQUIRE(host_func_status == cudaSuccess);
      CHECK(device_at_last_record == 1);
      CHECK(explicit_root_seen);
      CHECK(device_at_explicit_root == 1);
      CHECK(wait_sync_seen);
      CHECK(wait_sync_stream == root_stream);
      CHECK(wait_sync_device == 0);
      CHECK(root_done_at_wait_sync);
      REQUIRE(report);
      CHECK(root_done.load(std::memory_order_acquire));
      CHECK(fixture.allocated_bytes() == baseline);
      CHECK(host->get_total_allocated_bytes() == host_before);
      check_exact();
    }

    // Case 2: if both the restore and the explicit `cudaSetDevice(root_device)` fail while GPU 1
    // is still current, `wait()` throws `accumulation_cuda_error` instead of synchronizing GPU 1,
    // failure cleanup selects GPU 0 and independently joins GPU 0's `root_stream`, and retry
    // completes the union.
    {
      reset_buffers();
      auto const baseline    = fixture.allocated_bytes();
      auto const host_before = host->get_total_allocated_bytes();
      std::atomic<bool> root_done{false};
      stream_sync_guard const drain_root{0, root_stream};

      cudaError_t host_func_status     = cudaErrorInvalidValue;
      int device_at_explicit_root      = -1;
      bool cleanup_sync_seen           = false;
      cudaStream_t cleanup_sync_stream = nullptr;
      int cleanup_sync_device          = -1;
      bool root_done_at_cleanup_sync   = false;
      bool threw_cuda_error            = false;
      cudaError_t cuda_code            = cudaSuccess;
      bool consumed                    = false;
      {
        std::optional<fault> injection;
        injection.emplace(
          fault::record_event,
          cudaSuccess,
          total_records - 1,
          nullptr,
          std::chrono::milliseconds{},
          [&] {
            // Queue independent work on GPU 0's `root_stream` after submission has finished so
            // member cleanup cannot satisfy `root_done` transitively via `root_scratch_ready`.
            {
              rmm::cuda_set_device_raii guard{rmm::cuda_device_id{0}};
              host_func_status = cudaLaunchHostFunc(
                root_stream,
                [](void* flag) {
                  std::this_thread::sleep_for(std::chrono::milliseconds{40});
                  static_cast<std::atomic<bool>*>(flag)->store(true, std::memory_order_release);
                },
                &root_done);
            }
            injection->rearm(fault::select_device,
                             cudaErrorInvalidValue,
                             0,
                             nullptr,
                             std::chrono::milliseconds{},
                             [&] {
                               injection->rearm(fault::select_device,
                                                cudaErrorInvalidValue,
                                                0,
                                                nullptr,
                                                std::chrono::milliseconds{},
                                                [&] {
                                                  (void)cudaGetDevice(&device_at_explicit_root);
                                                  injection->rearm(
                                                    fault::synchronize_stream,
                                                    cudaSuccess,
                                                    0,
                                                    nullptr,
                                                    std::chrono::milliseconds{},
                                                    [&] {
                                                      cleanup_sync_seen = true;
                                                      cleanup_sync_stream =
                                                        injection->matched_stream();
                                                      (void)cudaGetDevice(&cleanup_sync_device);
                                                      root_done_at_cleanup_sync =
                                                        root_done.load(std::memory_order_acquire);
                                                    });
                                                });
                             });
          });
        try {
          (void)call_unite();
        } catch (sirius::op::detail::accumulation_cuda_error const& error) {
          threw_cuda_error = true;
          cuda_code        = error.code();
        }
        consumed = injection->consumed();
      }
      REQUIRE(host_func_status == cudaSuccess);
      CHECK(consumed);
      CHECK(device_at_explicit_root == 1);
      CHECK(cleanup_sync_seen);
      CHECK(cleanup_sync_stream == root_stream);
      CHECK(cleanup_sync_device == 0);
      CHECK(root_done_at_cleanup_sync);
      CHECK(threw_cuda_error);
      CHECK(cuda_code == cudaErrorInvalidValue);
      int device_after_failure = -1;
      CHECK(cudaGetDevice(&device_after_failure) == cudaSuccess);
      CHECK(device_after_failure == 0);
      CHECK(root_done.load(std::memory_order_acquire));
      CHECK(fixture.allocated_bytes() == baseline);
      CHECK(host->get_total_allocated_bytes() == host_before);

      auto const retry = call_unite();
      REQUIRE(retry);
      check_exact();
    }
  };

  if (!is_child) {
    run_root_switch_cases(cudaStream_t{nullptr});
    run_root_switch_cases(cudaStreamPerThread);

    // Case 3 (isolated child): if restoring GPU 0 fails in `wait()` AND in failure cleanup while
    // GPU 0's device-relative `root_stream` is still held behind a gate, `unite()` throws
    // `sirius::unjoined_gpu_work` and quarantines workspace instead of freeing it prematurely.
    auto const child = run_isolated_fault_child(Catch::getResultCapture().getCurrentTestName());
    INFO(child.output);
    REQUIRE_FALSE(child.timed_out);
    REQUIRE(child.signal == -1);
    REQUIRE(child.exit_code == 0);
    return;
  }

  std::optional<sirius::test::stream_gate> gate;
  bool ok           = true;
  auto const expect = [&](bool condition, char const* what) {
    if (!condition) {
      std::cerr << "FAIL: " << what << '\n';
      ok = false;
    }
  };
  try {
    acc::fixture fixture({.devices = 2});
    cudaStream_t const root_stream = cudaStreamPerThread;
    rmm::device_buffer buf0{
      bytes, fixture.publication_stream(0), fixture.gpu(0).get_default_allocator()};
    auto buf1 = [&] {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{1}};
      return rmm::device_buffer{
        bytes, fixture.publication_stream(1), fixture.gpu(1).get_default_allocator()};
    }();
    std::array<std::byte*, 1> ptr0{static_cast<std::byte*>(buf0.data())};
    std::array<std::byte*, 1> ptr1{static_cast<std::byte*>(buf1.data())};
    std::array<sirius::op::detail::union_member, 2> const members{
      sirius::op::detail::union_member{&fixture.gpu(0), fixture.publication_stream(0), ptr0, true},
      sirius::op::detail::union_member{&fixture.gpu(1), fixture.publication_stream(1), ptr1, true}};
    std::array<std::uint8_t, 2> const separate{0, 1};
    std::array<sirius::op::detail::union_shape, 1> const shapes{
      sirius::op::detail::union_shape{bytes, bytes}};
    auto* const host = fixture.spaces[0]
                         .get_host_staging_space()
                         .get_memory_resource_of<cucascade::memory::Tier::HOST>();
    auto const call_unite = [&] {
      rmm::cuda_set_device_raii root_guard{rmm::cuda_device_id{0}};
      return sirius::op::detail::unite({members,
                                        separate,
                                        shapes,
                                        0,
                                        ::cuda::stream_ref{root_stream},
                                        fixture.gpu(0).get_default_allocator(),
                                        host});
    };

    auto const reset_child_buffers = [&] {
      {
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{0}};
        expect(cudaMemcpyAsync(buf0.data(),
                               init0.data(),
                               bytes,
                               cudaMemcpyHostToDevice,
                               fixture.publication_stream(0).get()) == cudaSuccess,
               "child init buf0 copy");
        expect(cudaStreamSynchronize(fixture.publication_stream(0).get()) == cudaSuccess,
               "child init buf0 sync");
      }
      {
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{1}};
        expect(cudaMemcpyAsync(buf1.data(),
                               init1.data(),
                               bytes,
                               cudaMemcpyHostToDevice,
                               fixture.publication_stream(1).get()) == cudaSuccess,
               "child init buf1 copy");
        expect(cudaStreamSynchronize(fixture.publication_stream(1).get()) == cudaSuccess,
               "child init buf1 sync");
      }
    };

    reset_child_buffers();
    std::size_t total_records = 0;
    {
      std::optional<fault> counter;
      std::function<void()> count_next;
      count_next = [&] {
        ++total_records;
        counter->rearm(
          fault::record_event, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, count_next);
      };
      counter.emplace(
        fault::record_event, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, count_next);
      expect(call_unite().has_value(), "warmup unite succeeded");
    }
    {
      std::vector<std::byte> out0(bytes);
      std::vector<std::byte> out1(bytes);
      {
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{0}};
        expect(cudaMemcpyAsync(out0.data(),
                               buf0.data(),
                               bytes,
                               cudaMemcpyDeviceToHost,
                               fixture.publication_stream(0).get()) == cudaSuccess,
               "warmup read buf0 copy");
        expect(cudaStreamSynchronize(fixture.publication_stream(0).get()) == cudaSuccess,
               "warmup read buf0 sync");
      }
      {
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{1}};
        expect(cudaMemcpyAsync(out1.data(),
                               buf1.data(),
                               bytes,
                               cudaMemcpyDeviceToHost,
                               fixture.publication_stream(1).get()) == cudaSuccess,
               "warmup read buf1 copy");
        expect(cudaStreamSynchronize(fixture.publication_stream(1).get()) == cudaSuccess,
               "warmup read buf1 sync");
      }
      expect(out0 == expected && out1 == expected, "warmup union yielded 0xFF on both GPUs");
    }

    reset_child_buffers();
    auto const baseline      = fixture.allocated_bytes();
    auto const host_before   = host->get_total_allocated_bytes();
    auto const active_before = fixture.allocator(1).get_active_reservation_count();

    int device_at_cleanup_root = -1;
    bool threw_unjoined        = false;
    bool nested_cuda_error     = false;
    std::string unexpected_error;
    {
      std::optional<fault> injection;
      injection.emplace(fault::record_event,
                        cudaSuccess,
                        total_records - 1,
                        nullptr,
                        std::chrono::milliseconds{},
                        [&] {
                          // Gate GPU 0's `root_stream` after submission has finished so other
                          // streams do not wait on `root_scratch_ready` behind this gate during
                          // failure cleanup.
                          {
                            rmm::cuda_set_device_raii guard{rmm::cuda_device_id{0}};
                            try {
                              gate.emplace(::cuda::stream_ref{root_stream});
                            } catch (...) {
                            }
                          }
                          // 1) Fail guard restore to GPU 0; 2) fail explicit root select in wait();
                          // 3) fail cleanup's select of GPU 0 for root_stream.
                          injection->rearm(
                            fault::select_device,
                            cudaErrorInvalidValue,
                            0,
                            nullptr,
                            std::chrono::milliseconds{},
                            [&] {
                              injection->rearm(
                                fault::select_device,
                                cudaErrorInvalidValue,
                                0,
                                nullptr,
                                std::chrono::milliseconds{},
                                [&] {
                                  injection->rearm(
                                    fault::select_device,
                                    cudaErrorInvalidValue,
                                    0,
                                    nullptr,
                                    std::chrono::milliseconds{},
                                    [&] { (void)cudaGetDevice(&device_at_cleanup_root); });
                                });
                            });
                        });
      try {
        (void)call_unite();
      } catch (sirius::unjoined_gpu_work const& error) {
        threw_unjoined = true;
        try {
          std::rethrow_if_nested(error);
        } catch (sirius::op::detail::accumulation_cuda_error const& nested) {
          nested_cuda_error = nested.code() == cudaErrorInvalidValue;
        } catch (...) {
        }
      } catch (std::exception const& other) {
        unexpected_error = other.what();
      }
      expect(injection->consumed(), "cleanup select_device fault consumed");
    }

    bool const gate_still_held = gate.has_value() && !gate->passed();
    auto const after_bytes     = fixture.allocated_bytes();
    auto const host_after      = host->get_total_allocated_bytes();
    auto const active_after    = fixture.allocator(1).get_active_reservation_count();

    if (gate) { gate->open(); }
    cudaError_t drain_status = cudaErrorInvalidValue;
    {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{0}};
      drain_status = cudaStreamSynchronize(root_stream);
    }

    if (!unexpected_error.empty()) {
      std::cerr << "FAIL: unexpected exception: " << unexpected_error << '\n';
      ok = false;
    }
    expect(device_at_cleanup_root == 1,
           "GPU 1 was still current when cleanup tried to select GPU 0");
    expect(threw_unjoined, "unite threw sirius::unjoined_gpu_work");
    expect(nested_cuda_error,
           "unjoined_gpu_work nested original accumulation_cuda_error(cudaErrorInvalidValue)");
    expect(gate_still_held, "gated root_stream remained pending when unite exited");
    expect(after_bytes.size() == 2 && after_bytes[0] > baseline[0] && after_bytes[1] > baseline[1],
           "device scratch bytes retained on both GPUs");
    expect(host_after > host_before, "pinned host window bytes retained");
    expect(active_after == active_before,
           "non-root active reservation count restored by detach_scratch_reservations");
    expect(gate.has_value() && !gate->timed_out(), "stream_gate did not time out");
    expect(drain_status == cudaSuccess, "root_stream drained cleanly after opening gate");
  } catch (std::exception const& error) {
    if (gate) { gate->open(); }
    std::cerr << "FAIL: child setup/teardown threw: " << error.what() << '\n';
    ok = false;
  }
  std::fflush(stdout);
  std::fflush(stderr);
  std::_Exit(ok ? 0 : 1);
}

TEST_CASE("isolated quarantine child fails fast when GPU discovery fails in the child",
          "[dynamic_filter][unite][cuda_status_fault]")
{
  auto const test_name = GENERATE(
    std::string{
      "failed cleanup of a pending unite transfer quarantines workspace and detaches scratch "
      "reservations"},
    std::string{
      "wait explicitly selects and checks the root device before joining a device-relative root "
      "stream"});
  CAPTURE(test_name);
  auto const child = run_isolated_fault_child(test_name, {{"CUDA_VISIBLE_DEVICES", ""}});
  INFO(child.output);
  REQUIRE_FALSE(child.timed_out);
  REQUIRE(child.signal == -1);
  REQUIRE(child.exit_code != 0);
  CHECK(child.output.find("FAIL:") != std::string::npos);
}

TEST_CASE(
  "peer device selection failure at wait or copy joins gated source without misdirected copy and "
  "retries cleanly",
  "[dynamic_filter][unite][cuda_status_fault][multi_gpu]")
{
  if (acc::visible_gpus() < 2) {
    WARN("test needs 2 GPUs; skipping");
    return;
  }
  acc::fixture fixture({.devices = 2});
  auto const real = ut::real_islands(fixture);
  if (real.size() < 2 || real[0] != real[1]) {
    WARN("test needs peer access between GPU 0 and GPU 1; skipping");
    return;
  }

  auto const peer_stream = GENERATE(cudaStream_t{nullptr}, cudaStreamPerThread);
  // 1 chunk exercises Stage 3 all-gather; 2 chunks exercises Stage 1 direct-source reduce-scatter.
  auto const chunks       = GENERATE(std::size_t{1}, std::size_t{2});
  bool const fail_at_copy = GENERATE(false, true);
  CAPTURE(peer_stream, chunks, fail_at_copy);

  constexpr std::size_t chunk_bytes = 4096;
  auto const bytes                  = chunks * chunk_bytes;
  std::vector<std::byte> const stale_source(bytes, std::byte{0x11});
  std::vector<std::byte> const final_source(bytes, std::byte{0x5A});
  std::vector<std::byte> const zero_bytes(bytes, std::byte{0x00});

  rmm::device_buffer buf0{
    bytes, fixture.publication_stream(0), fixture.gpu(0).get_default_allocator()};
  auto buf1 = [&] {
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{1}};
    return rmm::device_buffer{
      bytes, ::cuda::stream_ref{peer_stream}, fixture.gpu(1).get_default_allocator()};
  }();

  std::array<std::byte*, 1> ptr0{static_cast<std::byte*>(buf0.data())};
  std::array<std::byte*, 1> ptr1{static_cast<std::byte*>(buf1.data())};
  std::array<sirius::op::detail::union_member, 2> const members{
    sirius::op::detail::union_member{&fixture.gpu(0), fixture.publication_stream(0), ptr0, true},
    sirius::op::detail::union_member{
      &fixture.gpu(1), ::cuda::stream_ref{peer_stream}, ptr1, false}};
  std::array<std::uint8_t, 2> const same_island{0, 0};
  std::array<sirius::op::detail::union_shape, 1> const shapes{
    sirius::op::detail::union_shape{bytes, chunk_bytes}};
  auto* const host = fixture.spaces[0]
                       .get_host_staging_space()
                       .get_memory_resource_of<cucascade::memory::Tier::HOST>();

  auto const call_unite = [&] {
    rmm::cuda_set_device_raii root_guard{rmm::cuda_device_id{0}};
    return sirius::op::detail::unite({members,
                                      same_island,
                                      shapes,
                                      0,
                                      fixture.publication_stream(0),
                                      fixture.gpu(0).get_default_allocator(),
                                      host});
  };
  auto const read_gpu0 = [&] {
    std::vector<std::byte> out(bytes);
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{0}};
    REQUIRE(cudaMemcpyAsync(out.data(),
                            buf0.data(),
                            bytes,
                            cudaMemcpyDeviceToHost,
                            fixture.publication_stream(0).get()) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(fixture.publication_stream(0).get()) == cudaSuccess);
    return out;
  };
  auto const read_gpu1 = [&] {
    std::vector<std::byte> out(bytes);
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{1}};
    REQUIRE(cudaMemcpyAsync(out.data(), buf1.data(), bytes, cudaMemcpyDeviceToHost, peer_stream) ==
            cudaSuccess);
    REQUIRE(cudaStreamSynchronize(peer_stream) == cudaSuccess);
    return out;
  };

  // Warm up runtime state before enqueuing behind a stream_gate.
  {
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{0}};
    REQUIRE(cudaMemcpyAsync(buf0.data(),
                            final_source.data(),
                            bytes,
                            cudaMemcpyHostToDevice,
                            fixture.publication_stream(0).get()) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(fixture.publication_stream(0).get()) == cudaSuccess);
  }
  {
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{1}};
    REQUIRE(cudaMemsetAsync(buf1.data(), 0, bytes, peer_stream) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(peer_stream) == cudaSuccess);
  }
  REQUIRE(call_unite());
  REQUIRE(read_gpu0() == final_source);
  REQUIRE(read_gpu1() == final_source);

  // Seed GPU 0 with stale bytes and GPU 1 with zeros, then gate GPU 0's pending write of
  // `final_source` on its nonblocking member stream.
  {
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{0}};
    REQUIRE(cudaMemcpyAsync(buf0.data(),
                            stale_source.data(),
                            bytes,
                            cudaMemcpyHostToDevice,
                            fixture.publication_stream(0).get()) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(fixture.publication_stream(0).get()) == cudaSuccess);
  }
  {
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{1}};
    REQUIRE(cudaMemsetAsync(buf1.data(), 0, bytes, peer_stream) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(peer_stream) == cudaSuccess);
  }

  auto const baseline    = fixture.allocated_bytes();
  auto const host_before = host->get_total_allocated_bytes();

  std::optional<sirius::test::stream_gate> gate;
  {
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{0}};
    gate.emplace(fixture.publication_stream(0));
    REQUIRE(cudaMemcpyAsync(buf0.data(),
                            final_source.data(),
                            bytes,
                            cudaMemcpyHostToDevice,
                            fixture.publication_stream(0).get()) == cudaSuccess);
  }

  std::atomic<bool> fault_fired{false};
  std::atomic<bool> unite_finished{false};
  auto releaser = std::async(std::launch::async, [&] {
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    while (!fault_fired.load(std::memory_order_acquire) &&
           !unite_finished.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds{2});
    }
    if (unite_finished.load(std::memory_order_acquire)) { return false; }
    std::this_thread::sleep_for(std::chrono::milliseconds{40});
    bool const waited_on_gate = !unite_finished.load(std::memory_order_acquire);
    gate->open();
    return waited_on_gate;
  });

  struct gate_unblocker {
    std::atomic<bool>& finished;
    std::optional<sirius::test::stream_gate>& gate;
    ~gate_unblocker() noexcept
    {
      finished.store(true, std::memory_order_release);
      if (gate) { gate->open(); }
    }
  };

  int device_at_wait    = -1;
  int device_at_fault   = -1;
  bool peer_copy_called = false;
  bool threw_cuda_error = false;
  cudaError_t cuda_code = cudaSuccess;
  bool joined           = false;
  {
    gate_unblocker const unblock{unite_finished, gate};
    std::optional<fault> injection;
    auto const arm_copy_observer = [&] {
      (void)cudaGetDevice(&device_at_fault);
      fault_fired.store(true, std::memory_order_release);
      injection->rearm(fault::copy_peer, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, [&] {
        peer_copy_called = true;
      });
    };
    injection.emplace(
      fault::record_event, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, [&] {
        if (!fail_at_copy) {
          injection->rearm(fault::select_device,
                           cudaErrorInvalidValue,
                           0,
                           nullptr,
                           std::chrono::milliseconds{},
                           arm_copy_observer);
        } else {
          injection->rearm(
            fault::wait_event, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, [&] {
              (void)cudaGetDevice(&device_at_wait);
              // Skip the wait guard's destructor restoring GPU 0, then fail the peer copy's
              // `cudaSetDevice(1)`.
              injection->rearm(fault::select_device,
                               cudaErrorInvalidValue,
                               1,
                               nullptr,
                               std::chrono::milliseconds{},
                               arm_copy_observer);
            });
        }
      });
    try {
      (void)call_unite();
    } catch (sirius::op::detail::accumulation_cuda_error const& error) {
      threw_cuda_error = true;
      cuda_code        = error.code();
    }
    joined = injection->all_submitted_streams_joined() && !injection->invalid_join();
  }

  CHECK(fault_fired.load(std::memory_order_acquire));
  CHECK(releaser.get());
  CHECK(threw_cuda_error);
  CHECK(cuda_code == cudaErrorInvalidValue);
  CHECK(joined);
  if (fail_at_copy) { CHECK(device_at_wait == 1); }
  CHECK(device_at_fault == 0);
  CHECK_FALSE(peer_copy_called);
  CHECK_FALSE(gate->timed_out());
  CHECK(gate->passed());
  int device_after_failure = -1;
  CHECK(cudaGetDevice(&device_after_failure) == cudaSuccess);
  CHECK(device_after_failure == 0);
  CHECK(fixture.allocated_bytes() == baseline);
  CHECK(host->get_total_allocated_bytes() == host_before);
  CHECK(read_gpu0() == final_source);
  CHECK(read_gpu1() == zero_bytes);

  auto const retry = call_unite();
  REQUIRE(retry);
  CHECK(read_gpu0() == final_source);
  CHECK(read_gpu1() == final_source);
}

TEST_CASE("a refused unite submits zero transfers and leaves every member unchanged before retry",
          "[dynamic_filter][unite][cuda_status_fault][multi_gpu]")
{
  if (acc::visible_gpus() < 2) {
    WARN("test needs 2 GPUs; skipping");
    return;
  }
  auto const mask      = GENERATE(0b10U, 0b11U);
  auto const operation = GENERATE(fault::enqueue_copy_batch,
                                  fault::copy_peer,
                                  fault::launch_kernel,
                                  fault::record_event,
                                  fault::wait_event,
                                  fault::synchronize_stream);
  CAPTURE(mask, static_cast<int>(operation));

  acc::fixture fixture({.devices = 2});
  constexpr std::size_t chunk = 256 * kib;
  std::vector<std::uint8_t> const separate{0, 1};
  ut::gpu_arrays data{fixture, {{2 * chunk + 32, chunk}}, 8};
  auto* const host         = data.host(0);
  auto const block         = host->get_block_size();
  auto const slot          = (chunk + block - 1) / block * block;
  auto const minimum_slots = mask == 0b10U ? std::size_t{1} : std::size_t{2};
  auto const want          = data.expected(mask);
  auto const baseline      = fixture.allocated_bytes();
  data.reset(mask);

  {
    auto const reserved = host->reserve_upto(host->get_available_memory());
    REQUIRE(reserved);
    auto const taken =
      host->allocate_multiple_blocks(host->get_available_memory() - (minimum_slots * slot - block));
    auto const host_before = host->get_total_allocated_bytes();

    sirius::test::cuda_transfer_observation obs{};
    bool consumed                = false;
    std::size_t observed_streams = 0;
    std::optional<union_report> report;
    {
      sirius::test::scoped_cuda_transfer_observer observer{*host};
      fault injection{operation, cudaErrorInvalidValue};
      report           = data.unite(separate, mask, 0);
      consumed         = injection.consumed();
      observed_streams = injection.observed_stream_count();
      obs              = observer.snapshot();
    }
    REQUIRE_FALSE(report);
    CHECK_FALSE(consumed);
    CHECK(observed_streams == 0);
    CHECK(obs.batch_submissions == 0);
    CHECK(obs.synchronizations == 0);
    CHECK(host->get_total_allocated_bytes() == host_before);
    CHECK(fixture.allocated_bytes() == baseline);
    CHECK(data.initial_difference(mask) == "");
  }

  auto const retry = data.unite(separate, mask, 0);
  REQUIRE(retry);
  CHECK(data.difference(want) == "");
}

TEST_CASE(
  "zero-scratch GPU kernel failures on refused scratch and tiny payloads join cleanly and retry "
  "to exact union",
  "[dynamic_filter][unite][cuda_status_fault][multi_gpu]")
{
  if (acc::visible_gpus() < 4) {
    WARN("test needs 4 GPUs; skipping");
    return;
  }
  acc::fixture fixture({.devices = 4});
  auto const real = ut::real_islands(fixture);
  if (real.size() < 4 || real[0] != real[1] || real[2] != real[3]) {
    WARN("test needs peer access within {0,1} and {2,3}; skipping");
    return;
  }
  std::vector<std::uint8_t> const pairs{0, 0, 1, 1};
  auto const operation = GENERATE(fault::launch_kernel, fault::enqueue_copy_batch);

  SECTION("refused scratch on root and GPU 2 exercises zero-scratch Stage 1 and Stage 2 kernels")
  {
    ut::gpu_arrays data{
      fixture, {{2 * 256 * kib + 32, 256 * kib}, {2 * 256 * kib + 32, 256 * kib}}, 0xFA01};
    auto const want  = data.expected(0b1111);
    auto* const host = data.host(0);
    for (std::size_t call = 0;; ++call) {
      CAPTURE(static_cast<int>(operation), call);
      REQUIRE(call <= 200);
      data.reset(0b1111);
      auto const baseline    = fixture.allocated_bytes();
      auto const host_before = host->get_total_allocated_bytes();
      bool threw_cuda_error  = false;
      bool consumed          = false;
      bool joined            = false;
      std::optional<union_report> report;
      {
        auto refusing_task = data.acquire_refusing_root_scratch(0);
        REQUIRE(refusing_task);
        auto const hog = fixture.gpu(2).make_reservation_or_null(fixture.reservable(2));
        REQUIRE(hog);
        fault injection{operation, cudaErrorInvalidValue, call};
        try {
          report = data.unite(pairs, 0b1111, 0);
        } catch (sirius::op::detail::accumulation_cuda_error const&) {
          threw_cuda_error = true;
        }
        consumed = injection.consumed();
        joined   = injection.all_submitted_streams_joined() && !injection.invalid_join();
      }
      if (!consumed) {
        REQUIRE(report);
        CHECK(report->degraded);
        CHECK(report->islands == 2);
        CHECK(report->device_scratch_bytes[0] == 0);
        CHECK(report->device_scratch_bytes[2] == 0);
        CHECK(data.difference(want) == "");
        break;
      }
      CHECK(threw_cuda_error);
      CHECK(joined);
      CHECK(data.member_streams_idle());
      CHECK(fixture.allocated_bytes() == baseline);
      CHECK(host->get_total_allocated_bytes() == host_before);

      auto const retry = data.unite(pairs, 0b1111, 0);
      REQUIRE(retry);
      CHECK(data.difference(want) == "");
    }
  }

  SECTION(
    "tiny 64 KiB payload exercises zero-scratch Stage 1 and Stage 2 kernels without degradation")
  {
    ut::gpu_arrays data{fixture, {{64 * kib, 64 * kib}}, 0xFA02};
    auto const want  = data.expected(0b1111);
    auto* const host = data.host(0);
    for (std::size_t call = 0;; ++call) {
      CAPTURE(static_cast<int>(operation), call);
      REQUIRE(call <= 50);
      data.reset(0b1111);
      auto const baseline    = fixture.allocated_bytes();
      auto const host_before = host->get_total_allocated_bytes();
      bool threw_cuda_error  = false;
      bool consumed          = false;
      bool joined            = false;
      std::optional<union_report> report;
      {
        fault injection{operation, cudaErrorInvalidValue, call};
        try {
          report = data.unite(pairs, 0b1111, 0);
        } catch (sirius::op::detail::accumulation_cuda_error const&) {
          threw_cuda_error = true;
        }
        consumed = injection.consumed();
        joined   = injection.all_submitted_streams_joined() && !injection.invalid_join();
      }
      if (!consumed) {
        REQUIRE(report);
        CHECK_FALSE(report->degraded);
        CHECK(report->islands == 2);
        CHECK(report->device_scratch_bytes == std::vector<std::size_t>{0, 0, 0, 0});
        CHECK(data.difference(want) == "");
        break;
      }
      CHECK(threw_cuda_error);
      CHECK(joined);
      CHECK(data.member_streams_idle());
      CHECK(fixture.allocated_bytes() == baseline);
      CHECK(host->get_total_allocated_bytes() == host_before);

      auto const retry = data.unite(pairs, 0b1111, 0);
      REQUIRE(retry);
      CHECK(data.difference(want) == "");
    }
  }
}

TEST_CASE("SOLE_CONTRIBUTOR_BROADCAST joins cleanly on CUDA faults and quarantines unjoined work",
          "[dynamic_filter][unite][cuda_status_fault][multi_gpu]")
{
  bool const is_child = is_unjoined_child_process();
  if (auto const visible = acc::visible_gpus(); visible < 4) {
    if (is_child) {
      std::cerr << "FAIL: isolated child expected 4 visible GPUs, found " << visible << '\n';
      std::fflush(stderr);
      std::_Exit(1);
    }
    WARN("test needs 4 GPUs; skipping");
    return;
  }

  std::vector<std::uint8_t> const pairs{0, 0, 1, 1};

  if (!is_child) {
    acc::fixture fixture({.devices = 4});
    auto const real = ut::real_islands(fixture);
    if (real.size() < 4 || real[0] != real[1] || real[2] != real[3]) {
      WARN("test needs peer access within {0,1} and {2,3}; skipping");
      return;
    }

    // 5 chunks (odd!) across two arrays so SOLE_CONTRIBUTOR_BROADCAST exercises window wrap-around
    // and multi-array coverage with a non-root sole contributor (GPU 1, mask 0b0010).
    constexpr std::size_t chunk = 256 * kib;
    constexpr unsigned mask     = 0b0010U;
    ut::gpu_arrays data{fixture, {{3 * chunk, chunk}, {chunk + 32, chunk}}, 0x59A5};
    auto* const host = data.host(0);
    auto const want  = data.expected(mask);

    // Exhaustive single-call fault injection + retry idempotence on SOLE_CONTRIBUTOR_BROADCAST.
    auto const operation =
      GENERATE(fault::copy_peer, fault::enqueue_copy_batch, fault::launch_kernel);

    // Verify zero Stage 1 P2P and zero OR kernels once per relevant operation: on {0,0,1,1} with
    // 5 chunks and sole contributor GPU 1, local peer GPU 0 receives via H2D (0 local P2P) and
    // remote leader GPU 2 fans out via P2P to GPU 3 (exactly 5 P2P copies total, 0 kernels).
    if (operation == fault::copy_peer) {
      data.reset(mask);
      std::size_t peer_copies = 0;
      {
        std::optional<fault> peer_counter;
        std::function<void()> count_peer;
        count_peer = [&] {
          ++peer_copies;
          peer_counter->rearm(
            fault::copy_peer, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, count_peer);
        };
        peer_counter.emplace(
          fault::copy_peer, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, count_peer);
        auto const report = data.unite(pairs, mask, 0);
        REQUIRE(report);
        CHECK_FALSE(report->degraded);
        CHECK(report->host_inputs == 1);
        CHECK(report->device_scratch_bytes == std::vector<std::size_t>{0, 0, 0, 0});
        CHECK(data.difference(want) == "");
      }
      CHECK(peer_copies == 5);
    } else if (operation == fault::launch_kernel) {
      data.reset(mask);
      std::size_t kernel_launches = 0;
      {
        std::optional<fault> kernel_counter;
        std::function<void()> count_kernel;
        count_kernel = [&] {
          ++kernel_launches;
          kernel_counter->rearm(fault::launch_kernel,
                                cudaSuccess,
                                0,
                                nullptr,
                                std::chrono::milliseconds{},
                                count_kernel);
        };
        kernel_counter.emplace(
          fault::launch_kernel, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, count_kernel);
        auto const report = data.unite(pairs, mask, 0);
        REQUIRE(report);
        CHECK(data.difference(want) == "");
      }
      CHECK(kernel_launches == 0);
    }
    for (std::size_t call = 0;; ++call) {
      CAPTURE(static_cast<int>(operation), call);
      REQUIRE(call <= 200);
      data.reset(mask);
      auto const baseline    = fixture.allocated_bytes();
      auto const host_before = host->get_total_allocated_bytes();
      bool threw_cuda_error  = false;
      bool consumed          = false;
      bool joined            = false;
      std::optional<union_report> report;
      {
        fault injection{operation, cudaErrorInvalidValue, call};
        try {
          report = data.unite(pairs, mask, 0);
        } catch (sirius::op::detail::accumulation_cuda_error const&) {
          threw_cuda_error = true;
        }
        consumed = injection.consumed();
        joined   = injection.all_submitted_streams_joined() && !injection.invalid_join();
      }
      if (!consumed) {
        REQUIRE(report);
        CHECK_FALSE(report->degraded);
        CHECK(report->islands == 2);
        CHECK(report->host_inputs == 1);
        CHECK(report->device_scratch_bytes == std::vector<std::size_t>{0, 0, 0, 0});
        CHECK(data.difference(want) == "");
        break;
      }
      CHECK(threw_cuda_error);
      CHECK(joined);
      CHECK(data.member_streams_idle());
      CHECK(fixture.allocated_bytes() == baseline);
      CHECK(host->get_total_allocated_bytes() == host_before);

      auto const retry = data.unite(pairs, mask, 0);
      REQUIRE(retry);
      CHECK(data.difference(want) == "");
    }

    // Isolated-child unjoined_gpu_work quarantine check for SOLE_CONTRIBUTOR_BROADCAST (once).
    if (operation == fault::enqueue_copy_batch) {
      auto const child = run_isolated_fault_child(Catch::getResultCapture().getCurrentTestName());
      INFO(child.output);
      REQUIRE_FALSE(child.timed_out);
      REQUIRE(child.signal == -1);
      REQUIRE(child.exit_code == 0);
    }
    return;
  }

  // Isolated child: gate the first host copy batch on SOLE_CONTRIBUTOR_BROADCAST (0b0001), fail
  // the immediate next record_event on the download stream, and fail cleanup synchronization on
  // that gated stream so unite throws sirius::unjoined_gpu_work and retains the pinned host window
  // with zero device scratch.
  std::optional<sirius::test::stream_gate> gate;
  bool ok           = true;
  auto const expect = [&](bool condition, char const* what) {
    if (!condition) {
      std::cerr << "FAIL: " << what << '\n';
      ok = false;
    }
  };
  try {
    constexpr unsigned mask = 0b0001U;
    acc::fixture fixture({.devices = 4});
    auto const real = ut::real_islands(fixture);
    if (real.size() < 4 || real[0] != real[1] || real[2] != real[3]) { std::_Exit(0); }

    constexpr std::size_t chunk = 256 * kib;
    ut::gpu_arrays data{fixture, {{6 * chunk, chunk}}, 0x59A6};
    auto const want = data.expected(mask);
    data.reset(mask);
    expect(data.unite(pairs, mask, 0).has_value(), "warmup SOLE_CONTRIBUTOR_BROADCAST succeeded");
    expect(data.difference(want).empty(), "warmup SOLE_CONTRIBUTOR_BROADCAST exact");

    auto* const host       = data.host(0);
    auto const baseline    = fixture.allocated_bytes();
    auto const host_before = host->get_total_allocated_bytes();
    std::array<std::size_t, 4> active_before{};
    for (int g = 0; g < 4; ++g) {
      active_before[g] = fixture.allocator(g).get_active_reservation_count();
    }

    data.reset(mask);
    cudaStream_t blocked_stream = nullptr;
    bool record_event_failed    = false;
    bool cleanup_fault_fired    = false;
    bool threw_unjoined         = false;
    bool nested_cuda_error      = false;

    {
      std::optional<fault> injection;
      injection.emplace(
        fault::enqueue_copy_batch, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, [&] {
          blocked_stream = injection->matched_stream();
          try {
            rmm::cuda_set_device_raii guard{rmm::cuda_device_id{0}};
            gate.emplace(::cuda::stream_ref{blocked_stream});
          } catch (...) {
          }
          // Fail the immediate next event record on the download stream so no downstream upload
          // stream ever waits behind the gated download stream during failure cleanup.
          injection->rearm(fault::record_event,
                           cudaErrorInvalidValue,
                           0,
                           nullptr,
                           std::chrono::milliseconds{},
                           [&] {
                             record_event_failed = true;
                             injection->rearm(fault::synchronize_stream_unjoined,
                                              cudaErrorInvalidValue,
                                              0,
                                              blocked_stream,
                                              std::chrono::milliseconds{},
                                              [&] { cleanup_fault_fired = true; });
                           });
        });

      try {
        (void)data.unite(pairs, mask, 0);
      } catch (sirius::unjoined_gpu_work const& error) {
        threw_unjoined = true;
        try {
          std::rethrow_if_nested(error);
        } catch (sirius::op::detail::accumulation_cuda_error const& nested) {
          nested_cuda_error = nested.code() == cudaErrorInvalidValue;
        } catch (...) {
        }
      }
      expect(injection->consumed(), "SOLE_CONTRIBUTOR_BROADCAST unjoined fault consumed");
    }

    auto const after_bytes = fixture.allocated_bytes();
    auto const host_after  = host->get_total_allocated_bytes();
    if (gate) { gate->open(); }
    if (blocked_stream != nullptr) {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{0}};
      (void)cudaStreamSynchronize(blocked_stream);
    }

    expect(gate.has_value() && !gate->timed_out(), "stream_gate healthy");
    expect(record_event_failed, "post-download record_event failure fired");
    expect(cleanup_fault_fired, "cleanup synchronize_stream_unjoined fired on blocked stream");
    expect(threw_unjoined, "SOLE_CONTRIBUTOR_BROADCAST threw sirius::unjoined_gpu_work");
    expect(nested_cuda_error, "unjoined_gpu_work nested accumulation_cuda_error");
    expect(host_after > host_before, "pinned host window retained on quarantine");
    expect(after_bytes == baseline, "SOLE_CONTRIBUTOR_BROADCAST holds zero device scratch");
    for (int g = 1; g < 4; ++g) {
      expect(fixture.allocator(g).get_active_reservation_count() == active_before[g],
             "non-root reservation detached cleanly");
    }
  } catch (std::exception const& error) {
    if (gate) { gate->open(); }
    std::cerr << "FAIL: SOLE_CONTRIBUTOR_BROADCAST child threw: " << error.what() << '\n';
    ok = false;
  }
  std::fflush(stdout);
  std::fflush(stderr);
  std::_Exit(ok ? 0 : 1);
}

TEST_CASE("runtime_event_pool retries transient device-selection failures and preserves ownership",
          "[runtime_event_pool][cuda_status_fault][multi_gpu]")
{
  if (acc::visible_gpus() < 2) {
    WARN("test needs 2 GPUs; skipping");
    return;
  }
  acc::fixture fixture({.devices = 2});
  auto const& space1 = fixture.gpu(1);

  int original_device = -1;
  REQUIRE(cudaGetDevice(&original_device) == cudaSuccess);

  // 1. Cached event during pool teardown:
  //    (a) A single transient select_device failure retries and destroys the event immediately.
  {
    REQUIRE(cudaSetDevice(0) == cudaSuccess);
    auto reg = sirius::memory::runtime_event_pool::install(space1);
    {
      auto lease = sirius::memory::runtime_event_pool::acquire(space1);
      REQUIRE(static_cast<bool>(lease));
    }
    std::size_t destroy_attempts = 0;
    {
      std::optional<fault> injection;
      injection.emplace(
        fault::select_device, cudaErrorInvalidDevice, 0, nullptr, std::chrono::milliseconds{}, [&] {
          injection->rearm(
            fault::destroy_event, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, [&] {
              ++destroy_attempts;
            });
        });
      reg.reset();
      CHECK(injection->consumed());
    }
    CHECK(destroy_attempts == 1);
    CHECK(cudaGetLastError() == cudaSuccess);
    int current = -1;
    REQUIRE(cudaGetDevice(&current) == cudaSuccess);
    CHECK(current == 0);
  }

  //    (b) Persistent select_device failures retain ownership of cached handles for a subsequent
  //        reset retry.
  {
    REQUIRE(cudaSetDevice(0) == cudaSuccess);
    auto reg               = sirius::memory::runtime_event_pool::install(space1);
    cudaEvent_t raw_handle = nullptr;
    {
      auto lease = sirius::memory::runtime_event_pool::acquire(space1);
      REQUIRE(static_cast<bool>(lease));
      raw_handle = lease.get();
      REQUIRE(raw_handle != nullptr);
    }
    {
      std::optional<fault> injection;
      injection.emplace(
        fault::select_device, cudaErrorInvalidDevice, 0, nullptr, std::chrono::milliseconds{}, [&] {
          injection->rearm(fault::select_device, cudaErrorInvalidDevice, 0);
        });
      reg.reset();
      CHECK(injection->consumed());
    }
    CHECK(cudaGetLastError() == cudaSuccess);
    {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{1}};
      CHECK(cudaEventQuery(raw_handle) == cudaSuccess);
    }

    // Second reset succeeds and destroys the retained event handle.
    REQUIRE(cudaSetDevice(0) == cudaSuccess);
    std::size_t destroy_attempts = 0;
    {
      fault observer{
        fault::destroy_event, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, [&] {
          ++destroy_attempts;
        }};
      reg.reset();
      CHECK(observer.consumed());
    }
    CHECK(destroy_attempts == 1);
    CHECK(cudaGetLastError() == cudaSuccess);
    int current = -1;
    REQUIRE(cudaGetDevice(&current) == cudaSuccess);
    CHECK(current == 0);

    // Third reset is a no-op because the pool was drained and released on the retry.
    {
      fault injection{fault::select_device, cudaErrorInvalidDevice, 0};
      reg.reset();
      CHECK_FALSE(injection.consumed());
    }
  }

  // 2. Unpooled event: a single transient select_device failure retries and destroys the event.
  {
    REQUIRE(cudaSetDevice(0) == cudaSuccess);
    auto lease = sirius::memory::runtime_event_pool::acquire(space1);
    REQUIRE(static_cast<bool>(lease));
    std::size_t destroy_attempts = 0;
    {
      std::optional<fault> injection;
      injection.emplace(
        fault::select_device, cudaErrorInvalidDevice, 0, nullptr, std::chrono::milliseconds{}, [&] {
          injection->rearm(
            fault::destroy_event, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, [&] {
              ++destroy_attempts;
            });
        });
      lease.reset();
      CHECK(injection->consumed());
    }
    CHECK(destroy_attempts == 1);
    CHECK(cudaGetLastError() == cudaSuccess);
    int current = -1;
    REQUIRE(cudaGetDevice(&current) == cudaSuccess);
    CHECK(current == 0);
  }

  // 3. Excess event returned to a full pool:
  //    (a) A single transient select_device failure retries and destroys the excess event.
  //    (b) Persistent select_device failures retain the excess event in pending_destroy_ so the
  //        subsequent pool drain destroys all max_cached_events + 1 handles.
  {
    constexpr auto cap = sirius::memory::runtime_event_pool::max_cached_events;
    REQUIRE(cudaSetDevice(0) == cudaSuccess);
    auto reg = sirius::memory::runtime_event_pool::install(space1);

    std::vector<sirius::memory::runtime_event_pool::lease> leases;
    leases.reserve(cap + 2);
    for (std::size_t i = 0; i < cap + 2; ++i) {
      leases.push_back(sirius::memory::runtime_event_pool::acquire(space1));
    }
    // Fill the pool to max_cached_events.
    for (std::size_t i = 0; i < cap; ++i) {
      leases[i].reset();
    }

    // (a) Transient failure on excess return #1 -> immediate retry succeeds.
    REQUIRE(cudaSetDevice(0) == cudaSuccess);
    std::size_t excess_destroy_attempts = 0;
    {
      std::optional<fault> injection;
      injection.emplace(
        fault::select_device, cudaErrorInvalidDevice, 0, nullptr, std::chrono::milliseconds{}, [&] {
          injection->rearm(
            fault::destroy_event, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, [&] {
              ++excess_destroy_attempts;
            });
        });
      leases[cap].reset();
      CHECK(injection->consumed());
    }
    CHECK(excess_destroy_attempts == 1);
    CHECK(cudaGetLastError() == cudaSuccess);
    int current = -1;
    REQUIRE(cudaGetDevice(&current) == cudaSuccess);
    CHECK(current == 0);

    // (b) Persistent failure on excess return #2 -> handle retained in pending_destroy_ and
    //     destroyed when the pool drains.
    cudaEvent_t const retained_excess = leases[cap + 1].get();
    REQUIRE(retained_excess != nullptr);
    {
      std::optional<fault> injection;
      injection.emplace(
        fault::select_device, cudaErrorInvalidDevice, 0, nullptr, std::chrono::milliseconds{}, [&] {
          injection->rearm(fault::select_device, cudaErrorInvalidDevice, 0);
        });
      leases[cap + 1].reset();
      CHECK(injection->consumed());
    }
    CHECK(cudaGetLastError() == cudaSuccess);
    {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{1}};
      CHECK(cudaEventQuery(retained_excess) == cudaSuccess);
    }

    REQUIRE(cudaSetDevice(0) == cudaSuccess);
    std::size_t drain_destroys = 0;
    {
      std::optional<fault> observer;
      std::function<void()> count_destroy;
      count_destroy = [&] {
        ++drain_destroys;
        observer->rearm(fault::destroy_event,
                        cudaSuccess,
                        0,
                        nullptr,
                        std::chrono::milliseconds{},
                        count_destroy);
      };
      observer.emplace(
        fault::destroy_event, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, count_destroy);
      reg.reset();
    }
    CHECK(drain_destroys == cap + 1);
    CHECK(cudaGetLastError() == cudaSuccess);
    REQUIRE(cudaGetDevice(&current) == cudaSuccess);
    CHECK(current == 0);
  }

  REQUIRE(cudaSetDevice(original_device) == cudaSuccess);
}
