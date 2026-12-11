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

#include "op/dynamic_filter/detail/accumulated_bloom_builder.hpp"
#include "op/dynamic_filter/detail/union_transfer.hpp"
#include "unite_test_utils.hpp"
#include "utils/cuda_status_fault.hpp"

#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>
#include <cucascade/error.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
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
  bool refuse_root_scratch = false;  ///< Exercises degraded calling-thread host OR fallback
};

/// Every stage combination: reduce-scatter, cross-island GPU-OR, and all-gather together; the
/// cross-island GPU-OR alone; degraded host-OR fallback; and a single contributing island.
std::vector<participation> participations(std::span<std::uint8_t const> real)
{
  std::vector<participation> result{
    {"the machine's islands, all contribute, root 0", topology_kind::REAL, 0b1111, 0, false},
    {"the machine's islands, all contribute, root 3", topology_kind::REAL, 0b1111, 3, false},
    {"separate GPUs, all contribute", topology_kind::SEPARATE, 0b1111, 1, false},
    {"separate GPUs, degraded onto host OR", topology_kind::SEPARATE, 0b1111, 0, true},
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
enum class outcome { RETURNED, CUDA_ERROR_AFTER_JOIN, PREPARATION_ERROR, OTHER };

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
  // The harness fails only the next stream acquisition.
  std::size_t const last_call = operation == fault::acquire_stream ? 0 : 2000;
  for (auto const& entry : participations(real)) {
    auto const islands = resolve_islands(entry.topology, real);
    auto const want    = data.expected(entry.mask);
    auto* const host   = data.host(entry.root);
    // Fails the first call of the operation, then the second, until the unite makes fewer calls.
    for (std::size_t call = 0;; ++call) {
      CAPTURE(static_cast<int>(operation), entry.name, call);
      REQUIRE(call <= 2000);
      data.reset(entry.mask);
      auto const baseline    = fixture.allocated_bytes();
      auto const host_before = host->get_total_allocated_bytes();
      auto ended             = outcome::RETURNED;
      bool consumed          = false;
      bool joined            = false;
      std::optional<union_report> report;
      {
        auto refusing_task = entry.refuse_root_scratch
                               ? ut::acquire_refusing_root_scratch(fixture, entry.root)
                               : std::nullopt;
        std::optional<rmm::device_async_resource_ref> root_scratch;
        if (entry.refuse_root_scratch) {
          REQUIRE(refusing_task);
          root_scratch = refusing_task->allocator();
        }
        fault injection{operation, cudaErrorInvalidValue, call};
        try {
          report = data.unite(islands, entry.mask, entry.root, root_scratch);
        } catch (sirius::op::detail::accumulation_cuda_error const&) {
          ended = outcome::CUDA_ERROR_AFTER_JOIN;
        } catch (cucascade::cuda_error const&) {
          ended = outcome::PREPARATION_ERROR;
        } catch (rmm::cuda_error const&) {
          ended = outcome::PREPARATION_ERROR;
        } catch (std::exception const&) {
          ended = outcome::OTHER;
        }
        consumed = injection.consumed();
        joined   = injection.all_submitted_streams_joined() && !injection.invalid_join();
      }
      if (!consumed) {
        // The unite made no such call any more: it ran undisturbed.
        REQUIRE(ended == outcome::RETURNED);
        REQUIRE(report);
        CHECK(data.difference(want) == "");
        break;
      }
      CHECK(ended == (preparation ? outcome::PREPARATION_ERROR : outcome::CUDA_ERROR_AFTER_JOIN));
      CHECK(joined);
      CHECK(data.streams_idle());
      CHECK(fixture.allocated_bytes() == baseline);
      CHECK(host->get_total_allocated_bytes() == host_before);
      // Whatever the failed call left in the arrays, a second call completes the union.
      auto const again = data.unite(islands, entry.mask, entry.root);
      REQUIRE(again);
      CHECK(data.difference(want) == "");
      if (call == last_call) { break; }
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
  auto const operation =
    GENERATE(fault::copy_peer, fault::wait_event, fault::record_event, fault::enqueue_copy_batch);
  for (auto const& entry : participations(real)) {
    auto const islands = resolve_islands(entry.topology, real);
    auto const want    = data.expected(entry.mask);
    // Delays the first call of the operation, then the second, until the unite makes fewer calls.
    for (std::size_t call = 0;; ++call) {
      CAPTURE(static_cast<int>(operation), entry.name, call);
      REQUIRE(call <= 2000);
      data.reset(entry.mask);
      bool consumed = false;
      std::optional<union_report> report;
      {
        auto refusing_task = entry.refuse_root_scratch
                               ? ut::acquire_refusing_root_scratch(fixture, entry.root)
                               : std::nullopt;
        std::optional<rmm::device_async_resource_ref> root_scratch;
        if (entry.refuse_root_scratch) {
          REQUIRE(refusing_task);
          root_scratch = refusing_task->allocator();
        }
        fault injection{operation, cudaSuccess, call, nullptr, std::chrono::milliseconds{4}};
        report   = data.unite(islands, entry.mask, entry.root, root_scratch);
        consumed = injection.consumed();
      }
      REQUIRE(report);
      CHECK(data.streams_idle());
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
