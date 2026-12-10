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

#include <rmm/error.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>
#include <cucascade/error.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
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
