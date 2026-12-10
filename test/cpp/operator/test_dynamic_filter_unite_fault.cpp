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

#include "memory/host_or.hpp"
#include "op/dynamic_filter/detail/accumulated_bloom_builder.hpp"
#include "op/dynamic_filter/detail/union_transfer.hpp"
#include "unite_test_utils.hpp"
#include "utils/cuda_status_fault.hpp"

#include <rmm/error.hpp>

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

/// One way the four GPUs take part in a call.
struct participation {
  char const* name;
  bool separate;  ///< Every GPU in an island of its own instead of the machine's islands
  unsigned mask;
  std::size_t root;
};

/// Every stage combination: merge, host OR and fan-out together; the host OR alone; and a single
/// contributing island, whose chunks pass through the host without an OR.
std::vector<participation> participations()
{
  return {{"the machine's islands, all contribute, root 0", false, 0b1111, 0},
          {"the machine's islands, all contribute, root 3", false, 0b1111, 3},
          {"separate GPUs, all contribute", true, 0b1111, 1},
          {"the machine's islands, only the root's contributes", false, 0b0011, 0},
          {"the machine's islands, only the last GPU's contributes", false, 0b1100, 0},
          {"separate GPUs, one contributes", true, 0b0100, 0}};
}

/// How a call that met an injected failure ended.
enum class outcome { RETURNED, CUDA_ERROR_AFTER_JOIN, PREPARATION_ERROR, OTHER };

constexpr std::uint8_t separate_gpus[]{0, 1, 2, 3};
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
  sirius::memory::host_or_workers workers{4};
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
  for (auto const& entry : participations()) {
    std::span<std::uint8_t const> const islands =
      entry.separate ? std::span<std::uint8_t const>{separate_gpus} : real;
    auto const want  = data.expected(entry.mask);
    auto* const host = data.host(entry.root);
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
        fault injection{operation, cudaErrorInvalidValue, call};
        try {
          report = data.unite(islands, entry.mask, entry.root, &workers);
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
      auto const again = data.unite(islands, entry.mask, entry.root, &workers);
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
  sirius::memory::host_or_workers workers{4};
  auto const operation =
    GENERATE(fault::copy_peer, fault::wait_event, fault::record_event, fault::enqueue_copy_batch);
  for (auto const& entry : participations()) {
    std::span<std::uint8_t const> const islands =
      entry.separate ? std::span<std::uint8_t const>{separate_gpus} : real;
    auto const want = data.expected(entry.mask);
    // Delays the first call of the operation, then the second, until the unite makes fewer calls.
    for (std::size_t call = 0;; ++call) {
      CAPTURE(static_cast<int>(operation), entry.name, call);
      REQUIRE(call <= 2000);
      data.reset(entry.mask);
      bool consumed = false;
      std::optional<union_report> report;
      {
        fault injection{operation, cudaSuccess, call, nullptr, std::chrono::milliseconds{4}};
        report   = data.unite(islands, entry.mask, entry.root, &workers);
        consumed = injection.consumed();
      }
      REQUIRE(report);
      CHECK(data.streams_idle());
      CHECK(data.difference(want) == "");
      if (!consumed) { break; }
    }
  }
}
