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
#include "op/dynamic_filter/dynamic_filter_replica_reservation.hpp"
#include "unite_test_utils.hpp"

#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <new>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
namespace acc = sirius::test::accumulation;
namespace ut  = sirius::test::unite;
using sirius::op::detail::accumulation_invariant_error;
using sirius::op::detail::tracked_replica_allocation_bytes;
using sirius::op::detail::union_member;
using sirius::op::detail::union_report;
using sirius::op::detail::union_shape;

constexpr std::size_t kib = 1024;

bool lacks_gpus(std::size_t devices)
{
  if (static_cast<std::size_t>(acc::visible_gpus()) >= devices) { return false; }
  WARN("test needs " << devices << " GPUs; skipping");
  return true;
}

bool supports_pairs(std::span<std::uint8_t const> real)
{
  return real.size() >= 4 && real[0] == real[1] && real[2] == real[3];
}

/// Arrays of different sizes: empty ones first, in the middle and last; one chunk; 37 chunks of
/// one 16-byte word; short last chunks; and chunks of `largest_chunk` bytes, which set the slot
/// size of the whole call.
std::vector<union_shape> mixed_shapes(std::size_t largest_chunk)
{
  return {{0, 16},
          {16, 16},
          {16 * 37, 16},
          {4096 + 16, 4096},
          {0, 1024 * kib},
          {1024 * kib, 256 * kib},
          {48, 1024 * kib},
          {2 * largest_chunk + 48, largest_chunk},
          {0, 16}};
}

}  // namespace

TEST_CASE("unite is exact and obeys its workspace invariants for every grouping, mask and root",
          "[dynamic_filter][unite][multi_gpu]")
{
  auto const devices = GENERATE(std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{4});
  if (lacks_gpus(devices)) { return; }
  acc::fixture fixture({.devices = devices});
  auto const real = ut::real_islands(fixture);
  // A chunk of two and a half pinned blocks, so that one host slot spans three.
  auto const block = fixture.spaces[0]
                       .get_host_staging_space()
                       .get_memory_resource_of<cucascade::memory::Tier::HOST>()
                       ->get_block_size();
  auto const largest = std::min<std::size_t>(block * 5 / 2 / 16 * 16, 3 * 1024 * kib);
  ut::gpu_arrays data{fixture, mixed_shapes(largest), 0x5eed + devices};
  std::size_t calls = 0;
  for (auto const& islands : ut::refinements(real)) {
    auto const island_count = std::set<std::uint8_t>(islands.begin(), islands.end()).size();
    for (std::size_t root = 0; root < devices; ++root) {
      for (unsigned mask = 0; mask < (1U << devices); ++mask, ++calls) {
        CAPTURE(devices, ut::describe(islands), root, mask);
        auto* const host       = data.host(root);
        auto const host_before = host->get_total_allocated_bytes();
        auto const baseline    = fixture.allocated_bytes();
        // Every third mask finds the arrays already complete; the others find their content
        // still queued behind a pause.
        data.reset(mask, std::chrono::microseconds{(calls % 3) * 700});
        auto const report = data.unite(islands, mask, root);
        REQUIRE(report);
        bool const needs_host = ut::crosses_host(islands, mask, data.shapes());
        CHECK_FALSE(report->degraded);
        CHECK(report->islands == island_count);
        CHECK((report->host_inputs != 0) == needs_host);
        CHECK((report->window_chunks != 0) == needs_host);
        CHECK((report->host_window_bytes != 0) == needs_host);
        CHECK(report->host_or_ms == 0);
        CHECK(report->host_wait_ms == 0);
        CHECK(report->device_scratch_bytes.size() == devices);
        CHECK(data.member_streams_idle());
        CHECK(host->get_total_allocated_bytes() == host_before);
        CHECK(fixture.allocated_bytes() == baseline);
        CHECK(data.difference(data.expected(mask)) == "");
      }
    }
  }
}

TEST_CASE("unite is exact for arrays of no bytes, one word and odd chunk sizes",
          "[dynamic_filter][unite][multi_gpu]")
{
  if (lacks_gpus(2)) { return; }
  auto const devices = std::min<std::size_t>(4, static_cast<std::size_t>(acc::visible_gpus()));
  acc::fixture fixture({.devices = devices});
  auto const real   = ut::real_islands(fixture);
  auto const shapes = GENERATE(std::vector<union_shape>{},
                               std::vector<union_shape>{{0, 16}},
                               std::vector<union_shape>{{16, 16}},
                               std::vector<union_shape>{{16, 1024 * kib}},
                               std::vector<union_shape>{{32, 16}},
                               std::vector<union_shape>{{48, 16}},
                               std::vector<union_shape>{{0, 16}, {16, 32}, {0, 16}},
                               // Neither the chunk nor the array is a multiple of 64 bytes.
                               std::vector<union_shape>{{1024 * kib + 16, 512 * kib + 16}},
                               std::vector<union_shape>{{2048 * kib - 16, 300 * kib + 48}});
  ut::gpu_arrays data{fixture, shapes, 77};
  for (auto const& islands : ut::refinements(real)) {
    auto const island_count = std::set<std::uint8_t>(islands.begin(), islands.end()).size();
    for (std::size_t root = 0; root < devices; ++root) {
      for (unsigned mask = 0; mask < (1U << devices); ++mask) {
        CAPTURE(shapes.size(), ut::describe(islands), root, mask);
        data.reset(mask, std::chrono::microseconds{300});
        auto const report = data.unite(islands, mask, root);
        REQUIRE(report);
        bool const needs_host = ut::crosses_host(islands, mask, data.shapes());
        CHECK_FALSE(report->degraded);
        CHECK(report->islands == island_count);
        CHECK((report->host_inputs != 0) == needs_host);
        CHECK((report->host_window_bytes != 0) == needs_host);
        CHECK(data.member_streams_idle());
        CHECK(data.difference(data.expected(mask)) == "");
      }
    }
  }
}

TEST_CASE("the workspace of four GPUs in two pairs and of four separate GPUs, spelled out",
          "[dynamic_filter][unite][multi_gpu]")
{
  if (lacks_gpus(4)) { return; }
  acc::fixture fixture({.devices = 4});
  // Six chunks of 256 KiB across two arrays: every member of a pair owns 3 chunks (`buffers = 2`).
  constexpr std::size_t chunk = 256 * kib;
  ut::gpu_arrays data{fixture, {{3 * chunk, chunk}, {2 * chunk + 32, chunk}}, 5};
  auto const block   = data.host(0)->get_block_size();
  auto const slot    = (chunk + block - 1) / block * block;
  auto const scratch = [](std::size_t slots) {
    return tracked_replica_allocation_bytes(2 * slots * chunk);
  };
  struct expectation {
    std::vector<std::uint8_t> islands;
    unsigned mask;
    std::size_t root;
    std::uint8_t host_inputs;
    std::size_t window_slots;  // Pinned chunk slots per chunk in flight
    std::vector<std::size_t> device_scratch_bytes;
  };
  std::vector<std::uint8_t> const pairs{0, 0, 1, 1};
  std::vector<std::uint8_t> const separate{0, 1, 2, 3};
  std::vector<expectation> const expectations{
    // Both pairs reduce-scatter 1 source and GPU-OR 1 remote island: 1 shared scratch slot per GPU.
    {pairs, 0b1111, 0, 2, 2, {scratch(1), scratch(1), scratch(1), scratch(1)}},
    {pairs, 0b1111, 3, 2, 2, {scratch(1), scratch(1), scratch(1), scratch(1)}},
    // Only GPU 1 contributes: pair 0 copies directly without scratch; pair 1 uploads directly.
    {pairs, 0b0010, 0, 1, 1, {0, 0, 0, 0}},
    // Only GPU 3 contributes: pair 1 copies directly without scratch; pair 0 uploads directly.
    {pairs, 0b1000, 0, 1, 1, {0, 0, 0, 0}},
    // One contributor per pair: Stage 1 copies directly; Stage 2 GPU-OR (`R = 1`) needs 1 slot.
    {pairs, 0b0110, 0, 2, 2, {scratch(1), scratch(1), scratch(1), scratch(1)}},
    // Separate GPUs: each GPU ORs the 3 remote contributing islands (`R = 3`, 4 host input slots).
    {separate, 0b1111, 1, 4, 4, {scratch(3), scratch(3), scratch(3), scratch(3)}},
    // Separate GPUs, 2 contributors: contributors OR 1 remote (`R = 1`), non-contributors OR 2.
    {separate, 0b0101, 0, 2, 2, {scratch(1), scratch(2), scratch(1), scratch(2)}},
    // Separate GPUs, 1 contributor: non-contributors upload directly without scratch (`R = 0`).
    {separate, 0b0100, 0, 1, 1, {0, 0, 0, 0}}};
  auto const real = ut::real_islands(fixture);
  for (auto const& expected : expectations) {
    CAPTURE(ut::describe(expected.islands), expected.mask, expected.root);
    if (expected.islands == pairs && !supports_pairs(real)) {
      WARN("GPUs cannot form the pairs {0,1} and {2,3}; skipping pair workspace check");
      continue;
    }
    data.reset(expected.mask);
    auto const report          = data.unite(expected.islands, expected.mask, expected.root);
    auto const expected_window = static_cast<std::uint8_t>(expected.islands == pairs ? 4 : 2);
    REQUIRE(report);
    CHECK_FALSE(report->degraded);
    CHECK(report->islands == (expected.islands == pairs ? 2 : 4));
    CHECK(report->host_inputs == expected.host_inputs);
    CHECK(report->window_chunks == expected_window);
    CHECK(report->host_window_bytes == expected_window * expected.window_slots * slot);
    CHECK(report->device_scratch_bytes == expected.device_scratch_bytes);
    CHECK(data.difference(data.expected(expected.mask)) == "");
  }

  std::vector<std::uint8_t> const full{0, 0, 0, 0};
  if (real == full) {
    // Short-array check (`chunks < |I|`): 1 chunk > 256 KiB on a 4-GPU island owns chunk 0 on
    // root only.
    constexpr std::size_t non_tiny_chunk = 512 * kib;
    ut::gpu_arrays single_chunk{fixture, {{non_tiny_chunk, non_tiny_chunk}}, 6};
    single_chunk.reset(0b1111);
    auto const short_report = single_chunk.unite(full, 0b1111, 2);
    REQUIRE(short_report);
    CHECK_FALSE(short_report->degraded);
    CHECK(short_report->host_inputs == 0);
    CHECK(short_report->device_scratch_bytes ==
          std::vector<std::size_t>{0, 0, tracked_replica_allocation_bytes(3 * non_tiny_chunk), 0});
    CHECK(single_chunk.difference(single_chunk.expected(0b1111)) == "");

    // Single-contributor K = 1 broadcast (`{0, 0, 0, 0}`, `mask = 0b0001`): non-contributing chunk
    // owners copy directly from GPU 0 without scratch or host staging.
    data.reset(0b0001);
    auto const report = data.unite(full, 0b0001, 0);
    REQUIRE(report);
    CHECK_FALSE(report->degraded);
    CHECK(report->islands == 1);
    CHECK(report->host_inputs == 0);
    CHECK(report->host_window_bytes == 0);
    CHECK(report->device_scratch_bytes == std::vector<std::size_t>{0, 0, 0, 0});
    CHECK(data.difference(data.expected(0b0001)) == "");
  }
}

TEST_CASE("the workspace after device scratch is refused, spelled out",
          "[dynamic_filter][unite][multi_gpu]")
{
  if (lacks_gpus(4)) { return; }
  acc::fixture fixture({.devices = 4});
  auto const real = ut::real_islands(fixture);
  if (!supports_pairs(real)) {
    WARN("test needs peer access within {0,1} and {2,3}; skipping");
    return;
  }
  constexpr std::size_t chunk = 256 * kib;
  ut::gpu_arrays data{fixture, {{3 * chunk, chunk}, {2 * chunk + 32, chunk}}, 6};
  auto* const host    = data.host(0);
  auto const block    = host->get_block_size();
  auto const slot     = (chunk + block - 1) / block * block;
  auto const scratch1 = tracked_replica_allocation_bytes(2 * 1 * chunk);
  auto const scratch2 = tracked_replica_allocation_bytes(2 * 2 * chunk);
  auto const scratch3 = tracked_replica_allocation_bytes(2 * 3 * chunk);
  auto const want     = data.expected(0b1111);
  std::vector<std::uint8_t> const pairs{0, 0, 1, 1};
  std::vector<std::uint8_t> const separate{0, 1, 2, 3};

  auto const baseline    = fixture.allocated_bytes();
  auto const host_before = host->get_total_allocated_bytes();
  rmm::cuda_set_device_raii root_guard{rmm::cuda_device_id{0}};

  SECTION("mapped host keeps islands intact and switches only refused GPUs to zero-scratch kernels")
  {
    data.reset(0b1111);
    std::optional<union_report> report;
    std::uint8_t expected_islands   = 2;
    std::uint8_t expected_inputs    = 2;
    std::uint8_t expected_window    = 4;
    std::size_t expected_host_slots = 2;
    std::vector<std::size_t> scratch_bytes;

    SECTION("refused root scratch on pairs keeps both pairs intact")
    {
      auto refusing_task = data.acquire_refusing_root_scratch(0);
      REQUIRE(refusing_task);
      report        = data.unite(pairs, 0b1111, 0);
      scratch_bytes = {0, scratch1, scratch1, scratch1};
    }
    SECTION("refused non-root scratch lease on GPU 2 keeps both pairs intact")
    {
      auto const hog = fixture.gpu(2).make_reservation_or_null(fixture.reservable(2));
      REQUIRE(hog);
      report        = data.unite(pairs, 0b1111, 0);
      scratch_bytes = {scratch1, scratch1, 0, scratch1};
    }
    SECTION("refused root scratch on separate GPUs stays on zero-scratch GPU kernels")
    {
      auto refusing_task = data.acquire_refusing_root_scratch(0);
      REQUIRE(refusing_task);
      report              = data.unite(separate, 0b1111, 0);
      expected_islands    = 4;
      expected_inputs     = 4;
      expected_window     = 2;
      expected_host_slots = 4;
      scratch_bytes       = {0, scratch3, scratch3, scratch3};
    }
    SECTION("refused non-root scratch on mixed islands keeps islands intact")
    {
      auto const hog = fixture.gpu(2).make_reservation_or_null(fixture.reservable(2));
      REQUIRE(hog);
      report              = data.unite(std::vector<std::uint8_t>{0, 1, 2, 2}, 0b1111, 0);
      expected_islands    = 3;
      expected_inputs     = 3;
      expected_window     = 4;
      expected_host_slots = 3;
      scratch_bytes       = {scratch2, scratch2, 0, scratch2};
    }

    REQUIRE(report);
    CHECK(report->degraded);
    CHECK(report->islands == expected_islands);
    CHECK(report->host_inputs == expected_inputs);
    CHECK(report->window_chunks == expected_window);
    CHECK(report->host_window_bytes == expected_window * expected_host_slots * slot);
    CHECK(report->host_or_ms == 0);
    CHECK(report->device_scratch_bytes == scratch_bytes);
    CHECK(data.member_streams_idle());
    CHECK(host->get_total_allocated_bytes() == host_before);
    CHECK(fixture.allocated_bytes() == baseline);
    CHECK(data.difference(want) == "");
  }

  SECTION("unmapped host falls back cleanly to island split and host-side bitwise OR")
  {
    ut::unmapped_host_upstream_mr upstream{};
    constexpr std::size_t unmapped_block = 256 * kib;
    constexpr std::size_t pool_blocks    = 64;
    constexpr std::size_t capacity       = unmapped_block * pool_blocks;
    cucascade::memory::fixed_size_host_memory_resource unmapped_host{
      0, upstream, capacity, capacity, unmapped_block, pool_blocks, 1};
    auto const unmapped_slot   = (chunk + unmapped_block - 1) / unmapped_block * unmapped_block;
    auto const unmapped_before = unmapped_host.get_total_allocated_bytes();

    data.reset(0b1111);
    std::optional<union_report> report;
    std::uint8_t expected_islands   = 3;
    std::uint8_t expected_inputs    = 3;
    std::uint8_t expected_window    = 4;
    std::size_t expected_host_slots = 4;
    std::vector<std::size_t> scratch_bytes;

    SECTION("refused root scratch splits the root's pair onto host OR; other pair stays merged")
    {
      auto refusing_task = data.acquire_refusing_root_scratch(0);
      REQUIRE(refusing_task);
      report        = data.unite(pairs, 0b1111, 0, &unmapped_host);
      scratch_bytes = {0, 0, scratch1, scratch1};
    }
    SECTION("refused non-root scratch on separate GPUs combines on host with zero device scratch")
    {
      auto refusing_task = data.acquire_refusing_root_scratch(0);
      REQUIRE(refusing_task);
      report              = data.unite(separate, 0b1111, 0, &unmapped_host);
      expected_islands    = 4;
      expected_inputs     = 4;
      expected_window     = 2;
      expected_host_slots = 5;
      scratch_bytes       = {0, 0, 0, 0};
    }

    REQUIRE(report);
    CHECK(report->degraded);
    CHECK(report->islands == expected_islands);
    CHECK(report->host_inputs == expected_inputs);
    CHECK(report->window_chunks == expected_window);
    CHECK(report->host_window_bytes == expected_window * expected_host_slots * unmapped_slot);
    CHECK(report->host_or_ms >= 0);
    CHECK(report->device_scratch_bytes == scratch_bytes);
    CHECK(data.member_streams_idle());
    CHECK(unmapped_host.get_total_allocated_bytes() == unmapped_before);
    CHECK(fixture.allocated_bytes() == baseline);
    CHECK(data.difference(want) == "");
  }
}

TEST_CASE(
  "zero-scratch GPU kernels stay exact with refused scratch on 1, 2, or all 4 GPUs across masks "
  "and shapes",
  "[dynamic_filter][unite][multi_gpu]")
{
  if (lacks_gpus(4)) { return; }
  acc::fixture fixture({.devices = 4});
  auto const real = ut::real_islands(fixture);
  if (!supports_pairs(real)) {
    WARN("test needs peer access within {0,1} and {2,3}; skipping");
    return;
  }
  std::vector<std::uint8_t> const pairs{0, 0, 1, 1};
  std::vector<std::uint8_t> const separate{0, 1, 2, 3};
  // Includes multi-block (> 1 MiB) chunks to exercise multi-run mapped host slots and odd tails.
  constexpr std::size_t largest = 2560 * kib;
  ut::gpu_arrays data{fixture, mixed_shapes(largest), 0x705C};
  auto* const host       = data.host(0);
  auto const baseline    = fixture.allocated_bytes();
  auto const host_before = host->get_total_allocated_bytes();

  // Refusal masks: root only (0b0001), both members of pair 0 (0b0011), one per pair (0b0101),
  // and all 4 GPUs (0b1111).
  for (unsigned const refuse_mask : {0b0001U, 0b0011U, 0b0101U, 0b1111U}) {
    for (auto const& islands : {pairs, separate}) {
      for (unsigned const contrib_mask : {0b1111U, 0b1110U, 0b0101U, 0b0011U, 0b1100U, 0b0001U}) {
        CAPTURE(refuse_mask, ut::describe(islands), contrib_mask);
        data.reset(contrib_mask, std::chrono::microseconds{200});
        auto refusing_task =
          (refuse_mask & 1U) != 0 ? data.acquire_refusing_root_scratch(0) : std::nullopt;
        if ((refuse_mask & 1U) != 0) { REQUIRE(refusing_task); }
        std::vector<decltype(fixture.gpu(0).make_reservation_or_null(0))> hogs;
        for (int gpu = 1; gpu < 4; ++gpu) {
          if (((refuse_mask >> gpu) & 1U) == 0) { continue; }
          hogs.push_back(fixture.gpu(gpu).make_reservation_or_null(fixture.reservable(gpu)));
          REQUIRE(hogs.back());
        }
        auto const report = data.unite(islands, contrib_mask, 0);
        hogs.clear();
        refusing_task.reset();

        REQUIRE(report);
        auto const expected_islands = std::set<std::uint8_t>(islands.begin(), islands.end()).size();
        CHECK(report->islands == expected_islands);
        CHECK(report->host_or_ms == 0);
        for (std::size_t g = 0; g < 4; ++g) {
          if (((refuse_mask >> g) & 1U) != 0) { CHECK(report->device_scratch_bytes[g] == 0); }
        }
        CHECK(data.member_streams_idle());
        CHECK(host->get_total_allocated_bytes() == host_before);
        CHECK(fixture.allocated_bytes() == baseline);
        CHECK(data.difference(data.expected(contrib_mask)) == "");
      }
    }
  }
}

TEST_CASE("single-island refused scratch stays intact on zero-scratch Stage 1 without host memory",
          "[dynamic_filter][unite][multi_gpu]")
{
  if (lacks_gpus(2)) { return; }
  acc::fixture fixture({.devices = 2});
  auto const real = ut::real_islands(fixture);
  if (real.size() < 2 || real[0] != real[1]) {
    WARN("test needs peer access between GPU 0 and GPU 1; skipping");
    return;
  }
  constexpr std::size_t bytes = 1024 * kib;
  constexpr std::size_t chunk = 512 * kib;
  ut::gpu_arrays data{fixture, {{bytes, chunk}}, 0x511A};
  auto const baseline = fixture.allocated_bytes();
  data.reset(0b11);
  std::optional<union_report> report;
  {
    auto refusing_task = data.acquire_refusing_root_scratch(0);
    REQUIRE(refusing_task);
    auto const hog = fixture.gpu(1).make_reservation_or_null(fixture.reservable(1));
    REQUIRE(hog);
    report = data.unite(std::vector<std::uint8_t>{0, 0}, 0b11, 0);
  }
  REQUIRE(report);
  CHECK(report->degraded);
  CHECK(report->islands == 1);
  CHECK(report->host_inputs == 0);
  CHECK(report->host_window_bytes == 0);
  CHECK(report->device_scratch_bytes == std::vector<std::size_t>{0, 0});
  CHECK(data.member_streams_idle());
  CHECK(data.difference(data.expected(0b11)) == "");
  CHECK(fixture.allocated_bytes() == baseline);
}

TEST_CASE("tiny-payload zero-scratch fast path triggers strictly at <= 256 KiB on mapped host",
          "[dynamic_filter][unite][multi_gpu]")
{
  if (lacks_gpus(4)) { return; }
  acc::fixture fixture({.devices = 4});
  auto const real = ut::real_islands(fixture);
  if (!supports_pairs(real)) {
    WARN("test needs peer access within {0,1} and {2,3}; skipping");
    return;
  }
  std::vector<std::uint8_t> const pairs{0, 0, 1, 1};
  auto const baseline = fixture.allocated_bytes();

  SECTION("exact 256 KiB payload uses zero device scratch without degradation")
  {
    constexpr std::size_t bytes = 256 * kib;
    ut::gpu_arrays data{fixture, {{bytes, 128 * kib}}, 0x7101};
    auto const want = data.expected(0b1111);
    data.reset(0b1111);
    auto const report = data.unite(pairs, 0b1111, 0);
    REQUIRE(report);
    CHECK_FALSE(report->degraded);
    CHECK(report->islands == 2);
    CHECK(report->host_or_ms == 0);
    CHECK(report->device_scratch_bytes == std::vector<std::size_t>{0, 0, 0, 0});
    CHECK(data.member_streams_idle());
    CHECK(data.difference(want) == "");
  }

  SECTION("256 KiB + 16 B payload exceeds tiny threshold and allocates normal device scratch")
  {
    constexpr std::size_t chunk = 128 * kib;
    ut::gpu_arrays data{fixture, {{256 * kib + 16, chunk}}, 0x7102};
    auto const want = data.expected(0b1111);
    // 3 chunks across 2 members per pair: member 0 owns 2 chunks (double buffer), member 1 owns 1.
    auto const two_buf = tracked_replica_allocation_bytes(2 * chunk);
    auto const one_buf = tracked_replica_allocation_bytes(1 * chunk);
    data.reset(0b1111);
    auto const report = data.unite(pairs, 0b1111, 0);
    REQUIRE(report);
    CHECK_FALSE(report->degraded);
    CHECK(report->islands == 2);
    CHECK(report->host_or_ms == 0);
    CHECK(report->device_scratch_bytes ==
          std::vector<std::size_t>{two_buf, one_buf, two_buf, one_buf});
    CHECK(data.member_streams_idle());
    CHECK(data.difference(want) == "");
  }

  SECTION("tiny 256 KiB payload on unmapped host falls back to normal device scratch")
  {
    ut::unmapped_host_upstream_mr upstream{};
    constexpr std::size_t unmapped_block = 256 * kib;
    constexpr std::size_t pool_blocks    = 32;
    constexpr std::size_t capacity       = unmapped_block * pool_blocks;
    cucascade::memory::fixed_size_host_memory_resource unmapped_host{
      0, upstream, capacity, capacity, unmapped_block, pool_blocks, 1};
    auto const unmapped_before = unmapped_host.get_total_allocated_bytes();

    constexpr std::size_t chunk = 128 * kib;
    ut::gpu_arrays data{fixture, {{256 * kib, chunk}}, 0x7103};
    auto const want    = data.expected(0b1111);
    auto const one_buf = tracked_replica_allocation_bytes(chunk);
    data.reset(0b1111);
    auto const report = data.unite(pairs, 0b1111, 0, &unmapped_host);
    REQUIRE(report);
    CHECK_FALSE(report->degraded);
    CHECK(report->islands == 2);
    CHECK(report->host_or_ms == 0);
    CHECK(report->device_scratch_bytes ==
          std::vector<std::size_t>{one_buf, one_buf, one_buf, one_buf});
    CHECK(data.member_streams_idle());
    CHECK(unmapped_host.get_total_allocated_bytes() == unmapped_before);
    CHECK(data.difference(want) == "");
  }

  CHECK(fixture.allocated_bytes() == baseline);
}

TEST_CASE(
  "a pinned pool with room for one chunk slot holds one chunk in flight; with less unite "
  "refuses and a later call completes the union",
  "[dynamic_filter][unite][multi_gpu]")
{
  if (lacks_gpus(2)) { return; }
  bool const one_slot_fits = GENERATE(true, false);
  CAPTURE(one_slot_fits);
  acc::fixture fixture({.devices = 2});
  // Three chunks, so that two would be in flight. Only GPU 1 contributes, each GPU is an island:
  // its chunks pass through the host in one slot per chunk in flight.
  constexpr std::size_t chunk = 256 * kib;
  constexpr unsigned mask     = 0b10;
  std::vector<std::uint8_t> const separate{0, 1};
  ut::gpu_arrays data{fixture, {{2 * chunk + 32, chunk}}, 8};
  auto* const host    = data.host(0);
  auto const block    = host->get_block_size();
  auto const slot     = (chunk + block - 1) / block * block;
  auto const want     = data.expected(mask);
  auto const baseline = fixture.allocated_bytes();
  data.reset(mask);
  {
    auto const reserved = host->reserve_upto(host->get_available_memory());
    REQUIRE(reserved);
    auto const taken       = host->allocate_multiple_blocks(host->get_available_memory() -
                                                      (one_slot_fits ? slot : slot - block));
    auto const host_before = host->get_total_allocated_bytes();
    auto const report      = data.unite(separate, mask, 0);
    CHECK(host->get_total_allocated_bytes() == host_before);
    CHECK(fixture.allocated_bytes() == baseline);
    if (one_slot_fits) {
      REQUIRE(report);
      CHECK(report->degraded);
      CHECK(report->islands == 2);
      CHECK(report->host_inputs == 1);
      CHECK(report->window_chunks == 1);
      CHECK(report->host_window_bytes == slot);
      CHECK(report->device_scratch_bytes == std::vector<std::size_t>{0, 0});
      CHECK(data.member_streams_idle());
      CHECK(data.difference(want) == "");
      return;
    }
    REQUIRE_FALSE(report);
    CHECK(data.initial_difference(mask) == "");
  }
  // The refused call changed no array: with the pinned pool free again the union completes.
  auto const report = data.unite(separate, mask, 0);
  REQUIRE(report);
  CHECK_FALSE(report->degraded);
  CHECK(report->window_chunks == 2);
  CHECK(report->host_window_bytes == 2 * slot);
  CHECK(data.difference(want) == "");
}

TEST_CASE("unite stays exact when device scratch and pinned memory are refused together",
          "[dynamic_filter][unite][multi_gpu]")
{
  if (lacks_gpus(4)) { return; }
  acc::fixture fixture({.devices = 4});
  auto const real = ut::real_islands(fixture);
  if (!supports_pairs(real)) {
    WARN("test needs peer access within {0,1} and {2,3}; skipping");
    return;
  }
  std::vector<std::uint8_t> const pairs{0, 0, 1, 1};
  // Bit 0: the root's scratch; bit 1: the other pair's scratch leases; bit 2: the pinned pool has
  // room for five chunk slots only.
  auto const refuse             = GENERATE(range(0U, 8U));
  auto const root               = GENERATE(std::size_t{0}, std::size_t{3});
  constexpr std::size_t largest = 1536 * kib;
  ut::gpu_arrays data{fixture, mixed_shapes(largest), 4242};
  auto* const host      = data.host(root);
  auto const block      = host->get_block_size();
  auto const slot       = (largest + block - 1) / block * block;
  auto const root_pair  = root / 2;
  auto const other_pair = 1 - root_pair;
  for (unsigned mask : {0b1111U, 0b0101U, 0b1010U, 0b0110U, 0b0001U, 0b1000U, 0b1100U, 0b0011U}) {
    CAPTURE(refuse, root, mask);
    data.reset(mask, std::chrono::microseconds{500});
    auto const baseline = fixture.allocated_bytes();
    auto refusing_task =
      (refuse & 1U) != 0 ? data.acquire_refusing_root_scratch(root) : std::nullopt;
    if ((refuse & 1U) != 0) { REQUIRE(refusing_task); }
    std::optional<union_report> report;
    {
      std::vector<decltype(fixture.gpu(0).make_reservation_or_null(0))> hogs;
      if ((refuse & 2U) != 0) {
        for (auto const device : {2 * other_pair, 2 * other_pair + 1}) {
          auto const gpu = static_cast<int>(device);
          hogs.push_back(fixture.gpu(gpu).make_reservation_or_null(fixture.reservable(gpu)));
          REQUIRE(hogs.back());
        }
      }
      decltype(host->reserve_upto(0)) reserved{};
      decltype(host->allocate_multiple_blocks(0)) taken{};
      if ((refuse & 4U) != 0) {
        reserved = host->reserve_upto(host->get_available_memory());
        REQUIRE(reserved);
        taken = host->allocate_multiple_blocks(host->get_available_memory() - 5 * slot);
      }
      auto const host_before = host->get_total_allocated_bytes();
      report                 = data.unite(pairs, mask, root);
      CHECK(host->get_total_allocated_bytes() == host_before);
    }
    refusing_task.reset();
    REQUIRE(report);
    if (refuse == 0) { CHECK_FALSE(report->degraded); }
    if ((refuse & 1U) != 0) { CHECK(report->device_scratch_bytes[root] == 0); }
    if ((refuse & 2U) != 0) {
      CHECK(report->device_scratch_bytes[2 * other_pair] == 0);
      CHECK(report->device_scratch_bytes[2 * other_pair + 1] == 0);
    }
    if ((refuse & 4U) != 0) { CHECK(report->host_window_bytes <= 5 * slot); }
    CHECK(report->host_inputs >= 1);
    CHECK(report->window_chunks >= 1);
    CHECK(data.member_streams_idle());
    CHECK(fixture.allocated_bytes() == baseline);
    CHECK(data.difference(data.expected(mask)) == "");
  }
}

TEST_CASE("concurrent unite calls with different roots and groupings stay exact",
          "[dynamic_filter][unite][multi_gpu]")
{
  if (lacks_gpus(4)) { return; }
  acc::fixture fixture({.devices = 4});
  auto const groupings          = ut::refinements(ut::real_islands(fixture));
  constexpr std::size_t threads = 6;
  constexpr std::size_t rounds  = 40;
  constexpr unsigned everyone   = 0b1111;
  std::vector<std::string> failures(threads);
  {
    std::vector<std::jthread> callers;
    for (std::size_t index = 0; index < threads; ++index) {
      callers.emplace_back([&, index] {
        try {
          ut::gpu_arrays data{fixture, {{3 * 512 * kib + 32, 512 * kib}}, index};
          auto const want = data.expected(everyone);
          for (std::size_t round = 0; round < rounds; ++round) {
            auto const& islands = groupings[(index + round) % groupings.size()];
            data.reset(everyone);
            if (!data.unite(islands, everyone, index % 4)) { throw std::runtime_error{"refused"}; }
            if (auto const where = data.difference(want); !where.empty()) {
              throw std::runtime_error{"round " + std::to_string(round) + " islands " +
                                       ut::describe(islands) + ": " + where};
            }
          }
        } catch (std::exception const& error) {
          failures[index] = error.what();
        }
      });
    }
  }
  for (auto const& failure : failures) {
    CHECK(failure == "");
  }
}

TEST_CASE("unite rejects inconsistent requests before submitting anything",
          "[dynamic_filter][unite]")
{
  acc::fixture fixture({.devices = 1});
  rmm::cuda_set_device_raii device_guard{rmm::cuda_device_id{0}};
  std::byte* null_array = nullptr;
  std::array<std::byte*, 1> const one_array{null_array};
  auto const stream = fixture.publication_stream(0);
  auto const mr     = fixture.gpu(0).get_default_allocator();
  std::array<union_member, 1> const valid_members{
    union_member{&fixture.gpu(0), stream, one_array, true}};
  std::array<std::uint8_t, 1> const one_id{0};
  std::array<union_shape, 1> const valid_shape{union_shape{0, 16}};

  // Control: zero-sized array with null pointer and 16-byte-aligned chunk_bytes succeeds.
  auto const zero_report =
    sirius::op::detail::unite({valid_members, one_id, valid_shape, 0, stream, mr, nullptr});
  REQUIRE(zero_report);

  // Empty members.
  CHECK_THROWS_AS(sirius::op::detail::unite({{}, {}, valid_shape, 0, stream, mr, nullptr}),
                  accumulation_invariant_error);
  // Root out of range.
  CHECK_THROWS_AS(
    sirius::op::detail::unite({valid_members, one_id, valid_shape, 1, stream, mr, nullptr}),
    accumulation_invariant_error);
  // Zero chunk_bytes (isolated from pointer checks via zero-sized array).
  std::array<union_shape, 1> const zero_chunk{union_shape{0, 0}};
  CHECK_THROWS_AS(
    sirius::op::detail::unite({valid_members, one_id, zero_chunk, 0, stream, mr, nullptr}),
    accumulation_invariant_error);
  // Misaligned chunk_bytes (isolated from pointer checks via zero-sized array).
  std::array<union_shape, 1> const bad_chunk{union_shape{0, 8}};
  CHECK_THROWS_AS(
    sirius::op::detail::unite({valid_members, one_id, bad_chunk, 0, stream, mr, nullptr}),
    accumulation_invariant_error);
  // Null pointer for a nonzero-sized array.
  std::array<union_shape, 1> const nonzero_shape{union_shape{16, 16}};
  CHECK_THROWS_AS(
    sirius::op::detail::unite({valid_members, one_id, nonzero_shape, 0, stream, mr, nullptr}),
    accumulation_invariant_error);
  // Misaligned bytes with a valid aligned device pointer (plus positive control).
  rmm::device_buffer device_buf{32, stream, mr};
  std::array<std::byte*, 1> const aligned_array{static_cast<std::byte*>(device_buf.data())};
  std::array<union_member, 1> const aligned_members{
    union_member{&fixture.gpu(0), stream, aligned_array, true}};
  auto const nonzero_report =
    sirius::op::detail::unite({aligned_members, one_id, nonzero_shape, 0, stream, mr, nullptr});
  REQUIRE(nonzero_report);
  std::array<union_shape, 1> const bad_bytes{union_shape{8, 16}};
  CHECK_THROWS_AS(
    sirius::op::detail::unite({aligned_members, one_id, bad_bytes, 0, stream, mr, nullptr}),
    accumulation_invariant_error);
  // Unaligned pointer for a nonzero-sized array.
  std::array<std::byte*, 1> const unaligned_array{static_cast<std::byte*>(device_buf.data()) + 4};
  std::array<union_member, 1> const unaligned_members{
    union_member{&fixture.gpu(0), stream, unaligned_array, true}};
  CHECK_THROWS_AS(
    sirius::op::detail::unite({unaligned_members, one_id, nonzero_shape, 0, stream, mr, nullptr}),
    accumulation_invariant_error);
}

TEST_CASE("unite sizes scratch and host slots from the largest actual chunk, not chunk_bytes",
          "[dynamic_filter][unite][multi_gpu]")
{
  if (lacks_gpus(2)) { return; }
  acc::fixture fixture({.devices = 2});
  auto* const host = fixture.spaces[0]
                       .get_host_staging_space()
                       .get_memory_resource_of<cucascade::memory::Tier::HOST>();
  auto const block = host->get_block_size();
  std::vector<std::uint8_t> const separate{0, 1};
  constexpr unsigned both = 0b11;

  SECTION("tiny 16-byte payload uses zero device scratch and one pinned block per host slot")
  {
    constexpr std::size_t piece = 16;
    ut::gpu_arrays data{fixture, {{piece, 4 * block}}, 13};
    auto const want     = data.expected(both);
    auto const baseline = fixture.allocated_bytes();
    data.reset(both);
    {
      auto const reserved = host->reserve_upto(host->get_available_memory());
      REQUIRE(reserved);
      // Leave room for only two pinned blocks total (one per contributing island for the single
      // chunk in flight): budgeting from `chunk_bytes` (4 * block) would refuse the call.
      auto const taken = host->allocate_multiple_blocks(host->get_available_memory() - 2 * block);
      auto const host_before = host->get_total_allocated_bytes();
      auto const report      = data.unite(separate, both, 0);
      CHECK(host->get_total_allocated_bytes() == host_before);
      REQUIRE(report);
      CHECK_FALSE(report->degraded);
      CHECK(report->window_chunks == 1);
      CHECK(report->host_window_bytes == 2 * block);
      CHECK(report->device_scratch_bytes == std::vector<std::size_t>{0, 0});
      CHECK(data.member_streams_idle());
      CHECK(data.difference(want) == "");
    }
    CHECK(fixture.allocated_bytes() == baseline);
  }

  SECTION("non-tiny 512 KiB payload sizes scratch and host slots from 512 KiB, not 4 * block")
  {
    constexpr std::size_t piece = 512 * kib;
    auto const slot_blocks      = (piece + block - 1) / block;
    auto const slot_bytes       = slot_blocks * block;
    ut::gpu_arrays data{fixture, {{piece, 4 * block}}, 14};
    auto const want     = data.expected(both);
    auto const baseline = fixture.allocated_bytes();
    data.reset(both);
    {
      auto const reserved = host->reserve_upto(host->get_available_memory());
      REQUIRE(reserved);
      auto const taken =
        host->allocate_multiple_blocks(host->get_available_memory() - 2 * slot_bytes);
      auto const host_before = host->get_total_allocated_bytes();
      auto const report      = data.unite(separate, both, 0);
      CHECK(host->get_total_allocated_bytes() == host_before);
      REQUIRE(report);
      CHECK_FALSE(report->degraded);
      CHECK(report->window_chunks == 1);
      CHECK(report->host_window_bytes == 2 * slot_bytes);
      auto const expected_scratch = tracked_replica_allocation_bytes(piece);
      CHECK(report->device_scratch_bytes ==
            std::vector<std::size_t>{expected_scratch, expected_scratch});
      CHECK(data.member_streams_idle());
      CHECK(data.difference(want) == "");
    }
    CHECK(fixture.allocated_bytes() == baseline);
  }
}

TEST_CASE("no-op unite skips chunk materialization while still joining member streams",
          "[dynamic_filter][unite][multi_gpu]")
{
  if (lacks_gpus(2)) { return; }
  acc::fixture fixture({.devices = 2});
  // 1 TiB with 16-byte chunks would materialize 68 billion descriptors if enumerated eagerly.
  std::array<union_shape, 1> const huge_tiny_chunks{union_shape{std::size_t{1} << 40, 16}};
  std::array<rmm::device_buffer, 2> bufs{
    rmm::device_buffer{16, fixture.publication_stream(0), fixture.gpu(0).get_default_allocator()},
    [&] {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{1}};
      return rmm::device_buffer{
        16, fixture.publication_stream(1), fixture.gpu(1).get_default_allocator()};
    }()};
  std::array<std::byte*, 1> ptr0{static_cast<std::byte*>(bufs[0].data())};
  std::array<std::byte*, 1> ptr1{static_cast<std::byte*>(bufs[1].data())};

  // Case 1: two members, neither contributes, with pending work on the non-root stream.
  std::atomic<bool> non_root_joined{false};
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
    stream_sync_guard const drain_non_root{1, fixture.publication_stream(1).get()};
    {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{1}};
      REQUIRE(cudaLaunchHostFunc(
                fixture.publication_stream(1).get(),
                [](void* flag) {
                  std::this_thread::sleep_for(std::chrono::milliseconds{25});
                  static_cast<std::atomic<bool>*>(flag)->store(true, std::memory_order_release);
                },
                &non_root_joined) == cudaSuccess);
    }
    std::array<union_member, 2> const two_members{
      union_member{&fixture.gpu(0), fixture.publication_stream(0), ptr0, false},
      union_member{&fixture.gpu(1), fixture.publication_stream(1), ptr1, false}};
    std::array<std::uint8_t, 2> const two_ids{0, 1};
    auto const two_report = sirius::op::detail::unite({two_members,
                                                       two_ids,
                                                       huge_tiny_chunks,
                                                       0,
                                                       fixture.publication_stream(0),
                                                       fixture.gpu(0).get_default_allocator(),
                                                       nullptr});
    REQUIRE(two_report);
    CHECK(non_root_joined.load(std::memory_order_acquire));
    CHECK(two_report->host_window_bytes == 0);
    CHECK(two_report->device_scratch_bytes == std::vector<std::size_t>{0, 0});
  }

  // Case 2: single contributing member.
  std::array<union_member, 1> const one_member{
    union_member{&fixture.gpu(0), fixture.publication_stream(0), ptr0, true}};
  std::array<std::uint8_t, 1> const one_id{0};
  auto const one_report = sirius::op::detail::unite({one_member,
                                                     one_id,
                                                     huge_tiny_chunks,
                                                     0,
                                                     fixture.publication_stream(0),
                                                     fixture.gpu(0).get_default_allocator(),
                                                     nullptr});
  REQUIRE(one_report);
  CHECK(one_report->islands == 1);
  CHECK(one_report->host_window_bytes == 0);
  CHECK(one_report->device_scratch_bytes == std::vector<std::size_t>{0});
}

TEST_CASE(
  "unite coalesces tiny chunks on large arrays and falls back to caller chunk_bytes when refused",
  "[dynamic_filter][unite][multi_gpu]")
{
  if (lacks_gpus(2)) { return; }
  acc::fixture fixture({.devices = 2});
  constexpr std::size_t mib       = 1024 * kib;
  constexpr std::size_t array_len = 16 * mib;
  constexpr std::size_t tiny      = 256 * kib;
  constexpr std::size_t coalesced = 8 * mib;
  std::vector<std::uint8_t> const separate{0, 1};
  constexpr unsigned both = 0b11;

  ut::gpu_arrays data{fixture, {{array_len, tiny}}, 0xC0A1};
  auto* const host        = data.host(0);
  auto const block        = host->get_block_size();
  auto const tiny_slot    = (tiny + block - 1) / block * block;
  auto const coal_slot    = (coalesced + block - 1) / block * block;
  auto const want         = data.expected(both);
  auto const baseline     = fixture.allocated_bytes();
  auto const host_before  = host->get_total_allocated_bytes();
  auto const tiny_scratch = tracked_replica_allocation_bytes(2 * tiny);
  auto const coal_scratch = tracked_replica_allocation_bytes(2 * coalesced);

  SECTION("unconstrained call coalesces 256 KiB chunks to 8 MiB transfer units")
  {
    data.reset(both);
    auto const report = data.unite(separate, both, 0);
    REQUIRE(report);
    CHECK_FALSE(report->degraded);
    CHECK(report->window_chunks == 2);
    CHECK(report->host_window_bytes == 2 * 2 * coal_slot);
    CHECK(report->device_scratch_bytes == std::vector<std::size_t>{coal_scratch, coal_scratch});
    CHECK(data.member_streams_idle());
    CHECK(data.difference(want) == "");
  }

  SECTION("pinned host refusal falls back to caller chunk_bytes without degradation")
  {
    data.reset(both);
    auto const reserved = host->reserve_upto(host->get_available_memory());
    REQUIRE(reserved);
    // Leave room for the full uncoalesced window (2 chunks * 2 slots * tiny_slot = 4 MiB), which
    // is far below even a 1-chunk coalesced window (1 * 2 * 8 MiB = 16 MiB).
    auto const room = 2 * 2 * tiny_slot;
    REQUIRE(room < 2 * coal_slot);
    auto const taken  = host->allocate_multiple_blocks(host->get_available_memory() - room);
    auto const report = data.unite(separate, both, 0);
    REQUIRE(report);
    CHECK_FALSE(report->degraded);
    CHECK(report->window_chunks == 2);
    CHECK(report->host_window_bytes == room);
    CHECK(report->device_scratch_bytes == std::vector<std::size_t>{tiny_scratch, tiny_scratch});
    CHECK(data.member_streams_idle());
    CHECK(data.difference(want) == "");
  }

  SECTION("pinned host window step-down falls back to caller chunk_bytes without degradation")
  {
    data.reset(both);
    auto const reserved = host->reserve_upto(host->get_available_memory());
    REQUIRE(reserved);
    // Room for 1 coalesced window chunk (2 * 8 MiB = 16 MiB), which would step down to W = 1 and
    // degrade, whereas uncoalesced 256 KiB chunks fit at full W = 2 (4 MiB) without degradation.
    auto const room = 2 * coal_slot;
    REQUIRE(room < 2 * 2 * coal_slot);
    auto const taken  = host->allocate_multiple_blocks(host->get_available_memory() - room);
    auto const report = data.unite(separate, both, 0);
    REQUIRE(report);
    CHECK_FALSE(report->degraded);
    CHECK(report->window_chunks == 2);
    CHECK(report->host_window_bytes == 2 * 2 * tiny_slot);
    CHECK(report->device_scratch_bytes == std::vector<std::size_t>{tiny_scratch, tiny_scratch});
    CHECK(data.member_streams_idle());
    CHECK(data.difference(want) == "");
  }

  SECTION("device scratch refusal falls back to caller chunk_bytes without degradation")
  {
    data.reset(both);
    // Leave enough reservable GPU memory on GPU 1 for uncoalesced scratch (512 KiB), but not
    // enough for coalesced scratch (16 MiB).
    auto const avail = fixture.reservable(1);
    REQUIRE(avail > coal_scratch);
    auto const leave = 4 * mib;
    REQUIRE(leave > tiny_scratch);
    REQUIRE(leave < coal_scratch);
    auto const hog = fixture.gpu(1).make_reservation_or_null(avail - leave);
    REQUIRE(hog);
    auto const report = data.unite(separate, both, 0);
    REQUIRE(report);
    CHECK_FALSE(report->degraded);
    CHECK(report->window_chunks == 2);
    CHECK(report->host_window_bytes == 2 * 2 * tiny_slot);
    CHECK(report->device_scratch_bytes == std::vector<std::size_t>{tiny_scratch, tiny_scratch});
    CHECK(data.member_streams_idle());
    CHECK(data.difference(want) == "");
  }

  CHECK(host->get_total_allocated_bytes() == host_before);
  CHECK(fixture.allocated_bytes() == baseline);
}

TEST_CASE("unite subdivides single-chunk medium payloads for full-duplex striping",
          "[dynamic_filter][unite][multi_gpu]")
{
  if (lacks_gpus(4)) { return; }
  acc::fixture fixture({.devices = 4});
  auto const real = ut::real_islands(fixture);
  if (!supports_pairs(real)) {
    WARN("test needs peer access within {0,1} and {2,3}; skipping");
    return;
  }
  constexpr std::size_t mib = 1024 * kib;
  std::vector<std::uint8_t> const pairs{0, 0, 1, 1};
  ut::gpu_arrays data{fixture, {{4 * mib, 4 * mib}}, 0x50B4};
  auto const want        = data.expected(0b1111);
  auto const baseline    = fixture.allocated_bytes();
  auto const host_before = data.host(0)->get_total_allocated_bytes();
  auto const block       = data.host(0)->get_block_size();
  auto const sub_slot    = (1 * mib + block - 1) / block * block;
  auto const sub_scratch = tracked_replica_allocation_bytes(2 * 1 * mib);

  data.reset(0b1111);
  auto const report = data.unite(pairs, 0b1111, 0);
  REQUIRE(report);
  CHECK_FALSE(report->degraded);
  CHECK(report->islands == 2);
  CHECK(report->host_inputs == 2);
  CHECK(report->window_chunks == 4);
  CHECK(report->host_window_bytes == 4 * 2 * sub_slot);
  CHECK(report->device_scratch_bytes ==
        std::vector<std::size_t>{sub_scratch, sub_scratch, sub_scratch, sub_scratch});
  CHECK(data.member_streams_idle());
  CHECK(data.host(0)->get_total_allocated_bytes() == host_before);
  CHECK(fixture.allocated_bytes() == baseline);
  CHECK(data.difference(want) == "");
}

TEST_CASE("concurrent unite calls share the per-device event pool safely across threads and paths",
          "[dynamic_filter][unite][multi_gpu]")
{
  if (lacks_gpus(4)) { return; }
  acc::fixture fixture({.devices = 4});
  auto const groupings          = ut::refinements(ut::real_islands(fixture));
  constexpr std::size_t mib     = 1024 * kib;
  constexpr std::size_t threads = 8;
  constexpr std::size_t rounds  = 12;
  auto* const host              = fixture.spaces[0]
                       .get_host_staging_space()
                       .get_memory_resource_of<cucascade::memory::Tier::HOST>();
  auto const baseline    = fixture.allocated_bytes();
  auto const host_before = host->get_total_allocated_bytes();

  std::vector<std::string> failures(threads);
  {
    std::vector<std::jthread> callers;
    callers.reserve(threads);
    for (std::size_t idx = 0; idx < threads; ++idx) {
      callers.emplace_back([&, idx] {
        try {
          std::vector<union_shape> shapes;
          if (idx % 3 == 0) {
            shapes = {{64 * kib, 64 * kib}};
          } else if (idx % 3 == 1) {
            shapes = {{4 * mib, 4 * mib}};
          } else {
            shapes = {{16 * mib, 4 * mib}};
          }
          ut::gpu_arrays data{fixture, std::move(shapes), 0xE000 + idx};
          std::vector<std::uint8_t> const separate{0, 1, 2, 3};
          for (std::size_t round = 0; round < rounds; ++round) {
            unsigned const mask =
              (idx % 3 == 2) ? 0b1111U : static_cast<unsigned>(((idx + round) % 15) + 1);
            auto const& islands =
              (idx % 3 == 2) ? separate : groupings[(idx + round) % groupings.size()];
            data.reset(mask);
            auto const report = data.unite(islands, mask, (idx + round) % 4);
            if (!report) { throw std::runtime_error{"unite unexpectedly refused"}; }
            if (!data.member_streams_idle()) {
              throw std::runtime_error{"member streams not idle after unite"};
            }
            if (auto const where = data.difference(data.expected(mask)); !where.empty()) {
              throw std::runtime_error{"thread " + std::to_string(idx) + " round " +
                                       std::to_string(round) + ": " + where};
            }
          }
        } catch (std::exception const& error) {
          failures[idx] = error.what();
        }
      });
    }
  }
  for (auto const& failure : failures) {
    CHECK(failure == "");
  }
  CHECK(host->get_total_allocated_bytes() == host_before);
  CHECK(fixture.allocated_bytes() == baseline);
}

TEST_CASE("unite restores caller CUDA device across roots and device-relative streams",
          "[dynamic_filter][unite][multi_gpu]")
{
  if (lacks_gpus(2)) { return; }
  acc::fixture fixture({.devices = 2});
  auto const root             = GENERATE(std::size_t{0}, std::size_t{1});
  auto const non_root_stream  = GENERATE(cudaStream_t{nullptr}, cudaStreamPerThread);
  constexpr std::size_t bytes = 2 * 1024 * kib + 48;
  constexpr std::size_t chunk = 2 * 1024 * kib + 48;
  auto const non_root         = 1 - root;
  auto const root_dev         = static_cast<int>(root);
  auto const non_root_dev     = static_cast<int>(non_root);
  std::vector<std::byte> init0(bytes, std::byte{0x5A});
  std::vector<std::byte> init1(bytes, std::byte{0xA5});
  std::vector<std::byte> want(bytes, std::byte{0xFF});

  auto make_buf = [&](int dev, cudaStream_t stream, std::vector<std::byte> const& src) {
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{dev}};
    rmm::device_buffer buf{
      bytes, ::cuda::stream_ref{stream}, fixture.gpu(dev).get_default_allocator()};
    REQUIRE(cudaMemcpyAsync(buf.data(), src.data(), bytes, cudaMemcpyHostToDevice, stream) ==
            cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    return buf;
  };

  auto buf_root     = make_buf(root_dev, fixture.publication_stream(root_dev).get(), init0);
  auto buf_non_root = make_buf(non_root_dev, non_root_stream, init1);
  std::array<std::byte*, 1> ptr_root{static_cast<std::byte*>(buf_root.data())};
  std::array<std::byte*, 1> ptr_non_root{static_cast<std::byte*>(buf_non_root.data())};
  std::array<union_member, 2> members{
    union_member{
      &fixture.gpu(0),
      root == 0 ? fixture.publication_stream(0) : ::cuda::stream_ref{non_root_stream},
      root == 0 ? std::span<std::byte* const>{ptr_root} : std::span<std::byte* const>{ptr_non_root},
      true},
    union_member{
      &fixture.gpu(1),
      root == 1 ? fixture.publication_stream(1) : ::cuda::stream_ref{non_root_stream},
      root == 1 ? std::span<std::byte* const>{ptr_root} : std::span<std::byte* const>{ptr_non_root},
      true}};
  std::array<std::uint8_t, 2> const separate{0, 1};
  std::array<union_shape, 1> const shapes{union_shape{bytes, chunk}};
  auto* const host = fixture.spaces[root]
                       .get_host_staging_space()
                       .get_memory_resource_of<cucascade::memory::Tier::HOST>();

  rmm::cuda_set_device_raii caller_guard{rmm::cuda_device_id{root_dev}};
  auto const report = sirius::op::detail::unite({members,
                                                 separate,
                                                 shapes,
                                                 root,
                                                 fixture.publication_stream(root_dev),
                                                 fixture.gpu(root_dev).get_default_allocator(),
                                                 host});
  REQUIRE(report);
  int current_dev = -1;
  REQUIRE(cudaGetDevice(&current_dev) == cudaSuccess);
  CHECK(current_dev == root_dev);

  auto read_back = [&](int dev, rmm::device_buffer const& buf, cudaStream_t stream) {
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{dev}};
    std::vector<std::byte> out(bytes);
    REQUIRE(cudaMemcpyAsync(out.data(), buf.data(), bytes, cudaMemcpyDeviceToHost, stream) ==
            cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    return out;
  };
  CHECK(read_back(root_dev, buf_root, fixture.publication_stream(root_dev).get()) == want);
  CHECK(read_back(non_root_dev, buf_non_root, non_root_stream) == want);
}

TEST_CASE(
  "SOLE_CONTRIBUTOR_BROADCAST stays exact with zero device scratch across topologies, W=1..4, "
  "tiny payloads, unmapped host, and coalescing step-down",
  "[dynamic_filter][unite][multi_gpu]")
{
  if (lacks_gpus(4)) { return; }
  acc::fixture fixture({.devices = 4});
  auto const real = ut::real_islands(fixture);
  if (!supports_pairs(real)) {
    WARN("test needs peer access within {0,1} and {2,3}; skipping");
    return;
  }
  auto* const host = fixture.spaces[0]
                       .get_host_staging_space()
                       .get_memory_resource_of<cucascade::memory::Tier::HOST>();
  auto const block       = host->get_block_size();
  auto const baseline    = fixture.allocated_bytes();
  auto const host_before = host->get_total_allocated_bytes();

  std::vector<std::uint8_t> const pairs{0, 0, 1, 1};
  std::vector<std::uint8_t> const k3_left{0, 0, 1, 2};
  std::vector<std::uint8_t> const k3_right{0, 1, 2, 2};
  std::vector<std::uint8_t> const separate{0, 1, 2, 3};

  SECTION("multi-window chunks across W=1..4, topologies, roots, and single-contributor masks")
  {
    constexpr std::size_t chunk = 512 * kib;
    auto const slot             = (chunk + block - 1) / block * block;
    ut::gpu_arrays data{fixture, {{0, 16}, {3 * chunk + 48, chunk}, {chunk + 16, chunk}}, 0x501E};

    for (auto const& islands : {pairs, k3_left, k3_right, separate}) {
      auto const expected_islands = std::set<std::uint8_t>(islands.begin(), islands.end()).size();
      auto const max_m            = (islands == separate) ? std::size_t{1} : std::size_t{2};
      auto const full_w           = static_cast<std::uint8_t>(2 * max_m);
      for (unsigned const mask : {0b0001U, 0b0010U, 0b0100U, 0b1000U}) {
        for (std::size_t const w :
             {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{4}}) {
          if (w > full_w) { continue; }
          std::size_t const root = (w == full_w && mask == 0b0010U) ? 3 : 0;
          CAPTURE(ut::describe(islands), mask, root, w);
          data.reset(mask, std::chrono::microseconds{200});
          auto const reserved = host->reserve_upto(host->get_available_memory());
          REQUIRE(reserved);
          auto const taken =
            host->allocate_multiple_blocks(host->get_available_memory() - w * slot);
          auto const report = data.unite(islands, mask, root);
          REQUIRE(report);
          CHECK(report->degraded == (w < full_w));
          CHECK(report->islands == expected_islands);
          CHECK(report->host_inputs == 1);
          CHECK(report->window_chunks == w);
          CHECK(report->host_window_bytes == w * slot);
          CHECK(report->host_or_ms == 0);
          CHECK(report->device_scratch_bytes == std::vector<std::size_t>{0, 0, 0, 0});
          CHECK(data.member_streams_idle());
          CHECK(data.difference(data.expected(mask)) == "");
        }
      }
    }
  }

  SECTION("tiny payloads (16 B and 64 KiB) use zero scratch on both mapped and unmapped host")
  {
    ut::unmapped_host_upstream_mr upstream{};
    constexpr std::size_t unmapped_block = 256 * kib;
    constexpr std::size_t pool_blocks    = 32;
    constexpr std::size_t capacity       = unmapped_block * pool_blocks;
    cucascade::memory::fixed_size_host_memory_resource unmapped_host{
      0, upstream, capacity, capacity, unmapped_block, pool_blocks, 1};
    auto const unmapped_before = unmapped_host.get_total_allocated_bytes();

    for (std::size_t const bytes : {std::size_t{16}, 64 * kib}) {
      ut::gpu_arrays data{fixture, {{bytes, bytes}}, 0x5010 + bytes};
      for (auto const& islands : {pairs, k3_right, separate}) {
        auto const expected_islands = std::set<std::uint8_t>(islands.begin(), islands.end()).size();
        for (unsigned const mask : {0b0001U, 0b0010U, 0b0100U, 0b1000U}) {
          for (bool const use_unmapped : {false, true}) {
            CAPTURE(bytes, ut::describe(islands), mask, use_unmapped);
            data.reset(mask, std::chrono::microseconds{100});
            auto const report =
              data.unite(islands, mask, 0, use_unmapped ? &unmapped_host : nullptr);
            REQUIRE(report);
            CHECK_FALSE(report->degraded);
            CHECK(report->islands == expected_islands);
            CHECK(report->host_inputs == 1);
            CHECK(report->window_chunks == 1);
            CHECK(report->host_or_ms == 0);
            CHECK(report->device_scratch_bytes == std::vector<std::size_t>{0, 0, 0, 0});
            CHECK(data.member_streams_idle());
            CHECK(data.difference(data.expected(mask)) == "");
          }
        }
      }
    }
    CHECK(unmapped_host.get_total_allocated_bytes() == unmapped_before);
  }

  SECTION("refused coalesced host window retries uncoalesced without degradation")
  {
    constexpr std::size_t mib       = 1024 * kib;
    constexpr std::size_t array_len = 16 * mib;
    constexpr std::size_t tiny      = 256 * kib;
    // On pairs (max_island_members == 2, target_chunks == 4), plan_union_chunks coalesces 256 KiB
    // to 8 MiB and then subdivides 16 MiB to 4 chunks of 4 MiB for full-duplex striping.
    constexpr std::size_t coalesced_chunk = 4 * mib;
    auto const tiny_slot                  = (tiny + block - 1) / block * block;
    auto const coal_slot                  = (coalesced_chunk + block - 1) / block * block;

    ut::gpu_arrays data{fixture, {{array_len, tiny}}, 0x50C0};
    constexpr unsigned mask = 0b0010U;
    auto const want         = data.expected(mask);

    // Unconstrained: coalesces 256 KiB -> 4 MiB (4 chunks, W = 4, 16 MiB host window).
    data.reset(mask);
    auto const full = data.unite(pairs, mask, 0);
    REQUIRE(full);
    CHECK_FALSE(full->degraded);
    CHECK(full->islands == 2);
    CHECK(full->host_inputs == 1);
    CHECK(full->window_chunks == 4);
    CHECK(full->host_window_bytes == 4 * coal_slot);
    CHECK(full->device_scratch_bytes == std::vector<std::size_t>{0, 0, 0, 0});
    CHECK(data.member_streams_idle());
    CHECK(data.difference(want) == "");

    // Room for only 2 coalesced slots (8 MiB < 16 MiB): steps down from coalescing to uncoalesced
    // 256 KiB chunks at full W = 4 (1 MiB) without degradation.
    data.reset(mask);
    {
      auto const reserved = host->reserve_upto(host->get_available_memory());
      REQUIRE(reserved);
      auto const taken =
        host->allocate_multiple_blocks(host->get_available_memory() - 2 * coal_slot);
      auto const report = data.unite(pairs, mask, 0);
      REQUIRE(report);
      CHECK_FALSE(report->degraded);
      CHECK(report->islands == 2);
      CHECK(report->host_inputs == 1);
      CHECK(report->window_chunks == 4);
      CHECK(report->host_window_bytes == 4 * tiny_slot);
      CHECK(report->device_scratch_bytes == std::vector<std::size_t>{0, 0, 0, 0});
      CHECK(data.member_streams_idle());
      CHECK(data.difference(want) == "");
    }

    // Room for only 2 uncoalesced slots: retries uncoalesced and steps down to degraded W = 2.
    data.reset(mask);
    {
      auto const reserved = host->reserve_upto(host->get_available_memory());
      REQUIRE(reserved);
      auto const taken =
        host->allocate_multiple_blocks(host->get_available_memory() - 2 * tiny_slot);
      auto const report = data.unite(pairs, mask, 0);
      REQUIRE(report);
      CHECK(report->degraded);
      CHECK(report->islands == 2);
      CHECK(report->host_inputs == 1);
      CHECK(report->window_chunks == 2);
      CHECK(report->host_window_bytes == 2 * tiny_slot);
      CHECK(report->device_scratch_bytes == std::vector<std::size_t>{0, 0, 0, 0});
      CHECK(data.member_streams_idle());
      CHECK(data.difference(want) == "");
    }
  }

  // Exercise M = 3 local/remote P2P chaining on hosts whose real peer_islands form a 4-GPU clique.
  if (std::ranges::equal(real, std::array<std::uint8_t, 4>{0, 0, 0, 0})) {
    constexpr std::size_t chunk = 512 * kib;
    ut::gpu_arrays data{fixture, {{4 * chunk + 32, chunk}, {chunk + 16, chunk}}, 0x3333};
    std::vector<std::uint8_t> const three_and_one{0, 0, 0, 1};
    std::vector<std::uint8_t> const one_and_three{0, 1, 1, 1};
    for (auto const& islands : {three_and_one, one_and_three}) {
      for (unsigned const mask : {0b0001U, 0b0010U, 0b1000U}) {
        CAPTURE(ut::describe(islands), mask);
        data.reset(mask, std::chrono::microseconds{200});
        auto const report = data.unite(islands, mask, 0);
        REQUIRE(report);
        CHECK_FALSE(report->degraded);
        CHECK(report->islands == 2);
        CHECK(report->host_inputs == 1);
        CHECK(report->device_scratch_bytes == std::vector<std::size_t>{0, 0, 0, 0});
        CHECK(data.member_streams_idle());
        CHECK(data.difference(data.expected(mask)) == "");
      }
    }
  }

  CHECK(host->get_total_allocated_bytes() == host_before);
  CHECK(fixture.allocated_bytes() == baseline);
}

TEST_CASE("unite verifies peer pointer accessibility before direct peer kernel reads",
          "[dynamic_filter][unite][multi_gpu]")
{
  if (lacks_gpus(2)) { return; }
  acc::fixture fixture({.devices = 2});
  auto const real = ut::real_islands(fixture);
  if (real.size() < 2 || real[0] != real[1]) {
    WARN("test needs GPUs 0 and 1 in the same peer island; skipping");
    return;
  }

  struct cuda_malloc_buffer {
    int device      = -1;
    std::byte* data = nullptr;

    cuda_malloc_buffer(int dev, std::size_t bytes) : device{dev}
    {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{device}};
      void* ptr = nullptr;
      REQUIRE(cudaMalloc(&ptr, bytes) == cudaSuccess);
      data = static_cast<std::byte*>(ptr);
    }

    ~cuda_malloc_buffer() noexcept
    {
      if (data == nullptr) { return; }
      int prev          = -1;
      bool const got_id = cudaGetDevice(&prev) == cudaSuccess;
      if (cudaSetDevice(device) == cudaSuccess) { (void)cudaFree(data); }
      if (got_id && prev != device) { (void)cudaSetDevice(prev); }
    }

    cuda_malloc_buffer(cuda_malloc_buffer const&)            = delete;
    cuda_malloc_buffer& operator=(cuda_malloc_buffer const&) = delete;
  };

  auto* const host = fixture.spaces[0]
                       .get_host_staging_space()
                       .get_memory_resource_of<cucascade::memory::Tier::HOST>();
  auto const baseline    = fixture.allocated_bytes();
  auto const host_before = host->get_total_allocated_bytes();
  std::array<std::uint8_t, 2> const single_island{0, 0};

  auto run_cuda_malloc_case = [&](std::size_t bytes, bool refuse_root_scratch) {
    cuda_malloc_buffer buf0{0, bytes};
    cuda_malloc_buffer buf1{1, bytes};

    // Check whether plain cudaMalloc on GPU 1 is inaccessible to kernels on GPU 0 (null
    // devicePointer), as expected when only RMM pool peer grants exist.
    bool peer_ptr_inaccessible = false;
    {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{0}};
      cudaPointerAttributes attrs{};
      if (cudaPointerGetAttributes(&attrs, buf1.data) == cudaSuccess &&
          attrs.devicePointer == nullptr) {
        peer_ptr_inaccessible = true;
      }
      (void)cudaGetLastError();
    }

    std::vector<std::byte> const init0(bytes, std::byte{0x5A});
    std::vector<std::byte> const init1(bytes, std::byte{0xA5});
    std::vector<std::byte> const want(bytes, std::byte{0xFF});
    {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{0}};
      REQUIRE(
        cudaMemcpyAsync(
          buf0.data, init0.data(), bytes, cudaMemcpyHostToDevice, fixture.task_stream(0).get()) ==
        cudaSuccess);
      REQUIRE(cudaStreamSynchronize(fixture.task_stream(0).get()) == cudaSuccess);
    }
    {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{1}};
      REQUIRE(
        cudaMemcpyAsync(
          buf1.data, init1.data(), bytes, cudaMemcpyHostToDevice, fixture.task_stream(1).get()) ==
        cudaSuccess);
      REQUIRE(cudaStreamSynchronize(fixture.task_stream(1).get()) == cudaSuccess);
    }

    std::array<std::byte*, 1> ptr0{buf0.data};
    std::array<std::byte*, 1> ptr1{buf1.data};
    std::array<union_member, 2> const members{
      union_member{&fixture.gpu(0), fixture.task_stream(0), ptr0, true},
      union_member{&fixture.gpu(1), fixture.task_stream(1), ptr1, true}};
    std::array<union_shape, 1> const shapes{union_shape{bytes, bytes}};

    rmm::cuda_set_device_raii root_guard{rmm::cuda_device_id{0}};
    auto refusing_root = refuse_root_scratch ? sirius::memory::held_gpu_memory::try_charge_exact(
                                                 fixture.gpu(0), 256, fixture.publication_stream(0))
                                             : std::nullopt;
    if (refuse_root_scratch) { REQUIRE(refusing_root); }

    auto const report = sirius::op::detail::unite({members,
                                                   single_island,
                                                   shapes,
                                                   0,
                                                   fixture.publication_stream(0),
                                                   fixture.gpu(0).get_default_allocator(),
                                                   host});
    REQUIRE(report);
    if (peer_ptr_inaccessible) {
      if (!refuse_root_scratch) {
        // Tiny payload must fall back to staged scratch rather than launching or_p2p_read_kernel.
        CHECK_FALSE(report->degraded);
        CHECK(report->islands == 1);
        CHECK(report->device_scratch_bytes[0] > 0);
      } else {
        // Refused scratch with inaccessible peer pointers must split onto pinned host memory.
        CHECK(report->degraded);
        CHECK(report->islands == 2);
        CHECK(report->host_inputs == 2);
        CHECK(report->device_scratch_bytes == std::vector<std::size_t>{0, 0});
      }
    }

    auto read_back = [&](int dev, std::byte const* src, cudaStream_t stream) {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{dev}};
      std::vector<std::byte> out(bytes);
      REQUIRE(cudaMemcpyAsync(out.data(), src, bytes, cudaMemcpyDeviceToHost, stream) ==
              cudaSuccess);
      REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
      return out;
    };
    CHECK(read_back(0, buf0.data, fixture.task_stream(0).get()) == want);
    CHECK(read_back(1, buf1.data, fixture.task_stream(1).get()) == want);
  };

  SECTION("tiny payload falls back to scratch instead of direct peer kernel reads")
  {
    run_cuda_malloc_case(64 * kib, /*refuse_root_scratch=*/false);
  }

  SECTION("refused scratch splits onto pinned host instead of direct peer kernel reads")
  {
    run_cuda_malloc_case(512 * kib, /*refuse_root_scratch=*/true);
  }

  CHECK(host->get_total_allocated_bytes() == host_before);
  CHECK(fixture.allocated_bytes() == baseline);
}
