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
#include <exception>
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
    // Short-array check (`chunks < |I|`): 1 chunk on a 4-GPU island owns chunk 0 on root only.
    ut::gpu_arrays single_chunk{fixture, {{chunk, chunk}}, 6};
    single_chunk.reset(0b1111);
    auto const short_report = single_chunk.unite(full, 0b1111, 2);
    REQUIRE(short_report);
    CHECK_FALSE(short_report->degraded);
    CHECK(short_report->host_inputs == 0);
    CHECK(short_report->device_scratch_bytes ==
          std::vector<std::size_t>{0, 0, tracked_replica_allocation_bytes(3 * chunk), 0});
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
  auto* const host   = data.host(0);
  auto const block   = host->get_block_size();
  auto const slot    = (chunk + block - 1) / block * block;
  auto const scratch = tracked_replica_allocation_bytes(2 * chunk);
  auto const want    = data.expected(0b1111);
  std::vector<std::uint8_t> const pairs{0, 0, 1, 1};
  std::vector<std::uint8_t> const separate{0, 1, 2, 3};

  auto const baseline    = fixture.allocated_bytes();
  auto const host_before = host->get_total_allocated_bytes();
  rmm::cuda_set_device_raii root_guard{rmm::cuda_device_id{0}};
  data.reset(0b1111);
  std::optional<union_report> report;
  std::uint8_t expected_islands   = 3;
  std::uint8_t expected_inputs    = 3;
  std::uint8_t expected_window    = 4;
  std::size_t expected_host_slots = 4;
  std::vector<std::size_t> scratch_bytes;

  SECTION("refused root scratch moves the root's pair to the host; the other pair still merges")
  {
    auto refusing_task = data.acquire_refusing_root_scratch(0);
    REQUIRE(refusing_task);
    report        = data.unite(pairs, 0b1111, 0);
    scratch_bytes = {0, 0, scratch, scratch};
  }
  SECTION("a refused scratch lease on the other pair moves only that pair to the host")
  {
    auto const hog = fixture.gpu(2).make_reservation_or_null(fixture.reservable(2));
    REQUIRE(hog);
    report        = data.unite(pairs, 0b1111, 0);
    scratch_bytes = {scratch, scratch, 0, 0};
  }
  SECTION("refused Stage 2 scratch on separate GPUs combines on the host with zero device scratch")
  {
    auto refusing_task = data.acquire_refusing_root_scratch(0);
    REQUIRE(refusing_task);
    report              = data.unite(separate, 0b1111, 0);
    expected_islands    = 4;
    expected_inputs     = 4;
    expected_window     = 2;
    expected_host_slots = 5;
    scratch_bytes       = {0, 0, 0, 0};
  }
  SECTION("a later non-root pair refusing scratch shrinks an earlier non-root island cleanly")
  {
    auto const hog = fixture.gpu(2).make_reservation_or_null(fixture.reservable(2));
    REQUIRE(hog);
    report              = data.unite(std::vector<std::uint8_t>{0, 1, 2, 2}, 0b1111, 0);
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
  CHECK(report->host_window_bytes == expected_window * expected_host_slots * slot);
  CHECK(report->device_scratch_bytes == scratch_bytes);
  CHECK(data.member_streams_idle());
  CHECK(host->get_total_allocated_bytes() == host_before);
  CHECK(fixture.allocated_bytes() == baseline);
  CHECK(data.difference(want) == "");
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
  // Request a 16-byte array with a chunk limit four times larger than a pinned block: the actual
  // piece is 16 bytes, so one block per host slot (not four) and 16-byte scratch suffice.
  constexpr std::size_t piece = 16;
  ut::gpu_arrays data{fixture, {{piece, 4 * block}}, 13};
  std::vector<std::uint8_t> const separate{0, 1};
  constexpr unsigned both = 0b11;
  auto const want         = data.expected(both);
  auto const baseline     = fixture.allocated_bytes();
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
    auto const expected_scratch = tracked_replica_allocation_bytes(piece);
    CHECK(report->device_scratch_bytes ==
          std::vector<std::size_t>{expected_scratch, expected_scratch});
    CHECK(data.member_streams_idle());
    CHECK(data.difference(want) == "");
  }
  CHECK(fixture.allocated_bytes() == baseline);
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
