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

#include "dynamic_filter_accumulation_test_utils.hpp"
#include "memory/host_or.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "op/dynamic_filter/bloom_sizing.hpp"
#include "op/dynamic_filter/detail/accumulated_bloom_builder.hpp"
#include "op/dynamic_filter/detail/union_transfer.hpp"
#include "op/dynamic_filter/dynamic_filter_replica_reservation.hpp"
#include "unite_test_utils.hpp"

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>

#include <catch.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace acc      = sirius::test::accumulation;
namespace op       = sirius::op;
namespace ut       = sirius::test::unite;
using builder_type = op::detail::accumulated_bloom_builder;

/// `islands` with every member of the islands selected by `divide` moved to an island of its own.
template <class Divide>
std::vector<std::uint8_t> divided(std::vector<std::uint8_t> islands, Divide&& divide)
{
  auto next = static_cast<std::uint8_t>(*std::ranges::max_element(islands) + 1);
  for (auto& island : islands) {
    if (divide(island)) { island = next++; }
  }
  return islands;
}

/// The groupings one fixture is published with: the real one and three divisions of it.
std::vector<std::vector<std::uint8_t>> topologies(acc::fixture const& fixture, std::size_t root)
{
  auto const real = ut::real_islands(fixture);
  auto const home = real[root];
  std::vector<std::vector<std::uint8_t>> result{
    real,
    divided(real, [](std::uint8_t) { return true; }),
    divided(real, [&](std::uint8_t island) { return island == home; }),
    divided(real, [&](std::uint8_t island) { return island != home; })};
  std::ranges::sort(result);
  result.erase(std::ranges::unique(result).begin(), result.end());
  return result;
}

/// The geometry of `keys` arrays of exactly `blocks` Bloom blocks each; mirrors
/// `accumulated_bloom_geometry::try_create`, which sizes from rows.
op::detail::accumulated_bloom_geometry geometry_of(std::size_t blocks, std::size_t keys)
{
  using geometry       = op::detail::accumulated_bloom_geometry;
  auto const raw_bytes = blocks * op::bloom_bytes_per_block;
  auto const aligned   = rmm::align_up(raw_bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
  auto const chunk     = std::clamp(
    raw_bytes / 8, geometry::k_min_transfer_chunk_bytes, geometry::k_max_transfer_chunk_bytes);
  return {blocks,
          raw_bytes,
          aligned * keys,
          std::min(rmm::align_up(chunk, rmm::CUDA_ALLOCATION_ALIGNMENT), aligned)};
}

/// A builder over `blocks.size()` arrays of `blocks[0]` Bloom blocks each, with the keys of the
/// fixture's batches, that publishes under the grouping `islands`; empty for the real one.
builder_type make_builder(acc::fixture const& fixture,
                          std::span<std::size_t const> blocks,
                          std::span<std::uint8_t const> islands = {})
{
  REQUIRE(std::ranges::all_of(blocks, [&](auto count) { return count == blocks[0]; }));
  return acc::make_builder(fixture, geometry_of(blocks[0], blocks.size()), blocks.size(), islands);
}

/// Whether a publication of `blocks.size()` arrays under one grouping copies through the host.
bool crosses_host(std::span<std::uint8_t const> islands,
                  unsigned mask,
                  std::size_t root,
                  std::span<std::size_t const> blocks,
                  std::size_t host_block)
{
  auto const geometry = geometry_of(blocks[0], blocks.size());
  std::vector<op::detail::union_shape> const shapes(
    blocks.size(), op::detail::union_shape{geometry.raw_bytes, geometry.chunk_bytes});
  return ut::expect_workspace(islands, mask, root, shapes, host_block).host_inputs != 0;
}

/// The first `devices` of `acc::separate_gpus` if `separate`, else no grouping: the real islands.
std::span<std::uint8_t const> grouping(bool separate, std::size_t devices)
{
  return separate ? std::span{acc::separate_gpus}.first(devices) : std::span<std::uint8_t const>{};
}

/// Adds one batch of distinct rows on every GPU whose bit is set in `mask`.
std::vector<acc::batch_ptr> contribute(builder_type& builder,
                                       acc::fixture const& fixture,
                                       unsigned mask)
{
  std::vector<acc::batch_ptr> batches;
  for (std::size_t device = 0; device < fixture.spaces.size(); ++device) {
    if ((mask >> device & 1U) == 0) { continue; }
    batches.push_back(
      fixture.make_batch(static_cast<int>(device), static_cast<std::int64_t>(1000 * device), 100));
    acc::add_to_builder(builder, fixture, batches.back());
  }
  return batches;
}

/// Publishes one builder under one grouping and checks the union, whether it crossed the host and
/// that no workspace is left allocated.
void publish_and_check(acc::fixture const& fixture,
                       std::span<std::size_t const> blocks,
                       std::span<std::uint8_t const> islands,
                       unsigned mask,
                       std::size_t root)
{
  auto const devices = fixture.spaces.size();
  CAPTURE(devices, ut::describe(islands), mask, root, blocks.size(), blocks[0]);
  auto builder        = make_builder(fixture, blocks, islands);
  auto const batches  = contribute(builder, fixture, mask);
  auto const expected = acc::partial_union(builder, blocks.size(), devices);
  auto* host          = fixture.spaces[root]
                 .get_host_staging_space()
                 .get_memory_resource_of<cucascade::memory::Tier::HOST>();
  REQUIRE(host);
  auto const host_before = host->get_total_allocated_bytes();
  auto const baseline    = fixture.allocated_bytes();
  std::optional<builder_type::publication> published;
  {
    auto const device = static_cast<int>(root);
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{device}};
    published = builder.finish(rmm::cuda_device_id{device},
                               fixture.publication_stream(device),
                               fixture.gpu(device).get_default_allocator());
  }
  REQUIRE(published);
  REQUIRE_FALSE(published->degraded);
  REQUIRE(published->crossed_host ==
          crosses_host(islands, mask, root, blocks, host->get_block_size()));
  REQUIRE(host->get_total_allocated_bytes() == host_before);
  REQUIRE(fixture.allocated_bytes() == baseline);
  acc::require_exact_union(published->filters, expected, devices);
}

bool lacks_gpus(std::size_t devices)
{
  if (static_cast<std::size_t>(acc::visible_gpus()) >= devices) { return false; }
  WARN("test needs " << devices << " GPUs; skipping");
  return true;
}
}  // namespace

TEST_CASE(
  "every replica equals the union of the partials for every grouping, contribution and root",
  "[dynamic_filter][multi_partition][union_transfer][multi_gpu]")
{
  auto const devices = GENERATE(std::size_t{2}, std::size_t{3}, std::size_t{4});
  if (lacks_gpus(devices)) { return; }
  acc::fixture fixture({.devices = devices});
  // Three chunks per key, the last one short: both scratch buffers and both window slots are
  // reused.
  auto const geometry = acc::bloom_geometry(2'097'153);
  REQUIRE(geometry.chunks_per_key() == 3);
  for (std::size_t keys = 1; keys <= 2; ++keys) {
    std::vector<std::size_t> const blocks(keys, geometry.blocks);
    for (std::size_t root = 0; root < devices; ++root) {
      for (auto const& islands : topologies(fixture, root)) {
        for (unsigned mask = 0; mask < (1U << devices); ++mask) {
          publish_and_check(fixture, blocks, islands, mask, root);
        }
      }
    }
  }
}

TEST_CASE("the union is exact for arrays from one chunk to many",
          "[dynamic_filter][multi_partition][union_transfer][multi_gpu]")
{
  auto const devices = std::min<std::size_t>(4, static_cast<std::size_t>(acc::visible_gpus()));
  if (lacks_gpus(2)) { return; }
  acc::fixture fixture({.devices = devices});
  // Bloom blocks of 32 bytes: 96 B; one short chunk; 2 MiB + 32 B (two chunks, the second 32 B);
  // 8 MiB + 32 B (five chunks); 70 MiB + 96 B (nine 8 MiB chunks with a short tail).
  std::vector<std::vector<std::size_t>> const shapes{
    {3}, {1000, 1000}, {65537, 65537}, {262145}, {2'293'763, 2'293'763}};
  unsigned const all = (1U << devices) - 1;
  for (auto const& blocks : shapes) {
    for (auto const root : {std::size_t{0}, devices - 1}) {
      for (auto const& islands : topologies(fixture, root)) {
        for (auto const mask : {all, 1U << root, all & ~(1U << root), 1U << (devices - 1 - root)}) {
          publish_and_check(fixture, blocks, islands, mask, root);
        }
      }
    }
  }
}

TEST_CASE("refused root merge scratch publishes the exact union through the host",
          "[dynamic_filter][multi_partition][union_transfer][multi_gpu]")
{
  auto const devices = GENERATE(std::size_t{2}, std::size_t{4});
  if (lacks_gpus(devices)) { return; }
  acc::fixture fixture({.devices = devices});
  auto const islands = ut::real_islands(fixture);
  if (islands[0] != islands[1]) {
    WARN("GPUs 0 and 1 do not reach each other; skipping");
    return;
  }
  auto const geometry = acc::bloom_geometry(2'097'153);
  auto builder        = acc::make_builder(fixture, geometry);
  auto const batches  = contribute(builder, fixture, (1U << devices) - 1);
  auto const expected = acc::partial_union(builder, 2, devices);
  auto const baseline = fixture.allocated_bytes();
  // A task reservation that admits nothing beyond what is already allocated on the stream.
  auto const stream = fixture.publication_stream(0);
  auto refusing_task =
    op::detail::scoped_replica_reservation::try_acquire(fixture.gpu(0), 256, stream);
  REQUIRE(refusing_task);
  auto* host = fixture.spaces[0]
                 .get_host_staging_space()
                 .get_memory_resource_of<cucascade::memory::Tier::HOST>();
  REQUIRE(host);
  auto const host_before = host->get_total_allocated_bytes();
  auto const published = builder.finish(rmm::cuda_device_id{0}, stream, refusing_task->allocator());
  refusing_task.reset();
  REQUIRE(published);
  // GPUs 0 and 1 became islands of their own and exchange through the host.
  REQUIRE(published->degraded);
  REQUIRE(published->crossed_host);
  REQUIRE(host->get_total_allocated_bytes() == host_before);
  REQUIRE(fixture.allocated_bytes() == baseline);
  acc::require_exact_union(published->filters, expected, devices);
}

TEST_CASE(
  "a refused scratch lease on another island's leader publishes the exact union through "
  "the host",
  "[dynamic_filter][multi_partition][union_transfer][multi_gpu]")
{
  if (lacks_gpus(4)) { return; }
  acc::fixture fixture({.devices = 4});
  auto const islands = ut::real_islands(fixture);
  if (islands != std::vector<std::uint8_t>{0, 0, 1, 1}) {
    WARN("test needs the GPU pairs {0,1} and {2,3}; skipping");
    return;
  }
  auto const geometry = acc::bloom_geometry(2'097'153);
  auto builder        = acc::make_builder(fixture, geometry);
  auto const batches  = contribute(builder, fixture, 0b1111);
  auto const expected = acc::partial_union(builder, 2, 4);
  auto const baseline = fixture.allocated_bytes();
  auto* host          = fixture.spaces[0]
                 .get_host_staging_space()
                 .get_memory_resource_of<cucascade::memory::Tier::HOST>();
  REQUIRE(host);
  auto const host_before = host->get_total_allocated_bytes();
  std::optional<builder_type::publication> published;
  {
    // GPU 2 leads the second island; with its space fully reserved its scratch lease is refused.
    auto const hog = fixture.gpu(2).make_reservation_or_null(fixture.reservable(2));
    REQUIRE(hog);
    published = builder.finish(rmm::cuda_device_id{0},
                               fixture.publication_stream(0),
                               fixture.gpu(0).get_default_allocator());
  }
  REQUIRE(published);
  REQUIRE(published->degraded);
  REQUIRE(published->crossed_host);
  REQUIRE(host->get_total_allocated_bytes() == host_before);
  REQUIRE(fixture.allocated_bytes() == baseline);
  acc::require_exact_union(published->filters, expected, 4);
}

namespace {
/// Creates a two-key builder on the fixture's GPUs under the grouping `islands`.
std::optional<builder_type> create_under(acc::fixture const& fixture,
                                         std::span<std::uint8_t const> islands)
{
  return builder_type::try_create(
    {{0, cudf::data_type{cudf::type_id::INT32}}, {1, cudf::data_type{cudf::type_id::INT64}}},
    acc::bloom_geometry(8000),
    fixture.spaces,
    islands);
}
}  // namespace

TEST_CASE("islands with too few or too many ids are rejected and keep no array",
          "[dynamic_filter][multi_partition][union_transfer]")
{
  // The size check does not depend on which GPUs reach each other, so it runs on any machine, one
  // GPU included.
  auto const devices = std::min<std::size_t>(4, static_cast<std::size_t>(acc::visible_gpus()));
  acc::fixture fixture({.devices = devices});
  auto const baseline = fixture.allocated_bytes();
  // One id too few and one too many, although neither joins two GPUs.
  REQUIRE_THROWS_AS(create_under(fixture, std::span{acc::separate_gpus}.first(devices + 1)),
                    op::detail::accumulation_invariant_error);
  if (devices > 1) {
    // No id at all would mean the real islands.
    REQUIRE_THROWS_AS(create_under(fixture, std::span{acc::separate_gpus}.first(devices - 1)),
                      op::detail::accumulation_invariant_error);
  }
  REQUIRE(fixture.allocated_bytes() == baseline);
  // The same builder is created and published once the grouping has one id per GPU.
  auto builder = create_under(fixture, std::span{acc::separate_gpus}.first(devices));
  REQUIRE(builder);
  auto const batches   = contribute(*builder, fixture, (1U << devices) - 1);
  auto const expected  = acc::partial_union(*builder, 2, devices);
  auto const published = builder->finish(
    rmm::cuda_device_id{0}, fixture.publication_stream(0), fixture.gpu(0).get_default_allocator());
  REQUIRE(published);
  REQUIRE(published->crossed_host == (devices > 1));
  REQUIRE_FALSE(published->degraded);
  acc::require_exact_union(published->filters, expected, devices);
}

TEST_CASE("islands that join GPUs without mutual pool access are rejected before anything moves",
          "[dynamic_filter][multi_partition][union_transfer][multi_gpu]")
{
  auto const devices = std::min<std::size_t>(4, static_cast<std::size_t>(acc::visible_gpus()));
  if (lacks_gpus(2)) { return; }
  acc::fixture fixture({.devices = devices});
  auto const islands = ut::real_islands(fixture);
  if (std::ranges::all_of(islands, [](std::uint8_t island) { return island == 0; })) {
    WARN("every fixture GPU reaches every other; skipping");
    return;
  }
  auto const baseline = fixture.allocated_bytes();
  std::vector<std::uint8_t> const joined(devices, 0);
  REQUIRE_THROWS_AS(create_under(fixture, joined), op::detail::accumulation_invariant_error);
  // A refused creation keeps none of the arrays it allocated.
  REQUIRE(fixture.allocated_bytes() == baseline);
  auto builder = create_under(fixture, islands);
  REQUIRE(builder);
  auto const batches   = contribute(*builder, fixture, (1U << devices) - 1);
  auto const expected  = acc::partial_union(*builder, 2, devices);
  auto const published = builder->finish(
    rmm::cuda_device_id{0}, fixture.publication_stream(0), fixture.gpu(0).get_default_allocator());
  REQUIRE(published);
  acc::require_exact_union(published->filters, expected, devices);
}

TEST_CASE("publication reads every partial only after its pending zero fill and inserts",
          "[dynamic_filter][multi_partition][union_transfer][multi_gpu]")
{
  auto const devices = std::min<std::size_t>(4, static_cast<std::size_t>(acc::visible_gpus()));
  if (lacks_gpus(2)) { return; }
  bool const separate = GENERATE(false, true);
  CAPTURE(devices, separate);
  acc::fixture fixture({.devices = devices});
  auto const geometry = acc::bloom_geometry(2'097'153);
  // A twin built without delays gives the expected bytes: inserts are deterministic.
  auto twin              = acc::make_builder(fixture, geometry);
  auto const twin_inputs = contribute(twin, fixture, (1U << devices) - 1);
  auto const expected    = acc::partial_union(twin, 2, devices);

  std::vector<acc::batch_ptr> batches;
  for (std::size_t device = 0; device < devices; ++device) {
    batches.push_back(
      fixture.make_batch(static_cast<int>(device), static_cast<std::int64_t>(1000 * device), 100));
  }
  // Hold every task stream first, so each insert is still pending when publication starts.
  for (std::size_t device = 0; device < devices; ++device) {
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{static_cast<int>(device)}};
    acc::enqueue_delay(fixture.task_stream(static_cast<int>(device)),
                       std::chrono::milliseconds{60});
  }
  auto builder = acc::make_builder(fixture, geometry, 2, grouping(separate, devices));
  std::vector<decltype(batches.front()->to_read_only())> sources;
  for (std::size_t device = 0; device < devices; ++device) {
    auto const id = static_cast<int>(device);
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{id}};
    sources.push_back(batches[device]->to_read_only());
    REQUIRE(builder.enqueue_add(sirius::get_cudf_table_view(sources.back()),
                                rmm::cuda_device_id{id},
                                fixture.task_stream(id)));
  }
  auto const published = builder.finish(
    rmm::cuda_device_id{0}, fixture.publication_stream(0), fixture.gpu(0).get_default_allocator());
  for (std::size_t device = 0; device < devices; ++device) {
    fixture.task_stream(static_cast<int>(device)).sync();
  }
  REQUIRE(published);
  acc::require_exact_union(published->filters, expected, devices);
}

TEST_CASE("concurrent publications from several roots stay exact",
          "[dynamic_filter][multi_partition][union_transfer][multi_gpu]")
{
  auto const devices = std::min<std::size_t>(4, static_cast<std::size_t>(acc::visible_gpus()));
  if (lacks_gpus(2)) { return; }
  constexpr std::size_t publications = 8;
  acc::fixture fixture({.devices = devices});
  auto const geometry = acc::bloom_geometry(2'097'153);
  auto* host          = fixture.spaces[0]
                 .get_host_staging_space()
                 .get_memory_resource_of<cucascade::memory::Tier::HOST>();
  auto const host_before = host->get_total_allocated_bytes();
  auto const baseline    = fixture.allocated_bytes();
  {
    std::vector<builder_type> builders;
    std::vector<std::vector<acc::batch_ptr>> inputs;
    std::vector<std::vector<std::vector<std::byte>>> expected;
    for (std::size_t index = 0; index < publications; ++index) {
      // Half of them with every GPU in its own island, so that the host ORs as many inputs as
      // there are GPUs.
      builders.push_back(
        acc::make_builder(fixture, geometry, 2, grouping(index % 2 == 0, devices)));
      inputs.push_back(contribute(builders.back(), fixture, (1U << devices) - 1));
      expected.push_back(acc::partial_union(builders.back(), 2, devices));
    }
    std::vector<std::optional<builder_type::publication>> published(publications);
    std::vector<std::string> failures(publications);
    {
      std::vector<std::jthread> threads;
      for (std::size_t index = 0; index < publications; ++index) {
        threads.emplace_back([&, index] {
          // Every thread publishes from another root with a stream of its own.
          auto const root = static_cast<int>(index % devices);
          try {
            rmm::cuda_set_device_raii guard{rmm::cuda_device_id{root}};
            rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
            published[index] = builders[index].finish(
              rmm::cuda_device_id{root}, stream, fixture.gpu(root).get_default_allocator());
          } catch (std::exception const& error) {
            failures[index] = error.what();
          }
        });
      }
    }
    for (std::size_t index = 0; index < publications; ++index) {
      CAPTURE(index, failures[index]);
      REQUIRE(failures[index].empty());
      REQUIRE(published[index]);
      acc::require_exact_union(published[index]->filters, expected[index], devices);
    }
  }
  REQUIRE(host->get_total_allocated_bytes() == host_before);
  REQUIRE(fixture.allocated_bytes() == baseline);
}

TEST_CASE("a publication through the host shares its host ORs with its manager's helper threads",
          "[dynamic_filter][multi_partition][union_transfer][multi_gpu]")
{
  auto const devices = std::min<std::size_t>(4, static_cast<std::size_t>(acc::visible_gpus()));
  if (lacks_gpus(2)) { return; }
  acc::fixture fixture({.devices = devices});
  auto* const workers = sirius::memory::sirius_memory_reservation_manager::host_or_workers_of(
    fixture.spaces[0].get_gpu_space());
  if (workers == nullptr) {
    WARN(
      "the fixture's GPUs form one island, or there are too few CPUs for a helper thread; "
      "skipping");
    return;
  }
  // Large enough that the host OR of one chunk is split into parts, with every island contributing
  // so that it has two or more inputs.
  auto builder         = acc::make_builder(fixture, acc::bloom_geometry(2'097'153), 2);
  auto const batches   = contribute(builder, fixture, (1U << devices) - 1);
  auto const expected  = acc::partial_union(builder, 2, devices);
  auto const before    = workers->shared_jobs();
  auto const published = builder.finish(
    rmm::cuda_device_id{0}, fixture.publication_stream(0), fixture.gpu(0).get_default_allocator());
  REQUIRE(published);
  REQUIRE(published->crossed_host);
  REQUIRE(workers->shared_jobs() > before);
  acc::require_exact_union(published->filters, expected, devices);
}

namespace {
/// Prints the median time of `finish` over five publications for each size, contribution and
/// grouping on the first `devices` GPUs.
void print_finish_times(std::size_t devices, std::vector<int> const& megabyte_sizes)
{
  acc::fixture fixture({.devices = devices, .gpu_bytes = std::size_t{8} << 30});
  unsigned const all = (1U << devices) - 1;
  std::vector<unsigned> masks{all, 0b0001U};
  if (devices >= 3) { masks.insert(masks.begin() + 1, 0b0101U); }
  std::printf(
    "| GPUs | MiB | contributing | grouping | median ms | ms/GiB |\n|---|---|---|---|---|---|\n");
  for (auto const megabytes : megabyte_sizes) {
    std::vector<std::size_t> const blocks{megabytes * acc::mib / op::bloom_bytes_per_block};
    for (auto const mask : masks) {
      for (bool const separate : {false, true}) {
        std::vector<double> times;
        for (int round = 0; round < 6; ++round) {
          auto builder       = make_builder(fixture, blocks, grouping(separate, devices));
          auto const batches = contribute(builder, fixture, mask);
          for (std::size_t device = 0; device < devices; ++device) {
            // Publication is timed without the pending zero fill of the arrays.
            REQUIRE(builder.inspect_partial(0, rmm::cuda_device_id{static_cast<int>(device)}));
          }
          auto const started   = std::chrono::steady_clock::now();
          auto const published = builder.finish(rmm::cuda_device_id{0},
                                                fixture.publication_stream(0),
                                                fixture.gpu(0).get_default_allocator());
          auto const elapsed   = std::chrono::steady_clock::now() - started;
          REQUIRE(published);
          // The first round warms up streams, kernels and pinned pages.
          if (round != 0) {
            times.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
          }
        }
        std::ranges::sort(times);
        auto const median = times[times.size() / 2];
        std::printf("| %zu | %d | %s | %s | %.2f | %.1f |\n",
                    devices,
                    megabytes,
                    mask == all  ? "all"
                    : mask == 1U ? "root"
                                 : "GPUs 0+2",
                    separate ? "separate" : "real",
                    median,
                    median * 1024 / megabytes);
      }
    }
  }
}
}  // namespace

// Not tests: they print the time of `finish` for the array sizes and contributions of the transfer
// benchmarks. Run alone on an idle machine: sirius_unittest "[union_transfer_bench]".
TEST_CASE("time of accumulated publication on four GPUs", "[.][union_transfer_bench][multi_gpu]")
{
  if (lacks_gpus(4)) { return; }
  print_finish_times(4, {1, 4, 16, 57, 174, 281, 1434});
}

TEST_CASE("time of accumulated publication on two GPUs", "[.][union_transfer_bench][multi_gpu]")
{
  if (lacks_gpus(2)) { return; }
  print_finish_times(2, {1, 281, 1434});
}
