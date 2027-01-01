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

// Spill compression: GPU batches downgraded to the host or disk tier are stored
// Simpatico-compressed and decoded on the way back, or spill uncompressed when
// compression is off, does not pay, or fails.

#include "operator/operator_test_utils.hpp"
#include "sirius_config.hpp"
#include "spill_io_test_context.hpp"
#include "telemetry/telemetry_context.hpp"
#include "utils/host_allocation_fault.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/hashing.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>

#include <rmm/cuda_stream.hpp>

#include <cuda_runtime.h>

#include <api/compressed_table_io.hpp>
#include <catch.hpp>
#include <compression/compressed_disk_representation.hpp>
#include <compression/compressed_representation.hpp>
#include <compression/compression_converters.hpp>
#include <compression/spill_compression.hpp>
#include <compression/spill_io.hpp>
#include <cucascade/cudf/disk_io_context.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>
#include <data/convertible_data_batch.hpp>
#include <data/data_batch_utils.hpp>
#include <data/sirius_converter_registry.hpp>
#include <liburing.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <regex>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

namespace utils = sirius::test::operator_utils;
using sirius::compression::spill_compression_settings;

bool has_gpu()
{
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

/// GPU, host and disk spaces, with the converters registered.
struct spill_env {
  fs::path dir =
    fs::temp_directory_path() / ("sirius_spill_compression_test_" + std::to_string(::getpid()));
  std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> mgr;
  cucascade::memory::memory_space* gpu  = nullptr;
  cucascade::memory::memory_space* host = nullptr;
  cucascade::memory::memory_space* disk = nullptr;
  rmm::cuda_stream stream;

  spill_env()
  {
    fs::create_directories(dir);
    sirius::converter_registry::reset_for_testing();
    cucascade::memory::reservation_manager_configurator builder;
    // Per-thread tracking, as Sirius configures it, so the encode runs column-parallel.
    builder.set_number_of_gpus(1)
      .track_reservation_per_stream(false)
      .set_gpu_usage_limit(1ull << 30)
      .set_reservation_fraction_per_gpu(0.75)
      .set_per_numa_region_capacity(1ull << 30)
      .use_gpu_id_as_host_id()
      .set_reservation_fraction_per_numa_region(0.75)
      .set_disk_mounting_point(0, 4ull << 30, dir.string());
    mgr = std::make_unique<sirius::memory::sirius_memory_reservation_manager>(builder.build());
    sirius::converter_registry::initialize();
    gpu  = mgr->get_memory_space(cucascade::memory::Tier::GPU, 0);
    host = mgr->get_memory_space(cucascade::memory::Tier::HOST, 0);
    disk = const_cast<cucascade::memory::memory_space*>(
      mgr->get_memory_spaces_for_tier(cucascade::memory::Tier::DISK).front());
  }
  ~spill_env() { fs::remove_all(dir); }
};

spill_env& env()
{
  static spill_env e;
  return e;
}

/// The environment is process-static. Retain a non-null previous/default context so neither
/// an explicitly selected backend nor a test proxy can leak into later tests.
struct scoped_disk_context {
  std::shared_ptr<cucascade::io::ioctx> previous;

  explicit scoped_disk_context(std::shared_ptr<cucascade::io::ioctx> context)
    : previous(cucascade::resolve_disk_io_context(*env().disk))
  {
    env().disk->set_io_context(std::move(context));
  }
  ~scoped_disk_context() { env().disk->set_io_context(std::move(previous)); }
  scoped_disk_context(scoped_disk_context const&)            = delete;
  scoped_disk_context& operator=(scoped_disk_context const&) = delete;
};

std::shared_ptr<cucascade::io::ioctx> make_spill_disk_context(cucascade::disk_io_backend backend)
{
  if (backend == cucascade::disk_io_backend::cufile && !sirius::test::cufile_usable()) {
    SKIP("forced cuFile is unavailable: libcufile or its driver does not open");
  }
  if (backend == cucascade::disk_io_backend::uring) {
    // Probe independently of the factory: only known process/kernel restrictions may skip.
    // Resource exhaustion, unexpected setup errors and every backend construction error fail.
    io_uring ring{};
    auto const result = io_uring_queue_init(1, &ring, 0);
    if (result == 0) { io_uring_queue_exit(&ring); }
    if (result == -EPERM || result == -ENOSYS || result == -EACCES) {
      SKIP("forced uring is unavailable: io_uring_queue_init returned " << result);
    }
    REQUIRE(result == 0);
  }
  cucascade::disk_io_context_options options;
  options.backend = backend;
  return cucascade::make_disk_io_context(options);
}

/// Installs @p settings for one test and switches spill compression off afterwards.
struct scoped_settings {
  explicit scoped_settings(spill_compression_settings settings)
  {
    sirius::compression::set_spill_compression_settings(settings);
  }
  ~scoped_settings() { sirius::compression::set_spill_compression_settings({}); }
};

spill_compression_settings enabled_settings()
{
  spill_compression_settings s;
  s.enabled         = true;
  s.min_batch_bytes = 0;
  return s;
}

/// A column with every seventh row null.
void null_every_seventh(cudf::column& column, ::cuda::stream_ref stream)
{
  auto const rows = column.size();
  // cudf sizes a mask to its padded allocation, not to the bits it needs.
  std::vector<std::uint32_t> words(
    cudf::bitmask_allocation_size_bytes(rows) / sizeof(std::uint32_t), 0);
  cudf::size_type nulls = 0;
  for (cudf::size_type i = 0; i < rows; ++i) {
    if (i % 7 == 0) {
      ++nulls;
    } else {
      words[static_cast<std::size_t>(i) / 32] |= 1u << (i % 32);
    }
  }
  auto mask = cudf::create_null_mask(
    rows, cudf::mask_state::UNINITIALIZED, stream, utils::get_resource_ref(*env().gpu));
  REQUIRE(cudaMemcpyAsync(mask.data(),
                          words.data(),
                          words.size() * sizeof(std::uint32_t),
                          cudaMemcpyHostToDevice,
                          stream.get()) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
  column.set_null_mask(std::move(mask), nulls);
}

template <typename T>
std::unique_ptr<cudf::column> numeric_column(cudf::data_type type,
                                             std::vector<T> const& values,
                                             ::cuda::stream_ref stream)
{
  auto column = cudf::make_fixed_width_column(type,
                                              static_cast<cudf::size_type>(values.size()),
                                              cudf::mask_state::UNALLOCATED,
                                              stream,
                                              utils::get_resource_ref(*env().gpu));
  cudaMemcpy(column->mutable_view().head(),
             values.data(),
             values.size() * sizeof(T),
             cudaMemcpyHostToDevice);
  return column;
}

/// A GPU batch whose producer has recorded its writer event, as an operator's output has.
std::shared_ptr<cucascade::data_batch> gpu_batch(std::unique_ptr<cudf::table> table)
{
  auto stream = utils::default_stream();
  auto batch  = sirius::make_data_batch(
    std::move(table), *env().gpu, stream, sirius::telemetry::batch_telemetry_info{});
  batch->to_mutable().get_data()->record_writer_event(stream);
  return batch;
}

/// One million rows by default, one column per default plan: a run of INT64s (delta -> rle), sorted
/// INT64 keys (delta -> bitpack), nullable small INT32s, DECIMAL(38,2) values (bitpack), a
/// low-cardinality string column (dictionary) and a nullable high-cardinality string
/// column with empty values (str_split).
std::unique_ptr<cudf::table> compressible_table(std::size_t rows = 1'000'000)
{
  auto stream = utils::default_stream();

  std::vector<std::int64_t> keys(rows);
  std::iota(keys.begin(), keys.end(), std::int64_t{1'000'000});
  std::vector<std::int32_t> small(rows);
  std::vector<__int128> amounts(rows);
  std::vector<std::int64_t> sorted(rows);
  std::vector<std::string> flags(rows);
  std::vector<std::string> names(rows);
  for (std::size_t i = 0; i < rows; ++i) {
    sorted[i]  = static_cast<std::int64_t>(i * 100 + i % 7);
    small[i]   = static_cast<std::int32_t>(i % 1000);
    amounts[i] = static_cast<__int128>(i % 50'000) * 100 + 25;
    flags[i]   = (i % 3 == 0) ? "RETURNED" : (i % 3 == 1 ? "NONE" : "DELIVER IN PERSON");
    names[i]   = (i % 11 == 0) ? "" : "Customer#" + std::to_string(i * 7919 % rows);
  }

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, keys, stream));
  columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, sorted, stream));
  columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT32}, small, stream));
  null_every_seventh(*columns.back(), stream);
  columns.push_back(
    numeric_column(cudf::data_type{cudf::type_id::DECIMAL128, -2}, amounts, stream));
  columns.push_back(utils::make_string_column(flags, stream, utils::get_resource_ref(*env().gpu)));
  columns.push_back(utils::make_string_column(names, stream, utils::get_resource_ref(*env().gpu)));
  null_every_seventh(*columns.back(), stream);
  return std::make_unique<cudf::table>(std::move(columns));
}

/// Row hashes and per-column null counts: equal for equal tables of any column types.
struct table_digest {
  std::vector<std::uint32_t> row_hashes;
  std::vector<cudf::size_type> null_counts;
  bool operator==(table_digest const&) const = default;
};

table_digest digest(cudf::table_view const& view)
{
  auto stream = utils::default_stream();
  auto hashes = cudf::hashing::murmurhash3_x86_32(view, cudf::DEFAULT_HASH_SEED, stream);
  table_digest out;
  out.row_hashes = utils::copy_column_to_host<std::uint32_t>(hashes->view(), stream);
  for (auto const& column : view) {
    out.null_counts.push_back(column.null_count());
  }
  return out;
}

table_digest digest(cucascade::data_batch& batch)
{
  auto ro = batch.to_read_only();
  return digest(ro.get_data()->cast<cucascade::gpu_table_representation>().get_table_view());
}

void move_to(std::shared_ptr<cucascade::data_batch> const& batch,
             cucascade::memory::memory_space* space)
{
  sirius::convertible_data_batch convertible(batch);
  REQUIRE(convertible.convert({space}, env().stream, *env().mgr, true).has_value());
}

/// Spill @p batch to @p space as a batch of the query-graph edge @p source.
void spill_from(std::shared_ptr<cucascade::data_batch> const& batch,
                cucascade::memory::memory_space* space,
                sirius::compression::spill_source source)
{
  sirius::convertible_data_batch convertible(batch, nullptr, source);
  REQUIRE(convertible.convert({space}, env().stream, *env().mgr, true).has_value());
}

std::size_t stored_bytes(cucascade::data_batch& batch)
{
  return batch.to_read_only().get_data()->get_size_in_bytes();
}

template <typename Representation>
bool holds(cucascade::data_batch& batch)
{
  auto ro = batch.to_read_only();
  return dynamic_cast<Representation const*>(ro.get_data()) != nullptr;
}

/// Drive registered converters directly: convertible_data_batch intentionally falls
/// back to uncompressed spill and would hide the errors these tests must observe.
struct direct_spill_input {
  cucascade::representation_converter_registry registry;
  std::shared_ptr<cucascade::data_batch> batch = gpu_batch(compressible_table());
  table_digest const expected                  = digest(*batch);
  std::unique_ptr<sirius::compressed_host_representation> host;

  explicit direct_spill_input(bool via_host)
  {
    sirius::register_compression_converters(registry);
    if (via_host) {
      auto ro = batch->to_read_only();
      host    = registry.convert<sirius::compressed_host_representation>(
        *ro.get_data(), env().host, env().stream);
    }
  }

  std::unique_ptr<sirius::compressed_disk_representation> to_disk()
  {
    auto ro = batch->to_read_only();
    auto const& source =
      host ? static_cast<cucascade::idata_representation const&>(*host) : *ro.get_data();
    return registry.convert<sirius::compressed_disk_representation>(
      source, env().disk, env().stream);
  }
};

}  // namespace

TEST_CASE("spill compression: default plans follow the column type and a sample",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }
  auto stream = utils::default_stream();
  auto mr     = utils::get_resource_ref(*env().gpu);
  auto plan   = [&](cudf::column_view const& c) {
    return sirius::compression::default_spill_plan(c, stream);
  };

  auto const contains = [](std::string const& plan, char const* op) {
    return plan.find(op) != std::string::npos;
  };

  // Integer-valued columns: the sample decides between bitpack and the delta plans.
  std::mt19937_64 rng{7};
  std::vector<std::int64_t> random(100'000), sorted(100'000), repeated_keys(100'000);
  for (std::size_t i = 0; i < random.size(); ++i) {
    random[i] = static_cast<std::int64_t>(rng() % 1'000'000'000);
    sorted[i] = static_cast<std::int64_t>(i * 1000 + rng() % 7);
    // The offset keeps the key gaps (994 or 1001) free of a common 2^a * 5^b divisor.
    repeated_keys[i] = static_cast<std::int64_t>(i / 4 * 1000 + i / 4 % 7);
  }
  auto const int64       = cudf::data_type{cudf::type_id::INT64};
  auto const random_plan = plan(numeric_column(int64, random, stream)->view());
  CHECK(contains(random_plan, "bitpack"));
  CHECK_FALSE(contains(random_plan, "delta"));
  auto const sorted_plan = plan(numeric_column(int64, sorted, stream)->view());
  CHECK(contains(sorted_plan, "delta"));
  CHECK_FALSE(contains(sorted_plan, "rle"));
  auto const repeated_column = numeric_column(int64, repeated_keys, stream);
  CHECK(contains(plan(repeated_column->view()), "rle"));
  // The sample starts at the column's offset, not at its buffer.
  std::vector<std::int64_t> random_then_repeated(random);
  random_then_repeated.insert(
    random_then_repeated.end(), repeated_keys.begin(), repeated_keys.end());
  auto const spliced = numeric_column(int64, random_then_repeated, stream);
  auto const tail    = cudf::slice(spliced->view(),
                                   {static_cast<cudf::size_type>(random.size()),
                                    static_cast<cudf::size_type>(random_then_repeated.size())},
                                stream)
                      .front();
  CHECK(contains(plan(tail), "rle"));

  // A bitpack detects its divisor only where the sample has one: random values have
  // none, while prices in whole units are multiples of 100 and keys
  // spaced exactly 1000 apart differ by multiples of 1000.
  CHECK_FALSE(contains(random_plan, "bitpack_gcd"));
  CHECK_FALSE(contains(sorted_plan, "bitpack_gcd"));
  std::vector<std::int64_t> whole_units(100'000);
  for (auto& v : whole_units) {
    v = static_cast<std::int64_t>(rng() % 1'000'000) * 100;
  }
  auto const units_plan = plan(numeric_column(int64, whole_units, stream)->view());
  CHECK(contains(units_plan, "input -> bitpack_gcd"));
  // Per leaf: after the first group the run lengths alternate 3 and 1, so they differ by 2,
  // while the run values (0 and the key gaps) share nothing.
  auto const repeated_plan = plan(repeated_column->view());
  INFO(repeated_plan);
  CHECK(contains(repeated_plan, "delta.differences.runs -> bitpack_gcd"));
  CHECK(contains(repeated_plan, "delta.differences.values -> bitpack ->"));
  std::vector<std::int64_t> spaced_keys(100'000);
  for (std::size_t i = 0; i < spaced_keys.size(); ++i) {
    spaced_keys[i] = static_cast<std::int64_t>(i / 4 * 1000);
  }
  auto const spaced_plan = plan(numeric_column(int64, spaced_keys, stream)->view());
  INFO(spaced_plan);
  CHECK(contains(spaced_plan, "-> bitpack_gcd"));

  // Other fixed-width types are bitpacked as they are.
  auto const doubles = numeric_column(
    cudf::data_type{cudf::type_id::FLOAT64}, std::vector<double>(10'000, 1.5), stream);
  auto const decimals = numeric_column(
    cudf::data_type{cudf::type_id::DECIMAL128, -2}, std::vector<__int128>(10'000, 42), stream);
  CHECK(plan(doubles->view()) == plan(decimals->view()));
  CHECK(contains(plan(doubles->view()), "bitpack"));
  CHECK_FALSE(contains(plan(doubles->view()), "delta"));

  std::vector<std::string> repeated(10'000), unique(10'000);
  for (std::size_t i = 0; i < repeated.size(); ++i) {
    repeated[i] = "value_" + std::to_string(i % 10);
    unique[i]   = "value_" + std::to_string(i);
  }
  CHECK(plan(utils::make_string_column(repeated, stream, mr)->view()).find("dictionary") !=
        std::string::npos);
  // One-byte values skip the dictionary, whose encode scratch is 4x such a column.
  std::vector<std::string> flags(10'000);
  for (std::size_t i = 0; i < flags.size(); ++i) {
    flags[i] = std::string(1, "ANR"[i % 3]);
  }
  CHECK(plan(utils::make_string_column(flags, stream, mr)->view()).find("str_split") !=
        std::string::npos);
  CHECK(plan(utils::make_string_column(unique, stream, mr)->view()).find("str_split") !=
        std::string::npos);
  // Too short for a dictionary to pay for its keys.
  std::vector<std::string> few(100, "x");
  CHECK(plan(utils::make_string_column(few, stream, mr)->view()).find("identity") !=
        std::string::npos);
}

TEST_CASE("pin compression: default plans favor what a filtered scan can decode in place",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }
  auto stream   = utils::default_stream();
  auto mr       = utils::get_resource_ref(*env().gpu);
  auto pin_plan = [&](cudf::column_view const& c) {
    return sirius::compression::default_pin_plan(c, stream);
  };
  auto spill_plan = [&](cudf::column_view const& c) {
    return sirius::compression::default_spill_plan(c, stream);
  };
  auto const contains = [](std::string const& plan, char const* op) {
    return plan.find(op) != std::string::npos;
  };

  std::mt19937_64 rng{11};
  std::vector<std::int64_t> repeated_keys(100'000), long_runs(100'000);
  for (std::size_t i = 0; i < repeated_keys.size(); ++i) {
    // The offset keeps the key gaps (994 or 1001) free of a common 2^a * 5^b divisor.
    repeated_keys[i] = static_cast<std::int64_t>(i / 4 * 1000 + i / 4 % 7);
  }
  std::int64_t run_value = 0;
  for (std::size_t i = 0; i < long_runs.size(); ++i) {
    if (i % 1000 == 0) { run_value = static_cast<std::int64_t>(rng() % 1'000'000'000); }
    long_runs[i] = run_value;
  }
  auto const int64 = cudf::data_type{cudf::type_id::INT64};

  // Short runs of sorted keys: rle is smaller than delta -> bitpack, but by little of the column.
  auto const repeated = numeric_column(int64, repeated_keys, stream);
  CHECK(contains(spill_plan(repeated->view()), "rle"));
  auto const repeated_pin = pin_plan(repeated->view());
  CHECK(contains(repeated_pin, "delta"));
  CHECK_FALSE(contains(repeated_pin, "rle"));

  // Long runs of unrelated values: only rle packs them, saving most of the column.
  CHECK(contains(pin_plan(numeric_column(int64, long_runs, stream)->view()), "rle"));

  std::vector<std::string> unique(10'000);
  for (std::size_t i = 0; i < unique.size(); ++i) {
    unique[i] = "value_" + std::to_string(i);
  }
  auto const strings   = utils::make_string_column(unique, stream, mr);
  auto const pin_split = pin_plan(strings->view());
  CHECK(contains(pin_split, "str_split"));
  CHECK_FALSE(contains(pin_split, "ans"));
  CHECK(contains(spill_plan(strings->view()), "ans"));
}

TEST_CASE("spill compression: GPU -> compressed host -> GPU", "[compression][spill]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  auto batch                     = gpu_batch(compressible_table());
  auto const expected            = digest(*batch);
  std::size_t const device_bytes = batch->to_read_only().get_data()->get_size_in_bytes();
  auto* gpu_mr               = env().gpu->get_memory_resource_of<cucascade::memory::Tier::GPU>();
  auto const reserved_before = gpu_mr->get_total_reserved_bytes();

  move_to(batch, env().host);
  REQUIRE(holds<sirius::compressed_host_representation>(*batch));
  {
    auto ro = batch->to_read_only();
    CHECK(ro.get_data()->get_size_in_bytes() < device_bytes);
    CHECK(ro.get_data()->get_uncompressed_data_size_in_bytes() == device_bytes);
  }
  // The encode's reservation is detached and released once the batch is encoded.
  CHECK_FALSE(gpu_mr->is_stream_tracked(env().stream));
  CHECK(gpu_mr->get_total_reserved_bytes() == reserved_before);

  move_to(batch, env().gpu);
  REQUIRE(holds<cucascade::gpu_table_representation>(*batch));
  CHECK(digest(*batch) == expected);
}

TEST_CASE("spill compression: a restore draws on the restoring thread's reservation",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  auto batch                     = gpu_batch(compressible_table());
  auto const expected            = digest(*batch);
  std::size_t const device_bytes = batch->to_read_only().get_data()->get_size_in_bytes();
  move_to(batch, env().host);
  REQUIRE(holds<sirius::compressed_host_representation>(*batch));

  auto* gpu_mr = env().gpu->get_memory_resource_of<cucascade::memory::Tier::GPU>();
  REQUIRE(gpu_mr->attach_reservation_to_tracker(
    env().stream, env().gpu->make_reservation_or_null(2 * device_bytes)));
  struct detach {
    cucascade::memory::reservation_aware_resource_adaptor* mr;
    ~detach() { mr->reset_stream_reservation(env().stream); }
  };
  std::size_t reserved_peak = 0;
  {
    detach const detach_reservation{gpu_mr};
    move_to(batch, env().gpu);
    reserved_peak = gpu_mr->get_peak_allocated_bytes(env().stream);
  }
  REQUIRE(holds<cucascade::gpu_table_representation>(*batch));
  CHECK(reserved_peak >= device_bytes);
  CHECK(digest(*batch) == expected);
}

TEST_CASE("spill compression: bitpack_gcd leaves round-trip", "[compression][spill]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  auto stream = utils::default_stream();

  // 2500 runs: two full bitpack chunks of run lengths alternating 3 and 1, and a partial one.
  std::vector<std::int64_t> repeated_keys(10'000);
  for (std::size_t i = 0; i < repeated_keys.size(); ++i) {
    repeated_keys[i] = static_cast<std::int64_t>(i / 4 * 1000 + i / 4 % 7);
  }
  // Values 128 apart, a power of 2 an int8 divisor cannot hold, so it is capped to 64.
  std::vector<std::int8_t> alternating(10'000);
  for (std::size_t i = 0; i < alternating.size(); ++i) {
    alternating[i] = static_cast<std::int8_t>(i % 2 == 0 ? -128 : 0);
  }
  auto keys  = numeric_column(cudf::data_type{cudf::type_id::INT64}, repeated_keys, stream);
  auto bytes = numeric_column(cudf::data_type{cudf::type_id::INT8}, alternating, stream);
  auto const keys_plan = sirius::compression::default_spill_plan(keys->view(), stream);
  INFO(keys_plan);
  REQUIRE(keys_plan.find("delta.differences.runs -> bitpack_gcd") != std::string::npos);
  auto const bytes_plan = sirius::compression::default_spill_plan(bytes->view(), stream);
  INFO(bytes_plan);
  REQUIRE(bytes_plan.find("bitpack_gcd") != std::string::npos);

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(std::move(keys));
  columns.push_back(std::move(bytes));
  auto batch          = gpu_batch(std::make_unique<cudf::table>(std::move(columns)));
  auto const expected = digest(*batch);

  move_to(batch, env().host);
  REQUIRE(holds<sirius::compressed_host_representation>(*batch));
  move_to(batch, env().gpu);
  REQUIRE(holds<cucascade::gpu_table_representation>(*batch));
  CHECK(digest(*batch) == expected);
}

TEST_CASE("spill compression: GPU -> compressed disk -> GPU, and the file goes with the batch",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }
#ifdef CUCASCADE_HAS_CUFILE
  auto const backend = GENERATE(cucascade::disk_io_backend::automatic,
                                cucascade::disk_io_backend::uring,
                                cucascade::disk_io_backend::cufile);
#else
  auto const backend =
    GENERATE(cucascade::disk_io_backend::automatic, cucascade::disk_io_backend::uring);
#endif
  CAPTURE(backend);
  auto context = make_spill_disk_context(backend);
  REQUIRE(context != nullptr);
  REQUIRE(context->supports_write());
  REQUIRE(context->supports_device_write());
  scoped_disk_context disk_context(context);
  scoped_settings settings(enabled_settings());
  auto batch          = gpu_batch(compressible_table());
  auto const expected = digest(*batch);

  auto const rows         = static_cast<std::size_t>(expected.row_hashes.size());
  auto const device_bytes = batch->to_read_only().get_data()->get_size_in_bytes();

  move_to(batch, env().disk);
  REQUIRE(holds<sirius::compressed_disk_representation>(*batch));
  CHECK(env().disk->get_io_context() == context);
  std::string const path = [&] {
    auto ro         = batch->to_read_only();
    auto const& rep = ro.get_data()->cast<sirius::compressed_disk_representation>();
    CHECK(rep.header_bytes() > 0);
    // The format is not padded for direct IO: the host header and device payload meet here.
    CHECK(rep.header_bytes() % 4096 != 0);
    CHECK(rep.get_size_in_bytes() < device_bytes);
    CHECK(rep.get_uncompressed_data_size_in_bytes() == device_bytes);
    CHECK(fs::file_size(rep.path()) == rep.get_size_in_bytes());
    return rep.path();
  }();
  CHECK(fs::exists(path));
  auto clone = [&] {
    auto ro = batch->to_read_only();
    CHECK(sirius::representation_num_rows(*ro.get_data()) == rows);
    CHECK(sirius::representation_num_rows(ro.get_data()) == rows);
    return ro.get_data()->clone(env().stream);
  }();
  CHECK(clone->cast<sirius::compressed_disk_representation>().path() == path);
  auto last_clone = clone->clone(env().stream);
  CHECK(last_clone->cast<sirius::compressed_disk_representation>().path() == path);

  move_to(batch, env().gpu);
  REQUIRE(holds<cucascade::gpu_table_representation>(*batch));
  CHECK(digest(*batch) == expected);
  CHECK(env().disk->get_io_context() == context);
  // Replacing the original representation must not unlink a file that clones still own.
  CHECK(fs::exists(path));
  clone.reset();
  CHECK(fs::exists(path));
  last_clone.reset();
  CHECK_FALSE(fs::exists(path));
}

TEST_CASE("spill compression: a compressed host batch moves to disk without a decode",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }
#ifdef CUCASCADE_HAS_CUFILE
  auto const backend = GENERATE(cucascade::disk_io_backend::automatic,
                                cucascade::disk_io_backend::uring,
                                cucascade::disk_io_backend::cufile);
#else
  auto const backend =
    GENERATE(cucascade::disk_io_backend::automatic, cucascade::disk_io_backend::uring);
#endif
  CAPTURE(backend);
  auto context = make_spill_disk_context(backend);
  REQUIRE(context != nullptr);
  REQUIRE(context->supports_write());
  REQUIRE(context->supports_device_read());
  scoped_disk_context disk_context(context);
  scoped_settings settings(enabled_settings());
  auto batch          = gpu_batch(compressible_table());
  auto const expected = digest(*batch);

  move_to(batch, env().host);
  REQUIRE(holds<sirius::compressed_host_representation>(*batch));
  std::size_t header_bytes  = 0;
  std::size_t payload_bytes = 0;
  {
    auto ro         = batch->to_read_only();
    auto const& rep = ro.get_data()->cast<sirius::compressed_host_representation>();
    header_bytes    = rep.header().size();
    payload_bytes   = rep.get_size_in_bytes();
    CHECK(header_bytes % 4096 != 0);
    // The non-repeating string payload must span pinned-block write slices.
    std::size_t spans = 0;
    sirius::for_each_pinned_payload_span(rep.blob(),
                                         [&](std::byte const*, std::size_t) { ++spans; });
    CHECK(spans > 1);
  }
  move_to(batch, env().disk);
  REQUIRE(holds<sirius::compressed_disk_representation>(*batch));
  CHECK(env().disk->get_io_context() == context);
  std::string const path = [&] {
    auto ro         = batch->to_read_only();
    auto const& rep = ro.get_data()->cast<sirius::compressed_disk_representation>();
    CHECK(rep.header_bytes() == header_bytes);
    CHECK(rep.get_size_in_bytes() == header_bytes + payload_bytes);
    CHECK(fs::file_size(rep.path()) == rep.get_size_in_bytes());
    return rep.path();
  }();
  move_to(batch, env().gpu);
  REQUIRE(holds<cucascade::gpu_table_representation>(*batch));
  CHECK(digest(*batch) == expected);
  CHECK(env().disk->get_io_context() == context);
  CHECK_FALSE(fs::exists(path));
}

TEST_CASE("spill compression: the spill counters report stored bytes and reloads",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  auto& stats             = sirius::spill::io_stats::get();
  auto batch              = gpu_batch(compressible_table());
  auto const device_bytes = batch->to_read_only().get_data()->get_size_in_bytes();

  auto before = stats.snapshot();
  move_to(batch, env().host);
  auto const host_bytes = batch->to_read_only().get_data()->get_size_in_bytes();
  auto after            = stats.snapshot();
  CHECK(after.to_host_batches - before.to_host_batches == 1);
  CHECK(after.to_host_source_bytes - before.to_host_source_bytes == device_bytes);
  CHECK(after.to_host_stored_bytes - before.to_host_stored_bytes == host_bytes);
  CHECK(after.compressed_batches - before.compressed_batches == 1);
  CHECK(after.compressed_input_bytes - before.compressed_input_bytes == device_bytes);
  CHECK(after.compressed_output_bytes - before.compressed_output_bytes == host_bytes);
  // One store, compressed: its time is the host tier's and the compressed part's alike.
  CHECK(after.to_host_micros - before.to_host_micros ==
        after.compress_micros - before.compress_micros);
  // The encode ran under its reservation and reported its peak demand: once per column under
  // per-thread tracking.
  CHECK(after.encodes - before.encodes >= 1);
  CHECK(after.encode_reserved_bytes > before.encode_reserved_bytes);
  CHECK(after.encode_peak_demand_bytes > before.encode_peak_demand_bytes);

  // Already compressed: written out as is, which is not another compressed batch.
  before = after;
  move_to(batch, env().disk);
  auto const file_bytes = batch->to_read_only().get_data()->get_size_in_bytes();
  after                 = stats.snapshot();
  CHECK(file_bytes > host_bytes);  // the header travels with the payload
  CHECK(after.to_disk_batches - before.to_disk_batches == 1);
  CHECK(after.to_disk_source_bytes - before.to_disk_source_bytes == host_bytes);
  CHECK(after.to_disk_stored_bytes - before.to_disk_stored_bytes == file_bytes);
  CHECK(after.compressed_batches == before.compressed_batches);

  before = after;
  move_to(batch, env().gpu);
  after = stats.snapshot();
  CHECK(after.from_disk_batches - before.from_disk_batches == 1);
  CHECK(after.from_disk_stored_bytes - before.from_disk_stored_bytes == file_bytes);
  CHECK(after.from_disk_device_bytes - before.from_disk_device_bytes == device_bytes);
  CHECK(after.from_disk_compressed_batches - before.from_disk_compressed_batches == 1);
  CHECK(after.from_disk_compressed_stored_bytes - before.from_disk_compressed_stored_bytes ==
        file_bytes);
  CHECK(after.from_host_batches == before.from_host_batches);

  // A GPU batch written straight to disk compressed counts the file, not its device size.
  before = after;
  move_to(batch, env().disk);
  after                   = stats.snapshot();
  auto const direct_bytes = batch->to_read_only().get_data()->get_size_in_bytes();
  CHECK(direct_bytes < device_bytes);
  CHECK(after.to_disk_source_bytes - before.to_disk_source_bytes == device_bytes);
  CHECK(after.to_disk_stored_bytes - before.to_disk_stored_bytes == direct_bytes);
  CHECK(after.compressed_batches - before.compressed_batches == 1);

  SECTION("a batch that saves too little is counted as a fallback")
  {
    // Too few rows for a dictionary: no column of the batch compresses.
    std::vector<std::string> names;
    for (int i = 0; i < 256; ++i) {
      names.push_back("name" + std::to_string(i));
    }
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(utils::make_string_column(
      names, utils::default_stream(), utils::get_resource_ref(*env().gpu)));
    auto raw             = gpu_batch(std::make_unique<cudf::table>(std::move(columns)));
    auto const raw_bytes = raw->to_read_only().get_data()->get_size_in_bytes();
    before               = stats.snapshot();
    move_to(raw, env().host);
    after = stats.snapshot();
    CHECK(holds<cucascade::host_data_representation>(*raw));
    CHECK(after.declined_small_saving - before.declined_small_saving == 1);
    CHECK(after.uncompressed_fallback_bytes - before.uncompressed_fallback_bytes == raw_bytes);
    CHECK(after.compressed_batches == before.compressed_batches);
    CHECK(after.to_host_stored_bytes - before.to_host_stored_bytes ==
          raw->to_read_only().get_data()->get_size_in_bytes());
    // The uncompressed store is timed too, and its time holds the attempt that was given up.
    CHECK(after.compress_micros == before.compress_micros);
    CHECK(after.to_host_micros - before.to_host_micros >=
          after.fallback_micros - before.fallback_micros);
  }
}

TEST_CASE("spill compression: batches spill uncompressed when it does not apply",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }

  SECTION("disabled")
  {
    scoped_settings settings(spill_compression_settings{});
    auto batch = gpu_batch(compressible_table());
    move_to(batch, env().host);
    CHECK(holds<cucascade::host_data_representation>(*batch));
  }
  SECTION("smaller than min_batch_bytes")
  {
    auto s            = enabled_settings();
    s.min_batch_bytes = 1ull << 40;
    scoped_settings settings(s);
    auto batch = gpu_batch(compressible_table());
    move_to(batch, env().disk);
    CHECK(holds<cucascade::disk_data_representation>(*batch));
  }
  SECTION("the compressed form saves too little, once its columns are released")
  {
    scoped_settings settings(enabled_settings());
    // Random 64-bit values: bitpacking cannot shrink them.
    std::mt19937_64 rng{42};
    std::vector<std::int64_t> noise(1 << 20);
    for (auto& v : noise) {
      v = static_cast<std::int64_t>(rng());
    }
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(
      numeric_column(cudf::data_type{cudf::type_id::INT64}, noise, utils::default_stream()));
    auto batch          = gpu_batch(std::make_unique<cudf::table>(std::move(columns)));
    auto const expected = digest(*batch);
    move_to(batch, env().host);
    // Freed as it encoded, the batch has no uncompressed form left to spill instead.
    CHECK(holds<sirius::compressed_host_representation>(*batch));
    move_to(batch, env().gpu);
    CHECK(digest(*batch) == expected);
  }
  SECTION("a column has a type the spill format cannot record")
  {
    scoped_settings settings(enabled_settings());
    auto stream                    = utils::default_stream();
    auto mr                        = utils::get_resource_ref(*env().gpu);
    constexpr cudf::size_type rows = 1 << 20;
    std::vector<std::int64_t> keys(rows);
    std::vector<std::int32_t> offsets(rows + 1);
    std::iota(keys.begin(), keys.end(), std::int64_t{0});
    std::iota(offsets.begin(), offsets.end(), 0);
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, keys, stream));
    columns.push_back(cudf::make_lists_column(
      rows,
      numeric_column(cudf::data_type{cudf::type_id::INT32}, offsets, stream),
      numeric_column(cudf::data_type{cudf::type_id::INT32},
                     std::vector<std::int32_t>(keys.begin(), keys.end()),
                     stream),
      0,
      cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr)));
    auto batch = gpu_batch(std::make_unique<cudf::table>(std::move(columns)));
    move_to(batch, env().host);
    CHECK(holds<cucascade::host_data_representation>(*batch));
    move_to(batch, env().gpu);
    REQUIRE(holds<cucascade::gpu_table_representation>(*batch));
    auto ro         = batch->to_read_only();
    auto const view = ro.get_data()->cast<cucascade::gpu_table_representation>().get_table_view();
    CHECK(view.num_rows() == rows);
    CHECK(view.column(1).type().id() == cudf::type_id::LIST);
  }
  SECTION("no column has a compressing plan")
  {
    scoped_settings settings(enabled_settings());
    auto stream = utils::default_stream();
    // Too few rows for any string plan.
    std::vector<std::string> unique(1000);
    for (std::size_t i = 0; i < unique.size(); ++i) {
      unique[i] = "value_" + std::to_string(i);
    }
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(
      utils::make_string_column(unique, stream, utils::get_resource_ref(*env().gpu)));
    auto batch          = gpu_batch(std::make_unique<cudf::table>(std::move(columns)));
    auto const expected = digest(*batch);
    move_to(batch, env().host);
    CHECK(holds<cucascade::host_data_representation>(*batch));
    move_to(batch, env().gpu);
    CHECK(digest(*batch) == expected);
  }
}

TEST_CASE("spill IO: compressed disk conversion lazily adopts the shared default context",
          "[compression][spill][io]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  direct_spill_input input(false);
  auto const expected           = input.expected;
  auto const uncompressed_bytes = input.batch->to_read_only().get_data()->get_size_in_bytes();
  cucascade::memory::memory_space disk_space(cucascade::memory::disk_memory_space_config{
    .disk_id = 99, .memory_capacity = 4ull << 30, .mount_paths = env().dir.string()});
  // Do not use scoped_disk_context: only the compressed converter may install it.
  REQUIRE(disk_space.get_io_context() == nullptr);

  auto ro   = input.batch->to_read_only();
  auto disk = input.registry.convert<sirius::compressed_disk_representation>(
    *ro.get_data(), &disk_space, env().stream);
  REQUIRE(disk != nullptr);
  CHECK(&disk->get_memory_space() == &disk_space);
  CHECK(disk->get_size_in_bytes() < uncompressed_bytes);
  auto adopted = disk_space.get_io_context();
  REQUIRE(adopted != nullptr);
  // The shared context of the mount: what another space on it adopts.
  CHECK(adopted == cucascade::resolve_disk_io_context(*env().disk));
  auto const path = disk->path();
  CHECK(fs::exists(path));

  auto decoded =
    input.registry.convert<cucascade::gpu_table_representation>(*disk, env().gpu, env().stream);
  CHECK(digest(decoded->get_table_view()) == expected);
  CHECK(disk_space.get_io_context() == adopted);
  disk.reset();
  CHECK_FALSE(fs::exists(path));
}

TEST_CASE("spill IO: each disk conversion submits exactly one vectored request",
          "[compression][spill][io]")
{
  if (!has_gpu()) { return; }
  auto const via_host = GENERATE(false, true);
  CAPTURE(via_host);
  scoped_settings settings(enabled_settings());
  auto context = std::make_shared<sirius::test::spill_io_test_context>();
  scoped_disk_context install(context);
  direct_spill_input input(via_host);
  auto const expected = input.expected;

  auto disk           = input.to_disk();
  auto const observed = context->observed();
  CHECK(observed.calls == 1);
  if (via_host) {
    CHECK(observed.host_slices > 1);  // Header plus pinned payload blocks.
    CHECK(observed.device_slices == 0);
  } else {
    // The header, and the zeros after the last aligned buffer; the payload stays on the device.
    CHECK(observed.host_slices <= 2);
    CHECK(observed.device_slices > 0);
  }
  // The direct route skips the gaps between aligned payload buffers.
  CHECK(observed.requested_bytes <= disk->get_size_in_bytes());
  CHECK(observed.requested_bytes > disk->get_size_in_bytes() - disk->get_size_in_bytes() / 8);
  CHECK(observed.inner_bytes == observed.requested_bytes);
  CHECK(observed.header_bytes == disk->header_bytes());
  CHECK(observed.last_path == disk->path());
  CHECK(fs::file_size(disk->path()) == disk->get_size_in_bytes());
  auto decoded =
    input.registry.convert<cucascade::gpu_table_representation>(*disk, env().gpu, env().stream);
  CHECK(digest(decoded->get_table_view()) == expected);
}

TEST_CASE("spill IO: incorrect counts and failures reject both disk conversion routes",
          "[compression][spill][io]")
{
  if (!has_gpu()) { return; }
  using context_type  = sirius::test::spill_io_test_context;
  auto const via_host = GENERATE(false, true);
  auto const failure =
    GENERATE(context_type::completion::short_count, context_type::completion::failure);
  CAPTURE(via_host, static_cast<int>(failure));
  scoped_settings settings(enabled_settings());
  auto context              = std::make_shared<context_type>();
  context->write_completion = failure;
  scoped_disk_context install(context);
  direct_spill_input input(via_host);
  auto const before = sirius::spill::io_stats::get().snapshot();

  if (failure == context_type::completion::short_count) {
    REQUIRE_THROWS_WITH(input.to_disk(),
                        Catch::Matchers::ContainsSubstring("compressed spill IO transferred"));
  } else {
    REQUIRE_THROWS_WITH(input.to_disk(), "injected spill write failure");
  }
  // The GPU batch encoded and its write failed: a failure of the store, not of the encoder.
  // Writing out a batch that is already compressed is no compression attempt, so none is counted.
  auto const after = sirius::spill::io_stats::get().snapshot();
  CHECK(after.compressed_store_failed - before.compressed_store_failed == (via_host ? 0u : 1u));
  CHECK(after.encode_failed == before.encode_failed);
  auto const observed = context->observed();
  CHECK(observed.calls == 1);
  CHECK(observed.requested_bytes > 0);
  // The real write drained before either injected result was delivered.
  CHECK(observed.inner_bytes == observed.requested_bytes);
  REQUIRE_FALSE(observed.last_path.empty());
  CHECK_FALSE(fs::exists(observed.last_path));
  REQUIRE(holds<cucascade::gpu_table_representation>(*input.batch));
  CHECK(digest(*input.batch) == input.expected);
}

// A grant exists only inside scoped_spill_release::run, so it cannot outlive the batch's lock.
static_assert(!std::is_constructible_v<sirius::compression::scoped_spill_release,
                                       cucascade::mutable_data_batch&>);
static_assert(!std::is_move_constructible_v<sirius::compression::scoped_spill_release>);

TEST_CASE("spill compression: a grant holds the batch's exclusive access until run returns",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  direct_spill_input input(false);
  auto mut = input.batch->to_mutable();
  sirius::compression::scoped_spill_release::run(mut, [&](auto& release) {
    // Giving up the caller's accessor gives up nothing: the grant holds the access.
    CHECK(cucascade::data_batch::to_idle(std::move(mut)) == nullptr);
    CHECK_FALSE(input.batch->try_to_read_only().has_value());
    CHECK(release.batch_id() == input.batch->get_batch_id());
  });
  CHECK(mut.get_data() != nullptr);
  CHECK_FALSE(input.batch->try_to_read_only().has_value());
  auto const idle = cucascade::data_batch::to_idle(std::move(mut));
  CHECK(idle == input.batch);
  CHECK(input.batch->try_to_read_only().has_value());
}

TEST_CASE("spill IO: a released batch whose write fails is rebuilt for its spiller",
          "[compression][spill][io]")
{
  if (!has_gpu()) { return; }
  using context_type = sirius::test::spill_io_test_context;
  scoped_settings settings(enabled_settings());
  auto context              = std::make_shared<context_type>();
  context->write_completion = context_type::completion::failure;
  scoped_disk_context install(context);
  direct_spill_input input(false);

  auto mut            = input.batch->to_mutable();
  auto const& source  = *mut.get_data();
  auto const restored = sirius::compression::scoped_spill_release::run(mut, [&](auto& release) {
    REQUIRE_THROWS_AS(input.registry.convert<sirius::compressed_disk_representation>(
                        source, env().disk, env().stream),
                      sirius::compression::spill_source_released);
    return release.restored();
  });
  REQUIRE(restored != nullptr);
  CHECK(digest(restored->view()) == input.expected);
}

TEST_CASE("spill IO: unsupported write capabilities reject before submission",
          "[compression][spill][io]")
{
  if (!has_gpu()) { return; }
  auto const via_host = GENERATE(false, true);
  CAPTURE(via_host);
  scoped_settings settings(enabled_settings());
  auto context = std::make_shared<sirius::test::spill_io_test_context>();
  scoped_disk_context install(context);
  direct_spill_input input(via_host);

  SECTION("no host write support")
  {
    context->write_enabled = false;
    REQUIRE_THROWS_WITH(input.to_disk(), Catch::Matchers::ContainsSubstring("cannot write"));
  }
  SECTION("no device write support")
  {
    context->device_write_enabled = false;
    if (via_host) {
      // Flushing an already compressed host batch must not require device writes.
      auto disk = input.to_disk();
      CHECK(context->observed().calls == 1);
      CHECK(context->observed().device_slices == 0);
      return;
    }
    REQUIRE_THROWS_WITH(input.to_disk(), Catch::Matchers::ContainsSubstring("cannot write"));
  }
  CHECK(context->observed().calls == 0);
  CHECK(context->observed().last_path.empty());
}

TEST_CASE("spill IO: delayed failed submission retains the file and encoded buffers until drain",
          "[compression][spill][io]")
{
  if (!has_gpu()) { return; }
  using namespace std::chrono_literals;
  scoped_settings settings(enabled_settings());
  auto context              = std::make_shared<sirius::test::spill_io_test_context>();
  context->write_completion = sirius::test::spill_io_test_context::completion::failure;
  context->gate             = std::make_shared<sirius::test::spill_write_gate>();
  scoped_disk_context install(context);
  direct_spill_input input(false);
  auto const expected           = input.expected;
  auto const uncompressed_bytes = input.batch->to_read_only().get_data()->get_size_in_bytes();

  sirius::test::joined_spill_task<std::unique_ptr<sirius::compressed_disk_representation>>
    conversion(context->gate, [&] { return input.to_disk(); });
  REQUIRE(context->gate->submitted.wait_for(30s) == std::future_status::ready);
  auto const submitted = context->observed();
  REQUIRE(submitted.calls == 1);
  REQUIRE(submitted.device_slices > 0);
  REQUIRE_FALSE(submitted.last_path.empty());
  CHECK(conversion.result.wait_for(50ms) == std::future_status::timeout);
  CHECK(fs::exists(submitted.last_path));
  CHECK(context->observed().inner_bytes == 0);

  // Only now may the worker read the converter's encoded header/device buffers.
  context->gate->allow_submit();
  REQUIRE(context->gate->inner_completed.wait_for(30s) == std::future_status::ready);
  auto const drained = context->observed();
  REQUIRE(drained.inner_bytes == drained.requested_bytes);
  CHECK(conversion.result.wait_for(50ms) == std::future_status::timeout);
  REQUIRE(fs::exists(drained.last_path));

  // Decode a copy of the physically written image while the original future is
  // still pending. Matching the input proves the encoded buffers survived the
  // delayed consumption, rather than merely checking that their addresses existed.
  auto const copy_path = drained.last_path + ".drained-copy";
  REQUIRE(fs::copy_file(drained.last_path, copy_path));
  {
    sirius::compressed_disk_representation copy(
      *env().disk,
      copy_path,
      drained.header_bytes,
      drained.requested_bytes,
      uncompressed_bytes,
      static_cast<std::int64_t>(expected.row_hashes.size()));
    auto decoded =
      input.registry.convert<cucascade::gpu_table_representation>(copy, env().gpu, env().stream);
    CHECK(digest(decoded->get_table_view()) == expected);
  }
  CHECK_FALSE(fs::exists(copy_path));
  CHECK(fs::exists(drained.last_path));

  context->gate->allow_completion();
  REQUIRE(conversion.result.wait_for(30s) == std::future_status::ready);
  REQUIRE_THROWS_WITH(conversion.result.get(), "injected spill write failure");
  CHECK_FALSE(fs::exists(drained.last_path));
}

TEST_CASE("spill IO: unexpected unwinding drains the outstanding request before its owners",
          "[compression][spill][io]")
{
  using namespace std::chrono_literals;
  auto gate = std::make_shared<sirius::test::spill_write_gate>();
  cucascade::exec::promise<std::size_t> completion;
  auto future = completion.get_semi_future();
  std::atomic<bool> owner_destroyed{false};
  std::atomic<bool> saw_live_owner{false};

  // Declare the producer first: the conversion is joined before captured owners
  // can disappear, and either task's destructor releases both gate phases.
  sirius::test::joined_spill_task<void> producer(gate, [&] {
    gate->wait_to_submit();
    saw_live_owner.store(!owner_destroyed.load());
    completion.set_value(std::size_t{1});
  });
  sirius::test::joined_spill_task<void> unwinding(gate, [&, future = std::move(future)]() mutable {
    struct owner {
      std::atomic<bool>& destroyed;
      ~owner() { destroyed.store(true); }
    } buffers{owner_destroyed};
    sirius::compression::detail::spill_request request{std::move(future)};
    gate->submitted_promise.set_value();
    throw std::runtime_error("unwind after submitting spill");
  });

  REQUIRE(gate->submitted.wait_for(30s) == std::future_status::ready);
  CHECK(unwinding.result.wait_for(50ms) == std::future_status::timeout);
  CHECK_FALSE(owner_destroyed.load());
  gate->allow_submit();
  REQUIRE(unwinding.result.wait_for(30s) == std::future_status::ready);
  CHECK_THROWS_WITH(unwinding.result.get(), "unwind after submitting spill");
  CHECK(saw_live_owner.load());
  CHECK(owner_destroyed.load());
}

TEST_CASE("spill IO: direct disk decode rejects a truncated header or payload",
          "[compression][spill][io]")
{
  if (!has_gpu()) { return; }
  auto const truncate_header     = GENERATE(true, false);
  auto const truncate_after_open = GENERATE(false, true);
  CAPTURE(truncate_header, truncate_after_open);
  scoped_settings settings(enabled_settings());
  auto context = std::make_shared<sirius::test::spill_io_test_context>();
  scoped_disk_context install(context);
  direct_spill_input input(false);
  auto disk       = input.to_disk();
  auto const path = disk->path();
  REQUIRE(disk->header_bytes() > 1);
  REQUIRE(disk->get_size_in_bytes() > disk->header_bytes());
  // Leave a complete header for the payload case, but no payload byte at all.
  auto const truncated_bytes = truncate_header ? disk->header_bytes() - 1 : disk->header_bytes();
  if (!truncate_after_open) { fs::resize_file(path, truncated_bytes); }
  // Explicitly reopen for reading: this is never the writable object whose size grew with
  // note_written(). Test both an accurate truncated size and a size made stale after open.
  auto reopened = context->open_io_object(path);
  REQUIRE_FALSE(reopened->writable());
  REQUIRE(reopened->size() == (truncate_after_open ? disk->get_size_in_bytes() : truncated_bytes));
  if (truncate_after_open) { fs::resize_file(path, truncated_bytes); }
  context->next_read_object = reopened;
  auto decode               = [&] {
    return input.registry.convert<cucascade::gpu_table_representation>(
      *disk, env().gpu, env().stream);
  };
  if (truncate_after_open && !truncate_header) {
    // A stale open promised payload bytes that no longer exist. The reactor must report
    // its physical short read as EIO, rather than expose a partly filled device buffer.
    try {
      (void)decode();
      FAIL("a payload truncated after open must fail IO");
    } catch (std::system_error const& error) {
      CHECK(error.code() == std::errc::io_error);
    }
  } else {
    REQUIRE_THROWS_WITH(decode(),
                        Catch::Matchers::ContainsSubstring("compressed spill IO transferred"));
  }
  CHECK(context->next_read_object == nullptr);  // The decode consumed exactly this fresh open.
  auto const observed = context->observed();
  CHECK(observed.read_opens == 2);
  CHECK(observed.opened_read_size == reopened->size());
  CHECK(observed.host_read_calls == 1);
  if (truncate_header) {
    CHECK(observed.host_read_bytes == truncated_bytes);
    CHECK(observed.device_read_calls == 0);  // Rejected by byte count before header parsing.
  } else {
    CHECK(observed.host_read_bytes == disk->header_bytes());
    CHECK(observed.device_read_calls == 1);
    CHECK(observed.device_read_bytes == 0);  // Short count or EIO: no payload reaches decode.
  }
  // A failed decode does not consume the source representation or orphan its file.
  CHECK(fs::exists(path));
  disk.reset();
  CHECK_FALSE(fs::exists(path));
}

TEST_CASE("spill compression: strings encode with a dictionary trained for their column",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  namespace detail = sirius::compression::detail;
  int edge         = 0;
  sirius::compression::spill_source const source{sirius::make_query_id(0xd1c7), &edge};

  // Text from a small vocabulary, one-byte flags, and sorted keys.
  constexpr std::size_t rows = 200'000;
  auto make_table            = [&](std::uint64_t seed, bool words) {
    static constexpr char const* vocabulary[] = {"furiously",
                                                 "carefully",
                                                 "regular",
                                                 "pending",
                                                 "ironic",
                                                 "deposits",
                                                 "accounts",
                                                 "packages",
                                                 "requests",
                                                 "quickly",
                                                 "express",
                                                 "final",
                                                 "blithely",
                                                 "special"};
    std::mt19937_64 rng{seed};
    std::vector<std::string> text(rows), flags(rows);
    std::vector<std::int64_t> keys(rows);
    for (std::size_t i = 0; i < rows; ++i) {
      if (words) {
        for (std::size_t w = 0, n = 4 + rng() % 6; w < n; ++w) {
          text[i] += (w ? " " : "") + std::string(vocabulary[rng() % std::size(vocabulary)]);
        }
      } else {
        for (int c = 0; c < 24; ++c) {
          text[i] += "0123456789abcdef"[rng() % 16];
        }
      }
      flags[i] = std::string(1, "AFNOR"[rng() % 5]);
      keys[i]  = static_cast<std::int64_t>(i);
    }
    auto stream = utils::default_stream();
    auto mr     = utils::get_resource_ref(*env().gpu);
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(utils::make_string_column(text, stream, mr));
    columns.push_back(utils::make_string_column(flags, stream, mr));
    columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, keys, stream));
    return std::make_unique<cudf::table>(std::move(columns));
  };
  auto round_trip = [&](std::unique_ptr<cudf::table> table) {
    auto batch          = gpu_batch(std::move(table));
    auto const expected = digest(*batch);
    spill_from(batch, env().host, source);
    REQUIRE(holds<sirius::compressed_host_representation>(*batch));
    auto const bytes = stored_bytes(*batch);
    move_to(batch, env().gpu);
    CHECK(digest(*batch) == expected);
    return bytes;
  };

  // The first batch takes the default plans and trains the text column, not the flags.
  auto const default_bytes = round_trip(make_table(1, true));
  detail::wait_for_spill_onpair_training();
  REQUIRE(detail::spill_onpair_dictionaries() == 1);

  // Later batches of the column encode with its dictionary.
  auto const onpair_bytes = round_trip(make_table(2, true));
  CHECK(onpair_bytes < default_bytes);
  CHECK(detail::spill_onpair_dictionaries() == 1);

  // Data the dictionary does not fit drops it, and the next batch trains anew.
  round_trip(make_table(3, false));
  CHECK(detail::spill_onpair_dictionaries() == 0);
  round_trip(make_table(4, true));
  detail::wait_for_spill_onpair_training();
  CHECK(detail::spill_onpair_dictionaries() == 1);

  sirius::compression::erase_spill_query_state(source.query);
  CHECK(detail::spill_onpair_dictionaries() == 0);
}

TEST_CASE("spill compression: strings that OnPair does not compress better keep ans",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  namespace detail = sirius::compression::detail;
  int edge         = 0;
  sirius::compression::spill_source const source{sirius::make_query_id(0xa45), &edge};

  // Random hex digits: ans codes each in about 4 bits, which OnPair's tokens do not beat.
  constexpr std::size_t rows = 200'000;
  auto round_trip            = [&](std::uint64_t seed) {
    std::mt19937_64 rng{seed};
    std::vector<std::string> text(rows);
    std::vector<std::int64_t> keys(rows);
    for (std::size_t i = 0; i < rows; ++i) {
      for (int c = 0; c < 24; ++c) {
        text[i] += "0123456789abcdef"[rng() % 16];
      }
      keys[i] = static_cast<std::int64_t>(i);
    }
    auto stream = utils::default_stream();
    auto mr     = utils::get_resource_ref(*env().gpu);
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(utils::make_string_column(text, stream, mr));
    columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, keys, stream));
    auto batch          = gpu_batch(std::make_unique<cudf::table>(std::move(columns)));
    auto const expected = digest(*batch);
    spill_from(batch, env().host, source);
    REQUIRE(holds<sirius::compressed_host_representation>(*batch));
    auto const bytes = stored_bytes(*batch);
    move_to(batch, env().gpu);
    CHECK(digest(*batch) == expected);
    return bytes;
  };

  // The first batch takes ans and trains; the first OnPair batch compresses worse and drops it.
  auto const ans_bytes = round_trip(1);
  detail::wait_for_spill_onpair_training();
  REQUIRE(detail::spill_onpair_dictionaries() == 1);
  CHECK(round_trip(2) > ans_bytes);
  CHECK(detail::spill_onpair_dictionaries() == 0);

  // Later batches keep ans and train no more.
  auto const later_bytes = round_trip(3);
  detail::wait_for_spill_onpair_training();
  CHECK(detail::spill_onpair_dictionaries() == 0);
  CHECK(later_bytes < ans_bytes * 21 / 20);
  CHECK(later_bytes > ans_bytes * 19 / 20);

  sirius::compression::erase_spill_query_state(source.query);
}

TEST_CASE("spill compression: columns released as they encode", "[compression][spill]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  auto* gpu_mr                = env().gpu->get_memory_resource_of<cucascade::memory::Tier::GPU>();
  auto const allocated_before = gpu_mr->get_total_allocated_bytes();
  auto const reserved_before  = gpu_mr->get_total_reserved_bytes();

  auto batch          = gpu_batch(compressible_table());
  auto const expected = digest(*batch);
  move_to(batch, env().host);
  REQUIRE(holds<sirius::compressed_host_representation>(*batch));
  // Each column is freed off the encode's reservation, so the pool's count goes back down.
  CHECK(gpu_mr->get_total_allocated_bytes() == allocated_before);
  CHECK(gpu_mr->get_total_reserved_bytes() == reserved_before);

  move_to(batch, env().gpu);
  REQUIRE(holds<cucascade::gpu_table_representation>(*batch));
  CHECK(digest(*batch) == expected);
}

/// Device memory that notes, at its first free, how many column encodes had finished.
struct first_free_resource {
  struct state {
    explicit state(::cuda::mr::device_resource_ref upstream) : upstream(upstream) {}
    ::cuda::mr::device_resource_ref upstream;
    std::atomic<std::int64_t> encodes_at_first_free{-1};
  };
  std::shared_ptr<state> shared;

  void* allocate_sync(std::size_t bytes, std::size_t alignment)
  {
    return shared->upstream.allocate_sync(bytes, alignment);
  }

  void deallocate_sync(void* pointer, std::size_t bytes, std::size_t alignment) noexcept
  {
    note_free();
    shared->upstream.deallocate_sync(pointer, bytes, alignment);
  }

  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment)
  {
    return shared->upstream.allocate(stream, bytes, alignment);
  }

  void deallocate(::cuda::stream_ref stream,
                  void* pointer,
                  std::size_t bytes,
                  std::size_t alignment) noexcept
  {
    note_free();
    shared->upstream.deallocate(stream, pointer, bytes, alignment);
  }

  void note_free() noexcept
  {
    std::int64_t none = -1;
    shared->encodes_at_first_free.compare_exchange_strong(
      none, static_cast<std::int64_t>(sirius::spill::io_stats::get().snapshot().encodes));
  }

  friend void get_property(first_free_resource const&, ::cuda::mr::device_accessible) noexcept {}
  bool operator==(first_free_resource const& other) const noexcept
  {
    return shared == other.shared;
  }
};

static_assert(std::constructible_from<::cuda::mr::device_resource_ref, first_free_resource&>);

TEST_CASE("spill compression: a released column is freed before the last column encodes",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  auto stream = utils::default_stream();
  first_free_resource resource{
    std::make_shared<first_free_resource::state>(utils::get_resource_ref(*env().gpu))};

  constexpr std::size_t columns = 64;
  constexpr std::size_t rows    = 1 << 16;
  std::vector<std::int64_t> values(rows);
  std::vector<std::unique_ptr<cudf::column>> table_columns;
  for (std::size_t c = 0; c < columns; ++c) {
    for (std::size_t i = 0; i < rows; ++i) {
      values[i] = static_cast<std::int64_t>(i * (c + 1));
    }
    auto column = cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT64},
                                                static_cast<cudf::size_type>(rows),
                                                cudf::mask_state::UNALLOCATED,
                                                stream,
                                                ::cuda::mr::device_resource_ref{resource});
    REQUIRE(cudaMemcpy(column->mutable_view().head(),
                       values.data(),
                       rows * sizeof(std::int64_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    table_columns.push_back(std::move(column));
  }
  auto batch          = gpu_batch(std::make_unique<cudf::table>(std::move(table_columns)));
  auto const expected = digest(*batch);

  auto const encodes_before = sirius::spill::io_stats::get().snapshot().encodes;
  move_to(batch, env().host);
  REQUIRE(holds<sirius::compressed_host_representation>(*batch));
  REQUIRE(sirius::spill::io_stats::get().snapshot().encodes == encodes_before + columns);
  auto const at_first_free = resource.shared->encodes_at_first_free.load();
  REQUIRE(at_first_free >= 0);
  CHECK(static_cast<std::uint64_t>(at_first_free) < encodes_before + columns);

  move_to(batch, env().gpu);
  REQUIRE(holds<cucascade::gpu_table_representation>(*batch));
  CHECK(digest(*batch) == expected);
}

TEST_CASE("spill compression: a released batch claims the staging its padded columns take",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  auto stream = utils::default_stream();

  // INT32 and INT64 columns of these rows take 4 bytes less than 64 blocks; stored as is, the
  // INT32 one is padded by 12, so the payload needs a 65th.
  constexpr std::size_t rows = 5'592'405;
  constexpr std::size_t block =
    cucascade::memory::fixed_size_host_memory_resource::default_block_size;
  std::vector<std::size_t> const column_bytes{rows * 4, rows * 8};
  REQUIRE(column_bytes[0] + column_bytes[1] == 64 * block - 4);

  std::mt19937_64 rng(7);
  std::vector<std::int32_t> narrow(rows);
  std::vector<std::int64_t> wide(rows);
  for (std::size_t i = 0; i < rows; ++i) {
    wide[i]   = static_cast<std::int64_t>(rng());
    narrow[i] = static_cast<std::int32_t>(wide[i] >> 32);
  }
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT32}, narrow, stream));
  columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, wide, stream));
  auto batch          = gpu_batch(std::make_unique<cudf::table>(std::move(columns)));
  auto const expected = digest(*batch);

  move_to(batch, env().host);
  REQUIRE(holds<sirius::compressed_host_representation>(*batch));
  auto const payload = batch->to_read_only().get_data()->get_size_in_bytes();
  CHECK(payload > 64 * block);
  CHECK(payload <= sirius::compression::spill_staging_bytes(column_bytes));

  move_to(batch, env().gpu);
  REQUIRE(holds<cucascade::gpu_table_representation>(*batch));
  CHECK(digest(*batch) == expected);
}

TEST_CASE("spill compression: the padding of a staged payload is zero, whatever its blocks held",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  auto* host_mr = env().host->get_memory_resource_of<cucascade::memory::Tier::HOST>();
  REQUIRE(host_mr != nullptr);

  {
    // Every free block, and so every block the spill takes, holds the pattern.
    auto const blocks = std::max<std::size_t>(host_mr->get_free_blocks(), 64);
    auto held         = host_mr->allocate_multiple_blocks(blocks * host_mr->get_block_size());
    for (std::size_t b = 0; b < held->size(); ++b) {
      std::memset(held->at(b).data(), 0xAB, held->block_size());
    }
  }
  auto batch = gpu_batch(compressible_table());
  move_to(batch, env().host);
  REQUIRE(holds<sirius::compressed_host_representation>(*batch));
  auto ro         = batch->to_read_only();
  auto const& rep = ro.get_data()->cast<sirius::compressed_host_representation>();
  std::vector<std::byte> payload;
  sirius::for_each_pinned_payload_span(rep.blob(), [&](std::byte const* data, std::size_t n) {
    payload.insert(payload.end(), data, data + n);
  });

  // The header's buffers are the bytes a decode reads; the rest is padding.
  auto stream = utils::default_stream();
  std::vector<char> read(payload.size(), 0);
  std::string error;
  std::atomic<bool> fetch_failed{false};
  auto const table = simpatico::read_compressed_table_from_memory(
    rep.header(),
    [&](std::uint64_t offset, std::size_t size, void* dst, ::cuda::stream_ref s) {
      if (offset + size > payload.size() ||
          cudaMemcpyAsync(dst, payload.data() + offset, size, cudaMemcpyHostToDevice, s.get()) !=
            cudaSuccess) {
        fetch_failed = true;
        return;
      }
      std::fill_n(read.begin() + static_cast<std::ptrdiff_t>(offset), size, 1);
    },
    stream,
    utils::get_resource_ref(*env().gpu),
    &error);
  stream.sync();
  REQUIRE(error.empty());
  REQUIRE_FALSE(fetch_failed);
  std::size_t padding = 0, nonzero = 0;
  for (std::size_t i = 0; i < payload.size(); ++i) {
    if (read[i] == 0) {
      ++padding;
      if (payload[i] != std::byte{0}) { ++nonzero; }
    }
  }
  REQUIRE(padding > 0);
  CHECK(nonzero == 0);
}

TEST_CASE("spill compression: a released batch needs headroom for its largest column only",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  auto stream = utils::default_stream();

  constexpr std::size_t rows    = 8 << 20;
  constexpr std::size_t columns = 8;
  std::vector<std::unique_ptr<cudf::column>> table_columns;
  std::vector<std::int64_t> keys(rows);
  for (std::size_t c = 0; c < columns; ++c) {
    for (std::size_t i = 0; i < rows; ++i) {
      keys[i] = static_cast<std::int64_t>(i * (c + 1));
    }
    table_columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, keys, stream));
  }
  auto batch          = gpu_batch(std::make_unique<cudf::table>(std::move(table_columns)));
  auto const expected = digest(*batch);
  auto const bytes    = batch->to_read_only().get_data()->get_size_in_bytes();
  // Batch-wide headroom at the default fraction is out of reach, a column's share is not.
  REQUIRE(env().gpu->make_reservation_or_null(bytes * 3 / 2) == nullptr);

  move_to(batch, env().host);
  REQUIRE(holds<sirius::compressed_host_representation>(*batch));
  auto ro = batch->to_read_only();
  CHECK(ro.get_data()->get_size_in_bytes() < bytes / 4);
  // convert() would reserve the batch's size besides what the decode allocates, which together
  // exceed this pool.
  auto restored = sirius::converter_registry::get().convert<cucascade::gpu_table_representation>(
    *ro.get_data(), env().gpu, stream);
  CHECK(digest(restored->cast<cucascade::gpu_table_representation>().get_table_view()) == expected);
}

TEST_CASE("spill compression: concurrent released spills wait for each other's headroom",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  constexpr std::size_t nbatches = 8, threads = 8;
  std::vector<rmm::cuda_stream> streams(threads);
  std::atomic<int> failed{0}, uncompressed{0};
  // Once kernels are compiled and plans cached, the spills overlap the most.
  for (int round = 0; round < 3; ++round) {
    std::vector<std::shared_ptr<cucascade::data_batch>> batches;
    for (std::size_t b = 0; b < nbatches; ++b) {
      batches.push_back(gpu_batch(compressible_table()));
    }
    auto const expected = digest(*batches.front());
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);

    // Together their encodes would hold more headroom than the pool has left.
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> workers;
    for (std::size_t t = 0; t < threads; ++t) {
      workers.emplace_back([&, t] {
        for (std::size_t i; (i = next.fetch_add(1)) < nbatches;) {
          sirius::convertible_data_batch convertible(batches[i]);
          if (!convertible.convert({env().host}, streams[t], *env().mgr, true).has_value()) {
            failed.fetch_add(1);
          } else if (!holds<sirius::compressed_host_representation>(*batches[i])) {
            uncompressed.fetch_add(1);
          }
        }
        streams[t].synchronize();
      });
    }
    for (auto& w : workers) {
      w.join();
    }
    REQUIRE(failed.load() == 0);
    move_to(batches.front(), env().gpu);
    CHECK(digest(*batches.front()) == expected);
  }
  CHECK(uncompressed.load() == 0);
}

TEST_CASE("spill compression: a released batch follows the fraction settings",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }
  auto s              = enabled_settings();
  auto batch          = gpu_batch(compressible_table());
  auto const expected = digest(*batch);

  SECTION("an unreachable encode headroom spills it uncompressed")
  {
    s.encode_reserve_fraction = 1e6;
    scoped_settings settings(s);
    move_to(batch, env().host);
    CHECK(holds<cucascade::host_data_representation>(*batch));
  }
  SECTION("it stays compressed whatever its ratio")
  {
    s.max_compressed_fraction = 0;
    scoped_settings settings(s);
    move_to(batch, env().host);
    CHECK(holds<sirius::compressed_host_representation>(*batch));
  }
  move_to(batch, env().gpu);
  CHECK(digest(*batch) == expected);
}

namespace {

/// Reads the batch each time a probe callback exposes it, as batch telemetry does.
struct reading_probe : cucascade::idata_batch_probe {
  std::shared_ptr<std::vector<std::size_t>> sizes;
  explicit reading_probe(std::shared_ptr<std::vector<std::size_t>> s) : sizes(std::move(s)) {}
  void conversion_completed(cucascade::idata_representation const& data, bool) noexcept override
  {
    sizes->push_back(data.get_size_in_bytes());
  }
  void data_replaced(cucascade::idata_representation const& data) noexcept override
  {
    sizes->push_back(data.get_size_in_bytes());
  }
};

}  // namespace

TEST_CASE("spill compression: quent records a compressed spill and its restore",
          "[compression][spill][telemetry]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  auto const out_dir =
    fs::temp_directory_path() / ("sirius_spill_quent_" + std::to_string(::getpid()));
  fs::remove_all(out_dir);
  sirius::telemetry_config config;
  config.enable_quent     = true;
  config.output_directory = out_dir.string();
  config.engine_name      = "spill-test";
  {
    auto context = sirius::telemetry::telemetry_context::create(
      sirius::telemetry::make_quent_context(config), config, env().mgr.get());
    auto stream = utils::default_stream();
    auto batch  = sirius::make_data_batch(compressible_table(),
                                         *env().gpu,
                                         stream,
                                         sirius::telemetry::batch_telemetry_info{context.get()});
    batch->to_mutable().get_data()->record_writer_event(stream);
    auto const expected = digest(*batch);
    move_to(batch, env().host);
    REQUIRE(holds<sirius::compressed_host_representation>(*batch));
    move_to(batch, env().gpu);
    CHECK(digest(*batch) == expected);

    // Too few rows for a dictionary: the spill declines, and the batch spills uncompressed.
    std::vector<std::string> names;
    for (int i = 0; i < 256; ++i) {
      names.push_back("name" + std::to_string(i));
    }
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(
      utils::make_string_column(names, stream, utils::get_resource_ref(*env().gpu)));
    auto declined = sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                            *env().gpu,
                                            stream,
                                            sirius::telemetry::batch_telemetry_info{context.get()});
    declined->to_mutable().get_data()->record_writer_event(stream);
    move_to(declined, env().host);
    REQUIRE(holds<cucascade::host_data_representation>(*declined));
  }  // The context flushes the ndjson files.

  // Each batch's states by sequence number, from lines like
  // {"id":"…","timestamp":…,"data":{"Stationary":{"seq":1,…
  std::map<std::string, std::map<int, std::string>> states;
  std::regex const state(R"re(^\{"id":"([^"]+)".*"data":\{"(\w+)":\{"seq":(\d+))re");
  for (auto const& entry : fs::recursive_directory_iterator(out_dir)) {
    if (!entry.is_regular_file() || entry.path().extension() != ".ndjson" ||
        entry.path().parent_path().filename() != "DataBatch") {
      continue;
    }
    std::ifstream in(entry.path());
    for (std::string line; std::getline(in, line);) {
      if (std::smatch m; std::regex_search(line, m, state)) {
        states[m[1].str()][std::stoi(m[3].str())] = m[2].str();
      }
    }
  }
  fs::remove_all(out_dir);
  std::vector<std::vector<std::string>> sequences;
  for (auto const& [id, by_seq] : states) {
    auto& sequence = sequences.emplace_back();
    for (auto const& [seq, name] : by_seq) {
      sequence.push_back(name);
    }
  }
  std::sort(sequences.begin(), sequences.end());
  // Both spills, the compressed one and the one that declined, are in transit until the batch
  // holds their result.
  std::vector<std::string> const spilled_and_restored{"Constructed",
                                                      "Stationary",
                                                      "InTransit",
                                                      "Stationary",
                                                      "InTransit",
                                                      "Stationary",
                                                      "Destructed"};
  CHECK(sequences ==
        std::vector<std::vector<std::string>>{spilled_and_restored, spilled_and_restored});
}

TEST_CASE("spill compression: a released spill that fails leaves its probe a readable batch",
          "[compression][spill][io]")
{
  if (!has_gpu()) { return; }
  using context_type = sirius::test::spill_io_test_context;
  scoped_settings settings(enabled_settings());
  auto context              = std::make_shared<context_type>();
  context->write_completion = context_type::completion::failure;
  scoped_disk_context install(context);

  auto stream = utils::default_stream();
  auto sizes  = std::make_shared<std::vector<std::size_t>>();
  auto batch  = cucascade::data_batch::make(
    1,
    std::make_unique<cucascade::gpu_table_representation>(compressible_table(), *env().gpu, stream),
    std::make_unique<reading_probe>(sizes));
  batch->to_mutable().get_data()->record_writer_event(stream);
  auto const expected = digest(*batch);

  // The uncompressed fallback may fail on the same injected write.
  sirius::convertible_data_batch convertible(batch);
  try {
    (void)convertible.convert({env().disk}, env().stream, *env().mgr, true);
  } catch (std::exception const&) {
  }
  CHECK(context->observed().calls >= 1);
  CHECK_FALSE(sizes->empty());
  if (!holds<cucascade::gpu_table_representation>(*batch)) { move_to(batch, env().gpu); }
  CHECK(digest(*batch) == expected);
}

TEST_CASE("spill compression: a host allocation failure keeps the rows or fails the spill",
          "[.][host_allocation_fault][spill_allocation_fault]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());

  // The converter, as a spill runs it with the batch held exclusively. A host reservation is
  // left out: cuCascade terminates when registering one fails to allocate.
  cucascade::representation_converter_registry registry;
  sirius::register_compression_converters(registry);
  enum class outcome { spilled, kept, rebuilt, lost };
  auto spill = [&](cucascade::data_batch& batch, std::unique_ptr<cudf::table>& rebuilt) {
    auto mut           = batch.to_mutable();
    auto const& source = *mut.get_data();
    return sirius::compression::scoped_spill_release::run(mut, [&](auto& release) {
      try {
        release.set_data(registry.convert<sirius::compressed_host_representation>(
          source, env().host, env().stream));
        return outcome::spilled;
      } catch (std::exception const&) {
        if (!release.released()) { return outcome::kept; }
        rebuilt = release.restored();
        return rebuilt ? outcome::rebuilt : outcome::lost;
      }
    });
  };
  // cuDF's column::release() is noexcept yet allocates a holder for each of a column's buffers,
  // so a failure there ends the process; only larger allocations, the rebound columns among
  // them, fail here.
  REQUIRE(fault::supports_minimum());
  constexpr std::size_t smallest = sizeof(rmm::device_buffer) + 1;
  std::size_t allocations        = 0;
  {
    auto batch = gpu_batch(compressible_table(1 << 14));
    std::unique_ptr<cudf::table> rebuilt;
    fault count(fault::every_allocation_scope, 0);
    count.at_least(smallest);
    REQUIRE(spill(*batch, rebuilt) == outcome::spilled);
    allocations = count.stop();
  }
  REQUIRE(allocations > 0);

  // Every such allocation the spilling thread makes fails once in turn, the ones that rebind the
  // released table among them. A spill that took the batch's columns rebuilds them, or says
  // they are lost.
  std::size_t lost = 0;
  for (std::size_t ordinal = 1; ordinal <= allocations; ++ordinal) {
    CAPTURE(ordinal);
    auto batch          = gpu_batch(compressible_table(1 << 14));
    auto const expected = digest(*batch);
    std::unique_ptr<cudf::table> rebuilt;
    auto result = outcome::spilled;
    {
      fault inject(fault::every_allocation_scope, ordinal);
      inject.at_least(smallest);
      result = spill(*batch, rebuilt);
    }
    CAPTURE(static_cast<int>(result));
    switch (result) {
      case outcome::lost: ++lost; break;
      case outcome::rebuilt: CHECK(digest(rebuilt->view()) == expected); break;
      case outcome::kept: CHECK(digest(*batch) == expected); break;
      case outcome::spilled:
        move_to(batch, env().gpu);
        CHECK(digest(*batch) == expected);
        break;
    }
  }
  CHECK(lost > 0);
}

TEST_CASE(
  "spill compression: a host allocation failure in a spill keeps the rows or loses the batch",
  "[.][host_allocation_fault][spill_allocation_fault]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());
  REQUIRE(fault::supports_minimum());
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());

  enum class outcome { compressed, uncompressed, kept, lost };
  auto spill = [&](std::shared_ptr<cucascade::data_batch> const& batch) {
    sirius::convertible_data_batch convertible(batch);
    try {
      (void)convertible.convert({env().host}, env().stream, *env().mgr, true);
    } catch (std::exception const&) {
    }
    if (holds<sirius::compression::lost_spill_representation>(*batch)) { return outcome::lost; }
    if (holds<sirius::compressed_host_representation>(*batch)) { return outcome::compressed; }
    if (holds<cucascade::host_data_representation>(*batch)) { return outcome::uncompressed; }
    return outcome::kept;
  };
  // As in the converter's test, only allocations larger than those of cuDF's noexcept
  // column::release() fail.
  constexpr std::size_t smallest = sizeof(rmm::device_buffer) + 1;
  std::size_t allocations        = 0;
  {
    auto batch = gpu_batch(compressible_table(1 << 14));
    fault count(fault::every_allocation_scope, 0);
    count.at_least(smallest);
    REQUIRE(spill(batch) == outcome::compressed);
    allocations = count.stop();
  }
  REQUIRE(allocations > 0);

  // Every such allocation of the spill, from the rebind before the conversion on, fails once in
  // turn. The batch then holds its rows, here or spilled, or says it is lost.
  std::size_t lost = 0;
  for (std::size_t ordinal = 1; ordinal <= allocations; ++ordinal) {
    CAPTURE(ordinal);
    auto batch          = gpu_batch(compressible_table(1 << 14));
    auto const expected = digest(*batch);
    auto result         = outcome::compressed;
    {
      fault inject(fault::every_allocation_scope, ordinal);
      inject.at_least(smallest);
      result = spill(batch);
    }
    CAPTURE(static_cast<int>(result));
    if (result == outcome::lost) {
      ++lost;
      continue;
    }
    if (result != outcome::kept) { move_to(batch, env().gpu); }
    CHECK(digest(*batch) == expected);
  }
  CHECK(lost > 0);
}

TEST_CASE("spill compression: restore timing", "[.restore_bench]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  auto stream    = utils::default_stream();
  auto* gpu_mr   = env().gpu->get_memory_resource_of<cucascade::memory::Tier::GPU>();
  auto& registry = sirius::converter_registry::get();

  auto columns_of = [](std::unique_ptr<cudf::table> t) { return t->release(); };
  struct shape {
    char const* name;
    std::vector<std::unique_ptr<cudf::column>> columns;
  };
  std::vector<shape> shapes;
  {
    shape wide{"wide (18 columns)", {}};
    for (int copy = 0; copy < 3; ++copy) {
      for (auto& c : columns_of(compressible_table())) {
        wide.columns.push_back(std::move(c));
      }
    }
    shapes.push_back(std::move(wide));
    shapes.push_back({"mixed (6 columns)", columns_of(compressible_table())});
    auto narrow_source = columns_of(compressible_table());
    shape narrow{"narrow (2 columns)", {}};
    narrow.columns.push_back(std::move(narrow_source[1]));
    narrow.columns.push_back(std::move(narrow_source[5]));
    shapes.push_back(std::move(narrow));
    shape many{"int64 x256 (64 MiB)", {}};
    std::vector<std::int64_t> values(32'768);
    for (int c = 0; c < 256; ++c) {
      for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<std::int64_t>((i * 2'654'435'761ULL + c) % 1'000'000);
      }
      many.columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, values, stream));
    }
    shapes.push_back(std::move(many));
  }

  for (auto& s : shapes) {
    auto const ncols = s.columns.size();
    std::unique_ptr<cucascade::idata_representation> host;
    table_digest expected;
    std::size_t bytes = 0;
    {
      cucascade::gpu_table_representation gpu(
        std::make_unique<cudf::table>(std::move(s.columns)), *env().gpu, stream);
      expected = digest(gpu.get_table_view());
      bytes    = gpu.get_size_in_bytes();
      host     = registry.convert<sirius::compressed_host_representation>(gpu, env().host, stream);
      stream.sync();
    }
    for (bool const attach : {true, false}) {
      std::vector<double> ms;
      for (int it = 0; it < 13; ++it) {
        if (attach) {
          REQUIRE(gpu_mr->attach_reservation_to_tracker(
            stream, env().gpu->make_reservation_or_null(2 * bytes)));
        }
        auto const start = std::chrono::steady_clock::now();
        auto restored =
          registry.convert<cucascade::gpu_table_representation>(*host, env().gpu, stream);
        stream.sync();
        auto const stop = std::chrono::steady_clock::now();
        if (it == 0) {
          CHECK(digest(restored->cast<cucascade::gpu_table_representation>().get_table_view()) ==
                expected);
        }
        restored.reset();
        stream.sync();
        if (attach) { gpu_mr->reset_stream_reservation(stream); }
        if (it >= 3) {
          ms.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
        }
      }
      std::sort(ms.begin(), ms.end());
      auto const median = ms[ms.size() / 2];
      std::printf(
        "restore %-20s %-10s cols=%zu uncompressed=%.1f MB compressed=%.1f MB "
        "median=%.3f ms min=%.3f ms max=%.3f ms (%.1f GB/s)\n",
        s.name,
        attach ? "reserved" : "unreserved",
        ncols,
        bytes / 1e6,
        host->get_size_in_bytes() / 1e6,
        median,
        ms.front(),
        ms.back(),
        bytes / 1e6 / median);
    }
  }
}

TEST_CASE("spill compression: spill and restore timing across threads", "[.pool_bench]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  auto* gpu_mr   = env().gpu->get_memory_resource_of<cucascade::memory::Tier::GPU>();
  auto& registry = sirius::converter_registry::get();
  constexpr std::size_t nbatches = 8;
  std::vector<rmm::cuda_stream> streams(nbatches);

  auto run = [&](std::size_t threads, bool report) {
    std::vector<std::shared_ptr<cucascade::data_batch>> batches;
    std::vector<table_digest> expected;
    std::size_t bytes = 0;
    for (std::size_t b = 0; b < nbatches; ++b) {
      batches.push_back(gpu_batch(compressible_table(500'000)));
      expected.push_back(digest(*batches.back()));
      bytes += batches.back()->to_read_only().get_data()->get_size_in_bytes();
    }
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    auto parallel = [&](auto&& body) {
      std::atomic<std::size_t> next{0};
      std::vector<std::thread> workers;
      auto const start = std::chrono::steady_clock::now();
      for (std::size_t t = 0; t < threads; ++t) {
        workers.emplace_back([&, t] {
          for (std::size_t i; (i = next.fetch_add(1)) < nbatches;) {
            body(i, streams[t]);
          }
          streams[t].synchronize();
        });
      }
      for (auto& w : workers) {
        w.join();
      }
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
    };
    std::atomic<int> failed{0};
    std::atomic<int> uncompressed{0};
    auto const spill_ms = parallel([&](std::size_t i, rmm::cuda_stream& s) {
      sirius::convertible_data_batch convertible(batches[i]);
      if (!convertible.convert({env().host}, s, *env().mgr, true).has_value()) {
        failed.fetch_add(1);
      } else if (!holds<sirius::compressed_host_representation>(*batches[i])) {
        uncompressed.fetch_add(1);
      }
    });
    INFO("threads " << threads << ", uncompressed " << uncompressed.load());
    REQUIRE(failed.load() == 0);
    REQUIRE(uncompressed.load() == 0);
    std::vector<table_digest> restored_digests(nbatches);
    auto const restore_ms = parallel([&](std::size_t i, rmm::cuda_stream& s) {
      auto ro           = batches[i]->to_read_only();
      auto const* host  = ro.get_data();
      auto const needed = host->get_uncompressed_data_size_in_bytes() * 6 / 5;
      std::unique_ptr<cucascade::memory::reservation> reservation;
      while ((reservation = env().gpu->make_reservation_or_null(needed)) == nullptr) {
        std::this_thread::yield();
      }
      if (!gpu_mr->attach_reservation_to_tracker(s, std::move(reservation))) {
        failed.fetch_add(1);
        return;
      }
      auto restored = registry.convert<cucascade::gpu_table_representation>(*host, env().gpu, s);
      s.synchronize();
      if (!report) {
        restored_digests[i] =
          digest(restored->cast<cucascade::gpu_table_representation>().get_table_view());
      }
      restored.reset();
      s.synchronize();
      gpu_mr->reset_stream_reservation(s);
    });
    REQUIRE(failed.load() == 0);
    if (!report) {
      for (std::size_t i = 0; i < nbatches; ++i) {
        CHECK(restored_digests[i] == expected[i]);
      }
      return;
    }
    std::printf(
      "POOL threads=%zu batches=%zu uncompressed=%.1f MB spill=%.2f ms (%.1f GB/s) "
      "restore=%.2f ms (%.1f GB/s)\n",
      threads,
      nbatches,
      bytes / 1e6,
      spill_ms,
      bytes / 1e6 / spill_ms,
      restore_ms,
      bytes / 1e6 / restore_ms);
  };
  run(2, false);
  for (int rep = 0; rep < 3; ++rep) {
    for (std::size_t threads : {1, 2, 4, 8}) {
      run(threads, true);
    }
  }
}

TEST_CASE("spill compression: a registered converter leaves its source intact",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  // No scoped_spill_release: a read-only batch, as clone_to converts.
  direct_spill_input input(true);
  REQUIRE(input.host != nullptr);
  REQUIRE(holds<cucascade::gpu_table_representation>(*input.batch));
  CHECK(digest(*input.batch) == input.expected);
}

TEST_CASE("spill compression: a reused plan that compresses poorly is chosen afresh",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  auto stream = utils::default_stream();

  constexpr std::size_t rows = 1 << 20;
  std::vector<std::int64_t> sorted(rows), noise(rows), small(rows);
  std::iota(sorted.begin(), sorted.end(), std::int64_t{0});
  std::mt19937_64 rng{7};
  for (std::size_t i = 0; i < rows; ++i) {
    noise[i] = static_cast<std::int64_t>(rng() >> 44);
    small[i] = static_cast<std::int64_t>(i % 100);
  }
  auto const int64 = cudf::data_type{cudf::type_id::INT64};
  auto make_batch  = [&](std::vector<std::int64_t> const& keys) {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(numeric_column(int64, keys, stream));
    columns.push_back(numeric_column(int64, small, stream));
    return gpu_batch(std::make_unique<cudf::table>(std::move(columns)));
  };
  auto spill = [&](std::vector<std::int64_t> const& keys) {
    auto batch          = make_batch(keys);
    auto const expected = digest(*batch);
    move_to(batch, env().host);
    REQUIRE(holds<sirius::compressed_host_representation>(*batch));
    auto const bytes = batch->to_read_only().get_data()->get_size_in_bytes();
    move_to(batch, env().gpu);
    CHECK(digest(*batch) == expected);
    return bytes;
  };

  // The sorted keys' delta plan is cached, reused for the noise, which it packs a bit wider
  // than bitpack does, and dropped for that, so the same noise then gets a plan of its own.
  spill(sorted);
  auto const reused = spill(noise);
  auto const chosen = spill(noise);
  CHECK(chosen < reused);
}

TEST_CASE("spill compression: dictionary columns spill as dictionaries", "[compression][spill]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  auto stream = utils::default_stream();
  auto mr     = utils::get_resource_ref(*env().gpu);

  constexpr std::size_t rows = 200'000;
  std::vector<std::string> modes(rows), flags(rows);
  for (std::size_t i = 0; i < rows; ++i) {
    modes[i] = "MODE_" + std::to_string(i * 7 % 53);
    flags[i] = (i % 3 == 0) ? "RETURNED" : (i % 3 == 1 ? "NONE" : "DELIVER IN PERSON");
  }
  auto make_batch = [&] {
    auto strings = utils::make_string_column(modes, stream, mr);
    null_every_seventh(*strings, stream);
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(
      cudf::dictionary::encode(strings->view(), cudf::data_type{cudf::type_id::INT32}, stream, mr));
    columns.push_back(utils::make_string_column(flags, stream, mr));
    return gpu_batch(std::make_unique<cudf::table>(std::move(columns)));
  };
  auto decoded_digest = [&](cucascade::data_batch& batch) {
    auto ro    = batch.to_read_only();
    auto view  = ro.get_data()->cast<cucascade::gpu_table_representation>().get_table_view();
    auto modes = cudf::dictionary::decode(view.column(0), stream, mr);
    CHECK(view.column(0).type().id() == cudf::type_id::DICTIONARY32);
    return digest(cudf::table_view{{modes->view(), view.column(1)}});
  };

  {
    auto batch = make_batch();
    auto plan =
      sirius::compression::default_spill_plan(batch->to_read_only()
                                                .get_data()
                                                ->cast<cucascade::gpu_table_representation>()
                                                .get_table_view()
                                                .column(0),
                                              stream);
    CHECK(plan.find("input -> dictionary ->") != std::string::npos);
  }
  // The first batch's flags take the dictionary with its cardinality check; with only three
  // keys, the second takes the cached dictionary_lowcard plan.
  for (int round = 0; round < 2; ++round) {
    auto batch                     = make_batch();
    auto const expected            = decoded_digest(*batch);
    std::size_t const device_bytes = batch->to_read_only().get_data()->get_size_in_bytes();
    move_to(batch, env().host);
    REQUIRE(holds<sirius::compressed_host_representation>(*batch));
    CHECK(batch->to_read_only().get_data()->get_size_in_bytes() < device_bytes);
    move_to(batch, env().gpu);
    REQUIRE(holds<cucascade::gpu_table_representation>(*batch));
    CHECK(decoded_digest(*batch) == expected);
  }
}

TEST_CASE("spill compression: string dictionaries reuse the keys of earlier batches",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  auto stream = utils::default_stream();
  auto mr     = utils::get_resource_ref(*env().gpu);

  constexpr std::size_t rows = 200'000;
  std::vector<std::int64_t> ids(rows);
  std::iota(ids.begin(), ids.end(), std::int64_t{0});
  auto spill = [&](auto&& value_of) {
    std::vector<std::string> values(rows);
    for (std::size_t i = 0; i < rows; ++i) {
      values[i] = value_of(i);
    }
    auto strings = utils::make_string_column(values, stream, mr);
    null_every_seventh(*strings, stream);
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(std::move(strings));
    columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, ids, stream));
    auto batch          = gpu_batch(std::make_unique<cudf::table>(std::move(columns)));
    auto const expected = digest(*batch);
    move_to(batch, env().host);
    REQUIRE(holds<sirius::compressed_host_representation>(*batch));
    move_to(batch, env().gpu);
    REQUIRE(holds<cucascade::gpu_table_representation>(*batch));
    CHECK(digest(*batch) == expected);
  };
  auto const flags = [](std::size_t i) {
    return i % 3 == 0 ? "RETURNED" : (i % 3 == 1 ? "NONE" : "DELIVER IN PERSON");
  };

  // The first batch caches its keys, the second encodes against them, the third adds keys to
  // them, the fourth has too many for them, and the fifth starts over.
  spill(flags);
  spill(flags);
  spill(
    [&](std::size_t i) { return i % 1000 == 0 ? "COLLECT" + std::to_string(i % 3) : flags(i); });
  spill([](std::size_t i) { return "ROW_" + std::to_string(i % 50'000); });
  spill(flags);
}

TEST_CASE("spill compression: unsupported dictionary columns spill uncompressed",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  auto stream                = utils::default_stream();
  auto mr                    = utils::get_resource_ref(*env().gpu);
  constexpr std::size_t rows = 100'000;

  // Non-STRING dictionary keys cannot be stored in the spill format and decline cleanly.
  {
    std::vector<std::int64_t> nums(rows);
    for (std::size_t i = 0; i < rows; ++i) {
      nums[i] = static_cast<std::int64_t>(i % 17);
    }
    auto num_col = numeric_column(cudf::data_type{cudf::type_id::INT64}, nums, stream);
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(
      cudf::dictionary::encode(num_col->view(), cudf::data_type{cudf::type_id::INT32}, stream, mr));
    auto batch = gpu_batch(std::make_unique<cudf::table>(std::move(columns)));
    move_to(batch, env().host);
    CHECK_FALSE(holds<sirius::compressed_host_representation>(*batch));
    move_to(batch, env().gpu);
    REQUIRE(holds<cucascade::gpu_table_representation>(*batch));
    CHECK(batch->to_read_only()
            .get_data()
            ->cast<cucascade::gpu_table_representation>()
            .get_table_view()
            .column(0)
            .type()
            .id() == cudf::type_id::DICTIONARY32);
  }

  // An all-null STRING dictionary has zero keys and declines cleanly instead of failing.
  {
    std::vector<std::string> empty(rows);
    auto str_col = utils::make_string_column(empty, stream, mr);
    str_col->set_null_mask(
      cudf::create_null_mask(
        static_cast<cudf::size_type>(rows), cudf::mask_state::ALL_NULL, stream, mr),
      static_cast<cudf::size_type>(rows));
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(
      cudf::dictionary::encode(str_col->view(), cudf::data_type{cudf::type_id::INT32}, stream, mr));
    auto batch = gpu_batch(std::make_unique<cudf::table>(std::move(columns)));
    move_to(batch, env().host);
    CHECK_FALSE(holds<sirius::compressed_host_representation>(*batch));
    move_to(batch, env().gpu);
    REQUIRE(holds<cucascade::gpu_table_representation>(*batch));
    CHECK(batch->to_read_only()
            .get_data()
            ->cast<cucascade::gpu_table_representation>()
            .get_table_view()
            .column(0)
            .null_count() == static_cast<cudf::size_type>(rows));
  }
}

TEST_CASE("spill compression: concurrent OnPair encodes survive token retirement",
          "[compression][spill]")
{
  if (!has_gpu()) { return; }
  scoped_settings settings(enabled_settings());
  namespace detail = sirius::compression::detail;
  int edge         = 0;
  sirius::compression::spill_source const source{sirius::make_query_id(0xa46), &edge};

  constexpr std::size_t rows = 200'000;
  auto make_hex_batch        = [&](std::uint64_t seed) {
    std::mt19937_64 rng{seed};
    std::vector<std::string> text(rows);
    std::vector<std::int64_t> keys(rows);
    for (std::size_t i = 0; i < rows; ++i) {
      for (int c = 0; c < 24; ++c) {
        text[i] += "0123456789abcdef"[rng() % 16];
      }
      keys[i] = static_cast<std::int64_t>(i);
    }
    auto stream = utils::default_stream();
    auto mr     = utils::get_resource_ref(*env().gpu);
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(utils::make_string_column(text, stream, mr));
    columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, keys, stream));
    return gpu_batch(std::make_unique<cudf::table>(std::move(columns)));
  };

  auto first = make_hex_batch(1);
  spill_from(first, env().host, source);
  detail::wait_for_spill_onpair_training();
  REQUIRE(detail::spill_onpair_dictionaries() == 1);

  // Spill four batches concurrently right as the first OnPair batch retires the dictionary.
  constexpr int kThreads = 4;
  std::vector<std::shared_ptr<cucascade::data_batch>> batches(kThreads);
  std::vector<table_digest> expected(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    batches[t]  = make_hex_batch(static_cast<std::uint64_t>(t + 2));
    expected[t] = digest(*batches[t]);
  }
  std::atomic<int> compressed{0};
  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t] {
      spill_from(batches[t], env().host, source);
      if (holds<sirius::compressed_host_representation>(*batches[t])) { ++compressed; }
    });
  }
  for (auto& w : workers) {
    w.join();
  }
  CHECK(compressed.load() == kThreads);
  CHECK(detail::spill_onpair_dictionaries() == 0);
  for (int t = 0; t < kThreads; ++t) {
    move_to(batches[t], env().gpu);
    CHECK(digest(*batches[t]) == expected[t]);
  }
  sirius::compression::erase_spill_query_state(source.query);
}
