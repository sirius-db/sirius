/*
 * Copyright 2025, Sirius Contributors.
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

#pragma once

#include "cudf/column_data_buffer.hpp"
#include "operator/operator_type_traits.hpp"
#include "scan/test_utils.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/transform.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime_api.h>

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/error.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>
#include <data/data_batch_utils.hpp>
#include <data/sirius_converter_registry.hpp>
#include <memory/sirius_memory_reservation_manager.hpp>
#include <utils/data_utils.hpp>
#include <utils/utils.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace sirius::test::operator_utils {

using data_repository_mgr = cucascade::data_repository_manager;

/**
 * @brief Shape of the memory manager `initialize_memory_manager` builds.
 */
struct memory_manager_options {
  /** @brief GPU memory the manager may use, per GPU or in total (see `divide_among_gpus`). */
  std::size_t gpu_bytes = std::size_t{512} << 20;
  /** @brief Fraction of each GPU's memory that reservations may take. */
  double gpu_reservation_fraction = 0.75;
  /**
   * @brief Split `gpu_bytes` and the 1 GiB host capacity evenly among the GPUs; false gives every
   * GPU and its host region the full amounts.
   */
  bool divide_among_gpus = true;
  /**
   * @brief Track reservations per stream; false tracks them per thread, as the engine does
   * (`per_stream_reservation = false` in `sirius_config.cpp`).
   */
  bool per_stream_tracking = true;
  /** @brief Builds each GPU's upstream memory resource; empty uses cuCascade's default. */
  cucascade::memory::DeviceMemoryResourceFactoryFn gpu_resource_factory = {};
  /** @brief Directory of a 1 GiB disk space; empty builds no disk tier. */
  std::string disk_directory = {};
};

/**
 * @brief A memory manager with one GPU space and one host space per GPU, with a freshly initialized
 * converter registry.
 */
inline std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> initialize_memory_manager(
  std::size_t n_gpus = 1, memory_manager_options options = {})
{
  // Reset converter registry to avoid cross-test leakage
  sirius::converter_registry::reset_for_testing();

  constexpr double host_reservation_fraction = 0.75;
  constexpr std::size_t host_capacity        = std::size_t{1} << 30;
  auto const share                           = options.divide_among_gpus ? n_gpus : std::size_t{1};

  cucascade::memory::reservation_manager_configurator builder;
  builder.set_number_of_gpus(n_gpus)
    .set_gpu_usage_limit(options.gpu_bytes / share)
    .set_reservation_fraction_per_gpu(options.gpu_reservation_fraction)
    .set_per_numa_region_capacity(host_capacity / share)
    .use_gpu_id_as_host_id()
    .set_reservation_fraction_per_numa_region(host_reservation_fraction)
    .track_reservation_per_stream(options.per_stream_tracking);
  if (options.gpu_resource_factory) {
    builder.set_gpu_memory_resource_factory(std::move(options.gpu_resource_factory));
  }
  if (!options.disk_directory.empty()) {
    builder.set_disk_mounting_point(0, std::size_t{1} << 30, options.disk_directory);
  }
  auto manager =
    std::make_unique<sirius::memory::sirius_memory_reservation_manager>(builder.build());

  // Initialize converters used by data representations
  sirius::converter_registry::initialize();
  return manager;
}

/**
 * @brief A memory manager of 256 MiB GPU spaces with per-thread reservation tracking, its spaces,
 * and builders for batches resident in a chosen tier.
 *
 * The destructor shuts the manager down and then the converter registry, so declare the fixture
 * before anything that holds batches or streams of its spaces.
 */
struct tiered_memory_fixture {
  static constexpr std::size_t default_num_rows = 4096;

  std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> manager;
  cucascade::memory::memory_space* gpu0  = nullptr;
  cucascade::memory::memory_space* gpu1  = nullptr;  ///< Null unless set up with two GPUs.
  cucascade::memory::memory_space* host0 = nullptr;
  cucascade::memory::memory_space* disk0 = nullptr;  ///< Null unless set up with a disk tier.
  std::filesystem::path disk_directory;              ///< Of the disk tier; removed on destruction.

  /// Builds the manager; false if the memory spaces could not be created. A CUDA error is rethrown
  /// rather than reported as false, so a broken device fails the test instead of being skipped.
  /// @p with_disk adds a disk space in a temporary directory of its own.
  bool setup(std::size_t n_gpus = 1, bool with_disk = false)
  {
    if (with_disk) {
      std::random_device random;
      do {
        disk_directory =
          std::filesystem::temp_directory_path() / ("sirius_tiered_" + std::to_string(random()));
      } while (!std::filesystem::create_directory(disk_directory));
    }
    try {
      manager = initialize_memory_manager(n_gpus,
                                          {.gpu_bytes                = std::size_t{256} << 20,
                                           .gpu_reservation_fraction = 0.75,
                                           .divide_among_gpus        = false,
                                           .per_stream_tracking      = false,
                                           .disk_directory           = disk_directory.string()});
    } catch (cucascade::cuda_error const&) {
      throw;
    } catch (std::exception const&) {
      return false;
    }

    auto gpu_spaces = manager->get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
    if (gpu_spaces.size() < n_gpus) { return false; }
    gpu0 = const_cast<cucascade::memory::memory_space*>(gpu_spaces[0]);
    if (n_gpus > 1) { gpu1 = const_cast<cucascade::memory::memory_space*>(gpu_spaces[1]); }
    auto host_spaces = manager->get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
    if (host_spaces.empty()) { return false; }
    host0 = const_cast<cucascade::memory::memory_space*>(host_spaces[0]);
    if (with_disk) {
      auto disk_spaces = manager->get_memory_spaces_for_tier(cucascade::memory::Tier::DISK);
      if (disk_spaces.empty()) { return false; }
      disk0 = const_cast<cucascade::memory::memory_space*>(disk_spaces[0]);
    }
    return true;
  }

  ~tiered_memory_fixture()
  {
    // initialize_memory_manager initializes the registry right after building the manager, so
    // both exist or neither.
    if (manager) {
      manager->shutdown();
      sirius::converter_registry::shutdown();
    }
    if (!disk_directory.empty()) {
      std::error_code ignored;
      std::filesystem::remove_all(disk_directory, ignored);
    }
  }

  /// Single INT64 column of random data, resident on @p space; @p stream must be on its device.
  std::shared_ptr<cucascade::data_batch> make_gpu_batch(cucascade::memory::memory_space& space,
                                                        ::cuda::stream_ref stream,
                                                        std::size_t num_rows = default_num_rows)
  {
    auto table = sirius::create_cudf_table_with_random_data(num_rows,
                                                            {cudf::data_type{cudf::type_id::INT64}},
                                                            {std::make_pair(0, 1000000)},
                                                            stream,
                                                            space.get_default_allocator());
    stream.sync();
    return sirius::make_data_batch(
      std::move(table), space, stream, sirius::telemetry::batch_telemetry_info{});
  }

  /// Single INT64 column of random data, resident on the first GPU space.
  std::shared_ptr<cucascade::data_batch> make_gpu_batch(::cuda::stream_ref stream)
  {
    return make_gpu_batch(*gpu0, stream);
  }

  /// GPU batch converted in place to the host representation (spilled-batch shape).
  std::shared_ptr<cucascade::data_batch> make_host_batch(::cuda::stream_ref stream)
  {
    auto batch = make_gpu_batch(stream);
    {
      auto mut = batch->to_mutable();
      mut.convert_to<cucascade::host_data_representation>(
        sirius::converter_registry::get(), host0, stream);
    }
    stream.sync();
    return batch;
  }
};

/// Initializes the process-global converter registry unless it is already initialized. Tests that
/// cache a memory manager across test cases call this on every access, since other tests may shut
/// the registry down in between.
inline void ensure_converter_registry()
{
  if (!sirius::converter_registry::is_initialized()) { sirius::converter_registry::initialize(); }
}

inline cucascade::memory::memory_space* get_default_gpu_space()
{
  ensure_converter_registry();
  static auto manager = initialize_memory_manager();
  return const_cast<cucascade::memory::memory_space*>(
    manager->get_memory_space(cucascade::memory::Tier::GPU, 0));
}
inline rmm::device_async_resource_ref get_resource_ref(cucascade::memory::memory_space& space)
{
  return space.get_default_allocator();
}

inline ::cuda::stream_ref default_stream() { return cudf::get_default_stream(); }

/**
 * @brief Horizontally concatenate multiple data_batch objects into a single data_batch.
 *
 * Takes multiple data_batch objects and combines their columns horizontally (side by side)
 * into a single data_batch with all columns.
 *
 * @param batches Vector of data_batch pointers to concatenate
 * @param space Memory space for the new batch
 * @return std::shared_ptr<cucascade::data_batch> New batch with all columns combined
 */
inline std::shared_ptr<cucascade::data_batch> concatenate_batches_horizontal(
  const std::vector<std::shared_ptr<cucascade::data_batch>>& batches,
  cucascade::memory::memory_space& space)
{
  if (batches.empty()) { throw std::runtime_error("Cannot concatenate empty batch list"); }

  auto mr     = get_resource_ref(space);
  auto stream = default_stream();

  // Collect all columns from all batches
  std::vector<std::unique_ptr<cudf::column>> all_columns;

  for (const auto& batch : batches) {
    auto table_view = sirius::get_cudf_table_view(*batch);

    // Release and collect each column from this table
    for (cudf::size_type i = 0; i < table_view.num_columns(); ++i) {
      // We need to make a copy of each column since we can't move from the const table_view
      all_columns.push_back(std::make_unique<cudf::column>(table_view.column(i), stream, mr));
    }
  }

  // Create new table from all collected columns
  auto concatenated_table = std::make_unique<cudf::table>(std::move(all_columns));

  // Create and return new data_batch
  return ::sirius::make_data_batch(
    std::move(concatenated_table), space, stream, ::sirius::telemetry::batch_telemetry_info{});
}

template <typename T>
inline std::vector<T> copy_column_to_host(const cudf::column_view& col)
{
  if constexpr (std::is_same_v<T, bool>) {
    std::vector<int8_t> tmp(col.size());
    if (col.size() > 0) {
      cudaMemcpy(
        tmp.data(), col.data<int8_t>(), sizeof(int8_t) * col.size(), cudaMemcpyDeviceToHost);
    }
    std::vector<bool> host(col.size());
    for (cudf::size_type i = 0; i < col.size(); ++i) {
      host[i] = tmp[i] != 0;
    }
    return host;
  } else if constexpr (std::is_same_v<T, std::string>) {
    std::vector<std::string> host;
    if (col.size() == 0) { return host; }
    cudf::strings_column_view str_col(col);
    std::vector<cudf::size_type> offsets(col.size() + 1);
    cudaMemcpy(offsets.data(),
               str_col.offsets().data<cudf::size_type>(),
               (col.size() + 1) * sizeof(cudf::size_type),
               cudaMemcpyDeviceToHost);
    std::vector<char> chars(offsets.back());
    if (!chars.empty()) {
      cudaMemcpy(chars.data(),
                 str_col.chars_begin(cudf::get_default_stream()),
                 offsets.back(),
                 cudaMemcpyDeviceToHost);
    }
    host.reserve(col.size());
    for (cudf::size_type i = 0; i < col.size(); ++i) {
      host.emplace_back(chars.data() + offsets[i], chars.data() + offsets[i + 1]);
    }
    return host;
  } else {
    std::vector<T> host(col.size());
    if (col.size() > 0) {
      cudaMemcpy(host.data(), col.data<T>(), sizeof(T) * col.size(), cudaMemcpyDeviceToHost);
    }
    return host;
  }
}

/**
 * @brief Copies a fixed-width column's values to the host in @p stream's order and synchronizes
 * @p stream; a BOOL8 column copies as `bool`.
 *
 * @throw std::runtime_error if the copy cannot be enqueued
 */
template <typename T>
  requires(!std::is_same_v<T, std::string>)
std::vector<T> copy_column_to_host(cudf::column_view const& col, ::cuda::stream_ref stream)
{
  using stored = std::conditional_t<std::is_same_v<T, bool>, std::int8_t, T>;
  std::vector<stored> host(static_cast<std::size_t>(col.size()));
  if (!host.empty() && cudaMemcpyAsync(host.data(),
                                       col.data<stored>(),
                                       host.size() * sizeof(stored),
                                       cudaMemcpyDeviceToHost,
                                       stream.get()) != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error{"copy_column_to_host: cudaMemcpyAsync failed"};
  }
  stream.sync();
  if constexpr (std::is_same_v<T, bool>) {
    return std::vector<bool>(host.begin(), host.end());
  } else {
    return host;
  }
}

/// @brief Copy a column's per-row validity to host (true == valid). All-true if no null mask.
inline std::vector<bool> copy_validity_to_host(const cudf::column_view& col)
{
  std::vector<bool> host(col.size(), true);
  if (col.size() == 0 || col.null_mask() == nullptr) { return host; }
  auto const total_bits = col.offset() + col.size();
  auto const num_words  = static_cast<std::size_t>((total_bits + 31) / 32);
  std::vector<cudf::bitmask_type> words(num_words);
  cudaMemcpy(
    words.data(), col.null_mask(), num_words * sizeof(cudf::bitmask_type), cudaMemcpyDeviceToHost);
  for (cudf::size_type i = 0; i < col.size(); ++i) {
    auto const bit = i + col.offset();
    host[i]        = (words[bit / 32] >> (bit % 32)) & 1u;
  }
  return host;
}

template <typename T>
inline std::shared_ptr<cucascade::data_batch> make_numeric_batch(
  cucascade::memory::memory_space& space, const std::vector<T>& values, cudf::type_id type_id)
{
  auto mr     = get_resource_ref(space);
  auto stream = default_stream();
  auto size   = static_cast<cudf::size_type>(values.size());

  auto col = cudf::make_numeric_column(
    cudf::data_type{type_id}, size, cudf::mask_state::UNALLOCATED, stream, mr);
  if constexpr (std::is_same_v<T, bool>) {
    std::vector<int8_t> tmp(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
      tmp[i] = static_cast<int8_t>(values[i]);
    }
    cudaMemcpy(col->mutable_view().data<int8_t>(),
               tmp.data(),
               sizeof(int8_t) * tmp.size(),
               cudaMemcpyHostToDevice);
  } else {
    cudaMemcpy(col->mutable_view().data<T>(),
               values.data(),
               sizeof(T) * values.size(),
               cudaMemcpyHostToDevice);
  }

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(col));
  auto table = std::make_unique<cudf::table>(std::move(cols));

  return ::sirius::make_data_batch(
    std::move(table), space, stream, ::sirius::telemetry::batch_telemetry_info{});
}

/// @brief Single numeric column batch where @p valids[i]==false makes row i NULL.
template <typename T>
inline std::shared_ptr<cucascade::data_batch> make_numeric_batch_with_nulls(
  cucascade::memory::memory_space& space,
  const std::vector<T>& values,
  const std::vector<bool>& valids,
  cudf::type_id type_id)
{
  auto mr     = get_resource_ref(space);
  auto stream = default_stream();
  auto size   = static_cast<cudf::size_type>(values.size());

  auto null_mask = cudf::create_null_mask(size, cudf::mask_state::ALL_VALID, stream, mr);
  auto* mask_ptr = reinterpret_cast<cudf::bitmask_type*>(null_mask.data());
  cudf::size_type null_count = 0;
  for (cudf::size_type i = 0; i < size; ++i) {
    if (!valids[i]) {
      cudf::set_null_mask(mask_ptr, i, i + 1, false, stream);
      ++null_count;
    }
  }

  auto col = cudf::make_numeric_column(
    cudf::data_type{type_id}, size, std::move(null_mask), null_count, stream, mr);
  if (size > 0) {
    cudaMemcpy(col->mutable_view().data<T>(),
               values.data(),
               sizeof(T) * values.size(),
               cudaMemcpyHostToDevice);
  }

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(col));
  auto table = std::make_unique<cudf::table>(std::move(cols));

  return ::sirius::make_data_batch(
    std::move(table), space, stream, ::sirius::telemetry::batch_telemetry_info{});
}

/// @brief Returns @p column with row i set to NULL wherever @p valid[i] is false.
inline std::unique_ptr<cudf::column> with_nulls(
  std::unique_ptr<cudf::column> column,
  std::vector<bool> const& valid,
  ::cuda::stream_ref stream         = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref())
{
  REQUIRE(static_cast<std::size_t>(column->size()) == valid.size());
  auto valid_column = sirius::test::vector_to_cudf_column<gpu_type_traits<bool>>(valid, stream, mr);
  auto [mask, null_count] = cudf::bools_to_mask(valid_column->view(), stream, mr);
  column->set_null_mask(std::move(*mask), null_count);
  return column;
}

inline std::unique_ptr<cudf::column> make_string_column(const std::vector<std::string>& values,
                                                        ::cuda::stream_ref stream,
                                                        rmm::device_async_resource_ref mr)
{
  auto const strings_count = static_cast<cudf::size_type>(values.size());

  // Build offsets and chars on host
  std::vector<cudf::size_type> offsets(strings_count + 1, 0);
  cudf::size_type total_chars = 0;
  for (cudf::size_type i = 0; i < strings_count; ++i) {
    offsets[i + 1] = offsets[i] + static_cast<cudf::size_type>(values[i].size());
    total_chars    = offsets[i + 1];
  }
  std::vector<char> chars(static_cast<std::size_t>(total_chars));
  cudf::size_type cursor = 0;
  for (cudf::size_type i = 0; i < strings_count; ++i) {
    auto const& s = values[i];
    std::memcpy(chars.data() + cursor, s.data(), s.size());
    cursor += static_cast<cudf::size_type>(s.size());
  }

  // Offsets column
  auto offsets_col = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                               static_cast<cudf::size_type>(offsets.size()),
                                               cudf::mask_state::UNALLOCATED,
                                               stream,
                                               mr);
  cudaMemcpyAsync(offsets_col->mutable_view().data<cudf::size_type>(),
                  offsets.data(),
                  offsets.size() * sizeof(cudf::size_type),
                  cudaMemcpyHostToDevice,
                  stream.get());

  // Chars buffer
  auto chars_buf = sirius::make_column_data_buffer(total_chars, stream, mr);
  if (total_chars > 0) {
    cudaMemcpyAsync(chars_buf.data(),
                    chars.data(),
                    chars.size() * sizeof(char),
                    cudaMemcpyHostToDevice,
                    stream.get());
  }

  return cudf::make_strings_column(
    strings_count,
    std::move(offsets_col),
    sirius::strings_data_buffer(std::move(chars_buf)),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr));
}

inline std::shared_ptr<cucascade::data_batch> make_string_batch(
  cucascade::memory::memory_space& space, const std::vector<std::string>& values)
{
  auto mr     = get_resource_ref(space);
  auto stream = default_stream();

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(make_string_column(values, stream, mr));
  auto table = std::make_unique<cudf::table>(std::move(cols));

  return ::sirius::make_data_batch(
    std::move(table), space, stream, ::sirius::telemetry::batch_telemetry_info{});
}

inline std::shared_ptr<cucascade::data_batch> make_decimal64_batch(
  cucascade::memory::memory_space& space, const std::vector<int64_t>& values, int32_t scale)
{
  auto mr     = get_resource_ref(space);
  auto stream = default_stream();
  auto size   = static_cast<cudf::size_type>(values.size());

  auto col = cudf::make_fixed_point_column(cudf::data_type{cudf::type_id::DECIMAL64, scale},
                                           size,
                                           cudf::mask_state::UNALLOCATED,
                                           stream,
                                           mr);
  cudaMemcpy(col->mutable_view().data<int64_t>(),
             values.data(),
             sizeof(int64_t) * values.size(),
             cudaMemcpyHostToDevice);

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(col));
  auto table = std::make_unique<cudf::table>(std::move(cols));

  return ::sirius::make_data_batch(
    std::move(table), space, stream, ::sirius::telemetry::batch_telemetry_info{});
}

template <typename T>
inline std::shared_ptr<cucascade::data_batch> make_timestamp_batch(
  cucascade::memory::memory_space& space, const std::vector<T>& values, cudf::type_id ts_type_id)
{
  auto mr     = get_resource_ref(space);
  auto stream = default_stream();
  auto size   = static_cast<cudf::size_type>(values.size());

  auto col = cudf::make_timestamp_column(
    cudf::data_type{ts_type_id}, size, cudf::mask_state::UNALLOCATED, stream, mr);

  // TIMESTAMP_DAYS uses 32-bit underlying storage; others use 64-bit
  if (ts_type_id == cudf::type_id::TIMESTAMP_DAYS) {
    cudaMemcpy(col->mutable_view().data<int32_t>(),
               values.data(),
               sizeof(int32_t) * values.size(),
               cudaMemcpyHostToDevice);
  } else {
    cudaMemcpy(col->mutable_view().data<int64_t>(),
               values.data(),
               sizeof(int64_t) * values.size(),
               cudaMemcpyHostToDevice);
  }

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(col));
  auto table = std::make_unique<cudf::table>(std::move(cols));

  return ::sirius::make_data_batch(
    std::move(table), space, stream, ::sirius::telemetry::batch_telemetry_info{});
}

template <typename TFirst, typename TSecond>
inline std::shared_ptr<cucascade::data_batch> make_two_column_batch(
  cucascade::memory::memory_space& space,
  const std::vector<TFirst>& col0_values,
  const std::vector<TSecond>& col1_values,
  cudf::type_id col1_type_id,
  std::optional<int32_t> decimal_scale      = std::nullopt,
  std::optional<cudf::type_id> col0_type_id = std::nullopt)
{
  auto mr     = get_resource_ref(space);
  auto stream = default_stream();

  // Column 0: INT64 filter column
  auto col0 =
    cudf::make_numeric_column(cudf::data_type{col0_type_id.value_or(cudf::type_id::INT64)},
                              static_cast<cudf::size_type>(col0_values.size()),
                              cudf::mask_state::UNALLOCATED,
                              stream,
                              mr);
  cudaMemcpy(col0->mutable_view().data<TFirst>(),
             col0_values.data(),
             sizeof(TFirst) * col0_values.size(),
             cudaMemcpyHostToDevice);

  std::unique_ptr<cudf::column> col1;
  if constexpr (std::is_same_v<TSecond, bool>) {
    std::vector<int8_t> tmp(col1_values.size());
    for (size_t i = 0; i < col1_values.size(); ++i) {
      tmp[i] = static_cast<int8_t>(col1_values[i]);
    }
    col1 = cudf::make_numeric_column(cudf::data_type{col1_type_id},
                                     static_cast<cudf::size_type>(col1_values.size()),
                                     cudf::mask_state::UNALLOCATED,
                                     stream,
                                     mr);
    cudaMemcpy(col1->mutable_view().data<int8_t>(),
               tmp.data(),
               sizeof(int8_t) * tmp.size(),
               cudaMemcpyHostToDevice);
  } else if constexpr (std::is_same_v<TSecond, std::string>) {
    col1 = make_string_column(col1_values, stream, mr);
  } else if (col1_type_id == cudf::type_id::TIMESTAMP_DAYS ||
             col1_type_id == cudf::type_id::TIMESTAMP_MICROSECONDS ||
             col1_type_id == cudf::type_id::TIMESTAMP_MILLISECONDS ||
             col1_type_id == cudf::type_id::TIMESTAMP_SECONDS ||
             col1_type_id == cudf::type_id::TIMESTAMP_NANOSECONDS) {
    col1 = cudf::make_timestamp_column(cudf::data_type{col1_type_id},
                                       static_cast<cudf::size_type>(col1_values.size()),
                                       cudf::mask_state::UNALLOCATED,
                                       stream,
                                       mr);
    if (col1_type_id == cudf::type_id::TIMESTAMP_DAYS) {
      cudaMemcpy(col1->mutable_view().data<int32_t>(),
                 col1_values.data(),
                 sizeof(int32_t) * col1_values.size(),
                 cudaMemcpyHostToDevice);
    } else {
      cudaMemcpy(col1->mutable_view().data<int64_t>(),
                 col1_values.data(),
                 sizeof(int64_t) * col1_values.size(),
                 cudaMemcpyHostToDevice);
    }
  } else if (col1_type_id == cudf::type_id::DECIMAL32 || col1_type_id == cudf::type_id::DECIMAL64 ||
             col1_type_id == cudf::type_id::DECIMAL128) {
    auto data_type = cudf::data_type{col1_type_id, decimal_scale.value_or(0)};
    col1           = cudf::make_fixed_point_column(data_type,
                                         static_cast<cudf::size_type>(col1_values.size()),
                                         cudf::mask_state::UNALLOCATED,
                                         stream,
                                         mr);
    cudaMemcpy(col1->mutable_view().data<int64_t>(),
               col1_values.data(),
               sizeof(int64_t) * col1_values.size(),
               cudaMemcpyHostToDevice);
  } else {
    col1 = cudf::make_numeric_column(cudf::data_type{col1_type_id},
                                     static_cast<cudf::size_type>(col1_values.size()),
                                     cudf::mask_state::UNALLOCATED,
                                     stream,
                                     mr);
    cudaMemcpy(col1->mutable_view().data<TSecond>(),
               col1_values.data(),
               sizeof(TSecond) * col1_values.size(),
               cudaMemcpyHostToDevice);
  }

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(col0));
  cols.push_back(std::move(col1));
  auto table = std::make_unique<cudf::table>(std::move(cols));

  return ::sirius::make_data_batch(
    std::move(table), space, stream, ::sirius::telemetry::batch_telemetry_info{});
}

}  // namespace sirius::test::operator_utils
