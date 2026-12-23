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

#include "telemetry/data_batch_probe.hpp"

#include <cudf/cudf_utils.hpp>
#include <cudf/hashing.hpp>
#include <cudf/strings/utilities.hpp>

#include <absl/functional/function_ref.h>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <cstddef>
#include <limits>
#include <memory>
#include <ranges>
#include <type_traits>
#include <vector>

namespace sirius {

namespace telemetry {
class telemetry_context;
}  // namespace telemetry

namespace op {

/// An output batch of a partitioning and the partition its rows belong to.
struct partitioned_batch {
  std::size_t partition;
  std::shared_ptr<cucascade::data_batch> batch;
};

/**
 * @brief Functionalities for partitioning the input data batch into multiple output batches.
 *
 * Provide functionalities including:
 * - Hash partitioning with specified partitioning columns;
 * - Evenly partitioning to evenly split the input table.
 *
 * Require caller to have already upgraded input data batches into `gpu_table_representation`.
 */
class gpu_partition_impl {
 public:
  /**
   * @brief Perform hash partitioning on the input data batch.
   *
   * @param input The input batch to be hash partitioned.
   * @param partition_key_idx Column ids of the partitioning columns.
   * @param partition_key_cast_types Per-key target types for the partition hash.
   * @param num_partitions Number of partitions.
   * @param stream CUDA stream used for device memory operations and kernel launches.
   * @param memory_space The memory space used to allocate memory for the output data batch.
   * @param seed Murmur3 seed. Two partitionings applied in sequence (an exchange routing rows to
   *        workers, then PARTITION inside each worker) must use different seeds: with the same
   *        seed, rows reaching one worker share their hash modulo the worker count, leaving
   *        buckets empty.
   * @param preserve_input_order Whether a batch whose single key is ascending keeps its row order
   * within each partition. Every key lands in the same partition either way.
   *
   * @return The output data batches.
   */
  static std::vector<std::shared_ptr<cucascade::data_batch>> hash_partition(
    const cucascade::read_only_data_batch& input,
    const std::vector<int>& partition_key_idx,
    const std::vector<cudf::data_type>& partition_key_cast_types,
    int num_partitions,
    ::cuda::stream_ref stream,
    cucascade::memory::memory_space& memory_space,
    const telemetry::batch_telemetry_info& telemetry_info = {},
    uint32_t seed                                         = cudf::DEFAULT_HASH_SEED,
    bool preserve_input_order                             = false);

  /**
   * @brief Hash-partition several input batches into one output batch per partition.
   *
   * Rows land in the partition the single-batch overload puts them in. Each input is reordered by
   * partition and the inputs' rows of one partition are concatenated, in input order, in place of
   * the per-partition copy the single-batch overload makes: @p inputs.size() batches cost the same
   * passes over the data as partitioning each alone, and leave `num_partitions` outputs instead
   * of `inputs.size() * num_partitions`.
   *
   * Every partition gets a batch, empty if no input has rows for it. A partition whose rows
   * exceed what one cuDF column holds, or whose STRING columns hold more than
   * @p max_string_chars characters between them, gets several.
   *
   * @param inputs The batches to partition, all on @p memory_space; at least one.
   * @param max_string_chars The characters the STRING columns of one output may hold when it
   * takes rows of several inputs: by default one less than the size at which cuDF gives a strings
   * column 64-bit offsets, or refuses it where large strings are off. A dictionary carrier decoded
   * by the concatenation is not counted.
   * @return The output batches in partition order.
   */
  static std::vector<partitioned_batch> hash_partition(
    std::ranges::random_access_range auto const& inputs,
    const std::vector<int>& partition_key_idx,
    const std::vector<cudf::data_type>& partition_key_cast_types,
    int num_partitions,
    ::cuda::stream_ref stream,
    cucascade::memory::memory_space& memory_space,
    const telemetry::batch_telemetry_info& telemetry_info = {},
    uint32_t seed                                         = cudf::DEFAULT_HASH_SEED,
    std::size_t max_string_chars =
      static_cast<std::size_t>(cudf::strings::get_offset64_threshold() - 1))
  {
    // A prepared group can contain both inline and shared readers. Borrow each
    // in place rather than copying the locks into a contiguous buffer.
    using reader = cucascade::read_only_data_batch;
    using ref    = decltype(inputs[0]);
    static_assert(std::is_same_v<ref, reader const&> || std::is_same_v<ref, reader&>);
    return hash_partition_group(
      std::ranges::size(inputs),
      [&](std::size_t i) -> auto const& { return inputs[i]; },
      partition_key_idx,
      partition_key_cast_types,
      num_partitions,
      stream,
      memory_space,
      telemetry_info,
      seed,
      max_string_chars);
  }

  /// Overload without cast types (all keys hashed as-is). Kept for backward compatibility.
  static std::vector<std::shared_ptr<cucascade::data_batch>> hash_partition(
    const cucascade::read_only_data_batch& input,
    const std::vector<int>& partition_key_idx,
    int num_partitions,
    ::cuda::stream_ref stream,
    cucascade::memory::memory_space& memory_space,
    const telemetry::batch_telemetry_info& telemetry_info = {},
    bool preserve_input_order                             = false)
  {
    return hash_partition(input,
                          partition_key_idx,
                          {},
                          num_partitions,
                          stream,
                          memory_space,
                          telemetry_info,
                          cudf::DEFAULT_HASH_SEED,
                          preserve_input_order);
  }

  /**
   * @brief Perform evenly partitioning on the input data batch.
   *
   * @param input The input batch to be evenly partitioned.
   * @param num_partitions Number of partitions.
   * @param stream CUDA stream used for device memory operations and kernel launches.
   * @param memory_space The memory space used to allocate memory for the output data batch.
   *
   * @return The output data batches.
   */
  static std::vector<std::shared_ptr<cucascade::data_batch>> evenly_partition(
    const cucascade::read_only_data_batch& input,
    int num_partitions,
    ::cuda::stream_ref stream,
    cucascade::memory::memory_space& memory_space,
    const telemetry::batch_telemetry_info& telemetry_info = {});

 private:
  static std::vector<partitioned_batch> hash_partition_group(
    std::size_t input_count,
    absl::FunctionRef<cucascade::read_only_data_batch const&(std::size_t)> read_at,
    const std::vector<int>& partition_key_idx,
    const std::vector<cudf::data_type>& partition_key_cast_types,
    int num_partitions,
    ::cuda::stream_ref stream,
    cucascade::memory::memory_space& memory_space,
    const telemetry::batch_telemetry_info& telemetry_info,
    uint32_t seed,
    std::size_t max_string_chars);
};

}  // namespace op
}  // namespace sirius
