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

#include "data/batch_properties.hpp"
#include "telemetry/data_batch_probe.hpp"

#include <cudf/cudf_utils.hpp>
#include <cudf/hashing.hpp>

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <memory>
#include <vector>

namespace sirius {

namespace telemetry {
class telemetry_context;
}  // namespace telemetry

namespace op {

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
    bool preserve_input_order                             = false,
    data::batch_properties_policy ordering_policy         = {});

  /// The @p num_partitions - 1 boundaries that split @p stream_bounds into equally wide ranges.
  static std::vector<__int128_t> range_boundaries(data::value_bounds stream_bounds,
                                                  int num_partitions);

  /**
   * @brief Partition by ranges of one key: keys below `boundaries[0]` go to partition 0, and keys
   * in `[boundaries[p - 1], boundaries[p])` to partition p. Rows keep their input order within a
   * partition.
   *
   * A batch whose ordering (data::batch_properties) leads with the key is sliced without
   * reordering, and each slice carries the ordering with its bounds narrowed to its range.
   *
   * @param key_idx The key: fixed-width and not floating-point, and null-free when the batch is
   *        sorted on it.
   * @param boundaries Ascending, as integers the key type stores (see data::value_bounds).
   * @param nulls_first NULL keys go to partition 0, rather than to the last.
   */
  static std::vector<std::shared_ptr<cucascade::data_batch>> range_partition(
    const cucascade::read_only_data_batch& input,
    int key_idx,
    const std::vector<__int128_t>& boundaries,
    ::cuda::stream_ref stream,
    cucascade::memory::memory_space& memory_space,
    const telemetry::batch_telemetry_info& telemetry_info = {},
    data::batch_properties_policy ordering_policy         = {},
    bool nulls_first                                      = false);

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
};

}  // namespace op
}  // namespace sirius
