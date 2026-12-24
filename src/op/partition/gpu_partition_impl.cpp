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

#include "op/partition/gpu_partition_impl.hpp"

#include "data/data_batch_utils.hpp"

#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/partitioning.hpp>
#include <cudf/unary.hpp>

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace sirius {
namespace op {

namespace {

/**
 * @brief Result of the shared hash-partitioning front half.
 *
 * `table` is the reordered copy of the input (owned, original schema only: any cast-key columns
 * appended for hashing have already been dropped). `offsets[p]` is the first row of partition p in
 * `table`; partition p ends at `offsets[p + 1]`, or at `table->num_rows()` for the last partition.
 */
struct hashed_input {
  std::unique_ptr<cudf::table> table;
  std::vector<cudf::size_type> offsets;
};

/**
 * @brief Shared front half of `hash_partition` and `hash_partition_coalesce`.
 *
 * Applies the partition-key casts, hashes with `HASH_MURMUR3` / `DEFAULT_HASH_SEED` and reorders
 * the input with `cudf::hash_partition`. Keeping this in one place guarantees that both entry
 * points assign every row to the same partition, so a coalesced side stays co-partitioned with a
 * sibling partitioned through `hash_partition`.
 */
hashed_input hash_partition_front_half(cudf::table_view input_table,
                                       const std::vector<int>& partition_key_idx,
                                       const std::vector<cudf::data_type>& partition_key_cast_types,
                                       int num_partitions,
                                       rmm::cuda_stream_view stream,
                                       cucascade::memory::memory_space& memory_space)
{
  // When a join condition has mixed key types (e.g. INT32 vs INT64), cuDF's murmur3 hash
  // produces different values for the same integer in different representations. We apply the
  // same cast that the join condition uses so both sides hash identically. Cast key columns are
  // appended to a transient table view used only for hashing; the output retains the original
  // schema.
  std::vector<std::unique_ptr<cudf::column>> owned_cast_cols;
  std::vector<cudf::column_view> all_col_views;
  all_col_views.reserve(input_table.num_columns() + partition_key_cast_types.size());
  for (int i = 0; i < input_table.num_columns(); i++) {
    all_col_views.push_back(input_table.column(i));
  }
  std::vector<int> effective_key_idx = partition_key_idx;
  for (size_t i = 0; i < partition_key_cast_types.size(); i++) {
    if (partition_key_cast_types[i].id() != cudf::type_id::EMPTY) {
      auto cast_col =
        cudf::cast(input_table.column(partition_key_idx[i]), partition_key_cast_types[i], stream);
      effective_key_idx[i] = static_cast<int>(all_col_views.size());
      all_col_views.push_back(cast_col->view());
      owned_cast_cols.push_back(std::move(cast_col));
    }
  }
  cudf::table_view effective_table(all_col_views);
  const int orig_num_cols = input_table.num_columns();

  // cudf::hash_partition's CUB dispatch calls cudaPeekAtLastError(); a stale sticky
  // error from an earlier call would be misattributed to the scan inside hash_partition.
  (void)cudaGetLastError();

  auto partition_result = cudf::hash_partition(effective_table,
                                               effective_key_idx,
                                               num_partitions,
                                               cudf::hash_id::HASH_MURMUR3,
                                               cudf::DEFAULT_HASH_SEED,
                                               stream,
                                               memory_space.get_default_allocator());

  // Drop the reordered copies of the appended cast-key columns so callers only ever see the
  // original schema. The cast temporaries themselves (`owned_cast_cols`) are freed on return.
  auto reordered = std::move(partition_result.first);
  if (reordered->num_columns() > orig_num_cols) {
    auto columns = reordered->release();
    columns.resize(orig_num_cols);
    reordered = std::make_unique<cudf::table>(std::move(columns));
  }
  return hashed_input{std::move(reordered), std::move(partition_result.second)};
}

/// Row bounds [begin, end) of every partition in a `hashed_input`, flattened for `cudf::slice`.
std::vector<cudf::size_type> partition_slice_indices(const hashed_input& hashed, int num_partitions)
{
  std::vector<cudf::size_type> slice_indices;
  slice_indices.reserve(num_partitions * 2);
  for (int i = 0; i < num_partitions; ++i) {
    slice_indices.push_back(hashed.offsets[i]);
    slice_indices.push_back(i == num_partitions - 1 ? hashed.table->num_rows()
                                                    : hashed.offsets[i + 1]);
  }
  return slice_indices;
}

}  // namespace

std::vector<std::shared_ptr<cucascade::data_batch>> gpu_partition_impl::hash_partition(
  const cucascade::read_only_data_batch& input,
  const std::vector<int>& partition_key_idx,
  const std::vector<cudf::data_type>& partition_key_cast_types,
  int num_partitions,
  rmm::cuda_stream_view stream,
  cucascade::memory::memory_space& memory_space,
  const telemetry::batch_telemetry_info& telemetry_info)
{
  // Sanity check.
  if (num_partitions < 2) {
    throw std::runtime_error("`num_partitions` in `hash_partition()` should be at least 2");
  }

  auto hashed = hash_partition_front_half(get_cudf_table_view(input),
                                          partition_key_idx,
                                          partition_key_cast_types,
                                          num_partitions,
                                          stream,
                                          memory_space);

  // Slice from the reordered table to create separate table partitions.
  std::vector<std::shared_ptr<cucascade::data_batch>> output_batches;
  output_batches.reserve(num_partitions);
  auto sliced_partition_views =
    cudf::slice(hashed.table->view(), partition_slice_indices(hashed, num_partitions), stream);
  for (int i = 0; i < num_partitions; ++i) {
    auto output_partition = std::make_unique<cudf::table>(
      sliced_partition_views[i], stream, memory_space.get_default_allocator());
    output_batches.push_back(
      make_data_batch(std::move(output_partition), memory_space, stream, telemetry_info));
  }

  return output_batches;
}

std::vector<std::shared_ptr<cucascade::data_batch>> gpu_partition_impl::hash_partition_coalesce(
  const std::vector<cucascade::read_only_data_batch>& inputs,
  const std::vector<int>& partition_key_idx,
  const std::vector<cudf::data_type>& partition_key_cast_types,
  int num_partitions,
  rmm::cuda_stream_view stream,
  cucascade::memory::memory_space& memory_space,
  const telemetry::batch_telemetry_info& telemetry_info)
{
  if (inputs.empty()) {
    throw std::runtime_error("`inputs` in `hash_partition_coalesce()` should not be empty");
  }
  if (num_partitions < 2) {
    throw std::runtime_error(
      "`num_partitions` in `hash_partition_coalesce()` should be at least 2");
  }

  auto mr                = memory_space.get_default_allocator();
  const auto num_inputs  = inputs.size();
  const auto num_columns = get_cudf_table_view(inputs.front()).num_columns();
  int64_t total_rows     = 0;
  for (const auto& input : inputs) {
    const auto input_table = get_cudf_table_view(input);
    // Every input is indexed by column below, and every output is allocated in `memory_space`.
    if (input_table.num_columns() != num_columns || input.get_memory_space() != &memory_space) {
      throw std::runtime_error(
        "`inputs` of `hash_partition_coalesce()` must share the column count and the target "
        "memory space");
    }
    total_rows += input_table.num_rows();
  }
  if (total_rows > std::numeric_limits<cudf::size_type>::max()) {
    throw std::runtime_error(
      "Total row count of `inputs` in `hash_partition_coalesce()` exceeds cudf::size_type");
  }

  // Split each private reordered table into per-column owners so each column can be released
  // as soon as every destination has consumed it, bounding peak memory.
  std::vector<std::vector<std::unique_ptr<cudf::column>>> reordered_columns(num_inputs);
  std::vector<std::vector<cudf::size_type>> slice_indices(num_inputs);
  for (size_t i = 0; i < num_inputs; ++i) {
    auto hashed          = hash_partition_front_half(get_cudf_table_view(inputs[i]),
                                            partition_key_idx,
                                            partition_key_cast_types,
                                            num_partitions,
                                            stream,
                                            memory_space);
    slice_indices[i]     = partition_slice_indices(hashed, num_partitions);
    reordered_columns[i] = hashed.table->release();
  }

  std::vector<std::vector<std::unique_ptr<cudf::column>>> output_columns(num_partitions);
  for (auto& columns : output_columns) {
    columns.reserve(num_columns);
  }
  std::vector<std::vector<cudf::column_view>> input_slices(num_inputs);
  std::vector<cudf::column_view> non_empty_slices;
  non_empty_slices.reserve(num_inputs);
  for (int c = 0; c < num_columns; ++c) {
    for (size_t i = 0; i < num_inputs; ++i) {
      input_slices[i] = cudf::slice(reordered_columns[i][c]->view(), slice_indices[i], stream);
    }
    for (int p = 0; p < num_partitions; ++p) {
      non_empty_slices.clear();
      for (size_t i = 0; i < num_inputs; ++i) {
        if (input_slices[i][p].size() > 0) { non_empty_slices.push_back(input_slices[i][p]); }
      }
      std::unique_ptr<cudf::column> column;
      if (non_empty_slices.empty()) {
        // Zero-row copy keeps the exact type (and children for nested/string columns).
        column = std::make_unique<cudf::column>(input_slices[0][p], stream, mr);
      } else if (non_empty_slices.size() == 1) {
        column = std::make_unique<cudf::column>(non_empty_slices.front(), stream, mr);
      } else {
        column = cudf::concatenate(non_empty_slices, stream, mr);
      }
      output_columns[p].push_back(std::move(column));
    }

    // Release column c without a stream sync: the copies reading it are enqueued on `stream`,
    // and the GPU memory space's allocator frees with cudaFreeAsync on that same stream (its
    // reservation adaptor forwards deallocate() without caching blocks), so the CUDA mempool
    // cannot hand the block to another stream before those reads complete. This relies on the
    // reordered columns being read only on `stream`; a non-stream-ordered allocator would need a
    // sync here.
    for (size_t i = 0; i < num_inputs; ++i) {
      input_slices[i].clear();
      reordered_columns[i][c].reset();
    }
  }

  std::vector<std::shared_ptr<cucascade::data_batch>> output_batches;
  output_batches.reserve(num_partitions);
  for (int p = 0; p < num_partitions; ++p) {
    auto output_partition = std::make_unique<cudf::table>(std::move(output_columns[p]));
    output_batches.push_back(
      make_data_batch(std::move(output_partition), memory_space, stream, telemetry_info));
  }
  return output_batches;
}

std::vector<std::shared_ptr<cucascade::data_batch>> gpu_partition_impl::evenly_partition(
  const cucascade::read_only_data_batch& input,
  int num_partitions,
  rmm::cuda_stream_view stream,
  cucascade::memory::memory_space& memory_space,
  const telemetry::batch_telemetry_info& telemetry_info)
{
  // Sanity check.
  if (num_partitions < 2) {
    throw std::runtime_error("`num_partitions` in `evenly_partition()` should be at least 2");
  }

  // Compute slice indices
  auto input_table                        = get_cudf_table_view(input);
  cudf::size_type partition_num_rows_base = input_table.num_rows() / num_partitions;
  cudf::size_type remainder               = input_table.num_rows() % num_partitions;
  std::vector<cudf::size_type> slice_indices;
  for (int i = 0; i < num_partitions; ++i) {
    cudf::size_type curr_partition_num_rows = partition_num_rows_base + (i < remainder ? 1 : 0);
    slice_indices.push_back(i == 0 ? 0 : slice_indices.back());
    slice_indices.push_back(slice_indices.back() + curr_partition_num_rows);
  }

  // Slice and create separate partitions
  std::vector<std::shared_ptr<cucascade::data_batch>> output_batches;
  auto sliced_partition_views = cudf::slice(input_table, slice_indices, stream);
  for (int i = 0; i < num_partitions; ++i) {
    auto output_partition = std::make_unique<cudf::table>(
      sliced_partition_views[i], stream, memory_space.get_default_allocator());
    output_batches.push_back(
      make_data_batch(std::move(output_partition), memory_space, stream, telemetry_info));
  }

  return output_batches;
}

}  // namespace op
}  // namespace sirius
