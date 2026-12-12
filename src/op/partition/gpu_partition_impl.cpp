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

#include "cudf/hugeint_carrier.hpp"
#include "data/data_batch_utils.hpp"
#include "helper/numeric_narrowing.hpp"
#include "op/aggregate/aggregate_op_util.hpp"
#include "op/key_preparation.hpp"

#include <cudf/copying.hpp>
#include <cudf/partitioning.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/version_config.hpp>

#if CUDF_VERSION_LT(27, 2, 0)
#include <cudf/binaryop.hpp>
#include <cudf/filling.hpp>
#include <cudf/hashing.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <vector>

namespace sirius {
namespace op {

namespace {

#if CUDF_VERSION_LT(27, 2, 0)
/// The reordered table and the start offset of each partition, as `cudf::hash_partition` returns
/// them.
using hash_partition_result = std::pair<std::unique_ptr<cudf::table>, std::vector<cudf::size_type>>;

/// Partition number of each row: the MurmurHash3 row hash (seeded with @p seed) modulo
/// @p num_partitions.
std::unique_ptr<cudf::column> partition_ids(cudf::table_view const& input,
                                            std::vector<cudf::size_type> const& key_indices,
                                            int num_partitions,
                                            uint32_t seed,
                                            ::cuda::stream_ref stream)
{
  CUDF_EXPECTS(num_partitions > 0, "hash partition: num_partitions must be positive");
  auto const temp_mr = cudf::get_current_device_resource_ref();
  auto const hashes =
    cudf::hashing::murmurhash3_x86_32(input.select(key_indices), seed, stream, temp_mr);
  cudf::numeric_scalar<uint32_t> const partition_count(
    static_cast<uint32_t>(num_partitions), true, stream, temp_mr);
  auto const ids = cudf::binary_operation(hashes->view(),
                                          partition_count,
                                          cudf::binary_operator::MOD,
                                          cudf::data_type{cudf::type_id::UINT32},
                                          stream,
                                          temp_mr);
  return cudf::cast(ids->view(), cudf::data_type{cudf::type_id::INT32}, stream, temp_mr);
}

/// Hash-partitions @p input and keeps the input order within each partition, which lets a merge of
/// partitions of sorted inputs treat them as sorted. A row's partition is its MurmurHash3 row hash
/// with @p seed modulo @p num_partitions, which is how `cudf::hash_partition` assigns rows too, so
/// equal keys land in the same partition whichever of the two functions partitions a batch.
hash_partition_result stable_hash_partition(cudf::table_view const& input,
                                            std::vector<cudf::size_type> const& key_indices,
                                            int num_partitions,
                                            uint32_t seed,
                                            ::cuda::stream_ref stream,
                                            rmm::device_async_resource_ref mr)
{
  auto const temp_mr = cudf::get_current_device_resource_ref();
  auto const ids     = partition_ids(input, key_indices, num_partitions, seed, stream);

  // The stable sort of the partition numbers is the gather map, so rows of one partition keep
  // their input order.
  auto const row_order = cudf::stable_sorted_order(
    cudf::table_view({ids->view()}), {cudf::order::ASCENDING}, {}, stream, temp_mr);
  auto reordered =
    cudf::gather(input, row_order->view(), cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);

  // Partition start offsets: the first row of each partition number in the sorted ids.
  auto const sorted_ids = cudf::gather(cudf::table_view({ids->view()}),
                                       row_order->view(),
                                       cudf::out_of_bounds_policy::DONT_CHECK,
                                       stream,
                                       temp_mr);
  cudf::numeric_scalar<int32_t> const first_partition(0, true, stream, temp_mr);
  auto const needles        = cudf::sequence(num_partitions, first_partition, stream, temp_mr);
  auto const device_offsets = cudf::lower_bound(sorted_ids->view(),
                                                cudf::table_view({needles->view()}),
                                                {cudf::order::ASCENDING},
                                                {cudf::null_order::AFTER},
                                                stream,
                                                temp_mr);
  std::vector<cudf::size_type> offsets(num_partitions);
  CUDF_CUDA_TRY(cudaMemcpyAsync(offsets.data(),
                                device_offsets->view().data<cudf::size_type>(),
                                num_partitions * sizeof(cudf::size_type),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  stream.sync();
  return {std::move(reordered), std::move(offsets)};
}
#endif

/// @p input with its dictionary carriers in @p key_indices decoded, so their rows hash as they do
/// in batches that carry their strings. The decoded columns are appended to @p owners.
cudf::table_view decode_carrier_keys(cudf::table_view input,
                                     std::vector<int> const& key_indices,
                                     std::vector<std::unique_ptr<cudf::column>>& owners,
                                     ::cuda::stream_ref stream,
                                     rmm::device_async_resource_ref mr)
{
  std::vector<cudf::column_view> columns(input.begin(), input.end());
  bool decoded = false;
  for (auto const i : key_indices) {
    if (columns[i].type().id() != cudf::type_id::DICTIONARY32) { continue; }
    owners.push_back(decode_dictionary_carrier(columns[i], stream, mr));
    columns[i] = owners.back()->view();
    decoded    = true;
  }
  return decoded ? cudf::table_view(columns) : input;
}

/// Whether splitting a batch of @p batch_bytes into @p num_partitions copies too many of carrier
/// @p column's keys: each partition copies them whole, which is too much once the keys times the
/// partitions exceed an eighth of the batch.
bool costly_carrier(cudf::column const& column, int num_partitions, std::size_t batch_bytes)
{
  return column.type().id() == cudf::type_id::DICTIONARY32 &&
         dictionary_keys_bytes(column) * static_cast<std::size_t>(num_partitions) > batch_bytes / 8;
}

#if CUDF_VERSION_LT(27, 2, 0)
/// @p table with its costly carriers (see costly_carrier) decoded.
std::unique_ptr<cudf::table> decode_costly_carriers(std::unique_ptr<cudf::table> table,
                                                    int num_partitions,
                                                    std::size_t batch_bytes,
                                                    ::cuda::stream_ref stream,
                                                    rmm::device_async_resource_ref mr)
{
  auto columns = table->release();
  for (auto& column : columns) {
    if (costly_carrier(*column, num_partitions, batch_bytes)) {
      column = decode_dictionary_carrier(column->view(), stream, mr);
    }
  }
  return std::make_unique<cudf::table>(std::move(columns));
}
#endif

}  // namespace

std::vector<std::shared_ptr<cucascade::data_batch>> gpu_partition_impl::hash_partition(
  const cucascade::read_only_data_batch& input,
  const std::vector<int>& partition_key_idx,
  const std::vector<cudf::data_type>& partition_key_cast_types,
  int num_partitions,
  ::cuda::stream_ref stream,
  cucascade::memory::memory_space& memory_space,
  const telemetry::batch_telemetry_info& telemetry_info,
  uint32_t seed,
  bool preserve_input_order)
{
  // Sanity check.
  if (num_partitions < 2) {
    throw std::runtime_error("`num_partitions` in `hash_partition()` should be at least 2");
  }

  auto const mr = memory_space.get_default_allocator();
  std::vector<std::unique_ptr<cudf::column>> decoded_keys;
  auto input_table =
    decode_carrier_keys(get_cudf_table_view(input), partition_key_idx, decoded_keys, stream, mr);

  auto cast_hash_key = [&](cudf::column_view const& key,
                           cudf::data_type target_type) -> std::unique_ptr<cudf::column> {
    // A HUGEINT key (DECIMAL128, scale 0) hashes as its INT64 wrap, like a BIGINT key; that is
    // a hash-only conversion, not a carrier restore.
    bool const hugeint_to_int64 =
      key.type() == hugeint_carrier_type() && target_type.id() == cudf::type_id::INT64;
    return hugeint_to_int64 ? cudf::cast(key, target_type, stream, mr)
                            : restore_prepared_key(key, target_type, stream, mr);
  };

#if !CUDF_VERSION_LT(27, 2, 0)
  std::vector<std::unique_ptr<cudf::column>> owned_cast_cols;
  std::vector<cudf::column_view> key_views;
  key_views.reserve(partition_key_idx.size());
  for (auto const idx : partition_key_idx) {
    key_views.push_back(input_table.column(idx));
  }
  for (size_t i = 0; i < partition_key_cast_types.size(); i++) {
    if (partition_key_cast_types[i].id() != cudf::type_id::EMPTY) {
      auto cast_col =
        cast_hash_key(input_table.column(partition_key_idx[i]), partition_key_cast_types[i]);
      if (!cast_col) { continue; }
      key_views[i] = cast_col->view();
      owned_cast_cols.push_back(std::move(cast_col));
    }
  }

  // Clear any stale sticky CUDA error before CUB dispatch inside hash_partition_indices.
  (void)cudaGetLastError();

  bool keep_input_order = false;
  if (preserve_input_order && key_views.size() == 1) {
    auto const& key  = key_views[0];
    keep_input_order = cudf::is_fixed_width(key.type()) && !cudf::is_floating_point(key.type()) &&
                       keys_ascending(key, stream);
  }
  auto const order =
    keep_input_order ? cudf::partition_order::STABLE : cudf::partition_order::UNSTABLE;
  auto [gather_map, offsets] = cudf::hash_partition_indices(cudf::table_view(key_views),
                                                            num_partitions,
                                                            order,
                                                            cudf::hash_id::HASH_MURMUR3,
                                                            seed,
                                                            stream,
                                                            mr);
  owned_cast_cols.clear();

  std::vector<cudf::size_type> slice_indices;
  slice_indices.reserve(static_cast<std::size_t>(num_partitions) * 2);
  for (int i = 0; i < num_partitions; ++i) {
    slice_indices.push_back(offsets[i]);
    slice_indices.push_back(offsets[i + 1]);
  }
  auto const map_slices = cudf::slice(gather_map->view(), slice_indices, stream);

  // Decode non-key dictionary carriers whose key buffer would be duplicated too many times across
  // partitions, probing one non-empty partition so key size is known without a device sync.
  std::vector<cudf::column_view> gather_cols(input_table.begin(), input_table.end());
  std::vector<std::unique_ptr<cudf::column>> decoded_carriers;
  if (input_table.num_rows() > 0) {
    int probe_part = -1;
    for (int i = 0; i < num_partitions; ++i) {
      if (offsets[i + 1] > offsets[i]) {
        probe_part = i;
        break;
      }
    }
    auto const batch_bytes = input.get_data()->get_size_in_bytes();
    for (cudf::size_type c = 0; probe_part >= 0 && c < input_table.num_columns(); ++c) {
      if (gather_cols[c].type().id() != cudf::type_id::DICTIONARY32) { continue; }
      auto probe = cudf::gather(cudf::table_view({gather_cols[c]}),
                                map_slices[probe_part],
                                cudf::out_of_bounds_policy::DONT_CHECK,
                                stream,
                                mr);
      if (costly_carrier(probe->get_column(0), num_partitions, batch_bytes)) {
        probe.reset();
        decoded_carriers.push_back(decode_dictionary_carrier(gather_cols[c], stream, mr));
        gather_cols[c] = decoded_carriers.back()->view();
      }
    }
  }
  cudf::table_view const gather_table(gather_cols);

  auto const num_cols = gather_table.num_columns();
  std::vector<cudf::size_type> col_major_idx;
  std::vector<cudf::size_type> batched_idx;
  col_major_idx.reserve(static_cast<std::size_t>(num_cols));
  batched_idx.reserve(static_cast<std::size_t>(num_cols));
  for (cudf::size_type c = 0; c < num_cols; ++c) {
    auto const& col = gather_table.column(c);
    if (cudf::is_fixed_width(col.type()) && !col.nullable()) {
      col_major_idx.push_back(c);
    } else {
      batched_idx.push_back(c);
    }
  }

  std::vector<std::shared_ptr<cucascade::data_batch>> output_batches;
  output_batches.reserve(num_partitions);
  if (col_major_idx.empty()) {
    for (int i = 0; i < num_partitions; ++i) {
      auto output_partition = cudf::gather(
        gather_table, map_slices[i], cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);
      output_batches.push_back(
        make_data_batch(std::move(output_partition), memory_space, stream, telemetry_info));
    }
    return output_batches;
  }

  std::vector<std::vector<std::unique_ptr<cudf::column>>> output_columns(num_partitions);
  for (auto& cols : output_columns) {
    cols.resize(static_cast<std::size_t>(num_cols));
  }
  // Gather non-nullable fixed-width columns one column at a time across all partitions so each
  // column stays resident in L2 without per-call bitmask or string offset syncs.
  for (auto const c : col_major_idx) {
    cudf::table_view const single({gather_table.column(c)});
    for (int i = 0; i < num_partitions; ++i) {
      auto gathered =
        cudf::gather(single, map_slices[i], cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);
      output_columns[i][c] = std::move(gathered->release()[0]);
    }
  }
  if (!batched_idx.empty()) {
    auto const batched_view = gather_table.select(batched_idx);
    for (int i = 0; i < num_partitions; ++i) {
      auto gathered = cudf::gather(
        batched_view, map_slices[i], cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);
      auto cols = gathered->release();
      for (std::size_t k = 0; k < batched_idx.size(); ++k) {
        output_columns[i][batched_idx[k]] = std::move(cols[k]);
      }
    }
  }
  gather_map.reset();
  for (int i = 0; i < num_partitions; ++i) {
    auto output_partition = std::make_unique<cudf::table>(std::move(output_columns[i]));
    output_batches.push_back(
      make_data_batch(std::move(output_partition), memory_space, stream, telemetry_info));
  }
  return output_batches;
#else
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
        cast_hash_key(input_table.column(partition_key_idx[i]), partition_key_cast_types[i]);
      if (!cast_col) { continue; }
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

  // A sorted single key is the shape of a sorted-key partial aggregate, whose merge uses the
  // sorted-keys group-by when its partials stay in order. Only then is the stable partition worth
  // its sort, so the planner asks for it only where a merge of sorted partials follows.
  // `cudf::hash_partition` assigns rows to the partition MurmurHash3(key) % n, like the
  // stable partition, so batches of one input may take different paths. Any other input is
  // partitioned as before.
  bool keep_input_order = false;
  if (preserve_input_order && effective_key_idx.size() == 1) {
    auto const& key  = effective_table.column(effective_key_idx[0]);
    keep_input_order = cudf::is_fixed_width(key.type()) && !cudf::is_floating_point(key.type()) &&
                       keys_ascending(key, stream);
  }
  auto partition_result = keep_input_order
                            ? stable_hash_partition(effective_table,
                                                    effective_key_idx,
                                                    num_partitions,
                                                    seed,
                                                    stream,
                                                    memory_space.get_default_allocator())
                            : cudf::hash_partition(effective_table,
                                                   effective_key_idx,
                                                   num_partitions,
                                                   cudf::hash_id::HASH_MURMUR3,
                                                   seed,
                                                   stream,
                                                   memory_space.get_default_allocator());
  // The partitioned table owns its carriers' keys, whose size it knows without a sync.
  partition_result.first = decode_costly_carriers(std::move(partition_result.first),
                                                  num_partitions,
                                                  input.get_data()->get_size_in_bytes(),
                                                  stream,
                                                  memory_space.get_default_allocator());

  // Build a column-index list for the original (non-cast) columns.
  std::vector<cudf::size_type> orig_col_indices;
  orig_col_indices.reserve(orig_num_cols);
  for (int i = 0; i < orig_num_cols; i++) {
    orig_col_indices.push_back(i);
  }

  // Slice from the reordered table to create separate table partitions.
  std::vector<std::shared_ptr<cucascade::data_batch>> output_batches;
  output_batches.reserve(num_partitions);
  std::vector<cudf::size_type> slice_indices;
  slice_indices.reserve(num_partitions * 2);
  for (int i = 0; i < num_partitions; ++i) {
    slice_indices.push_back(partition_result.second[i]);
    slice_indices.push_back(i == num_partitions - 1 ? input_table.num_rows()
                                                    : partition_result.second[i + 1]);
  }
  auto sliced_partition_views = cudf::slice(partition_result.first->view(), slice_indices, stream);
  for (int i = 0; i < num_partitions; ++i) {
    // Drop any appended cast columns from the output.
    auto output_partition =
      std::make_unique<cudf::table>(sliced_partition_views[i].select(orig_col_indices),
                                    stream,
                                    memory_space.get_default_allocator());
    output_batches.push_back(
      make_data_batch(std::move(output_partition), memory_space, stream, telemetry_info));
  }

  return output_batches;
#endif
}

std::vector<std::shared_ptr<cucascade::data_batch>> gpu_partition_impl::evenly_partition(
  const cucascade::read_only_data_batch& input,
  int num_partitions,
  ::cuda::stream_ref stream,
  cucascade::memory::memory_space& memory_space,
  const telemetry::batch_telemetry_info& telemetry_info)
{
  // Sanity check.
  if (num_partitions < 2) {
    throw std::runtime_error("`num_partitions` in `evenly_partition()` should be at least 2");
  }

  auto input_table = get_cudf_table_view(input);

  // Compute slice indices
  cudf::size_type partition_num_rows_base = input_table.num_rows() / num_partitions;
  cudf::size_type remainder               = input_table.num_rows() % num_partitions;
  std::vector<cudf::size_type> slice_indices;
  for (int i = 0; i < num_partitions; ++i) {
    cudf::size_type curr_partition_num_rows = partition_num_rows_base + (i < remainder ? 1 : 0);
    slice_indices.push_back(i == 0 ? 0 : slice_indices.back());
    slice_indices.push_back(slice_indices.back() + curr_partition_num_rows);
  }

  // Slice and create separate partitions
  auto const mr               = memory_space.get_default_allocator();
  auto sliced_partition_views = cudf::slice(input_table, slice_indices, stream);
  auto first = std::make_unique<cudf::table>(sliced_partition_views[0], stream, mr);

  // Every partition copies a carrier's keys whole; the first copy owns them, so it knows their size
  // without a sync.
  std::vector<cudf::column_view> columns(input_table.begin(), input_table.end());
  std::vector<std::unique_ptr<cudf::column>> decoded_carriers;
  auto const batch_bytes = input.get_data()->get_size_in_bytes();
  for (cudf::size_type c = 0; c < input_table.num_columns(); ++c) {
    if (!costly_carrier(first->get_column(c), num_partitions, batch_bytes)) { continue; }
    decoded_carriers.push_back(decode_dictionary_carrier(columns[c], stream, mr));
    columns[c] = decoded_carriers.back()->view();
  }
  if (!decoded_carriers.empty()) {
    sliced_partition_views = cudf::slice(cudf::table_view(columns), slice_indices, stream);
    first                  = std::make_unique<cudf::table>(sliced_partition_views[0], stream, mr);
  }

  std::vector<std::shared_ptr<cucascade::data_batch>> output_batches;
  for (int i = 0; i < num_partitions; ++i) {
    auto output_partition =
      i == 0 ? std::move(first)
             : std::make_unique<cudf::table>(sliced_partition_views[i], stream, mr);
    output_batches.push_back(
      make_data_batch(std::move(output_partition), memory_space, stream, telemetry_info));
  }

  return output_batches;
}

}  // namespace op
}  // namespace sirius
