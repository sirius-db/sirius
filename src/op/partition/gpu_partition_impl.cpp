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
#include "memory/size_arithmetic.hpp"
#include "op/aggregate/aggregate_op_util.hpp"
#include "op/key_preparation.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/hashing.hpp>
#include <cudf/partitioning.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/strings/detail/utilities.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace sirius {
namespace op {

namespace {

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
                                            ::cuda::mr::device_resource_ref mr)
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

/// @p input with its dictionary carriers in @p key_indices decoded, so their rows hash as they do
/// in batches that carry their strings. The decoded columns are appended to @p owners.
cudf::table_view decode_carrier_keys(cudf::table_view input,
                                     std::vector<int> const& key_indices,
                                     std::vector<std::unique_ptr<cudf::column>>& owners,
                                     ::cuda::stream_ref stream,
                                     ::cuda::mr::device_resource_ref mr)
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

/// @p table with its costly carriers (see costly_carrier) decoded.
std::unique_ptr<cudf::table> decode_costly_carriers(std::unique_ptr<cudf::table> table,
                                                    int num_partitions,
                                                    std::size_t batch_bytes,
                                                    ::cuda::stream_ref stream,
                                                    ::cuda::mr::device_resource_ref mr)
{
  auto columns = table->release();
  for (auto& column : columns) {
    if (costly_carrier(*column, num_partitions, batch_bytes)) {
      column = decode_dictionary_carrier(column->view(), stream, mr);
    }
  }
  return std::make_unique<cudf::table>(std::move(columns));
}

/// Reordered columns and the row ranges for each partition. A single input can release
/// each column as soon as its slices have been copied to the outputs.
struct partitioned_table {
  std::vector<std::unique_ptr<cudf::column>> columns;
  std::vector<cudf::size_type> slice_indices;
};

partitioned_table partition_rows(const cucascade::read_only_data_batch& input,
                                 const std::vector<int>& partition_key_idx,
                                 const std::vector<cudf::data_type>& partition_key_cast_types,
                                 int num_partitions,
                                 ::cuda::stream_ref stream,
                                 cucascade::memory::memory_space& memory_space,
                                 uint32_t seed,
                                 bool preserve_input_order)
{
  // Sanity check.
  if (num_partitions < 2) {
    throw std::runtime_error("`num_partitions` in `hash_partition()` should be at least 2");
  }

  std::vector<std::unique_ptr<cudf::column>> decoded_keys;
  auto input_table = decode_carrier_keys(get_cudf_table_view(input),
                                         partition_key_idx,
                                         decoded_keys,
                                         stream,
                                         memory_space.get_default_allocator());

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
      auto const key = input_table.column(partition_key_idx[i]);
      // A HUGEINT key (DECIMAL128, scale 0) hashes as its INT64 wrap, like a BIGINT key; that is
      // a hash-only conversion, not a carrier restore.
      bool const hugeint_to_int64 = key.type() == hugeint_carrier_type() &&
                                    partition_key_cast_types[i].id() == cudf::type_id::INT64;
      auto cast_col =
        hugeint_to_int64
          ? cudf::cast(
              key, partition_key_cast_types[i], stream, memory_space.get_default_allocator())
          : restore_prepared_key(
              key, partition_key_cast_types[i], stream, memory_space.get_default_allocator());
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

  // Only the reordered temporary is consumed. The read-only input stays intact, including
  // when allocation fails and the executor retries the operator from the original batch.
  auto reordered_columns = partition_result.first->release();
  // Appended hash-only cast columns do not belong to the output.
  reordered_columns.resize(orig_num_cols);
  std::vector<cudf::size_type> slice_indices;
  slice_indices.reserve(num_partitions * 2);
  for (int i = 0; i < num_partitions; ++i) {
    slice_indices.push_back(partition_result.second[i]);
    slice_indices.push_back(i == num_partitions - 1 ? input_table.num_rows()
                                                    : partition_result.second[i + 1]);
  }
  return {std::move(reordered_columns), std::move(slice_indices)};
}

/// The characters in the STRING columns of @p view, which has rows and can be a slice: the
/// difference between the offsets at its two ends, read on @p stream. chars_size() would give the
/// characters of the whole column a slice was cut from.
std::size_t string_chars(cudf::table_view const& view, ::cuda::stream_ref stream)
{
  std::size_t chars = 0;
  for (auto const& column : view) {
    if (column.type().id() != cudf::type_id::STRING) { continue; }
    auto const offsets = cudf::strings_column_view(column).offsets();
    chars += static_cast<std::size_t>(
      cudf::strings::detail::get_offset_value(offsets, column.offset() + column.size(), stream) -
      cudf::strings::detail::get_offset_value(offsets, column.offset(), stream));
  }
  return chars;
}

/// The column types of @p view that decide whether tables can be concatenated: a dictionary
/// carrier counts as the STRING it stands for, since concatenate_carriers() reconciles the two.
std::vector<cudf::data_type> concatenation_schema(cudf::table_view const& view)
{
  std::vector<cudf::data_type> schema;
  schema.reserve(view.num_columns());
  for (auto const& column : view) {
    schema.push_back(column.type().id() == cudf::type_id::DICTIONARY32
                       ? cudf::data_type{cudf::type_id::STRING}
                       : column.type());
  }
  return schema;
}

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
  auto [reordered_columns, slice_indices] = partition_rows(input,
                                                           partition_key_idx,
                                                           partition_key_cast_types,
                                                           num_partitions,
                                                           stream,
                                                           memory_space,
                                                           seed,
                                                           preserve_input_order);
  std::vector<std::shared_ptr<cucascade::data_batch>> output_batches;
  output_batches.reserve(num_partitions);
  std::vector<std::vector<std::unique_ptr<cudf::column>>> output_columns(num_partitions);
  for (auto& columns : output_columns) {
    columns.reserve(reordered_columns.size());
  }
  for (auto& column : reordered_columns) {
    {
      auto const slices = cudf::slice(column->view(), slice_indices, stream);
      for (int i = 0; i < num_partitions; ++i) {
        output_columns[i].push_back(
          std::make_unique<cudf::column>(slices[i], stream, memory_space.get_default_allocator()));
      }
    }
    // All copies of this column have been submitted on its allocation stream. Release it
    // before cloning the next column so completed outputs replace the reordered temporary.
    column.reset();
  }
  for (int i = 0; i < num_partitions; ++i) {
    auto output_partition = std::make_unique<cudf::table>(std::move(output_columns[i]));
    output_batches.push_back(
      make_data_batch(std::move(output_partition), memory_space, stream, telemetry_info));
  }
  return output_batches;
}

std::vector<partitioned_batch> gpu_partition_impl::hash_partition_group(
  std::size_t input_count,
  absl::FunctionRef<cucascade::read_only_data_batch const&(std::size_t)> read_at,
  const std::vector<int>& partition_key_idx,
  const std::vector<cudf::data_type>& partition_key_cast_types,
  int num_partitions,
  ::cuda::stream_ref stream,
  cucascade::memory::memory_space& memory_space,
  const telemetry::batch_telemetry_info& telemetry_info,
  uint32_t seed,
  std::size_t max_string_chars)
{
  if (input_count == 0) { throw std::runtime_error("`hash_partition()` needs an input batch"); }
  auto const mr = memory_space.get_default_allocator();
  // Grouped inputs keep their slices alive until the rows for each destination are gathered.
  struct sliced_input {
    std::unique_ptr<cudf::table> table;
    std::vector<cudf::table_view> partitions;
  };
  std::vector<sliced_input> partitioned;
  partitioned.reserve(input_count);
  for (std::size_t i = 0; i < input_count; ++i) {
    auto const& input       = read_at(i);
    auto [columns, indices] = partition_rows(input,
                                             partition_key_idx,
                                             partition_key_cast_types,
                                             num_partitions,
                                             stream,
                                             memory_space,
                                             seed,
                                             /*preserve_input_order=*/false);
    auto table              = std::make_unique<cudf::table>(std::move(columns));
    auto partitions         = cudf::slice(table->view(), indices, stream);
    partitioned.push_back({std::move(table), std::move(partitions)});
  }

  constexpr auto row_limit = static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max());
  // The sizes the inputs were grouped by can be estimates (a projection's view reports an average
  // for each STRING column), so the characters are checked here. The reordered copies know their
  // size: when that is under the limit no output can pass it, and no offset is read.
  std::size_t copied_bytes = 0;
  for (auto const& input : partitioned) {
    copied_bytes = memory::saturating_add(copied_bytes, input.table->alloc_size());
  }
  bool const measure_chars = copied_bytes > max_string_chars;
  std::vector<partitioned_batch> output_batches;
  output_batches.reserve(num_partitions);
  for (int partition = 0; partition < num_partitions; ++partition) {
    // The rows gathered for one output batch. Inputs whose column types differ (a wide integer
    // SUM's partials are INT64 or DECIMAL128, batch by batch) cannot be concatenated and leave
    // a batch each.
    struct pending_output {
      std::vector<cudf::data_type> schema;
      std::vector<cudf::table_view> rows;
      std::size_t num_rows = 0;
      std::size_t chars    = 0;
    };
    std::vector<pending_output> pending;
    bool emitted = false;
    // A copy of a single view, as for one input, or the concatenation that takes that copy's place.
    auto const emit = [&](pending_output& output) {
      auto table = output.rows.size() == 1
                     ? std::make_unique<cudf::table>(output.rows.front(), stream, mr)
                     : concatenate_carriers(std::move(output.rows), stream, mr);
      output_batches.push_back(
        {static_cast<std::size_t>(partition),
         make_data_batch(std::move(table), memory_space, stream, telemetry_info)});
      output.rows.clear();
      output.num_rows = 0;
      output.chars    = 0;
      emitted         = true;
    };
    for (auto const& input : partitioned) {
      auto const& view = input.partitions[partition];
      if (view.num_rows() == 0) { continue; }
      auto schema = concatenation_schema(view);
      auto match  = std::ranges::find(pending, schema, &pending_output::schema);
      if (match == pending.end()) {
        pending.push_back({std::move(schema), {}, 0, 0});
        match = std::prev(pending.end());
      }
      auto const view_rows  = static_cast<std::size_t>(view.num_rows());
      auto const view_chars = measure_chars ? string_chars(view, stream) : std::size_t{0};
      // A destination with more rows than one cuDF column holds, or with characters up to the
      // size where cuDF gives a strings column 64-bit offsets, gets them in several batches.
      if (!match->rows.empty() &&
          (view_rows > row_limit - match->num_rows ||
           view_chars > max_string_chars - std::min(match->chars, max_string_chars))) {
        emit(*match);
      }
      match->rows.push_back(view);
      match->num_rows += view_rows;
      match->chars += view_chars;
    }
    for (auto& output : pending) {
      if (!output.rows.empty()) { emit(output); }
    }
    // A destination no input has rows for still gets its (empty) batch, as with one input.
    if (!emitted) {
      pending_output empty{{}, {partitioned.front().partitions[partition]}, 0, 0};
      emit(empty);
    }
  }
  return output_batches;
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
