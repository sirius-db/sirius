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
#include "data/batch_properties.hpp"
#include "data/data_batch_utils.hpp"
#include "helper/numeric_narrowing.hpp"
#include "op/aggregate/aggregate_op_util.hpp"
#include "op/key_preparation.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/hashing.hpp>
#include <cudf/partitioning.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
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

/// A column of @p type, a fixed-width non-floating-point type, holding @p values as the integers
/// that type stores.
std::unique_ptr<cudf::column> integer_column(cudf::data_type type,
                                             std::vector<__int128_t> const& values,
                                             ::cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr)
{
  auto const width = cudf::size_of(type);
  std::vector<std::byte> bytes(values.size() * width);
  for (std::size_t i = 0; i < values.size(); ++i) {
    // Little-endian: the low bytes of the two's complement value are the narrower integer.
    std::memcpy(bytes.data() + i * width, &values[i], width);
  }
  auto column = cudf::make_fixed_width_column(
    type, static_cast<cudf::size_type>(values.size()), cudf::mask_state::UNALLOCATED, stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(column->mutable_view().head<std::byte>(),
                                bytes.data(),
                                bytes.size(),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  // The host buffer dies with this frame.
  stream.sync();
  return column;
}

/// The ordering of partition @p p's slice of a batch ordered by @p input, whose leading key the
/// range partition routed: keys below `boundaries[0]` go to partition 0, and keys in
/// `[boundaries[p - 1], boundaries[p])` to partition p.
data::batch_properties_ptr range_slice_ordering(data::batch_properties const& input,
                                                std::vector<__int128_t> const& boundaries,
                                                std::size_t p)
{
  auto out      = std::make_shared<data::batch_properties>(input);
  auto const lo = p == 0 ? std::optional<__int128_t>{} : std::optional{boundaries[p - 1]};
  // Below a boundary at the least value there is no key, so that slice holds no rows.
  auto const none_below =
    p < boundaries.size() && boundaries[p] == std::numeric_limits<__int128_t>::min();
  auto const hi = p == boundaries.size() || none_below ? std::optional<__int128_t>{}
                                                       : std::optional{boundaries[p] - 1};
  // A slice outside the input's bounds holds no rows, and no bounds.
  auto const clip = [&](std::optional<data::value_bounds>& b) {
    if (!b) { return; }
    if (none_below) {
      b.reset();
      return;
    }
    if (lo) { b->min = std::max(b->min, *lo); }
    if (hi) { b->max = std::min(b->max, *hi); }
    if (b->min > b->max) { b.reset(); }
  };
  if (out->ordered() && static_cast<std::size_t>(out->keys.front()) < out->column_bounds.size()) {
    clip(out->column_bounds[static_cast<std::size_t>(out->keys.front())]);
  }
  clip(out->stream_bounds);
  return out;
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
  bool preserve_input_order,
  data::batch_properties_policy ordering_policy)
{
  // Sanity check.
  if (num_partitions < 2) {
    throw std::runtime_error("`num_partitions` in `hash_partition()` should be at least 2");
  }
  auto const input_ordering   = ordering_policy.enabled ? data::ordering_of(input) : nullptr;
  auto const input_properties = ordering_policy.enabled ? data::properties_of(input) : nullptr;
  auto const input_bounds     = input_properties ? data::unordered(*input_properties) : nullptr;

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
  // With batch ordering on, a batch sorted on any key prefix keeps its order, so its partitions
  // stay sorted; the claimed order needs no check.
  bool const proven_sorted = input_ordering != nullptr;
  if (preserve_input_order && proven_sorted) {
    if (ordering_policy.verify) {
      data::verify_properties(
        get_cudf_table_view(input), *input_ordering, "partition input", stream);
    }
    keep_input_order = true;
  } else if (preserve_input_order && effective_key_idx.size() == 1) {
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
  std::vector<std::shared_ptr<cucascade::data_batch>> output_batches;
  output_batches.reserve(num_partitions);
  std::vector<cudf::size_type> slice_indices;
  slice_indices.reserve(num_partitions * 2);
  for (int i = 0; i < num_partitions; ++i) {
    slice_indices.push_back(partition_result.second[i]);
    slice_indices.push_back(i == num_partitions - 1 ? input_table.num_rows()
                                                    : partition_result.second[i + 1]);
  }
  std::vector<std::vector<std::unique_ptr<cudf::column>>> output_columns(num_partitions);
  for (auto& columns : output_columns) {
    columns.reserve(orig_num_cols);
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
    // A stable partition keeps every row order, and a slice's keys stay within the batch's bounds.
    // Any partition's values stay within the input's column bounds.
    output_batches.push_back(
      make_data_batch(std::move(output_partition),
                      memory_space,
                      stream,
                      telemetry_info,
                      keep_input_order && proven_sorted ? input_ordering : input_bounds));
  }

  return output_batches;
}

std::vector<__int128_t> gpu_partition_impl::range_boundaries(data::value_bounds stream_bounds,
                                                             int num_partitions)
{
  // Boundary p is min + floor(width * p / n) over width = max - min + 1 keys, stepped in unsigned
  // arithmetic: a DECIMAL128 range overflows the signed width, and width * p overflows either. With
  // width = q * n + r, floor(width * p / n) = q * p + floor(r * p / n), and neither term overflows.
  std::vector<__int128_t> boundaries;
  auto const n    = static_cast<__uint128_t>(num_partitions);
  auto const umin = static_cast<__uint128_t>(stream_bounds.min);
  auto const span = static_cast<__uint128_t>(stream_bounds.max) - umin;
  auto const q    = span / n + (span % n + 1) / n;
  auto const r    = (span % n + 1) % n;
  for (int p = 1; p < num_partitions; ++p) {
    auto const up   = static_cast<__uint128_t>(p);
    auto const step = q * up + r * up / n;
    boundaries.push_back(static_cast<__int128_t>(umin + step));
  }
  return boundaries;
}

std::vector<std::shared_ptr<cucascade::data_batch>> gpu_partition_impl::range_partition(
  const cucascade::read_only_data_batch& input,
  int key_idx,
  const std::vector<__int128_t>& boundaries,
  ::cuda::stream_ref stream,
  cucascade::memory::memory_space& memory_space,
  const telemetry::batch_telemetry_info& telemetry_info,
  data::batch_properties_policy ordering_policy,
  bool nulls_first)
{
  auto const num_partitions = static_cast<int>(boundaries.size()) + 1;
  if (num_partitions < 2) {
    throw std::runtime_error("`range_partition()` needs at least one boundary");
  }
  auto const mr          = memory_space.get_default_allocator();
  auto const temp_mr     = cudf::get_current_device_resource_ref();
  auto const input_table = get_cudf_table_view(input);
  auto const key         = input_table.column(key_idx);

  // The boundaries are cast to the key's width. One below its least value routes as that value
  // does; no key reaches one above its greatest, whose partitions get no rows.
  if (auto const width = cudf::size_of(key.type()); width < sizeof(__int128_t)) {
    auto const greatest = (__int128_t{1} << (8 * width - 1)) - 1;
    auto const least    = -greatest - 1;
    std::vector<__int128_t> reachable;
    bool clamped = false;
    for (auto const b : boundaries) {
      if (b > greatest) { break; }
      clamped = clamped || b < least;
      reachable.push_back(std::max(b, least));
    }
    if (clamped || reachable.size() < boundaries.size()) {
      std::vector<std::shared_ptr<cucascade::data_batch>> parts;
      if (reachable.empty()) {
        parts.push_back(
          make_data_batch(std::make_unique<cudf::table>(input_table, stream, mr),
                          memory_space,
                          stream,
                          telemetry_info,
                          ordering_policy.enabled ? data::properties_of(input) : nullptr));
      } else {
        parts = range_partition(input,
                                key_idx,
                                reachable,
                                stream,
                                memory_space,
                                telemetry_info,
                                ordering_policy,
                                nulls_first);
      }
      while (parts.size() < boundaries.size() + 1) {
        parts.push_back(
          make_data_batch(cudf::empty_like(input_table), memory_space, stream, telemetry_info));
      }
      return parts;
    }
  }
  auto const bounds_col       = integer_column(key.type(), boundaries, stream, temp_mr);
  auto const ordering         = ordering_policy.enabled ? data::ordering_of(input) : nullptr;
  bool const sorted           = ordering && ordering->keys.front() == key_idx;
  auto const input_properties = ordering_policy.enabled ? data::properties_of(input) : nullptr;
  auto const input_bounds     = input_properties ? data::unordered(*input_properties) : nullptr;
  if (sorted && ordering_policy.verify) {
    data::verify_properties(input_table, *ordering, "range partition input", stream);
  }

  // A batch sorted on the key is already in partition order: each partition starts at its lower
  // boundary. Any other batch is stably sorted by partition, the count of boundaries at or below
  // each key, which keeps the input order within a partition.
  std::unique_ptr<cudf::table> reordered;
  cudf::table_view ordered = input_table;
  std::unique_ptr<cudf::column> device_offsets;
  if (sorted) {
    device_offsets = cudf::lower_bound(cudf::table_view({key}),
                                       cudf::table_view({bounds_col->view()}),
                                       {cudf::order::ASCENDING},
                                       {cudf::null_order::AFTER},
                                       stream,
                                       temp_mr);
  } else {
    auto const ids =
      cudf::upper_bound(cudf::table_view({bounds_col->view()}),
                        cudf::table_view({key}),
                        {cudf::order::ASCENDING},
                        {nulls_first ? cudf::null_order::BEFORE : cudf::null_order::AFTER},
                        stream,
                        temp_mr);
    auto const row_order = cudf::stable_sorted_order(
      cudf::table_view({ids->view()}), {cudf::order::ASCENDING}, {}, stream, temp_mr);
    reordered = cudf::gather(
      input_table, row_order->view(), cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);
    ordered               = reordered->view();
    auto const sorted_ids = cudf::gather(cudf::table_view({ids->view()}),
                                         row_order->view(),
                                         cudf::out_of_bounds_policy::DONT_CHECK,
                                         stream,
                                         temp_mr);
    cudf::numeric_scalar<cudf::size_type> const first_partition(1, true, stream, temp_mr);
    auto const needles = cudf::sequence(num_partitions - 1, first_partition, stream, temp_mr);
    device_offsets     = cudf::lower_bound(sorted_ids->view(),
                                       cudf::table_view({needles->view()}),
                                           {cudf::order::ASCENDING},
                                           {cudf::null_order::AFTER},
                                       stream,
                                       temp_mr);
  }
  std::vector<cudf::size_type> starts(boundaries.size());
  CUDF_CUDA_TRY(cudaMemcpyAsync(starts.data(),
                                device_offsets->view().data<cudf::size_type>(),
                                starts.size() * sizeof(cudf::size_type),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  stream.sync();

  std::vector<cudf::size_type> slice_indices{0};
  for (auto const start : starts) {
    slice_indices.push_back(start);
    slice_indices.push_back(start);
  }
  slice_indices.push_back(ordered.num_rows());
  auto const slices = cudf::slice(ordered, slice_indices, stream);
  std::vector<std::shared_ptr<cucascade::data_batch>> output_batches;
  output_batches.reserve(num_partitions);
  for (int p = 0; p < num_partitions; ++p) {
    auto table = std::make_unique<cudf::table>(slices[p], stream, mr);
    table      = decode_costly_carriers(
      std::move(table), num_partitions, input.get_data()->get_size_in_bytes(), stream, mr);
    // A sorted batch's slice keeps its order; any other slice keeps only its column bounds.
    output_batches.push_back(make_data_batch(
      std::move(table),
      memory_space,
      stream,
      telemetry_info,
      sorted ? range_slice_ordering(*ordering, boundaries, static_cast<std::size_t>(p))
             : input_bounds));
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
