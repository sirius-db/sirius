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

#include "op/join/output_slices.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda_runtime_api.h>
#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/transform_reduce.h>
#include <thrust/transform_scan.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>

namespace sirius::op::join {

namespace {

//! One side's gather map, the bit count of each row of its table (equal_row_bits for every row
//! when row_bits is null) plus added_row_bits, and the bit count of the NULL row an index outside
//! the table gathers.
struct side_bits {
  cudf::size_type const* map      = nullptr;
  cudf::size_type const* row_bits = nullptr;
  int64_t equal_row_bits          = 0;
  int64_t added_row_bits          = 0;
  cudf::size_type num_rows        = 0;
  int64_t null_row_bits           = 0;

  __device__ int64_t operator()(cudf::size_type i) const
  {
    if (map == nullptr) { return 0; }
    auto const row = map[i];
    if (row < 0 || row >= num_rows) { return null_row_bits; }
    return added_row_bits +
           (row_bits == nullptr ? equal_row_bits : static_cast<int64_t>(row_bits[row]));
  }
};

struct output_row_bytes {
  side_bits left;
  side_bits right;

  __device__ int64_t operator()(cudf::size_type i) const { return (left(i) + right(i) + 7) / 8; }
};

struct widen {
  __device__ int64_t operator()(cudf::size_type bits) const { return static_cast<int64_t>(bits); }
};

//! Adds output row i's bytes to the total of the probe row it gathers.
struct add_to_probe_row {
  output_row_bytes bytes;
  cudf::size_type const* probe_rows = nullptr;
  int64_t* totals                   = nullptr;

  __device__ void operator()(cudf::size_type i) const
  {
    atomicAdd(reinterpret_cast<unsigned long long*>(totals + probe_rows[i]),
              static_cast<unsigned long long>(bytes(i)));
  }
};

//! Total bits of @p table's rows.
int64_t total_bits(cudf::table_view const& table, ::cuda::stream_ref stream)
{
  if (table.num_columns() == 0 || table.num_rows() == 0) { return 0; }
  auto const row_bits = cudf::row_bit_count(table, stream, cudf::get_current_device_resource_ref());
  auto const bits     = row_bits->view().begin<cudf::size_type>();
  return thrust::transform_reduce(rmm::exec_policy(stream, cudf::get_current_device_resource_ref()),
                                  bits,
                                  bits + row_bits->size(),
                                  widen{},
                                  int64_t{0},
                                  thrust::plus<int64_t>{});
}

//! A side's per-row bit counts and the bytes each slice copies from it whatever its rows.
struct side_cost {
  //! Null when every row has the same size, equal_row_bits.
  std::unique_ptr<cudf::column> row_bits;
  int64_t equal_row_bits = 0;
  //! Bits every gathered row adds to its table row: a validity bit per column the gather makes
  //! nullable.
  int64_t added_row_bits   = 0;
  cudf::size_type num_rows = 0;
  int64_t null_row_bits    = 0;
  int64_t slice_bytes      = 0;
  //! Whether the side is gathered at all: it has a map and columns.
  bool gathered = false;
};

//! Sizes @p table's rows, counting a DICTIONARY32 column by its codes and its keys once per slice.
//! With @p gains_validity, the gather gives every column a validity mask.
side_cost cost_of(cudf::table_view const& table,
                  cudf::column_view const* map,
                  ::cuda::stream_ref stream,
                  bool gains_validity = false)
{
  side_cost cost;
  if (map == nullptr || table.num_columns() == 0) { return cost; }
  cost.gathered = true;
  cost.num_rows = table.num_rows();
  if (gains_validity) {
    cost.added_row_bits = std::count_if(
      table.begin(), table.end(), [](cudf::column_view const& c) { return !c.nullable(); });
  }
  if (std::all_of(table.begin(), table.end(), [](cudf::column_view const& column) {
        return cudf::is_fixed_width(column.type());
      })) {
    // What cudf::row_bit_count gives each row: the values, and a validity bit per nullable column.
    // The NULL row an index outside the table gathers is nullable in every column.
    for (auto const& column : table) {
      auto const value_bits = 8 * static_cast<int64_t>(cudf::size_of(column.type()));
      cost.equal_row_bits += value_bits + (column.nullable() ? 1 : 0);
      cost.null_row_bits += value_bits + 1;
    }
    return cost;
  }
  std::vector<cudf::column_view> per_row;
  per_row.reserve(table.num_columns());
  for (auto const& column : table) {
    if (column.type().id() != cudf::type_id::DICTIONARY32) {
      per_row.push_back(column);
      continue;
    }
    cudf::dictionary_column_view const dictionary(column);
    per_row.push_back(dictionary.get_indices_annotated());
    cost.slice_bytes += (total_bits(cudf::table_view({dictionary.keys()}), stream) + 7) / 8;
  }
  auto const mr = cudf::get_current_device_resource_ref();
  cost.row_bits = cudf::row_bit_count(cudf::table_view(per_row), stream, mr);
  // An unmatched outer-join row still takes fixed-width slots, offsets and validity on this side.
  auto const outside = cudf::make_column_from_scalar(
    cudf::numeric_scalar<cudf::size_type>(table.num_rows(), true, stream), 1, stream, mr);
  auto const null_row = cudf::gather(
    cudf::table_view(per_row), outside->view(), cudf::out_of_bounds_policy::NULLIFY, stream, mr);
  cost.null_row_bits = total_bits(null_row->view(), stream);
  return cost;
}

side_bits side_of(cudf::column_view const* map, side_cost const& cost)
{
  if (!cost.gathered) { return {}; }
  return {map->data<cudf::size_type>(),
          cost.row_bits ? cost.row_bits->view().data<cudf::size_type>() : nullptr,
          cost.equal_row_bits,
          cost.added_row_bits,
          cost.num_rows,
          cost.null_row_bits};
}

//! The fewest bits a row of this side adds to an output row, for a side whose table rows are all
//! of one size: a table row's bits or the NULL row's, whichever is fewer.
int64_t smallest_row_bits(side_cost const& cost)
{
  return cost.gathered ? std::min(cost.equal_row_bits + cost.added_row_bits, cost.null_row_bits)
                       : 0;
}

//! The slice ends of @p num_rows rows cut every @p rows_per_slice rows.
std::vector<cudf::size_type> equal_row_slice_ends(cudf::size_type num_rows, int64_t rows_per_slice)
{
  std::vector<cudf::size_type> ends;
  ends.reserve(static_cast<std::size_t>((num_rows + rows_per_slice - 1) / rows_per_slice));
  for (auto end = rows_per_slice; end < num_rows; end += rows_per_slice) {
    ends.push_back(static_cast<cudf::size_type>(end));
  }
  ends.push_back(num_rows);
  return ends;
}

//! Walks the running byte totals from cut to cut: a slice takes rows while they fit in
//! @p per_slice bytes past the previous cut, and at least one row.
__global__ void greedy_slice_ends(int64_t const* running,
                                  cudf::size_type num_rows,
                                  int64_t per_slice,
                                  cudf::size_type capacity,
                                  cudf::size_type* ends,
                                  cudf::size_type* num_ends)
{
  cudf::size_type count = 0;
  cudf::size_type start = 0;
  while (start < num_rows && count < capacity) {
    auto const target   = (start == 0 ? 0 : running[start - 1]) + per_slice;
    cudf::size_type end = start + 1;
    if (running[start] <= target) {
      // Gallop to bracket the first row past target, then search inside the bracket.
      int64_t fits = start;
      int64_t step = 1;
      while (step < num_rows - fits && running[fits + step] <= target) {
        fits += step;
        step *= 2;
      }
      auto const bound = step < num_rows - fits ? fits + step : int64_t{num_rows};
      end              = static_cast<cudf::size_type>(
        thrust::upper_bound(thrust::seq, running + fits + 1, running + bound, target) - running);
    }
    ends[count++] = end;
    start         = end;
  }
  *num_ends = count;
}

}  // namespace

std::vector<cudf::size_type> plan_output_slices(cudf::table_view const& left,
                                                cudf::column_view const* left_map,
                                                cudf::table_view const& right,
                                                cudf::column_view const* right_map,
                                                std::size_t max_bytes,
                                                ::cuda::stream_ref stream)
{
  auto const* const any_map = left_map ? left_map : right_map;
  auto const num_rows       = any_map ? any_map->size() : cudf::size_type{0};
  if (num_rows == 0) { return {}; }

  auto const left_cost  = cost_of(left, left_map, stream);
  auto const right_cost = cost_of(right, right_map, stream);
  auto const target     = static_cast<int64_t>(std::min<std::size_t>(
    std::max<std::size_t>(max_bytes, 1), std::numeric_limits<int64_t>::max()));
  auto const policy     = rmm::exec_policy(stream, cudf::get_current_device_resource_ref());

  output_row_bytes const bytes{side_of(left_map, left_cost), side_of(right_map, right_cost)};
  thrust::counting_iterator<cudf::size_type> const rows(0);
  // The sum takes no memory per row; the running totals below take eight bytes per output row,
  // which only an output that is cut into rows of different sizes needs.
  auto const total = thrust::transform_reduce(
    policy, rows, rows + num_rows, bytes, int64_t{0}, thrust::plus<int64_t>{});
  // Every slice copies the dictionary keys. When the keys and an average row fit in the target,
  // the rows get what the keys leave; otherwise half the target.
  auto const key_bytes   = left_cost.slice_bytes + right_cost.slice_bytes;
  auto const average_row = (total + num_rows - 1) / num_rows;
  auto const per_slice   = key_bytes + average_row <= target
                             ? std::max<int64_t>(target - key_bytes, 1)
                             : std::max<int64_t>(target / 2, 1);
  if (total <= per_slice) { return {num_rows}; }

  if (!left_cost.row_bits && !right_cost.row_bits) {
    // No row is smaller than this, so a total of this many bytes per row means every row has
    // this size, and each slice takes the same number of rows.
    auto const smallest = (smallest_row_bits(left_cost) + smallest_row_bits(right_cost) + 7) / 8;
    if (total == smallest * num_rows) {
      return equal_row_slice_ends(num_rows, std::max<int64_t>(per_slice / smallest, 1));
    }
  }

  rmm::device_uvector<int64_t> running_bytes(num_rows, stream);
  thrust::transform_inclusive_scan(
    policy, rows, rows + num_rows, running_bytes.begin(), bytes, thrust::plus<int64_t>{});
  return cut_running_totals(running_bytes, per_slice, stream);
}

std::vector<cudf::size_type> cut_running_totals(cudf::device_span<int64_t const> running,
                                                int64_t per_cut,
                                                ::cuda::stream_ref stream)
{
  auto const num_rows = static_cast<cudf::size_type>(running.size());
  if (num_rows == 0) { return {}; }
  per_cut       = std::max<int64_t>(per_cut, 1);
  int64_t total = 0;
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    &total, running.data() + num_rows - 1, sizeof(int64_t), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  if (total <= per_cut) { return {num_rows}; }

  // Two consecutive pieces hold more than per_cut, so there are fewer than
  // 2 * total / per_cut + 2 of them, and never more than there are rows.
  auto const capacity =
    static_cast<cudf::size_type>(std::min<int64_t>(num_rows, 2 * (total / per_cut) + 2));
  rmm::device_uvector<cudf::size_type> ends(capacity, stream);
  rmm::device_scalar<cudf::size_type> num_ends(stream);
  greedy_slice_ends<<<1, 1, 0, stream.get()>>>(
    running.data(), num_rows, per_cut, capacity, ends.data(), num_ends.data());
  CUDF_CUDA_TRY(cudaGetLastError());

  auto const count = num_ends.value(stream);
  std::vector<cudf::size_type> host_ends(count);
  CUDF_CUDA_TRY(cudaMemcpyAsync(host_ends.data(),
                                ends.data(),
                                count * sizeof(cudf::size_type),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  stream.sync();
  CUDF_EXPECTS(!host_ends.empty() && host_ends.back() == num_rows,
               "Cuts of running totals must cover every row");
  return host_ends;
}

cudf::size_type fit_probe_rows(cudf::table_view const& probe,
                               cudf::column_view const& probe_map,
                               cudf::table_view const& other,
                               cudf::column_view const& other_map,
                               cudf::size_type num_probe_rows,
                               std::size_t max_bytes,
                               std::size_t slice_bytes,
                               bool other_gains_validity,
                               ::cuda::stream_ref stream)
{
  auto const num_pairs = probe_map.size();
  if (num_pairs == 0 || num_probe_rows <= 1) { return num_probe_rows; }
  auto const probe_cost = cost_of(probe, &probe_map, stream);
  auto const other_cost = cost_of(other, &other_map, stream, other_gains_validity);
  output_row_bytes const bytes{side_of(&probe_map, probe_cost), side_of(&other_map, other_cost)};
  auto const target = static_cast<int64_t>(std::min<std::size_t>(
    std::max<std::size_t>(max_bytes, 1), std::numeric_limits<int64_t>::max()));
  auto const policy = rmm::exec_policy(stream, cudf::get_current_device_resource_ref());

  auto const pairs = thrust::counting_iterator<cudf::size_type>(0);
  auto const total = thrust::transform_reduce(
    policy, pairs, pairs + num_pairs, bytes, int64_t{0}, thrust::plus<int64_t>{});

  // Every output slice copies the dictionary keys, so the rows get what the copies leave.
  int64_t row_target   = target;
  auto const key_bytes = probe_cost.slice_bytes + other_cost.slice_bytes;
  if (key_bytes > 0) {
    if (key_bytes >= target) { return 1; }
    // An unsliced output copies them once. A sliced one is cut as plan_output_slices cuts it,
    // whose slices hold at most half the target, and less when the keys leave less. Each slice
    // but the last holds more than that less the largest row, so r row bytes take at most
    // r / room + 1 slices, and r + (r / room + 1) * key_bytes must fit in the target.
    double rows_share = 1.0;
    if (slice_bytes > 0) {
      auto const slice_target = static_cast<int64_t>(
        std::min<std::size_t>(slice_bytes, std::numeric_limits<int64_t>::max()));
      // Keys that fill the slice target leave the rows half of it.
      auto const per_slice   = key_bytes < slice_target
                                 ? std::min(slice_target - key_bytes, slice_target / 2)
                                 : slice_target / 2;
      auto const largest_row = thrust::transform_reduce(
        policy, pairs, pairs + num_pairs, bytes, int64_t{0}, thrust::maximum<int64_t>{});
      auto const room = static_cast<double>(std::max<int64_t>(per_slice - largest_row, 1));
      rows_share      = room / (room + static_cast<double>(key_bytes));
    }
    row_target = std::max<int64_t>(
      static_cast<int64_t>(static_cast<double>(target - key_bytes) * rows_share), 1);
  }
  if (total <= row_target) { return num_probe_rows; }

  rmm::device_uvector<int64_t> running(num_probe_rows, stream);
  CUDF_CUDA_TRY(cudaMemsetAsync(running.data(), 0, running.size() * sizeof(int64_t), stream.get()));
  thrust::for_each(policy,
                   pairs,
                   pairs + num_pairs,
                   add_to_probe_row{bytes, probe_map.data<cudf::size_type>(), running.data()});
  thrust::inclusive_scan(policy, running.begin(), running.end(), running.begin());
  auto const fits = static_cast<cudf::size_type>(
    thrust::upper_bound(policy, running.begin(), running.end(), row_target) - running.begin());
  return std::max<cudf::size_type>(fits, 1);
}

}  // namespace sirius::op::join
