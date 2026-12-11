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

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda_runtime_api.h>
#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>
#include <thrust/transform_scan.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>

namespace sirius::op::join {

namespace {

//! One side's gather map, the bit count of each row of its table, and the bit count of the
//! NULL row an index outside the table gathers.
struct side_bits {
  cudf::size_type const* map      = nullptr;
  cudf::size_type const* row_bits = nullptr;
  cudf::size_type num_rows        = 0;
  int64_t null_row_bits           = 0;

  __device__ int64_t operator()(cudf::size_type i) const
  {
    if (map == nullptr) { return 0; }
    auto const row = map[i];
    return row >= 0 && row < num_rows ? static_cast<int64_t>(row_bits[row]) : null_row_bits;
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

//! Total bits of @p table's rows.
int64_t total_bits(cudf::table_view const& table,
                   ::cuda::stream_ref stream,
                   rmm::device_async_resource_ref mr)
{
  if (table.num_columns() == 0 || table.num_rows() == 0) { return 0; }
  auto const row_bits = cudf::row_bit_count(table, stream, cudf::memory_resources{mr, mr});
  auto const bits     = row_bits->view().begin<cudf::size_type>();
  return thrust::transform_reduce(rmm::exec_policy(stream, mr),
                                  bits,
                                  bits + row_bits->size(),
                                  widen{},
                                  int64_t{0},
                                  thrust::plus<int64_t>{});
}

//! A side's per-row bit counts and the bytes each slice copies from it whatever its rows.
struct side_cost {
  std::unique_ptr<cudf::column> row_bits;
  int64_t null_row_bits = 0;
  int64_t slice_bytes   = 0;
};

//! Sizes @p table's rows, counting a DICTIONARY32 column by its codes and its keys once per slice.
side_cost cost_of(cudf::table_view const& table,
                  cudf::column_view const* map,
                  ::cuda::stream_ref stream,
                  rmm::device_async_resource_ref mr)
{
  side_cost cost;
  if (map == nullptr || table.num_columns() == 0) { return cost; }
  std::vector<cudf::column_view> per_row;
  per_row.reserve(table.num_columns());
  for (auto const& column : table) {
    if (column.type().id() != cudf::type_id::DICTIONARY32) {
      per_row.push_back(column);
      continue;
    }
    cudf::dictionary_column_view const dictionary(column);
    per_row.push_back(dictionary.get_indices_annotated());
    cost.slice_bytes += (total_bits(cudf::table_view({dictionary.keys()}), stream, mr) + 7) / 8;
  }
  cost.row_bits =
    cudf::row_bit_count(cudf::table_view(per_row), stream, cudf::memory_resources{mr, mr});
  // An unmatched outer-join row still takes fixed-width slots, offsets and validity on this side.
  auto const outside =
    cudf::make_column_from_scalar(cudf::numeric_scalar<cudf::size_type>(
                                    table.num_rows(), true, stream, cudf::memory_resources{mr, mr}),
                                  1,
                                  stream,
                                  cudf::memory_resources{mr, mr});
  auto const null_row = cudf::gather(cudf::table_view(per_row),
                                     outside->view(),
                                     cudf::out_of_bounds_policy::NULLIFY,
                                     stream,
                                     cudf::memory_resources{mr, mr});
  cost.null_row_bits  = total_bits(null_row->view(), stream, mr);
  return cost;
}

side_bits side_of(cudf::column_view const* map, side_cost const& cost)
{
  if (!cost.row_bits) { return {}; }
  return {map->data<cudf::size_type>(),
          cost.row_bits->view().data<cudf::size_type>(),
          cost.row_bits->size(),
          cost.null_row_bits};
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
                                                ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr)
{
  auto const* const any_map = left_map ? left_map : right_map;
  auto const num_rows       = any_map ? any_map->size() : cudf::size_type{0};
  if (num_rows == 0) { return {}; }

  auto const left_cost  = cost_of(left, left_map, stream, mr);
  auto const right_cost = cost_of(right, right_map, stream, mr);
  auto const target     = static_cast<int64_t>(std::min<std::size_t>(
    std::max<std::size_t>(max_bytes, 1), std::numeric_limits<int64_t>::max()));
  auto const policy     = rmm::exec_policy(stream, mr);

  rmm::device_uvector<int64_t> running_bytes(num_rows, stream, mr);
  thrust::transform_inclusive_scan(
    policy,
    thrust::counting_iterator<cudf::size_type>(0),
    thrust::counting_iterator<cudf::size_type>(num_rows),
    running_bytes.begin(),
    output_row_bytes{side_of(left_map, left_cost), side_of(right_map, right_cost)},
    thrust::plus<int64_t>{});
  auto const total = running_bytes.back_element(stream);
  // Every slice copies the dictionary keys. When the keys and an average row fit in the target,
  // the rows get what the keys leave; otherwise half the target.
  auto const key_bytes   = left_cost.slice_bytes + right_cost.slice_bytes;
  auto const average_row = (total + num_rows - 1) / num_rows;
  auto const per_slice   = key_bytes + average_row <= target
                             ? std::max<int64_t>(target - key_bytes, 1)
                             : std::max<int64_t>(target / 2, 1);
  if (total <= per_slice) { return {num_rows}; }

  // Two consecutive slices hold more than per_slice bytes, so there are fewer than
  // 2 * total / per_slice + 2 of them, and never more than there are rows.
  auto const capacity =
    static_cast<cudf::size_type>(std::min<int64_t>(num_rows, 2 * (total / per_slice) + 2));
  rmm::device_uvector<cudf::size_type> ends(capacity, stream, mr);
  rmm::device_scalar<cudf::size_type> num_ends(stream, mr);
  greedy_slice_ends<<<1, 1, 0, stream.get()>>>(
    running_bytes.data(), num_rows, per_slice, capacity, ends.data(), num_ends.data());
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
               "Output slices must cover every output row");
  return host_ends;
}

}  // namespace sirius::op::join
