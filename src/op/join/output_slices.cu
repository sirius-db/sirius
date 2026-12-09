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
#include <cudf/transform.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda_runtime_api.h>
#include <thrust/binary_search.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/transform_scan.h>

#include <algorithm>
#include <cstdint>
#include <memory>

namespace sirius::op::join {

namespace {

//! One side's gather map and the bit count of each row of its table.
struct side_bits {
  cudf::size_type const* map      = nullptr;
  cudf::size_type const* row_bits = nullptr;
  cudf::size_type num_rows        = 0;

  __device__ int64_t operator()(cudf::size_type i) const
  {
    if (map == nullptr) { return 0; }
    auto const row = map[i];
    return row >= 0 && row < num_rows ? static_cast<int64_t>(row_bits[row]) : 0;
  }
};

struct output_row_bytes {
  side_bits left;
  side_bits right;

  __device__ int64_t operator()(cudf::size_type i) const { return (left(i) + right(i) + 7) / 8; }
};

struct slice_target {
  int64_t max_bytes;
  __device__ int64_t operator()(int64_t k) const { return k * max_bytes; }
};

//! The bit counts of @p table's rows, or null when its side gathers nothing.
std::unique_ptr<cudf::column> row_bits_of(cudf::table_view const& table,
                                          cudf::column_view const* map,
                                          ::cuda::stream_ref stream)
{
  if (map == nullptr || table.num_columns() == 0 || table.num_rows() == 0) { return nullptr; }
  return cudf::row_bit_count(table, stream, cudf::get_current_device_resource_ref());
}

side_bits side_of(cudf::column_view const* map, std::unique_ptr<cudf::column> const& row_bits)
{
  if (!row_bits) { return {}; }
  return {map->data<cudf::size_type>(), row_bits->view().data<cudf::size_type>(), row_bits->size()};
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

  auto const left_bits  = row_bits_of(left, left_map, stream);
  auto const right_bits = row_bits_of(right, right_map, stream);
  auto const per_slice  = static_cast<int64_t>(std::max<std::size_t>(max_bytes, 1));
  auto const policy     = rmm::exec_policy(stream, cudf::get_current_device_resource_ref());

  rmm::device_uvector<int64_t> running_bytes(num_rows, stream);
  thrust::transform_inclusive_scan(
    policy,
    thrust::counting_iterator<cudf::size_type>(0),
    thrust::counting_iterator<cudf::size_type>(num_rows),
    running_bytes.begin(),
    output_row_bytes{side_of(left_map, left_bits), side_of(right_map, right_bits)},
    thrust::plus<int64_t>{});
  auto const total = running_bytes.back_element(stream);
  if (total <= per_slice) { return {num_rows}; }

  // Slice k ends after the last row whose running byte total is at most k * per_slice.
  auto const num_targets = static_cast<std::size_t>((total - 1) / per_slice);
  rmm::device_uvector<cudf::size_type> ends(num_targets, stream);
  auto const targets =
    thrust::make_transform_iterator(thrust::counting_iterator<int64_t>(1), slice_target{per_slice});
  thrust::upper_bound(policy,
                      running_bytes.begin(),
                      running_bytes.end(),
                      targets,
                      targets + num_targets,
                      ends.begin());

  std::vector<cudf::size_type> host_ends(num_targets);
  CUDF_CUDA_TRY(cudaMemcpyAsync(host_ends.data(),
                                ends.data(),
                                num_targets * sizeof(cudf::size_type),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  stream.sync();

  // A row above per_slice ends no target of its own, and the targets it spans repeat its start;
  // it then shares a slice only with the rows after it, so give it its own slice.
  std::vector<cudf::size_type> result;
  result.reserve(num_targets + 1);
  for (auto const end : host_ends) {
    auto const previous = result.empty() ? 0 : result.back();
    if (end == previous && end < num_rows) {
      result.push_back(end + 1);
    } else if (end > previous && end < num_rows) {
      result.push_back(end);
    }
  }
  if (result.empty() || result.back() != num_rows) { result.push_back(num_rows); }
  return result;
}

}  // namespace sirius::op::join
