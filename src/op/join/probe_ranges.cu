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

#include "op/join/probe_ranges.hpp"

#include <cudf/column/column.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda_runtime_api.h>
#include <thrust/binary_search.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>

#include <algorithm>
#include <cstdint>

namespace sirius::op::join {

namespace {

struct widen_count {
  __device__ int64_t operator()(cudf::size_type count) const { return static_cast<int64_t>(count); }
};

struct range_target {
  int64_t pairs_per_range;
  __device__ int64_t operator()(int64_t k) const { return k * pairs_per_range; }
};

}  // namespace

std::vector<cudf::size_type> plan_probe_ranges(
  cudf::device_span<cudf::size_type const> match_counts,
  std::size_t pairs_per_range,
  ::cuda::stream_ref stream)
{
  auto const num_rows = static_cast<cudf::size_type>(match_counts.size());
  if (num_rows == 0) { return {}; }
  auto const per_range = static_cast<int64_t>(std::max<std::size_t>(pairs_per_range, 1));
  auto const policy    = rmm::exec_policy(stream, cudf::get_current_device_resource_ref());
  auto const counts    = thrust::make_transform_iterator(match_counts.begin(), widen_count{});

  auto const total = thrust::reduce(policy, counts, counts + num_rows, int64_t{0});
  if (total <= per_range) { return {num_rows}; }

  // Range k ends after the last row whose running pair total is at most k * per_range.
  rmm::device_uvector<int64_t> running_totals(num_rows, stream);
  thrust::inclusive_scan(policy, counts, counts + num_rows, running_totals.begin());
  auto const num_targets = static_cast<std::size_t>((total - 1) / per_range);
  rmm::device_uvector<cudf::size_type> ends(num_targets, stream);
  auto const targets =
    thrust::make_transform_iterator(thrust::counting_iterator<int64_t>(1), range_target{per_range});
  thrust::upper_bound(policy,
                      running_totals.begin(),
                      running_totals.end(),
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

  // A row with more than per_range pairs spans several targets; drop the empty ranges it leaves.
  std::vector<cudf::size_type> result;
  result.reserve(num_targets + 1);
  for (auto const end : host_ends) {
    if (end > (result.empty() ? 0 : result.back()) && end < num_rows) { result.push_back(end); }
  }
  result.push_back(num_rows);
  return result;
}

std::size_t average_row_bytes(cudf::table_view const& table, ::cuda::stream_ref stream)
{
  if (table.num_columns() == 0 || table.num_rows() == 0) { return 0; }
  // row_bit_count rejects a DICTIONARY32 carrier, so count its codes.
  std::vector<cudf::column_view> columns(table.begin(), table.end());
  for (auto& column : columns) {
    if (column.type().id() == cudf::type_id::DICTIONARY32) {
      column = cudf::dictionary_column_view(column).get_indices_annotated();
    }
  }
  auto const row_bits =
    cudf::row_bit_count(cudf::table_view(columns), stream, cudf::get_current_device_resource_ref());
  auto const policy = rmm::exec_policy(stream, cudf::get_current_device_resource_ref());
  auto const bits   = row_bits->view().begin<cudf::size_type>();
  auto const total_bits =
    thrust::reduce(policy,
                   thrust::make_transform_iterator(bits, widen_count{}),
                   thrust::make_transform_iterator(bits + table.num_rows(), widen_count{}),
                   int64_t{0});
  auto const total_bytes = static_cast<std::size_t>((total_bits + 7) / 8);
  auto const rows        = static_cast<std::size_t>(table.num_rows());
  return (total_bytes + rows - 1) / rows;
}

}  // namespace sirius::op::join
