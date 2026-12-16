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
#include "op/join/probe_ranges.hpp"

#include <cudf/column/column.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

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
#include <limits>

namespace sirius::op::join {

namespace {

struct widen_count {
  __device__ int64_t operator()(cudf::size_type count) const { return static_cast<int64_t>(count); }
};

}  // namespace

std::vector<cudf::size_type> plan_probe_ranges(
  cudf::device_span<cudf::size_type const> match_counts,
  std::size_t pairs_per_range,
  ::cuda::stream_ref stream)
{
  auto const num_rows = static_cast<cudf::size_type>(match_counts.size());
  if (num_rows == 0) { return {}; }
  // A range's join indices are one cuDF column, so no range targets more rows than one holds. A
  // range larger than its target is a single row, which holds fewer pairs than that.
  auto const per_range = static_cast<int64_t>(std::clamp<std::size_t>(
    pairs_per_range, 1, static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max())));
  auto const policy    = rmm::exec_policy(stream, cudf::get_current_device_resource_ref());
  auto const counts    = thrust::make_transform_iterator(match_counts.begin(), widen_count{});
  rmm::device_uvector<int64_t> running_totals(num_rows, stream);
  thrust::inclusive_scan(policy, counts, counts + num_rows, running_totals.begin());
  return cut_running_totals(running_totals, per_range, stream);
}

bool rows_have_equal_size(cudf::table_view const& table)
{
  return std::all_of(table.begin(), table.end(), [](cudf::column_view const& column) {
    return cudf::is_fixed_width(column.type());
  });
}

std::size_t average_row_bytes(cudf::table_view const& table, ::cuda::stream_ref stream)
{
  if (table.num_columns() == 0 || table.num_rows() == 0) { return 0; }
  if (rows_have_equal_size(table)) {
    // What cudf::row_bit_count gives every row: the values, and a validity bit per nullable column.
    std::size_t bits = 0;
    for (auto const& column : table) {
      bits += 8 * cudf::size_of(column.type()) + (column.nullable() ? 1 : 0);
    }
    return (bits + 7) / 8;
  }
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
