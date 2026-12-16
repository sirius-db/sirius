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
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda_runtime_api.h>
#include <thrust/binary_search.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/transform_reduce.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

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
  if (thrust::reduce(policy, counts, counts + num_rows, int64_t{0}) <= per_range) {
    return {num_rows};
  }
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

namespace {

//! The total cudf::row_bit_count of @p table's rows, counted on the host from its column sizes;
//! nullopt when a column is neither fixed width, STRING nor DICTIONARY32.
std::optional<int64_t> host_total_bits(cudf::table_view const& table, ::cuda::stream_ref stream)
{
  // What cudf::row_bit_count gives each row: its values (a STRING row its characters and a 32-bit
  // offset; a DICTIONARY32 row its code), and a validity bit per nullable column.
  int64_t const rows = table.num_rows();
  int64_t bits       = 0;
  for (auto const& column : table) {
    auto const validity_bits = column.nullable() ? rows : 0;
    if (cudf::is_fixed_width(column.type())) {
      bits += rows * 8 * static_cast<int64_t>(cudf::size_of(column.type())) + validity_bits;
    } else if (column.type().id() == cudf::type_id::DICTIONARY32) {
      auto const codes = cudf::dictionary_column_view(column).indices().type();
      bits += rows * 8 * static_cast<int64_t>(cudf::size_of(codes)) + validity_bits;
    } else if (column.type().id() == cudf::type_id::STRING) {
      if (rows == 0) { continue; }
      auto const offsets = cudf::strings_column_view(column).offsets();
      auto const width   = cudf::size_of(offsets.type());
      int64_t first = 0, last = 0;
      auto const* data = static_cast<char const*>(offsets.head()) + offsets.offset() * width;
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        &first, data + column.offset() * width, width, cudaMemcpyDeviceToHost, stream.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(&last,
                                    data + (column.offset() + rows) * width,
                                    width,
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
      if (width == sizeof(int32_t)) {
        first = static_cast<int32_t>(first);
        last  = static_cast<int32_t>(last);
      }
      bits += rows * 32 + 8 * (last - first) + validity_bits;
    } else {
      return std::nullopt;
    }
  }
  return bits;
}

template <typename Offset>
struct string_length {
  Offset const* offsets;
  __device__ int64_t operator()(cudf::size_type row) const
  {
    return static_cast<int64_t>(offsets[row + 1] - offsets[row]);
  }
};

//! The bytes of the longest string in a STRING @p column.
int64_t longest_string(cudf::column_view const& column, ::cuda::stream_ref stream)
{
  if (column.size() == 0) { return 0; }
  auto const offsets = cudf::strings_column_view(column).offsets();
  auto const policy  = rmm::exec_policy(stream, cudf::get_current_device_resource_ref());
  auto const rows    = thrust::counting_iterator<cudf::size_type>(0);
  auto const longest = [&](auto const* data) {
    using offset_type = std::remove_cv_t<std::remove_pointer_t<decltype(data)>>;
    return thrust::transform_reduce(policy,
                                    rows,
                                    rows + column.size(),
                                    string_length<offset_type>{data + column.offset()},
                                    int64_t{0},
                                    thrust::maximum<int64_t>{});
  };
  return offsets.type().id() == cudf::type_id::INT64 ? longest(offsets.data<int64_t>())
                                                     : longest(offsets.data<int32_t>());
}

}  // namespace

std::optional<std::size_t> max_row_bytes(cudf::table_view const& table, ::cuda::stream_ref stream)
{
  if (table.num_columns() == 0 || table.num_rows() == 0) { return 0; }
  int64_t bits = 0;
  for (auto const& column : table) {
    bits += column.nullable() ? 1 : 0;
    if (cudf::is_fixed_width(column.type())) {
      bits += 8 * static_cast<int64_t>(cudf::size_of(column.type()));
    } else if (column.type().id() == cudf::type_id::STRING) {
      bits += 32 + 8 * longest_string(column, stream);
    } else {
      return std::nullopt;
    }
  }
  return static_cast<std::size_t>((bits + 7) / 8);
}

std::size_t average_row_bytes(cudf::table_view const& table, ::cuda::stream_ref stream)
{
  if (table.num_columns() == 0 || table.num_rows() == 0) { return 0; }
  auto const rows = static_cast<std::size_t>(table.num_rows());
  if (rows_have_equal_size(table)) {
    return static_cast<std::size_t>((*host_total_bits(table, stream) / table.num_rows() + 7) / 8);
  }
  auto total_bits = host_total_bits(table, stream);
  if (!total_bits) {
    // row_bit_count rejects a DICTIONARY32 carrier, so count its codes.
    std::vector<cudf::column_view> columns(table.begin(), table.end());
    for (auto& column : columns) {
      if (column.type().id() == cudf::type_id::DICTIONARY32) {
        column = cudf::dictionary_column_view(column).get_indices_annotated();
      }
    }
    auto const row_bits = cudf::row_bit_count(
      cudf::table_view(columns), stream, cudf::get_current_device_resource_ref());
    auto const policy = rmm::exec_policy(stream, cudf::get_current_device_resource_ref());
    auto const bits   = row_bits->view().begin<cudf::size_type>();
    total_bits =
      thrust::reduce(policy,
                     thrust::make_transform_iterator(bits, widen_count{}),
                     thrust::make_transform_iterator(bits + table.num_rows(), widen_count{}),
                     int64_t{0});
  }
  auto const total_bytes = static_cast<std::size_t>((*total_bits + 7) / 8);
  return (total_bytes + rows - 1) / rows;
}

}  // namespace sirius::op::join
