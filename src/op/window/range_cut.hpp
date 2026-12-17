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

#pragma once

#include "op/window/carry.hpp"

#include <cudf/types.hpp>

namespace sirius::op {

/// A cut before or after all peers of a key, in logical sort order.
template <typename Rep>
struct range_cut {
  Rep key;
  bool valid;
  bool after;
};

template <typename Rep>
struct range_displacement {
  Rep shift;
  Rep input_limit;
  Rep edge;
  Rep infinity;
  bool temporal;
  bool normalized_temporal;
  bool ascending;
  bool nulls_first;
  bool prefix;

  CUDF_HOST_DEVICE bool outside(Rep key) const
  { return shift < 0 ? key < input_limit : key > input_limit; }

  CUDF_HOST_DEVICE Rep negative_infinity() const
  { return normalized_temporal ? static_cast<Rep>(-infinity - 1) : -infinity; }

  CUDF_HOST_DEVICE bool is_infinity(Rep key) const
  { return temporal && (key == infinity || key == negative_infinity()); }

  CUDF_HOST_DEVICE range_cut<Rep> cut(Rep key, bool valid) const
  {
    if (!valid || is_infinity(key)) { return {key, valid, prefix}; }
    if (normalized_temporal && key == -infinity) { key = negative_infinity(); }
    if (outside(key)) {
      // Temporal edges are on the finite side of the infinity peer run.
      // Numeric edges are outside the entire representable non-null domain.
      auto const after = ((shift > 0) == ascending) != temporal;
      return {edge, true, after};
    }
    auto shifted = static_cast<Rep>(key + shift);
    if (normalized_temporal) {
      if (shifted == negative_infinity()) {
        shifted = -infinity;
      } else if (shifted == -infinity) {
        // This mathematical tick lies between the finite minimum and its next finite neighbor.
        return {static_cast<Rep>(-infinity), true, ascending};
      }
    }
    return {shifted, true, prefix};
  }

  CUDF_HOST_DEVICE bool row_before_cut(Rep row, bool valid, range_cut<Rep> cut) const
  {
    if (valid != cut.valid) { return nulls_first != valid; }
    if (!valid || row == cut.key) { return cut.after; }
    return ascending ? row < cut.key : row > cut.key;
  }

  template <typename Key>
  range_displacement<Key> as() const
  {
    return {static_cast<Key>(shift),
            static_cast<Key>(input_limit),
            static_cast<Key>(edge),
            static_cast<Key>(infinity),
            temporal,
            normalized_temporal,
            ascending,
            nulls_first,
            prefix};
  }
};

/// Validate the offset before negating it. The description uses the restored key's tick
/// or fixed-point representation, so neither displacement nor comparison changes scale.
[[nodiscard]] range_displacement<__int128_t> describe_window_range_cut(
  cudf::data_type type,
  __int128_t delta,
  window_endpoint_side side,
  cudf::order direction,
  cudf::null_order nulls,
  bool normalized_temporal = false);

struct window_group_spans;

[[nodiscard]] std::unique_ptr<cudf::column> lookup_window_range_cuts(
  cudf::column_view const& owner,
  cudf::column_view const& requesters,
  window_group_spans const& groups,
  cudf::size_type requester_offset,
  cudf::size_type owner_offset,
  cudf::size_type missing_row,
  range_displacement<__int128_t> displacement,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  cudf::size_type* routed_miss = nullptr);

/// Offset RANGE consumes a sort whose temporal sentinels bracket all finite keys.
/// A raw signed minimum violates that order. Fail the GPU fragment so SQL replay
/// can use DuckDB's carrier ordering when enabled.
void validate_window_range_order(cudf::column_view const& order,
                                 ::cuda::stream_ref stream,
                                 rmm::device_async_resource_ref mr);

[[nodiscard]] std::pair<std::unique_ptr<cudf::column>, std::unique_ptr<cudf::column>>
make_window_range_extents(cudf::column_view const& order,
                          window_group_spans const& groups,
                          framed_window_plan::offset_range_frame const& frame,
                          cudf::order direction,
                          cudf::null_order nulls,
                          ::cuda::stream_ref stream,
                          rmm::device_async_resource_ref mr);

/// For each owner row, find the first requester whose cut follows that row.
[[nodiscard]] std::unique_ptr<cudf::column> search_window_owner_edges(
  cudf::column_view const& requesters,
  cudf::column_view const& edges,
  range_displacement<__int128_t> displacement,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

}  // namespace sirius::op
