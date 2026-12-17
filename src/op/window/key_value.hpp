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

#include "op/window/aggregate_types.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <compare>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace sirius::op {

/**
 * @brief Host representation of one partition or order key value.
 */
struct window_key_value {
  using payload_t = std::variant<std::monostate,  ///< NULL
                                 bool,            ///< BOOL8
                                 __int128_t,      ///< integers, decimals and timestamps
                                 float,           ///< FLOAT32
                                 double,          ///< FLOAT64
                                 std::string>;    ///< STRING

  cudf::data_type type{cudf::type_id::EMPTY};
  payload_t value{};

  [[nodiscard]] bool is_null() const noexcept
  {
    return std::holds_alternative<std::monostate>(value);
  }
  [[nodiscard]] bool is_temporal_infinity() const noexcept;
  bool operator==(window_key_value const&) const = default;
};

using window_key_tuple = std::vector<window_key_value>;

/**
 * @brief Full window key layout: partition keys (`ASC NULLS FIRST`) followed by order keys.
 */
struct window_key_spec {
  std::vector<cudf::size_type> group_columns;
  window_order order;

  [[nodiscard]] std::size_t group_count() const noexcept { return group_columns.size(); }
  [[nodiscard]] std::size_t order_count() const noexcept { return order.columns.size(); }
  [[nodiscard]] std::size_t size() const noexcept
  {
    return group_columns.size() + order.columns.size();
  }
  [[nodiscard]] std::vector<cudf::size_type> columns() const;
  [[nodiscard]] cudf::order direction_at(std::size_t key_index) const;
  [[nodiscard]] cudf::null_order nulls_at(std::size_t key_index) const;
};

/// Compare two values of the same cuDF type using cuDF's sort and peer-equality rules.
[[nodiscard]] std::strong_ordering compare_window_key_value(window_key_value const& lhs,
                                                            window_key_value const& rhs,
                                                            cudf::order direction,
                                                            cudf::null_order nulls);

/// Whether two full key tuples belong to the same window partition.
[[nodiscard]] bool same_window_group(window_key_spec const& spec,
                                     window_key_tuple const& lhs,
                                     window_key_tuple const& rhs);

/// Lexicographical comparison over the full window key (partition keys ++ order keys).
[[nodiscard]] std::strong_ordering compare_window_keys(window_key_spec const& spec,
                                                       window_key_tuple const& lhs,
                                                       window_key_tuple const& rhs);

/// Copy a supported device scalar into host storage.
[[nodiscard]] window_key_value extract_window_scalar(cudf::scalar const& scalar,
                                                     ::cuda::stream_ref stream);

/// Extract element @p row of device column @p col into a host key value via `cudf::get_element`.
[[nodiscard]] window_key_value extract_key_cell(cudf::column_view col,
                                                cudf::size_type row,
                                                ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr);

/// Extract the first (`begin_row`) and last (`end_row - 1`) key rows of `[begin_row, end_row)`
/// from device table @p sorted_table, optionally widening columns per @p restore_key_types.
[[nodiscard]] std::pair<window_key_tuple, window_key_tuple> extract_endpoint_keys(
  cudf::table_view const& sorted_table,
  std::span<cudf::size_type const> key_columns,
  cudf::size_type begin_row,
  cudf::size_type end_row,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  std::span<std::optional<cudf::data_type> const> restore_key_types = {});

/// Materialize a 1-row device table holding @p key for cuDF `lower_bound` / `upper_bound`.
[[nodiscard]] std::unique_ptr<cudf::table> make_key_needle_table(
  std::span<window_key_value const> key,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

/// Upload one non-empty column of a host boundary table in bulk.
[[nodiscard]] std::unique_ptr<cudf::column> make_window_key_column(
  std::span<window_key_value const* const> keys,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

/// Materialize one host key value in its logical cuDF scalar type.
[[nodiscard]] std::unique_ptr<cudf::scalar> make_window_key_scalar(
  window_key_value const& key, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr);

}  // namespace sirius::op
