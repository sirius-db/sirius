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

#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <cuda/stream>

#include <cucascade/data/data_batch.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace sirius::data {

/// Inclusive bounds on a column's values, in the integer the column stores: the value of an
/// integer, the count of a date or timestamp, the unscaled value of a decimal.
struct value_bounds {
  __int128_t min;
  __int128_t max;

  [[nodiscard]] bool operator==(value_bounds const&) const = default;
};

/// The smallest bounds holding both @p a and @p b.
[[nodiscard]] constexpr value_bounds hull(value_bounds const& a, value_bounds const& b)
{
  return {a.min < b.min ? a.min : b.min, a.max > b.max ? a.max : b.max};
}

/// Whether a column of type @p type stores its values as integers bounds can describe: fixed-width
/// and not floating-point, booleans excluded.
[[nodiscard]] bool bounds_apply(cudf::data_type type);

/**
 * @brief What is known about a batch's rows: their order, and bounds on its columns' values.
 * Attached to a batch as its cuCascade properties (see `properties_of`, `attach_properties`).
 *
 * Every claim is about the rows the batch holds, and every column is a position in its table.
 * Operators that keep a batch's rows or a subset of them keep what still holds and drop the rest.
 */
class batch_properties final : public cucascade::idata_batch_properties {
 public:
  /// The rows are sorted ascending on these columns, compared in this order; empty when their
  /// order is unknown, and then the fields up to `column_bounds` are unset. The leading key is
  /// null-free, fixed-width and not floating-point, so its values are integers.
  std::vector<cudf::size_type> keys;
  /// No two rows share a leading key value (as in a group-by's output on that key).
  bool leading_unique = false;
  /// Bounds on this batch's leading key values. Need not be tight.
  std::optional<value_bounds> bounds;
  /// Bounds on the leading key over every batch of the stream this batch came from, such as the
  /// whole pinned table. Every batch of one stream carries the same bounds.
  std::optional<value_bounds> stream_bounds;
  /// Columns whose value is a function of the leading key's value across the whole stream: two
  /// rows of the stream with one leading key value hold equal values in each of these columns.
  std::vector<cudf::size_type> determined;

  /// Bounds on each column's non-NULL values, by position; nullopt, or past the end, when unknown.
  /// Need not be tight. Only for columns of a type bounds apply to (bounds_apply).
  std::vector<std::optional<value_bounds>> column_bounds;

  /// Whether the rows' order is known.
  [[nodiscard]] bool ordered() const noexcept { return !keys.empty(); }
  /// Bounds on column @p column's non-NULL values, or nullopt.
  [[nodiscard]] std::optional<value_bounds> bounds_of(cudf::size_type column) const;
  /// A bound on the magnitude of column @p column's non-NULL values (unscaled, for decimals), or
  /// nullopt when unknown or beyond 64 bits.
  [[nodiscard]] std::optional<std::uint64_t> max_abs_of(cudf::size_type column) const;
  /// Whether nothing is known.
  [[nodiscard]] bool empty() const;

  [[nodiscard]] std::string to_string() const;
};

using batch_properties_ptr = std::shared_ptr<const batch_properties>;

/// Whether an operator uses and produces batch properties, and checks the ones it relies on.
struct batch_properties_policy {
  bool enabled = false;  ///< enable_batch_properties
  bool verify  = false;  ///< batch_properties_verify
};

/// The properties attached to @p batch, or null.
[[nodiscard]] batch_properties_ptr properties_of(cucascade::data_batch const& batch);
[[nodiscard]] batch_properties_ptr properties_of(cucascade::read_only_data_batch const& batch);

/// The properties attached to @p batch when they include its rows' order, or null.
[[nodiscard]] batch_properties_ptr ordering_of(cucascade::data_batch const& batch);
[[nodiscard]] batch_properties_ptr ordering_of(cucascade::read_only_data_batch const& batch);

/// Attach @p properties to @p batch, or detach them when null or empty, and return the batch.
std::shared_ptr<cucascade::data_batch> const& attach_properties(
  std::shared_ptr<cucascade::data_batch> const& batch, batch_properties_ptr properties);

/**
 * @brief The properties of a table whose column j is input column @p source[j], or -1 for a column
 * computed from others, and whose rows are the input's in its order, given the input's properties.
 *
 * Keeps the longest prefix of the keys that the output still holds, the determined columns it
 * holds, and the bounds of every column it holds. The order is dropped when the output does not
 * hold the leading key. Null when nothing remains.
 */
[[nodiscard]] batch_properties_ptr remap_properties(batch_properties const& input,
                                                    std::span<cudf::size_type const> source);

/// @p input without its order: only the column bounds, which hold for any subset of the rows in
/// any order. Null when it has no column bounds.
[[nodiscard]] batch_properties_ptr unordered(batch_properties const& input);

/// Whether the rows of @p ordering are grouped by every column of @p group: they hold the leading
/// key, and each other column is one of the sort keys or determined by the leading key. Rows with
/// one value of the group then sit next to each other.
[[nodiscard]] bool ordering_groups(batch_properties const& ordering,
                                   std::span<cudf::size_type const> group);

/// The bounds of @p column, its first and last value, when it is a null-free, fixed-width,
/// non-floating-point column in ascending order; nullopt otherwise. Synchronizes @p stream.
[[nodiscard]] std::optional<value_bounds> ascending_bounds(cudf::column_view const& column,
                                                           ::cuda::stream_ref stream);

/// Whether every claim of @p properties holds for @p table. Synchronizes @p stream.
[[nodiscard]] bool properties_hold(cudf::table_view const& table,
                                   batch_properties const& properties,
                                   ::cuda::stream_ref stream);

/// Throw a std::logic_error naming @p where when @p properties do not hold for @p table.
void verify_properties(cudf::table_view const& table,
                       batch_properties const& properties,
                       char const* where,
                       ::cuda::stream_ref stream);

}  // namespace sirius::data
