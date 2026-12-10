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

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace sirius::data {

/// Inclusive bounds on a key's values, in the integer the key column stores: the value of an
/// integer, the count of a date or timestamp, the unscaled value of a decimal.
struct key_bounds {
  __int128_t min;
  __int128_t max;

  [[nodiscard]] bool operator==(key_bounds const&) const = default;
};

/**
 * @brief What is known about the order of a batch's rows. Attached to a batch as its cuCascade
 * properties (see `ordering_of`, `attach_ordering`); a batch without one is unordered.
 *
 * Every claim is about the rows the batch holds, and every column is a position in its table.
 * The leading key is null-free, fixed-width and not floating-point, so its values are integers.
 */
class batch_ordering final : public cucascade::idata_batch_properties {
 public:
  /// The rows are sorted ascending on these columns, compared in this order. Never empty.
  std::vector<cudf::size_type> keys;
  /// No two rows share a leading key value (as in a group-by's output on that key).
  bool leading_unique = false;
  /// Bounds on this batch's leading key values. Need not be tight.
  std::optional<key_bounds> bounds;
  /// Bounds on the leading key over every batch of the stream this batch came from, such as the
  /// whole pinned table. Every batch of one stream carries the same bounds.
  std::optional<key_bounds> stream_bounds;
  /// Columns whose value is a function of the leading key's value across the whole stream: two
  /// rows of the stream with one leading key value hold equal values in each of these columns.
  std::vector<cudf::size_type> determined;

  [[nodiscard]] std::string to_string() const;
};

using batch_ordering_ptr = std::shared_ptr<const batch_ordering>;

/// Whether an operator uses and produces batch orderings, and checks the ones it relies on.
struct batch_ordering_policy {
  bool enabled = false;  ///< enable_batch_ordering
  bool verify  = false;  ///< batch_ordering_verify
};

/// The ordering attached to @p batch, or null.
[[nodiscard]] batch_ordering_ptr ordering_of(cucascade::data_batch const& batch);
[[nodiscard]] batch_ordering_ptr ordering_of(cucascade::read_only_data_batch const& batch);

/// Attach @p ordering (null detaches) to @p batch, and return the batch.
std::shared_ptr<cucascade::data_batch> const& attach_ordering(
  std::shared_ptr<cucascade::data_batch> const& batch, batch_ordering_ptr ordering);

/**
 * @brief The ordering of a table whose column j is input column @p source[j], or -1 for a column
 * computed from others, given the input's ordering.
 *
 * Keeps the longest prefix of the keys that the output still holds, and the determined columns
 * it holds. Null when the output does not hold the leading key.
 */
[[nodiscard]] batch_ordering_ptr remap_ordering(batch_ordering const& input,
                                                std::span<cudf::size_type const> source);

/// Whether the rows of @p ordering are grouped by every column of @p group: they hold the leading
/// key, and each other column is one of the sort keys or determined by the leading key. Rows with
/// one value of the group then sit next to each other.
[[nodiscard]] bool ordering_groups(batch_ordering const& ordering,
                                   std::span<cudf::size_type const> group);

/// The bounds of @p column, its first and last value, when it is a null-free, fixed-width,
/// non-floating-point column in ascending order; nullopt otherwise. Synchronizes @p stream.
[[nodiscard]] std::optional<key_bounds> ascending_bounds(cudf::column_view const& column,
                                                         ::cuda::stream_ref stream);

/// Whether every claim of @p ordering holds for @p table. Synchronizes @p stream.
[[nodiscard]] bool ordering_holds(cudf::table_view const& table,
                                  batch_ordering const& ordering,
                                  ::cuda::stream_ref stream);

/// Throw a std::logic_error naming @p where when @p ordering does not hold for @p table.
void verify_ordering(cudf::table_view const& table,
                     batch_ordering const& ordering,
                     char const* where,
                     ::cuda::stream_ref stream);

}  // namespace sirius::data
