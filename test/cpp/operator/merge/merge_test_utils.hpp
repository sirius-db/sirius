/*
 * Copyright 2025, Sirius Contributors.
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

#include "op/merge/bounded_kway_merge.hpp"
#include "operator/operator_test_utils.hpp"
#include "utils/test_validation_utility.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/merge.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sirius::test::merge_utils {

// ---------------------------------------------------------------------------
// Reference bounded merge (the oracle)
// ---------------------------------------------------------------------------

/// @p table with the exact null count of every column: a window may report an upper bound,
/// which libcudf algorithms do not accept.
inline cudf::table_view with_exact_null_counts(const cudf::table_view& table,
                                               ::cuda::stream_ref stream)
{
  std::vector<cudf::column_view> columns;
  columns.reserve(static_cast<std::size_t>(table.num_columns()));
  for (const auto& col : table) {
    const auto nulls =
      col.nullable() && col.size() > 0
        ? cudf::null_count(col.null_mask(), col.offset(), col.offset() + col.size(), stream)
        : 0;
    columns.emplace_back(col.type(),
                         col.size(),
                         col.head(),
                         nulls > 0 ? col.null_mask() : nullptr,
                         nulls,
                         col.offset(),
                         std::vector<cudf::column_view>(col.child_begin(), col.child_end()));
  }
  return cudf::table_view{columns};
}

/**
 * @brief Reference implementation of op::merge::bounded_kway_merge, usable as a bounded_merge_fn.
 *
 * Merges ALL window rows with cudf::merge (ties broken by window index, then row, through two
 * extra key columns), then applies the safe-target rule on the host and slices the first
 * `target` rows. Slow and memory-hungry on purpose: it is the oracle the real kernel is checked
 * against.
 */
inline op::merge::bounded_merge_result reference_bounded_merge(
  std::span<const cudf::table_view> windows,
  const op::merge::merge_key_spec& keys,
  std::span<const std::uint8_t> truncated,
  cudf::size_type max_rows,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr)
{
  const auto k = windows.size();
  if (truncated.size() != k) {
    throw std::invalid_argument("reference_bounded_merge: one truncated flag per window");
  }
  op::merge::bounded_merge_result result;
  result.consumed.assign(k, 0);
  if (k == 0) {
    result.output = std::make_unique<cudf::table>();
    return result;
  }
  const auto num_cols = windows.front().num_columns();

  // Tag every row with (window, row) so the merged order is the stable one.
  std::vector<std::unique_ptr<cudf::column>> tags;
  std::vector<cudf::table_view> tagged;
  std::int64_t total_rows = 0;
  bool empty_truncated    = false;
  for (std::size_t i = 0; i < k; ++i) {
    const auto rows = windows[i].num_rows();
    if (rows == 0) {
      empty_truncated = empty_truncated || truncated[i] != 0;
      continue;
    }
    total_rows += rows;
    cudf::numeric_scalar<std::int32_t> window_idx(static_cast<std::int32_t>(i), true, stream);
    cudf::numeric_scalar<std::int32_t> zero(0, true, stream);
    tags.push_back(cudf::make_column_from_scalar(window_idx, rows, stream));
    tags.push_back(cudf::sequence(rows, zero, stream));
    const auto window = with_exact_null_counts(windows[i], stream);
    std::vector<cudf::column_view> cols(window.begin(), window.end());
    cols.push_back(tags[tags.size() - 2]->view());
    cols.push_back(tags[tags.size() - 1]->view());
    tagged.emplace_back(cols);
  }

  auto key_cols        = keys.key_cols;
  auto column_order    = keys.column_order;
  auto null_precedence = keys.null_precedence;
  if (null_precedence.empty()) {
    null_precedence.assign(key_cols.size(), cudf::null_order::BEFORE);
  }
  for (cudf::size_type tag = 0; tag < 2; ++tag) {
    key_cols.push_back(num_cols + tag);
    column_order.push_back(cudf::order::ASCENDING);
    null_precedence.push_back(cudf::null_order::BEFORE);
  }

  std::unique_ptr<cudf::table> merged;
  std::vector<std::int32_t> source;  // window of each merged row
  if (!tagged.empty()) {
    merged = cudf::merge(tagged, key_cols, column_order, null_precedence, stream);
    stream.sync();  // the host copy below runs on the default stream
    source = operator_utils::copy_column_to_host<std::int32_t>(merged->view().column(num_cols));
  }

  // target = min(max_rows, r_safe, Σ len); r_safe = min over truncated windows of the merged
  // position of the window's last row, plus one.
  auto target = std::min<std::int64_t>(max_rows, total_rows);
  if (empty_truncated) { target = 0; }
  std::vector<std::int64_t> last_position(k, -1);
  for (std::size_t pos = 0; pos < source.size(); ++pos) {
    last_position[static_cast<std::size_t>(source[pos])] = static_cast<std::int64_t>(pos);
  }
  for (std::size_t i = 0; i < k; ++i) {
    if (truncated[i] != 0 && last_position[i] >= 0) {
      target = std::min(target, last_position[i] + 1);
    }
  }

  for (std::int64_t pos = 0; pos < target; ++pos) {
    ++result.consumed[static_cast<std::size_t>(source[static_cast<std::size_t>(pos)])];
  }

  std::vector<cudf::size_type> payload(static_cast<std::size_t>(num_cols));
  for (cudf::size_type c = 0; c < num_cols; ++c) {
    payload[static_cast<std::size_t>(c)] = c;
  }
  if (merged) {
    const auto head =
      cudf::slice(merged->view().select(payload), {0, static_cast<cudf::size_type>(target)}, stream)
        .front();
    result.output = std::make_unique<cudf::table>(head, stream, mr);
  } else {
    result.output = cudf::empty_like(windows.front());
  }
  return result;
}

// ---------------------------------------------------------------------------
// Column and table builders
// ---------------------------------------------------------------------------

/// A fixed-width column from host values; @p valids[i] == false makes row i NULL. With @p valids
/// the column has a null mask even when no row is NULL. The mask is built on the host and
/// uploaded at once, so this is cheap for millions of rows.
template <typename T>
inline std::unique_ptr<cudf::column> make_column(const std::vector<T>& values,
                                                 cudf::type_id type_id,
                                                 const std::vector<bool>& valids = {})
{
  if (!valids.empty() && valids.size() != values.size()) {
    throw std::invalid_argument("make_column: one validity flag per value");
  }
  auto stream     = cudf::get_default_stream();
  const auto size = static_cast<cudf::size_type>(values.size());
  auto col        = cudf::make_fixed_width_column(
    cudf::data_type{type_id}, size, cudf::mask_state::UNALLOCATED, stream);
  if (size > 0) {
    cudaMemcpyAsync(col->mutable_view().data<T>(),
                    values.data(),
                    sizeof(T) * values.size(),
                    cudaMemcpyHostToDevice,
                    stream.get());
  }
  if (!valids.empty()) {
    std::vector<cudf::bitmask_type> words(static_cast<std::size_t>(cudf::num_bitmask_words(size)),
                                          0);
    constexpr std::size_t word_bits = sizeof(cudf::bitmask_type) * 8;
    cudf::size_type nulls           = 0;
    for (std::size_t i = 0; i < valids.size(); ++i) {
      if (valids[i]) {
        words[i / word_bits] |= cudf::bitmask_type{1} << (i % word_bits);
      } else {
        ++nulls;
      }
    }
    auto mask = cudf::create_null_mask(size, cudf::mask_state::UNINITIALIZED, stream);
    if (!words.empty()) {
      cudaMemcpyAsync(mask.data(),
                      words.data(),
                      words.size() * sizeof(cudf::bitmask_type),
                      cudaMemcpyHostToDevice,
                      stream.get());
    }
    col->set_null_mask(std::move(mask), nulls);
  }
  // The host vectors may go away as soon as this returns.
  stream.sync();
  return col;
}

/// A STRING column from host values (no nulls).
inline std::unique_ptr<cudf::column> make_string_column(const std::vector<std::string>& values)
{
  return operator_utils::make_string_column(
    values, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
}

/// A null mask for @p rows rows holding @p words (bit i set: row i is valid).
inline auto make_null_mask(std::span<const cudf::bitmask_type> words, cudf::size_type rows)
{
  auto stream      = cudf::get_default_stream();
  auto mask        = cudf::create_null_mask(rows, cudf::mask_state::UNINITIALIZED, stream);
  const auto count = std::min(words.size(), static_cast<std::size_t>(mask.size()));
  if (count > 0) {
    cudaMemcpyAsync(mask.data(),
                    words.data(),
                    count * sizeof(cudf::bitmask_type),
                    cudaMemcpyHostToDevice,
                    stream.get());
    stream.sync();
  }
  return mask;
}

/// The null mask of a column without one.
inline auto no_null_mask() { return cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED); }

template <typename... Columns>
inline std::unique_ptr<cudf::table> make_table(Columns&&... columns)
{
  std::vector<std::unique_ptr<cudf::column>> cols;
  (cols.push_back(std::forward<Columns>(columns)), ...);
  return std::make_unique<cudf::table>(std::move(cols));
}

/// True when both tables have the same types, row count, row validity and values. Valid values
/// are compared by their bits (NaN equals NaN, -0 differs from +0); NULL equals NULL.
inline bool tables_equal(const cudf::table_view& lhs, const cudf::table_view& rhs)
{
  return ::sirius::test::expect_tables_equivalent_impl(lhs, rhs);
}

}  // namespace sirius::test::merge_utils
