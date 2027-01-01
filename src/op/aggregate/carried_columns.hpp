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

/**
 * @file carried_columns.hpp
 * @brief The carried columns of a grouped aggregate, shared by
 * `gpu_aggregate_impl::local_grouped_aggregate` and `gpu_merge_impl::merge_grouped_aggregate`.
 *
 * A carried column is the input of a FIRST: each group's output row copies it from one input row of
 * that group, and every carried column of one `carried_selector` comes from the same input row.
 * Each kernel decides which of its columns are carried and where they land in its output. Under the
 * selector's `carried_row_order` that row is the group's first eligible row in that order. Without
 * one it is any eligible row. A group with no eligible row gets NULL in every column of that
 * selector.
 */

#include "cudf/bitmask_buffer.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/groupby.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <cuda/memory_resource>
#include <cuda/stream_ref>

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace sirius::op {

/**
 * @brief The row order under which a grouped aggregate keeps each group's carried row
 *
 * Keys are positions in the carried block, so one value serves both kernels:
 * `gpu_aggregate_impl::local_grouped_aggregate` reads position `p` as input column
 * `carried_source_columns[p]`, and `gpu_merge_impl::merge_grouped_aggregate` reads it as the
 * partial's carried column `p`. The three vectors are parallel.
 */
struct carried_row_order {
  std::vector<cudf::size_type> key_positions;     ///< Key columns, as carried-block positions
  std::vector<cudf::order> column_order;          ///< Direction of each key
  std::vector<cudf::null_order> null_precedence;  ///< cuDF null order of each key

  [[nodiscard]] bool empty() const noexcept { return key_positions.empty(); }
  bool operator==(carried_row_order const&) const = default;
};

/**
 * @brief One row choice per group: the carried positions it fills, its order, and who may win
 *
 * Positions index the carried block as in `carried_row_order`. Every key position and the
 * eligibility position are among `positions`, so the merge ranks and filters partial rows by values
 * gathered from the selector's own row.
 */
struct carried_selector {
  std::vector<cudf::size_type> positions;  ///< Carried positions filled from its row
  carried_row_order order;                 ///< Row order, empty for any row
  std::optional<cudf::size_type>
    eligibility_position;  ///< BOOL8 position a winner holds true in, none when every row may win

  [[nodiscard]] bool any_row() const noexcept { return order.empty() && !eligibility_position; }
  bool operator==(carried_selector const&) const = default;
};

}  // namespace sirius::op

namespace sirius::op::detail {

/**
 * @brief Groups a table whose only aggregates are carried columns
 *
 * Runs `cudf::distinct` on the leading @p num_keys columns instead of a groupby, since there is
 * nothing to aggregate. NULL keys compare equal, and all NaN values compare equal.
 *
 * @param input Key columns followed by the carried columns
 * @param num_keys Number of leading key columns; must be positive, since `cudf::distinct` over no
 * key returns no rows
 * @param stream CUDA stream used for device operations
 * @param mr Device memory resource used for the returned table
 * @return One row per distinct key, in the column layout of @p input
 */
[[nodiscard]] std::unique_ptr<cudf::table> aggregate_carried_columns_only(
  cudf::table_view input,
  cudf::size_type num_keys,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr);

/**
 * @brief Checks that @p selectors can drive a grouped aggregate over @p num_carried carried columns
 *
 * @throw std::runtime_error naming @p caller unless @p selectors is empty exactly when
 * @p num_carried is zero, each selector has a position, the selectors' positions together cover
 * `[0, num_carried)` once each, each order's three vectors have one entry per key, and every key
 * and eligibility position is among its own selector's positions
 *
 * @param selectors The row choices of the carried block
 * @param num_carried Number of carried columns
 * @param caller Kernel name for the error message
 */
void require_valid_selectors(std::span<carried_selector const> selectors,
                             std::size_t num_carried,
                             std::string_view caller);

/**
 * @brief The values of the request that picks each group's carried row, and its identity
 *
 * Keep this value alive until the groupby has consumed `values` and `gather_carried_columns` has
 * read `permutation`. Requests whose selectors rank the rows alike share `ranks` and
 * `permutation`, and each masks the ranks with its own eligibility.
 */
struct carried_selector_request {
  std::shared_ptr<cudf::column const> ranks;  ///< Row positions, or each row's rank under the order
  std::shared_ptr<cudf::column const> permutation;  ///< Row at each sorted position, null unordered
  std::unique_ptr<bitmask_buffer> eligible;         ///< Clears ineligible rows of `ranks`, or null
  cudf::column_view values;  ///< `ranks` under `eligible`: an ineligible row's value is NULL
  std::size_t request_idx;   ///< Index of the appended request
};

/**
 * @brief Appends the request that picks each group's carried row to @p requests
 *
 * The request is a MIN. Without an order its values are the row positions of @p carried, so its
 * result is the lowest input row of each group. With an order its values are each row's rank in
 * `cudf::sorted_order` of the order's keys, so its result is the sorted position of each group's
 * first row in that order. A row whose eligibility column is false or NULL gets a NULL value, which
 * MIN skips, so a group with no eligible row gets a NULL result. Subsequent requests do not change
 * its identity.
 *
 * @throw std::runtime_error if the selector's eligibility column is not BOOL8
 *
 * @param requests The groupby's requests
 * @param carried The carried columns, in the row order of the groupby input
 * @param selector The row choice, whose positions index @p carried
 * @param stream CUDA stream used for device operations
 * @param mr Device memory resource used for the returned columns
 * @return The owned request values, the sort permutation under the order, and the appended request
 * index
 */
[[nodiscard]] carried_selector_request append_carried_selector_request(
  std::vector<cudf::groupby::aggregation_request>& requests,
  cudf::table_view carried,
  carried_selector const& selector,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr);

/**
 * @brief Gathers the carried columns of each group's row
 *
 * A group whose result is NULL, which happens only under an eligibility column, gets NULL in every
 * gathered column.
 *
 * @param carried The carried columns, in the row order of the groupby input
 * @param selector The row choice whose positions are gathered
 * @param selector_request The `append_carried_selector_request` result for @p selector, whose
 * request produced @p selected
 * @param selected Result of the request identified by `carried_selector_request::request_idx`
 * @param stream CUDA stream used for device operations
 * @param mr Device memory resource used for the returned columns
 * @return One column per position of @p selector, in its order, with one row per group in the
 * groupby's group order
 */
[[nodiscard]] std::vector<std::unique_ptr<cudf::column>> gather_carried_columns(
  cudf::table_view carried,
  carried_selector const& selector,
  carried_selector_request const& selector_request,
  cudf::column_view selected,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr);

/**
 * @brief Whether keeping an arbitrary row of each group satisfies @p selectors
 *
 * True for a lone selector with no order and no eligibility column. A kernel with no groupby
 * request then runs `aggregate_carried_columns_only` instead of a groupby.
 *
 * @param selectors The row choices of the carried block
 * @return Whether one any-row selector fills every carried column
 */
[[nodiscard]] bool keeps_any_row(std::span<carried_selector const> selectors) noexcept;

/**
 * @brief Appends one request per selector to @p requests, as `append_carried_selector_request` does
 *
 * Selectors whose orders have the same directions and NULL placements over key columns that view
 * the same data rank the rows alike, so they share one sort and one set of ranks. At the local
 * stage two selectors' keys over one input column do. At the merge each selector's keys are its own
 * gathered copies, so none share.
 *
 * @param requests The groupby's requests
 * @param carried The carried columns, in the row order of the groupby input
 * @param selectors The row choices, whose positions index @p carried
 * @param stream CUDA stream used for device operations
 * @param mr Device memory resource used for the returned columns
 * @return One request per selector, in selector order
 */
[[nodiscard]] std::vector<carried_selector_request> append_carried_selector_requests(
  std::vector<cudf::groupby::aggregation_request>& requests,
  cudf::table_view carried,
  std::span<carried_selector const> selectors,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr);

/**
 * @brief Gathers every selector's carried columns of each group's row, in carried-block order
 *
 * Calls `gather_carried_columns` once per selector and places each column at its carried position.
 *
 * @param carried The carried columns, in the row order of the groupby input
 * @param selectors The row choices, which `require_valid_selectors` accepts for @p carried
 * @param selector_requests The `append_carried_selector_requests` result for @p selectors
 * @param results The groupby's results, indexed by `carried_selector_request::request_idx`
 * @param caller Kernel name for the debug log
 * @param stream CUDA stream used for device operations
 * @param mr Device memory resource used for the returned columns
 * @return One column per carried position, in position order, with one row per group in the
 * groupby's group order
 */
[[nodiscard]] std::vector<std::unique_ptr<cudf::column>> gather_carried_block(
  cudf::table_view carried,
  std::span<carried_selector const> selectors,
  std::span<carried_selector_request const> selector_requests,
  std::span<cudf::groupby::aggregation_result const> results,
  std::string_view caller,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr);

}  // namespace sirius::op::detail
