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

#include "op/aggregate/carried_columns.hpp"

#include "log/logging.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/transform.hpp>

#include <algorithm>
#include <format>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace sirius::op::detail {

std::unique_ptr<cudf::table> aggregate_carried_columns_only(cudf::table_view input,
                                                            cudf::size_type num_keys,
                                                            ::cuda::stream_ref stream,
                                                            rmm::device_async_resource_ref mr)
{
  std::vector<cudf::size_type> keys(static_cast<std::size_t>(num_keys));
  std::iota(keys.begin(), keys.end(), cudf::size_type{0});
  return cudf::distinct(input,
                        keys,
                        cudf::duplicate_keep_option::KEEP_ANY,
                        cudf::null_equality::EQUAL,
                        cudf::nan_equality::ALL_EQUAL,
                        stream,
                        mr);
}

void require_valid_selectors(std::span<carried_selector const> selectors,
                             std::size_t num_carried,
                             std::string_view caller)
{
  auto const fail = [&](std::string_view problem) {
    throw std::runtime_error(std::format("{}: carried selectors {}", caller, problem));
  };
  if (selectors.empty() != (num_carried == 0)) {
    fail(std::format("number {} for {} carried columns", selectors.size(), num_carried));
  }
  std::vector<bool> covered(num_carried, false);
  for (auto const& selector : selectors) {
    if (selector.positions.empty()) { fail("include one with no position"); }
    for (auto const position : selector.positions) {
      if (position < 0 || static_cast<std::size_t>(position) >= num_carried) {
        fail(std::format("name position {} of {} carried columns", position, num_carried));
      }
      auto&& slot = covered[static_cast<std::size_t>(position)];
      if (slot) { fail(std::format("share position {}", position)); }
      slot = true;
    }
    auto const& order = selector.order;
    if (order.column_order.size() != order.positions.size() ||
        order.null_precedence.size() != order.positions.size()) {
      fail("include an order whose directions or NULL placements do not match its keys");
    }
    auto const owns = [&](cudf::size_type position) {
      return std::ranges::find(selector.positions, position) != selector.positions.end();
    };
    if (!std::ranges::all_of(order.positions, owns) ||
        (selector.eligibility && !owns(*selector.eligibility))) {
      fail("read a key or eligibility position another selector fills");
    }
  }
  if (std::ranges::find(covered, false) != covered.end()) { fail("leave a position unfilled"); }
}

carried_selector_request append_carried_selector_request(
  std::vector<cudf::groupby::aggregation_request>& requests,
  cudf::table_view carried,
  carried_selector const& selector,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  auto const& order  = selector.order;
  auto row_positions = cudf::sequence(
    carried.num_rows(), cudf::numeric_scalar<cudf::size_type>(0, true, stream), stream, mr);
  carried_selector_request row_selector{};
  if (order.empty()) {
    row_selector.values = std::move(row_positions);
  } else {
    row_selector.permutation = cudf::sorted_order(
      carried.select(order.positions), order.column_order, order.null_precedence, stream, mr);
    // rank[permutation[i]] = i: every row's sorted position, a permutation of the row positions.
    cudf::table_view const positions{{row_positions->view()}};
    row_selector.values =
      std::move(cudf::scatter(positions, row_selector.permutation->view(), positions, stream, mr)
                  ->release()[0]);
  }
  if (selector.eligibility) {
    auto const eligible = carried.column(*selector.eligibility);
    if (eligible.type().id() != cudf::type_id::BOOL8) {
      throw std::runtime_error(
        std::format("append_carried_selector_request: eligibility position {} is not BOOL8",
                    *selector.eligibility));
    }
    // FALSE and NULL both clear the bit, so MIN passes over every row FILTER would drop.
    auto [mask, null_count] = cudf::bools_to_mask(eligible, stream, mr);
    row_selector.values->set_null_mask(std::move(*mask), null_count);
  }
  cudf::groupby::aggregation_request request;
  request.values = row_selector.values->view();
  request.aggregations.push_back(cudf::make_min_aggregation<cudf::groupby_aggregation>());
  row_selector.request_idx = requests.size();
  requests.push_back(std::move(request));
  return row_selector;
}

namespace {

/// @p rows with every NULL replaced by @p num_rows, an index past the end that NULLIFY gathers as
/// NULL. cudf::gather refuses a gather map with NULLs.
std::unique_ptr<cudf::column> nulls_past_end(cudf::column_view rows,
                                             cudf::size_type num_rows,
                                             ::cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr)
{
  return cudf::replace_nulls(
    rows, cudf::numeric_scalar<cudf::size_type>(num_rows, true, stream), stream, mr);
}

}  // namespace

std::vector<std::unique_ptr<cudf::column>> gather_carried_columns(
  cudf::table_view carried,
  carried_selector const& selector,
  carried_selector_request const& row_selector,
  cudf::column_view selected,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  // Without eligibility `selected` has no nulls, so every gathered row is in range.
  auto const policy   = selector.eligibility ? cudf::out_of_bounds_policy::NULLIFY
                                             : cudf::out_of_bounds_policy::DONT_CHECK;
  auto const num_rows = carried.num_rows();
  std::unique_ptr<cudf::column> rows;
  if (selector.eligibility) {
    rows     = nulls_past_end(selected, num_rows, stream, mr);
    selected = rows->view();
  }
  if (row_selector.permutation) {
    // MIN of a rank is a sorted position, not a row; the permutation maps it to its row.
    rows = std::move(
      cudf::gather(
        cudf::table_view{{row_selector.permutation->view()}}, selected, policy, stream, mr)
        ->release()[0]);
    if (selector.eligibility) { rows = nulls_past_end(rows->view(), num_rows, stream, mr); }
    selected = rows->view();
  }
  return cudf::gather(carried.select(selector.positions), selected, policy, stream, mr)->release();
}

bool keeps_any_row(std::span<carried_selector const> selectors) noexcept
{
  return selectors.size() == 1 && selectors.front().any_row();
}

std::vector<carried_selector_request> append_carried_selector_requests(
  std::vector<cudf::groupby::aggregation_request>& requests,
  cudf::table_view carried,
  std::span<carried_selector const> selectors,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  std::vector<carried_selector_request> row_selectors;
  row_selectors.reserve(selectors.size());
  for (auto const& selector : selectors) {
    row_selectors.push_back(
      append_carried_selector_request(requests, carried, selector, stream, mr));
  }
  return row_selectors;
}

std::vector<std::unique_ptr<cudf::column>> gather_carried_block(
  cudf::table_view carried,
  std::span<carried_selector const> selectors,
  std::span<carried_selector_request const> row_selectors,
  std::span<cudf::groupby::aggregation_result const> results,
  [[maybe_unused]] std::string_view caller,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  std::vector<std::unique_ptr<cudf::column>> block(static_cast<std::size_t>(carried.num_columns()));
  for (std::size_t selector_idx = 0; selector_idx < selectors.size(); ++selector_idx) {
    auto const& selector     = selectors[selector_idx];
    auto const& row_selector = row_selectors[selector_idx];
    auto columns             = gather_carried_columns(carried,
                                          selector,
                                          row_selector,
                                          results[row_selector.request_idx].results.front()->view(),
                                          stream,
                                          mr);
    SIRIUS_LOG_DEBUG(
      "{}: carried selector {} gathered {} column(s) by {}{} ({} rows in, {} groups)",
      caller,
      selector_idx,
      columns.size(),
      selector.order.empty()
        ? std::string{"MIN row position"}
        : std::format("MIN rank under {} order key(s)", selector.order.positions.size()),
      selector.eligibility ? " over eligible rows" : "",
      carried.num_rows(),
      columns.front()->size());
    for (std::size_t i = 0; i < columns.size(); ++i) {
      block[static_cast<std::size_t>(selector.positions[i])] = std::move(columns[i]);
    }
  }
  return block;
}

}  // namespace sirius::op::detail
