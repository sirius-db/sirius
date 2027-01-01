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
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/transform.hpp>

#include <cuda/memory_resource>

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
                                                            ::cuda::mr::device_resource_ref mr)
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
    if (order.column_order.size() != order.key_positions.size() ||
        order.null_precedence.size() != order.key_positions.size()) {
      fail("include an order whose directions or NULL placements do not match its keys");
    }
    auto const owns = [&](cudf::size_type position) {
      return std::ranges::find(selector.positions, position) != selector.positions.end();
    };
    if (!std::ranges::all_of(order.key_positions, owns) ||
        (selector.eligibility_position && !owns(*selector.eligibility_position))) {
      fail("read a key or eligibility position another selector fills");
    }
  }
  if (std::ranges::find(covered, false) != covered.end()) { fail("leave a position unfilled"); }
}

namespace {

/// Each row's rank under an order, and the row at each rank. Without an order the ranks are the
/// row positions and there is no permutation.
struct row_ranking {
  std::shared_ptr<cudf::column const> ranks;
  std::shared_ptr<cudf::column const> permutation;
};

row_ranking rank_rows(cudf::table_view carried,
                      carried_row_order const& order,
                      ::cuda::stream_ref stream,
                      ::cuda::mr::device_resource_ref mr)
{
  auto row_positions = cudf::sequence(
    carried.num_rows(), cudf::numeric_scalar<cudf::size_type>(0, true, stream), stream, mr);
  if (order.empty()) { return {std::move(row_positions), nullptr}; }
  std::shared_ptr<cudf::column const> permutation = cudf::sorted_order(
    carried.select(order.key_positions), order.column_order, order.null_precedence, stream, mr);
  // rank[permutation[i]] = i: every row's sorted position, a permutation of the row positions.
  cudf::table_view const positions{{row_positions->view()}};
  auto ranks =
    std::move(cudf::scatter(positions, permutation->view(), positions, stream, mr)->release()[0]);
  return {std::move(ranks), std::move(permutation)};
}

/// Whether @p lhs and @p rhs rank the rows of @p carried alike: the same directions and NULL
/// placements over key columns that view the same data.
bool ranks_alike(cudf::table_view carried,
                 carried_row_order const& lhs,
                 carried_row_order const& rhs)
{
  return lhs.column_order == rhs.column_order && lhs.null_precedence == rhs.null_precedence &&
         std::ranges::equal(
           lhs.key_positions, rhs.key_positions, [&](cudf::size_type left, cudf::size_type right) {
             return cudf::detail::is_shallow_equivalent(carried.column(left),
                                                        carried.column(right));
           });
}

/// Appends @p selector's MIN request over @p ranking's ranks, masked by its eligibility column.
carried_selector_request append_ranked_request(
  std::vector<cudf::groupby::aggregation_request>& requests,
  cudf::table_view carried,
  carried_selector const& selector,
  row_ranking ranking,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr)
{
  carried_selector_request selector_request{};
  selector_request.ranks         = std::move(ranking.ranks);
  selector_request.permutation   = std::move(ranking.permutation);
  cudf::bitmask_type const* mask = nullptr;
  cudf::size_type null_count     = 0;
  if (selector.eligibility_position) {
    auto const eligible = carried.column(*selector.eligibility_position);
    if (eligible.type().id() != cudf::type_id::BOOL8) {
      throw std::runtime_error(
        std::format("append_carried_selector_request: eligibility position {} is not BOOL8",
                    *selector.eligibility_position));
    }
    // FALSE and NULL both clear the bit, so MIN passes over every row FILTER would drop.
    auto [bits, count]        = cudf::bools_to_mask(eligible, stream, mr);
    selector_request.eligible = std::move(bits);
    mask       = static_cast<cudf::bitmask_type const*>(selector_request.eligible->data());
    null_count = count;
  }
  // A view, so selectors that share the ranks each mask them without a copy. Both buffers it reads
  // are held by pointer, so moving the request leaves it valid.
  auto const ranks = selector_request.ranks->view();
  selector_request.values =
    cudf::column_view{ranks.type(), ranks.size(), ranks.head(), mask, null_count, ranks.offset()};
  cudf::groupby::aggregation_request request;
  request.values = selector_request.values;
  request.aggregations.push_back(cudf::make_min_aggregation<cudf::groupby_aggregation>());
  selector_request.request_idx = requests.size();
  requests.push_back(std::move(request));
  return selector_request;
}

}  // namespace

carried_selector_request append_carried_selector_request(
  std::vector<cudf::groupby::aggregation_request>& requests,
  cudf::table_view carried,
  carried_selector const& selector,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr)
{
  return append_ranked_request(
    requests, carried, selector, rank_rows(carried, selector.order, stream, mr), stream, mr);
}

namespace {

/// @p rows with every NULL replaced by @p num_rows, an index past the end that NULLIFY gathers as
/// NULL. cudf::gather refuses a gather map with NULLs.
std::unique_ptr<cudf::column> nulls_past_end(cudf::column_view rows,
                                             cudf::size_type num_rows,
                                             ::cuda::stream_ref stream,
                                             ::cuda::mr::device_resource_ref mr)
{
  return cudf::replace_nulls(
    rows, cudf::numeric_scalar<cudf::size_type>(num_rows, true, stream), stream, mr);
}

}  // namespace

std::vector<std::unique_ptr<cudf::column>> gather_carried_columns(
  cudf::table_view carried,
  carried_selector const& selector,
  carried_selector_request const& selector_request,
  cudf::column_view selected,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr)
{
  // Without eligibility `selected` has no nulls, so every gathered row is in range.
  auto const policy   = selector.eligibility_position ? cudf::out_of_bounds_policy::NULLIFY
                                                      : cudf::out_of_bounds_policy::DONT_CHECK;
  auto const num_rows = carried.num_rows();
  std::unique_ptr<cudf::column> rows;
  if (selector.eligibility_position) {
    rows     = nulls_past_end(selected, num_rows, stream, mr);
    selected = rows->view();
  }
  if (selector_request.permutation) {
    // MIN of a rank is a sorted position, not a row. The permutation maps it to its row.
    rows = std::move(
      cudf::gather(
        cudf::table_view{{selector_request.permutation->view()}}, selected, policy, stream, mr)
        ->release()[0]);
    if (selector.eligibility_position) {
      rows = nulls_past_end(rows->view(), num_rows, stream, mr);
    }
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
  ::cuda::mr::device_resource_ref mr)
{
  std::vector<carried_selector_request> selector_requests;
  selector_requests.reserve(selectors.size());
  for (std::size_t index = 0; index < selectors.size(); ++index) {
    auto const& selector = selectors[index];
    row_ranking ranking;
    for (std::size_t earlier = 0; earlier < index && !ranking.ranks; ++earlier) {
      if (ranks_alike(carried, selectors[earlier].order, selector.order)) {
        ranking = {selector_requests[earlier].ranks, selector_requests[earlier].permutation};
      }
    }
    if (!ranking.ranks) { ranking = rank_rows(carried, selector.order, stream, mr); }
    selector_requests.push_back(
      append_ranked_request(requests, carried, selector, std::move(ranking), stream, mr));
  }
  return selector_requests;
}

std::vector<std::unique_ptr<cudf::column>> gather_carried_block(
  cudf::table_view carried,
  std::span<carried_selector const> selectors,
  std::span<carried_selector_request const> selector_requests,
  std::span<cudf::groupby::aggregation_result const> results,
  [[maybe_unused]] std::string_view caller,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr)
{
  std::vector<std::unique_ptr<cudf::column>> block(static_cast<std::size_t>(carried.num_columns()));
  for (std::size_t selector_idx = 0; selector_idx < selectors.size(); ++selector_idx) {
    auto const& selector         = selectors[selector_idx];
    auto const& selector_request = selector_requests[selector_idx];
    auto columns =
      gather_carried_columns(carried,
                             selector,
                             selector_request,
                             results[selector_request.request_idx].results.front()->view(),
                             stream,
                             mr);
    SIRIUS_LOG_DEBUG(
      "{}: carried selector {} gathered {} column(s) by {}{} ({} rows in, {} groups)",
      caller,
      selector_idx,
      columns.size(),
      selector.order.empty()
        ? std::string{"MIN row position"}
        : std::format("MIN rank under {} order key(s)", selector.order.key_positions.size()),
      selector.eligibility_position ? " over eligible rows" : "",
      carried.num_rows(),
      columns.front()->size());
    for (std::size_t i = 0; i < columns.size(); ++i) {
      block[static_cast<std::size_t>(selector.positions[i])] = std::move(columns[i]);
    }
  }
  return block;
}

}  // namespace sirius::op::detail
