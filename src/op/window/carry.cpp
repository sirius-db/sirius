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

#include "op/window/carry.hpp"

#include "op/key_preparation.hpp"
#include "op/window/range_index.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/unary.hpp>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace sirius::op {
namespace {

using aggregation = window_aggregate_plan::aggregation;

window_key_value combine(window_key_value const& left,
                         window_key_value const& right,
                         aggregation kind)
{
  if (left.is_null()) { return right; }
  if (right.is_null()) { return left; }
  if (kind == aggregation::min || kind == aggregation::max) {
    auto const order =
      compare_window_key_value(left, right, cudf::order::ASCENDING, cudf::null_order::BEFORE);
    return (kind == aggregation::min ? order > 0 : order < 0) ? right : left;
  }
  if (left.type.id() == cudf::type_id::FLOAT64) {
    return {left.type, std::get<double>(left.value) + std::get<double>(right.value)};
  }
  __int128_t sum;
  if (__builtin_add_overflow(
        std::get<__int128_t>(left.value), std::get<__int128_t>(right.value), &sum) ||
      (left.type.id() == cudf::type_id::INT64 && sum > std::numeric_limits<std::int64_t>::max())) {
    throw std::overflow_error("Window carry accumulator overflow");
  }
  return {left.type, sum};
}

void extend(window_carry_state& running,
            window_carry_state const& local,
            framed_window_plan const& plan)
{
  if (running.empty()) {
    running = local;
    return;
  }
  for (std::size_t r = 0; r < running.size(); ++r) {
    running[r] = combine(running[r], local[r], plan.requests[r].kind);
  }
}

window_key_tuple partition_key(window_key_tuple const& full_key, std::size_t columns)
{
  return {full_key.begin(), full_key.begin() + columns};
}

window_carry_state reduce_fragment(framed_window_plan const& plan,
                                   detail::prepared_window_values const& values,
                                   cudf::size_type begin,
                                   cudf::size_type end,
                                   ::cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr)
{
  window_carry_state result;
  result.reserve(plan.requests.size());
  for (auto const& request : plan.requests) {
    auto const& value = values.views[request.values];
    if (!value) {
      result.push_back({request.type, false});  // Absent NaN flags.
      continue;
    }
    auto const slice = cudf::slice(*value, {begin, end}, stream).front();
    auto const count = static_cast<__int128_t>(end - begin);
    using reduction  = cudf::reduce_aggregation;
    std::unique_ptr<reduction> agg;
    switch (request.kind) {
      case aggregation::count_all: result.push_back({request.type, count}); continue;
      case aggregation::count_valid:
        result.push_back({request.type, count - value->null_count(begin, end, stream)});
        continue;
      case aggregation::sum: agg = cudf::make_sum_aggregation<reduction>(); break;
      case aggregation::min: agg = cudf::make_min_aggregation<reduction>(); break;
      case aggregation::max: agg = cudf::make_max_aggregation<reduction>(); break;
    }
    auto const scalar = cudf::reduce(slice, *agg, request.type, stream, mr);
    result.push_back(extract_window_scalar(*scalar, stream));
  }
  return result;
}

}  // namespace

bool can_use_window_carries(framed_window_plan const& plan)
{
  return std::all_of(plan.frames.begin(), plan.frames.end(), [](auto const& frame) {
    auto const& definition     = frame.definition;
    auto const start_unbounded = std::holds_alternative<frame_unbounded>(definition.start);
    auto const end_unbounded   = std::holds_alternative<frame_unbounded>(definition.end);
    return definition.unit == frame_unit::rows &&
           ((start_unbounded && std::holds_alternative<frame_current_row>(definition.end)) ||
            (end_unbounded && std::holds_alternative<frame_current_row>(definition.start)));
  });
}

window_boundary_states summarize_window_boundaries(framed_window_plan const& plan,
                                                   window_range_descriptor const& range,
                                                   cudf::table_view sorted_input,
                                                   ::cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref mr)
{
  auto const selected = sorted_input.select(plan.input_columns);
  std::vector<cudf::column_view> columns(selected.begin(), selected.end());
  std::vector<std::unique_ptr<cudf::column>> restored;
  for (auto const& value : plan.values) {
    auto& column = columns[value.input_column];
    if (auto logical = restore_prepared_key(column, value.input_type, stream, mr)) {
      column = logical->view();
      restored.push_back(std::move(logical));
    }
  }
  auto const active = cudf::table_view(columns);
  auto values       = detail::prepare_window_values(plan, active, stream, mr);
  window_boundary_states result;
  result.first_group_end = range.rows;
  window_key_spec const keys{plan.group_columns, plan.order};
  if (!same_window_group(keys, range.first_key, range.last_key)) {
    window_slice_request::kind_t const first = window_slice_request::group_boundary{
      partition_key(range.first_key, keys.group_count()), false, {}};
    window_slice_request::kind_t const last = window_slice_request::group_boundary{
      partition_key(range.last_key, keys.group_count()), true, {}};
    result.first_group_end =
      resolve_batch_slices_on_device(range, std::span{&first, 1}, plan, active, stream, mr)
        .at(0)
        .second;
    result.last_group_begin =
      resolve_batch_slices_on_device(range, std::span{&last, 1}, plan, active, stream, mr)
        .at(0)
        .first;
    result.last_group =
      reduce_fragment(plan, values, result.last_group_begin, range.rows, stream, mr);
  }
  result.first_group = reduce_fragment(plan, values, 0, result.first_group_end, stream, mr);
  return result;
}

std::vector<window_group_carries> scan_window_group_carries(
  window_key_spec const& keys,
  framed_window_plan const& plan,
  std::span<window_range_descriptor const> ranges)
{
  std::int64_t total_rows = 0;
  for (auto const& range : ranges) {
    if (range.rows > std::numeric_limits<std::int64_t>::max() - total_rows) {
      throw std::overflow_error("Window carry row count overflow");
    }
    total_rows += range.rows;
  }
  std::vector<window_group_carries> results(ranges.size());
  for (bool reverse : {false, true}) {
    window_key_tuple const* previous = nullptr;
    window_carry_state running;
    for (std::size_t i = 0; i < ranges.size(); ++i) {
      auto const slot   = reverse ? ranges.size() - 1 - i : i;
      auto const& range = ranges[slot];
      auto const& entry = reverse ? range.last_key : range.first_key;
      auto const& exit  = reverse ? range.first_key : range.last_key;
      auto const& local = reverse || range.boundary_states.last_group.empty()
                            ? range.boundary_states.first_group
                            : range.boundary_states.last_group;
      if (local.size() != plan.requests.size()) {
        throw std::logic_error("Window range is missing its boundary aggregate states");
      }
      if (previous && same_window_group(keys, *previous, entry)) {
        auto& carry = reverse ? results[slot].following : results[slot].preceding;
        carry       = running;
      } else {
        running.clear();
      }
      if (!same_window_group(keys, entry, exit)) { running.clear(); }
      extend(running, local, plan);
      previous = &exit;
    }
  }
  return results;
}

void apply_window_group_carries(framed_window_plan const& plan,
                                window_range_descriptor const& range,
                                window_group_carries const& carries,
                                std::vector<std::unique_ptr<cudf::column>>& results,
                                ::cuda::stream_ref stream,
                                rmm::device_async_resource_ref mr)
{
  for (auto const& frame : plan.frames) {
    bool const prefix = std::holds_alternative<frame_unbounded>(frame.definition.start);
    auto const& carry = prefix ? carries.preceding : carries.following;
    if (carry.empty()) { continue; }
    auto const lo = prefix ? 0 : range.boundary_states.last_group_begin;
    auto const hi = prefix ? range.boundary_states.first_group_end : range.rows;
    for (auto const r : frame.requests) {
      auto const& state = carry.at(r);
      if (state.is_null()) { continue; }
      auto const& request = plan.requests[r];
      auto& result        = results[r];
      if (!result) {
        // The NaN flag request did not run on the local table.
        if (!std::get<bool>(state.value)) { continue; }
        cudf::numeric_scalar<bool> const no(false, true, stream, mr);
        result = cudf::make_column_from_scalar(no, range.rows, stream, mr);
      }
      if (result->type() != request.type) {
        result = cudf::cast(result->view(), request.type, stream, mr);
      }
      auto const local  = cudf::slice(result->view(), {lo, hi}, stream).front();
      auto const needle = make_key_needle_table(std::span{&state, 1}, stream, mr);
      auto const scalar = cudf::get_element(needle->view().column(0), 0, stream, mr);
      std::unique_ptr<cudf::column> combined;
      switch (request.kind) {
        case aggregation::sum:
        case aggregation::count_all:
        case aggregation::count_valid: {
          auto sum = cudf::binary_operation(
            local, *scalar, cudf::binary_operator::ADD, request.type, stream, mr);
          combined = cudf::replace_nulls(sum->view(), *scalar, stream, mr);
          break;
        }
        case aggregation::min:
        case aggregation::max: {
          // A null comparison selects the valid carry. This also supports strings.
          auto const op = request.kind == aggregation::min ? cudf::binary_operator::LESS
                                                           : cudf::binary_operator::GREATER;
          auto keep     = cudf::binary_operation(
            local, *scalar, op, cudf::data_type{cudf::type_id::BOOL8}, stream, mr);
          cudf::numeric_scalar<bool> const no(false, true, stream, mr);
          keep     = cudf::replace_nulls(keep->view(), no, stream, mr);
          combined = cudf::copy_if_else(local, *scalar, keep->view(), stream, mr);
          break;
        }
      }
      if (lo == 0 && hi == range.rows) {
        result = std::move(combined);
      } else {
        auto parts = cudf::slice(result->view(), {0, lo, hi, range.rows}, stream);
        parts.insert(parts.begin() + 1, combined->view());
        result = cudf::concatenate(parts, stream, mr);
      }
    }
  }
}

}  // namespace sirius::op
