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
#include <cudf/groupby.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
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

std::unique_ptr<cudf::groupby_scan_aggregation> make_scan(aggregation kind)
{
  using scan = cudf::groupby_scan_aggregation;
  switch (kind) {
    case aggregation::sum: return cudf::make_sum_aggregation<scan>();
    case aggregation::count_all:
      return cudf::make_count_aggregation<scan>(cudf::null_policy::INCLUDE);
    case aggregation::count_valid:
      return cudf::make_count_aggregation<scan>(cudf::null_policy::EXCLUDE);
    case aggregation::min: return cudf::make_min_aggregation<scan>();
    case aggregation::max: return cudf::make_max_aggregation<scan>();
  }
  throw std::logic_error("Unknown window carry scan aggregation");
}

std::unique_ptr<cudf::column> peer_indices(framed_window_plan const& plan,
                                           cudf::table_view input,
                                           bool reverse,
                                           ::cuda::stream_ref stream,
                                           rmm::device_async_resource_ref mr)
{
  window_key_spec const spec{plan.group_columns, plan.order};
  auto const full_keys = input.select(spec.columns());
  std::vector<cudf::order> directions;
  std::vector<cudf::null_order> nulls;
  for (std::size_t k = 0; k < spec.size(); ++k) {
    directions.push_back(spec.direction_at(k));
    nulls.push_back(spec.nulls_at(k));
  }
  if (reverse) { return cudf::lower_bound(full_keys, full_keys, directions, nulls, stream, mr); }
  auto upper = cudf::upper_bound(full_keys, full_keys, directions, nulls, stream, mr);
  cudf::numeric_scalar<cudf::size_type> const one(1, true, stream, mr);
  return cudf::binary_operation(
    upper->view(), one, cudf::binary_operator::SUB, upper->type(), stream, mr);
}

}  // namespace

bool can_use_window_carry(framed_window_plan::frame const& frame)
{
  auto const& definition     = frame.definition;
  auto const start_unbounded = std::holds_alternative<frame_unbounded>(definition.start);
  auto const end_unbounded   = std::holds_alternative<frame_unbounded>(definition.end);
  return (start_unbounded && end_unbounded) ||
         (start_unbounded && std::holds_alternative<frame_current_row>(definition.end)) ||
         (end_unbounded && std::holds_alternative<frame_current_row>(definition.start));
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
  auto const has_peer_frames =
    std::any_of(plan.frames.begin(), plan.frames.end(), [](auto const& f) {
      return f.definition.unit == frame_unit::range;
    });
  if (has_peer_frames) {
    auto const resolve_peer = [&](window_key_tuple const& key) {
      window_slice_request::kind_t const request =
        window_slice_request::key_range{partition_key(key, keys.group_count()), key, key};
      return resolve_batch_slices_on_device(range, std::span{&request, 1}, plan, active, stream, mr)
        .at(0);
    };
    result.first_peer_end = resolve_peer(range.first_key).second;
    if (result.first_peer_end != range.rows) {
      result.last_peer_begin = resolve_peer(range.last_key).first;
      result.last_peer =
        reduce_fragment(plan, values, result.last_peer_begin, range.rows, stream, mr);
    }
    result.first_peer = reduce_fragment(plan, values, 0, result.first_peer_end, stream, mr);
  }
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
    window_carry_state running_peer;
    for (std::size_t i = 0; i < ranges.size(); ++i) {
      auto const slot   = reverse ? ranges.size() - 1 - i : i;
      auto const& range = ranges[slot];
      auto const& entry = reverse ? range.last_key : range.first_key;
      auto const& exit  = reverse ? range.first_key : range.last_key;
      auto const& state = range.boundary_states;
      auto const& local =
        reverse || state.last_group.empty() ? state.first_group : state.last_group;
      if (local.size() != plan.requests.size()) {
        throw std::logic_error("Window range is missing its boundary aggregate states");
      }
      auto& result = results[slot];
      if (previous && same_window_group(keys, *previous, entry)) {
        (reverse ? result.following : result.preceding) = running;
      } else {
        running.clear();
      }
      if (!same_window_group(keys, entry, exit)) { running.clear(); }
      extend(running, local, plan);

      if (!state.first_peer.empty()) {
        auto const& local_peer =
          reverse || state.last_peer.empty() ? state.first_peer : state.last_peer;
        if (previous && compare_window_keys(keys, *previous, entry) == 0) {
          (reverse ? result.following_peer : result.preceding_peer) = running_peer;
        } else {
          running_peer.clear();
        }
        if (compare_window_keys(keys, entry, exit) != 0) { running_peer.clear(); }
        extend(running_peer, local_peer, plan);
      }
      previous = &exit;
    }
  }
  return results;
}

void evaluate_window_carry_scans(framed_window_plan const& plan,
                                 cudf::table_view active_input,
                                 detail::prepared_window_values const& values,
                                 std::vector<std::unique_ptr<cudf::column>>& results,
                                 ::cuda::stream_ref stream,
                                 rmm::device_async_resource_ref mr)
{
  struct member {
    std::size_t request;
    bool peers;
  };
  for (bool reverse : {false, true}) {
    std::vector<member> members;
    for (auto const& frame : plan.frames) {
      auto const& finite = reverse ? frame.definition.start : frame.definition.end;
      if (!can_use_window_carry(frame) || !std::holds_alternative<frame_current_row>(finite)) {
        continue;
      }
      for (auto const request : frame.requests) {
        if (detail::runs(plan, values, request)) {
          members.push_back({request, frame.definition.unit == frame_unit::range});
        }
      }
    }
    if (members.empty()) { continue; }

    auto keys = active_input.select(plan.group_columns);
    std::unique_ptr<cudf::column> global;
    std::unique_ptr<cudf::table> reversed_keys;
    if (plan.group_columns.empty()) {
      cudf::numeric_scalar<bool> const constant(false, true, stream, mr);
      global = cudf::make_column_from_scalar(constant, active_input.num_rows(), stream, mr);
      keys   = cudf::table_view({global->view()});
    } else if (reverse) {
      reversed_keys = cudf::reverse(keys, stream, mr);
      keys          = reversed_keys->view();
    }
    auto const count = keys.num_columns();
    cudf::groupby::groupby groups(
      keys,
      cudf::null_policy::INCLUDE,
      cudf::sorted::YES,
      std::vector<cudf::order>(count, reverse ? cudf::order::DESCENDING : cudf::order::ASCENDING),
      std::vector<cudf::null_order>(count, cudf::null_order::BEFORE));

    std::vector<std::unique_ptr<cudf::column>> reversed_values;
    std::vector<cudf::groupby::scan_request> requests;
    for (auto const& m : members) {
      auto const& request = plan.requests[m.request];
      auto column         = *values.views[request.values];
      if (reverse) {
        reversed_values.push_back(cudf::reverse(column, stream, mr));
        column = reversed_values.back()->view();
      }
      cudf::groupby::scan_request scan;
      scan.values = column;
      scan.aggregations.push_back(make_scan(request.kind));
      requests.push_back(std::move(scan));
    }
    auto [labels, scans] = groups.scan(requests, stream, mr);
    labels.reset();

    // Null input rows in SUM/MIN/MAX have null scan output. Within each partition
    // fill them with the scan result at the last valid argument.
    std::vector<std::size_t> fill_indices;
    std::vector<cudf::column_view> fill_columns;
    for (std::size_t i = 0; i < scans.size(); ++i) {
      auto const kind    = plan.requests[members[i].request].kind;
      auto const& column = scans[i].results.front();
      if (kind != aggregation::count_all && kind != aggregation::count_valid &&
          column->has_nulls()) {
        fill_indices.push_back(i);
        fill_columns.push_back(column->view());
      }
    }
    if (!fill_columns.empty()) {
      auto [fill_keys, filled] = groups.replace_nulls(
        cudf::table_view(fill_columns),
        std::vector<cudf::replace_policy>(fill_columns.size(), cudf::replace_policy::PRECEDING),
        stream,
        mr);
      auto columns = filled->release();
      for (std::size_t i = 0; i < columns.size(); ++i) {
        scans[fill_indices[i]].results.front() = std::move(columns[i]);
      }
    }

    std::unique_ptr<cudf::column> peers;
    for (std::size_t i = 0; i < scans.size(); ++i) {
      auto column = std::move(scans[i].results.front());
      if (reverse) { column = cudf::reverse(column->view(), stream, mr); }
      if (members[i].peers) {
        if (!peers) { peers = peer_indices(plan, active_input, reverse, stream, mr); }
        auto gathered = cudf::gather(cudf::table_view({column->view()}),
                                     peers->view(),
                                     cudf::out_of_bounds_policy::DONT_CHECK,
                                     stream,
                                     mr);
        column        = std::move(gathered->release().front());
      }
      results[members[i].request] = std::move(column);
    }
  }
}

void apply_window_group_carries(framed_window_plan const& plan,
                                window_range_descriptor const& range,
                                window_group_carries const& carries,
                                std::vector<std::unique_ptr<cudf::column>>& results,
                                ::cuda::stream_ref stream,
                                rmm::device_async_resource_ref mr)
{
  auto const apply = [&](framed_window_plan::frame const& frame,
                         window_carry_state const& carry,
                         cudf::size_type lo,
                         cudf::size_type hi) {
    if (carry.empty()) { return; }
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
  };
  auto const& boundaries = range.boundary_states;
  for (auto const& frame : plan.frames) {
    if (!can_use_window_carry(frame)) { continue; }
    bool const prefix = std::holds_alternative<frame_unbounded>(frame.definition.start);
    bool const suffix = std::holds_alternative<frame_unbounded>(frame.definition.end);
    if (prefix) { apply(frame, carries.preceding, 0, boundaries.first_group_end); }
    if (suffix) { apply(frame, carries.following, boundaries.last_group_begin, range.rows); }
    if (frame.definition.unit == frame_unit::range && prefix != suffix) {
      if (prefix) {
        apply(frame, carries.following_peer, boundaries.last_peer_begin, range.rows);
      } else {
        apply(frame, carries.preceding_peer, 0, boundaries.first_peer_end);
      }
    }
  }
}

}  // namespace sirius::op
