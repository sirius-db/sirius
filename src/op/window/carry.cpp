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

#include "log/logging.hpp"
#include "op/key_preparation.hpp"
#include "op/window/range_cut.hpp"
#include "op/window/range_index.hpp"
#include "op/window/workspace.hpp"
#include "pipeline/gpu_task_workspace.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/groupby.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/search.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>

#include <algorithm>
#include <cstdint>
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
                                           cudf::table_view const& input,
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

std::unique_ptr<cudf::column> combine_with_carry(cudf::column_view local,
                                                 window_key_value const& state,
                                                 window_aggregate_plan::request const& request,
                                                 ::cuda::stream_ref stream,
                                                 rmm::device_async_resource_ref mr)
{
  auto const scalar = make_window_key_scalar(state, stream, mr);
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
  return combined;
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
                                                   cudf::table_view const& sorted_input,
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

std::vector<std::unique_ptr<cudf::column>> scan_window_request_states(
  framed_window_plan const& plan,
  cudf::table_view const& active_input,
  detail::prepared_window_values const& values,
  std::span<std::size_t const> request_indices,
  window_endpoint_side side,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  bool const reverse = side == window_endpoint_side::suffix;
  std::vector<std::unique_ptr<cudf::column>> results(plan.requests.size());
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
  std::vector<std::size_t> scan_indices;
  for (auto const r : request_indices) {
    if (!detail::runs(plan, values, r)) { continue; }
    scan_indices.push_back(r);
    auto const& request = plan.requests[r];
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
  if (requests.empty()) { return results; }
  auto [labels, scans] = groups.scan(requests, stream, mr);
  labels.reset();

  // Null input rows in SUM/MIN/MAX have null scan output. Within each partition
  // fill them with the scan result at the last valid argument.
  std::vector<std::size_t> fill_indices;
  std::vector<cudf::column_view> fill_columns;
  for (std::size_t i = 0; i < scans.size(); ++i) {
    auto const kind    = plan.requests[scan_indices[i]].kind;
    auto const& column = scans[i].results.front();
    if (kind != aggregation::count_all && kind != aggregation::count_valid && column->has_nulls()) {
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
  for (std::size_t i = 0; i < scans.size(); ++i) {
    auto column = std::move(scans[i].results.front());
    if (reverse) { column = cudf::reverse(column->view(), stream, mr); }
    results[scan_indices[i]] = std::move(column);
  }
  return results;
}

std::unique_ptr<cudf::table> gather_window_endpoint_states(
  framed_window_plan const& plan,
  std::span<std::size_t const> request_indices,
  std::span<std::unique_ptr<cudf::column> const> scans,
  window_range_descriptor const& owner,
  window_group_carries const& carries,
  window_endpoint_side side,
  cudf::column_view local_indices,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  bool const prefix = side == window_endpoint_side::prefix;
  auto const& carry = prefix ? carries.preceding : carries.following;
  auto const boundary =
    prefix ? owner.boundary_states.first_group_end : owner.boundary_states.last_group_begin;
  std::unique_ptr<cudf::column> receives_carry;
  if (!carry.empty() && boundary != (prefix ? owner.rows : 0)) {
    cudf::numeric_scalar<cudf::size_type> const limit(boundary, true, stream, mr);
    receives_carry = cudf::binary_operation(
      local_indices,
      limit,
      prefix ? cudf::binary_operator::LESS : cudf::binary_operator::GREATER_EQUAL,
      cudf::data_type{cudf::type_id::BOOL8},
      stream,
      mr);
  }

  std::vector<std::unique_ptr<cudf::column>> states;
  states.reserve(request_indices.size());
  for (auto const r : request_indices) {
    auto const& request = plan.requests[r];
    std::unique_ptr<cudf::column> local;
    if (scans[r]) {
      local = std::move(cudf::gather(cudf::table_view({scans[r]->view()}),
                                     local_indices,
                                     cudf::out_of_bounds_policy::DONT_CHECK,
                                     stream,
                                     mr)
                          ->release()
                          .front());
      if (local->type() != request.type) {
        local = cudf::cast(local->view(), request.type, stream, mr);
      }
    } else {
      // An owner without NaNs has no flag scan. Replies still carry a flag column.
      cudf::numeric_scalar<bool> const no(false, true, stream, mr);
      local = cudf::make_column_from_scalar(no, local_indices.size(), stream, mr);
    }
    if (!carry.empty() && !carry[r].is_null()) {
      auto combined = combine_with_carry(local->view(), carry[r], request, stream, mr);
      if (receives_carry) {
        combined =
          cudf::copy_if_else(combined->view(), local->view(), receives_carry->view(), stream, mr);
      }
      local = std::move(combined);
    }
    states.push_back(std::move(local));
  }
  return std::make_unique<cudf::table>(std::move(states));
}

std::unique_ptr<cudf::table> answer_window_range_fragment(
  framed_window_plan const& plan,
  std::span<std::size_t const> request_indices,
  std::span<std::unique_ptr<cudf::column> const> scans,
  window_range_descriptor const& owner,
  window_group_carries const& carries,
  window_endpoint_side side,
  cudf::column_view const& owner_span,
  cudf::column_view const& endpoints,
  cudf::size_type scan_begin,
  framed_window_plan::range_endpoint const& endpoint,
  cudf::size_type* routed_miss,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  auto local = resolve_shifted_window_range(
    owner_span, endpoints, {}, 0, plan.order, endpoint, side, stream, mr, scan_begin, routed_miss);
  return gather_window_endpoint_states(
    plan, request_indices, scans, owner, carries, side, local->view(), stream, mr);
}

std::unique_ptr<cudf::table> copy_window_endpoint_interval(
  framed_window_plan const& plan,
  std::span<std::size_t const> requests,
  std::span<std::unique_ptr<cudf::column> const> scans,
  std::span<window_key_value const> carry,
  cudf::size_type first,
  cudf::size_type length,
  bool broadcast,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  auto const rows = broadcast ? 1 : length;
  std::vector<std::unique_ptr<cudf::column>> states;
  for (auto const r : requests) {
    auto const& request = plan.requests[r];
    std::unique_ptr<cudf::column> local;
    if (scans[r]) {
      auto const slice = cudf::slice(scans[r]->view(), {first, first + rows}, stream).front();
      local = slice.type() == request.type ? std::make_unique<cudf::column>(slice, stream, mr)
                                           : cudf::cast(slice, request.type, stream, mr);
    } else {
      cudf::numeric_scalar<bool> const no(false, true, stream, mr);
      local = cudf::make_column_from_scalar(no, rows, stream, mr);
    }
    if (!carry.empty() && !carry[r].is_null()) {
      local = combine_with_carry(local->view(), carry[r], request, stream, mr);
    }
    states.push_back(std::move(local));
  }
  if (broadcast) {
    cudf::numeric_scalar<cudf::size_type> const count(length, true, stream, mr);
    states.push_back(cudf::make_column_from_scalar(count, 1, stream, mr));
  }
  return std::make_unique<cudf::table>(std::move(states));
}

std::unique_ptr<cudf::table> assemble_window_interval_replies(
  framed_window_plan const& plan,
  std::span<std::size_t const> requests,
  std::span<cudf::table_view const> replies,
  std::span<cudf::size_type const> offsets,
  cudf::size_type primary_rows,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  bool allow_broadcast)
{
  if (replies.size() != offsets.size()) {
    throw std::invalid_argument("Window reply offsets do not match payload count");
  }
  std::vector<std::unique_ptr<cudf::column>> columns;
  std::vector<cudf::size_type> null_counts(requests.size(), primary_rows);
  for (auto const r : requests) {
    columns.push_back(cudf::make_fixed_width_column(
      plan.requests[r].type, primary_rows, cudf::mask_state::ALL_NULL, stream, mr));
  }
  for (std::size_t i = 0; i < replies.size(); ++i) {
    auto const& reply = replies[i];
    auto const begin  = offsets[i];
    // ROWS broadcasts have one state row followed by a scalar interval length.
    auto const expected  = static_cast<cudf::size_type>(requests.size());
    bool const broadcast = reply.num_columns() == expected + 1 && allow_broadcast;
    if (reply.num_columns() != expected && !broadcast) {
      throw std::invalid_argument("Invalid dense window reply schema");
    }
    if (broadcast && (reply.num_rows() != 1 || reply.column(expected).has_nulls() ||
                      reply.column(expected).type().id() != cudf::type_id::INT32)) {
      throw std::invalid_argument("Invalid ROWS broadcast length");
    }
    auto count = reply.num_rows();
    if (broadcast) {
      auto const length = cudf::get_element(reply.column(requests.size()), 0, stream, mr);
      count = static_cast<cudf::numeric_scalar<cudf::size_type> const&>(*length).value(stream);
    }
    if (begin < 0 || count <= 0 || begin > primary_rows || count > primary_rows - begin) {
      throw std::invalid_argument("Window reply lies outside its primary");
    }
    for (std::size_t r = 0; r < requests.size(); ++r) {
      auto const source = reply.column(r);
      auto target       = columns[r]->mutable_view();
      if (broadcast) {
        auto const value = cudf::get_element(source, 0, stream, mr);
        cudf::fill_in_place(target, begin, begin + count, *value, stream, mr);
        if (!source.has_nulls()) { null_counts[r] -= count; }
      } else {
        cudf::copy_range_in_place(source, target, 0, count, begin, stream, mr);
        null_counts[r] -= count - source.null_count();
      }
    }
  }
  for (std::size_t r = 0; r < requests.size(); ++r) {
    columns[r]->set_null_count(null_counts[r]);
  }
  return std::make_unique<cudf::table>(std::move(columns));
}

std::unique_ptr<cudf::table> evaluate_local_window_range(
  framed_window_plan const& plan,
  cudf::table_view const& active,
  std::span<std::size_t const> requests,
  framed_window_plan::range_endpoint const& endpoint,
  window_endpoint_side side,
  pipeline::gpu_task_workspace const& workspace,
  cucascade::memory::memory_space const& space,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  auto const order = active.column(plan.order.columns.front());
  if (!endpoint.normalized_temporal) { validate_window_range_order(order, stream, mr); }
  std::vector<std::unique_ptr<cudf::column>> columns;
  std::vector<cudf::size_type> null_counts(requests.size(), 0);
  {
    auto scan = [&] {
      auto const values = detail::prepare_window_values(plan, active, stream, mr);
      return scan_window_request_states(plan, active, values, requests, side, stream, mr);
    }();
    std::vector<cudf::column_view> scan_columns;
    for (auto const r : requests) {
      if (!scan[r]) {
        // A NaN flag scan can be omitted when the argument contains no NaNs.
        cudf::numeric_scalar<bool> const no(false, true, stream, mr);
        scan[r] = cudf::make_column_from_scalar(no, order.size(), stream, mr);
      }
      scan_columns.push_back(scan[r]->view());
      columns.push_back(cudf::make_fixed_width_column(
        scan[r]->type(), order.size(), cudf::mask_state::ALL_VALID, stream, mr));
    }
    cudf::table_view const states(scan_columns);
    auto const groups = plan.group_columns.empty()
                          ? window_group_spans{}
                          : make_window_group_spans(active.select(plan.group_columns), stream, mr);
    auto const budget = workspace.available_workspace(space, stream);
    auto const batch_rows = fit_window_lookup_chunk(budget, order.size(), [&](std::size_t rows) {
      return estimate_local_window_lookup(plan, requests, rows);
    });
    SIRIUS_LOG_TRACE("Window local RANGE rows {} lookup chunk rows {} available {}",
                     order.size(),
                     batch_rows,
                     budget);
    for (cudf::size_type start = 0; start < order.size();) {
      nvtx_scoped_range lookup{"window_range_local_batch"};
      auto const end   = start + std::min(batch_rows, order.size() - start);
      auto const chunk = cudf::slice(order, {start, end}, stream).front();
      // The lookup emits order.size() on a miss, which NULLIFY cannot treat as a negative gather.
      auto const map = resolve_shifted_window_range(
        order, chunk, groups, start, plan.order, endpoint, side, stream, mr);
      auto const batch =
        cudf::gather(states, map->view(), cudf::out_of_bounds_policy::NULLIFY, stream, mr);
      auto const view = batch->view();
      for (std::size_t i = 0; i < requests.size(); ++i) {
        auto const source = view.column(i);
        auto target       = columns[i]->mutable_view();
        cudf::copy_range_in_place(source, target, 0, end - start, start, stream, mr);
        null_counts[i] += source.null_count();
      }
      start = end;
    }
  }
  for (std::size_t i = 0; i < requests.size(); ++i) {
    columns[i]->set_null_count(null_counts[i]);
    auto const type = plan.requests[requests[i]].type;
    if (columns[i]->type() != type) {
      columns[i] = cudf::cast(columns[i]->view(), type, stream, mr);
    }
  }
  return std::make_unique<cudf::table>(std::move(columns));
}

void evaluate_window_carry_scans(framed_window_plan const& plan,
                                 cudf::table_view const& active_input,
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

    std::vector<std::size_t> request_indices;
    request_indices.reserve(members.size());
    for (auto const& m : members) {
      request_indices.push_back(m.request);
    }
    auto scans = scan_window_request_states(
      plan,
      active_input,
      values,
      request_indices,
      reverse ? window_endpoint_side::suffix : window_endpoint_side::prefix,
      stream,
      mr);

    std::unique_ptr<cudf::column> peers;
    for (auto const& m : members) {
      auto column = std::move(scans[m.request]);
      if (m.peers) {
        if (!peers) { peers = peer_indices(plan, active_input, reverse, stream, mr); }
        auto gathered = cudf::gather(cudf::table_view({column->view()}),
                                     peers->view(),
                                     cudf::out_of_bounds_policy::DONT_CHECK,
                                     stream,
                                     mr);
        column        = std::move(gathered->release().front());
      }
      results[m.request] = std::move(column);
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
      auto const local = cudf::slice(result->view(), {lo, hi}, stream).front();
      auto combined    = combine_with_carry(local, state, request, stream, mr);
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
