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

#include "op/window/range_index.hpp"

#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>

#include <cuda/memory_resource>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace sirius::op {

namespace {

template <class... Ts>
struct overloaded : Ts... {
  using Ts::operator()...;
};

std::pair<__int128_t, __int128_t> key_type_limits(cudf::data_type type)
{
  using cudf::type_id;
  switch (type.id()) {
    case type_id::INT8:
      return {std::numeric_limits<std::int8_t>::min(), std::numeric_limits<std::int8_t>::max()};
    case type_id::INT16:
      return {std::numeric_limits<std::int16_t>::min(), std::numeric_limits<std::int16_t>::max()};
    case type_id::INT32:
    case type_id::DECIMAL32:
    case type_id::TIMESTAMP_DAYS:
      return {std::numeric_limits<std::int32_t>::min(), std::numeric_limits<std::int32_t>::max()};
    case type_id::INT64:
    case type_id::DECIMAL64:
    case type_id::TIMESTAMP_SECONDS:
    case type_id::TIMESTAMP_MILLISECONDS:
    case type_id::TIMESTAMP_MICROSECONDS:
    case type_id::TIMESTAMP_NANOSECONDS:
      return {std::numeric_limits<std::int64_t>::min(), std::numeric_limits<std::int64_t>::max()};
    case type_id::DECIMAL128:
      return {std::numeric_limits<__int128_t>::min(), std::numeric_limits<__int128_t>::max()};
    default: throw std::invalid_argument("Unsupported order key type for a RANGE frame offset");
  }
}

window_key_tuple group_prefix(window_key_tuple const& key, std::size_t group_count)
{
  return window_key_tuple(key.begin(), key.begin() + static_cast<std::ptrdiff_t>(group_count));
}

std::strong_ordering compare_group_prefix(window_key_tuple const& key,
                                          window_key_tuple const& group_key)
{
  for (std::size_t i = 0; i < group_key.size(); ++i) {
    auto const cmp = compare_window_key_value(
      key.at(i), group_key[i], cudf::order::ASCENDING, cudf::null_order::BEFORE);
    if (cmp != std::strong_ordering::equal) { return cmp; }
  }
  return std::strong_ordering::equal;
}

bool has_group_prefix(window_key_tuple const& key, window_key_tuple const& group_key)
{
  return compare_group_prefix(key, group_key) == std::strong_ordering::equal;
}

window_key_tuple with_order_value(window_key_tuple group_key, window_key_value order_val)
{
  group_key.push_back(std::move(order_val));
  return group_key;
}

struct outward_rows {
  bool needed = false;
  std::optional<__int128_t> limit;  // nullopt means unbounded
};

outward_rows rows_needed_on_side(frame_bound const& bound, bool is_preceding)
{
  if (std::holds_alternative<frame_unbounded>(bound)) { return {true, std::nullopt}; }
  if (auto const* off = std::get_if<frame_row_offset>(&bound);
      off && off->preceding == is_preceding && off->rows > 0) {
    return {true, static_cast<__int128_t>(off->rows)};
  }
  return {};
}

void plan_rows_side(std::span<window_range_descriptor const> descriptors,
                    std::size_t primary_index,
                    window_key_tuple const& group_key,
                    frame_bound const& bound,
                    bool is_preceding,
                    std::vector<window_slice_request>& out)
{
  auto [needed, remaining] = rows_needed_on_side(bound, is_preceding);
  if (!needed) { return; }

  auto const step_batch = [&](std::size_t b) -> bool {
    if (remaining && *remaining <= 0) { return false; }
    auto const& desc     = descriptors[b];
    auto const& near_key = is_preceding ? desc.last_key : desc.first_key;
    auto const& far_key  = is_preceding ? desc.first_key : desc.last_key;
    if (!has_group_prefix(near_key, group_key)) { return false; }
    if (!has_group_prefix(far_key, group_key)) {
      std::optional<cudf::size_type> cap;
      if (remaining) {
        cap = static_cast<cudf::size_type>(
          std::min<__int128_t>(*remaining, static_cast<__int128_t>(desc.rows)));
      }
      out.emplace_back(b, window_slice_request::group_boundary{group_key, is_preceding, cap});
      return false;
    }
    if (!remaining || *remaining >= desc.rows) {
      out.emplace_back(b, window_slice_request::whole_batch{});
      if (remaining) { *remaining -= desc.rows; }
      return true;
    }
    auto const take  = static_cast<cudf::size_type>(*remaining);
    auto const slice = is_preceding
                         ? window_slice_request::row_subrange{desc.rows - take, desc.rows}
                         : window_slice_request::row_subrange{0, take};
    out.emplace_back(b, slice);
    return false;
  };

  if (is_preceding) {
    for (std::size_t b = primary_index; b-- > 0 && step_batch(b);) {}
  } else {
    for (std::size_t b = primary_index + 1; b < descriptors.size() && step_batch(b); ++b) {}
  }
}

void add_key_interval_requests(std::span<window_range_descriptor const> descriptors,
                               window_key_spec const& spec,
                               std::size_t b_begin,
                               std::size_t b_end,
                               window_key_tuple const& group_key,
                               std::optional<window_key_tuple> const& lower,
                               std::optional<window_key_tuple> const& upper,
                               std::vector<window_slice_request>& out)
{
  if (lower && upper && compare_window_keys(spec, *lower, *upper) > 0) { return; }
  for (std::size_t b = b_begin; b < b_end; ++b) {
    auto const& desc = descriptors[b];
    if (compare_group_prefix(desc.last_key, group_key) < 0 ||
        compare_group_prefix(desc.first_key, group_key) > 0) {
      continue;
    }
    if (lower && compare_window_keys(spec, desc.last_key, *lower) < 0) { continue; }
    if (upper && compare_window_keys(spec, desc.first_key, *upper) > 0) { continue; }
    bool const starts_inside = lower ? compare_window_keys(spec, desc.first_key, *lower) >= 0
                                     : has_group_prefix(desc.first_key, group_key);
    bool const ends_inside   = upper ? compare_window_keys(spec, desc.last_key, *upper) <= 0
                                     : has_group_prefix(desc.last_key, group_key);
    if (starts_inside && ends_inside) {
      out.emplace_back(b, window_slice_request::whole_batch{});
    } else {
      out.emplace_back(b, window_slice_request::key_range{group_key, lower, upper});
    }
  }
}

void plan_offset_range_side(std::span<window_range_descriptor const> descriptors,
                            window_key_spec const& spec,
                            std::size_t primary_index,
                            window_key_tuple const& near_group,
                            bool single_group,
                            framed_window_plan::offset_range_frame const& range,
                            bool is_preceding,
                            std::vector<window_slice_request>& out)
{
  using kind             = framed_window_plan::range_endpoint::kind;
  auto const b_begin     = is_preceding ? std::size_t{0} : primary_index + 1;
  auto const b_end       = is_preceding ? primary_index : descriptors.size();
  auto const& cursor     = descriptors[primary_index];
  auto const& near_val   = is_preceding ? cursor.first_key.back() : cursor.last_key.back();
  auto const& far_val    = is_preceding ? cursor.last_key.back() : cursor.first_key.back();
  auto const& outward_ep = is_preceding ? range.start : range.end;
  auto const& inward_ep  = is_preceding ? range.end : range.start;

  if (near_val.is_null()) {
    if (outward_ep.type == kind::unbounded && !range.clamp_reversed) {
      add_key_interval_requests(
        descriptors, spec, b_begin, b_end, near_group, std::nullopt, std::nullopt, out);
    } else {
      auto const nk = with_order_value(near_group, {range.key_type, std::monostate{}});
      add_key_interval_requests(descriptors, spec, b_begin, b_end, near_group, nk, nk, out);
    }
    return;
  }
  if (range.clamp_reversed) {
    if (near_val.is_temporal_infinity()) {
      auto const ik = with_order_value(near_group, near_val);
      add_key_interval_requests(descriptors, spec, b_begin, b_end, near_group, ik, ik, out);
    }
    return;
  }

  auto const dir = spec.order.directions.at(0);
  std::optional<window_key_tuple> outward_bound;
  if (outward_ep.type != kind::unbounded) {
    auto val = offset_range_endpoint_value(near_val, outward_ep, /*is_start=*/is_preceding, dir);
    if (!val) { return; }
    outward_bound = with_order_value(near_group, std::move(*val));
  }

  std::optional<window_key_tuple> inward_bound;
  if (single_group && !far_val.is_null() && inward_ep.type != kind::unbounded) {
    if (auto val =
          offset_range_endpoint_value(far_val, inward_ep, /*is_start=*/!is_preceding, dir)) {
      inward_bound = with_order_value(near_group, std::move(*val));
    } else if (near_val.is_temporal_infinity()) {
      inward_bound = with_order_value(near_group, near_val);
    } else {
      if (outward_ep.type == kind::unbounded) {
        auto const nk = with_order_value(near_group, {range.key_type, std::monostate{}});
        add_key_interval_requests(descriptors, spec, b_begin, b_end, near_group, nk, nk, out);
      }
      return;
    }
  }

  auto const& lo = is_preceding ? outward_bound : inward_bound;
  auto const& hi = is_preceding ? inward_bound : outward_bound;
  add_key_interval_requests(descriptors, spec, b_begin, b_end, near_group, lo, hi, out);
}

cudf::size_type device_bound(cudf::table_view haystack_keys,
                             std::span<window_key_value const> needle_key,
                             std::vector<cudf::order> const& orders,
                             std::vector<cudf::null_order> const& nulls,
                             bool upper,
                             ::cuda::stream_ref stream,
                             ::cuda::mr::device_resource_ref mr)
{
  auto const needle = make_key_needle_table(needle_key, stream, mr);
  auto const col    = upper
                        ? cudf::upper_bound(haystack_keys, needle->view(), orders, nulls, stream, mr)
                        : cudf::lower_bound(haystack_keys, needle->view(), orders, nulls, stream, mr);
  auto const elem   = cudf::get_element(col->view(), 0, stream, mr);
  return static_cast<cudf::numeric_scalar<cudf::size_type> const&>(*elem).value(stream);
}

}  // namespace

std::optional<window_key_value> offset_range_endpoint_value(
  window_key_value const& order_key,
  framed_window_plan::range_endpoint const& endpoint,
  bool is_start,
  cudf::order direction)
{
  using kind = framed_window_plan::range_endpoint::kind;
  if (endpoint.type == kind::unbounded) {
    throw std::invalid_argument("Unbounded RANGE endpoint has no finite key value");
  }
  if (order_key.is_null() || order_key.is_temporal_infinity() ||
      endpoint.type == kind::current_row || endpoint.delta == 0) {
    return order_key;
  }
  auto const [lo, hi] = key_type_limits(order_key.type);
  auto const current  = std::get<__int128_t>(order_key.value);
  bool const preceding_in_sort =
    (is_start && endpoint.delta > 0) || (!is_start && endpoint.delta < 0);
  auto const magnitude = endpoint.delta < 0 ? -endpoint.delta : endpoint.delta;
  bool const subtract  = preceding_in_sort == (direction == cudf::order::ASCENDING);
  if (subtract) {
    if (current < lo + magnitude) {
      if (endpoint.delta < 0) { return std::nullopt; }
      return window_key_value{order_key.type, lo};
    }
    return window_key_value{order_key.type, current - magnitude};
  }
  if (current > hi - magnitude) {
    if (endpoint.delta < 0) { return std::nullopt; }
    return window_key_value{order_key.type, hi};
  }
  return window_key_value{order_key.type, current + magnitude};
}

void window_range_index::record(window_range_descriptor descriptor)
{
  if (descriptor.rows <= 0) {
    throw std::invalid_argument("Window range descriptor must represent a non-empty range");
  }
  std::lock_guard<std::mutex> lock(_mutex);
  if (_is_finalized) {
    throw std::logic_error("Cannot record into a finalized window range index");
  }
  _pending[descriptor.position] = std::move(descriptor);
}

void window_range_index::finalize()
{
  std::lock_guard<std::mutex> lock(_mutex);
  if (_is_finalized) { return; }
  _finalized.clear();
  _finalized.reserve(_pending.size());
  for (auto& [pos, desc] : _pending) {
    _finalized.push_back(std::move(desc));
  }
  _pending.clear();
  _is_finalized = true;
}

bool window_range_index::is_finalized() const noexcept
{
  std::lock_guard<std::mutex> lock(_mutex);
  return _is_finalized;
}

std::span<window_range_descriptor const> window_range_index::descriptors() const
{
  std::lock_guard<std::mutex> lock(_mutex);
  if (!_is_finalized) {
    throw std::logic_error("Window range index descriptors read before finalization");
  }
  return _finalized;
}

std::vector<window_slice_request> plan_primary_ghost_requests(
  std::span<window_range_descriptor const> descriptors,
  std::size_t primary_index,
  framed_window_plan const& plan)
{
  if (primary_index >= descriptors.size() || descriptors[primary_index].rows <= 0) {
    throw std::invalid_argument("Window ghost planning requires a valid non-empty primary range");
  }
  window_key_spec const spec{plan.group_columns, plan.order};
  auto const& cursor      = descriptors[primary_index];
  auto const g_first      = group_prefix(cursor.first_key, spec.group_count());
  auto const g_last       = group_prefix(cursor.last_key, spec.group_count());
  bool const single_group = same_window_group(spec, cursor.first_key, cursor.last_key);
  std::size_t const n     = descriptors.size();

  std::vector<window_slice_request> requests;
  for (auto const& frame : plan.frames) {
    std::visit(
      overloaded{
        [](framed_window_plan::empty_frame const&) {},
        [&](framed_window_plan::rows_frame const&) {
          plan_rows_side(
            descriptors, primary_index, g_first, frame.definition.start, true, requests);
          plan_rows_side(descriptors, primary_index, g_last, frame.definition.end, false, requests);
        },
        [&](framed_window_plan::peer_range_frame const& peer) {
          using kind = framed_window_plan::range_endpoint::kind;
          auto const pre =
            peer.start.type == kind::unbounded ? std::nullopt : std::optional{cursor.first_key};
          auto const post =
            peer.end.type == kind::unbounded ? std::nullopt : std::optional{cursor.last_key};
          add_key_interval_requests(
            descriptors, spec, 0, primary_index, g_first, pre, pre, requests);
          add_key_interval_requests(
            descriptors, spec, primary_index + 1, n, g_last, post, post, requests);
        },
        [&](framed_window_plan::offset_range_frame const& range) {
          plan_offset_range_side(
            descriptors, spec, primary_index, g_first, single_group, range, true, requests);
          plan_offset_range_side(
            descriptors, spec, primary_index, g_last, single_group, range, false, requests);
        },
      },
      frame.strategy);
  }
  return requests;
}

std::vector<std::vector<window_target_slice_plan>> build_source_ghost_plans(
  std::span<window_range_descriptor const> descriptors, framed_window_plan const& plan)
{
  std::vector<std::vector<window_target_slice_plan>> by_source(descriptors.size());
  for (std::size_t p = 0; p < descriptors.size(); ++p) {
    for (auto& req : plan_primary_ghost_requests(descriptors, p, plan)) {
      auto& targets = by_source.at(req.source_batch);
      if (targets.empty() || targets.back().target_primary != p) { targets.push_back({p, {}}); }
      targets.back().requests.push_back(std::move(req.kind));
    }
  }
  return by_source;
}

std::vector<std::pair<cudf::size_type, cudf::size_type>> resolve_batch_slices_on_device(
  window_range_descriptor const& source_desc,
  std::span<window_slice_request::kind_t const> requests,
  framed_window_plan const& plan,
  cudf::table_view active_batch_table,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr)
{
  if (static_cast<std::size_t>(active_batch_table.num_columns()) != plan.input_columns.size()) {
    throw std::invalid_argument("Window slice resolution table width differs from plan");
  }
  auto const num_rows = active_batch_table.num_rows();
  if (requests.empty() || num_rows <= 0) { return {}; }
  for (auto const& kind : requests) {
    if (std::holds_alternative<window_slice_request::whole_batch>(kind)) { return {{0, num_rows}}; }
  }

  window_key_spec const spec{plan.group_columns, plan.order};
  auto const full_cols = spec.columns();
  std::vector<cudf::order> full_orders;
  std::vector<cudf::null_order> full_nulls;
  full_orders.reserve(spec.size());
  full_nulls.reserve(spec.size());
  for (std::size_t i = 0; i < spec.size(); ++i) {
    full_orders.push_back(spec.direction_at(i));
    full_nulls.push_back(spec.nulls_at(i));
  }
  std::vector<cudf::order> const group_orders(spec.group_count(), cudf::order::ASCENDING);
  std::vector<cudf::null_order> const group_nulls(spec.group_count(), cudf::null_order::BEFORE);

  std::vector<std::pair<cudf::size_type, cudf::size_type>> intervals;
  intervals.reserve(requests.size());

  for (auto const& kind : requests) {
    std::visit(
      overloaded{
        [](window_slice_request::whole_batch const&) {},
        [&](window_slice_request::row_subrange const& sub) {
          intervals.emplace_back(sub.begin_row, sub.end_row);
        },
        [&](window_slice_request::group_boundary const& gb) {
          auto const group_view = active_batch_table.select(spec.group_columns);
          if (gb.suffix) {
            auto lb = gb.group_key.empty()
                        ? 0
                        : device_bound(
                            group_view, gb.group_key, group_orders, group_nulls, false, stream, mr);
            if (gb.max_rows && num_rows - lb > *gb.max_rows) { lb = num_rows - *gb.max_rows; }
            intervals.emplace_back(lb, num_rows);
          } else {
            auto ub = gb.group_key.empty()
                        ? num_rows
                        : device_bound(
                            group_view, gb.group_key, group_orders, group_nulls, true, stream, mr);
            if (gb.max_rows && ub > *gb.max_rows) { ub = *gb.max_rows; }
            intervals.emplace_back(0, ub);
          }
        },
        [&](window_slice_request::key_range const& kr) {
          auto const full_view  = active_batch_table.select(full_cols);
          auto const group_view = active_batch_table.select(spec.group_columns);
          cudf::size_type lo    = 0;
          if (kr.lower) {
            if (compare_window_keys(spec, source_desc.first_key, *kr.lower) < 0) {
              lo = device_bound(full_view, *kr.lower, full_orders, full_nulls, false, stream, mr);
            }
          } else if (!kr.group_key.empty() &&
                     !has_group_prefix(source_desc.first_key, kr.group_key)) {
            lo =
              device_bound(group_view, kr.group_key, group_orders, group_nulls, false, stream, mr);
          }

          cudf::size_type hi = num_rows;
          if (kr.upper) {
            if (compare_window_keys(spec, source_desc.last_key, *kr.upper) > 0) {
              hi = device_bound(full_view, *kr.upper, full_orders, full_nulls, true, stream, mr);
            }
          } else if (!kr.group_key.empty() &&
                     !has_group_prefix(source_desc.last_key, kr.group_key)) {
            hi =
              device_bound(group_view, kr.group_key, group_orders, group_nulls, true, stream, mr);
          }
          intervals.emplace_back(lo, hi);
        },
      },
      kind);
  }

  intervals.erase(
    std::remove_if(
      intervals.begin(), intervals.end(), [](auto const& iv) { return iv.second <= iv.first; }),
    intervals.end());
  if (intervals.empty()) { return {}; }
  std::sort(intervals.begin(), intervals.end());

  std::vector<std::pair<cudf::size_type, cudf::size_type>> merged;
  merged.push_back(intervals.front());
  for (std::size_t i = 1; i < intervals.size(); ++i) {
    if (intervals[i].first <= merged.back().second) {
      merged.back().second = std::max(merged.back().second, intervals[i].second);
    } else {
      merged.push_back(intervals[i]);
    }
  }
  return merged;
}

}  // namespace sirius::op
