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

#include "cudf/cudf_utils.hpp"

#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace sirius::op {

namespace {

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

std::optional<__int128_t> signed_rows_offset(frame_bound const& bound)
{
  if (std::holds_alternative<frame_unbounded>(bound)) { return std::nullopt; }
  if (std::holds_alternative<frame_current_row>(bound)) { return 0; }
  auto const& offset = std::get<frame_row_offset>(bound);
  return offset.preceding ? -static_cast<__int128_t>(offset.rows)
                          : static_cast<__int128_t>(offset.rows);
}

cudf::size_type device_bound(cudf::table_view haystack_keys,
                             std::span<window_key_value const> needle_key,
                             std::vector<cudf::order> const& orders,
                             std::vector<cudf::null_order> const& nulls,
                             bool upper,
                             ::cuda::stream_ref stream,
                             rmm::device_async_resource_ref mr)
{
  auto const needle = make_key_needle_table(needle_key, stream, mr);
  auto const col    = upper
                        ? cudf::upper_bound(haystack_keys, needle->view(), orders, nulls, stream, mr)
                        : cudf::lower_bound(haystack_keys, needle->view(), orders, nulls, stream, mr);
  auto const elem   = cudf::get_element(col->view(), 0, stream, mr);
  return static_cast<cudf::numeric_scalar<cudf::size_type> const&>(*elem).value(stream);
}

}  // namespace

active_framed_layout make_active_framed_layout(framed_window_plan const& plan,
                                               duckdb::vector<logical_type> const& prepared_types)
{
  std::vector<cudf::size_type> slots;
  auto const add = [&](cudf::size_type slot) {
    if (std::find(slots.begin(), slots.end(), slot) == slots.end()) { slots.push_back(slot); }
  };
  for (auto const s : plan.group_columns) {
    add(s);
  }
  for (auto const s : plan.order.columns) {
    add(s);
  }
  for (auto const s : plan.argument_columns) {
    add(s);
  }
  for (auto const& val : plan.values) {
    add(val.input_column);
  }
  std::sort(slots.begin(), slots.end());

  auto const remap = [&](cudf::size_type slot) {
    auto const it = std::lower_bound(slots.begin(), slots.end(), slot);
    return static_cast<cudf::size_type>(it - slots.begin());
  };

  auto remapped = plan;
  for (auto& s : remapped.group_columns) {
    s = remap(s);
  }
  for (auto& s : remapped.order.columns) {
    s = remap(s);
  }
  for (auto& s : remapped.argument_columns) {
    s = remap(s);
  }
  for (auto& val : remapped.values) {
    val.input_column = remap(val.input_column);
  }

  auto const logical_cols = logical_type_columns(plan);
  std::vector<std::optional<cudf::data_type>> restore_active;
  restore_active.reserve(slots.size());
  for (auto const slot : slots) {
    if (std::find(logical_cols.begin(), logical_cols.end(), slot) != logical_cols.end()) {
      restore_active.push_back(require_cudf_type(prepared_types[static_cast<std::size_t>(slot)]));
    } else {
      restore_active.push_back(std::nullopt);
    }
  }
  return {std::move(slots), std::move(restore_active), std::move(remapped)};
}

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
  if (order_key.is_null() || endpoint.type == kind::current_row || endpoint.delta == 0) {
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
  auto const add = [&](std::size_t b, window_slice_request::kind_t kind) {
    requests.push_back({b, std::move(kind)});
  };

  auto const add_closed_key_interval = [&](std::size_t b_begin,
                                           std::size_t b_end,
                                           window_key_tuple const& group_key,
                                           std::optional<window_key_tuple> const& lower,
                                           std::optional<window_key_tuple> const& upper) {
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
        add(b, window_slice_request::whole_batch{});
      } else {
        add(b, window_slice_request::key_range{group_key, lower, upper});
      }
    }
  };

  for (auto const& frame : plan.frames) {
    if (std::holds_alternative<framed_window_plan::empty_frame>(frame.strategy)) { continue; }

    if (std::holds_alternative<framed_window_plan::rows_frame>(frame.strategy)) {
      auto const start_rel = signed_rows_offset(frame.definition.start);
      auto const end_rel   = signed_rows_offset(frame.definition.end);

      if (!start_rel || *start_rel < 0) {
        std::optional<__int128_t> remaining =
          start_rel ? std::optional<__int128_t>{-*start_rel} : std::nullopt;
        for (std::size_t b = primary_index; b-- > 0;) {
          if (remaining && *remaining <= 0) { break; }
          auto const& desc = descriptors[b];
          if (!has_group_prefix(desc.last_key, g_first)) { break; }
          if (has_group_prefix(desc.first_key, g_first)) {
            if (!remaining || *remaining >= desc.rows) {
              add(b, window_slice_request::whole_batch{});
              if (remaining) { *remaining -= desc.rows; }
            } else {
              auto const take = static_cast<cudf::size_type>(*remaining);
              add(b, window_slice_request::row_subrange{desc.rows - take, desc.rows});
              break;
            }
          } else {
            std::optional<cudf::size_type> cap;
            if (remaining) {
              cap = static_cast<cudf::size_type>(
                std::min<__int128_t>(*remaining, static_cast<__int128_t>(desc.rows)));
            }
            add(b, window_slice_request::group_boundary{g_first, true, cap});
            break;
          }
        }
      }

      if (!end_rel || *end_rel > 0) {
        std::optional<__int128_t> remaining = end_rel;
        for (std::size_t b = primary_index + 1; b < n; ++b) {
          if (remaining && *remaining <= 0) { break; }
          auto const& desc = descriptors[b];
          if (!has_group_prefix(desc.first_key, g_last)) { break; }
          if (has_group_prefix(desc.last_key, g_last)) {
            if (!remaining || *remaining >= desc.rows) {
              add(b, window_slice_request::whole_batch{});
              if (remaining) { *remaining -= desc.rows; }
            } else {
              auto const take = static_cast<cudf::size_type>(*remaining);
              add(b, window_slice_request::row_subrange{0, take});
              break;
            }
          } else {
            std::optional<cudf::size_type> cap;
            if (remaining) {
              cap = static_cast<cudf::size_type>(
                std::min<__int128_t>(*remaining, static_cast<__int128_t>(desc.rows)));
            }
            add(b, window_slice_request::group_boundary{g_last, false, cap});
            break;
          }
        }
      }
      continue;
    }

    if (auto const* peer = std::get_if<framed_window_plan::peer_range_frame>(&frame.strategy)) {
      using kind = framed_window_plan::range_endpoint::kind;
      if (peer->start.type == kind::unbounded) {
        add_closed_key_interval(0, primary_index, g_first, std::nullopt, std::nullopt);
      } else {
        add_closed_key_interval(0, primary_index, g_first, cursor.first_key, cursor.first_key);
      }
      if (peer->end.type == kind::unbounded) {
        add_closed_key_interval(primary_index + 1, n, g_last, std::nullopt, std::nullopt);
      } else {
        add_closed_key_interval(primary_index + 1, n, g_last, cursor.last_key, cursor.last_key);
      }
      continue;
    }

    auto const& range = std::get<framed_window_plan::offset_range_frame>(frame.strategy);
    using kind        = framed_window_plan::range_endpoint::kind;
    auto const dir    = spec.order.directions.at(0);
    auto const [min_rep, max_rep] = key_type_limits(range.key_type);

    auto const with_order = [](window_key_tuple group, window_key_value order_val) {
      group.push_back(std::move(order_val));
      return group;
    };
    auto const null_key = [&](window_key_tuple const& group) {
      return with_order(group, {range.key_type, std::monostate{}});
    };
    auto const first_non_null_key = [&](window_key_tuple const& group) {
      return with_order(group, {range.key_type, dir == cudf::order::ASCENDING ? min_rep : max_rep});
    };
    auto const last_non_null_key = [&](window_key_tuple const& group) {
      return with_order(group, {range.key_type, dir == cudf::order::ASCENDING ? max_rep : min_rep});
    };
    auto const endpoint_key = [&](window_key_tuple const& group,
                                  window_key_value const& k,
                                  framed_window_plan::range_endpoint const& ep,
                                  bool is_start) -> std::optional<window_key_tuple> {
      auto val = offset_range_endpoint_value(k, ep, is_start, dir);
      if (!val) { return std::nullopt; }
      return with_order(group, std::move(*val));
    };

    auto const& k_first   = cursor.first_key.back();
    auto const& k_last    = cursor.last_key.back();
    bool const first_null = k_first.is_null();
    bool const last_null  = k_last.is_null();

    // Preceding reach in `0 .. primary_index` (group `g_first`).
    if (first_null) {
      if (range.start.type == kind::unbounded && !range.clamp_reversed) {
        add_closed_key_interval(0, primary_index, g_first, std::nullopt, std::nullopt);
      } else {
        auto const nk = null_key(g_first);
        add_closed_key_interval(0, primary_index, g_first, nk, nk);
      }
    } else if (!range.clamp_reversed) {
      bool valid = true;
      std::optional<window_key_tuple> lo;
      if (range.start.type != kind::unbounded) {
        lo    = endpoint_key(g_first, k_first, range.start, true);
        valid = lo.has_value();
      }
      std::optional<window_key_tuple> hi = last_non_null_key(g_first);
      if (valid && single_group && !last_null && range.end.type != kind::unbounded) {
        hi    = endpoint_key(g_first, k_last, range.end, false);
        valid = hi.has_value();
      }
      if (valid) { add_closed_key_interval(0, primary_index, g_first, lo, hi); }
    }

    // Following reach in `primary_index + 1 .. n` (group `g_last`).
    if (last_null) {
      if (range.end.type == kind::unbounded && !range.clamp_reversed) {
        add_closed_key_interval(primary_index + 1, n, g_last, std::nullopt, std::nullopt);
      } else {
        auto const nk = null_key(g_last);
        add_closed_key_interval(primary_index + 1, n, g_last, nk, nk);
      }
    } else if (!range.clamp_reversed) {
      bool valid                         = true;
      std::optional<window_key_tuple> lo = first_non_null_key(g_last);
      if (single_group && !first_null && range.start.type != kind::unbounded) {
        lo    = endpoint_key(g_last, k_first, range.start, true);
        valid = lo.has_value();
      }
      std::optional<window_key_tuple> hi;
      if (valid && range.end.type != kind::unbounded) {
        hi    = endpoint_key(g_last, k_last, range.end, false);
        valid = hi.has_value();
      }
      if (valid) { add_closed_key_interval(primary_index + 1, n, g_last, lo, hi); }
    }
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
  cudf::table_view batch_table,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  auto const num_rows = batch_table.num_rows();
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
    if (auto const* sub = std::get_if<window_slice_request::row_subrange>(&kind)) {
      intervals.emplace_back(sub->begin_row, sub->end_row);
    } else if (auto const* gb = std::get_if<window_slice_request::group_boundary>(&kind)) {
      auto const group_view = batch_table.select(spec.group_columns);
      if (gb->suffix) {
        auto lb =
          gb->group_key.empty()
            ? 0
            : device_bound(group_view, gb->group_key, group_orders, group_nulls, false, stream, mr);
        if (gb->max_rows && num_rows - lb > *gb->max_rows) { lb = num_rows - *gb->max_rows; }
        intervals.emplace_back(lb, num_rows);
      } else {
        auto ub =
          gb->group_key.empty()
            ? num_rows
            : device_bound(group_view, gb->group_key, group_orders, group_nulls, true, stream, mr);
        if (gb->max_rows && ub > *gb->max_rows) { ub = *gb->max_rows; }
        intervals.emplace_back(0, ub);
      }
    } else {
      auto const& kr       = std::get<window_slice_request::key_range>(kind);
      auto const full_view = batch_table.select(full_cols);
      cudf::size_type lo   = 0;
      if (kr.lower) {
        if (compare_window_keys(spec, source_desc.first_key, *kr.lower) < 0) {
          lo = device_bound(full_view, *kr.lower, full_orders, full_nulls, false, stream, mr);
        }
      } else if (!kr.group_key.empty() && !has_group_prefix(source_desc.first_key, kr.group_key)) {
        lo = device_bound(batch_table.select(spec.group_columns),
                          kr.group_key,
                          group_orders,
                          group_nulls,
                          false,
                          stream,
                          mr);
      }

      cudf::size_type hi = num_rows;
      if (kr.upper) {
        if (compare_window_keys(spec, source_desc.last_key, *kr.upper) > 0) {
          hi = device_bound(full_view, *kr.upper, full_orders, full_nulls, true, stream, mr);
        }
      } else if (!kr.group_key.empty() && !has_group_prefix(source_desc.last_key, kr.group_key)) {
        hi = device_bound(batch_table.select(spec.group_columns),
                          kr.group_key,
                          group_orders,
                          group_nulls,
                          true,
                          stream,
                          mr);
      }
      intervals.emplace_back(lo, hi);
    }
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
