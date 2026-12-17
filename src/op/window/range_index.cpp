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

#include "op/window/range_cut.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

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

bool window_nulls_first(cudf::order direction, cudf::null_order nulls)
{
  return (nulls == cudf::null_order::BEFORE) == (direction == cudf::order::ASCENDING);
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
  auto const dir   = spec.order.directions.at(0);
  auto const nulls = spec.order.nulls.at(0);
  if (range.clamp_reversed) {
    auto const domain = describe_window_range_cut(
      near_val.type, 0, window_endpoint_side::suffix, dir, nulls, range.start.normalized_temporal);
    if (domain.is_infinity(std::get<__int128_t>(near_val.value))) {
      auto const ik = with_order_value(near_group, near_val);
      add_key_interval_requests(descriptors, spec, b_begin, b_end, near_group, ik, ik, out);
    }
    return;
  }

  auto const closed_bound = [&](window_key_value const& key,
                                auto const& ep,
                                bool start) -> std::optional<window_key_tuple> {
    auto const side = start ? window_endpoint_side::suffix : window_endpoint_side::prefix;
    auto const shift =
      describe_window_range_cut(key.type, ep.delta, side, dir, nulls, ep.normalized_temporal);
    auto const cut = shift.cut(std::get<__int128_t>(key.value), true);
    if (cut.after == shift.prefix) { return with_order_value(near_group, {key.type, cut.key}); }

    // Convert an open cut to a closed ghost envelope at the next representable
    // key in the admitted interval. Numeric extrema may only leave NULL peers.
    auto const [lo, hi]  = key_type_limits(key.type);
    bool const increment = start == shift.ascending;
    if (cut.key == (increment ? hi : lo)) {
      if (start == shift.nulls_first) { return std::nullopt; }
      return with_order_value(near_group, {key.type});
    }
    return with_order_value(near_group, {key.type, cut.key + (increment ? 1 : -1)});
  };
  std::optional<window_key_tuple> outward_bound;
  if (outward_ep.type != kind::unbounded) {
    outward_bound = closed_bound(near_val, outward_ep, is_preceding);
    if (!outward_bound) { return; }
  }

  std::optional<window_key_tuple> inward_bound;
  if (single_group && !far_val.is_null() && inward_ep.type != kind::unbounded) {
    inward_bound = closed_bound(far_val, inward_ep, !is_preceding);
    if (!inward_bound) { return; }
  }

  auto const& lo = is_preceding ? outward_bound : inward_bound;
  auto const& hi = is_preceding ? inward_bound : outward_bound;
  add_key_interval_requests(descriptors, spec, b_begin, b_end, near_group, lo, hi, out);
}

cudf::size_type device_bound(cudf::table_view const& haystack_keys,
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

range_displacement<__int128_t> describe_window_range_cut(cudf::data_type type,
                                                         __int128_t delta,
                                                         window_endpoint_side side,
                                                         cudf::order direction,
                                                         cudf::null_order nulls,
                                                         bool normalized_temporal)
{
  auto const [lo, hi] = key_type_limits(type);
  if (delta < -hi || delta > hi) {
    throw std::invalid_argument("RANGE offset does not fit the key type");
  }
  auto const temporal = cudf::is_timestamp(type);
  if (normalized_temporal && !temporal) {
    throw std::invalid_argument("Temporal RANGE normalization requires a temporal key");
  }
  auto const shift             = window_range_signed_shift(delta, side, direction);
  auto const negative_infinity = normalized_temporal ? lo : -hi;
  auto const edge              = shift < 0 ? (temporal ? negative_infinity : lo) : hi;
  auto const finite = !temporal ? edge : shift >= 0 ? hi - 1 : normalized_temporal ? lo : -hi + 1;
  return {shift,
          finite - shift,
          edge,
          hi,
          temporal,
          normalized_temporal,
          direction == cudf::order::ASCENDING,
          window_nulls_first(direction, nulls),
          side == window_endpoint_side::prefix};
}

void validate_window_range_order(cudf::column_view const& order,
                                 ::cuda::stream_ref stream,
                                 rmm::device_async_resource_ref mr)
{
  if (!cudf::is_timestamp(order.type())) { return; }
  auto const minimum = key_type_limits(order.type()).first;
  auto const key     = make_window_key_scalar({order.type(), minimum}, stream, mr);
  if (cudf::contains(order, *key, stream)) {
    throw std::runtime_error("Offset RANGE order contains the minimum temporal carrier");
  }
}

window_fragment_index index_window_fragments(std::span<window_range_descriptor const> ranges,
                                             window_key_spec const& spec)
{
  window_fragment_index result;
  result.batches.reserve(ranges.size());
  bool crosses_left = false;
  for (std::size_t b = 0; b < ranges.size(); ++b) {
    auto const& range = ranges[b];
    bool const crosses_right =
      b + 1 < ranges.size() && same_window_group(spec, range.last_key, ranges[b + 1].first_key);
    auto const first     = result.fragments.size();
    auto contained_begin = cudf::size_type{0};
    auto contained_end   = range.rows;
    auto const one_group = range.boundary_states.first_group_end == range.rows;
    if (one_group && (crosses_left || crosses_right)) {
      result.fragments.push_back(
        {b, 0, range.rows, range.first_key.back(), range.last_key.back(), 0, 0});
      contained_end = 0;
    } else {
      if (crosses_left) {
        contained_begin = range.boundary_states.first_group_end;
        result.fragments.push_back({b,
                                    0,
                                    contained_begin,
                                    range.first_key.back(),
                                    range.inner_order_keys.value().first,
                                    0,
                                    0});
      }
      if (crosses_right) {
        contained_end = range.boundary_states.last_group_begin;
        result.fragments.push_back({b,
                                    contained_end,
                                    range.rows,
                                    range.inner_order_keys.value().second,
                                    range.last_key.back(),
                                    0,
                                    0});
      }
    }
    result.batches.push_back({contained_begin, contained_end, first, result.fragments.size()});
    crosses_left = crosses_right;
  }

  for (std::size_t first = 0; first < result.fragments.size();) {
    auto end = first + 1;
    for (; end < result.fragments.size(); ++end) {
      auto const& left  = result.fragments[end - 1];
      auto const& right = result.fragments[end];
      if (left.batch + 1 != right.batch || left.end != ranges[left.batch].rows ||
          right.begin != 0 ||
          !same_window_group(spec, ranges[left.batch].last_key, ranges[right.batch].first_key)) {
        break;
      }
    }
    for (auto i = first; i < end; ++i) {
      result.fragments[i].sequence_begin = first;
      result.fragments[i].sequence_end   = end;
    }
    first = end;
  }
  return result;
}

window_range_fragment const* window_fragment_at(window_fragment_index const& index,
                                                std::size_t batch,
                                                cudf::size_type row)
{
  auto const& spans = index.batches.at(batch);
  for (auto i = spans.fragment_begin; i < spans.fragment_end; ++i) {
    auto const& fragment = index.fragments[i];
    if (fragment.begin <= row && row < fragment.end) { return &fragment; }
  }
  return nullptr;
}

window_range_request_domain decode_window_range_domain(
  std::span<window_range_descriptor const> ranges,
  window_fragment_index const& index,
  std::size_t source,
  std::size_t owner,
  cudf::size_type source_begin)
{
  if (source >= ranges.size() || owner >= ranges.size()) {
    throw std::invalid_argument("Window RANGE batch index out of bounds");
  }
  auto const* requester = window_fragment_at(index, source, source_begin);
  auto const owner_edge = source == owner  ? source_begin
                          : source < owner ? 0
                                           : ranges[owner].rows - 1;
  auto const* target    = window_fragment_at(index, owner, owner_edge);
  if (!requester || !target || requester->sequence_begin != target->sequence_begin) {
    throw std::invalid_argument("Window RANGE request outside its crossing group");
  }
  return {*requester, *target, source == owner};
}

cudf::size_type dense_window_range_request_rows(window_range_request_domain const& domain,
                                                cudf::size_type source_begin,
                                                cudf::table_view const& payload,
                                                ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr)
{
  if (payload.num_columns() != 1) {
    throw std::invalid_argument("Dense window RANGE request requires one column");
  }
  auto const column = payload.column(0);
  auto count        = column.size();
  if (domain.self) {
    if (count != 1 || column.type().id() != cudf::type_id::INT32 || column.has_nulls()) {
      throw std::invalid_argument("Invalid same-batch RANGE interval length");
    }
    auto const length = cudf::get_element(column, 0, stream, mr);
    count = static_cast<cudf::numeric_scalar<cudf::size_type> const&>(*length).value(stream);
  } else if (column.type() != domain.source.first_order.type) {
    throw std::invalid_argument("Invalid dense RANGE order keys");
  }
  if (count <= 0 || source_begin < domain.source.begin || source_begin >= domain.source.end ||
      count > domain.source.end - source_begin) {
    throw std::invalid_argument("Window RANGE request extends beyond its source fragment");
  }
  return count;
}

std::pair<std::span<window_range_fragment const>, std::size_t> prune_window_range_owners(
  window_fragment_index const& index,
  window_range_fragment const& source,
  window_key_spec const& spec,
  framed_window_plan::range_endpoint const& endpoint,
  window_endpoint_side side)
{
  auto const direction = spec.order.directions.front();
  auto const nulls     = spec.order.nulls.front();
  auto const displacement = describe_window_range_cut(
    source.first_order.type, endpoint.delta, side, direction, nulls, endpoint.normalized_temporal);
  auto const sequence = std::span{index.fragments}.subspan(
    source.sequence_begin, source.sequence_end - source.sequence_begin);
  auto const value = [](window_key_value const& key) {
    return key.is_null() ? __int128_t{0} : std::get<__int128_t>(key.value);
  };
  std::size_t host_comparisons = 0;
  auto const reachable         = [&](window_key_value const& key) {
    auto const cut = displacement.cut(value(key), !key.is_null());
    return std::partition_point(sequence.begin(), sequence.end(), [&](auto const& fragment) {
      auto const& edge = displacement.prefix ? fragment.first_order : fragment.last_order;
      ++host_comparisons;
      return displacement.row_before_cut(value(edge), !edge.is_null(), cut);
    });
  };
  auto begin = reachable(source.first_order);
  auto end   = reachable(source.last_order);
  if (displacement.prefix ? end == sequence.begin() : begin == sequence.end()) {
    return {{}, host_comparisons};
  }
  if (displacement.prefix) {
    if (begin != sequence.begin()) { --begin; }
  } else if (end != sequence.end()) {
    ++end;
  }
  return {std::span<window_range_fragment const>{begin, end}, host_comparisons};
}

window_ordered_range_route make_window_ordered_range_route(
  window_fragment_index const& index,
  window_range_fragment const& source,
  window_key_spec const& spec,
  framed_window_plan::range_endpoint const& endpoint,
  window_endpoint_side side,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  auto const [owners, host_comparisons] =
    prune_window_range_owners(index, source, spec, endpoint, side);
  if (owners.empty()) { return {owners, nullptr, endpoint, host_comparisons}; }
  std::vector<window_key_value const*> edges;
  edges.reserve(owners.size());
  for (auto const& owner : owners) {
    edges.push_back(side == window_endpoint_side::prefix ? &owner.first_order : &owner.last_order);
  }
  return {owners, make_window_key_column(edges, stream, mr), endpoint, host_comparisons};
}

std::vector<window_owner_requests> slice_window_range_requests(
  cudf::column_view const& order_keys,
  window_ordered_range_route const& route,
  std::size_t source,
  cudf::order direction,
  cudf::null_order nulls,
  window_endpoint_side side,
  cudf::size_type primary_offset,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  if (route.owners.empty()) { return {}; }
  auto const displacement = describe_window_range_cut(order_keys.type(),
                                                      route.endpoint.delta,
                                                      side,
                                                      direction,
                                                      nulls,
                                                      route.endpoint.normalized_temporal);
  auto const cuts =
    search_window_owner_edges(order_keys, route.bounds->view(), displacement, stream, mr);
  std::vector<cudf::size_type> offsets(cuts->size());
  CUDF_CUDA_TRY(cudaMemcpyAsync(offsets.data(),
                                cuts->view().data<cudf::size_type>(),
                                offsets.size() * sizeof(cudf::size_type),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  stream.sync();
  std::vector<window_owner_requests> requests;
  for (std::size_t i = 0; i < offsets.size(); ++i) {
    auto const begin = displacement.prefix ? offsets[i] : (i == 0 ? 0 : offsets[i - 1]);
    auto const end   = !displacement.prefix
                         ? offsets[i]
                         : (i + 1 == offsets.size() ? order_keys.size() : offsets[i + 1]);
    if (begin == end) { continue; }
    auto const owner = route.owners[i].batch;
    std::vector<std::unique_ptr<cudf::column>> columns;
    if (source == owner) {
      cudf::numeric_scalar<cudf::size_type> const length(end - begin, true, stream, mr);
      columns.push_back(cudf::make_column_from_scalar(length, 1, stream, mr));
    } else {
      auto const keys = cudf::slice(order_keys, {begin, end}, stream).front();
      columns.push_back(std::make_unique<cudf::column>(keys, stream, mr));
    }
    requests.push_back(
      {owner, std::make_unique<cudf::table>(std::move(columns)), primary_offset + begin});
  }
  return requests;
}

std::vector<window_ordinal_range> index_window_ordinals(
  std::span<window_range_descriptor const> ranges, window_key_spec const& spec)
{
  std::vector<window_ordinal_range> result(ranges.size());
  std::int64_t position = 0;
  for (std::size_t b = 0; b < ranges.size(); ++b) {
    auto const& range = ranges[b];
    if (range.rows > std::numeric_limits<std::int64_t>::max() - position) {
      throw std::overflow_error("Window ordinal exceeds INT64");
    }
    result[b].first_row = position;
    position += range.rows;
    if (b != 0 && same_window_group(spec, ranges[b - 1].last_key, range.first_key)) {
      auto const& previous = ranges[b - 1];
      auto const preceding = previous.rows - previous.boundary_states.last_group_begin;
      result[b].preceding_group_rows =
        preceding + (previous.boundary_states.first_group_end == previous.rows
                       ? result[b - 1].preceding_group_rows
                       : 0);
    }
  }
  for (std::size_t b = ranges.size(); b-- > 1;) {
    auto const& next = ranges[b];
    if (same_window_group(spec, ranges[b - 1].last_key, next.first_key)) {
      auto const following = next.boundary_states.first_group_end;
      result[b - 1].following_group_rows =
        following + (following == next.rows ? result[b].following_group_rows : 0);
    }
  }
  return result;
}

std::vector<window_ordinal_request> route_window_rows(
  std::span<window_ordinal_range const> index,
  std::size_t primary,
  std::span<cudf::size_type const> group_offsets,
  cudf::size_type begin,
  cudf::size_type end,
  frame_row_offset offset,
  window_endpoint_side side)
{
  auto const& range = index[primary];
  auto const shift  = static_cast<__int128_t>(offset.rows) * (offset.preceding ? -1 : 1);
  std::vector<window_ordinal_request> requests;
  auto const owner_of = [&](std::int64_t ordinal) {
    auto const after =
      std::upper_bound(index.begin(), index.end(), ordinal, [](auto row, auto const& b) {
        return row < b.first_row;
      });
    return static_cast<std::size_t>(after - index.begin() - 1);
  };
  auto const emit = [&](std::size_t owner,
                        __int128_t first,
                        __int128_t last,
                        std::int64_t endpoint,
                        cudf::size_type step) {
    if (first == last) { return; }
    requests.push_back({owner,
                        static_cast<cudf::size_type>(endpoint - index[owner].first_row),
                        static_cast<cudf::size_type>(first - range.first_row),
                        static_cast<cudf::size_type>(last - first),
                        step});
  };
  auto group = std::upper_bound(group_offsets.begin(), group_offsets.end(), begin) - 1;
  while (*group < end) {
    auto const local_first = *group++;
    auto const local_end   = *group;
    std::int64_t const group_first =
      range.first_row + local_first - (local_first == 0 ? range.preceding_group_rows : 0);
    std::int64_t const group_end =
      range.first_row + local_end +
      (local_end == group_offsets.back() ? range.following_group_rows : 0);
    __int128_t const first  = range.first_row + std::max(local_first, begin);
    __int128_t const last   = range.first_row + std::min(local_end, end);
    auto const middle_begin = std::clamp(group_first - shift, first, last);
    auto const middle_end   = std::clamp(group_end - shift, first, last);
    if (side == window_endpoint_side::suffix && first < middle_begin) {
      emit(owner_of(group_first), first, middle_begin, group_first, 0);
    }
    if (middle_begin < middle_end) {
      auto owner = owner_of(static_cast<std::int64_t>(middle_begin + shift));
      for (auto row = middle_begin; row < middle_end; ++owner) {
        auto const owner_end = owner + 1 < index.size() ? index[owner + 1].first_row : group_end;
        auto const stop      = std::min(middle_end, owner_end - shift);
        emit(owner, row, stop, static_cast<std::int64_t>(row + shift), 1);
        row = stop;
      }
    }
    if (side == window_endpoint_side::prefix && middle_end < last) {
      emit(owner_of(group_end - 1), middle_end, last, group_end - 1, 0);
    }
  }
  return requests;
}

std::unique_ptr<cudf::column> resolve_shifted_window_range(
  cudf::column_view const& order,
  cudf::column_view const& requester_order,
  window_group_spans const& groups,
  cudf::size_type requester_offset,
  window_order const& key_order,
  framed_window_plan::range_endpoint const& endpoint,
  window_endpoint_side side,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  cudf::size_type owner_offset,
  cudf::size_type* routed_miss)
{
  auto const direction = key_order.directions.front();
  auto const missing   = order.size();
  if (auto fused = try_lookup_shifted_window_group_endpoints(order,
                                                             requester_order,
                                                             groups,
                                                             requester_offset,
                                                             owner_offset,
                                                             missing,
                                                             endpoint.delta,
                                                             direction,
                                                             side,
                                                             stream,
                                                             mr,
                                                             routed_miss)) {
    return fused;
  }
  auto const displacement = describe_window_range_cut(order.type(),
                                                      endpoint.delta,
                                                      side,
                                                      direction,
                                                      key_order.nulls.front(),
                                                      endpoint.normalized_temporal);
  nvtx_scoped_range work{"window_range_typed_cut_lookup",
                         nvtx3::payload{static_cast<std::uint64_t>(requester_order.size())}};
  return lookup_window_range_cuts(order,
                                  requester_order,
                                  groups,
                                  requester_offset,
                                  owner_offset,
                                  missing,
                                  displacement,
                                  stream,
                                  mr,
                                  routed_miss);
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

void window_range_index::finalize(window_key_spec const* fragment_spec)
{
  std::lock_guard<std::mutex> lock(_mutex);
  if (!_is_finalized) {
    _finalized.reserve(_pending.size());
    for (auto& [pos, desc] : _pending) {
      _finalized.push_back(std::move(desc));
    }
    _pending.clear();
    _is_finalized = true;
  }
  if (fragment_spec && !_fragments) {
    _fragments.emplace(index_window_fragments(_finalized, *fragment_spec));
  }
}

window_fragment_index const& window_range_index::fragments() const
{
  std::lock_guard<std::mutex> lock(_mutex);
  if (!_fragments) {
    throw std::logic_error("Window fragments read before RANGE index finalization");
  }
  return *_fragments;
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
  cudf::table_view const& active_batch_table,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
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
