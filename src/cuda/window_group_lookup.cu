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

#include "op/window/range_cut.hpp"
#include "op/window/range_index.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/row_operator/equality.cuh>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/exec_policy.hpp>

#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/transform.h>

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace sirius::op {

namespace {

// Decimal and temporal columns store their tick representations directly.
template <typename Rep>
struct range_ticks {
  Rep const* data;
  cudf::bitmask_type const* mask;
  cudf::size_type offset;

  explicit range_ticks(cudf::column_view const& column)
    : data(column.data<Rep>()),
      mask(column.has_nulls() ? column.null_mask() : nullptr),
      offset(column.offset())
  {
  }

  __device__ bool valid(cudf::size_type row) const
  { return cudf::bit_value_or(mask, offset + row, true); }

  __device__ Rep value(cudf::size_type row, bool valid) const { return valid ? data[row] : Rep{0}; }
};

template <typename Fun>
decltype(auto) dispatch_range_ticks(cudf::data_type type, Fun&& fun)
{
  using cudf::type_id;
  switch (type.id()) {
    case type_id::INT8: return fun.template operator()<std::int8_t>();
    case type_id::INT16: return fun.template operator()<std::int16_t>();
    case type_id::INT32:
    case type_id::DECIMAL32:
    case type_id::TIMESTAMP_DAYS: return fun.template operator()<std::int32_t>();
    case type_id::INT64:
    case type_id::DECIMAL64:
    case type_id::TIMESTAMP_SECONDS:
    case type_id::TIMESTAMP_MILLISECONDS:
    case type_id::TIMESTAMP_MICROSECONDS:
    case type_id::TIMESTAMP_NANOSECONDS: return fun.template operator()<std::int64_t>();
    case type_id::DECIMAL128: return fun.template operator()<__int128_t>();
    default: throw std::invalid_argument("Unsupported RANGE order key");
  }
}

template <typename Advance>
__device__ cudf::size_type search_cut(cudf::size_type low, cudf::size_type high, Advance advance)
{
  while (low < high) {
    auto const mid = low + (high - low) / 2;
    if (advance(mid)) {
      low = mid + 1;
    } else {
      high = mid;
    }
  }
  return low;
}

struct group_span_lookup {
  cudf::size_type const* labels;
  cudf::size_type const* offsets;
  cudf::size_type group_count;
  cudf::size_type rows;
  cudf::size_type requester_offset;
  cudf::size_type owner_offset;
  cudf::size_type missing_row;
  bool prefix;
  cudf::size_type* routed_miss;

  __device__ cudf::size_type miss() const
  {
    if (!routed_miss) { return missing_row; }
    atomicExch(routed_miss, 1);
    // Keep gathers in bounds. The reply task checks the flag before completing.
    return owner_offset;
  }

  __device__ cudf::size_type group_begin(cudf::size_type row) const
  { return offsets ? offsets[labels[requester_offset + row]] : 0; }

  __device__ cudf::size_type group_end(cudf::size_type row) const
  {
    auto const group = labels ? labels[requester_offset + row] : 0;
    return group + 1 == group_count ? rows : offsets[group + 1];
  }

  template <typename Advance>
  __device__ cudf::size_type search(cudf::size_type row, Advance advance) const
  {
    auto const begin     = group_begin(row);
    auto const end       = group_end(row);
    auto const candidate = search_cut(begin, end, advance) - prefix;
    return candidate < begin || candidate == end ? miss() : owner_offset + candidate;
  }
};

group_span_lookup make_group_span_lookup(window_group_spans const& spans,
                                         cudf::size_type rows,
                                         cudf::size_type requester_offset,
                                         cudf::size_type owner_offset,
                                         cudf::size_type missing_row,
                                         window_endpoint_side side,
                                         cudf::size_type* routed_miss = nullptr)
{
  return {spans.labels ? spans.labels->view().data<cudf::size_type>() : nullptr,
          spans.offsets ? spans.offsets->view().data<cudf::size_type>() : nullptr,
          spans.offsets ? spans.offsets->size() : 1,
          rows,
          requester_offset,
          owner_offset,
          missing_row,
          side == window_endpoint_side::prefix,
          routed_miss};
}

template <typename Rep>
struct lookup_shifted_cut {
  range_ticks<Rep> keys;
  range_ticks<Rep> input;
  range_displacement<Rep> shift;
  group_span_lookup spans;
  cudf::size_type* output;

  __device__ void operator()(cudf::size_type row) const
  {
    auto const valid = input.valid(row);
    auto const cut   = shift.cut(input.value(row, valid), valid);
    output[row]      = spans.search(row, [&](cudf::size_type pos) {
      auto const candidate = keys.valid(pos);
      return shift.row_before_cut(keys.value(pos, candidate), candidate, cut);
    });
  }
};

template <typename Rep>
struct search_owner_edges {
  range_ticks<Rep> requesters;
  range_ticks<Rep> edges;
  range_displacement<Rep> shift;
  cudf::size_type rows;
  cudf::size_type* output;

  __device__ void operator()(cudf::size_type edge) const
  {
    auto const valid = edges.valid(edge);
    auto const key   = edges.value(edge, valid);
    output[edge]     = search_cut(0, rows, [&](cudf::size_type row) {
      auto const requester_valid = requesters.valid(row);
      auto const cut = shift.cut(requesters.value(row, requester_valid), requester_valid);
      return !shift.row_before_cut(key, valid, cut);
    });
  }
};

template <typename Rep>
struct make_range_extents {
  range_ticks<Rep> keys;
  range_displacement<Rep> start;
  range_displacement<Rep> end;
  bool unbounded_start;
  bool unbounded_end;
  group_span_lookup spans;
  cudf::size_type* preceding;
  cudf::size_type* following;

  __device__ void operator()(cudf::size_type row) const
  {
    auto const low   = spans.group_begin(row);
    auto const high  = spans.group_end(row);
    auto const valid = keys.valid(row);
    auto const value = keys.value(row, valid);
    auto const find  = [&](range_displacement<Rep> shift) {
      auto const cut = shift.cut(value, valid);
      return search_cut(low, high, [&](cudf::size_type pos) {
        auto const candidate = keys.valid(pos);
        return shift.row_before_cut(keys.value(pos, candidate), candidate, cut);
      });
    };
    auto const first     = unbounded_start ? low : find(start);
    auto const past_last = unbounded_end ? high : find(end);
    preceding[row]       = row + 1 - first;
    following[row]       = (first < past_last ? past_last : first) - (row + 1);
  }
};

template <typename Key>
std::unique_ptr<cudf::column> lookup_shifted_integer(cudf::column_view const& owner,
                                                     cudf::column_view const& requesters,
                                                     group_span_lookup spans,
                                                     __int128_t delta,
                                                     cudf::order direction,
                                                     ::cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref mr)
{
  constexpr auto min_key = std::numeric_limits<Key>::lowest();
  constexpr auto max_key = std::numeric_limits<Key>::max();
  if (delta < -static_cast<__int128_t>(max_key) || delta > max_key) { return nullptr; }
  bool const ascending = direction == cudf::order::ASCENDING;
  auto const side      = spans.prefix ? window_endpoint_side::prefix : window_endpoint_side::suffix;
  auto const shift     = static_cast<Key>(window_range_signed_shift(delta, side, direction));
  auto const edge      = shift < 0 ? min_key : max_key;
  auto const limit     = static_cast<Key>(edge - shift);
  auto const* keys     = owner.data<Key>();
  auto const* input    = requesters.data<Key>();
  auto result          = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                          requesters.size(),
                                          cudf::mask_state::UNALLOCATED,
                                          stream,
                                          mr);
  nvtx_scoped_range work{"window_range_fused_integer_lookup",
                         nvtx3::payload{static_cast<std::uint64_t>(requesters.size())}};
  auto const indices   = thrust::counting_iterator<cudf::size_type>{0};
  thrust::transform(rmm::exec_policy_nosync(stream, mr),
                    indices,
                    indices + requesters.size(),
                    result->mutable_view().data<cudf::size_type>(),
                    [=, inward = delta < 0] __device__(cudf::size_type row) {
                      auto const value   = input[row];
                      auto const outside = shift < 0 ? value < limit : value > limit;
                      if (outside && inward) { return spans.miss(); }
                      auto const needle = outside ? edge : static_cast<Key>(value + shift);
                      return spans.search(row, [=](cudf::size_type pos) {
                        auto const key = keys[pos];
                        if (spans.prefix) { return ascending ? key <= needle : key >= needle; }
                        return ascending ? key < needle : key > needle;
                      });
                    });
  return result;
}

}  // namespace

window_group_spans make_window_group_spans(cudf::table_view const& group_keys,
                                           ::cuda::stream_ref stream,
                                           rmm::device_async_resource_ref mr)
{
  auto const rows    = group_keys.num_rows();
  auto const indices = thrust::counting_iterator<cudf::size_type>{0};
  auto const type    = cudf::data_type{cudf::type_id::INT32};
  auto labels = cudf::make_numeric_column(type, rows, cudf::mask_state::UNALLOCATED, stream, mr);
  auto* label = labels->mutable_view().data<cudf::size_type>();
  auto policy = rmm::exec_policy_nosync(stream, mr);
  cudf::detail::row::equality::self_comparator const compare(group_keys, stream, mr);
  auto const equal = compare.equal_to<false>(cudf::nullate::YES{});
  // Start at zero. Each change in the adjacent key increments the group label.
  thrust::transform(policy,
                    indices,
                    indices + rows,
                    label,
                    [equal] __device__(cudf::size_type row) -> cudf::size_type {
                      return row != 0 && !equal(row - 1, row);
                    });
  thrust::inclusive_scan(policy, label, label + rows, label);
  cudf::size_type last_label;
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    &last_label, label + rows - 1, sizeof(last_label), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  // Store starts only. The end of the last group is the owner row count.
  auto offsets =
    cudf::make_numeric_column(type, last_label + 1, cudf::mask_state::UNALLOCATED, stream, mr);
  auto* offset = offsets->mutable_view().data<cudf::size_type>();
  thrust::for_each_n(policy, indices, rows, [label, offset] __device__(cudf::size_type row) {
    auto const group = label[row];
    if (row == 0 || label[row - 1] != group) { offset[group] = row; }
  });
  return {std::move(labels), std::move(offsets)};
}

std::unique_ptr<cudf::column> lookup_window_range_cuts(cudf::column_view const& owner,
                                                       cudf::column_view const& requesters,
                                                       window_group_spans const& groups,
                                                       cudf::size_type requester_offset,
                                                       cudf::size_type owner_offset,
                                                       cudf::size_type missing_row,
                                                       range_displacement<__int128_t> displacement,
                                                       ::cuda::stream_ref stream,
                                                       rmm::device_async_resource_ref mr,
                                                       cudf::size_type* routed_miss)
{
  auto const side =
    displacement.prefix ? window_endpoint_side::prefix : window_endpoint_side::suffix;
  auto const spans = make_group_span_lookup(
    groups, owner.size(), requester_offset, owner_offset, missing_row, side, routed_miss);
  auto result     = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                              requesters.size(),
                                              cudf::mask_state::UNALLOCATED,
                                              stream,
                                              mr);
  auto* output    = result->mutable_view().data<cudf::size_type>();
  auto const rows = requesters.size();
  dispatch_range_ticks(owner.type(), [&]<typename Rep>() {
    thrust::for_each_n(rmm::exec_policy_nosync(stream, mr),
                       thrust::counting_iterator<cudf::size_type>{0},
                       rows,
                       lookup_shifted_cut<Rep>{range_ticks<Rep>{owner},
                                               range_ticks<Rep>{requesters},
                                               displacement.as<Rep>(),
                                               spans,
                                               output});
  });
  return result;
}

std::unique_ptr<cudf::column> search_window_owner_edges(cudf::column_view const& requesters,
                                                        cudf::column_view const& edges,
                                                        range_displacement<__int128_t> displacement,
                                                        ::cuda::stream_ref stream,
                                                        rmm::device_async_resource_ref mr)
{
  auto cuts = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, edges.size(), cudf::mask_state::UNALLOCATED, stream, mr);
  auto* output    = cuts->mutable_view().data<cudf::size_type>();
  auto const rows = requesters.size();
  dispatch_range_ticks(edges.type(), [&]<typename Rep>() {
    thrust::for_each_n(rmm::exec_policy_nosync(stream, mr),
                       thrust::counting_iterator<cudf::size_type>{0},
                       edges.size(),
                       search_owner_edges<Rep>{range_ticks<Rep>{requesters},
                                               range_ticks<Rep>{edges},
                                               displacement.as<Rep>(),
                                               rows,
                                               output});
  });
  return cuts;
}

std::pair<std::unique_ptr<cudf::column>, std::unique_ptr<cudf::column>> make_window_range_extents(
  cudf::column_view const& order,
  window_group_spans const& groups,
  framed_window_plan::offset_range_frame const& frame,
  cudf::order direction,
  cudf::null_order nulls,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  using kind      = framed_window_plan::range_endpoint::kind;
  auto const type = cudf::data_type{cudf::type_id::INT32};
  auto preceding =
    cudf::make_numeric_column(type, order.size(), cudf::mask_state::UNALLOCATED, stream, mr);
  auto following =
    cudf::make_numeric_column(type, order.size(), cudf::mask_state::UNALLOCATED, stream, mr);
  auto const start = describe_window_range_cut(order.type(),
                                               frame.start.delta,
                                               window_endpoint_side::suffix,
                                               direction,
                                               nulls,
                                               frame.start.normalized_temporal);
  auto const end   = describe_window_range_cut(order.type(),
                                               frame.end.delta,
                                               window_endpoint_side::prefix,
                                               direction,
                                               nulls,
                                               frame.end.normalized_temporal);
  auto const spans =
    make_group_span_lookup(groups, order.size(), 0, 0, -1, window_endpoint_side::suffix);
  auto* before               = preceding->mutable_view().data<cudf::size_type>();
  auto* after                = following->mutable_view().data<cudf::size_type>();
  auto const unbounded_start = frame.start.type == kind::unbounded;
  auto const unbounded_end   = frame.end.type == kind::unbounded;
  auto const rows            = order.size();
  dispatch_range_ticks(order.type(), [&]<typename Rep>() {
    thrust::for_each_n(rmm::exec_policy_nosync(stream, mr),
                       thrust::counting_iterator<cudf::size_type>{0},
                       rows,
                       make_range_extents<Rep>{range_ticks<Rep>{order},
                                               start.as<Rep>(),
                                               end.as<Rep>(),
                                               unbounded_start,
                                               unbounded_end,
                                               spans,
                                               before,
                                               after});
  });
  return {std::move(preceding), std::move(following)};
}

std::unique_ptr<cudf::column> try_lookup_shifted_window_group_endpoints(
  cudf::column_view const& owner,
  cudf::column_view const& requesters,
  window_group_spans const& groups,
  cudf::size_type requester_offset,
  cudf::size_type owner_offset,
  cudf::size_type missing_row,
  __int128_t delta,
  cudf::order direction,
  window_endpoint_side side,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  cudf::size_type* routed_miss)
{
  if (owner.has_nulls() || requesters.has_nulls() || owner.type() != requesters.type()) {
    return nullptr;
  }
  auto const spans = make_group_span_lookup(
    groups, owner.size(), requester_offset, owner_offset, missing_row, side, routed_miss);
  switch (owner.type().id()) {
    case cudf::type_id::INT32:
      return lookup_shifted_integer<std::int32_t>(
        owner, requesters, spans, delta, direction, stream, mr);
    case cudf::type_id::INT64:
      return lookup_shifted_integer<std::int64_t>(
        owner, requesters, spans, delta, direction, stream, mr);
    default: return nullptr;
  }
}

}  // namespace sirius::op
