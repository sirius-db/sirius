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

#include "memory/size_arithmetic.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/search.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/wrappers/timestamps.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace sirius::op {

std::vector<cudf::size_type> window_key_spec::columns() const
{
  auto result = group_columns;
  result.insert(result.end(), order.columns.begin(), order.columns.end());
  return result;
}

cudf::order window_key_spec::direction_at(std::size_t key_index) const
{
  if (key_index < group_columns.size()) { return cudf::order::ASCENDING; }
  return order.directions.at(key_index - group_columns.size());
}

cudf::null_order window_key_spec::nulls_at(std::size_t key_index) const
{
  if (key_index < group_columns.size()) { return cudf::null_order::BEFORE; }
  return order.nulls.at(key_index - group_columns.size());
}

namespace {

template <typename T>
std::strong_ordering compare_floating(T lhs, T rhs) noexcept
{
  if (std::isnan(lhs)) {
    return std::isnan(rhs) ? std::strong_ordering::equal : std::strong_ordering::greater;
  }
  if (std::isnan(rhs)) { return std::strong_ordering::less; }
  if (lhs < rhs) { return std::strong_ordering::less; }
  if (lhs > rhs) { return std::strong_ordering::greater; }
  return std::strong_ordering::equal;
}

std::strong_ordering compare_strings(std::string const& lhs, std::string const& rhs) noexcept
{
  auto const common = std::min(lhs.size(), rhs.size());
  if (common > 0) {
    auto const cmp = std::memcmp(lhs.data(), rhs.data(), common);
    if (cmp < 0) { return std::strong_ordering::less; }
    if (cmp > 0) { return std::strong_ordering::greater; }
  }
  return lhs.size() <=> rhs.size();
}

std::strong_ordering reverse_ordering(std::strong_ordering ord) noexcept
{
  if (ord == std::strong_ordering::less) { return std::strong_ordering::greater; }
  if (ord == std::strong_ordering::greater) { return std::strong_ordering::less; }
  return std::strong_ordering::equal;
}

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

__int128_t add_saturated(__int128_t value, __int128_t delta, __int128_t hi) noexcept
{
  return value > hi - delta ? hi : value + delta;
}

__int128_t sub_saturated(__int128_t value, __int128_t delta, __int128_t lo) noexcept
{
  return value < lo + delta ? lo : value - delta;
}

template <typename T>
T read_unaligned(void const* base, cudf::size_type index) noexcept
{
  T result{};
  std::memcpy(&result,
              static_cast<std::uint8_t const*>(base) + static_cast<std::size_t>(index) * sizeof(T),
              sizeof(T));
  return result;
}

window_key_value extract_host_key_cell(cudf::column_view col, cudf::size_type row)
{
  auto const idx = col.offset() + row;
  if (col.nullable() && col.null_mask() != nullptr) {
    auto const word = col.null_mask()[idx / 32];
    if ((word & (cudf::bitmask_type{1} << (idx % 32))) == 0) {
      return {col.type(), std::monostate{}};
    }
  }
  using cudf::type_id;
  switch (col.type().id()) {
    case type_id::BOOL8: return {col.type(), read_unaligned<bool>(col.head(), idx)};
    case type_id::INT8:
      return {col.type(), static_cast<__int128_t>(read_unaligned<std::int8_t>(col.head(), idx))};
    case type_id::INT16:
      return {col.type(), static_cast<__int128_t>(read_unaligned<std::int16_t>(col.head(), idx))};
    case type_id::INT32:
    case type_id::DECIMAL32:
    case type_id::TIMESTAMP_DAYS:
      return {col.type(), static_cast<__int128_t>(read_unaligned<std::int32_t>(col.head(), idx))};
    case type_id::INT64:
    case type_id::DECIMAL64:
    case type_id::TIMESTAMP_SECONDS:
    case type_id::TIMESTAMP_MILLISECONDS:
    case type_id::TIMESTAMP_MICROSECONDS:
    case type_id::TIMESTAMP_NANOSECONDS:
      return {col.type(), static_cast<__int128_t>(read_unaligned<std::int64_t>(col.head(), idx))};
    case type_id::UINT8:
      return {col.type(), static_cast<__int128_t>(read_unaligned<std::uint8_t>(col.head(), idx))};
    case type_id::UINT16:
      return {col.type(), static_cast<__int128_t>(read_unaligned<std::uint16_t>(col.head(), idx))};
    case type_id::UINT32:
      return {col.type(), static_cast<__int128_t>(read_unaligned<std::uint32_t>(col.head(), idx))};
    case type_id::UINT64:
      return {col.type(), static_cast<__int128_t>(read_unaligned<std::uint64_t>(col.head(), idx))};
    case type_id::DECIMAL128: return {col.type(), read_unaligned<__int128_t>(col.head(), idx)};
    case type_id::FLOAT32: return {col.type(), read_unaligned<float>(col.head(), idx)};
    case type_id::FLOAT64: return {col.type(), read_unaligned<double>(col.head(), idx)};
    case type_id::STRING: {
      if (col.num_children() == 0) { return {col.type(), std::string{}}; }
      auto const offsets = col.child(cudf::strings_column_view::offsets_column_index);
      std::size_t start  = 0;
      std::size_t end    = 0;
      if (offsets.type().id() == type_id::INT32) {
        start = static_cast<std::size_t>(read_unaligned<std::int32_t>(offsets.head(), idx));
        end   = static_cast<std::size_t>(read_unaligned<std::int32_t>(offsets.head(), idx + 1));
      } else {
        start = static_cast<std::size_t>(read_unaligned<std::int64_t>(offsets.head(), idx));
        end   = static_cast<std::size_t>(read_unaligned<std::int64_t>(offsets.head(), idx + 1));
      }
      auto const* chars = col.head<char>();
      return {col.type(), std::string(chars + start, end - start)};
    }
    default: throw std::invalid_argument("Unsupported window key column type");
  }
}

std::unique_ptr<cudf::column> make_key_needle_column(window_key_value const& kv,
                                                     ::cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref mr)
{
  if (kv.is_null()) {
    auto scalar = cudf::make_default_constructed_scalar(kv.type, stream, mr);
    scalar->set_valid_async(false, stream);
    return cudf::make_column_from_scalar(*scalar, 1, stream, mr);
  }
  auto const make_numeric = [&]<typename T>(T v) {
    cudf::numeric_scalar<T> const scalar(v, true, stream, mr);
    return cudf::make_column_from_scalar(scalar, 1, stream, mr);
  };
  auto const make_decimal = [&]<typename T>() {
    cudf::fixed_point_scalar<T> const scalar(
      static_cast<typename T::rep>(std::get<__int128_t>(kv.value)),
      numeric::scale_type{kv.type.scale()},
      true,
      stream,
      mr);
    return cudf::make_column_from_scalar(scalar, 1, stream, mr);
  };
  auto const make_timestamp = [&]<typename T>() {
    cudf::timestamp_scalar<T> const scalar(
      typename T::duration{static_cast<typename T::rep>(std::get<__int128_t>(kv.value))},
      true,
      stream,
      mr);
    return cudf::make_column_from_scalar(scalar, 1, stream, mr);
  };
  using cudf::type_id;
  switch (kv.type.id()) {
    case type_id::BOOL8: return make_numeric(std::get<bool>(kv.value));
    case type_id::INT8:
      return make_numeric(static_cast<std::int8_t>(std::get<__int128_t>(kv.value)));
    case type_id::INT16:
      return make_numeric(static_cast<std::int16_t>(std::get<__int128_t>(kv.value)));
    case type_id::INT32:
      return make_numeric(static_cast<std::int32_t>(std::get<__int128_t>(kv.value)));
    case type_id::INT64:
      return make_numeric(static_cast<std::int64_t>(std::get<__int128_t>(kv.value)));
    case type_id::UINT8:
      return make_numeric(static_cast<std::uint8_t>(std::get<__int128_t>(kv.value)));
    case type_id::UINT16:
      return make_numeric(static_cast<std::uint16_t>(std::get<__int128_t>(kv.value)));
    case type_id::UINT32:
      return make_numeric(static_cast<std::uint32_t>(std::get<__int128_t>(kv.value)));
    case type_id::UINT64:
      return make_numeric(static_cast<std::uint64_t>(std::get<__int128_t>(kv.value)));
    case type_id::DECIMAL32: return make_decimal.template operator()<numeric::decimal32>();
    case type_id::DECIMAL64: return make_decimal.template operator()<numeric::decimal64>();
    case type_id::DECIMAL128: return make_decimal.template operator()<numeric::decimal128>();
    case type_id::TIMESTAMP_DAYS: return make_timestamp.template operator()<cudf::timestamp_D>();
    case type_id::TIMESTAMP_SECONDS: return make_timestamp.template operator()<cudf::timestamp_s>();
    case type_id::TIMESTAMP_MILLISECONDS:
      return make_timestamp.template operator()<cudf::timestamp_ms>();
    case type_id::TIMESTAMP_MICROSECONDS:
      return make_timestamp.template operator()<cudf::timestamp_us>();
    case type_id::TIMESTAMP_NANOSECONDS:
      return make_timestamp.template operator()<cudf::timestamp_ns>();
    case type_id::FLOAT32: return make_numeric(std::get<float>(kv.value));
    case type_id::FLOAT64: return make_numeric(std::get<double>(kv.value));
    case type_id::STRING: {
      cudf::string_scalar const scalar(std::get<std::string>(kv.value), true, stream, mr);
      return cudf::make_column_from_scalar(scalar, 1, stream, mr);
    }
    default: throw std::invalid_argument("Unsupported window key needle type");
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

std::optional<__int128_t> signed_rows_offset(frame_bound const& bound, bool is_start)
{
  if (std::holds_alternative<frame_unbounded>(bound)) { return std::nullopt; }
  if (std::holds_alternative<frame_current_row>(bound)) { return 0; }
  auto const& offset = std::get<frame_row_offset>(bound);
  return offset.preceding ? -static_cast<__int128_t>(offset.rows)
                          : static_cast<__int128_t>(offset.rows);
}

}  // namespace

std::strong_ordering compare_window_key_value(window_key_value const& lhs,
                                              window_key_value const& rhs,
                                              cudf::order direction,
                                              cudf::null_order nulls)
{
  if (lhs.type != rhs.type) {
    throw std::invalid_argument("Cannot compare window key values of different types");
  }
  bool const lhs_null = lhs.is_null();
  bool const rhs_null = rhs.is_null();
  if (lhs_null && rhs_null) { return std::strong_ordering::equal; }
  if (lhs_null || rhs_null) {
    bool const nulls_first =
      (nulls == cudf::null_order::BEFORE) != (direction == cudf::order::DESCENDING);
    if (lhs_null) {
      return nulls_first ? std::strong_ordering::less : std::strong_ordering::greater;
    }
    return nulls_first ? std::strong_ordering::greater : std::strong_ordering::less;
  }

  auto const asc = [&]() -> std::strong_ordering {
    if (auto const* b = std::get_if<bool>(&lhs.value)) { return *b <=> std::get<bool>(rhs.value); }
    if (auto const* i = std::get_if<__int128_t>(&lhs.value)) {
      return *i <=> std::get<__int128_t>(rhs.value);
    }
    if (auto const* f = std::get_if<float>(&lhs.value)) {
      return compare_floating(*f, std::get<float>(rhs.value));
    }
    if (auto const* d = std::get_if<double>(&lhs.value)) {
      return compare_floating(*d, std::get<double>(rhs.value));
    }
    return compare_strings(std::get<std::string>(lhs.value), std::get<std::string>(rhs.value));
  }();
  return direction == cudf::order::DESCENDING ? reverse_ordering(asc) : asc;
}

bool same_window_group(window_key_spec const& spec,
                       window_key_tuple const& lhs,
                       window_key_tuple const& rhs)
{
  for (std::size_t i = 0; i < spec.group_count(); ++i) {
    if (compare_window_key_value(
          lhs.at(i), rhs.at(i), cudf::order::ASCENDING, cudf::null_order::BEFORE) !=
        std::strong_ordering::equal) {
      return false;
    }
  }
  return true;
}

std::strong_ordering compare_window_keys(window_key_spec const& spec,
                                         window_key_tuple const& lhs,
                                         window_key_tuple const& rhs)
{
  if (lhs.size() != spec.size() || rhs.size() != spec.size()) {
    throw std::invalid_argument("Window key tuple width does not match its key specification");
  }
  for (std::size_t i = 0; i < spec.size(); ++i) {
    auto const cmp =
      compare_window_key_value(lhs[i], rhs[i], spec.direction_at(i), spec.nulls_at(i));
    if (cmp != std::strong_ordering::equal) { return cmp; }
  }
  return std::strong_ordering::equal;
}

window_key_value offset_range_endpoint_value(window_key_value const& order_key,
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
  auto const target =
    subtract ? sub_saturated(current, magnitude, lo) : add_saturated(current, magnitude, hi);
  return {order_key.type, target};
}

window_key_tuple extract_host_key_row(cudf::table_view host_keys, cudf::size_type row)
{
  if (row < 0 || row >= host_keys.num_rows()) {
    throw std::out_of_range("Window host key row is out of bounds");
  }
  window_key_tuple result;
  result.reserve(static_cast<std::size_t>(host_keys.num_columns()));
  for (cudf::size_type c = 0; c < host_keys.num_columns(); ++c) {
    result.push_back(extract_host_key_cell(host_keys.column(c), row));
  }
  return result;
}

std::pair<window_key_tuple, window_key_tuple> extract_endpoint_keys(
  cudf::table_view sorted_table,
  std::span<cudf::size_type const> key_columns,
  cudf::size_type begin_row,
  cudf::size_type end_row,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  if (begin_row < 0 || end_row <= begin_row || end_row > sorted_table.num_rows()) {
    throw std::invalid_argument("Invalid row interval for window endpoint extraction");
  }
  if (key_columns.empty()) { return {{}, {}}; }

  std::vector<cudf::column_view> selected;
  selected.reserve(key_columns.size());
  for (auto const col : key_columns) {
    selected.push_back(sorted_table.column(col));
  }
  cudf::table_view const keys_view(selected);

  std::int32_t const host_indices[2] = {begin_row, end_row - 1};
  auto indices                       = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, 2, cudf::mask_state::UNALLOCATED, stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(indices->mutable_view().data<std::int32_t>(),
                                host_indices,
                                sizeof(host_indices),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  auto gathered =
    cudf::gather(keys_view, indices->view(), cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);
  auto packed = cudf::pack(gathered->view(), stream, mr);
  std::vector<std::uint8_t> host_data(packed.gpu_data->size());
  if (!host_data.empty()) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(host_data.data(),
                                  packed.gpu_data->data(),
                                  host_data.size(),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
  }
  stream.sync();

  auto const unpacked = cudf::unpack(packed.metadata->data(), host_data.data());
  return {extract_host_key_row(unpacked, 0), extract_host_key_row(unpacked, 1)};
}

std::unique_ptr<cudf::table> make_key_needle_table(std::span<window_key_value const> key,
                                                   ::cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref mr)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.reserve(key.size());
  for (auto const& kv : key) {
    columns.push_back(make_key_needle_column(kv, stream, mr));
  }
  return std::make_unique<cudf::table>(std::move(columns));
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

std::pair<std::vector<window_cursor_segment>, std::size_t> build_cursor_segments(
  std::span<window_range_descriptor const> descriptors, std::size_t primary_index)
{
  if (primary_index >= descriptors.size()) {
    throw std::out_of_range("Primary range index is out of bounds");
  }
  std::vector<window_cursor_segment> segments;
  segments.reserve(descriptors.size());
  for (std::size_t i = 0; i < descriptors.size(); ++i) {
    auto const& d = descriptors[i];
    segments.push_back({i, 0, d.rows, d.bytes, d.first_key, d.last_key});
  }
  return {std::move(segments), primary_index};
}

planned_window_interval plan_window_interval(std::vector<window_cursor_segment> segments,
                                             std::size_t cursor_segment,
                                             framed_window_plan const& plan,
                                             bool allow_detached_rows)
{
  if (cursor_segment >= segments.size() || segments[cursor_segment].rows() <= 0) {
    throw std::invalid_argument("Window interval planning requires a valid non-empty cursor");
  }
  window_key_spec const spec{plan.group_columns, plan.order};
  auto const& cursor       = segments[cursor_segment];
  auto const cursor_rows   = cursor.rows();
  auto const g_first       = group_prefix(cursor.first_key, spec.group_count());
  auto const g_last        = group_prefix(cursor.last_key, spec.group_count());
  bool const single_group  = same_window_group(spec, cursor.first_key, cursor.last_key);
  std::size_t const seg_ct = segments.size();

  planned_window_interval out;
  out.cursor_segment = cursor_segment;

  auto add_request = [&](std::size_t seg_idx, window_slice_request::kind_t kind) {
    out.requests.push_back({seg_idx, std::move(kind)});
  };

  auto add_closed_key_interval = [&](std::size_t seg_begin,
                                     std::size_t seg_end,
                                     window_key_tuple const& group_key,
                                     std::optional<window_key_tuple> const& lower,
                                     std::optional<window_key_tuple> const& upper) {
    for (std::size_t s = seg_begin; s < seg_end; ++s) {
      if (s == cursor_segment) { continue; }
      auto const& seg = segments[s];
      if (compare_group_prefix(seg.last_key, group_key) < 0 ||
          compare_group_prefix(seg.first_key, group_key) > 0) {
        continue;
      }
      if (lower && compare_window_keys(spec, seg.last_key, *lower) < 0) { continue; }
      if (upper && compare_window_keys(spec, seg.first_key, *upper) > 0) { continue; }
      bool const starts_inside = lower ? compare_window_keys(spec, seg.first_key, *lower) >= 0
                                       : has_group_prefix(seg.first_key, group_key);
      bool const ends_inside   = upper ? compare_window_keys(spec, seg.last_key, *upper) <= 0
                                       : has_group_prefix(seg.last_key, group_key);
      if (starts_inside && ends_inside) {
        add_request(s, window_slice_request::whole_segment{});
      } else {
        add_request(s, window_slice_request::key_range{group_key, lower, upper});
      }
    }
  };

  for (std::size_t frame_idx = 0; frame_idx < plan.frames.size(); ++frame_idx) {
    auto const& frame = plan.frames[frame_idx];
    if (std::holds_alternative<framed_window_plan::empty_frame>(frame.strategy)) { continue; }

    if (std::holds_alternative<framed_window_plan::rows_frame>(frame.strategy)) {
      auto const start_rel = signed_rows_offset(frame.definition.start, true);
      auto const end_rel   = signed_rows_offset(frame.definition.end, false);

      // Try single-group detached ROWS before falling back to contiguous positional reach.
      if (allow_detached_rows && single_group && start_rel && end_rel) {
        auto const width = static_cast<__int128_t>(cursor_rows);
        if (*end_rel < 0 && (width - 1 + *end_rel) < 0) {
          auto const far_back  = -*start_rel;
          auto const near_back = -(width - 1 + *end_rel);
          __int128_t cum       = 0;
          std::vector<window_slice_request> staged;
          std::optional<window_detached_rows_candidate> candidate;
          for (std::size_t s = cursor_segment; s-- > 0 && cum < far_back;) {
            auto const& seg = segments[s];
            if (!has_group_prefix(seg.first_key, g_first) ||
                !has_group_prefix(seg.last_key, g_first)) {
              break;
            }
            auto const n  = static_cast<__int128_t>(seg.rows());
            auto const lo = std::max(near_back - 1, cum);
            auto const hi = std::min(far_back - 1, cum + n - 1);
            if (lo <= hi) {
              auto const rel_begin = static_cast<cudf::size_type>(n - 1 - (hi - cum));
              auto const rel_end   = static_cast<cudf::size_type>(n - (lo - cum));
              if (!candidate) {
                candidate = window_detached_rows_candidate{
                  frame_idx, true, seg.batch_index, seg.begin_row + rel_end};
              }
              if (rel_begin == 0 && rel_end == seg.rows()) {
                staged.push_back({s, window_slice_request::whole_segment{}});
              } else {
                staged.push_back({s, window_slice_request::row_subrange{rel_begin, rel_end}});
              }
            }
            cum += n;
          }
          if (cum >= far_back && candidate) {
            for (auto& req : staged) {
              out.requests.push_back(std::move(req));
            }
            out.detached_rows.push_back(*candidate);
            continue;
          }
        } else if (*start_rel >= width) {
          auto const near_fwd = *start_rel - width;
          auto const far_fwd  = *end_rel - 1;
          __int128_t cum      = 0;
          std::vector<window_slice_request> staged;
          std::optional<window_detached_rows_candidate> candidate;
          for (std::size_t s = cursor_segment + 1; s < seg_ct && cum <= far_fwd; ++s) {
            auto const& seg = segments[s];
            if (!has_group_prefix(seg.first_key, g_last) ||
                !has_group_prefix(seg.last_key, g_last)) {
              break;
            }
            auto const n  = static_cast<__int128_t>(seg.rows());
            auto const lo = std::max(near_fwd, cum);
            auto const hi = std::min(far_fwd, cum + n - 1);
            if (lo <= hi) {
              auto const rel_begin = static_cast<cudf::size_type>(lo - cum);
              auto const rel_end   = static_cast<cudf::size_type>(hi - cum + 1);
              if (!candidate) {
                candidate = window_detached_rows_candidate{
                  frame_idx, false, seg.batch_index, seg.begin_row + rel_begin};
              }
              if (rel_begin == 0 && rel_end == seg.rows()) {
                staged.push_back({s, window_slice_request::whole_segment{}});
              } else {
                staged.push_back({s, window_slice_request::row_subrange{rel_begin, rel_end}});
              }
            }
            cum += n;
          }
          if (cum >= far_fwd + 1 && candidate) {
            for (auto& req : staged) {
              out.requests.push_back(std::move(req));
            }
            out.detached_rows.push_back(*candidate);
            continue;
          }
        }
      }

      // Contiguous preceding reach in g_first.
      if (!start_rel || *start_rel < 0) {
        std::optional<__int128_t> remaining =
          start_rel ? std::optional<__int128_t>{-*start_rel} : std::nullopt;
        for (std::size_t s = cursor_segment; s-- > 0;) {
          if (remaining && *remaining <= 0) { break; }
          auto const& seg = segments[s];
          if (!has_group_prefix(seg.last_key, g_first)) { break; }
          if (has_group_prefix(seg.first_key, g_first)) {
            if (!remaining || *remaining >= seg.rows()) {
              add_request(s, window_slice_request::whole_segment{});
              if (remaining) { *remaining -= seg.rows(); }
            } else {
              auto const take = static_cast<cudf::size_type>(*remaining);
              add_request(s, window_slice_request::row_subrange{seg.rows() - take, seg.rows()});
              break;
            }
          } else {
            std::optional<cudf::size_type> cap;
            if (remaining) {
              cap = static_cast<cudf::size_type>(
                std::min<__int128_t>(*remaining, static_cast<__int128_t>(seg.rows())));
            }
            add_request(s, window_slice_request::group_boundary{g_first, true, cap});
            break;
          }
        }
      }

      // Contiguous following reach in g_last.
      if (!end_rel || *end_rel > 0) {
        std::optional<__int128_t> remaining = end_rel;
        for (std::size_t s = cursor_segment + 1; s < seg_ct; ++s) {
          if (remaining && *remaining <= 0) { break; }
          auto const& seg = segments[s];
          if (!has_group_prefix(seg.first_key, g_last)) { break; }
          if (has_group_prefix(seg.last_key, g_last)) {
            if (!remaining || *remaining >= seg.rows()) {
              add_request(s, window_slice_request::whole_segment{});
              if (remaining) { *remaining -= seg.rows(); }
            } else {
              auto const take = static_cast<cudf::size_type>(*remaining);
              add_request(s, window_slice_request::row_subrange{0, take});
              break;
            }
          } else {
            std::optional<cudf::size_type> cap;
            if (remaining) {
              cap = static_cast<cudf::size_type>(
                std::min<__int128_t>(*remaining, static_cast<__int128_t>(seg.rows())));
            }
            add_request(s, window_slice_request::group_boundary{g_last, false, cap});
            break;
          }
        }
      }
      continue;
    }

    if (auto const* peer = std::get_if<framed_window_plan::peer_range_frame>(&frame.strategy)) {
      using kind = framed_window_plan::range_endpoint::kind;
      if (peer->start.type == kind::unbounded) {
        add_closed_key_interval(0, cursor_segment, g_first, std::nullopt, std::nullopt);
      } else {
        add_closed_key_interval(0, cursor_segment, g_first, cursor.first_key, cursor.first_key);
      }
      if (peer->end.type == kind::unbounded) {
        add_closed_key_interval(cursor_segment + 1, seg_ct, g_last, std::nullopt, std::nullopt);
      } else {
        add_closed_key_interval(
          cursor_segment + 1, seg_ct, g_last, cursor.last_key, cursor.last_key);
      }
      continue;
    }

    auto const& range = std::get<framed_window_plan::offset_range_frame>(frame.strategy);
    using kind        = framed_window_plan::range_endpoint::kind;
    auto const dir    = spec.order.directions.at(0);
    auto const nulls  = spec.order.nulls.at(0);
    bool const nulls_first =
      (nulls == cudf::null_order::BEFORE) != (dir == cudf::order::DESCENDING);
    auto const [min_rep, max_rep] = key_type_limits(range.key_type);

    auto const with_order = [&](window_key_tuple group, window_key_value order_val) {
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
                                  bool is_start) {
      return with_order(group, offset_range_endpoint_value(k, ep, is_start, dir));
    };

    auto const& k_first   = cursor.first_key.back();
    auto const& k_last    = cursor.last_key.back();
    bool const first_null = k_first.is_null();
    bool const last_null  = k_last.is_null();

    if (range.clamp_reversed) {
      if (first_null) {
        auto const nk = null_key(g_first);
        add_closed_key_interval(0, cursor_segment, g_first, nk, nk);
      }
      if (last_null) {
        auto const nk = null_key(g_last);
        add_closed_key_interval(cursor_segment + 1, seg_ct, g_last, nk, nk);
      }
      continue;
    }

    if (single_group) {
      if (!first_null && !last_null) {
        std::optional<window_key_tuple> lo =
          range.start.type == kind::unbounded
            ? std::nullopt
            : std::optional{endpoint_key(g_first, k_first, range.start, true)};
        std::optional<window_key_tuple> hi =
          range.end.type == kind::unbounded
            ? std::nullopt
            : std::optional{endpoint_key(g_first, k_last, range.end, false)};
        add_closed_key_interval(0, seg_ct, g_first, lo, hi);
      } else if (first_null && last_null) {
        auto const nk = null_key(g_first);
        std::optional<window_key_tuple> lo =
          range.start.type == kind::unbounded ? std::nullopt : std::optional{nk};
        std::optional<window_key_tuple> hi =
          range.end.type == kind::unbounded ? std::nullopt : std::optional{nk};
        add_closed_key_interval(0, seg_ct, g_first, lo, hi);
      } else if (first_null) {
        auto const nk = null_key(g_first);
        add_closed_key_interval(0, cursor_segment, g_first, std::nullopt, nk);
        std::optional<window_key_tuple> hi =
          range.end.type == kind::unbounded
            ? std::nullopt
            : std::optional{endpoint_key(g_first, k_last, range.end, false)};
        add_closed_key_interval(
          cursor_segment + 1, seg_ct, g_first, first_non_null_key(g_first), hi);
      } else {
        std::optional<window_key_tuple> lo =
          range.start.type == kind::unbounded
            ? std::nullopt
            : std::optional{endpoint_key(g_first, k_first, range.start, true)};
        add_closed_key_interval(0, cursor_segment, g_first, lo, last_non_null_key(g_first));
        auto const nk = null_key(g_first);
        add_closed_key_interval(cursor_segment + 1, seg_ct, g_first, nk, std::nullopt);
      }
    } else {
      // Preceding in g_first.
      if (first_null) {
        std::optional<window_key_tuple> lo = (nulls_first || range.start.type == kind::unbounded)
                                               ? std::nullopt
                                               : std::optional{null_key(g_first)};
        add_closed_key_interval(0, cursor_segment, g_first, lo, std::nullopt);
      } else {
        std::optional<window_key_tuple> lo =
          range.start.type == kind::unbounded
            ? std::nullopt
            : std::optional{endpoint_key(g_first, k_first, range.start, true)};
        add_closed_key_interval(0, cursor_segment, g_first, lo, last_non_null_key(g_first));
      }

      // Following in g_last.
      if (last_null) {
        std::optional<window_key_tuple> hi = (!nulls_first || range.end.type == kind::unbounded)
                                               ? std::nullopt
                                               : std::optional{null_key(g_last)};
        add_closed_key_interval(cursor_segment + 1, seg_ct, g_last, std::nullopt, hi);
      } else {
        std::optional<window_key_tuple> hi =
          range.end.type == kind::unbounded
            ? std::nullopt
            : std::optional{endpoint_key(g_last, k_last, range.end, false)};
        add_closed_key_interval(cursor_segment + 1, seg_ct, g_last, first_non_null_key(g_last), hi);
      }
    }
  }

  // Compute conservative row upper bound per segment (merged at segment granularity) and collect
  // unique claimed batch indices.
  std::vector<std::size_t> seg_max_rows(seg_ct, 0);
  seg_max_rows[cursor_segment] = static_cast<std::size_t>(cursor_rows);
  out.claimed_batches.push_back(cursor.batch_index);

  for (auto const& req : out.requests) {
    auto const& seg = segments[req.segment_index];
    out.claimed_batches.push_back(seg.batch_index);
    std::size_t req_rows = static_cast<std::size_t>(seg.rows());
    if (auto const* sub = std::get_if<window_slice_request::row_subrange>(&req.kind)) {
      req_rows = static_cast<std::size_t>(sub->rel_end - sub->rel_begin);
    } else if (auto const* gb = std::get_if<window_slice_request::group_boundary>(&req.kind);
               gb && gb->max_rows) {
      req_rows = std::min<std::size_t>(req_rows, static_cast<std::size_t>(*gb->max_rows));
    }
    // Multiple disjoint sub-slices within one segment still cannot exceed seg.rows().
    seg_max_rows[req.segment_index] =
      std::min<std::size_t>(static_cast<std::size_t>(seg.rows()),
                            memory::saturating_add(seg_max_rows[req.segment_index], req_rows));
  }

  std::sort(out.claimed_batches.begin(), out.claimed_batches.end());
  out.claimed_batches.erase(std::unique(out.claimed_batches.begin(), out.claimed_batches.end()),
                            out.claimed_batches.end());

  std::size_t total = 0;
  for (auto const r : seg_max_rows) {
    total = memory::saturating_add(total, r);
  }
  out.conservative_total_rows = total;
  out.segments                = std::move(segments);
  return out;
}

namespace {

cudf::size_type read_single_bound(cudf::column_view col, ::cuda::stream_ref stream)
{
  std::int32_t value = 0;
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    &value, col.data<std::int32_t>(), sizeof(value), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  return value;
}

cudf::size_type device_bound(cudf::table_view haystack_keys,
                             std::span<window_key_value const> needle_key,
                             std::vector<cudf::order> const& orders,
                             std::vector<cudf::null_order> const& nulls,
                             bool upper,
                             ::cuda::stream_ref stream,
                             rmm::device_async_resource_ref mr)
{
  auto needle = make_key_needle_table(needle_key, stream, mr);
  auto col    = upper ? cudf::upper_bound(haystack_keys, needle->view(), orders, nulls, stream, mr)
                      : cudf::lower_bound(haystack_keys, needle->view(), orders, nulls, stream, mr);
  return read_single_bound(col->view(), stream);
}

std::vector<window_resolved_slice> merge_batch_slices(
  std::size_t batch_index, std::vector<std::pair<cudf::size_type, cudf::size_type>> intervals)
{
  intervals.erase(
    std::remove_if(
      intervals.begin(), intervals.end(), [](auto const& iv) { return iv.second <= iv.first; }),
    intervals.end());
  if (intervals.empty()) { return {}; }
  std::sort(intervals.begin(), intervals.end());
  std::vector<window_resolved_slice> merged;
  merged.push_back({batch_index, intervals[0].first, intervals[0].second});
  for (std::size_t i = 1; i < intervals.size(); ++i) {
    if (intervals[i].first <= merged.back().end_row) {
      merged.back().end_row = std::max(merged.back().end_row, intervals[i].second);
    } else {
      merged.push_back({batch_index, intervals[i].first, intervals[i].second});
    }
  }
  return merged;
}

}  // namespace

std::vector<window_resolved_slice> resolve_batch_slices_on_device(
  planned_window_interval const& planned,
  framed_window_plan const& plan,
  std::size_t batch_index,
  cudf::table_view batch_table,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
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

  std::vector<std::pair<cudf::size_type, cudf::size_type>> raw_intervals;
  auto const& cursor_seg = planned.segments[planned.cursor_segment];
  if (cursor_seg.batch_index == batch_index) {
    raw_intervals.emplace_back(cursor_seg.begin_row, cursor_seg.end_row);
  }

  for (auto const& req : planned.requests) {
    auto const& seg = planned.segments[req.segment_index];
    if (seg.batch_index != batch_index) { continue; }
    auto const seg_view =
      (seg.begin_row == 0 && seg.end_row == batch_table.num_rows())
        ? batch_table
        : cudf::slice(batch_table, {seg.begin_row, seg.end_row}, stream).front();

    if (std::holds_alternative<window_slice_request::whole_segment>(req.kind)) {
      raw_intervals.emplace_back(seg.begin_row, seg.end_row);
    } else if (auto const* sub = std::get_if<window_slice_request::row_subrange>(&req.kind)) {
      raw_intervals.emplace_back(seg.begin_row + sub->rel_begin, seg.begin_row + sub->rel_end);
    } else if (auto const* gb = std::get_if<window_slice_request::group_boundary>(&req.kind)) {
      auto const group_view = seg_view.select(spec.group_columns);
      if (gb->suffix) {
        auto lb = seg.begin_row +
                  (gb->group_key.empty()
                     ? 0
                     : device_bound(
                         group_view, gb->group_key, group_orders, group_nulls, false, stream, mr));
        if (gb->max_rows && seg.end_row - lb > *gb->max_rows) { lb = seg.end_row - *gb->max_rows; }
        raw_intervals.emplace_back(lb, seg.end_row);
      } else {
        auto ub = seg.begin_row +
                  (gb->group_key.empty()
                     ? seg.rows()
                     : device_bound(
                         group_view, gb->group_key, group_orders, group_nulls, true, stream, mr));
        if (gb->max_rows && ub - seg.begin_row > *gb->max_rows) {
          ub = seg.begin_row + *gb->max_rows;
        }
        raw_intervals.emplace_back(seg.begin_row, ub);
      }
    } else {
      auto const& kr       = std::get<window_slice_request::key_range>(req.kind);
      auto const full_view = seg_view.select(full_cols);
      cudf::size_type lo   = seg.begin_row;
      if (kr.lower) {
        if (compare_window_keys(spec, seg.first_key, *kr.lower) < 0) {
          lo = seg.begin_row +
               device_bound(full_view, *kr.lower, full_orders, full_nulls, false, stream, mr);
        }
      } else if (!kr.group_key.empty() && !has_group_prefix(seg.first_key, kr.group_key)) {
        lo = seg.begin_row + device_bound(seg_view.select(spec.group_columns),
                                          kr.group_key,
                                          group_orders,
                                          group_nulls,
                                          false,
                                          stream,
                                          mr);
      }

      cudf::size_type hi = seg.end_row;
      if (kr.upper) {
        if (compare_window_keys(spec, seg.last_key, *kr.upper) > 0) {
          hi = seg.begin_row +
               device_bound(full_view, *kr.upper, full_orders, full_nulls, true, stream, mr);
        }
      } else if (!kr.group_key.empty() && !has_group_prefix(seg.last_key, kr.group_key)) {
        hi = seg.begin_row + device_bound(seg_view.select(spec.group_columns),
                                          kr.group_key,
                                          group_orders,
                                          group_nulls,
                                          true,
                                          stream,
                                          mr);
      }
      raw_intervals.emplace_back(lo, hi);
    }
  }

  return merge_batch_slices(batch_index, std::move(raw_intervals));
}

window_resolved_input finalize_resolved_window_slices(
  planned_window_interval const& planned,
  std::span<window_range_descriptor const> descriptors,
  framed_window_plan const& plan,
  std::vector<window_resolved_slice> ordered_slices)
{
  // Merge adjacent/overlapping slices within the same batch across ordered_slices just in case.
  std::sort(ordered_slices.begin(), ordered_slices.end(), [](auto const& a, auto const& b) {
    return a.batch_index != b.batch_index ? a.batch_index < b.batch_index
                                          : a.begin_row < b.begin_row;
  });
  std::vector<window_resolved_slice> merged;
  for (auto const& s : ordered_slices) {
    if (s.rows() <= 0) { continue; }
    if (!merged.empty() && merged.back().batch_index == s.batch_index &&
        s.begin_row <= merged.back().end_row) {
      merged.back().end_row = std::max(merged.back().end_row, s.end_row);
    } else {
      merged.push_back(s);
    }
  }

  auto const& cursor_seg = planned.segments[planned.cursor_segment];
  std::size_t total      = 0;
  std::optional<cudf::size_type> cursor_offset;
  for (auto const& s : merged) {
    if (s.batch_index == cursor_seg.batch_index && s.begin_row <= cursor_seg.begin_row &&
        cursor_seg.end_row <= s.end_row) {
      cursor_offset = static_cast<cudf::size_type>(total) + (cursor_seg.begin_row - s.begin_row);
    }
    total = memory::saturating_add(total, static_cast<std::size_t>(s.rows()));
  }
  if (total > static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max())) {
    throw std::overflow_error("Window concatenated input exceeds cuDF row limit");
  }
  if (!cursor_offset) {
    throw std::logic_error("Resolved window slices are missing the cursor interval");
  }

  // Compute exact omitted row count H for each detached ROWS frame.
  std::vector<std::int64_t> shifts(plan.frames.size(), 0);
  auto const count_rows_between = [&](std::size_t lo_batch,
                                      cudf::size_type lo_row,
                                      std::size_t hi_batch,
                                      cudf::size_type hi_row) -> std::int64_t {
    if (lo_batch > hi_batch || (lo_batch == hi_batch && lo_row >= hi_row)) { return 0; }
    std::int64_t uncut = 0;
    if (lo_batch == hi_batch) {
      uncut = hi_row - lo_row;
    } else {
      uncut += descriptors[lo_batch].rows - lo_row;
      for (std::size_t b = lo_batch + 1; b < hi_batch; ++b) {
        uncut += descriptors[b].rows;
      }
      uncut += hi_row;
    }
    std::int64_t retained = 0;
    for (auto const& s : merged) {
      if (s.batch_index < lo_batch || s.batch_index > hi_batch) { continue; }
      cudf::size_type b = s.begin_row;
      cudf::size_type e = s.end_row;
      if (s.batch_index == lo_batch) { b = std::max(b, lo_row); }
      if (s.batch_index == hi_batch) { e = std::min(e, hi_row); }
      if (e > b) { retained += (e - b); }
    }
    return uncut - retained;
  };

  for (auto const& cand : planned.detached_rows) {
    if (cand.preceding) {
      shifts[cand.frame_index] = count_rows_between(
        cand.near_batch, cand.near_edge, cursor_seg.batch_index, cursor_seg.begin_row);
    } else {
      shifts[cand.frame_index] = count_rows_between(
        cursor_seg.batch_index, cursor_seg.end_row, cand.near_batch, cand.near_edge);
    }
  }

  return {std::move(merged),
          static_cast<cudf::size_type>(total),
          *cursor_offset,
          cursor_seg.rows(),
          std::move(shifts)};
}

framed_window_plan apply_detached_row_shifts(framed_window_plan const& plan,
                                             std::span<std::int64_t const> detached_row_shifts)
{
  bool any_nonzero = false;
  for (auto const h : detached_row_shifts) {
    if (h != 0) {
      any_nonzero = true;
      break;
    }
  }
  if (!any_nonzero) { return plan; }

  auto adjusted                        = plan;
  constexpr std::int64_t max_row_bound = std::numeric_limits<cudf::size_type>::max() - 1;
  auto const to_cudf_bound             = [&](__int128_t rel, bool is_start) -> cudf::size_type {
    auto const mag     = rel < 0 ? -rel : rel;
    auto const clamped = static_cast<cudf::size_type>(std::min<__int128_t>(mag, max_row_bound));
    if (is_start) { return rel <= 0 ? clamped + 1 : 1 - clamped; }
    return rel < 0 ? -clamped : clamped;
  };

  for (std::size_t i = 0; i < adjusted.frames.size() && i < detached_row_shifts.size(); ++i) {
    auto const h = detached_row_shifts[i];
    if (h == 0) { continue; }
    auto* rows = std::get_if<framed_window_plan::rows_frame>(&adjusted.frames[i].strategy);
    if (!rows) { continue; }
    auto const start_rel = signed_rows_offset(adjusted.frames[i].definition.start, true);
    auto const end_rel   = signed_rows_offset(adjusted.frames[i].definition.end, false);
    if (!start_rel || !end_rel) { continue; }
    __int128_t const shift = h;
    __int128_t const new_s = *end_rel < 0 ? (*start_rel + shift) : (*start_rel - shift);
    __int128_t const new_e = *end_rel < 0 ? (*end_rel + shift) : (*end_rel - shift);
    rows->preceding        = to_cudf_bound(new_s, true);
    rows->following        = to_cudf_bound(new_e, false);
  }
  return adjusted;
}

window_repository_claims::window_repository_claims(
  std::span<window_range_descriptor const> descriptors,
  framed_window_plan const& plan,
  bool allow_detached_rows)
{
  _batches.resize(descriptors.size());
  for (std::size_t i = 0; i < descriptors.size(); ++i) {
    _batches[i].position = descriptors[i].position;
  }
  _primaries.reserve(descriptors.size());
  for (std::size_t p = 0; p < descriptors.size(); ++p) {
    auto [segments, cursor_seg] = build_cursor_segments(descriptors, p);
    auto planned = plan_window_interval(std::move(segments), cursor_seg, plan, allow_detached_rows);
    for (auto const b : planned.claimed_batches) {
      ++_batches[b].initial_claims;
      ++_batches[b].remaining_claims;
    }
    _primaries.push_back(std::move(planned.claimed_batches));
  }
}

std::span<std::size_t const> window_repository_claims::claimed_batches_for(
  std::size_t primary_index) const
{
  return _primaries.at(primary_index);
}

std::size_t window_repository_claims::initial_claim_count(std::size_t batch_index) const
{
  return _batches.at(batch_index).initial_claims;
}

std::optional<claimed_window_task> window_repository_claims::claim_next(
  cucascade::data_repository& repo)
{
  if (_next_primary >= _primaries.size()) { return std::nullopt; }
  auto const p          = _next_primary++;
  auto const& claim_set = _primaries[p];
  claimed_window_task out;
  out.primary_index = p;
  for (auto const b : claim_set) {
    auto& entry = _batches[b];
    if (entry.remaining_claims == 0) {
      throw std::logic_error("Window repository batch claimed more times than planned");
    }
    --entry.remaining_claims;
    auto batch = entry.remaining_claims == 0 ? repo.pop_data_batch_by_position(entry.position)
                                             : repo.get_data_batch_by_position(entry.position);
    if (!batch) {
      throw std::runtime_error("Window ordered repository is missing a claimed range position");
    }
    if (b == p) {
      out.primary_batch = std::move(batch);
    } else {
      out.neighbours.emplace_back(b, std::move(batch));
    }
  }
  if (!out.primary_batch) {
    throw std::logic_error("Primary window task did not claim its own batch");
  }
  return out;
}

}  // namespace sirius::op
