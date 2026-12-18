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

#include "op/window/key_value.hpp"

#include "op/key_preparation.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>
#include <cudf/wrappers/timestamps.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace sirius::op {

bool window_key_value::is_temporal_infinity() const noexcept
{
  auto const* ticks = std::get_if<__int128_t>(&value);
  if (!ticks || !cudf::is_timestamp(type)) { return false; }
  auto const inf = type.id() == cudf::type_id::TIMESTAMP_DAYS
                     ? static_cast<__int128_t>(std::numeric_limits<std::int32_t>::max())
                     : static_cast<__int128_t>(std::numeric_limits<std::int64_t>::max());
  return *ticks == inf || *ticks == -inf;
}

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

struct scalar_to_key_value_fn {
  cudf::scalar const& s;
  ::cuda::stream_ref stream;

  template <typename T>
  window_key_value operator()() const
  {
    using ScalarType  = cudf::scalar_type_t<T>;
    auto const& typed = static_cast<ScalarType const&>(s);
    if constexpr (std::is_same_v<T, bool> || std::is_floating_point_v<T>) {
      return {s.type(), typed.value(stream)};
    } else if constexpr (std::is_integral_v<T> || cudf::is_fixed_point<T>()) {
      return {s.type(), static_cast<__int128_t>(typed.value(stream))};
    } else if constexpr (cudf::is_timestamp<T>()) {
      return {s.type(), static_cast<__int128_t>(typed.value(stream).time_since_epoch().count())};
    } else if constexpr (std::is_same_v<T, cudf::string_view>) {
      return {s.type(), typed.to_string(stream)};
    } else {
      throw std::invalid_argument("Unsupported window key column type");
    }
  }
};

struct make_needle_column_fn {
  window_key_value const& kv;
  ::cuda::stream_ref stream;
  rmm::device_async_resource_ref mr;

  template <typename T>
  std::unique_ptr<cudf::column> operator()() const
  {
    if constexpr (std::is_same_v<T, bool> || std::is_floating_point_v<T>) {
      cudf::numeric_scalar<T> const scalar(std::get<T>(kv.value), true, stream, mr);
      return cudf::make_column_from_scalar(scalar, 1, stream, mr);
    } else if constexpr (std::is_integral_v<T>) {
      cudf::numeric_scalar<T> const scalar(
        static_cast<T>(std::get<__int128_t>(kv.value)), true, stream, mr);
      return cudf::make_column_from_scalar(scalar, 1, stream, mr);
    } else if constexpr (cudf::is_fixed_point<T>()) {
      cudf::fixed_point_scalar<T> const scalar(
        static_cast<typename T::rep>(std::get<__int128_t>(kv.value)),
        numeric::scale_type{kv.type.scale()},
        true,
        stream,
        mr);
      return cudf::make_column_from_scalar(scalar, 1, stream, mr);
    } else if constexpr (cudf::is_timestamp<T>()) {
      cudf::timestamp_scalar<T> const scalar(
        typename T::duration{static_cast<typename T::rep>(std::get<__int128_t>(kv.value))},
        true,
        stream,
        mr);
      return cudf::make_column_from_scalar(scalar, 1, stream, mr);
    } else if constexpr (std::is_same_v<T, cudf::string_view>) {
      cudf::string_scalar const scalar(std::get<std::string>(kv.value), true, stream, mr);
      return cudf::make_column_from_scalar(scalar, 1, stream, mr);
    } else {
      throw std::invalid_argument("Unsupported window key needle type");
    }
  }
};

std::unique_ptr<cudf::column> make_key_needle_column(window_key_value const& kv,
                                                     ::cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref mr)
{
  if (kv.is_null()) {
    auto const scalar = cudf::make_default_constructed_scalar(kv.type, stream, mr);
    return cudf::make_column_from_scalar(*scalar, 1, stream, mr);
  }
  return cudf::type_dispatcher(kv.type, make_needle_column_fn{kv, stream, mr});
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

window_key_value extract_window_scalar(cudf::scalar const& scalar, ::cuda::stream_ref stream)
{
  if (!scalar.is_valid(stream)) { return {scalar.type(), std::monostate{}}; }
  return cudf::type_dispatcher(scalar.type(), scalar_to_key_value_fn{scalar, stream});
}

window_key_value extract_key_cell(cudf::column_view col,
                                  cudf::size_type row,
                                  ::cuda::stream_ref stream,
                                  rmm::device_async_resource_ref mr)
{
  return extract_window_scalar(*cudf::get_element(col, row, stream, mr), stream);
}

std::pair<window_key_tuple, window_key_tuple> extract_endpoint_keys(
  cudf::table_view sorted_table,
  std::span<cudf::size_type const> key_columns,
  cudf::size_type begin_row,
  cudf::size_type end_row,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  std::span<std::optional<cudf::data_type> const> restore_key_types)
{
  if (begin_row < 0 || end_row <= begin_row || end_row > sorted_table.num_rows()) {
    throw std::invalid_argument("Invalid row interval for window endpoint extraction");
  }
  if (!restore_key_types.empty() && restore_key_types.size() != key_columns.size()) {
    throw std::invalid_argument("restore_key_types length does not match key_columns");
  }

  window_key_tuple first;
  window_key_tuple last;
  first.reserve(key_columns.size());
  last.reserve(key_columns.size());
  auto const last_row = end_row - 1;

  auto const extract_at =
    [&](cudf::column_view col, cudf::size_type row, std::optional<cudf::data_type> target) {
      if (target && col.type() != *target) {
        auto const one = cudf::slice(col, {row, row + 1}, stream).front();
        if (auto widened = restore_prepared_key(one, *target, stream, mr)) {
          return extract_key_cell(widened->view(), 0, stream, mr);
        }
      }
      return extract_key_cell(col, row, stream, mr);
    };

  for (std::size_t i = 0; i < key_columns.size(); ++i) {
    auto const col = sorted_table.column(key_columns[i]);
    auto const target =
      i < restore_key_types.size() ? restore_key_types[i] : std::optional<cudf::data_type>{};
    first.push_back(extract_at(col, begin_row, target));
    last.push_back(last_row == begin_row ? first.back() : extract_at(col, last_row, target));
  }
  return {std::move(first), std::move(last)};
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

}  // namespace sirius::op
