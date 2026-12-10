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

#include "data/batch_properties.hpp"

#include "op/aggregate/aggregate_op_util.hpp"

#include <cudf/copying.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <algorithm>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace sirius::data {

namespace {

std::string int128_to_string(__int128_t v)
{
  if (v == 0) { return "0"; }
  bool const negative = v < 0;
  // Negate as unsigned so the minimum value does not overflow.
  auto u = negative ? static_cast<unsigned __int128>(0) - static_cast<unsigned __int128>(v)
                    : static_cast<unsigned __int128>(v);
  std::string out;
  while (u > 0) {
    out.push_back(static_cast<char>('0' + static_cast<int>(u % 10)));
    u /= 10;
  }
  if (negative) { out.push_back('-'); }
  std::reverse(out.begin(), out.end());
  return out;
}

/// The integer a fixed-width, non-floating-point scalar stores.
struct scalar_integer_fn {
  template <typename T>
  __int128_t operator()(cudf::scalar const& s, ::cuda::stream_ref stream) const
  {
    if constexpr (cudf::is_timestamp<T>()) {
      return static_cast<__int128_t>(
        static_cast<cudf::chrono_scalar<T> const&>(s).value(stream).time_since_epoch().count());
    } else if constexpr (cudf::is_duration<T>()) {
      return static_cast<__int128_t>(
        static_cast<cudf::chrono_scalar<T> const&>(s).value(stream).count());
    } else if constexpr (cudf::is_fixed_point<T>()) {
      return static_cast<__int128_t>(
        static_cast<cudf::fixed_point_scalar<T> const&>(s).value(stream));
    } else if constexpr (std::is_integral_v<T>) {
      return static_cast<__int128_t>(static_cast<cudf::numeric_scalar<T> const&>(s).value(stream));
    } else {
      throw std::logic_error("batch_properties: leading key must be fixed-width and not floating");
    }
  }
};

/// The number of runs of equal rows in @p table.
cudf::size_type run_count(cudf::table_view const& table, ::cuda::stream_ref stream)
{
  std::vector<cudf::size_type> keys(static_cast<std::size_t>(table.num_columns()));
  std::iota(keys.begin(), keys.end(), 0);
  return cudf::unique(
           table, keys, cudf::duplicate_keep_option::KEEP_FIRST, cudf::null_equality::EQUAL, stream)
    ->num_rows();
}

bool contains(std::vector<cudf::size_type> const& v, cudf::size_type x)
{
  return std::find(v.begin(), v.end(), x) != v.end();
}

std::string bounds_string(value_bounds const& b)
{
  return "[" + int128_to_string(b.min) + ", " + int128_to_string(b.max) + "]";
}

/// The smallest and largest non-NULL value of @p column; nullopt when it has none.
std::optional<value_bounds> measured_bounds(cudf::column_view const& column,
                                            ::cuda::stream_ref stream)
{
  if (column.size() == column.null_count()) { return std::nullopt; }
  auto const [lo, hi] = cudf::minmax(column, stream);
  return value_bounds{cudf::type_dispatcher(column.type(), scalar_integer_fn{}, *lo, stream),
                      cudf::type_dispatcher(column.type(), scalar_integer_fn{}, *hi, stream)};
}

std::string check_column_bounds(cudf::table_view const& table,
                                batch_properties const& properties,
                                ::cuda::stream_ref stream)
{
  for (std::size_t c = 0; c < properties.column_bounds.size(); ++c) {
    auto const& b = properties.column_bounds[c];
    if (!b) { continue; }
    if (c >= static_cast<std::size_t>(table.num_columns())) {
      return "bounded column out of range";
    }
    auto const column = table.column(static_cast<cudf::size_type>(c));
    if (!bounds_apply(column.type())) {
      return "column " + std::to_string(c) + " is not of a type bounds apply to";
    }
    if (b->min > b->max) { return "column " + std::to_string(c) + " has empty bounds"; }
    auto const measured = measured_bounds(column, stream);
    if (measured && (measured->min < b->min || measured->max > b->max)) {
      return "column " + std::to_string(c) + " values " + bounds_string(*measured) +
             " outside bounds " + bounds_string(*b);
    }
  }
  return {};
}

std::string check_ordering(cudf::table_view const& table,
                           batch_properties const& ordering,
                           ::cuda::stream_ref stream)
{
  if (ordering.keys.empty()) {
    if (ordering.leading_unique || ordering.bounds || ordering.stream_bounds ||
        !ordering.determined.empty()) {
      return "order fields set without keys";
    }
    return {};
  }
  for (auto k : ordering.keys) {
    if (k < 0 || k >= table.num_columns()) { return "key column out of range"; }
  }
  auto const leading = table.column(ordering.keys.front());
  if (leading.has_nulls()) { return "leading key has nulls"; }
  if (!cudf::is_fixed_width(leading.type()) || cudf::is_floating_point(leading.type())) {
    return "leading key is not an integer type";
  }
  if (table.num_rows() < 1) { return {}; }
  std::vector<cudf::column_view> key_cols;
  for (auto k : ordering.keys) {
    key_cols.push_back(table.column(k));
  }
  std::vector<cudf::order> const orders(key_cols.size(), cudf::order::ASCENDING);
  std::vector<cudf::null_order> const null_orders(key_cols.size(), cudf::null_order::AFTER);
  if (!cudf::is_sorted(cudf::table_view(key_cols), orders, null_orders, stream)) {
    return "rows not sorted on keys";
  }
  auto const leading_groups = run_count(cudf::table_view({leading}), stream);
  if (ordering.leading_unique && leading_groups != table.num_rows()) {
    return "leading key not unique";
  }
  if (!ordering.determined.empty()) {
    std::vector<cudf::column_view> cols{leading};
    for (auto d : ordering.determined) {
      if (d < 0 || d >= table.num_columns()) { return "determined column out of range"; }
      cols.push_back(table.column(d));
    }
    // Within one batch, rows sharing a leading value sit together; any determined column that
    // varies within such a run splits it into more groups.
    if (run_count(cudf::table_view(cols), stream) != leading_groups) {
      return "determined column not a function of the leading key";
    }
  }
  if (ordering.bounds || ordering.stream_bounds) {
    auto const measured = measured_bounds(leading, stream);
    for (auto const& b : {ordering.bounds, ordering.stream_bounds}) {
      if (b && measured && (measured->min < b->min || measured->max > b->max)) {
        return "leading key " + bounds_string(*measured) + " outside bounds " + bounds_string(*b);
      }
    }
  }
  return {};
}

}  // namespace

bool bounds_apply(cudf::data_type type)
{
  return cudf::is_fixed_width(type) && !cudf::is_floating_point(type) &&
         type.id() != cudf::type_id::BOOL8;
}

std::optional<value_bounds> batch_properties::bounds_of(cudf::size_type column) const
{
  if (column < 0 || static_cast<std::size_t>(column) >= column_bounds.size()) {
    return std::nullopt;
  }
  return column_bounds[static_cast<std::size_t>(column)];
}

std::optional<std::uint64_t> batch_properties::max_abs_of(cudf::size_type column) const
{
  auto const b = bounds_of(column);
  if (!b) { return std::nullopt; }
  auto const magnitude = [](__int128_t v) {
    return v < 0 ? -static_cast<__uint128_t>(v) : static_cast<__uint128_t>(v);
  };
  auto const m = std::max(magnitude(b->min), magnitude(b->max));
  if (m > std::numeric_limits<std::uint64_t>::max()) { return std::nullopt; }
  return static_cast<std::uint64_t>(m);
}

bool batch_properties::empty() const
{
  return keys.empty() &&
         std::ranges::none_of(column_bounds, [](auto const& b) { return b.has_value(); });
}

std::string batch_properties::to_string() const
{
  std::ostringstream os;
  os << "keys=[";
  for (std::size_t i = 0; i < keys.size(); ++i) {
    os << (i ? "," : "") << keys[i];
  }
  os << "]";
  if (leading_unique) { os << " unique"; }
  if (bounds) {
    os << " bounds=[" << int128_to_string(bounds->min) << "," << int128_to_string(bounds->max)
       << "]";
  }
  if (stream_bounds) {
    os << " stream=[" << int128_to_string(stream_bounds->min) << ","
       << int128_to_string(stream_bounds->max) << "]";
  }
  if (!determined.empty()) {
    os << " determined=[";
    for (std::size_t i = 0; i < determined.size(); ++i) {
      os << (i ? "," : "") << determined[i];
    }
    os << "]";
  }
  bool first = true;
  for (std::size_t c = 0; c < column_bounds.size(); ++c) {
    if (!column_bounds[c]) { continue; }
    os << (first ? " columns={" : ", ") << c << ":" << bounds_string(*column_bounds[c]);
    first = false;
  }
  if (!first) { os << "}"; }
  return os.str();
}

batch_properties_ptr properties_of(cucascade::data_batch const& batch)
{
  return std::dynamic_pointer_cast<const batch_properties>(batch.get_properties());
}

batch_properties_ptr properties_of(cucascade::read_only_data_batch const& batch)
{
  return std::dynamic_pointer_cast<const batch_properties>(batch.get_properties());
}

batch_properties_ptr ordering_of(cucascade::data_batch const& batch)
{
  auto properties = properties_of(batch);
  return properties && properties->ordered() ? properties : nullptr;
}

batch_properties_ptr ordering_of(cucascade::read_only_data_batch const& batch)
{
  auto properties = properties_of(batch);
  return properties && properties->ordered() ? properties : nullptr;
}

std::shared_ptr<cucascade::data_batch> const& attach_properties(
  std::shared_ptr<cucascade::data_batch> const& batch, batch_properties_ptr properties)
{
  if (properties && properties->empty()) { properties.reset(); }
  if (batch) { batch->set_properties(std::move(properties)); }
  return batch;
}

batch_properties_ptr remap_properties(batch_properties const& input,
                                      std::span<cudf::size_type const> source)
{
  auto output_of = [&](cudf::size_type in) -> cudf::size_type {
    for (std::size_t j = 0; j < source.size(); ++j) {
      if (source[j] == in) { return static_cast<cudf::size_type>(j); }
    }
    return -1;
  };
  auto out = std::make_shared<batch_properties>();
  for (auto k : input.keys) {
    auto const j = output_of(k);
    if (j < 0) { break; }
    out->keys.push_back(j);
  }
  if (out->ordered()) {
    out->leading_unique = input.leading_unique;
    out->bounds         = input.bounds;
    out->stream_bounds  = input.stream_bounds;
    for (auto d : input.determined) {
      auto const j = output_of(d);
      if (j >= 0) { out->determined.push_back(j); }
    }
  }
  for (std::size_t j = 0; j < source.size(); ++j) {
    auto const b = source[j] < 0 ? std::nullopt : input.bounds_of(source[j]);
    if (!b) { continue; }
    out->column_bounds.resize(source.size());
    out->column_bounds[j] = b;
  }
  return out->empty() ? nullptr : out;
}

batch_properties_ptr unordered(batch_properties const& input)
{
  auto out           = std::make_shared<batch_properties>();
  out->column_bounds = input.column_bounds;
  return out->empty() ? nullptr : out;
}

bool ordering_groups(batch_properties const& ordering, std::span<cudf::size_type const> group)
{
  if (ordering.keys.empty() || group.empty()) { return false; }
  auto in_group = [&](cudf::size_type c) {
    return std::find(group.begin(), group.end(), c) != group.end();
  };
  // Rows equal on a prefix of the keys sit together; a group column must be in the prefix the
  // group holds, or be a function of the leading key.
  std::size_t prefix = 0;
  while (prefix < ordering.keys.size() && in_group(ordering.keys[prefix])) {
    ++prefix;
  }
  if (prefix == 0) { return false; }
  std::vector<cudf::size_type> const held(ordering.keys.begin(),
                                          ordering.keys.begin() + static_cast<long>(prefix));
  for (auto g : group) {
    if (!contains(held, g) && !contains(ordering.determined, g)) { return false; }
  }
  return true;
}

std::optional<value_bounds> ascending_bounds(cudf::column_view const& column,
                                             ::cuda::stream_ref stream)
{
  if (column.size() == 0 || column.has_nulls() || !cudf::is_fixed_width(column.type()) ||
      cudf::is_floating_point(column.type()) || !op::keys_ascending(column, stream)) {
    return std::nullopt;
  }
  auto const first = cudf::get_element(column, 0, stream);
  auto const last  = cudf::get_element(column, column.size() - 1, stream);
  return value_bounds{cudf::type_dispatcher(column.type(), scalar_integer_fn{}, *first, stream),
                      cudf::type_dispatcher(column.type(), scalar_integer_fn{}, *last, stream)};
}

bool properties_hold(cudf::table_view const& table,
                     batch_properties const& properties,
                     ::cuda::stream_ref stream)
{
  return check_ordering(table, properties, stream).empty() &&
         check_column_bounds(table, properties, stream).empty();
}

void verify_properties(cudf::table_view const& table,
                       batch_properties const& properties,
                       char const* where,
                       ::cuda::stream_ref stream)
{
  auto why = check_ordering(table, properties, stream);
  if (why.empty()) { why = check_column_bounds(table, properties, stream); }
  if (!why.empty()) {
    throw std::logic_error(std::string("batch_properties_verify: ") + where + ": " + why + " (" +
                           properties.to_string() + ")");
  }
}

}  // namespace sirius::data
