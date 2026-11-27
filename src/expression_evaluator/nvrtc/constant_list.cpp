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

#include <cudf/cudf_utils.hpp>

#include <expression_evaluator/nvrtc/constant_list.hpp>
#include <expression_evaluator/nvrtc/device_runtime/abi_constants.cuh>
#include <expression_evaluator/nvrtc/kernel_scalar.hpp>
#include <sirius/exception.hpp>

#include <algorithm>
#include <concepts>
#include <cstring>
#include <limits>
#include <memory>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace sirius::nvrtc {

namespace {

/** @brief A fixed-width payload type of a Register Value. */
template <typename T>
concept fixed_width_element = std::is_arithmetic_v<T> || std::same_as<T, __int128_t>;

/**
 * @brief Whether @p a orders before @p b as the device runtime's `constant_list_contains` orders
 *        the elements of a list: DuckDB's order, in which NaN is above every other value.
 */
template <fixed_width_element T>
[[nodiscard]] constexpr bool orders_before(T a, T b) noexcept
{
  if constexpr (std::floating_point<T>) {
    bool const a_is_nan = a != a;
    bool const b_is_nan = b != b;
    return !a_is_nan && (b_is_nan || a < b);
  } else {
    return a < b;
  }
}

/** @brief DuckDB's equality, by which a list keeps one of the values that are equal. */
template <fixed_width_element T>
[[nodiscard]] constexpr bool equal_elements(T a, T b) noexcept
{
  return !orders_before(a, b) && !orders_before(b, a);
}

/** @brief Returns @p count as the 32-bit count the kernel takes. */
[[nodiscard]] std::int32_t kernel_count(std::size_t count)
{
  if (count > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    throw internal_exception("[nvrtc] a Constant List of {} values exceeds the kernel ABI", count);
  }
  return static_cast<std::int32_t>(count);
}

template <fixed_width_element T>
[[nodiscard]] encoded_constant_list encode_fixed_width(
  cudf::data_type element_type, std::span<sirius::ast::constant const* const> values)
{
  // An array, because `std::vector<bool>` is not one.
  auto const storage = std::make_unique<T[]>(values.size());
  std::span<T> const elements{storage.get(), values.size()};
  std::ranges::transform(values, elements.begin(), [&](auto const* value) {
    return std::get<T>(to_kernel_scalar(element_type, value->payload));
  });
  std::ranges::sort(elements, [](T a, T b) { return orders_before(a, b); });
  auto const repeated =
    std::ranges::unique(elements, [](T a, T b) { return equal_elements(a, b); });
  auto const distinct = elements.first(elements.size() - repeated.size());

  encoded_constant_list encoded;
  encoded.count     = kernel_count(distinct.size());
  encoded.alignment = alignof(T);
  encoded.bytes.resize(distinct.size_bytes());
  std::memcpy(encoded.bytes.data(), distinct.data(), distinct.size_bytes());
  return encoded;
}

[[nodiscard]] encoded_constant_list encode_strings(
  cudf::data_type element_type, std::span<sirius::ast::constant const* const> values)
{
  std::vector<std::string_view> strings;
  strings.reserve(values.size());
  for (auto const* value : values) {
    strings.push_back(std::get<std::string_view>(to_kernel_scalar(element_type, value->payload)));
  }
  // A `std::string_view` compares its bytes as unsigned values, as the device search does.
  std::ranges::sort(strings, {}, [](std::string_view s) { return std::pair{s.size(), s}; });
  auto const repeated = std::ranges::unique(strings);
  strings.erase(repeated.begin(), repeated.end());

  std::size_t block_size = strings.size() * sizeof(abi::str_list_entry);
  for (auto const s : strings) {
    block_size += s.size();
  }
  if (block_size > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw internal_exception("[nvrtc] a STRING Constant List of {} bytes exceeds the kernel ABI",
                             block_size);
  }

  encoded_constant_list encoded;
  encoded.count     = kernel_count(strings.size());
  encoded.alignment = alignof(abi::str_list_entry);
  encoded.bytes.reserve(block_size);
  encoded.bytes.resize(strings.size() * sizeof(abi::str_list_entry));
  auto* entry_bytes = encoded.bytes.data();
  auto offset       = encoded.bytes.size();
  for (auto const s : strings) {
    abi::str_list_entry const entry{static_cast<int>(offset), static_cast<int>(s.size())};
    std::memcpy(entry_bytes, &entry, sizeof(entry));
    entry_bytes += sizeof(entry);
    offset += s.size();
  }
  for (auto const s : strings) {
    encoded.bytes.append(s);
  }
  return encoded;
}

}  // namespace

std::size_t constant_list_inline_limit(cudf::data_type element_type) noexcept
{
  // A fixed-width limit is the longest list whose comparisons took no longer than the search of a
  // list one value longer, measured on a GB300 with NVRTC 13.4 over 16M rows; what an equality
  // costs there differs by type. A string comparison ends at the first difference, so which form
  // is faster for a short string list depends on the data, and 8 keeps the lists of TPC-H compared
  // value by value. "Constant Lists" in docs/super-sirius/expression-executor.md has the numbers.
  switch (element_type.id()) {
    case cudf::type_id::STRING: return 8;
    case cudf::type_id::FLOAT64: return 4;
    case cudf::type_id::DECIMAL128: return 8;
    default: return 24;
  }
}

in_list_operands partition_in_list(sirius::ast::in_list const& expr, cudf::data_type probe_type)
{
  auto const is_null = [](sirius::ast::node const& value) {
    return value.holds<sirius::ast::constant>() &&
           std::holds_alternative<sirius::null_value>(value.get<sirius::ast::constant>().payload);
  };
  auto const listable = [&](sirius::ast::node const& value) -> sirius::ast::constant const* {
    if (!value.holds<sirius::ast::constant>() || is_null(value)) { return nullptr; }
    auto const& constant = value.get<sirius::ast::constant>();
    return sirius::get_cudf_type(constant.return_type()) == probe_type ? &constant : nullptr;
  };
  auto const listable_count = static_cast<std::size_t>(std::ranges::count_if(
    expr.values, [&](auto const& value) { return listable(*value) != nullptr; }));
  bool const lists          = listable_count > constant_list_inline_limit(probe_type);

  in_list_operands operands;
  bool has_null = false;
  for (auto const& value : expr.values) {
    if (auto const* constant = lists ? listable(*value) : nullptr) {
      operands.listed.push_back(constant);
    } else if (!is_null(*value) || !std::exchange(has_null, true)) {
      operands.compared.push_back(value.get());
    }
  }
  return operands;
}

encoded_constant_list encode_constant_list(cudf::data_type element_type,
                                           std::span<sirius::ast::constant const* const> values)
{
  if (values.empty()) {
    throw internal_exception("[nvrtc] a Constant List holds at least one value");
  }
  return std::visit(
    [&]<typename T>(T const&) {
      if constexpr (std::same_as<T, std::string_view>) {
        return encode_strings(element_type, values);
      } else {
        return encode_fixed_width<T>(element_type, values);
      }
    },
    to_kernel_scalar(element_type, values.front()->payload));
}

}  // namespace sirius::nvrtc
