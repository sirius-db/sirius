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

/**
 * @file test_nvrtc_in_list.cpp
 * @brief IN and NOT IN in the `NVRTC_JIT` kernels return DuckDB's value or NULL for every row,
 *        whatever the length of the list, and the length of a long list is not part of the kernel.
 *
 * Every expectation comes from a host oracle that applies DuckDB's rule: a NULL probe gives NULL;
 * a probe equal to a non-NULL list value gives TRUE; any other probe gives NULL when the list holds
 * a NULL and FALSE otherwise; NOT IN negates the value and keeps the NULL. Equality is DuckDB's:
 * all NaNs are equal and `-0.0` equals `0.0`. The lists are shuffled and repeat values.
 */

#include "ast_test_support.hpp"
#include "codegen/jit/kernel_cache.hpp"
#include "codegen/jit/nvrtc_compiler.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/cudf_utils.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>
#include <expression_evaluator/nvrtc/constant_list.hpp>
#include <expression_evaluator/nvrtc/nvrtc_project_sink.hpp>
#include <expression_evaluator/nvrtc/string_constant_cache.hpp>
#include <helper/logical_type.hpp>
#include <sirius/exception.hpp>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

using namespace sirius::expr_test;
using sirius::logical_type;
using sirius::type_id;

namespace {

/** The device resources of one test case and the sink options that use them. */
struct device_fixture {
  // Stream-ordered, so that freeing a sink's buffers never waits on the host for the stream.
  rmm::mr::cuda_async_memory_resource mr;
  rmm::cuda_stream stream;
  sirius::nvrtc::string_constant_cache constants;

  [[nodiscard]] sirius::nvrtc::sink_options options() const
  {
    return sirius::nvrtc::sink_options{.string_constants = &constants};
  }
};

[[nodiscard]] rmm::device_buffer make_mask(std::vector<bool> const& valid,
                                           cudf::size_type& null_count,
                                           device_fixture& gpu)
{
  auto const rows = static_cast<cudf::size_type>(valid.size());
  // cuDF reads masks in 64-byte padded units, so the buffer has the padded allocation size.
  std::vector<cudf::bitmask_type> host(
    cudf::bitmask_allocation_size_bytes(rows) / sizeof(cudf::bitmask_type), 0U);
  null_count = 0;
  for (cudf::size_type i = 0; i < rows; ++i) {
    if (valid[i]) {
      host[i / 32] |= 1U << (i % 32);
    } else {
      ++null_count;
    }
  }
  rmm::device_buffer mask(host.size() * sizeof(cudf::bitmask_type), gpu.stream, gpu.mr);
  REQUIRE(cudaMemcpy(mask.data(), host.data(), mask.size(), cudaMemcpyHostToDevice) == cudaSuccess);
  return mask;
}

/** Returns a column of @p type holding @p values; an empty @p valid makes it non-nullable. */
template <typename T>
[[nodiscard]] std::unique_ptr<cudf::column> make_column(cudf::data_type type,
                                                        std::vector<T> const& values,
                                                        std::vector<bool> const& valid,
                                                        device_fixture& gpu)
{
  auto const rows            = static_cast<cudf::size_type>(values.size());
  cudf::size_type null_count = 0;
  auto mask = valid.empty() ? rmm::device_buffer{} : make_mask(valid, null_count, gpu);
  std::unique_ptr<cudf::column> column;
  if (cudf::is_timestamp(type)) {
    column =
      cudf::make_timestamp_column(type, rows, std::move(mask), null_count, gpu.stream, gpu.mr);
  } else if (cudf::is_fixed_point(type)) {
    column =
      cudf::make_fixed_point_column(type, rows, std::move(mask), null_count, gpu.stream, gpu.mr);
  } else {
    column = cudf::make_numeric_column(type, rows, std::move(mask), null_count, gpu.stream, gpu.mr);
  }
  // `std::vector<bool>` has no contiguous storage.
  if constexpr (std::is_same_v<T, bool>) {
    std::vector<std::uint8_t> const bytes(values.begin(), values.end());
    REQUIRE(cudaMemcpy(column->mutable_view().head<std::uint8_t>(),
                       bytes.data(),
                       bytes.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
  } else {
    REQUIRE(cudaMemcpy(column->mutable_view().head<T>(),
                       values.data(),
                       values.size() * sizeof(T),
                       cudaMemcpyHostToDevice) == cudaSuccess);
  }
  return column;
}

[[nodiscard]] std::unique_ptr<cudf::column> make_column(cudf::data_type,
                                                        std::vector<std::string> const& values,
                                                        std::vector<bool> const& valid,
                                                        device_fixture& gpu)
{
  auto const rows = static_cast<cudf::size_type>(values.size());
  std::vector<std::int32_t> offsets(values.size() + 1, 0);
  std::string chars;
  for (std::size_t i = 0; i < values.size(); ++i) {
    offsets[i] = static_cast<std::int32_t>(chars.size());
    if (valid.empty() || valid[i]) { chars += values[i]; }
  }
  offsets[values.size()] = static_cast<std::int32_t>(chars.size());
  auto offsets_column    = make_column(cudf::data_type{cudf::type_id::INT32}, offsets, {}, gpu);
  rmm::device_buffer chars_buffer(chars.size(), gpu.stream, gpu.mr);
  if (!chars.empty()) {
    REQUIRE(cudaMemcpy(chars_buffer.data(), chars.data(), chars.size(), cudaMemcpyHostToDevice) ==
            cudaSuccess);
  }
  cudf::size_type null_count = 0;
  auto mask = valid.empty() ? rmm::device_buffer{} : make_mask(valid, null_count, gpu);
  return cudf::make_strings_column(
    rows, std::move(offsets_column), std::move(chars_buffer), null_count, std::move(mask));
}

/** DuckDB's equality: all NaNs are equal, and `-0.0` equals `0.0`. */
template <typename T>
[[nodiscard]] bool sql_equal(T const& a, T const& b)
{
  if constexpr (std::is_floating_point_v<T>) {
    return (a != a && b != b) || a == b;
  } else {
    return a == b;
  }
}

/** One element type: its SQL type, its constants, and the values the tests draw from. */
template <typename T>
struct element_type {
  std::string name;
  logical_type sql;
  /** Returns the constant payload of a value. */
  std::function<sirius::value(T const&)> payload;
  /** Returns value number `i` of the type; small types repeat. */
  std::function<T(std::uint32_t)> nth;
};

/** The shape of one IN list and of the probe column it is tested against. */
struct list_shape {
  std::size_t length;          ///< Non-NULL values in the list, repeats included.
  bool list_has_null{false};   ///< Whether the list also holds NULLs (two of them).
  bool negated{false};         ///< NOT IN.
  bool nullable_probe{false};  ///< Whether every seventh probe is NULL.
  cudf::size_type rows{4097};
  bool sliced{false};  ///< Whether the probe is a slice that starts 5 rows into its column.
};

/** What DuckDB returns for a row: TRUE, FALSE, or NULL (nullopt). */
template <typename T>
[[nodiscard]] std::optional<bool> sql_in(std::optional<T> const& probe,
                                         std::vector<T> const& list,
                                         list_shape const& shape)
{
  if (!probe) { return std::nullopt; }
  bool const found =
    std::ranges::any_of(list, [&](T const& value) { return sql_equal(value, *probe); });
  if (!found && shape.list_has_null) { return std::nullopt; }
  return found != shape.negated;
}

/** `probe [NOT] IN (list)` over column 0, with the NULLs of @p shape among the values. */
template <typename T>
[[nodiscard]] std::unique_ptr<ast_node> make_in_list(element_type<T> const& type,
                                                     std::vector<T> const& list,
                                                     list_shape const& shape)
{
  std::vector<std::unique_ptr<ast_node>> values;
  for (std::size_t i = 0; i < list.size(); ++i) {
    // One NULL near the front and one in the middle.
    if (shape.list_has_null && (i == 1 || i == list.size() / 2)) {
      values.push_back(make_null_const(type.sql));
    }
    values.push_back(
      std::make_unique<ast_node>(sirius::ast::constant{type.payload(list[i]), type.sql}));
  }
  return make_in(make_ref_typed(0, type.sql), std::move(values), shape.negated);
}

/**
 * Evaluates `probe [NOT] IN (list)` of @p shape as a projection and as a filter and requires
 * DuckDB's value for every row.
 */
template <typename T>
void check_in_list(element_type<T> const& type, list_shape const& shape, device_fixture& gpu)
{
  CAPTURE(type.name,
          shape.length,
          shape.list_has_null,
          shape.negated,
          shape.nullable_probe,
          shape.rows,
          shape.sliced);
  std::mt19937 rng{static_cast<std::uint32_t>(shape.length * 31 + shape.rows)};
  // About half of the domain is in the list, drawn with repeats.
  auto const domain = static_cast<std::uint32_t>(2 * shape.length + 5);
  std::vector<T> list(shape.length);
  for (std::size_t i = 0; i < list.size(); ++i) {
    list[i] = type.nth(rng() % domain);
  }

  auto const leading = shape.sliced ? cudf::size_type{5} : cudf::size_type{0};
  std::vector<T> column_values(static_cast<std::size_t>(leading + shape.rows));
  std::vector<bool> column_valid;
  if (shape.nullable_probe) { column_valid.assign(column_values.size(), true); }
  for (std::size_t i = 0; i < column_values.size(); ++i) {
    column_values[i] = type.nth(rng() % domain);
    if (shape.nullable_probe && i % 7 == 3) { column_valid[i] = false; }
  }
  auto const cudf_type = sirius::require_cudf_type(type.sql);
  auto const column    = make_column(cudf_type, column_values, column_valid, gpu);
  auto const probe     = cudf::slice(column->view(), {leading, leading + shape.rows}).front();
  cudf::table_view const input{{probe}};

  std::vector<std::optional<bool>> expected(static_cast<std::size_t>(shape.rows));
  std::vector<std::int32_t> expected_survivors;
  for (cudf::size_type row = 0; row < shape.rows; ++row) {
    auto const i     = static_cast<std::size_t>(leading + row);
    bool const valid = column_valid.empty() || column_valid[i];
    expected[static_cast<std::size_t>(row)] =
      sql_in(valid ? std::optional<T>{T{column_values[i]}} : std::nullopt, list, shape);
    if (expected[static_cast<std::size_t>(row)] == true) { expected_survivors.push_back(row); }
  }

  auto const expr                        = make_in_list(type, list, shape);
  sirius::ast::node const* const roots[] = {expr.get()};
  auto const projected =
    sirius::nvrtc::evaluate_project_sink(roots, input, gpu.stream, gpu.mr, gpu.options());
  gpu.stream.synchronize();
  auto const result = projected.table->view().column(0);
  REQUIRE(result.size() == shape.rows);
  auto const values = copy_bool_column_to_host(result);
  auto const valid  = copy_valids_to_host(result);
  std::vector<std::optional<bool>> actual(expected.size());
  for (std::size_t row = 0; row < actual.size(); ++row) {
    if (valid[row]) { actual[row] = values[row] != 0U; }
  }
  // Compared as a whole first: a mismatch in a long column would otherwise print every row.
  if (actual != expected) {
    for (std::size_t row = 0; row < actual.size(); ++row) {
      CAPTURE(row);
      REQUIRE(actual[row] == expected[row]);
    }
  }

  auto const filtered = sirius::nvrtc::evaluate_filter_sink(
    *expr, input, input, /*want_survivors=*/true, gpu.stream, gpu.mr, gpu.options());
  gpu.stream.synchronize();
  REQUIRE(filtered.survivors != nullptr);
  CHECK(copy_column_to_host<std::int32_t>(filtered.survivors->view()) == expected_survivors);
}

/** An integer or temporal type whose value number `i` is `first + i * step`, wrapping. */
template <typename T>
[[nodiscard]] element_type<T> stepped_type(std::string name,
                                           logical_type sql,
                                           std::function<sirius::value(T const&)> payload,
                                           T first,
                                           T step)
{
  return element_type<T>{
    std::move(name), std::move(sql), std::move(payload), [=](std::uint32_t i) {
      using U = std::make_unsigned_t<T>;
      return static_cast<T>(static_cast<U>(first) + static_cast<U>(i) * static_cast<U>(step));
    }};
}

template <typename T>
[[nodiscard]] sirius::value plain_payload(T const& value)
{
  return sirius::value{value};
}

/** A floating-point type whose first values are the ones DuckDB's equality treats specially. */
template <typename T>
[[nodiscard]] element_type<T> floating_type(std::string name, type_id id)
{
  return element_type<T>{
    std::move(name), logical_type::make(id), plain_payload<T>, [](std::uint32_t i) {
      switch (i) {
        case 0: return std::numeric_limits<T>::quiet_NaN();
        case 1: return -std::numeric_limits<T>::quiet_NaN();
        case 2: return T{0};
        case 3: return -T{0};
        case 4: return std::numeric_limits<T>::infinity();
        case 5: return -std::numeric_limits<T>::infinity();
        default: return (static_cast<T>(i) - T{600}) * T{0.25};
      }
    }};
}

/** Strings of several lengths, with the empty string, bytes of 0x80 and above, and a NUL byte. */
[[nodiscard]] element_type<std::string> string_type()
{
  return element_type<std::string>{"VARCHAR",
                                   logical_type::make(type_id::VARCHAR),
                                   plain_payload<std::string>,
                                   [](std::uint32_t i) {
                                     using namespace std::string_literals;
                                     switch (i) {
                                       case 0: return ""s;
                                       case 1: return "a\0b"s;
                                       case 2: return "\xff\x80"s;
                                       case 3: return "\x7f"s;
                                       default: {
                                         // The same digits at several lengths, so that strings
                                         // share a prefix or a length.
                                         auto text = std::to_string(i * 2654435761U % 1000U);
                                         return text + std::string(i % 4, 'x');
                                       }
                                     }
                                   }};
}

/** A list one longer than what its type compares one by one, so that it is a Constant List. */
template <typename T>
[[nodiscard]] std::size_t listed_length(element_type<T> const& type)
{
  return sirius::nvrtc::constant_list_inline_limit(sirius::require_cudf_type(type.sql)) + 1;
}

/**
 * Checks a list at the longest length that is compared one by one, a list one longer, which is a
 * Constant List, and a long one, over a probe without NULLs and a list without NULLs, and with
 * both and NOT IN.
 */
template <typename T>
void check_element_type(element_type<T> const& type, device_fixture& gpu)
{
  auto const listed = listed_length(type);
  for (auto const length : {listed - 1, listed, std::size_t{2000}}) {
    check_in_list(type, list_shape{.length = length}, gpu);
    check_in_list(
      type,
      list_shape{.length = length, .list_has_null = true, .negated = true, .nullable_probe = true},
      gpu);
  }
}

template <typename T>
[[nodiscard]] element_type<T> decimal_type(std::string name,
                                           std::uint8_t precision,
                                           std::uint8_t scale,
                                           std::function<sirius::value(T const&)> payload,
                                           T first,
                                           T step)
{
  // 128-bit values have no unsigned counterpart in the standard library, and none of these wraps.
  return element_type<T>{
    std::move(name),
    logical_type::make_decimal(precision, scale),
    std::move(payload),
    [=](std::uint32_t i) { return static_cast<T>(first + step * static_cast<T>(i)); }};
}

}  // namespace

TEST_CASE("nvrtc_jit - IN and NOT IN over integer lists return DuckDB's value for every row",
          "[nvrtc_jit][in_list]")
{
  device_fixture gpu;
  check_element_type(
    stepped_type<std::int8_t>(
      "TINYINT", logical_type::make(type_id::TINYINT), plain_payload<std::int8_t>, -128, 3),
    gpu);
  check_element_type(
    stepped_type<std::int16_t>(
      "SMALLINT", logical_type::make(type_id::SMALLINT), plain_payload<std::int16_t>, -32768, 17),
    gpu);
  check_element_type(stepped_type<std::int32_t>("INTEGER",
                                                logical_type::make(type_id::INTEGER),
                                                plain_payload<std::int32_t>,
                                                std::numeric_limits<std::int32_t>::min(),
                                                1'000'003),
                     gpu);
  check_element_type(stepped_type<std::int64_t>("BIGINT",
                                                logical_type::make(type_id::BIGINT),
                                                plain_payload<std::int64_t>,
                                                std::numeric_limits<std::int64_t>::min(),
                                                4'000'000'000'000'037),
                     gpu);
  check_element_type(
    stepped_type<std::uint8_t>(
      "UTINYINT", logical_type::make(type_id::UTINYINT), plain_payload<std::uint8_t>, 0, 5),
    gpu);
  check_element_type(
    stepped_type<std::uint16_t>(
      "USMALLINT", logical_type::make(type_id::USMALLINT), plain_payload<std::uint16_t>, 0, 29),
    gpu);
  check_element_type(stepped_type<std::uint32_t>("UINTEGER",
                                                 logical_type::make(type_id::UINTEGER),
                                                 plain_payload<std::uint32_t>,
                                                 0,
                                                 2'000'003),
                     gpu);
  check_element_type(stepped_type<std::uint64_t>("UBIGINT",
                                                 logical_type::make(type_id::UBIGINT),
                                                 plain_payload<std::uint64_t>,
                                                 0,
                                                 9'000'000'000'000'011ULL),
                     gpu);
  check_element_type(element_type<bool>{"BOOLEAN",
                                        logical_type::make(type_id::BOOLEAN),
                                        plain_payload<bool>,
                                        [](std::uint32_t i) { return i % 3 == 0; }},
                     gpu);
}

TEST_CASE("nvrtc_jit - IN and NOT IN over FLOAT and DOUBLE lists use DuckDB's equality",
          "[nvrtc_jit][in_list]")
{
  device_fixture gpu;
  check_element_type(floating_type<float>("FLOAT", type_id::FLOAT), gpu);
  check_element_type(floating_type<double>("DOUBLE", type_id::DOUBLE), gpu);
}

TEST_CASE("nvrtc_jit - IN and NOT IN over DATE, TIMESTAMP and DECIMAL lists return DuckDB's value",
          "[nvrtc_jit][in_list]")
{
  device_fixture gpu;
  check_element_type(stepped_type<std::int32_t>(
                       "DATE",
                       logical_type::make(type_id::DATE),
                       [](std::int32_t const& v) { return sirius::value{sirius::date_value{v}}; },
                       -40'000,
                       37),
                     gpu);
  check_element_type(
    stepped_type<std::int64_t>(
      "TIMESTAMP_S",
      logical_type::make(type_id::TIMESTAMP_SEC),
      [](std::int64_t const& v) { return sirius::value{sirius::timestamp_sec_value{v}}; },
      -5'000'000'000,
      86'399),
    gpu);
  check_element_type(
    stepped_type<std::int64_t>(
      "TIMESTAMP_MS",
      logical_type::make(type_id::TIMESTAMP_MS),
      [](std::int64_t const& v) { return sirius::value{sirius::timestamp_ms_value{v}}; },
      -5'000'000'000'000,
      86'399'999),
    gpu);
  check_element_type(
    stepped_type<std::int64_t>(
      "TIMESTAMP",
      logical_type::make(type_id::TIMESTAMP),
      [](std::int64_t const& v) { return sirius::value{sirius::timestamp_us_value{v}}; },
      -5'000'000'000'000'000,
      86'399'999'999),
    gpu);
  check_element_type(
    stepped_type<std::int64_t>(
      "TIMESTAMP_NS",
      logical_type::make(type_id::TIMESTAMP_NS),
      [](std::int64_t const& v) { return sirius::value{sirius::timestamp_ns_value{v}}; },
      -5'000'000'000'000'000'000,
      86'399'999'999'999),
    gpu);
  check_element_type(decimal_type<std::int32_t>(
                       "DECIMAL(9,2)",
                       9,
                       2,
                       [](std::int32_t const& v) { return sirius::value{sirius::decimal32{v, 2}}; },
                       -99'999'999,
                       40'009),
                     gpu);
  check_element_type(decimal_type<std::int64_t>(
                       "DECIMAL(18,4)",
                       18,
                       4,
                       [](std::int64_t const& v) { return sirius::value{sirius::decimal64{v, 4}}; },
                       -99'999'999'999'999'999,
                       40'000'000'000'009),
                     gpu);
  // Values on both sides of zero that need more than 64 bits.
  auto const wide_step = static_cast<__int128_t>(1'000'000'000'000'000'000) * 1'000'003;
  check_element_type(decimal_type<__int128_t>(
                       "DECIMAL(38,6)",
                       38,
                       6,
                       [](__int128_t const& v) { return sirius::value{sirius::decimal128{v, 6}}; },
                       -wide_step * 2001,
                       wide_step),
                     gpu);
  check_element_type(
    element_type<__int128_t>{
      "HUGEINT",
      logical_type::make(type_id::HUGEINT),
      [](__int128_t const& v) { return sirius::value{sirius::decimal128{v, 0}}; },
      [=](std::uint32_t i) { return wide_step * (static_cast<__int128_t>(i) - 2001) + 7; }},
    gpu);
}

TEST_CASE("nvrtc_jit - IN and NOT IN over string lists compare bytes", "[nvrtc_jit][in_list]")
{
  device_fixture gpu;
  check_element_type(string_type(), gpu);
}

TEST_CASE("nvrtc_jit - a Constant List serves batches of any size and sliced columns",
          "[nvrtc_jit][in_list]")
{
  device_fixture gpu;
  auto const integers = stepped_type<std::int32_t>(
    "INTEGER", logical_type::make(type_id::INTEGER), plain_payload<std::int32_t>, -70'000, 97);
  auto const doubles = floating_type<double>("DOUBLE", type_id::DOUBLE);
  auto const strings = string_type();
  for (auto const rows : {cudf::size_type{1}, cudf::size_type{33}, cudf::size_type{100'003}}) {
    for (bool const sliced : {false, true}) {
      list_shape const shape{.length         = 300,
                             .list_has_null  = true,
                             .nullable_probe = true,
                             .rows           = rows,
                             .sliced         = sliced};
      check_in_list(integers, shape, gpu);
      check_in_list(doubles, shape, gpu);
      check_in_list(strings, shape, gpu);
    }
  }
}

TEST_CASE("nvrtc_jit - the Constant Lists of a kernel share its constant pool with its strings",
          "[nvrtc_jit][in_list]")
{
  device_fixture gpu;
  constexpr cudf::size_type rows = 500;
  auto const int_t               = logical_type::make(type_id::INTEGER);
  auto const varchar_t           = logical_type::make(type_id::VARCHAR);
  auto const wide_t              = logical_type::make_decimal(38, 2);
  std::vector<std::int32_t> ints(rows);
  std::vector<__int128_t> wides(rows);
  std::vector<std::string> strings(rows);
  for (cudf::size_type row = 0; row < rows; ++row) {
    auto const i = static_cast<std::size_t>(row);
    ints[i]      = row;
    wides[i]     = (static_cast<__int128_t>(1) << 70) * (row - 250);
    strings[i]   = "s" + std::to_string(row % 50);
  }
  auto const int_column = make_column(cudf::data_type{cudf::type_id::INT32}, ints, {}, gpu);
  auto const wide_column =
    make_column(cudf::data_type{cudf::type_id::DECIMAL128, -2}, wides, {}, gpu);
  auto const string_column = make_column(cudf::data_type{cudf::type_id::STRING}, strings, {}, gpu);
  cudf::table_view const input{{int_column->view(), wide_column->view(), string_column->view()}};

  // One kernel with a string constant of three bytes, so that the lists that follow it in the
  // pool need padding: a DECIMAL128 list (16-byte elements), a string list and an INTEGER list.
  std::vector<std::unique_ptr<ast_node>> wide_values;
  std::vector<std::unique_ptr<ast_node>> string_values;
  std::vector<std::unique_ptr<ast_node>> int_values;
  for (std::int32_t i = 0; i < 40; ++i) {
    wide_values.push_back(
      make_dec128_const((static_cast<__int128_t>(1) << 70) * (i * 7 - 100), 38, 2));
    string_values.push_back(make_str_const("s" + std::to_string(i * 3)));
    int_values.push_back(make_int_const(i * 11));
  }
  std::vector<std::unique_ptr<ast_node>> exprs;
  exprs.push_back(
    make_cmp(sirius::comparison_type::equal, make_ref_typed(2, varchar_t), make_str_const("s17")));
  exprs.push_back(make_in(make_ref_typed(1, wide_t), std::move(wide_values), false));
  exprs.push_back(make_in(make_ref_typed(2, varchar_t), std::move(string_values), false));
  exprs.push_back(make_in(make_ref_typed(0, int_t), std::move(int_values), true));
  std::vector<sirius::ast::node const*> roots;
  for (auto const& expr : exprs) {
    roots.push_back(expr.get());
  }
  auto const projected =
    sirius::nvrtc::evaluate_project_sink(roots, input, gpu.stream, gpu.mr, gpu.options());
  gpu.stream.synchronize();

  auto const is_s17      = copy_bool_column_to_host(projected.table->view().column(0));
  auto const in_wides    = copy_bool_column_to_host(projected.table->view().column(1));
  auto const in_strings  = copy_bool_column_to_host(projected.table->view().column(2));
  auto const not_in_ints = copy_bool_column_to_host(projected.table->view().column(3));
  for (cudf::size_type row = 0; row < rows; ++row) {
    CAPTURE(row);
    auto const i = static_cast<std::size_t>(row);
    // `wides` is `row - 250` and the list `7 i - 100`, in units of 2^70.
    bool const wide_listed   = (row - 150) % 7 == 0 && row - 150 >= 0 && (row - 150) / 7 < 40;
    bool const string_listed = (row % 50) % 3 == 0;
    bool const int_listed    = row % 11 == 0 && row / 11 < 40;
    if ((is_s17[i] != 0U) != (row % 50 == 17) || (in_wides[i] != 0U) != wide_listed ||
        (in_strings[i] != 0U) != string_listed || (not_in_ints[i] != 0U) == int_listed) {
      FAIL("row " << row << " differs from the lists");
    }
  }
}

TEST_CASE("nvrtc_jit - the length and the values of a long IN list are not part of the kernel",
          "[nvrtc_jit][in_list]")
{
  device_fixture gpu;
  constexpr cudf::size_type rows = 1000;
  std::vector<std::int32_t> column_values(rows);
  for (cudf::size_type row = 0; row < rows; ++row) {
    column_values[static_cast<std::size_t>(row)] = row;
  }
  auto const column = make_column(cudf::data_type{cudf::type_id::INT32}, column_values, {}, gpu);
  cudf::table_view const input{{column->view()}};
  auto const int_t = logical_type::make(type_id::INTEGER);

  // Starts from no kernel, so that the first evaluation below loads exactly its own.
  codegen::jit::KernelCache::instance().clear();
  auto const loads_before = codegen::jit::compile_stats().loads;
  for (std::int32_t length = 41; length <= 80; ++length) {
    CAPTURE(length);
    // The multiples of `length - 38` below 1000 in the list are the rows that survive.
    std::vector<std::unique_ptr<ast_node>> values;
    for (std::int32_t i = 0; i < length; ++i) {
      values.push_back(make_int_const(i * (length - 38)));
    }
    auto const expr = make_in(make_ref_typed(0, int_t), std::move(values), /*negated=*/false);
    sirius::ast::node const* const roots[] = {expr.get()};
    auto const projected =
      sirius::nvrtc::evaluate_project_sink(roots, input, gpu.stream, gpu.mr, gpu.options());
    gpu.stream.synchronize();
    auto const found = copy_bool_column_to_host(projected.table->view().column(0));
    for (cudf::size_type row = 0; row < rows; ++row) {
      bool const expected = row % (length - 38) == 0 && row / (length - 38) < length;
      if ((found[static_cast<std::size_t>(row)] != 0U) != expected) {
        CAPTURE(row);
        REQUIRE((found[static_cast<std::size_t>(row)] != 0U) == expected);
      }
    }
  }
  CHECK(codegen::jit::compile_stats().loads == loads_before + 1);
}

TEST_CASE("nvrtc_jit - a long IN list raises and is guarded like any other operand",
          "[nvrtc_jit][in_list]")
{
  device_fixture gpu;
  auto const int_t  = logical_type::make(type_id::INTEGER);
  auto const bool_t = logical_type::make(type_id::BOOLEAN);
  // Row 2 overflows `a + b`; its `a` is the only one above 100.
  std::vector<std::int32_t> const a_values{1, 50, std::numeric_limits<std::int32_t>::max(), 7};
  std::vector<std::int32_t> const b_values{2, 50, 1, 8};
  auto const a = make_column(cudf::data_type{cudf::type_id::INT32}, a_values, {}, gpu);
  auto const b = make_column(cudf::data_type{cudf::type_id::INT32}, b_values, {}, gpu);
  cudf::table_view const input{{a->view(), b->view()}};

  // 3 (row 0) and 15 (row 3) are in the list, 100 (row 1) is not.
  auto const sum_in_list = [&] {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, int_t));
    args.push_back(make_ref_typed(1, int_t));
    std::vector<std::unique_ptr<ast_node>> values;
    for (std::int32_t i = 0; i < 60; ++i) {
      values.push_back(make_int_const(3 * i));
    }
    return make_in(
      make_func(sirius::function_id::add, std::move(args), int_t), std::move(values), false);
  };
  auto const a_is_small = [&] {
    return make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(100));
  };
  auto const project = [&](ast_node const& expr) {
    sirius::ast::node const* const roots[] = {&expr};
    auto result =
      sirius::nvrtc::evaluate_project_sink(roots, input, gpu.stream, gpu.mr, gpu.options());
    gpu.stream.synchronize();
    return result;
  };
  auto const survivors = [&](ast_node const& expr) {
    auto const result = sirius::nvrtc::evaluate_filter_sink(
      expr, input, input, /*want_survivors=*/true, gpu.stream, gpu.mr, gpu.options());
    gpu.stream.synchronize();
    return copy_column_to_host<std::int32_t>(result.survivors->view());
  };

  SECTION("an overflowing probe raises")
  {
    auto const expr = sum_in_list();
    CHECK_THROWS_AS(project(*expr), sirius::invalid_input_exception);
    CHECK_THROWS_AS(survivors(*expr), sirius::invalid_input_exception);
  }

  SECTION("a CASE that does not select the list for the overflowing row does not raise")
  {
    std::vector<sirius::ast::case_expr::when_then> cases;
    cases.push_back({a_is_small(), sum_in_list()});
    auto const expr   = std::make_unique<ast_node>(sirius::ast::case_expr{
      std::move(cases),
      std::make_unique<ast_node>(sirius::ast::constant{sirius::value{false}, bool_t}),
      bool_t});
    auto const result = project(*expr);
    CHECK(copy_bool_column_to_host(result.table->view().column(0)) ==
          std::vector<std::uint8_t>{1, 0, 0, 1});
  }

  SECTION("as a later AND operand of a filter the list runs only for the undecided rows")
  {
    std::vector<std::unique_ptr<ast_node>> operands;
    operands.push_back(a_is_small());
    operands.push_back(sum_in_list());
    auto const expr = make_conj(sirius::ast::conjunction::kind::op_and, std::move(operands));
    CHECK(survivors(*expr) == std::vector<std::int32_t>{0, 3});
  }

  SECTION("as a later AND operand of a projection the list runs on every row and raises")
  {
    std::vector<std::unique_ptr<ast_node>> operands;
    operands.push_back(a_is_small());
    operands.push_back(sum_in_list());
    auto const expr = make_conj(sirius::ast::conjunction::kind::op_and, std::move(operands));
    CHECK_THROWS_AS(project(*expr), sirius::invalid_input_exception);
  }

  SECTION("a list that cannot raise is skipped behind a deciding operand without changing a row")
  {
    std::vector<std::unique_ptr<ast_node>> values;
    for (std::int32_t i = 0; i < 60; ++i) {
      values.push_back(make_int_const(2 * i));
    }
    std::vector<std::unique_ptr<ast_node>> operands;
    operands.push_back(a_is_small());
    operands.push_back(make_in(make_ref_typed(1, int_t), std::move(values), false));
    auto const expr = make_conj(sirius::ast::conjunction::kind::op_and, std::move(operands));
    // b is 2, 50, 1, 8: rows 0, 1 and 3 are in the list and have a small `a`.
    CHECK(survivors(*expr) == std::vector<std::int32_t>{0, 1, 3});
    auto const result = project(*expr);
    CHECK(copy_bool_column_to_host(result.table->view().column(0)) ==
          std::vector<std::uint8_t>{1, 1, 0, 1});
  }
}
