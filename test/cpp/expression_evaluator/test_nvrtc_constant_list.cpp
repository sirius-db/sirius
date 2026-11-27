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
 * @file test_nvrtc_constant_list.cpp
 * @brief GPU-free tests of the host side of a Constant List: which values of an IN list
 *        `partition_in_list` lists, and the bytes `encode_constant_list` gives the kernel.
 */

#include "ast_test_support.hpp"

#include <cudf/types.hpp>

#include <catch.hpp>
#include <expression_evaluator/nvrtc/constant_list.hpp>
#include <expression_evaluator/nvrtc/device_runtime/abi_constants.cuh>
#include <helper/logical_type.hpp>
#include <sirius/exception.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace sirius::expr_test;
using sirius::logical_type;
using sirius::type_id;
using sirius::nvrtc::constant_list_inline_limit;
using sirius::nvrtc::encode_constant_list;
using sirius::nvrtc::partition_in_list;

namespace {

auto const int_t     = logical_type::make(type_id::INTEGER);
auto const bigint_t  = logical_type::make(type_id::BIGINT);
auto const dbl_t     = logical_type::make(type_id::DOUBLE);
auto const varchar_t = logical_type::make(type_id::VARCHAR);

constexpr cudf::data_type int32_type{cudf::type_id::INT32};
constexpr cudf::data_type string_type{cudf::type_id::STRING};

std::unique_ptr<ast_node> make_const(sirius::value payload, logical_type type)
{
  return std::make_unique<ast_node>(sirius::ast::constant{std::move(payload), std::move(type)});
}

/** The IN list `column 0 IN (values)`; only its values matter to the tests. */
sirius::ast::in_list in_list_of(std::vector<std::unique_ptr<ast_node>> values)
{
  return sirius::ast::in_list{make_ref_typed(0, int_t), std::move(values), false};
}

std::vector<std::unique_ptr<ast_node>> int_constants(std::size_t count)
{
  std::vector<std::unique_ptr<ast_node>> values;
  for (std::size_t i = 0; i < count; ++i) {
    values.push_back(make_int_const(static_cast<std::int32_t>(i)));
  }
  return values;
}

/** Owns constants and hands out the borrowed pointers `encode_constant_list` takes. */
class constants {
 public:
  void add(sirius::value payload, logical_type type)
  {
    _nodes.push_back(std::make_unique<sirius::ast::constant>(std::move(payload), std::move(type)));
    _pointers.push_back(_nodes.back().get());
  }

  [[nodiscard]] std::span<sirius::ast::constant const* const> view() const { return _pointers; }

 private:
  std::vector<std::unique_ptr<sirius::ast::constant>> _nodes;
  std::vector<sirius::ast::constant const*> _pointers;
};

/** Reads the elements of a fixed-width block. */
template <typename T>
std::vector<T> elements_of(sirius::nvrtc::encoded_constant_list const& encoded)
{
  REQUIRE(encoded.bytes.size() == static_cast<std::size_t>(encoded.count) * sizeof(T));
  std::vector<T> elements(static_cast<std::size_t>(encoded.count));
  std::memcpy(elements.data(), encoded.bytes.data(), encoded.bytes.size());
  return elements;
}

/** Reads the strings of a STRING block through its entries. */
std::vector<std::string> strings_of(sirius::nvrtc::encoded_constant_list const& encoded)
{
  using entry      = sirius::nvrtc::abi::str_list_entry;
  auto const count = static_cast<std::size_t>(encoded.count);
  REQUIRE(encoded.bytes.size() >= count * sizeof(entry));
  std::vector<std::string> strings;
  for (std::size_t i = 0; i < count; ++i) {
    entry e{};
    std::memcpy(&e, encoded.bytes.data() + i * sizeof(entry), sizeof(entry));
    REQUIRE(e.offset >= static_cast<int>(count * sizeof(entry)));
    REQUIRE(static_cast<std::size_t>(e.offset) + static_cast<std::size_t>(e.len) <=
            encoded.bytes.size());
    strings.emplace_back(encoded.bytes.data() + e.offset, static_cast<std::size_t>(e.len));
  }
  return strings;
}

}  // namespace

TEST_CASE("constant_list - a list with more constants than the inline limit lists them",
          "[nvrtc_jit][constant_list]")
{
  auto const limit = constant_list_inline_limit(int32_type);
  CHECK(limit == 24);
  CHECK(constant_list_inline_limit(cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}) == 24);
  CHECK(constant_list_inline_limit(cudf::data_type{cudf::type_id::DECIMAL64, -2}) == 24);
  CHECK(constant_list_inline_limit(cudf::data_type{cudf::type_id::FLOAT32}) == 24);
  CHECK(constant_list_inline_limit(cudf::data_type{cudf::type_id::FLOAT64}) == 4);
  CHECK(constant_list_inline_limit(cudf::data_type{cudf::type_id::DECIMAL128, -4}) == 8);
  CHECK(constant_list_inline_limit(string_type) == 8);

  SECTION("at the limit every value is compared one by one, in list order")
  {
    auto const list     = in_list_of(int_constants(limit));
    auto const operands = partition_in_list(list, int32_type);
    CHECK(operands.listed.empty());
    REQUIRE(operands.compared.size() == limit);
    for (std::size_t i = 0; i < limit; ++i) {
      CHECK(operands.compared[i] == list.values[i].get());
    }
  }

  SECTION("one more constant lists all of them")
  {
    auto const list     = in_list_of(int_constants(limit + 1));
    auto const operands = partition_in_list(list, int32_type);
    CHECK(operands.compared.empty());
    REQUIRE(operands.listed.size() == limit + 1);
    for (std::size_t i = 0; i <= limit; ++i) {
      CHECK(operands.listed[i] == &list.values[i]->get<sirius::ast::constant>());
    }
  }

  SECTION("a string list is listed from nine constants on")
  {
    std::vector<std::unique_ptr<ast_node>> values;
    for (int i = 0; i < 8; ++i) {
      values.push_back(make_str_const(std::to_string(i)));
    }
    auto list = in_list_of(std::move(values));
    CHECK(partition_in_list(list, string_type).listed.empty());
    list.values.push_back(make_str_const("8"));
    CHECK(partition_in_list(list, string_type).listed.size() == 9);
  }
}

TEST_CASE("constant_list - only non-NULL constants of the probe's type are listed",
          "[nvrtc_jit][constant_list]")
{
  // 40 INTEGER constants among: two NULLs, a BIGINT constant, and a column reference.
  auto values = int_constants(40);
  values.insert(values.begin() + 3, make_null_const(int_t));
  values.insert(values.begin() + 10, make_bigint_const(7));
  values.insert(values.begin() + 20, make_ref_typed(1, int_t));
  values.push_back(make_null_const(int_t));
  auto const list = in_list_of(std::move(values));

  auto const operands = partition_in_list(list, int32_type);
  CHECK(operands.listed.size() == 40);
  for (auto const* constant : operands.listed) {
    CHECK(std::holds_alternative<std::int32_t>(constant->payload));
  }
  // The first NULL, the BIGINT constant and the reference, in list order; the second NULL is
  // dropped.
  REQUIRE(operands.compared.size() == 3);
  CHECK(operands.compared[0] == list.values[3].get());
  CHECK(operands.compared[1] == list.values[10].get());
  CHECK(operands.compared[2] == list.values[20].get());

  SECTION("against a probe of another type nothing is listed")
  {
    auto const other = partition_in_list(list, cudf::data_type{cudf::type_id::INT64});
    CHECK(other.listed.empty());
    // Every value but the second NULL.
    CHECK(other.compared.size() == list.values.size() - 1);
  }

  SECTION("a DECIMAL constant of another scale is not listed")
  {
    std::vector<std::unique_ptr<ast_node>> decimals;
    for (int i = 0; i < 40; ++i) {
      decimals.push_back(make_dec64_const(i, 18, 2));
    }
    decimals.push_back(make_dec64_const(5, 18, 3));
    auto const decimal_list = in_list_of(std::move(decimals));
    auto const split =
      partition_in_list(decimal_list, cudf::data_type{cudf::type_id::DECIMAL64, -2});
    CHECK(split.listed.size() == 40);
    REQUIRE(split.compared.size() == 1);
    CHECK(split.compared[0] == decimal_list.values[40].get());
  }
}

TEST_CASE("constant_list - a list of NULLs keeps one of them", "[nvrtc_jit][constant_list]")
{
  std::vector<std::unique_ptr<ast_node>> values;
  for (int i = 0; i < 50; ++i) {
    values.push_back(make_null_const(int_t));
  }
  auto const list     = in_list_of(std::move(values));
  auto const operands = partition_in_list(list, int32_type);
  CHECK(operands.listed.empty());
  REQUIRE(operands.compared.size() == 1);
  CHECK(operands.compared[0] == list.values[0].get());
}

TEST_CASE("constant_list - a fixed-width list is encoded ascending and distinct",
          "[nvrtc_jit][constant_list]")
{
  SECTION("INTEGER")
  {
    constants list;
    for (std::int32_t const v : {7,
                                 -3,
                                 7,
                                 std::numeric_limits<std::int32_t>::max(),
                                 0,
                                 -3,
                                 std::numeric_limits<std::int32_t>::min()}) {
      list.add(v, int_t);
    }
    auto const encoded = encode_constant_list(int32_type, list.view());
    CHECK(encoded.alignment == alignof(std::int32_t));
    CHECK(elements_of<std::int32_t>(encoded) ==
          std::vector<std::int32_t>{std::numeric_limits<std::int32_t>::min(),
                                    -3,
                                    0,
                                    7,
                                    std::numeric_limits<std::int32_t>::max()});
  }

  SECTION("UBIGINT orders as unsigned")
  {
    constants list;
    auto const ubigint_t = logical_type::make(type_id::UBIGINT);
    for (std::uint64_t const v :
         {std::numeric_limits<std::uint64_t>::max(), std::uint64_t{1}, std::uint64_t{1} << 63}) {
      list.add(v, ubigint_t);
    }
    auto const encoded = encode_constant_list(cudf::data_type{cudf::type_id::UINT64}, list.view());
    CHECK(elements_of<std::uint64_t>(encoded) ==
          std::vector<std::uint64_t>{
            1, std::uint64_t{1} << 63, std::numeric_limits<std::uint64_t>::max()});
  }

  SECTION("BOOLEAN keeps at most two values")
  {
    constants list;
    auto const bool_t = logical_type::make(type_id::BOOLEAN);
    for (int i = 0; i < 40; ++i) {
      list.add(i % 3 == 0, bool_t);
    }
    auto const encoded = encode_constant_list(cudf::data_type{cudf::type_id::BOOL8}, list.view());
    CHECK(encoded.count == 2);
    CHECK(encoded.bytes == std::string("\x00\x01", 2));
  }

  SECTION("DATE and TIMESTAMP are their tick counts")
  {
    constants dates;
    for (std::int32_t const days : {20000, -5, 18000}) {
      dates.add(sirius::date_value{days}, logical_type::make(type_id::DATE));
    }
    CHECK(elements_of<std::int32_t>(
            encode_constant_list(cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}, dates.view())) ==
          std::vector<std::int32_t>{-5, 18000, 20000});

    constants timestamps;
    for (std::int64_t const ticks : {std::int64_t{5}, std::int64_t{-9'000'000'000}}) {
      timestamps.add(sirius::timestamp_us_value{ticks}, logical_type::make(type_id::TIMESTAMP));
    }
    CHECK(elements_of<std::int64_t>(encode_constant_list(
            cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, timestamps.view())) ==
          std::vector<std::int64_t>{-9'000'000'000, 5});
  }

  SECTION("DECIMAL128 orders negative values first and aligns to 16 bytes")
  {
    constants list;
    auto const wide_t = logical_type::make_decimal(38, 4);
    auto const big    = static_cast<__int128_t>(1) << 100;
    for (__int128_t const v : {big, -big, __int128_t{0}, -big, __int128_t{-1}}) {
      list.add(sirius::decimal128{v, 4}, wide_t);
    }
    auto const encoded =
      encode_constant_list(cudf::data_type{cudf::type_id::DECIMAL128, -4}, list.view());
    CHECK(encoded.alignment == alignof(__int128_t));
    CHECK(elements_of<__int128_t>(encoded) == std::vector<__int128_t>{-big, -1, 0, big});
  }
}

TEST_CASE("constant_list - a DOUBLE list uses DuckDB's order and equality",
          "[nvrtc_jit][constant_list]")
{
  auto const inf = std::numeric_limits<double>::infinity();
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  constants list;
  // Two NaNs of different bits, both zeros, both infinities.
  for (double const v : {nan, 1.5, -0.0, inf, -nan, 0.0, -inf, 1.5, -2.25}) {
    list.add(v, dbl_t);
  }
  auto const encoded  = encode_constant_list(cudf::data_type{cudf::type_id::FLOAT64}, list.view());
  auto const elements = elements_of<double>(encoded);
  CHECK(encoded.alignment == alignof(double));
  // One zero, then NaN above +infinity, once.
  REQUIRE(elements.size() == 6);
  CHECK(elements[0] == -inf);
  CHECK(elements[1] == -2.25);
  CHECK(elements[2] == 0.0);
  CHECK(elements[3] == 1.5);
  CHECK(elements[4] == inf);
  CHECK(std::isnan(elements[5]));
}

TEST_CASE("constant_list - a STRING list is ordered by length, then by unsigned bytes",
          "[nvrtc_jit][constant_list]")
{
  using namespace std::string_literals;
  constants list;
  for (auto const& s : {"bb"s, ""s, "a"s, "\xff"s, "a\0"s, "bb"s, "\x80z"s, "abc"s, ""s, "B"s}) {
    list.add(s, varchar_t);
  }
  auto const encoded = encode_constant_list(string_type, list.view());
  CHECK(encoded.alignment == alignof(sirius::nvrtc::abi::str_list_entry));
  // 0xff and 0x80 order above every ASCII byte.
  CHECK(strings_of(encoded) ==
        std::vector<std::string>{""s, "B"s, "a"s, "\xff"s, "a\0"s, "bb"s, "\x80z"s, "abc"s});
  // The entries, then the characters in entry order, with nothing between or after them.
  CHECK(encoded.bytes.size() == 8 * sizeof(sirius::nvrtc::abi::str_list_entry) + 12);
  CHECK(encoded.bytes.substr(8 * sizeof(sirius::nvrtc::abi::str_list_entry)) ==
        "Ba\xff"s + "a\0"s + "bb\x80z"s + "abc"s);
}

TEST_CASE("constant_list - equal lists encode to equal bytes in any order",
          "[nvrtc_jit][constant_list]")
{
  constants forward;
  constants backward;
  for (std::int32_t i = 0; i < 100; ++i) {
    forward.add(i * 7, int_t);
    backward.add((99 - i) * 7, int_t);
    backward.add((99 - i) * 7, int_t);
  }
  CHECK(encode_constant_list(int32_type, forward.view()).bytes ==
        encode_constant_list(int32_type, backward.view()).bytes);
}

TEST_CASE("constant_list - encoding refuses what the kernel cannot read",
          "[nvrtc_jit][constant_list]")
{
  CHECK_THROWS_AS(encode_constant_list(int32_type, {}), sirius::internal_exception);

  // A constant of another type than the list's.
  constants mixed;
  mixed.add(std::int32_t{1}, int_t);
  mixed.add(std::int64_t{2}, bigint_t);
  CHECK_THROWS_AS(encode_constant_list(int32_type, mixed.view()), std::bad_variant_access);
}
