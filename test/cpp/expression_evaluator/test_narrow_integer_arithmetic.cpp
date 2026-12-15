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

#include "ast_test_support.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <catch.hpp>
#include <expression_evaluator/expression_evaluator.hpp>
#include <expression_evaluator/gpu_expression_translator_internal.hpp>
#include <sirius/exception.hpp>

#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace sirius::expr_test;

// cuDF AST arithmetic returns INT32 for 8- and 16-bit operands. These expressions must keep
// their declared type under every cuDF strategy, and neither they nor a cast into an integer
// type may wrap.

namespace {

using sirius::comparison_type;
using sirius::expression_evaluator_strategy;
using sirius::function_id;
using sirius::logical_type;
using sirius::type_id;

template <typename T>
logical_type sql_type()
{
  if constexpr (std::is_same_v<T, int8_t>) {
    return logical_type::make(type_id::TINYINT);
  } else if constexpr (std::is_same_v<T, int16_t>) {
    return logical_type::make(type_id::SMALLINT);
  } else if constexpr (std::is_same_v<T, uint8_t>) {
    return logical_type::make(type_id::UTINYINT);
  } else if constexpr (std::is_same_v<T, uint16_t>) {
    return logical_type::make(type_id::USMALLINT);
  } else if constexpr (std::is_same_v<T, int32_t>) {
    return logical_type::make(type_id::INTEGER);
  } else if constexpr (std::is_same_v<T, int64_t>) {
    return logical_type::make(type_id::BIGINT);
  } else if constexpr (std::is_same_v<T, uint32_t>) {
    return logical_type::make(type_id::UINTEGER);
  } else if constexpr (std::is_same_v<T, uint64_t>) {
    return logical_type::make(type_id::UBIGINT);
  } else {
    static_assert(std::is_same_v<T, double>);
    return logical_type::make(type_id::DOUBLE);
  }
}

template <typename T>
std::unique_ptr<cudf::table> table_of(std::vector<T> const& values)
{
  auto column = cudf::make_fixed_width_column(
    cudf::data_type{cudf::type_to_id<T>()}, values.size(), cudf::mask_state::UNALLOCATED);
  REQUIRE(cudaMemcpy(column->mutable_view().template data<T>(),
                     values.data(),
                     values.size() * sizeof(T),
                     cudaMemcpyHostToDevice) == cudaSuccess);
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(std::move(column));
  return std::make_unique<cudf::table>(std::move(columns));
}

/// table_of(values) with row @p row NULL. Its value stays in the column under the mask.
template <typename T>
std::unique_ptr<cudf::table> table_with_null_row(std::vector<T> const& values, cudf::size_type row)
{
  auto table = table_of(values);
  auto mask  = cudf::create_null_mask(static_cast<cudf::size_type>(values.size()),
                                     cudf::mask_state::ALL_VALID);
  cudf::set_null_mask(static_cast<cudf::bitmask_type*>(mask.data()), row, row + 1, false);
  table->get_column(0).set_null_mask(std::move(mask), 1);
  return table;
}

template <typename T>
std::unique_ptr<ast_node> reference()
{
  return make_ref_typed(0, sql_type<T>());
}

template <typename T>
std::unique_ptr<ast_node> literal(T value)
{
  return std::make_unique<ast_node>(sirius::ast::constant{sirius::value{value}, sql_type<T>()});
}

template <typename T>
std::unique_ptr<ast_node> arithmetic(function_id function,
                                     std::unique_ptr<ast_node> left,
                                     std::unique_ptr<ast_node> right)
{
  std::vector<std::unique_ptr<ast_node>> args;
  args.push_back(std::move(left));
  args.push_back(std::move(right));
  return make_func(function, std::move(args), sql_type<T>());
}

template <typename T>
T apply(function_id function, T left, T right)
{
  switch (function) {
    case function_id::add: return static_cast<T>(left + right);
    case function_id::sub: return static_cast<T>(left - right);
    case function_id::mul: return static_cast<T>(left * right);
    case function_id::int_div: return static_cast<T>(left / right);
    default: return static_cast<T>(left % right);
  }
}

std::unique_ptr<cudf::table> evaluate(ast_node const& expr,
                                      cudf::table_view input,
                                      expression_evaluator_strategy strategy)
{
  sirius::expression_evaluator evaluator(expr,
                                         cudf::get_current_device_resource_ref(),
                                         cudf::get_default_stream(),
                                         sirius::expression_query_policy{strategy});
  return evaluator.evaluate(input);
}

/// `#0 <function> <operand>` on values whose results reach a limit of T, and on one value whose
/// result passes it by one.
template <typename T>
struct limit_case {
  T operand;
  std::vector<T> in_range;
  T overflowing;
};

template <typename T>
limit_case<T> limit_case_for(function_id function)
{
  using limits = std::numeric_limits<T>;
  switch (function) {
    case function_id::add:
      return {T{1}, {static_cast<T>(limits::max() - 1), limits::min()}, limits::max()};
    case function_id::sub:
      return {T{1}, {static_cast<T>(limits::min() + 1), limits::max()}, limits::min()};
    default:
      return {T{2},
              {static_cast<T>(limits::max() / 2), static_cast<T>(limits::min() / 2)},
              static_cast<T>(limits::max() / 2 + 1)};
  }
}

/// The GPU's overflow error for @p function on T, named as DuckDB names them.
template <typename T>
std::string overflow_message(function_id function)
{
  auto const operation = function == function_id::add   ? "addition"
                         : function == function_id::sub ? "subtraction"
                                                        : "multiplication";
  auto const type      = std::is_same_v<T, int8_t>    ? "INT8"
                         : std::is_same_v<T, int16_t> ? "INT16"
                         : std::is_same_v<T, uint8_t> ? "UINT8"
                                                      : "UINT16";
  return std::string("Overflow in ") + operation + " of " + type;
}

/// Which rows of TRY_CAST(#0 AS <To>) over @p values are not NULL.
template <typename To, typename From>
std::vector<bool> try_cast_fits(std::vector<From> const& values,
                                expression_evaluator_strategy strategy)
{
  auto const result = evaluate(
    *make_cast(reference<From>(), sql_type<To>(), true), table_of(values)->view(), strategy);
  REQUIRE(result->get_column(0).type().id() == cudf::type_to_id<To>());
  return copy_valids_to_host(result->view().column(0));
}

}  // namespace

TEMPLATE_TEST_CASE("narrow integer arithmetic - a result compares with a constant of its type",
                   "[expression_evaluator][narrow_integer_arithmetic]",
                   int8_t,
                   int16_t,
                   uint8_t,
                   uint16_t)
{
  auto const strategy = GENERATE(expression_evaluator_strategy::MATERIALIZE,
                                 expression_evaluator_strategy::AST_INTERPRET,
                                 expression_evaluator_strategy::AST_JIT);
  auto const function = GENERATE(
    function_id::add, function_id::sub, function_id::mul, function_id::int_div, function_id::mod);
  CAPTURE(strategy, function);

  std::vector<TestType> const values{8, 9, 10, 11, 12, 13, 14, 15, 16};
  auto const operand = TestType{3};
  auto const target  = apply(function, TestType{12}, operand);
  auto const input   = table_of(values);

  // (#0 <function> 3) = <what 12 gives>
  auto const expr =
    make_cmp(comparison_type::equal,
             arithmetic<TestType>(function, reference<TestType>(), literal(operand)),
             literal(target));
  auto const result = evaluate(*expr, input->view(), strategy);

  REQUIRE(result->num_columns() == 1);
  REQUIRE(result->get_column(0).type().id() == cudf::type_id::BOOL8);
  std::vector<uint8_t> expected;
  for (auto value : values) {
    expected.push_back(apply(function, value, operand) == target ? 1 : 0);
  }
  CHECK(copy_bool_column_to_host(result->view().column(0)) == expected);
}

TEMPLATE_TEST_CASE("narrow integer arithmetic - a remainder test joins another predicate",
                   "[expression_evaluator][narrow_integer_arithmetic]",
                   int8_t,
                   int16_t,
                   uint8_t,
                   uint16_t)
{
  auto const strategy = GENERATE(expression_evaluator_strategy::MATERIALIZE,
                                 expression_evaluator_strategy::AST_INTERPRET,
                                 expression_evaluator_strategy::AST_JIT);
  CAPTURE(strategy);

  std::vector<TestType> const values{8, 9, 10, 11, 12, 13, 14, 15, 16};
  auto const input = table_of(values);

  // #0 % 3 = 0 AND #0 < 14
  std::vector<std::unique_ptr<ast_node>> operands;
  operands.push_back(
    make_cmp(comparison_type::equal,
             arithmetic<TestType>(function_id::mod, reference<TestType>(), literal(TestType{3})),
             literal(TestType{0})));
  operands.push_back(make_cmp(comparison_type::lt, reference<TestType>(), literal(TestType{14})));
  auto const expr   = make_conj(sirius::ast::conjunction::kind::op_and, std::move(operands));
  auto const result = evaluate(*expr, input->view(), strategy);

  std::vector<uint8_t> expected;
  for (auto value : values) {
    expected.push_back(value % 3 == 0 && value < 14 ? 1 : 0);
  }
  CHECK(copy_bool_column_to_host(result->view().column(0)) == expected);
}

TEMPLATE_TEST_CASE("narrow integer arithmetic - nested operations keep the declared type",
                   "[expression_evaluator][narrow_integer_arithmetic]",
                   int8_t,
                   int16_t,
                   uint8_t,
                   uint16_t)
{
  auto const strategy = GENERATE(expression_evaluator_strategy::MATERIALIZE,
                                 expression_evaluator_strategy::AST_INTERPRET,
                                 expression_evaluator_strategy::AST_JIT);
  CAPTURE(strategy);

  std::vector<TestType> const values{8, 9, 10, 11, 12, 13, 14, 15, 16};
  auto const input = table_of(values);

  // (#0 * 2) + #0: two operations, enough to start an AST under the cuDF AST strategies.
  auto const expr = arithmetic<TestType>(
    function_id::add,
    arithmetic<TestType>(function_id::mul, reference<TestType>(), literal(TestType{2})),
    reference<TestType>());
  auto const result = evaluate(*expr, input->view(), strategy);

  REQUIRE(result->num_columns() == 1);
  REQUIRE(result->get_column(0).type().id() == cudf::type_to_id<TestType>());
  std::vector<TestType> expected;
  for (auto value : values) {
    expected.push_back(static_cast<TestType>(value * 2 + value));
  }
  CHECK(copy_column_to_host<TestType>(result->view().column(0)) == expected);
}

TEMPLATE_TEST_CASE("narrow integer arithmetic - a result at a limit of its type stays on the GPU",
                   "[expression_evaluator][narrow_integer_arithmetic]",
                   int8_t,
                   int16_t,
                   uint8_t,
                   uint16_t)
{
  auto const strategy = GENERATE(expression_evaluator_strategy::MATERIALIZE,
                                 expression_evaluator_strategy::AST_INTERPRET,
                                 expression_evaluator_strategy::AST_JIT);
  auto const function = GENERATE(function_id::add, function_id::sub, function_id::mul);
  CAPTURE(strategy, function);

  auto const limit = limit_case_for<TestType>(function);
  auto const input = table_of(limit.in_range);
  std::vector<TestType> expected;
  for (auto value : limit.in_range) {
    expected.push_back(apply(function, value, limit.operand));
  }

  // #0 <function> <operand>
  auto const result =
    evaluate(*arithmetic<TestType>(function, reference<TestType>(), literal(limit.operand)),
             input->view(),
             strategy);
  REQUIRE(result->get_column(0).type().id() == cudf::type_to_id<TestType>());
  CHECK(copy_column_to_host<TestType>(result->view().column(0)) == expected);

  // (#0 <function> <operand>) = <the first result>
  auto const compared = evaluate(
    *make_cmp(comparison_type::equal,
              arithmetic<TestType>(function, reference<TestType>(), literal(limit.operand)),
              literal(expected.front())),
    input->view(),
    strategy);
  std::vector<uint8_t> expected_mask;
  for (auto value : expected) {
    expected_mask.push_back(value == expected.front() ? 1 : 0);
  }
  CHECK(copy_bool_column_to_host(compared->view().column(0)) == expected_mask);
}

TEMPLATE_TEST_CASE("narrow integer arithmetic - a result past a limit of its type overflows",
                   "[expression_evaluator][narrow_integer_arithmetic]",
                   int8_t,
                   int16_t,
                   uint8_t,
                   uint16_t)
{
  auto const strategy = GENERATE(expression_evaluator_strategy::MATERIALIZE,
                                 expression_evaluator_strategy::AST_INTERPRET,
                                 expression_evaluator_strategy::AST_JIT);
  auto const function = GENERATE(function_id::add, function_id::sub, function_id::mul);
  CAPTURE(strategy, function);

  // DuckDB raises an overflow error on the last row, which writing the result in the declared type
  // would wrap instead.
  auto const limit = limit_case_for<TestType>(function);
  auto values      = limit.in_range;
  values.push_back(limit.overflowing);
  auto const input   = table_of(values);
  auto const wrapped = apply(function, limit.overflowing, limit.operand);
  auto const project = [&] {
    return evaluate(*arithmetic<TestType>(function, reference<TestType>(), literal(limit.operand)),
                    input->view(),
                    strategy);
  };

  // #0 <function> <operand>
  CHECK_THROWS_AS(project(), sirius::invalid_input_exception);
  CHECK_THROWS_WITH(project(), overflow_message<TestType>(function));
  // (#0 <function> <operand>) = <the wrapped result>, which wrapping would make true.
  CHECK_THROWS_AS(evaluate(*make_cmp(comparison_type::equal,
                                     arithmetic<TestType>(
                                       function, reference<TestType>(), literal(limit.operand)),
                                     literal(wrapped)),
                           input->view(),
                           strategy),
                  sirius::invalid_input_exception);
}

TEMPLATE_TEST_CASE("narrow integer arithmetic - a NULL row does not overflow",
                   "[expression_evaluator][narrow_integer_arithmetic]",
                   int8_t,
                   int16_t,
                   uint8_t,
                   uint16_t)
{
  auto const strategy = GENERATE(expression_evaluator_strategy::MATERIALIZE,
                                 expression_evaluator_strategy::AST_INTERPRET,
                                 expression_evaluator_strategy::AST_JIT);
  CAPTURE(strategy);

  // Row 0 is NULL over the type's maximum, which + 1 would pass.
  auto const input = table_with_null_row(
    std::vector<TestType>{std::numeric_limits<TestType>::max(), TestType{1}}, 0);
  auto const result =
    evaluate(*arithmetic<TestType>(function_id::add, reference<TestType>(), literal(TestType{1})),
             input->view(),
             strategy);
  auto const column = result->view().column(0);
  CHECK(copy_valids_to_host(column) == std::vector<bool>{false, true});
  CHECK(copy_column_to_host<TestType>(column)[1] == TestType{2});
}

TEMPLATE_TEST_CASE("narrow integer arithmetic - a cast from INTEGER checks its range",
                   "[expression_evaluator][narrow_integer_arithmetic]",
                   int8_t,
                   int16_t,
                   uint8_t,
                   uint16_t)
{
  auto const strategy = GENERATE(expression_evaluator_strategy::MATERIALIZE,
                                 expression_evaluator_strategy::AST_INTERPRET,
                                 expression_evaluator_strategy::AST_JIT);
  CAPTURE(strategy);
  using limits = std::numeric_limits<TestType>;

  // The last two rows lie one below and one above the type, where cudf::cast would wrap.
  std::vector<int32_t> const in_range{limits::min(), limits::max(), 8};
  auto values = in_range;
  values.push_back(limits::min() - 1);
  values.push_back(limits::max() + 1);
  auto const input = table_of(values);
  auto const cast  = [](bool try_cast) {
    return make_cast(
      make_ref_typed(0, logical_type::make(type_id::INTEGER)), sql_type<TestType>(), try_cast);
  };
  std::vector<TestType> const narrowed{limits::min(), limits::max(), TestType{8}};

  // TRY_CAST(#0 AS <type>)
  auto const tried  = evaluate(*cast(true), input->view(), strategy);
  auto const column = tried->view().column(0);
  REQUIRE(column.type().id() == cudf::type_to_id<TestType>());
  CHECK(copy_valids_to_host(column) == std::vector<bool>{true, true, true, false, false});
  auto tried_values = copy_column_to_host<TestType>(column);
  tried_values.resize(narrowed.size());
  CHECK(tried_values == narrowed);

  // TRY_CAST(#0 AS <type>) % 8 = 0, which the wrapped rows would pass or fail by their wrapped
  // value.
  auto const remainder =
    evaluate(*make_cmp(comparison_type::equal,
                       arithmetic<TestType>(function_id::mod, cast(true), literal(TestType{8})),
                       literal(TestType{0})),
             input->view(),
             strategy);
  CHECK(copy_valids_to_host(remainder->view().column(0)) ==
        std::vector<bool>{true, true, true, false, false});
  auto remainder_values = copy_bool_column_to_host(remainder->view().column(0));
  remainder_values.resize(narrowed.size());
  std::vector<uint8_t> expected_remainders;
  for (auto value : narrowed) {
    expected_remainders.push_back(value % 8 == 0 ? 1 : 0);
  }
  CHECK(remainder_values == expected_remainders);

  // CAST(#0 AS <type>)
  CHECK_THROWS_AS(evaluate(*cast(false), input->view(), strategy), sirius::invalid_input_exception);
  auto const fitting = evaluate(*cast(false), table_of(in_range)->view(), strategy);
  CHECK(copy_column_to_host<TestType>(fitting->view().column(0)) == narrowed);

  // A NULL row over a value outside the type does not raise.
  auto const with_null =
    evaluate(*cast(false),
             table_with_null_row(std::vector<int32_t>{limits::max() + 1, 8}, 0)->view(),
             strategy);
  CHECK(copy_valids_to_host(with_null->view().column(0)) == std::vector<bool>{false, true});
  CHECK(copy_column_to_host<TestType>(with_null->view().column(0))[1] == TestType{8});
}

TEMPLATE_TEST_CASE("narrow integer arithmetic - a cast from DOUBLE checks the rounded value",
                   "[expression_evaluator][narrow_integer_arithmetic]",
                   int8_t,
                   int16_t,
                   uint8_t,
                   uint16_t)
{
  auto const strategy = GENERATE(expression_evaluator_strategy::MATERIALIZE,
                                 expression_evaluator_strategy::AST_INTERPRET,
                                 expression_evaluator_strategy::AST_JIT);
  CAPTURE(strategy);
  using limits        = std::numeric_limits<TestType>;
  auto const least    = static_cast<double>(limits::min());
  auto const greatest = static_cast<double>(limits::max());

  // 2.5 rounds to 2, ties to even. The next two rows round to a limit of the type and the two
  // after them round past it.
  std::vector<double> const in_range{2.5, greatest + 0.4, least - 0.4};
  auto values = in_range;
  values.insert(values.end(),
                {greatest + 0.6,
                 least - 0.6,
                 std::numeric_limits<double>::quiet_NaN(),
                 std::numeric_limits<double>::infinity()});
  auto const input = table_of(values);
  auto const cast  = [](bool try_cast) {
    return make_cast(
      make_ref_typed(0, logical_type::make(type_id::DOUBLE)), sql_type<TestType>(), try_cast);
  };
  std::vector<TestType> const narrowed{TestType{2}, limits::max(), limits::min()};

  // TRY_CAST(#0 AS <type>)
  auto const tried  = evaluate(*cast(true), input->view(), strategy);
  auto const column = tried->view().column(0);
  REQUIRE(column.type().id() == cudf::type_to_id<TestType>());
  CHECK(copy_valids_to_host(column) ==
        std::vector<bool>{true, true, true, false, false, false, false});
  auto tried_values = copy_column_to_host<TestType>(column);
  tried_values.resize(narrowed.size());
  CHECK(tried_values == narrowed);

  // CAST(#0 AS <type>)
  CHECK_THROWS_AS(evaluate(*cast(false), input->view(), strategy), sirius::invalid_input_exception);
  auto const fitting = evaluate(*cast(false), table_of(in_range)->view(), strategy);
  CHECK(copy_column_to_host<TestType>(fitting->view().column(0)) == narrowed);
}

TEST_CASE("narrow integer arithmetic - a cast between the types checks the sign and the width",
          "[expression_evaluator][narrow_integer_arithmetic]")
{
  auto const strategy = GENERATE(expression_evaluator_strategy::MATERIALIZE,
                                 expression_evaluator_strategy::AST_INTERPRET,
                                 expression_evaluator_strategy::AST_JIT);
  CAPTURE(strategy);

  using valids = std::vector<bool>;
  CHECK(try_cast_fits<uint8_t>(std::vector<int8_t>{-1, 0, 127}, strategy) ==
        valids{false, true, true});
  CHECK(try_cast_fits<int8_t>(std::vector<uint8_t>{0, 127, 128, 255}, strategy) ==
        valids{true, true, false, false});
  CHECK(try_cast_fits<int8_t>(std::vector<int16_t>{-129, -128, 127, 128}, strategy) ==
        valids{false, true, true, false});
  CHECK(try_cast_fits<uint8_t>(std::vector<uint16_t>{255, 256}, strategy) == valids{true, false});
  // SMALLINT holds every TINYINT and USMALLINT every UTINYINT.
  CHECK(try_cast_fits<int16_t>(std::vector<int8_t>{-128, 127}, strategy) == valids{true, true});
  CHECK(try_cast_fits<uint16_t>(std::vector<uint8_t>{0, 255}, strategy) == valids{true, true});
}

TEST_CASE("narrow integer arithmetic - a cast into a 32- or 64-bit integer checks its range",
          "[expression_evaluator][narrow_integer_arithmetic]")
{
  using valids                     = std::vector<bool>;
  constexpr int64_t int32_least    = std::numeric_limits<int32_t>::min();
  constexpr int64_t int32_greatest = std::numeric_limits<int32_t>::max();
  constexpr int64_t two_to_32      = int64_t{1} << 32;

  SECTION("INTEGER and UINTEGER")
  {
    auto const strategy = GENERATE(expression_evaluator_strategy::MATERIALIZE,
                                   expression_evaluator_strategy::AST_INTERPRET,
                                   expression_evaluator_strategy::AST_JIT);
    CAPTURE(strategy);
    CHECK(try_cast_fits<int32_t>(
            std::vector<int64_t>{
              int32_least - 1, int32_least, int32_greatest, int32_greatest + 1, two_to_32},
            strategy) == valids{false, true, true, false, false});
    CHECK(try_cast_fits<uint32_t>(std::vector<int64_t>{-1, 0, two_to_32 - 1, two_to_32},
                                  strategy) == valids{false, true, true, false});
    CHECK(try_cast_fits<uint32_t>(std::vector<int32_t>{-1, 0}, strategy) == valids{false, true});
    CHECK(try_cast_fits<int32_t>(std::vector<uint32_t>{2147483647U, 2147483648U}, strategy) ==
          valids{true, false});
    // The rounded value is checked: the second and the last row round past a limit.
    CHECK(try_cast_fits<int32_t>(
            std::vector<double>{2147483647.4, 2147483647.6, -2147483648.4, -2147483648.6},
            strategy) == valids{true, false, true, false});

    // TRY_CAST(TRY_CAST(#0 AS INTEGER) AS TINYINT) % 8 = 0. 2^32 wraps to 0, which is a TINYINT
    // and passes.
    auto nested_cast = make_cast(
      make_cast(reference<int64_t>(), sql_type<int32_t>(), true), sql_type<int8_t>(), true);
    auto const nested = evaluate(
      *make_cmp(comparison_type::equal,
                arithmetic<int8_t>(function_id::mod, std::move(nested_cast), literal(int8_t{8})),
                literal(int8_t{0})),
      table_of(std::vector<int64_t>{0, two_to_32})->view(),
      strategy);
    CHECK(copy_valids_to_host(nested->view().column(0)) == valids{true, false});

    // CAST(#0 AS INTEGER)
    CHECK_THROWS_AS(evaluate(*make_cast(reference<int64_t>(), sql_type<int32_t>(), false),
                             table_of(std::vector<int64_t>{0, two_to_32})->view(),
                             strategy),
                    sirius::invalid_input_exception);
  }
  SECTION("BIGINT and UBIGINT")
  {
    auto const strategy               = GENERATE(expression_evaluator_strategy::MATERIALIZE,
                                   expression_evaluator_strategy::AST_INTERPRET,
                                   expression_evaluator_strategy::AST_JIT);
    constexpr uint64_t int64_greatest = std::numeric_limits<int64_t>::max();
    CHECK(try_cast_fits<uint64_t>(std::vector<int64_t>{-1, 0, std::numeric_limits<int64_t>::max()},
                                  strategy) == valids{false, true, true});
    CHECK(try_cast_fits<int64_t>(std::vector<uint64_t>{int64_greatest, int64_greatest + 1},
                                 strategy) == valids{true, false});
    // 2^63 is one past BIGINT's maximum and 2^64 one past UBIGINT's.
    CHECK(try_cast_fits<int64_t>(std::vector<double>{0x1p62, 0x1p63, -0x1p63, -0x1p64}, strategy) ==
          valids{true, false, true, false});
    CHECK(try_cast_fits<uint64_t>(std::vector<double>{-1.0, 0x1p63, 0x1p64}, strategy) ==
          valids{false, true, false});
  }
}

TEMPLATE_TEST_CASE(
  "narrow integer arithmetic - a scan's filters overflow only on the rows DuckDB squares",
  "[expression_evaluator][narrow_integer_arithmetic]",
  int8_t,
  int16_t,
  uint8_t,
  uint16_t)
{
  auto const strategy = GENERATE(expression_evaluator_strategy::MATERIALIZE,
                                 expression_evaluator_strategy::AST_INTERPRET,
                                 expression_evaluator_strategy::AST_JIT);
  CAPTURE(strategy);

  // The rows (#0, #1) are (<maximum>, 0) and (2, 1). The square of the first #0 overflows.
  std::vector<TestType> const values{std::numeric_limits<TestType>::max(), TestType{2}};
  auto const squared = table_of(values);
  auto const kept    = table_of(std::vector<TestType>{0, 1});
  cudf::table_view const input(
    std::vector<cudf::column_view>{squared->view().column(0), kept->view().column(0)});

  // #0 = <value> OR #0 * #0 = 4
  auto const value_or_square = [](TestType value) {
    std::vector<std::unique_ptr<ast_node>> operands;
    operands.push_back(make_cmp(comparison_type::equal, reference<TestType>(), literal(value)));
    operands.push_back(
      make_cmp(comparison_type::equal,
               arithmetic<TestType>(function_id::mul, reference<TestType>(), reference<TestType>()),
               literal(TestType{4})));
    return make_conj(sirius::ast::conjunction::kind::op_or, std::move(operands));
  };
  // #1 = <value>
  auto const kept_is = [](TestType value) {
    return make_cmp(
      comparison_type::equal, make_ref_typed(1, sql_type<TestType>()), literal(value));
  };
  auto const both = [](std::unique_ptr<ast_node> first, std::unique_ptr<ast_node> second) {
    std::vector<std::unique_ptr<ast_node>> filters;
    filters.push_back(std::move(first));
    filters.push_back(std::move(second));
    return make_conj(sirius::ast::conjunction::kind::op_and, std::move(filters));
  };
  // The #0 of the rows a scan with the Filter Set @p predicate returns.
  auto const select = [&](ast_node const& predicate) {
    sirius::expression_evaluator evaluator(sirius::filter_set_predicate{&predicate},
                                           cudf::get_current_device_resource_ref(),
                                           cudf::get_default_stream(),
                                           sirius::expression_query_policy{strategy});
    return copy_column_to_host<TestType>(evaluator.select(input)->view().column(0));
  };
  auto const overflow = overflow_message<TestType>(function_id::mul);

  SECTION("one OR filter squares the rows its first operand does not pass")
  {
    CHECK(select(*value_or_square(values.front())) == values);
    CHECK_THROWS_WITH(select(*value_or_square(values.back())), overflow);
  }
  SECTION("a filter squares the rows the scan's other filter keeps, in either written order")
  {
    // DuckDB runs `#1 = 1` first, which excludes the first row.
    std::vector<TestType> const second_row{values.back()};
    CHECK(select(*both(kept_is(1), value_or_square(values.back()))) == second_row);
    CHECK(select(*both(value_or_square(values.back()), kept_is(1))) == second_row);
    // `#1 = 0` keeps the first row.
    CHECK_THROWS_WITH(select(*both(kept_is(0), value_or_square(values.back()))), overflow);
    CHECK_THROWS_WITH(select(*both(value_or_square(values.back()), kept_is(0))), overflow);
  }
  SECTION("a nested AND joins the scan filters but keeps written order inside OR or FILTER")
  {
    // The outer comparison passes both rows. Only the nested #1 = 1 excludes the overflow.
    auto const nested = [&] { return both(value_or_square(values.back()), kept_is(1)); };
    auto const all    = [] {
      return make_cmp(
        comparison_type::ge, make_ref_typed(1, sql_type<TestType>()), literal(TestType{0}));
    };
    auto const predicate = both(all(), nested());
    CHECK(select(*predicate) == std::vector<TestType>{values.back()});

    sirius::expression_evaluator filter(*predicate,
                                        cudf::get_current_device_resource_ref(),
                                        cudf::get_default_stream(),
                                        sirius::expression_query_policy{strategy});
    filter.enable_short_circuit();
    CHECK_THROWS_WITH(filter.select(input), overflow);

    std::vector<std::unique_ptr<ast_node>> operands;
    operands.push_back(nested());
    operands.push_back(kept_is(0));
    auto disjunction = make_conj(sirius::ast::conjunction::kind::op_or, std::move(operands));
    CHECK_THROWS_WITH(select(*both(all(), std::move(disjunction))), overflow);
  }
}

TEMPLATE_TEST_CASE("narrow integer arithmetic - the standalone translator declines it",
                   "[expression_evaluator][narrow_integer_arithmetic]",
                   int8_t,
                   int16_t,
                   uint8_t,
                   uint16_t)
{
  auto const function = GENERATE(
    function_id::add, function_id::sub, function_id::mul, function_id::int_div, function_id::mod);
  CAPTURE(function);

  // A scan then applies the predicate after decode instead of in the reader.
  auto const expr =
    make_cmp(comparison_type::equal,
             arithmetic<TestType>(function, reference<TestType>(), literal(TestType{3})),
             literal(TestType{0}));
  sirius::gpu_expression_translator translator(cudf::get_default_stream(),
                                               cudf::get_current_device_resource_ref());
  CHECK_FALSE(translator.translate_expression(*expr).has_value());
}

TEST_CASE("INTEGER arithmetic - widened results are checked before narrowing",
          "[expression_evaluator][narrow_integer_arithmetic]")
{
  auto const strategy = GENERATE(expression_evaluator_strategy::MATERIALIZE,
                                 expression_evaluator_strategy::AST_INTERPRET,
                                 expression_evaluator_strategy::AST_JIT);
  auto const function = GENERATE(function_id::add, function_id::sub, function_id::mul);
  CAPTURE(strategy, function);
  auto const limit = limit_case_for<int32_t>(function);
  auto const expr  = arithmetic<int32_t>(function, reference<int32_t>(), literal(limit.operand));
  auto const valid = evaluate(*expr, table_of(limit.in_range)->view(), strategy);
  std::vector<int32_t> expected;
  for (auto value : limit.in_range) {
    expected.push_back(apply(function, value, limit.operand));
  }
  CHECK(copy_column_to_host<int32_t>(valid->view().column(0)) == expected);
  CHECK_THROWS_AS(
    evaluate(*expr, table_of(std::vector<int32_t>{limit.overflowing})->view(), strategy),
    sirius::invalid_input_exception);
  auto const nullable = table_with_null_row(std::vector<int32_t>{limit.overflowing, 0}, 0);
  auto const result   = evaluate(*expr, nullable->view(), strategy);
  CHECK(copy_valids_to_host(result->view().column(0)) == std::vector<bool>{false, true});
  sirius::gpu_expression_translator translator(cudf::get_default_stream(),
                                               cudf::get_current_device_resource_ref());
  CHECK_FALSE(translator.translate_expression(*expr).has_value());
}

TEST_CASE("INTEGER arithmetic - a column square cannot silently wrap to zero",
          "[expression_evaluator][narrow_integer_arithmetic]")
{
  auto const strategy = GENERATE(expression_evaluator_strategy::MATERIALIZE,
                                 expression_evaluator_strategy::AST_INTERPRET,
                                 expression_evaluator_strategy::AST_JIT);
  auto const value    = GENERATE(int32_t{65536}, int32_t{-65536});
  auto const input    = table_of(std::vector<int32_t>{0, value});
  auto const expr =
    make_cmp(comparison_type::equal,
             arithmetic<int32_t>(function_id::mul, reference<int32_t>(), reference<int32_t>()),
             literal(int32_t{0}));
  CHECK_THROWS_WITH(evaluate(*expr, input->view(), strategy),
                    "Overflow in multiplication of INT32");
}

TEMPLATE_TEST_CASE("integer casts - floating inputs round before entering an enclosing AST",
                   "[expression_evaluator][narrow_integer_arithmetic]",
                   int64_t,
                   uint64_t)
{
  auto const strategy = GENERATE(expression_evaluator_strategy::MATERIALIZE,
                                 expression_evaluator_strategy::AST_INTERPRET,
                                 expression_evaluator_strategy::AST_JIT);
  auto const try_cast = GENERATE(false, true);
  // A comparison forces AST mode on its child cast under both cuDF AST strategies.
  auto const expr   = make_cmp(comparison_type::equal,
                             make_cast(reference<double>(), sql_type<TestType>(), try_cast),
                             literal(TestType{8}));
  auto const input  = table_of(std::vector<double>{7.75, 0.75, 8.5, 7.5});
  auto const result = evaluate(*expr, input->view(), strategy);
  CHECK(copy_bool_column_to_host(result->view().column(0)) == std::vector<uint8_t>{1, 0, 1, 1});
  sirius::gpu_expression_translator translator(cudf::get_default_stream(),
                                               cudf::get_current_device_resource_ref());
  CHECK_FALSE(translator.translate_expression(*expr).has_value());
  auto const invalid = table_of(std::vector<double>{
    std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN(), 1e30});
  auto const cast    = make_cast(reference<double>(), sql_type<TestType>(), try_cast);
  if (try_cast) {
    auto const nulls = evaluate(*cast, invalid->view(), strategy);
    CHECK(copy_valids_to_host(nulls->view().column(0)) == std::vector<bool>{false, false, false});
  } else {
    CHECK_THROWS_AS(evaluate(*cast, invalid->view(), strategy), sirius::invalid_input_exception);
  }
}

TEMPLATE_TEST_CASE("wide integer arithmetic checks valid pairs without wrapping",
                   "[expression_evaluator][narrow_integer_arithmetic][wide_arithmetic]",
                   int64_t,
                   uint32_t,
                   uint64_t)
{
  using T             = TestType;
  auto const strategy = GENERATE(expression_evaluator_strategy::MATERIALIZE,
                                 expression_evaluator_strategy::AST_INTERPRET,
                                 expression_evaluator_strategy::AST_JIT);
  CAPTURE(strategy);
  constexpr auto high = std::numeric_limits<T>::max();
  constexpr auto low  = std::numeric_limits<T>::min();
  auto const square   = arithmetic<T>(function_id::mul, reference<T>(), reference<T>());
  sirius::gpu_expression_translator translator(cudf::get_default_stream(),
                                               cudf::get_current_device_resource_ref());
  for (auto const op : {function_id::add, function_id::sub}) {
    CAPTURE(op);
    auto const edge = limit_case_for<T>(op);
    auto const expr = arithmetic<T>(op, reference<T>(), literal(edge.operand));
    CHECK_FALSE(translator.translate_expression(*expr).has_value());
    auto const values = std::vector<T>{edge.in_range.front(), edge.overflowing};
    CHECK_THROWS_AS(evaluate(*expr, table_of(values)->view(), strategy),
                    sirius::invalid_input_exception);
    auto const valid = evaluate(*expr, table_with_null_row(values, 1)->view(), strategy);
    CHECK(copy_valids_to_host(valid->view().column(0)) == std::vector<bool>{true, false});
    CHECK(copy_column_to_host<T>(valid->view().column(0))[0] ==
          (op == function_id::add ? high : low));
  }
  CHECK_FALSE(translator.translate_expression(*square).has_value());
  // The square is one past the unsigned maximum, so even a UINT64 intermediate can wrap.
  constexpr T root = T{1} << (sizeof(T) * 4);
  auto const input = table_of(std::vector<T>{0, root});
  CHECK_THROWS_AS(evaluate(*square, input->view(), strategy), sirius::invalid_input_exception);
  auto const nullable = table_with_null_row(std::vector<T>{root, 3}, 0);
  auto const valid    = evaluate(*square, nullable->view(), strategy);
  CHECK(copy_valids_to_host(valid->view().column(0)) == std::vector<bool>{false, true});
  CHECK(copy_column_to_host<T>(valid->view().column(0))[1] == T{9});

  auto const limits = table_of(std::vector<T>{low, high});
  for (bool scalar_left : {false, true}) {
    auto const times = [&](T scalar) {
      auto expr = scalar_left ? arithmetic<T>(function_id::mul, literal(scalar), reference<T>())
                              : arithmetic<T>(function_id::mul, reference<T>(), literal(scalar));
      return evaluate(*expr, limits->view(), strategy);
    };
    CHECK(copy_column_to_host<T>(times(T{1})->view().column(0)) == std::vector<T>{low, high});
    CHECK(copy_column_to_host<T>(times(T{0})->view().column(0)) == std::vector<T>{0, 0});
    CHECK_THROWS_AS(times(T{2}), sirius::invalid_input_exception);
    if constexpr (std::is_signed_v<T>) {
      CHECK_THROWS_AS(times(T{-1}), sirius::invalid_input_exception);
    }
  }
}
