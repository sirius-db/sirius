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
#include <vector>

using namespace sirius::expr_test;

// cuDF AST arithmetic returns INT32 for 8- and 16-bit operands. These expressions must keep
// their declared type under every cuDF strategy.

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
  } else {
    static_assert(std::is_same_v<T, uint16_t>);
    return logical_type::make(type_id::USMALLINT);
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
