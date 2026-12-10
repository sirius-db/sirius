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
 * @file test_nvrtc_overflow_poison.cpp
 * @brief Overflow Poison in `NVRTC_JIT` evaluation: which rows raise, what a NULL row decides,
 * Poison Scopes whose guard and guarded operation are in different kernels, and the filters of a
 * Filter Set.
 */

// test
#include "ast_test_support.hpp"

#include <catch.hpp>
#include <utils/cudf_column_builders.hpp>
#include <utils/expression_evaluator_test_utils.hpp>

// sirius
#include "codegen/jit/kernel_cache.hpp"

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <expression/ast/case_expr.hpp>
#include <expression/ast/comparison.hpp>
#include <expression/ast/conjunction.hpp>
#include <expression/ast/constant.hpp>
#include <expression/ast/node.hpp>
#include <expression/ast/unary_op.hpp>
#include <expression/ast/utils.hpp>
#include <expression/function_id.hpp>
#include <expression/value.hpp>
#include <expression_evaluator/expression_evaluator.hpp>
#include <expression_evaluator/nvrtc/translation_context.hpp>
#include <helper/logical_type.hpp>
#include <sirius/exception.hpp>

// cudf, etc.
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/stream_compaction.hpp>

#include <cuda/stream>

// standard library
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace sirius::expr_test;
using sirius::logical_type;
using sirius::type_id;
using sirius::test::make_bulk_column;
using sirius::test::make_bulk_strings;

TEST_CASE("nvrtc_jit - Overflow Poison raises at either sink even when the row's value is NULL",
          "[expression_evaluator][nvrtc_jit][sql_errors]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const int_t = logical_type::make(type_id::INTEGER);
  // `n + abs(x)` with n NULL and x = INT_MIN: abs(x) is an Evaluated Operation that overflows, and
  // the NULL n does not stop DuckDB from raising.
  auto batch = make_two_int32_batch_with_nulls(
    *space, {0, 1}, {false, true}, {std::numeric_limits<std::int32_t>::min(), 5}, {true, true});
  auto ro = batch->to_read_only();
  auto tv = ro.get_data()->cast<gpu_table_representation>().get_table_view();

  auto make_n_plus_abs_x = [&] {
    std::vector<std::unique_ptr<ast_node>> abs_args;
    abs_args.push_back(make_ref_typed(1, int_t));
    std::vector<std::unique_ptr<ast_node>> add_args;
    add_args.push_back(make_ref_typed(0, int_t));
    add_args.push_back(make_func(sirius::function_id::abs, std::move(abs_args), int_t));
    return make_func(sirius::function_id::add, std::move(add_args), int_t);
  };

  SECTION("ProjectSink")
  {
    auto const expr                                  = make_n_plus_abs_x();
    std::array<sirius::ast::node const*, 1> const in = {expr.get()};
    auto const plan                                  = sirius::nvrtc::plan_project_sink(in, tv);
    REQUIRE(plan.has_value());
    REQUIRE(plan->is_direct());
    exp_executor exec(*expr, mr, stream, nvrtc_policy);
    REQUIRE_THROWS_AS(exec.evaluate(tv), sirius::invalid_input_exception);
  }

  SECTION("FilterSink")
  {
    auto const pred = make_cmp(sirius::comparison_type::gt, make_n_plus_abs_x(), make_int_const(0));
    auto const plan = sirius::nvrtc::plan_filter_sink(*pred, tv);
    REQUIRE(plan.has_value());
    REQUIRE(plan->is_direct());
    exp_executor exec(*pred, mr, stream, nvrtc_policy);
    REQUIRE_THROWS_AS(exec.select(tv), sirius::invalid_input_exception);
  }
}

TEST_CASE(
  "nvrtc_jit - no overflow-capable operation poisons a NULL row whose payload would overflow",
  "[expression_evaluator][nvrtc_jit][sql_errors]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  // Row 0 of every nullable column is NULL and carries its type's lowest value, the payload that
  // makes each operation below overflow if it were computed; row 1 is an ordinary valid value.
  auto make_column = [&]<typename T>(cudf::data_type type, T row0, T row1, bool nullable) {
    return make_bulk_column<T>(type,
                               {row0, row1},
                               nullable ? std::vector<bool>{false, true} : std::vector<bool>{},
                               stream,
                               mr);
  };
  constexpr auto int_min = std::numeric_limits<std::int32_t>::min();
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(make_column(cudf::data_type{cudf::type_id::INT32}, int_min, 7, true));
  columns.push_back(make_column(cudf::data_type{cudf::type_id::INT32}, -1, 1, false));
  columns.push_back(make_column(cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}, int_min, 0, true));
  columns.push_back(make_column(cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS},
                                std::numeric_limits<std::int64_t>::min(),
                                std::int64_t{0},
                                true));
  columns.push_back(make_column(cudf::data_type{cudf::type_id::DECIMAL32, 0}, int_min, 1, true));
  columns.push_back(make_column(
    cudf::data_type{cudf::type_id::FLOAT64}, std::numeric_limits<double>::lowest(), 1.0, true));
  columns.push_back(make_column(cudf::data_type{cudf::type_id::BOOL8}, true, false, true));
  std::vector<cudf::column_view> views;
  for (auto const& col : columns) {
    views.push_back(col->view());
  }
  cudf::table_view const tv{views};

  auto const int_t      = logical_type::make(type_id::INTEGER);
  auto const smallint_t = logical_type::make(type_id::SMALLINT);
  auto const float_t    = logical_type::make(type_id::FLOAT);
  auto const dec9_0     = logical_type::make_decimal(9, 0);
  auto const dec9_2     = logical_type::make_decimal(9, 2);
  auto const dec9_9     = logical_type::make_decimal(9, 9);
  auto const date_t     = logical_type::make(type_id::DATE);
  auto const ts_t       = logical_type::make(type_id::TIMESTAMP);
  auto const ts_ns_t    = logical_type::make(type_id::TIMESTAMP_NS);
  auto x                = [&] { return make_ref_typed(0, int_t); };
  auto minus_one        = [&] { return make_ref_typed(1, int_t); };
  auto date             = [&] { return make_ref_typed(2, logical_type::make(type_id::DATE)); };
  auto ts               = [&] { return make_ref_typed(3, logical_type::make(type_id::TIMESTAMP)); };
  auto dec              = [&] { return make_ref_typed(4, dec9_0); };
  auto dbl              = [&] { return make_ref_typed(5, logical_type::make(type_id::DOUBLE)); };
  auto flag             = [&] { return make_ref_typed(6, logical_type::make(type_id::BOOLEAN)); };
  auto call             = [](sirius::function_id fid, logical_type ret, auto... operands) {
    std::vector<std::unique_ptr<ast_node>> args;
    (args.push_back(std::move(operands)), ...);
    return make_func(fid, std::move(args), ret);
  };
  using sirius::function_id;

  std::vector<std::pair<char const*, std::unique_ptr<ast_node>>> cases;
  cases.emplace_back("x + -1", call(function_id::add, int_t, x(), minus_one()));
  cases.emplace_back("x - 1", call(function_id::sub, int_t, x(), make_int_const(1)));
  cases.emplace_back("x * -1", call(function_id::mul, int_t, x(), minus_one()));
  cases.emplace_back("x / -1", call(function_id::div, int_t, x(), minus_one()));
  cases.emplace_back("x // -1", call(function_id::int_div, int_t, x(), minus_one()));
  cases.emplace_back("-x", call(function_id::negate, int_t, x()));
  cases.emplace_back("abs(x)", call(function_id::abs, int_t, x()));
  cases.emplace_back("CAST(x AS SMALLINT)", make_cast(x(), smallint_t, false));
  cases.emplace_back("CAST(x AS DECIMAL(9, 2))", make_cast(x(), dec9_2, false));
  cases.emplace_back("CAST(date AS TIMESTAMP)",
                     make_cast(date(), logical_type::make(type_id::TIMESTAMP), false));
  cases.emplace_back("CAST(ts AS TIMESTAMP_NS)",
                     make_cast(ts(), logical_type::make(type_id::TIMESTAMP_NS), false));
  cases.emplace_back("dec + dec", call(function_id::add, dec9_0, dec(), dec()));
  cases.emplace_back("dec - 1", call(function_id::sub, dec9_0, dec(), make_dec32_const(1, 9, 0)));
  cases.emplace_back("dec * dec", call(function_id::mul, dec9_0, dec(), dec()));
  cases.emplace_back("dec / -1", call(function_id::div, dec9_0, dec(), make_dec32_const(-1, 9, 0)));
  cases.emplace_back("CAST(dec AS SMALLINT)", make_cast(dec(), smallint_t, false));
  cases.emplace_back("CAST(dec AS DECIMAL(9, 2))", make_cast(dec(), dec9_2, false));
  cases.emplace_back("CAST(dbl AS INTEGER)", make_cast(dbl(), int_t, false));
  cases.emplace_back("CAST(dbl AS FLOAT)", make_cast(dbl(), float_t, false));
  cases.emplace_back("CAST(dbl AS DECIMAL(9, 2))", make_cast(dbl(), dec9_2, false));
  cases.emplace_back("CAST(ts AS DATE)", make_cast(ts(), date_t, false));
  cases.emplace_back("date_trunc('day', date) -> TIMESTAMP",
                     call(function_id::date_trunc, ts_t, make_str_const("day"), date()));
  cases.emplace_back("date_trunc('day', ts) -> TIMESTAMP_NS",
                     call(function_id::date_trunc, ts_ns_t, make_str_const("day"), ts()));
  cases.emplace_back("date_trunc('day', ts) -> DATE",
                     call(function_id::date_trunc, date_t, make_str_const("day"), ts()));
  // 1 does not fit DECIMAL(9, 9), so casting TRUE overflows.
  cases.emplace_back("CAST(flag AS DECIMAL(9, 9))", make_cast(flag(), dec9_9, false));

  for (auto& [name, expr] : cases) {
    CAPTURE(name);
    std::array<sirius::ast::node const*, 1> const in = {expr.get()};
    auto const plan                                  = sirius::nvrtc::plan_project_sink(in, tv);
    REQUIRE(plan.has_value());
    REQUIRE(plan->is_direct());
    exp_executor project(*expr, mr, stream, nvrtc_policy);
    std::unique_ptr<cudf::table> projected;
    REQUIRE_NOTHROW(projected = project.evaluate(tv));
    CHECK(copy_valids_to_host(projected->view().column(0)) == std::vector<bool>{false, true});

    // `<expr> IS NULL` keeps the value valid, so the FilterSink sees any poison of row 0 as well.
    auto const pred = make_unary(sirius::ast::unary_op::kind::op_is_null, std::move(expr));
    REQUIRE(sirius::nvrtc::plan_filter_sink(*pred, tv).has_value());
    exp_executor filter(*pred, mr, stream, nvrtc_policy);
    std::unique_ptr<cudf::table> survivors;
    REQUIRE_NOTHROW(survivors = filter.select(tv));
    CHECK(survivors->num_rows() == 1);
  }
}

TEST_CASE("nvrtc_jit - the payload an operation computes for a NULL row decides nothing downstream",
          "[expression_evaluator][nvrtc_jit][sql_errors]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto make_column = [&]<typename T>(cudf::data_type type, T row0, T row1, bool row0_null) {
    return make_bulk_column<T>(type,
                               {row0, row1},
                               row0_null ? std::vector<bool>{false, true} : std::vector<bool>{},
                               stream,
                               mr);
  };
  // A column load zeroes the payload of a NULL, so a NULL operand with a chosen payload has to be
  // computed: `null_column + payload_column` is NULL in row 0, where its payload is the payload
  // column's value, and is that column's ordinary row 1 value in row 1.
  constexpr auto int_low = std::numeric_limits<std::int32_t>::min();
  constexpr auto dec_low = std::numeric_limits<std::int64_t>::min();
  cudf::data_type const int_c{cudf::type_id::INT32};
  cudf::data_type const dec_c{cudf::type_id::DECIMAL64, 0};
  cudf::data_type const dbl_c{cudf::type_id::FLOAT64};
  enum column : std::uint32_t {
    null_int,
    int_lowest,
    int_minus_one,
    int_zero,
    int_nonzero,
    int_lowest_or_zero,
    null_dec,
    dec_lowest,
    dec_minus_one,
    dec_zero,
    dec_lowest_or_zero,
    null_dbl,
    dbl_huge,
    dbl_nan
  };
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(make_column(int_c, 0, 0, true));
  columns.push_back(make_column(int_c, int_low, 7, false));
  columns.push_back(make_column(int_c, -1, 2, false));
  columns.push_back(make_column(int_c, 0, 3, false));
  columns.push_back(make_column(int_c, 5, 0, false));
  columns.push_back(make_column(int_c, int_low, 0, false));
  columns.push_back(make_column(dec_c, std::int64_t{0}, std::int64_t{0}, true));
  columns.push_back(make_column(dec_c, dec_low, std::int64_t{7}, false));
  columns.push_back(make_column(dec_c, std::int64_t{-1}, std::int64_t{2}, false));
  columns.push_back(make_column(dec_c, std::int64_t{0}, std::int64_t{3}, false));
  columns.push_back(make_column(dec_c, dec_low, std::int64_t{0}, false));
  columns.push_back(make_column(dbl_c, 0.0, 0.0, true));
  columns.push_back(make_column(dbl_c, std::numeric_limits<double>::lowest(), 1.5, false));
  columns.push_back(make_column(dbl_c, std::numeric_limits<double>::quiet_NaN(), 2.5, false));
  std::vector<cudf::column_view> views;
  for (auto const& col : columns) {
    views.push_back(col->view());
  }
  cudf::table_view const tv{views};

  auto const int_t      = logical_type::make(type_id::INTEGER);
  auto const smallint_t = logical_type::make(type_id::SMALLINT);
  auto const bool_t     = logical_type::make(type_id::BOOLEAN);
  auto const dbl_t      = logical_type::make(type_id::DOUBLE);
  auto const float_t    = logical_type::make(type_id::FLOAT);
  auto const dec18_0    = logical_type::make_decimal(18, 0);
  auto const dec18_2    = logical_type::make_decimal(18, 2);
  auto const dec9_2     = logical_type::make_decimal(9, 2);
  auto const dec9_9     = logical_type::make_decimal(9, 9);
  using sirius::function_id;
  auto call = [](function_id fid, logical_type ret, auto... operands) {
    std::vector<std::unique_ptr<ast_node>> args;
    (args.push_back(std::move(operands)), ...);
    return make_func(fid, std::move(args), ret);
  };
  auto int_col = [&](column c) { return make_ref_typed(c, int_t); };
  auto dec_col = [&](column c) { return make_ref_typed(c, dec18_0); };
  auto dbl_col = [&](column c) { return make_ref_typed(c, dbl_t); };

  // The three kinds of operand under test. When `poisoned`, row 0 additionally carries the
  // Overflow Poison of `lowest * lowest`, a term that is 0 in row 1.
  auto int_operand = [&](column payload, bool poisoned) {
    auto operand = call(function_id::add, int_t, int_col(null_int), int_col(payload));
    if (!poisoned) { return operand; }
    return call(
      function_id::add,
      int_t,
      std::move(operand),
      call(function_id::mul, int_t, int_col(int_lowest_or_zero), int_col(int_lowest_or_zero)));
  };
  auto dec_operand = [&](column payload, bool poisoned) {
    auto operand = call(function_id::add, dec18_0, dec_col(null_dec), dec_col(payload));
    if (!poisoned) { return operand; }
    return call(
      function_id::add,
      dec18_0,
      std::move(operand),
      call(function_id::mul, dec18_0, dec_col(dec_lowest_or_zero), dec_col(dec_lowest_or_zero)));
  };
  auto dbl_operand = [&](column payload, bool poisoned) {
    auto operand = call(function_id::add, dbl_t, dbl_col(null_dbl), dbl_col(payload));
    if (!poisoned) { return operand; }
    return call(
      function_id::add,
      dbl_t,
      std::move(operand),
      make_cast(
        call(function_id::mul, int_t, int_col(int_lowest_or_zero), int_col(int_lowest_or_zero)),
        dbl_t,
        false));
  };

  // Each operation's own check would fire on the payload of row 0, or its divisor's payload there
  // is zero.
  auto make_cases = [&](bool poisoned) {
    auto i = [&](column payload) { return int_operand(payload, poisoned); };
    auto d = [&](column payload) { return dec_operand(payload, poisoned); };
    auto f = [&](column payload) { return dbl_operand(payload, poisoned); };
    std::vector<std::pair<char const*, std::unique_ptr<ast_node>>> cases;
    cases.emplace_back("i + -1",
                       call(function_id::add, int_t, i(int_lowest), int_col(int_minus_one)));
    cases.emplace_back("i - 1", call(function_id::sub, int_t, i(int_lowest), make_int_const(1)));
    cases.emplace_back("i * -1",
                       call(function_id::mul, int_t, i(int_lowest), int_col(int_minus_one)));
    cases.emplace_back("i / -1",
                       call(function_id::div, int_t, i(int_lowest), int_col(int_minus_one)));
    cases.emplace_back("i // -1",
                       call(function_id::int_div, int_t, i(int_lowest), int_col(int_minus_one)));
    cases.emplace_back("i % -1",
                       call(function_id::mod, int_t, i(int_lowest), int_col(int_minus_one)));
    cases.emplace_back("-1 / i",
                       call(function_id::div, int_t, int_col(int_minus_one), i(int_zero)));
    cases.emplace_back("-1 % i",
                       call(function_id::mod, int_t, int_col(int_minus_one), i(int_zero)));
    cases.emplace_back("-i", call(function_id::negate, int_t, i(int_lowest)));
    cases.emplace_back("abs(i)", call(function_id::abs, int_t, i(int_lowest)));
    cases.emplace_back("CAST(i AS SMALLINT)", make_cast(i(int_lowest), smallint_t, false));
    cases.emplace_back("CAST(i AS DECIMAL(9, 2))", make_cast(i(int_lowest), dec9_2, false));
    // 1 does not fit DECIMAL(9, 9), so casting TRUE overflows.
    cases.emplace_back("CAST(CAST(i AS BOOLEAN) AS DECIMAL(9, 9))",
                       make_cast(make_cast(i(int_nonzero), bool_t, false), dec9_9, false));
    cases.emplace_back("d + -1",
                       call(function_id::add, dec18_0, d(dec_lowest), dec_col(dec_minus_one)));
    cases.emplace_back("d - 1",
                       call(function_id::sub, dec18_0, d(dec_lowest), make_dec64_const(1, 18, 0)));
    cases.emplace_back("d * -1",
                       call(function_id::mul, dec18_0, d(dec_lowest), dec_col(dec_minus_one)));
    cases.emplace_back("d / -1",
                       call(function_id::div, dec18_0, d(dec_lowest), dec_col(dec_minus_one)));
    cases.emplace_back("d % -1",
                       call(function_id::mod, dec18_0, d(dec_lowest), dec_col(dec_minus_one)));
    cases.emplace_back("-1 / d",
                       call(function_id::div, dec18_0, dec_col(dec_minus_one), d(dec_zero)));
    cases.emplace_back("-1 % d",
                       call(function_id::mod, dec18_0, dec_col(dec_minus_one), d(dec_zero)));
    cases.emplace_back("-d", call(function_id::negate, dec18_0, d(dec_lowest)));
    cases.emplace_back("abs(d)", call(function_id::abs, dec18_0, d(dec_lowest)));
    cases.emplace_back("CAST(d AS SMALLINT)", make_cast(d(dec_lowest), smallint_t, false));
    cases.emplace_back("CAST(d AS DECIMAL(18, 2))", make_cast(d(dec_lowest), dec18_2, false));
    // The inner cast hands its wrapped product to the cast that drops the scale digits again.
    cases.emplace_back("CAST(CAST(d AS DECIMAL(18, 2)) AS DECIMAL(18, 0))",
                       make_cast(make_cast(d(dec_lowest), dec18_2, false), dec18_0, false));
    cases.emplace_back("f / x", call(function_id::div, dbl_t, f(dbl_huge), dbl_col(dbl_nan)));
    cases.emplace_back("x / f", call(function_id::div, dbl_t, dbl_col(dbl_nan), f(dbl_huge)));
    cases.emplace_back("CAST(f AS INTEGER)", make_cast(f(dbl_huge), int_t, false));
    cases.emplace_back("CAST(NaN AS INTEGER)", make_cast(f(dbl_nan), int_t, false));
    cases.emplace_back("CAST(f AS FLOAT)", make_cast(f(dbl_huge), float_t, false));
    cases.emplace_back("CAST(f AS DECIMAL(9, 2))", make_cast(f(dbl_huge), dec9_2, false));
    cases.emplace_back("CAST(NaN AS DECIMAL(9, 2))", make_cast(f(dbl_nan), dec9_2, false));
    return cases;
  };

  SECTION("a NULL operand's payload raises nothing and leaves the row NULL")
  {
    for (auto& [name, expr] : make_cases(/*poisoned=*/false)) {
      CAPTURE(name);
      std::array<sirius::ast::node const*, 1> const in = {expr.get()};
      auto const plan                                  = sirius::nvrtc::plan_project_sink(in, tv);
      REQUIRE(plan.has_value());
      REQUIRE(plan->is_direct());
      exp_executor project(*expr, mr, stream, nvrtc_policy);
      std::unique_ptr<cudf::table> projected;
      REQUIRE_NOTHROW(projected = project.evaluate(tv));
      CHECK(copy_valids_to_host(projected->view().column(0)) == std::vector<bool>{false, true});

      // `<expr> IS NULL` keeps the value valid, so the FilterSink sees any poison of row 0.
      auto const pred = make_unary(sirius::ast::unary_op::kind::op_is_null, std::move(expr));
      REQUIRE(sirius::nvrtc::plan_filter_sink(*pred, tv).has_value());
      exp_executor filter(*pred, mr, stream, nvrtc_policy);
      std::unique_ptr<cudf::table> survivors;
      REQUIRE_NOTHROW(survivors = filter.select(tv));
      CHECK(survivors->num_rows() == 1);
    }
  }

  SECTION("every operation hands on the Overflow Poison of a NULL operand")
  {
    for (auto& [name, expr] : make_cases(/*poisoned=*/true)) {
      CAPTURE(name);
      std::array<sirius::ast::node const*, 1> const in = {expr.get()};
      auto const plan                                  = sirius::nvrtc::plan_project_sink(in, tv);
      REQUIRE(plan.has_value());
      REQUIRE(plan->is_direct());
      exp_executor project(*expr, mr, stream, nvrtc_policy);
      CHECK_THROWS_AS(project.evaluate(tv), sirius::invalid_input_exception);

      auto const pred = make_unary(sirius::ast::unary_op::kind::op_is_null, std::move(expr));
      REQUIRE(sirius::nvrtc::plan_filter_sink(*pred, tv).has_value());
      exp_executor filter(*pred, mr, stream, nvrtc_policy);
      CHECK_THROWS_AS(filter.select(tv), sirius::invalid_input_exception);
    }
  }
}

//===----------------------------------------------------------------------===//
// Poison Scopes: Overflow Poison raised in one kernel and guarded in another
//===----------------------------------------------------------------------===//
namespace {

constexpr auto int32_max = std::numeric_limits<std::int32_t>::max();
constexpr auto int32_min = std::numeric_limits<std::int32_t>::min();

/** One row of the input of a Poison Scope test: the guard `g` and the operands `a` and `b`. */
struct guard_row {
  std::optional<std::int32_t> g;
  std::int32_t a;
  std::int32_t b;
};

/** A row on which no operation raises: `g` is 1 or 2, `a` is the row number, `b` is small. */
[[nodiscard]] guard_row clean_row(std::size_t i)
{
  return guard_row{i % 3 == 2 ? 2 : 1, static_cast<std::int32_t>(i), 7};
}

/**
 * A row that `g = 1` and `g <> 0` exclude, and on which `a + b` overflows and `a % g` and `a // g`
 * divide by zero.
 */
constexpr guard_row guarded_poison{0, int32_max, int32_max};

/** A row whose NULL guard excludes it, and on which `a + b` overflows. */
constexpr guard_row null_guarded_poison{std::nullopt, int32_max, int32_max};

/** A row that `g = 1` selects, and on which `a + b` overflows. */
constexpr guard_row exposed_poison{1, int32_max, int32_max};

constexpr std::int32_t guard_table_date = 10'957;  // 2000-01-01

/** `count` clean rows in which the rows of @p positions that exist are replaced by @p poisoned. */
[[nodiscard]] std::vector<guard_row> guard_rows_with(std::size_t count,
                                                     std::initializer_list<std::size_t> positions,
                                                     guard_row poisoned)
{
  std::vector<guard_row> rows;
  for (std::size_t i = 0; i < count; ++i) {
    rows.push_back(clean_row(i));
  }
  for (auto const position : positions) {
    if (position < count) { rows[position] = poisoned; }
  }
  return rows;
}

/** 100 rows whose poisoned rows `g = 1` and `g <> 0` exclude, two of them by a NULL guard. */
[[nodiscard]] std::vector<guard_row> guarded_rows()
{
  auto rows = guard_rows_with(100, {0, 31, 32, 50, 99}, guarded_poison);
  rows[7] = rows[64] = null_guarded_poison;
  return rows;
}

/** `guarded_rows()` with one more poisoned row, which `g = 1` selects. */
[[nodiscard]] std::vector<guard_row> exposed_rows()
{
  auto rows = guarded_rows();
  rows[40]  = exposed_poison;
  return rows;
}

// The types and operands of the Poison Scope expressions.
auto const guard_int_t     = logical_type::make(type_id::INTEGER);
auto const guard_bigint_t  = logical_type::make(type_id::BIGINT);
auto const guard_varchar_t = logical_type::make(type_id::VARCHAR);
auto const guard_date_t    = logical_type::make(type_id::DATE);

[[nodiscard]] std::unique_ptr<ast_node> ref_g() { return make_ref_typed(0, guard_int_t); }
[[nodiscard]] std::unique_ptr<ast_node> ref_a() { return make_ref_typed(1, guard_int_t); }
[[nodiscard]] std::unique_ptr<ast_node> ref_b() { return make_ref_typed(2, guard_int_t); }
[[nodiscard]] std::unique_ptr<ast_node> ref_s() { return make_ref_typed(3, guard_varchar_t); }
[[nodiscard]] std::unique_ptr<ast_node> ref_d() { return make_ref_typed(4, guard_date_t); }

template <typename... Operands>
[[nodiscard]] std::unique_ptr<ast_node> call_of(sirius::function_id function,
                                                logical_type result,
                                                Operands... operands)
{
  std::vector<std::unique_ptr<ast_node>> args;
  (args.push_back(std::move(operands)), ...);
  return make_func(function, std::move(args), std::move(result));
}

/** `CASE WHEN when THEN then ELSE otherwise END`. */
[[nodiscard]] std::unique_ptr<ast_node> case_of(std::unique_ptr<ast_node> when,
                                                std::unique_ptr<ast_node> then,
                                                std::unique_ptr<ast_node> otherwise,
                                                logical_type result)
{
  std::vector<sirius::ast::case_expr::when_then> cases;
  cases.push_back(sirius::ast::case_expr::when_then{std::move(when), std::move(then)});
  return std::make_unique<ast_node>(
    sirius::ast::case_expr{std::move(cases), std::move(otherwise), std::move(result)});
}

template <typename... Operands>
[[nodiscard]] std::unique_ptr<ast_node> conjunction_of(sirius::ast::conjunction::kind kind,
                                                       Operands... operands)
{
  std::vector<std::unique_ptr<ast_node>> children;
  (children.push_back(std::move(operands)), ...);
  return make_conj(kind, std::move(children));
}

[[nodiscard]] std::unique_ptr<ast_node> g_compared(sirius::comparison_type op, std::int32_t value)
{
  return make_cmp(op, ref_g(), make_int_const(value));
}
[[nodiscard]] std::unique_ptr<ast_node> g_is_0()
{
  return g_compared(sirius::comparison_type::equal, 0);
}
[[nodiscard]] std::unique_ptr<ast_node> g_is_1()
{
  return g_compared(sirius::comparison_type::equal, 1);
}
[[nodiscard]] std::unique_ptr<ast_node> g_is_not_0()
{
  return g_compared(sirius::comparison_type::not_equal, 0);
}
[[nodiscard]] std::unique_ptr<ast_node> a_plus_b()
{
  return call_of(sirius::function_id::add, guard_int_t, ref_a(), ref_b());
}
[[nodiscard]] std::unique_ptr<ast_node> a_mod_g()
{
  return call_of(sirius::function_id::mod, guard_int_t, ref_a(), ref_g());
}
[[nodiscard]] std::unique_ptr<ast_node> a_mod_g_is_1()
{
  return make_cmp(sirius::comparison_type::equal, a_mod_g(), make_int_const(1));
}
/**
 * `d + (a % g) > DATE '2000-01-01'`. DATE + INTEGER keeps it out of every kernel, so the
 * materialize path evaluates it and a kernel of its own computes `a % g`.
 */
[[nodiscard]] std::unique_ptr<ast_node> d_plus_a_mod_g_is_later()
{
  return make_cmp(sirius::comparison_type::gt,
                  call_of(sirius::function_id::add, guard_date_t, ref_d(), a_mod_g()),
                  make_date_const(guard_table_date));
}
[[nodiscard]] std::unique_ptr<ast_node> as_text(std::unique_ptr<ast_node> value)
{
  return make_cast(std::move(value), guard_varchar_t, false);
}
[[nodiscard]] std::unique_ptr<ast_node> upper_of(std::unique_ptr<ast_node> text)
{
  return call_of(sirius::function_id::upper, guard_varchar_t, std::move(text));
}
[[nodiscard]] std::unique_ptr<ast_node> length_of(std::unique_ptr<ast_node> text)
{
  return call_of(sirius::function_id::strlen, guard_bigint_t, std::move(text));
}

/** What the error names when `a + b` overflows. */
constexpr char const* sum_site = "INTEGER + INTEGER -> INTEGER";

/**
 * `CASE WHEN g = 1 THEN strlen(upper(CAST(a + b AS VARCHAR))) ELSE -1 END`: the guard is in the
 * kernel that reads the boundary upper(...).
 */
[[nodiscard]] std::unique_ptr<ast_node> guard_in_consuming_kernel()
{
  return case_of(
    g_is_1(), length_of(upper_of(as_text(a_plus_b()))), make_bigint_const(-1), guard_bigint_t);
}

/**
 * `CASE WHEN g = 1 THEN CAST(a + b AS VARCHAR) ELSE 'n' END`: the CASE has a VARCHAR result, so
 * the materialize path evaluates it and its guard.
 */
[[nodiscard]] std::unique_ptr<ast_node> guard_on_materialize_path()
{
  return case_of(g_is_1(), as_text(a_plus_b()), make_str_const("n"), guard_varchar_t);
}

/**
 * An expression whose guard and guarded operation no single kernel holds: the operation is under a
 * Materialization Boundary, or the guard is evaluated on the materialize path.
 */
struct split_guard_shape {
  std::string name;
  std::function<std::unique_ptr<ast_node>()> build;
  /** What the error names for an `exposed_poison` row; empty when such a row does not raise. */
  std::string exposed_site;
};

[[nodiscard]] std::vector<split_guard_shape> split_guard_shapes()
{
  using kind = sirius::ast::conjunction::kind;
  std::vector<split_guard_shape> shapes;

  shapes.push_back({"CASE WHEN g = 1 THEN strlen(upper(CAST(a + b AS VARCHAR))) ELSE -1 END",
                    guard_in_consuming_kernel,
                    sum_site});
  shapes.push_back({"CASE WHEN g = 1 THEN CAST(a + b AS VARCHAR) ELSE 'n' END",
                    guard_on_materialize_path,
                    sum_site});
  shapes.push_back(
    {"CASE WHEN g = 1 THEN CASE WHEN a < 100 THEN CAST(a + b AS VARCHAR) ELSE 'big' END ELSE 'n' "
     "END",
     [] {
       return case_of(g_is_1(),
                      case_of(make_cmp(sirius::comparison_type::lt, ref_a(), make_int_const(100)),
                              as_text(a_plus_b()),
                              make_str_const("big"),
                              guard_varchar_t),
                      make_str_const("n"),
                      guard_varchar_t);
     },
     ""});
  // The arm's kernel reads a boundary of its own, upper(...), whose input is a third kernel.
  shapes.push_back(
    {"CASE WHEN g = 1 THEN CAST(strlen(upper(CAST(a + b AS VARCHAR))) + CAST(a AS BIGINT) AS "
     "VARCHAR) ELSE 'n' END",
     [] {
       return case_of(g_is_1(),
                      as_text(call_of(sirius::function_id::add,
                                      guard_bigint_t,
                                      length_of(upper_of(as_text(a_plus_b()))),
                                      make_cast(ref_a(), guard_bigint_t, false))),
                      make_str_const("n"),
                      guard_varchar_t);
     },
     sum_site});
  // The WHEN is an AND or OR, which one kernel computes as a condition.
  shapes.push_back({"CASE WHEN g <> 0 AND a % g = 1 THEN 'odd' ELSE 'other' END",
                    [] {
                      return case_of(conjunction_of(kind::op_and, g_is_not_0(), a_mod_g_is_1()),
                                     make_str_const("odd"),
                                     make_str_const("other"),
                                     guard_varchar_t);
                    },
                    ""});
  shapes.push_back({"CASE WHEN g = 0 OR a % g = 1 THEN s ELSE 'other' END",
                    [] {
                      return case_of(conjunction_of(kind::op_or, g_is_0(), a_mod_g_is_1()),
                                     ref_s(),
                                     make_str_const("other"),
                                     guard_varchar_t);
                    },
                    ""});
  shapes.push_back({"COALESCE(CASE WHEN g = 0 THEN s END, CAST(a % g AS VARCHAR))",
                    [] {
                      std::vector<std::unique_ptr<ast_node>> children;
                      children.push_back(case_of(
                        g_is_0(), ref_s(), make_null_const(guard_varchar_t), guard_varchar_t));
                      children.push_back(as_text(a_mod_g()));
                      return make_coalesce(std::move(children), guard_varchar_t);
                    },
                    ""});
  // Guard and operation are both under the boundary.
  shapes.push_back(
    {"strlen(upper(CASE WHEN g <> 0 THEN CAST(a // g AS VARCHAR) ELSE 'none' END))",
     [] {
       return length_of(upper_of(
         case_of(g_is_not_0(),
                 as_text(call_of(sirius::function_id::int_div, guard_int_t, ref_a(), ref_g())),
                 make_str_const("none"),
                 guard_varchar_t)));
     },
     ""});
  return shapes;
}

/** The device resources of a Poison Scope test, and the two outcomes it requires of `NVRTC_JIT`. */
struct poison_scope_test {
  ::cuda::stream_ref stream         = cudf::get_default_stream();
  rmm::device_async_resource_ref mr = get_resource_ref(*get_default_gpu_space());

  /**
   * Returns the table of @p rows: column 0 is `g` (INTEGER, nullable when a row's guard is NULL), 1
   * is `a` (INTEGER), 2 is `b` (INTEGER), 3 is `s` (VARCHAR, 'ab' on every row) and 4 is `d` (DATE,
   * 2000-01-01 on every row).
   */
  [[nodiscard]] cudf::table table_of(std::vector<guard_row> const& rows) const
  {
    std::vector<std::int32_t> g;
    std::vector<bool> g_valid;
    std::vector<std::int32_t> a;
    std::vector<std::int32_t> b;
    for (auto const& row : rows) {
      g.push_back(row.g.value_or(0));
      g_valid.push_back(row.g.has_value());
      a.push_back(row.a);
      b.push_back(row.b);
    }
    if (std::ranges::all_of(g_valid, [](bool valid) { return valid; })) { g_valid.clear(); }
    cudf::data_type const int32_type{cudf::type_id::INT32};
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(make_bulk_column<std::int32_t>(int32_type, g, g_valid, stream, mr));
    columns.push_back(make_bulk_column<std::int32_t>(int32_type, a, {}, stream, mr));
    columns.push_back(make_bulk_column<std::int32_t>(int32_type, b, {}, stream, mr));
    columns.push_back(
      make_bulk_strings(std::vector<std::string>(rows.size(), "ab"), {}, stream, mr));
    columns.push_back(
      make_bulk_column<std::int32_t>(cudf::data_type{cudf::type_id::TIMESTAMP_DAYS},
                                     std::vector<std::int32_t>(rows.size(), guard_table_date),
                                     {},
                                     stream,
                                     mr));
    return cudf::table{std::move(columns)};
  }

  /**
   * Requires that evaluating @p expressions over @p input raises nothing and gives the values of
   * `MATERIALIZE`, which wraps a guarded operation on the rows its guard excludes and discards the
   * result. test_gpu_execution_sql_errors.cpp compares such expressions with DuckDB.
   */
  void require_no_raise(auto const& expressions, cudf::table_view const& input) const
  {
    exp_executor jit(expressions, mr, stream, nvrtc_policy);
    exp_executor materialize(expressions, mr, stream, materialize_policy);
    expect_tables_equal(jit.evaluate(input)->view(), materialize.evaluate(input)->view());
  }

  /** Requires that evaluating @p expressions over @p input raises an error that names @p site. */
  void require_raises(auto const& expressions,
                      cudf::table_view const& input,
                      std::string const& site) const
  {
    exp_executor exec(expressions, mr, stream, nvrtc_policy);
    REQUIRE_THROWS_MATCHES(
      exec.evaluate(input),
      sirius::invalid_input_exception,
      Catch::Matchers::MessageMatches(Catch::Matchers::ContainsSubstring(site)));
  }
};

}  // namespace

TEST_CASE_METHOD(
  poison_scope_test,
  "nvrtc_jit - Overflow Poison that a guard outside its kernel excludes does not raise",
  "[expression_evaluator][nvrtc_jit][sql_errors][poison_scope]")
{
  auto const guarded = table_of(guarded_rows());
  auto const empty   = table_of({});
  for (auto const& shape : split_guard_shapes()) {
    CAPTURE(shape.name);
    auto const expr = shape.build();
    require_no_raise(*expr, guarded.view());
    require_no_raise(*expr, empty.view());
  }
}

TEST_CASE_METHOD(
  poison_scope_test,
  "nvrtc_jit - Overflow Poison raised outside the consuming kernel raises on a row DuckDB "
  "evaluates",
  "[expression_evaluator][nvrtc_jit][sql_errors][poison_scope]")
{
  // One poisoned row, which `g = 1` excludes.
  auto const table = table_of(guard_rows_with(100, {57}, guarded_poison));

  SECTION("a row its guard selects")
  {
    // Guarded poison surrounds the one row that must raise.
    auto const exposed = table_of(exposed_rows());
    for (auto const& shape : split_guard_shapes()) {
      if (shape.exposed_site.empty()) { continue; }
      CAPTURE(shape.name);
      require_raises(*shape.build(), exposed.view(), shape.exposed_site);
    }
  }

  SECTION("an operation without a guard")
  {
    require_raises(*length_of(upper_of(as_text(a_plus_b()))), table.view(), sum_site);
    require_raises(*as_text(a_plus_b()), table.view(), sum_site);
  }

  SECTION("an ELSE and a later COALESCE child")
  {
    // ELSE is evaluated on the rows no WHEN takes.
    require_raises(*case_of(g_is_1(), make_str_const("n"), as_text(a_plus_b()), guard_varchar_t),
                   table.view(),
                   sum_site);
    // A later COALESCE child is evaluated on the rows that are still NULL.
    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(
      case_of(g_is_1(), ref_s(), make_null_const(guard_varchar_t), guard_varchar_t));
    children.push_back(as_text(a_plus_b()));
    require_raises(*make_coalesce(std::move(children), guard_varchar_t), table.view(), sum_site);
  }

  SECTION("a WHEN on a row no earlier WHEN took")
  {
    auto const two_whens = [](std::int32_t first_takes) {
      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back(sirius::ast::case_expr::when_then{
        g_compared(sirius::comparison_type::equal, first_takes), make_str_const("first")});
      cases.push_back(sirius::ast::case_expr::when_then{a_mod_g_is_1(), make_str_const("odd")});
      return std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(cases), make_str_const("other"), guard_varchar_t});
    };

    // `g = 0` takes the row whose `a % g` divides by zero, so DuckDB never evaluates the second
    // WHEN there.
    require_no_raise(*two_whens(0), table.view());
    require_raises(*two_whens(5), table.view(), "INTEGER % INTEGER");
  }

  SECTION("an operation whose value is NULL")
  {
    // `g + abs(a)` is NULL on row 1, where abs(a) overflows: DuckDB raises all the same.
    auto rows = guard_rows_with(4, {}, guarded_poison);
    rows[1]   = guard_row{std::nullopt, int32_min, 0};
    require_raises(*length_of(upper_of(
                     as_text(call_of(sirius::function_id::add,
                                     guard_int_t,
                                     ref_g(),
                                     call_of(sirius::function_id::abs, guard_int_t, ref_a()))))),
                   table_of(rows).view(),
                   "abs(INTEGER) -> INTEGER");
  }
}

TEST_CASE_METHOD(poison_scope_test,
                 "nvrtc_jit - a constant WHEN keeps or drops the Overflow Poison of a whole branch",
                 "[expression_evaluator][nvrtc_jit][sql_errors][poison_scope]")
{
  auto const table      = table_of(guard_rows_with(40, {0, 33}, guarded_poison));
  auto const bool_const = [](bool value) {
    return std::make_unique<ast_node>(
      sirius::ast::constant{sirius::value{value}, logical_type::make(type_id::BOOLEAN)});
  };

  // DuckDB folds a constant WHEN away; the planner can still hand one to the evaluator.
  require_no_raise(
    *case_of(bool_const(true), make_str_const("x"), as_text(a_plus_b()), guard_varchar_t),
    table.view());
  require_no_raise(
    *case_of(bool_const(false), as_text(a_plus_b()), make_str_const("n"), guard_varchar_t),
    table.view());
  require_raises(
    *case_of(bool_const(false), make_str_const("x"), as_text(a_plus_b()), guard_varchar_t),
    table.view(),
    sum_site);
}

TEST_CASE_METHOD(poison_scope_test,
                 "nvrtc_jit - an eager CASE keeps poison on rows its WHEN discards",
                 "[expression_evaluator][nvrtc_jit][sql_errors][poison_scope]")
{
  auto const table = table_of(guard_rows_with(40, {33}, guarded_poison));

  SECTION("fused CASE")
  {
    auto expr = case_of(g_is_1(), a_plus_b(), make_null_const(guard_int_t), guard_int_t);
    require_no_raise(*expr, table.view());
    expr->get<sirius::ast::case_expr>().eager = true;
    require_raises(*expr, table.view(), sum_site);
  }

  SECTION("materialized VARCHAR CASE")
  {
    auto expr = guard_on_materialize_path();
    require_no_raise(*expr, table.view());
    expr->get<sirius::ast::case_expr>().eager = true;
    require_raises(*expr, table.view(), sum_site);
  }

  SECTION("a WHEN evaluates both operands of AND")
  {
    using kind = sirius::ast::conjunction::kind;
    for (auto const& type : {guard_int_t, guard_varchar_t}) {
      auto then_value = type == guard_int_t ? make_int_const(1) : make_str_const("selected");
      auto expr       = case_of(conjunction_of(kind::op_and, g_is_not_0(), a_mod_g_is_1()),
                          std::move(then_value),
                          make_null_const(type),
                          type);
      require_no_raise(*expr, table.view());
      expr->get<sirius::ast::case_expr>().eager = true;
      require_raises(*expr, table.view(), "INTEGER % INTEGER");
    }
  }
}

TEST_CASE_METHOD(poison_scope_test,
                 "nvrtc_jit - TRY turns the Overflow Poison of a boundary into NULL",
                 "[expression_evaluator][nvrtc_jit][sql_errors][poison_scope]")
{
  auto const rows = guard_rows_with(70, {0, 32, 69}, guarded_poison);
  auto const expr =
    make_unary(sirius::ast::unary_op::kind::op_try, length_of(upper_of(as_text(a_plus_b()))));

  // `MATERIALIZE` has no TRY, so the expected lengths and NULLs are computed here.
  std::vector<std::int64_t> lengths;
  std::vector<bool> valid;
  for (auto const& row : rows) {
    auto const sum = std::int64_t{row.a} + std::int64_t{row.b};
    lengths.push_back(static_cast<std::int64_t>(std::to_string(sum).size()));
    valid.push_back(sum <= int32_max);
  }
  auto const expected = make_bulk_column<std::int64_t>(
    cudf::data_type{cudf::type_id::INT64}, lengths, valid, stream, mr);
  exp_executor exec(*expr, mr, stream, nvrtc_policy);
  expect_columns_equal(exec.evaluate(table_of(rows).view())->view().column(0), expected->view());
}

TEST_CASE_METHOD(poison_scope_test,
                 "nvrtc_jit - a projection list keeps guarded Overflow Poison apart per expression",
                 "[expression_evaluator][nvrtc_jit][sql_errors][poison_scope]")
{
  // One fused root with a boundary, and one VARCHAR root that takes the materialize path.
  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  exprs.push_back(guard_in_consuming_kernel());
  exprs.push_back(guard_on_materialize_path());

  require_no_raise(exprs, table_of(guarded_rows()).view());
  require_raises(exprs, table_of(exposed_rows()).view(), sum_site);
}

TEST_CASE_METHOD(poison_scope_test,
                 "nvrtc_jit - a Poison Mask names the poisoned rows of any batch shape",
                 "[expression_evaluator][nvrtc_jit][sql_errors][poison_scope]")
{
  auto const count = GENERATE(std::size_t{1},
                              std::size_t{31},
                              std::size_t{32},
                              std::size_t{33},
                              std::size_t{1023},
                              std::size_t{1024},
                              std::size_t{1025},
                              std::size_t{4097});
  // Where the poisoned rows are: the first row, the last row (which the items past the end of the
  // batch evaluate again), or the rows on either side of a bitmask word and of a kernel tile.
  enum class placement { first, last, edges };
  auto const where = GENERATE(placement::first, placement::last, placement::edges);
  auto const lead  = GENERATE(std::size_t{0}, std::size_t{5});
  // Whether the kernel that reads the boundary holds the guard, or the materialize path does.
  auto const guard_in_kernel = GENERATE(true, false);
  CAPTURE(count, static_cast<int>(where), lead, guard_in_kernel);

  auto const rows_with = [&](guard_row poisoned) {
    std::vector<guard_row> body;
    switch (where) {
      case placement::first: body = guard_rows_with(count, {0}, poisoned); break;
      case placement::last: body = guard_rows_with(count, {count - 1}, poisoned); break;
      case placement::edges:
        body = guard_rows_with(count, {31, 32, 63, 64, 1023, 1024, 4095, 4096}, poisoned);
        break;
    }
    // The rows before a sliced input raise if anything reads them.
    std::vector<guard_row> rows(lead, exposed_poison);
    rows.insert(rows.end(), body.begin(), body.end());
    return rows;
  };
  auto const sliced = [&](cudf::table const& table) {
    return cudf::slice(
             table.view(),
             {static_cast<cudf::size_type>(lead), static_cast<cudf::size_type>(lead + count)},
             stream)
      .front();
  };

  auto const expr    = guard_in_kernel ? guard_in_consuming_kernel() : guard_on_materialize_path();
  auto const guarded = table_of(rows_with(guarded_poison));
  require_no_raise(*expr, sliced(guarded));

  if (where != placement::edges || count > 31) {
    auto const exposed = table_of(rows_with(exposed_poison));
    require_raises(*expr, sliced(exposed), sum_site);
  }
}

TEST_CASE_METHOD(
  poison_scope_test,
  "nvrtc_jit - a filter drops the Overflow Poison of the rows an earlier operand decides",
  "[expression_evaluator][nvrtc_jit][sql_errors][poison_scope]")
{
  using kind       = sirius::ast::conjunction::kind;
  auto const table = table_of(guarded_rows());
  auto const tv    = table.view();

  struct guarded_filter {
    std::string name;
    std::unique_ptr<ast_node> predicate;
    bool fused;  ///< Whether a FilterSink kernel computes the predicate.
  };
  std::vector<guarded_filter> filters;
  filters.push_back({"g = 1 AND upper(CAST(a + b AS VARCHAR)) <> 'X'",
                     conjunction_of(kind::op_and,
                                    g_is_1(),
                                    make_cmp(sirius::comparison_type::not_equal,
                                             upper_of(as_text(a_plus_b())),
                                             make_str_const("X"))),
                     true});
  filters.push_back(
    {"g = 0 OR upper(CAST(a % g AS VARCHAR)) = '1'",
     conjunction_of(
       kind::op_or,
       g_is_0(),
       make_cmp(sirius::comparison_type::equal, upper_of(as_text(a_mod_g())), make_str_const("1"))),
     true});
  filters.push_back({"g <> 0 AND d + (a % g) > DATE '2000-01-01'",
                     conjunction_of(kind::op_and, g_is_not_0(), d_plus_a_mod_g_is_later()),
                     false});
  filters.push_back({"g = 0 OR d + (a % g) > DATE '2000-01-01'",
                     conjunction_of(kind::op_or, g_is_0(), d_plus_a_mod_g_is_later()),
                     false});

  SECTION("the rows an earlier operand decides raise nothing")
  {
    std::array<cudf::size_type, 1> const output{2};
    for (auto const& filter : filters) {
      CAPTURE(filter.name);
      REQUIRE(sirius::nvrtc::plan_filter_sink(*filter.predicate, tv).has_value() == filter.fused);
      exp_executor jit(*filter.predicate, mr, stream, nvrtc_policy);
      // MATERIALIZE raises for a zero divisor, so the oracle short-circuits as a FILTER does.
      exp_executor materialize(*filter.predicate, mr, stream, materialize_policy);
      materialize.enable_short_circuit();
      std::unique_ptr<cudf::column> survivors;
      std::unique_ptr<cudf::column> expected_survivors;
      auto const selected = jit.select_with_survivors(tv, output, survivors);
      auto const expected = materialize.select_with_survivors(tv, output, expected_survivors);
      expect_tables_equal(selected->view(), expected->view());
      expect_columns_equal(survivors->view(), expected_survivors->view());
    }
  }

  SECTION("a row the earlier operand leaves undecided raises")
  {
    auto const exposed = table_of(exposed_rows());
    exp_executor fused(*filters[0].predicate, mr, stream, nvrtc_policy);
    REQUIRE_THROWS_WITH(fused.select(exposed.view()), Catch::Matchers::ContainsSubstring(sum_site));

    // Without the guard every row evaluates `a % g`.
    auto const unguarded = d_plus_a_mod_g_is_later();
    exp_executor unfused(*unguarded, mr, stream, nvrtc_policy);
    REQUIRE_THROWS_WITH(unfused.select(tv),
                        Catch::Matchers::ContainsSubstring("INTEGER % INTEGER"));
  }

  SECTION("an AND evaluated as a value runs every operand on every row")
  {
    // The same AND in a projection list is a value, which DuckDB computes with `Execute`.
    require_raises(*filters[2].predicate, tv, "INTEGER % INTEGER");
  }
}

TEST_CASE_METHOD(
  poison_scope_test,
  "nvrtc_jit - poison under a boundary compiles one more kernel, and only once it occurs",
  "[expression_evaluator][nvrtc_jit][sql_errors][poison_scope]")
{
  auto const expr     = guard_in_consuming_kernel();
  auto const clean    = table_of(guard_rows_with(100, {}, guarded_poison));
  auto const poisoned = table_of(guard_rows_with(100, {3, 64}, guarded_poison));
  auto& cache         = codegen::jit::KernelCache::instance();
  exp_executor exec(*expr, mr, stream, nvrtc_policy);

  cache.clear();
  REQUIRE(cache.size() == 0);
  // The kernel of `a + b`, which reports, and the kernel of the CASE, which reads upper(...).
  (void)exec.evaluate(clean.view());
  CHECK(cache.size() == 2);
  // Poison is part of the boundary column the CASE's kernel reads, as nullability is.
  (void)exec.evaluate(poisoned.view());
  CHECK(cache.size() == 3);
  (void)exec.evaluate(clean.view());
  (void)exec.evaluate(poisoned.view());
  CHECK(cache.size() == 3);
}

namespace {

/** `a + b > 0`, which carries Overflow Poison where the sum overflows. */
[[nodiscard]] std::unique_ptr<ast_node> sum_is_positive()
{
  return make_cmp(sirius::comparison_type::gt, a_plus_b(), make_int_const(0));
}
/** `CAST(a AS SMALLINT) >= 0`, which carries Overflow Poison where `a` is past SMALLINT. */
[[nodiscard]] std::unique_ptr<ast_node> narrowed_a_is_not_negative()
{
  return make_cmp(sirius::comparison_type::ge,
                  make_cast(ref_a(), logical_type::make(type_id::SMALLINT), false),
                  make_int_const(0));
}
/** `a >= 0`, TRUE on every row of the tables below. */
[[nodiscard]] std::unique_ptr<ast_node> a_is_not_negative()
{
  return make_cmp(sirius::comparison_type::ge, ref_a(), make_int_const(0));
}
/** `b < 100`, FALSE exactly on the rows whose `a + b` overflows. */
[[nodiscard]] std::unique_ptr<ast_node> b_is_small()
{
  return make_cmp(sirius::comparison_type::lt, ref_b(), make_int_const(100));
}

/** What the error names when `CAST(a AS SMALLINT)` overflows. */
constexpr char const* narrowing_site = "CAST(INTEGER AS SMALLINT)";
/** What the error names when `a % g` divides by zero. */
constexpr char const* modulo_site = "INTEGER % INTEGER";

/** A row on which `a % g` divides by zero and `b < 100` is FALSE. */
constexpr guard_row excluded_zero_divisor{0, 5, int32_max};
/** A row on which `a % g` divides by zero and `b < 100` is TRUE. */
constexpr guard_row exposed_zero_divisor{0, 5, 7};

/** The two outcomes a Filter Set test requires of `NVRTC_JIT`, through every entry point. */
struct filter_set_test : poison_scope_test {
  /**
   * Requires that the Filter Set @p predicate raises nothing over @p input and selects the rows
   * that `MATERIALIZE` selects.
   *
   * `MATERIALIZE` wraps an overflowing sum but raises for a zero divisor. Every Filter Set here
   * that divides does so in its first filter, on rows a later filter excludes, so the oracle
   * short-circuits the filters in reverse order, which selects the same rows.
   */
  void require_selects(ast_node const& predicate, cudf::table_view const& input) const
  {
    std::array<cudf::size_type, 2> const output{1, 3};
    auto const reversed = sirius::ast::clone(predicate);
    std::ranges::reverse(reversed->get<sirius::ast::conjunction>().children);
    exp_executor oracle(*reversed, mr, stream, materialize_policy);
    oracle.enable_short_circuit();
    std::unique_ptr<cudf::column> expected_survivors;
    auto const expected_projection =
      oracle.select_with_survivors(input, output, expected_survivors);
    auto const expected = oracle.select(input);

    exp_executor jit(sirius::filter_set_predicate{&predicate}, mr, stream, nvrtc_policy);
    expect_tables_equal(jit.select(input)->view(), expected->view());
    expect_tables_equal(jit.select(input, output)->view(), expected_projection->view());
    std::unique_ptr<cudf::column> survivors;
    expect_tables_equal(jit.select_with_survivors(input, output, survivors)->view(),
                        expected_projection->view());
    expect_columns_equal(survivors->view(), expected_survivors->view());
    // The mask a scan folds its dynamic filters into: only the truth of a row is meaningful.
    auto const mask = jit.evaluate(input);
    expect_tables_equal(cudf::apply_boolean_mask(input, mask->view().column(0), stream, mr)->view(),
                        expected->view());
  }

  /** Requires that the Filter Set @p predicate over @p input raises an error naming @p sites. */
  void require_raises(ast_node const& predicate,
                      cudf::table_view const& input,
                      std::initializer_list<std::string> sites) const
  {
    std::array<cudf::size_type, 1> const output{1};
    std::unique_ptr<cudf::column> survivors;
    exp_executor jit(sirius::filter_set_predicate{&predicate}, mr, stream, nvrtc_policy);
    for (auto const& site : sites) {
      auto const names_site =
        Catch::Matchers::MessageMatches(Catch::Matchers::ContainsSubstring(site));
      REQUIRE_THROWS_MATCHES(jit.select(input), sirius::invalid_input_exception, names_site);
      REQUIRE_THROWS_MATCHES(
        jit.select(input, output), sirius::invalid_input_exception, names_site);
      REQUIRE_THROWS_MATCHES(jit.select_with_survivors(input, output, survivors),
                             sirius::invalid_input_exception,
                             names_site);
      REQUIRE_THROWS_MATCHES(jit.evaluate(input), sirius::invalid_input_exception, names_site);
    }
  }

  /** Requires that @p predicate over @p input raises as the predicate of a FILTER operator. */
  void require_filter_operator_raises(ast_node const& predicate,
                                      cudf::table_view const& input) const
  {
    exp_executor jit(predicate, mr, stream, nvrtc_policy);
    REQUIRE_THROWS_AS(jit.select(input), sirius::invalid_input_exception);
  }
};

/** A Filter Set whose poisoned rows another filter excludes in `guarded_rows()`. */
struct excluded_poison_shape {
  std::string name;
  std::unique_ptr<ast_node> predicate;
  bool fused;  ///< Whether a FilterSink kernel computes the predicate.
  /** Whether the same AND raises in a FILTER operator, whose operands run in written order. */
  bool raises_in_written_order;
};

[[nodiscard]] std::vector<excluded_poison_shape> excluded_poison_shapes()
{
  using kind = sirius::ast::conjunction::kind;
  std::vector<excluded_poison_shape> shapes;
  shapes.push_back(
    {"a + b > 0 AND g = 1", conjunction_of(kind::op_and, sum_is_positive(), g_is_1()), true, true});
  shapes.push_back({"g = 1 AND a + b > 0",
                    conjunction_of(kind::op_and, g_is_1(), sum_is_positive()),
                    true,
                    false});
  shapes.push_back(
    {"(a + b > 0 AND a >= 0) AND g = 1",
     conjunction_of(kind::op_and,
                    conjunction_of(kind::op_and, sum_is_positive(), a_is_not_negative()),
                    g_is_1()),
     true,
     true});
  shapes.push_back({"a >= 0 AND (a + b > 0 AND g = 1)",
                    conjunction_of(kind::op_and,
                                   a_is_not_negative(),
                                   conjunction_of(kind::op_and, sum_is_positive(), g_is_1())),
                    true,
                    true});
  // Inside the OR the written order holds: `a + b` runs first. The set drops its poison outside.
  shapes.push_back(
    {"(a + b > 0 OR b = 5) AND g = 1",
     conjunction_of(
       kind::op_and,
       conjunction_of(kind::op_or,
                      sum_is_positive(),
                      make_cmp(sirius::comparison_type::equal, ref_b(), make_int_const(5))),
       g_is_1()),
     true,
     true});
  // The first filter is a Materialization Boundary, whose Poison Mask the kernel reads.
  shapes.push_back({"upper(CAST(a + b AS VARCHAR)) <> 'X' AND g = 1",
                    conjunction_of(kind::op_and,
                                   make_cmp(sirius::comparison_type::not_equal,
                                            upper_of(as_text(a_plus_b())),
                                            make_str_const("X")),
                                   g_is_1()),
                    true,
                    true});
  // No kernel computes DATE + INTEGER, so the materialize path joins the filters.
  shapes.push_back({"d + (a % g) > DATE '2000-01-01' AND g <> 0",
                    conjunction_of(kind::op_and, d_plus_a_mod_g_is_later(), g_is_not_0()),
                    false,
                    true});
  // The materialize path joins a filter with an AND that a Nested Kernel computes.
  shapes.push_back({"d + (a % g) > DATE '2000-01-01' AND (a + b > 0 AND g = 1)",
                    conjunction_of(kind::op_and,
                                   d_plus_a_mod_g_is_later(),
                                   conjunction_of(kind::op_and, sum_is_positive(), g_is_1())),
                    false,
                    true});
  return shapes;
}

}  // namespace

TEST_CASE_METHOD(
  filter_set_test,
  "nvrtc_jit - a Filter Set drops the Overflow Poison of the rows another filter excludes",
  "[expression_evaluator][nvrtc_jit][sql_errors][filter_set]")
{
  auto const guarded = table_of(guarded_rows());
  auto const empty   = table_of({});
  for (auto const& shape : excluded_poison_shapes()) {
    CAPTURE(shape.name);
    REQUIRE(sirius::nvrtc::plan_filter_sink(*shape.predicate, guarded.view()).has_value() ==
            shape.fused);
    require_selects(*shape.predicate, guarded.view());
    require_selects(*shape.predicate, empty.view());
    if (shape.raises_in_written_order) {
      require_filter_operator_raises(*shape.predicate, guarded.view());
    }
  }
}

TEST_CASE_METHOD(filter_set_test,
                 "nvrtc_jit - a Filter Set raises for a poisoned row that no filter excludes",
                 "[expression_evaluator][nvrtc_jit][sql_errors][filter_set]")
{
  using kind = sirius::ast::conjunction::kind;

  SECTION("in every order of three filters")
  {
    auto const guarded = table_of(guarded_rows());
    auto const exposed = table_of(exposed_rows());
    std::array<std::function<std::unique_ptr<ast_node>()>, 3> const filters{
      sum_is_positive, g_is_1, a_is_not_negative};
    std::array<std::size_t, 3> order{0, 1, 2};
    do {
      CAPTURE(order);
      auto const predicate =
        conjunction_of(kind::op_and, filters[order[0]](), filters[order[1]](), filters[order[2]]());
      require_selects(*predicate, guarded.view());
      require_raises(*predicate, exposed.view(), {sum_site});
    } while (std::ranges::next_permutation(order).found);
  }

  SECTION("for every shape, where the row passes the other filters")
  {
    auto const exposed = table_of(exposed_rows());
    for (auto const& shape : excluded_poison_shapes()) {
      if (!shape.fused) { continue; }
      CAPTURE(shape.name);
      require_raises(*shape.predicate, exposed.view(), {sum_site});
    }
    // `a % g` divides by zero only where `g <> 0` excludes the row, so another filter exposes it.
    auto const zero_divisors = table_of(guard_rows_with(100, {3, 64}, exposed_zero_divisor));
    require_raises(*conjunction_of(kind::op_and, d_plus_a_mod_g_is_later(), b_is_small()),
                   zero_divisors.view(),
                   {modulo_site});
    require_raises(*conjunction_of(kind::op_and,
                                   d_plus_a_mod_g_is_later(),
                                   conjunction_of(kind::op_and, a_is_not_negative(), b_is_small())),
                   zero_divisors.view(),
                   {modulo_site});
  }

  SECTION("two filters poisoned on one row")
  {
    // `a + b` and `CAST(a AS SMALLINT)` both overflow on rows 0, 40 and 99, where `g = 1`.
    auto const table = table_of(guard_rows_with(100, {0, 40, 99}, exposed_poison));
    for (bool const sum_first : {true, false}) {
      CAPTURE(sum_first);
      auto const two_poisoned_and = [&](std::unique_ptr<ast_node> third) {
        return sum_first ? conjunction_of(kind::op_and,
                                          sum_is_positive(),
                                          narrowed_a_is_not_negative(),
                                          std::move(third))
                         : conjunction_of(kind::op_and,
                                          std::move(third),
                                          narrowed_a_is_not_negative(),
                                          sum_is_positive());
      };
      // Neither poisoned filter excludes the row for the other; the third filter does for both.
      require_selects(*two_poisoned_and(b_is_small()), table.view());
      require_raises(
        *two_poisoned_and(a_is_not_negative()), table.view(), {sum_site, narrowing_site});
    }
  }
}

TEST_CASE_METHOD(filter_set_test,
                 "nvrtc_jit - a Filter Set drops and keeps Overflow Poison in any batch shape",
                 "[expression_evaluator][nvrtc_jit][sql_errors][filter_set]")
{
  using kind = sirius::ast::conjunction::kind;
  auto const count =
    GENERATE(std::size_t{1}, std::size_t{31}, std::size_t{32}, std::size_t{33}, std::size_t{1025});
  // Where the poisoned rows are: the first row, the last row, or either side of a bitmask word.
  enum class placement { first, last, edges };
  auto const where = GENERATE(placement::first, placement::last, placement::edges);
  auto const lead  = GENERATE(std::size_t{0}, std::size_t{5});
  // Whether one kernel computes the predicate, or the materialize path joins the filters.
  auto const fused = GENERATE(true, false);
  CAPTURE(count, static_cast<int>(where), lead, fused);

  auto const predicate = fused
                           ? conjunction_of(kind::op_and, sum_is_positive(), g_is_1())
                           : conjunction_of(kind::op_and, d_plus_a_mod_g_is_later(), b_is_small());
  auto const excluded  = fused ? guarded_poison : excluded_zero_divisor;
  auto const exposed   = fused ? exposed_poison : exposed_zero_divisor;

  auto const rows_with = [&](guard_row poisoned) {
    std::vector<guard_row> body;
    switch (where) {
      case placement::first: body = guard_rows_with(count, {0}, poisoned); break;
      case placement::last: body = guard_rows_with(count, {count - 1}, poisoned); break;
      case placement::edges:
        body = guard_rows_with(count, {31, 32, 63, 64, 1023, 1024}, poisoned);
        break;
    }
    // The rows before a sliced input raise if anything reads them.
    std::vector<guard_row> rows(lead, exposed);
    rows.insert(rows.end(), body.begin(), body.end());
    return rows;
  };
  auto const sliced = [&](cudf::table const& table) {
    return cudf::slice(
             table.view(),
             {static_cast<cudf::size_type>(lead), static_cast<cudf::size_type>(lead + count)},
             stream)
      .front();
  };

  require_selects(*predicate, sliced(table_of(rows_with(excluded))));
  if (where != placement::edges || count > 31) {
    require_raises(
      *predicate, sliced(table_of(rows_with(exposed))), {fused ? sum_site : modulo_site});
  }
}
