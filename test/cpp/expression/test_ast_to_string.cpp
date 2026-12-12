/*
 * Copyright 2025, Sirius Contributors.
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

// Tests for the display text of sirius::ast nodes and join conditions. The parity cases translate a
// DuckDB bound expression with from_duckdb and expect DuckDB's own Expression::ToString.

#include "ast_test_builders.hpp"
#include "catch.hpp"
#include "expression/aggregate_id.hpp"
#include "expression/ast/from_duckdb.hpp"
#include "expression/ast/node.hpp"
#include "expression/ast/order_modifier.hpp"
#include "expression/function_id.hpp"
#include "expression/join_condition.hpp"
#include "expression/value.hpp"
#include "helper/logical_type.hpp"
#include "sirius/exception.hpp"

// duckdb
#include <duckdb/common/enums/expression_type.hpp>
#include <duckdb/common/enums/order_type.hpp>
#include <duckdb/common/types.hpp>
#include <duckdb/common/types/date.hpp>
#include <duckdb/common/types/value.hpp>
#include <duckdb/function/aggregate_function.hpp>
#include <duckdb/function/scalar_function.hpp>
#include <duckdb/planner/bound_result_modifier.hpp>
#include <duckdb/planner/expression/bound_aggregate_expression.hpp>
#include <duckdb/planner/expression/bound_between_expression.hpp>
#include <duckdb/planner/expression/bound_case_expression.hpp>
#include <duckdb/planner/expression/bound_cast_expression.hpp>
#include <duckdb/planner/expression/bound_comparison_expression.hpp>
#include <duckdb/planner/expression/bound_conjunction_expression.hpp>
#include <duckdb/planner/expression/bound_constant_expression.hpp>
#include <duckdb/planner/expression/bound_function_expression.hpp>
#include <duckdb/planner/expression/bound_operator_expression.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>

// standard library
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using duckdb::AggregateType;
using duckdb::BoundAggregateExpression;
using duckdb::BoundCaseCheck;
using duckdb::BoundCaseExpression;
using duckdb::BoundCastExpression;
using duckdb::BoundComparisonExpression;
using duckdb::BoundConjunctionExpression;
using duckdb::BoundConstantExpression;
using duckdb::BoundFunctionExpression;
using duckdb::BoundOperatorExpression;
using duckdb::BoundReferenceExpression;
using duckdb::ExpressionType;
using duckdb::LogicalType;
using duckdb::LogicalTypeId;
using duckdb::ScalarFunction;
using duckdb::Value;

using sirius::logical_type;
using sirius::type_id;
using sirius::ast::aggregate;
using sirius::ast::between;
using sirius::ast::case_expr;
using sirius::ast::cast;
using sirius::ast::coalesce;
using sirius::ast::comparison;
using sirius::ast::conjunction;
using sirius::ast::constant;
using sirius::ast::function_call;
using sirius::ast::in_list;
using sirius::ast::node;
using sirius::ast::order_modifier;
using sirius::ast::unary_op;
using sirius::ast::test::make_bound_int_const;
using sirius::ast::test::make_bound_ref;
using sirius::ast::test::make_int_const;
using sirius::ast::test::make_ref;
using sirius::ast::test::make_str_const;

namespace {

std::unique_ptr<node> make_const(sirius::value payload, logical_type type)
{
  return std::make_unique<node>(constant{std::move(payload), std::move(type)});
}

std::unique_ptr<node> make_cmp(sirius::comparison_type op,
                               std::unique_ptr<node> left,
                               std::unique_ptr<node> right)
{
  comparison c;
  c.op    = op;
  c.left  = std::move(left);
  c.right = std::move(right);
  return std::make_unique<node>(std::move(c));
}

std::vector<std::unique_ptr<node>> refs(std::size_t count)
{
  std::vector<std::unique_ptr<node>> out;
  for (std::size_t i = 0; i < count; ++i) {
    out.push_back(make_ref(static_cast<uint32_t>(i)));
  }
  return out;
}

/// The printed name before the argument list, with DuckDB's identifier quotes removed.
std::string printed_name(std::string const& text)
{
  auto name = text.substr(0, text.find('('));
  if (name.size() >= 2 && name.front() == '"' && name.back() == '"') {
    name = name.substr(1, name.size() - 2);
  }
  return name;
}

duckdb::AggregateFunction make_dummy_aggregate(std::string const& name,
                                               duckdb::vector<LogicalType> const& args,
                                               LogicalType const& ret_type)
{
  return duckdb::AggregateFunction(duckdb::Identifier(name),
                                   args,
                                   ret_type,
                                   nullptr,
                                   nullptr,
                                   nullptr,
                                   nullptr,
                                   nullptr,
                                   duckdb::FunctionNullHandling::DEFAULT_NULL_HANDLING);
}

bool starts_with_letter(std::string const& name)
{
  char const c = name.front();
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

/// Translate a DuckDB bound expression and expect DuckDB's own text.
void check_matches_duckdb(duckdb::Expression const& expr)
{
  auto out = sirius::ast::from_duckdb(expr);
  REQUIRE(out);
  CHECK(out->to_string() == expr.ToString());
}

}  // namespace

// ============================================================================
// Leaves
// ============================================================================

TEST_CASE("ast to_string - reference renders as #index", "[ast][to_string]")
{
  CHECK(make_ref(0)->to_string() == "#0");
  CHECK(make_ref(17)->to_string() == "#17");
}

TEST_CASE("ast to_string - constants render as SQL literals", "[ast][to_string]")
{
  CHECK(make_int_const(42)->to_string() == "42");
  CHECK(make_int_const(-7)->to_string() == "-7");
  CHECK(make_str_const("abc")->to_string() == "'abc'");
  CHECK(make_str_const("it's")->to_string() == "'it''s'");
  CHECK(make_const(true, logical_type::make(type_id::BOOLEAN))->to_string() == "true");
  CHECK(make_const(int64_t{9000000000}, logical_type::make(type_id::BIGINT))->to_string() ==
        "9000000000");
}

TEST_CASE("ast to_string - typed constants", "[ast][to_string]")
{
  // DATE '1994-01-01' is day 8766 after the epoch.
  CHECK(make_const(sirius::date_value{8766}, logical_type::make(type_id::DATE))->to_string() ==
        "'1994-01-01'::DATE");
  CHECK(make_const(sirius::decimal64{5, 2}, logical_type::make_decimal(15, 2))->to_string() ==
        "0.05");
  CHECK(make_const(sirius::decimal32{-1250, 3}, logical_type::make_decimal(4, 3))->to_string() ==
        "-1.250");
}

TEST_CASE("ast to_string - NULL constants carry their type", "[ast][to_string]")
{
  CHECK(make_const(sirius::null_value{}, logical_type::make(type_id::INTEGER))->to_string() ==
        "NULL::INTEGER");
  CHECK(make_const(sirius::null_value{}, logical_type::make(type_id::VARCHAR))->to_string() ==
        "NULL::VARCHAR");
}

TEST_CASE("ast to_string - NULL constants of types DuckDB cannot spell render as NULL",
          "[ast][to_string]")
{
  CHECK(make_const(sirius::null_value{}, logical_type::make(type_id::LIST))->to_string() == "NULL");
  CHECK(make_const(sirius::null_value{}, logical_type::make(type_id::STRUCT))->to_string() ==
        "NULL");
  CHECK(make_const(sirius::null_value{}, logical_type::make(type_id::SQLNULL))->to_string() ==
        "NULL");
  CHECK(make_const(sirius::null_value{},
                   logical_type::make_array(logical_type::make(type_id::INTEGER), 3))
          ->to_string() == "NULL::INTEGER[3]");
  CHECK(make_const(sirius::null_value{},
                   logical_type::make_array(logical_type::make(type_id::INTEGER), 0))
          ->to_string() == "NULL::INTEGER[ANY]");
  auto const struct_array = logical_type::make_array(logical_type::make(type_id::STRUCT), 2);
  CHECK(make_const(sirius::null_value{}, struct_array)->to_string() == "NULL");
  CHECK(make_const(sirius::null_value{}, logical_type::make_array(struct_array, 4))->to_string() ==
        "NULL");
}

TEST_CASE("ast to_string - a constant whose payload does not match its type renders as ?",
          "[ast][to_string]")
{
  CHECK(make_const(int32_t{1}, logical_type::make(type_id::VARCHAR))->to_string() == "?");
}

// ============================================================================
// Composite alternatives
// ============================================================================

TEST_CASE("ast to_string - comparisons", "[ast][to_string]")
{
  using sirius::comparison_type;
  CHECK(make_cmp(comparison_type::equal, make_ref(0), make_int_const(1))->to_string() ==
        "(#0 = 1)");
  CHECK(make_cmp(comparison_type::not_equal, make_ref(1), make_str_const("x"))->to_string() ==
        "(#1 != 'x')");
  CHECK(make_cmp(comparison_type::le, make_ref(0), make_ref(1))->to_string() == "(#0 <= #1)");
  CHECK(make_cmp(comparison_type::distinct_from, make_ref(0), make_ref(1))->to_string() ==
        "(#0 IS DISTINCT FROM #1)");
  CHECK(make_cmp(comparison_type::not_distinct_from, make_ref(0), make_ref(1))->to_string() ==
        "(#0 IS NOT DISTINCT FROM #1)");
}

TEST_CASE("ast to_string - nested conjunctions", "[ast][to_string]")
{
  using sirius::comparison_type;
  conjunction inner;
  inner.op = conjunction::kind::op_or;
  inner.children.push_back(make_cmp(comparison_type::equal, make_ref(0), make_int_const(1)));
  inner.children.push_back(make_cmp(comparison_type::equal, make_ref(1), make_int_const(2)));

  conjunction outer;
  outer.op = conjunction::kind::op_and;
  outer.children.push_back(std::make_unique<node>(std::move(inner)));
  outer.children.push_back(make_cmp(comparison_type::gt, make_ref(2), make_int_const(3)));

  CHECK(node{std::move(outer)}.to_string() == "(((#0 = 1) OR (#1 = 2)) AND (#2 > 3))");
}

TEST_CASE("ast to_string - conjunctions with fewer than two children", "[ast][to_string]")
{
  conjunction empty;
  empty.op = conjunction::kind::op_and;
  CHECK(node{std::move(empty)}.to_string() == "()");

  conjunction single;
  single.op = conjunction::kind::op_or;
  single.children.push_back(make_ref(0));
  CHECK(node{std::move(single)}.to_string() == "(#0)");
}

TEST_CASE("ast to_string - a conjunction with an invalid kind separates children with ?",
          "[ast][to_string]")
{
  conjunction unset;
  unset.children = refs(2);
  CHECK(node{std::move(unset)}.to_string() == "(#0 ? #1)");
}

TEST_CASE("ast to_string - between", "[ast][to_string]")
{
  between closed;
  closed.input = make_ref(0);
  closed.lower = make_int_const(1);
  closed.upper = make_int_const(9);
  CHECK(node{std::move(closed)}.to_string() == "(#0 BETWEEN 1 AND 9)");

  between half_open;
  half_open.input           = make_ref(0);
  half_open.lower           = make_int_const(1);
  half_open.upper           = make_int_const(9);
  half_open.upper_inclusive = false;
  CHECK(node{std::move(half_open)}.to_string() == "((#0 >= 1) AND (#0 < 9))");
}

TEST_CASE("ast to_string - case", "[ast][to_string]")
{
  std::vector<case_expr::when_then> cases;
  cases.push_back(case_expr::when_then{
    make_cmp(sirius::comparison_type::lt, make_ref(0), make_int_const(0)), make_str_const("neg")});
  cases.push_back(case_expr::when_then{
    make_cmp(sirius::comparison_type::gt, make_ref(0), make_int_const(0)), make_str_const("pos")});
  case_expr ce{std::move(cases), make_str_const("zero"), logical_type::make(type_id::VARCHAR)};
  CHECK(node{std::move(ce)}.to_string() ==
        "CASE  WHEN ((#0 < 0)) THEN ('neg') WHEN ((#0 > 0)) THEN ('pos') ELSE 'zero' END");

  std::vector<case_expr::when_then> no_else_cases;
  no_else_cases.push_back(case_expr::when_then{make_ref(1), make_int_const(1)});
  case_expr no_else{std::move(no_else_cases), nullptr, logical_type::make(type_id::INTEGER)};
  CHECK(node{std::move(no_else)}.to_string() == "CASE  WHEN (#1) THEN (1) ELSE NULL END");
}

TEST_CASE("ast to_string - cast", "[ast][to_string]")
{
  cast c;
  c.child       = make_ref(2);
  c.target_type = logical_type::make(type_id::DOUBLE);
  CHECK(node{std::move(c)}.to_string() == "CAST(#2 AS DOUBLE)");

  cast t;
  t.child       = make_ref(0);
  t.target_type = logical_type::make_decimal(15, 2);
  t.try_cast    = true;
  CHECK(node{std::move(t)}.to_string() == "TRY_CAST(#0 AS DECIMAL(15,2))");

  cast any_size;
  any_size.child       = make_ref(1);
  any_size.target_type = logical_type::make_array(logical_type::make(type_id::INTEGER), 0);
  CHECK(node{std::move(any_size)}.to_string() == "CAST(#1 AS INTEGER[ANY])");
}

TEST_CASE("ast to_string - casts containing STRUCT use Sirius type spelling", "[ast][to_string]")
{
  auto const struct_type  = logical_type::make(type_id::STRUCT);
  auto const struct_array = logical_type::make_array(struct_type, 2);
  for (auto const& [target, spelling] :
       {std::pair{struct_type, "STRUCT"},
        std::pair{struct_array, "STRUCT[2]"},
        std::pair{logical_type::make_array(struct_type, 0), "STRUCT[ANY]"},
        std::pair{logical_type::make_array(struct_array, 4), "STRUCT[2][4]"}}) {
    for (bool const try_cast : {false, true}) {
      cast c;
      c.child                  = make_ref(0);
      c.target_type            = target;
      c.try_cast               = try_cast;
      std::string const prefix = try_cast ? "TRY_CAST(#0 AS " : "CAST(#0 AS ";
      CHECK(node{std::move(c)}.to_string() == prefix + spelling + ")");
    }
  }
}

TEST_CASE("ast to_string - unary operators", "[ast][to_string]")
{
  CHECK(node{unary_op{unary_op::kind::op_not, make_ref(0)}}.to_string() == "(NOT #0)");
  CHECK(node{unary_op{unary_op::kind::op_is_null, make_ref(1)}}.to_string() == "(#1 IS NULL)");
  CHECK(node{unary_op{unary_op::kind::op_is_not_null, make_ref(1)}}.to_string() ==
        "(#1 IS NOT NULL)");
  CHECK(node{unary_op{unary_op::kind::op_try, make_ref(1)}}.to_string() == "TRY(#1)");
  CHECK(node{unary_op{}}.to_string() == "?");
}

TEST_CASE("ast to_string - coalesce and IN lists", "[ast][to_string]")
{
  std::vector<std::unique_ptr<node>> coalesce_children;
  coalesce_children.push_back(make_ref(0));
  coalesce_children.push_back(make_int_const(0));
  CHECK(node{coalesce{std::move(coalesce_children), logical_type::make(type_id::INTEGER)}}
          .to_string() == "COALESCE(#0, 0)");

  in_list in;
  in.probe = make_ref(0);
  in.values.push_back(make_int_const(1));
  in.values.push_back(make_int_const(2));
  CHECK(node{std::move(in)}.to_string() == "(#0 IN (1, 2))");

  in_list not_in;
  not_in.probe = make_ref(3);
  not_in.values.push_back(make_str_const("a"));
  not_in.negated = true;
  CHECK(node{std::move(not_in)}.to_string() == "(#3 NOT IN ('a'))");
}

TEST_CASE("ast to_string - function calls", "[ast][to_string]")
{
  auto const int_type = logical_type::make(type_id::INTEGER);

  std::vector<std::unique_ptr<node>> add_args;
  add_args.push_back(make_ref(0));
  add_args.push_back(make_int_const(3));
  CHECK(node{function_call{sirius::function_id::add, std::move(add_args), int_type}}.to_string() ==
        "(#0 + 3)");

  std::vector<std::unique_ptr<node>> negate_args;
  negate_args.push_back(make_ref(1));
  CHECK(node{function_call{sirius::function_id::negate, std::move(negate_args), int_type}}
          .to_string() == "-(#1)");

  std::vector<std::unique_ptr<node>> like_args;
  like_args.push_back(make_ref(0));
  like_args.push_back(make_str_const("%BRASS"));
  CHECK(
    node{function_call{
           sirius::function_id::like, std::move(like_args), logical_type::make(type_id::BOOLEAN)}}
      .to_string() == "(#0 ~~ '%BRASS')");

  // DuckDB quotes function names that are keywords.
  std::vector<std::unique_ptr<node>> substring_args;
  substring_args.push_back(make_ref(0));
  substring_args.push_back(make_int_const(1));
  substring_args.push_back(make_int_const(2));
  CHECK(node{function_call{sirius::function_id::substring,
                           std::move(substring_args),
                           logical_type::make(type_id::VARCHAR)}}
          .to_string() == "\"substring\"(#0, 1, 2)");

  std::vector<std::unique_ptr<node>> trunc_args;
  trunc_args.push_back(make_str_const("month"));
  trunc_args.push_back(make_ref(4));
  CHECK(node{function_call{sirius::function_id::date_trunc,
                           std::move(trunc_args),
                           logical_type::make(type_id::DATE)}}
          .to_string() == "date_trunc('month', #4)");
}

TEST_CASE("ast to_string - list_transform renders its lambda", "[ast][to_string]")
{
  cast element;
  element.child       = make_ref(0);
  element.target_type = logical_type::make(type_id::BIGINT);
  std::vector<std::unique_ptr<node>> args;
  args.push_back(make_ref(3));
  args.push_back(std::make_unique<node>(std::move(element)));
  CHECK(
    node{function_call{
           sirius::function_id::list_transform, std::move(args), logical_type::make(type_id::LIST)}}
      .to_string() == "list_transform(#3, lambda #0: CAST(#0 AS BIGINT))");
}

TEST_CASE("ast to_string - an aggregate id outside the enum renders as ?", "[ast][to_string]")
{
  auto const out_of_range = static_cast<sirius::aggregate_id>(1000);
  CHECK(
    node{aggregate{out_of_range, refs(1), logical_type::make(type_id::BIGINT), false, {}, false}}
      .to_string() == "?(#0)");
}

TEST_CASE("ast to_string - aggregates", "[ast][to_string]")
{
  auto const bigint = logical_type::make(type_id::BIGINT);

  CHECK(node{aggregate{sirius::aggregate_id::sum, refs(1), bigint, false, {}, false}}.to_string() ==
        "sum(#0)");
  CHECK(
    node{aggregate{sirius::aggregate_id::count_star, {}, bigint, false, {}, false}}.to_string() ==
    "count_star()");
  CHECK(
    node{aggregate{sirius::aggregate_id::count, refs(1), bigint, true, {}, false}}.to_string() ==
    "count(DISTINCT #0)");

  std::vector<order_modifier> order{
    {sirius::ast::sort_direction::descending, sirius::ast::null_placement::first},
    {sirius::ast::sort_direction::ascending, sirius::ast::null_placement::last}};
  CHECK(node{aggregate{sirius::aggregate_id::list, refs(3), bigint, false, std::move(order), false}}
          .to_string() == "list(#0 ORDER BY #1 DESC NULLS FIRST, #2 ASC NULLS LAST)");

  CHECK(
    node{aggregate{sirius::aggregate_id::first, refs(2), bigint, false, {}, true}}.to_string() ==
    "\"first\"(#0) FILTER (WHERE #1)");
  std::vector<order_modifier> first_order{
    {sirius::ast::sort_direction::ascending, sirius::ast::null_placement::last}};
  CHECK(node{aggregate{
               sirius::aggregate_id::first, refs(3), bigint, false, std::move(first_order), true}}
          .to_string() == "\"first\"(#0 ORDER BY #1 ASC NULLS LAST) FILTER (WHERE #2)");
}

TEST_CASE("ast to_string - deep nesting", "[ast][to_string]")
{
  // CAST((#0 * (1 - #1)) AS DOUBLE) > 0.05 AND #2 IS NOT NULL
  auto const dec = logical_type::make_decimal(15, 2);
  std::vector<std::unique_ptr<node>> sub_args;
  sub_args.push_back(make_int_const(1));
  sub_args.push_back(make_ref(1));
  std::vector<std::unique_ptr<node>> mul_args;
  mul_args.push_back(make_ref(0));
  mul_args.push_back(
    std::make_unique<node>(function_call{sirius::function_id::sub, std::move(sub_args), dec}));
  cast as_double;
  as_double.child =
    std::make_unique<node>(function_call{sirius::function_id::mul, std::move(mul_args), dec});
  as_double.target_type = logical_type::make(type_id::DOUBLE);

  conjunction conj;
  conj.op = conjunction::kind::op_and;
  conj.children.push_back(make_cmp(sirius::comparison_type::gt,
                                   std::make_unique<node>(std::move(as_double)),
                                   make_const(0.05, logical_type::make(type_id::DOUBLE))));
  conj.children.push_back(
    std::make_unique<node>(unary_op{unary_op::kind::op_is_not_null, make_ref(2)}));

  CHECK(node{std::move(conj)}.to_string() ==
        "((CAST((#0 * (1 - #1)) AS DOUBLE) > 0.05) AND (#2 IS NOT NULL))");
}

TEST_CASE("ast to_string - null children render as ?", "[ast][to_string]")
{
  comparison cmp;
  cmp.op   = sirius::comparison_type::equal;
  cmp.left = make_ref(0);
  CHECK(node{std::move(cmp)}.to_string() == "(#0 = ?)");

  cast c;
  c.target_type = logical_type::make(type_id::INTEGER);
  CHECK(node{std::move(c)}.to_string() == "CAST(? AS INTEGER)");
}

// ============================================================================
// Join conditions
// ============================================================================

TEST_CASE("join_condition to_string renders <left> <op> <right>", "[ast][to_string]")
{
  sirius::join_condition eq{make_ref(0), make_ref(1), sirius::comparison_type::equal};
  CHECK(eq.to_string() == "#0 = #1");

  sirius::join_condition lt{make_ref(2), make_ref(3), sirius::comparison_type::lt};
  CHECK(lt.to_string() == "#2 < #3");

  sirius::join_condition distinct{
    make_ref(0), make_ref(0), sirius::comparison_type::not_distinct_from};
  CHECK(distinct.to_string() == "#0 IS NOT DISTINCT FROM #0");

  sirius::join_condition partial{make_ref(4), nullptr, sirius::comparison_type::ge};
  CHECK(partial.to_string() == "#4 >= ?");
}

// ============================================================================
// Name round trips
// ============================================================================

TEST_CASE("ast to_string - function names round-trip through from_duckdb_function_name",
          "[ast][to_string]")
{
  // Appending an enumerator brings this id into range and fails the check below; extend the
  // count to cover it.
  constexpr uint16_t count = 39;
  CHECK_THROWS_AS(sirius::to_duckdb_function_name(static_cast<sirius::function_id>(count)),
                  sirius::internal_exception);
  for (uint16_t raw = 0; raw < count; ++raw) {
    auto const id = static_cast<sirius::function_id>(raw);
    std::optional<std::size_t> arity;
    for (std::size_t n = 0; n <= 3 && !arity; ++n) {
      if (sirius::accepts_argument_count(id, n)) { arity = n; }
    }
    REQUIRE(arity);
    auto const text =
      node{function_call{id, refs(*arity), logical_type::make(type_id::INTEGER)}}.to_string();
    auto const name = std::string{sirius::to_duckdb_function_name(id)};
    INFO("function " << name << " renders as " << text);
    if (!starts_with_letter(name)) {
      if (*arity == 1) {
        CHECK(text == name + "(#0)");
      } else if (*arity == 2) {
        CHECK(text == "(#0 " + name + " #1)");
      } else {
        FAIL("operator " << name << " takes " << *arity << " arguments");
      }
    } else {
      CHECK(sirius::from_duckdb_function_name(printed_name(text), *arity) == id);
    }
  }
}

TEST_CASE("ast to_string - aggregate names round-trip through from_duckdb_aggregate_name",
          "[ast][to_string]")
{
  // Appending an enumerator brings this id into range and fails the check below; extend the
  // count to cover it.
  constexpr uint16_t count = 10;
  CHECK_THROWS_AS(sirius::to_duckdb_aggregate_name(static_cast<sirius::aggregate_id>(count)),
                  sirius::internal_exception);
  for (uint16_t raw = 0; raw < count; ++raw) {
    auto const id          = static_cast<sirius::aggregate_id>(raw);
    std::size_t const args = id == sirius::aggregate_id::count_star ? 0 : 1;
    auto const text =
      node{aggregate{id, refs(args), logical_type::make(type_id::BIGINT), false, {}, false}}
        .to_string();
    INFO("aggregate renders as " << text);
    CHECK(sirius::from_duckdb_aggregate_name(printed_name(text)) == id);
  }
}

// ============================================================================
// Parity with DuckDB's Expression::ToString
// ============================================================================

TEST_CASE("ast to_string - matches DuckDB for comparisons and conjunctions", "[ast][to_string]")
{
  check_matches_duckdb(*BoundComparisonExpression::Create(
    ExpressionType::COMPARE_EQUAL, make_bound_ref(0), make_bound_int_const(3)));
  check_matches_duckdb(*BoundComparisonExpression::Create(
    ExpressionType::COMPARE_GREATERTHANOREQUALTO, make_bound_ref(1), make_bound_ref(2)));

  auto or_expr = duckdb::make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR);
  or_expr->GetChildrenMutable().push_back(BoundComparisonExpression::Create(
    ExpressionType::COMPARE_LESSTHAN, make_bound_ref(0), make_bound_int_const(5)));
  or_expr->GetChildrenMutable().push_back(make_bound_ref(1, LogicalTypeId::BOOLEAN));
  auto and_expr = duckdb::make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND);
  and_expr->GetChildrenMutable().push_back(std::move(or_expr));
  and_expr->GetChildrenMutable().push_back(make_bound_ref(2, LogicalTypeId::BOOLEAN));
  check_matches_duckdb(*and_expr);

  check_matches_duckdb(*BoundComparisonExpression::Create(
    ExpressionType::COMPARE_DISTINCT_FROM, make_bound_ref(0), make_bound_ref(1)));
  check_matches_duckdb(*BoundComparisonExpression::Create(
    ExpressionType::COMPARE_NOT_DISTINCT_FROM, make_bound_ref(0), make_bound_int_const(1)));
}

TEST_CASE("ast to_string - matches DuckDB for BETWEEN", "[ast][to_string]")
{
  check_matches_duckdb(*duckdb::BoundBetweenExpression::Create(
    make_bound_ref(0), make_bound_int_const(1), make_bound_int_const(10), true, true));
  check_matches_duckdb(*duckdb::BoundBetweenExpression::Create(
    make_bound_ref(0), make_bound_int_const(1), make_bound_int_const(10), false, true));
  check_matches_duckdb(*duckdb::BoundBetweenExpression::Create(
    make_bound_ref(0), make_bound_int_const(1), make_bound_int_const(10), true, false));
  check_matches_duckdb(*duckdb::BoundBetweenExpression::Create(
    make_bound_ref(0), make_bound_int_const(1), make_bound_int_const(10), false, false));
}

TEST_CASE("ast to_string - matches DuckDB for CASE and CAST", "[ast][to_string]")
{
  BoundCaseCheck check;
  check.when_expr = BoundComparisonExpression::Create(
    ExpressionType::COMPARE_EQUAL, make_bound_ref(0), make_bound_int_const(1));
  check.then_expr = make_bound_int_const(10);
  auto case_node  = duckdb::make_uniq<BoundCaseExpression>(LogicalType{LogicalTypeId::INTEGER});
  case_node->ElseMutable() = make_bound_int_const(0);
  case_node->CaseChecksMutable().push_back(std::move(check));
  check_matches_duckdb(*case_node);

  check_matches_duckdb(
    *BoundCastExpression::AddDefaultCastToType(make_bound_ref(0), LogicalType::BIGINT));
  check_matches_duckdb(*BoundCastExpression::AddDefaultCastToType(
    make_bound_ref(0), LogicalType::BIGINT, /*try_cast=*/true));
}

TEST_CASE("ast to_string - matches DuckDB for nested CASE without ELSE", "[ast][to_string]")
{
  // The binder fills a missing ELSE with a typed NULL constant.
  BoundCaseCheck inner_check;
  inner_check.when_expr = make_bound_ref(1, LogicalTypeId::BOOLEAN);
  inner_check.then_expr = make_bound_int_const(2);
  auto inner = duckdb::make_uniq<BoundCaseExpression>(LogicalType{LogicalTypeId::INTEGER});
  inner->ElseMutable() = duckdb::make_uniq<BoundConstantExpression>(Value(LogicalType::INTEGER));
  inner->CaseChecksMutable().push_back(std::move(inner_check));

  BoundCaseCheck outer_check;
  outer_check.when_expr = make_bound_ref(0, LogicalTypeId::BOOLEAN);
  outer_check.then_expr = std::move(inner);
  auto outer = duckdb::make_uniq<BoundCaseExpression>(LogicalType{LogicalTypeId::INTEGER});
  outer->ElseMutable() = duckdb::make_uniq<BoundConstantExpression>(Value(LogicalType::INTEGER));
  outer->CaseChecksMutable().push_back(std::move(outer_check));
  check_matches_duckdb(*outer);
}

TEST_CASE("ast to_string - matches DuckDB for operators", "[ast][to_string]")
{
  auto not_expr = duckdb::make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_NOT,
                                                             LogicalType{LogicalTypeId::BOOLEAN});
  not_expr->GetChildrenMutable().push_back(make_bound_ref(0, LogicalTypeId::BOOLEAN));
  check_matches_duckdb(*not_expr);

  auto is_null = duckdb::make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_IS_NULL,
                                                            LogicalType{LogicalTypeId::BOOLEAN});
  is_null->GetChildrenMutable().push_back(make_bound_ref(0));
  check_matches_duckdb(*is_null);

  auto is_not_null = duckdb::make_uniq<BoundOperatorExpression>(
    ExpressionType::OPERATOR_IS_NOT_NULL, LogicalType{LogicalTypeId::BOOLEAN});
  is_not_null->GetChildrenMutable().push_back(make_bound_ref(0));
  check_matches_duckdb(*is_not_null);

  auto coalesce_expr = duckdb::make_uniq<BoundOperatorExpression>(
    ExpressionType::OPERATOR_COALESCE, LogicalType{LogicalTypeId::INTEGER});
  coalesce_expr->GetChildrenMutable().push_back(make_bound_ref(0));
  coalesce_expr->GetChildrenMutable().push_back(make_bound_int_const(0));
  check_matches_duckdb(*coalesce_expr);

  for (auto const type : {ExpressionType::COMPARE_IN, ExpressionType::COMPARE_NOT_IN}) {
    auto in_expr =
      duckdb::make_uniq<BoundOperatorExpression>(type, LogicalType{LogicalTypeId::BOOLEAN});
    in_expr->GetChildrenMutable().push_back(make_bound_ref(0));
    in_expr->GetChildrenMutable().push_back(make_bound_int_const(2));
    in_expr->GetChildrenMutable().push_back(make_bound_int_const(5));
    check_matches_duckdb(*in_expr);
  }
}

TEST_CASE("ast to_string - matches DuckDB for constants", "[ast][to_string]")
{
  check_matches_duckdb(BoundConstantExpression(Value("O'Brien")));
  check_matches_duckdb(BoundConstantExpression(Value::DATE(duckdb::date_t{8766})));
  check_matches_duckdb(BoundConstantExpression(Value::DECIMAL(int64_t{1234}, 15, 2)));
  check_matches_duckdb(BoundConstantExpression(Value(LogicalType::INTEGER)));
  check_matches_duckdb(BoundConstantExpression(Value(LogicalType::DECIMAL(15, 2))));
}

TEST_CASE("ast to_string - matches DuckDB for operator functions", "[ast][to_string]")
{
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> children;
  children.push_back(make_bound_ref(0));
  children.push_back(make_bound_int_const(3));
  auto add_expr = duckdb::make_uniq<BoundFunctionExpression>(
    duckdb::BoundScalarFunction(ScalarFunction(
      "+", {LogicalType::INTEGER, LogicalType::INTEGER}, LogicalType::INTEGER, nullptr)),
    std::move(children),
    nullptr,
    /*is_operator=*/true);
  check_matches_duckdb(*add_expr);

  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> not_like_children;
  not_like_children.push_back(make_bound_ref(0, LogicalTypeId::VARCHAR));
  not_like_children.push_back(duckdb::make_uniq<BoundConstantExpression>(Value("%BRASS")));
  auto not_like = duckdb::make_uniq<BoundFunctionExpression>(
    duckdb::BoundScalarFunction(ScalarFunction(
      "!~~", {LogicalType::VARCHAR, LogicalType::VARCHAR}, LogicalType::BOOLEAN, nullptr)),
    std::move(not_like_children),
    nullptr,
    /*is_operator=*/true);
  check_matches_duckdb(*not_like);
}

TEST_CASE("ast to_string - an operator function in call form prints infix", "[ast][to_string]")
{
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> children;
  children.push_back(make_bound_ref(0));
  children.push_back(make_bound_int_const(3));
  auto add_call = duckdb::make_uniq<BoundFunctionExpression>(
    duckdb::BoundScalarFunction(ScalarFunction(
      "add", {LogicalType::INTEGER, LogicalType::INTEGER}, LogicalType::INTEGER, nullptr)),
    std::move(children),
    nullptr,
    /*is_operator=*/false);
  auto out = sirius::ast::from_duckdb(*add_call);
  REQUIRE(out);
  CHECK(out->to_string() == "(#0 + 3)");
}

TEST_CASE("ast to_string - matches DuckDB for a keyword-named function", "[ast][to_string]")
{
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> children;
  children.push_back(make_bound_ref(0, LogicalTypeId::DATE));
  auto year = duckdb::make_uniq<BoundFunctionExpression>(
    duckdb::BoundScalarFunction(
      ScalarFunction("year", {LogicalType::DATE}, LogicalType::BIGINT, nullptr)),
    std::move(children),
    nullptr,
    /*is_operator=*/false);
  check_matches_duckdb(*year);
}

TEST_CASE("ast to_string - matches DuckDB for aggregates", "[ast][to_string]")
{
  for (auto const aggr_type : {AggregateType::NON_DISTINCT, AggregateType::DISTINCT}) {
    duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> children;
    children.push_back(make_bound_ref(1));
    auto expr = duckdb::make_uniq<BoundAggregateExpression>(
      duckdb::BoundAggregateFunction(
        make_dummy_aggregate("sum", {LogicalType::INTEGER}, LogicalType::BIGINT)),
      std::move(children),
      nullptr,
      nullptr,
      aggr_type);
    check_matches_duckdb(*expr);
  }

  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> first_children;
  first_children.push_back(duckdb::make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0));
  auto first = duckdb::make_uniq<BoundAggregateExpression>(
    duckdb::BoundAggregateFunction(
      make_dummy_aggregate("first", {LogicalType::INTEGER}, LogicalType::INTEGER)),
    std::move(first_children),
    nullptr,
    nullptr,
    AggregateType::NON_DISTINCT);
  auto order_bys = duckdb::make_uniq<duckdb::BoundOrderModifier>();
  order_bys->orders.emplace_back(
    duckdb::OrderType::DESCENDING,
    duckdb::OrderByNullType::NULLS_FIRST,
    duckdb::make_uniq<BoundReferenceExpression>(LogicalType::DOUBLE, 2));
  first->GetOrderBysMutable() = std::move(order_bys);
  check_matches_duckdb(*first);

  auto count_star = duckdb::make_uniq<BoundAggregateExpression>(
    duckdb::BoundAggregateFunction(make_dummy_aggregate("count_star", {}, LogicalType::BIGINT)),
    duckdb::vector<duckdb::unique_ptr<duckdb::Expression>>{},
    nullptr,
    nullptr,
    AggregateType::NON_DISTINCT);
  check_matches_duckdb(*count_star);
}
