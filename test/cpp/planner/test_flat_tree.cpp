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

#include "planner/sirius_plan_flat_tree.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/expression/bound_cast_expression.hpp>
#include <duckdb/planner/expression/bound_comparison_expression.hpp>
#include <duckdb/planner/expression/bound_conjunction_expression.hpp>
#include <duckdb/planner/expression/bound_constant_expression.hpp>
#include <duckdb/planner/expression/bound_lambda_expression.hpp>
#include <duckdb/planner/expression/bound_operator_expression.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/filter/expression_filter.hpp>
#include <duckdb/planner/filter/table_filter_functions.hpp>
#include <duckdb/planner/operator/logical_projection.hpp>
#include <duckdb/planner/planner.hpp>

#include <functional>
#include <string>
#include <utility>
#include <vector>

using namespace duckdb;
namespace flat = sirius::planner::flat;

namespace {

unique_ptr<Expression> int_col(std::size_t leaf, idx_t col)
{
  return flat::column(LogicalType::INTEGER, flat::canonical(leaf, col));
}

unique_ptr<Expression> bool_col(std::size_t leaf, idx_t col)
{
  return flat::column(LogicalType::BOOLEAN, flat::canonical(leaf, col));
}

unique_ptr<Expression> eq_const(unique_ptr<Expression> lhs, int32_t value)
{
  return BoundComparisonExpression::Create(
    ExpressionType::COMPARE_EQUAL,
    std::move(lhs),
    make_uniq<BoundConstantExpression>(Value::INTEGER(value)));
}

unique_ptr<Expression> throwing_cast(unique_ptr<Expression> child)
{
  return BoundCastExpression::AddDefaultCastToType(std::move(child), LogicalType::TINYINT);
}

unique_ptr<Expression> throwing_cmp(unique_ptr<Expression> col, int8_t value)
{
  return BoundComparisonExpression::Create(
    ExpressionType::COMPARE_GREATERTHAN,
    throwing_cast(std::move(col)),
    make_uniq<BoundConstantExpression>(Value::TINYINT(value)));
}

unique_ptr<Expression> combine(ExpressionType type,
                               unique_ptr<Expression> a,
                               unique_ptr<Expression> b)
{
  return make_uniq<BoundConjunctionExpression>(type, std::move(a), std::move(b));
}

unique_ptr<Expression> ordered_conj(ExpressionType type,
                                    unique_ptr<Expression> a,
                                    unique_ptr<Expression> b,
                                    bool swapped)
{
  return swapped ? combine(type, std::move(b), std::move(a))
                 : combine(type, std::move(a), std::move(b));
}

unique_ptr<Expression> throwing_conj(ExpressionType type,
                                     unique_ptr<Expression> a_col,
                                     unique_ptr<Expression> b_col,
                                     bool swapped)
{
  return ordered_conj(
    type, eq_const(std::move(a_col), 1), throwing_cmp(std::move(b_col), 0), swapped);
}

unique_ptr<Expression> throwing_conj(ExpressionType type, bool swapped)
{
  return throwing_conj(type, int_col(0, 0), int_col(0, 1), swapped);
}

unique_ptr<Expression> safe_conj(ExpressionType type,
                                 unique_ptr<Expression> a_col,
                                 unique_ptr<Expression> b_col,
                                 bool swapped)
{
  return ordered_conj(type, eq_const(std::move(a_col), 1), eq_const(std::move(b_col), 2), swapped);
}

unique_ptr<Expression> safe_conj(ExpressionType type, bool swapped)
{
  return safe_conj(type, int_col(0, 0), int_col(0, 1), swapped);
}

unique_ptr<Expression> negate(unique_ptr<Expression> child)
{
  auto expr =
    make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_NOT, LogicalType::BOOLEAN);
  expr->GetChildrenMutable().push_back(std::move(child));
  return expr;
}

/// Bind a single SELECT expression over `t(x INTEGER, y INTEGER)`.
unique_ptr<Expression> bind_expr(Connection& con, std::string const& expr_sql)
{
  unique_ptr<Expression> bound;
  con.context->RunFunctionInTransaction([&] {
    Parser parser(*con.context);
    parser.ParseQuery("SELECT " + expr_sql + " FROM t");
    REQUIRE(parser.statements.size() == 1);
    Planner planner(*con.context);
    planner.CreatePlan(std::move(parser.statements[0]));
    REQUIRE(planner.plan);
    REQUIRE(planner.plan->type == LogicalOperatorType::LOGICAL_PROJECTION);
    auto& proj = planner.plan->Cast<LogicalProjection>();
    REQUIRE(proj.expressions.size() == 1);
    bound = proj.expressions[0]->Copy();
  });
  return bound;
}

}  // namespace

TEST_CASE("flat equality requires same operand order when a condition can throw",
          "[flat_tree][planner]")
{
  auto const conj_type = GENERATE(ExpressionType::CONJUNCTION_OR, ExpressionType::CONJUNCTION_AND);
  CAPTURE(conj_type);

  SECTION("top-level conjunction")
  {
    auto const ab = throwing_conj(conj_type, false);
    auto const ba = throwing_conj(conj_type, true);
    REQUIRE(ab->CanThrow());
    REQUIRE(ab->Equals(*ba));

    CHECK_FALSE(flat::same_expression(*ab, *ba));
    CHECK_FALSE(flat::same_predicate(*ab, *ba));
    CHECK(flat::same_expression(*ab, *throwing_conj(conj_type, false)));
    CHECK(flat::same_predicate(*ab, *throwing_conj(conj_type, false)));
  }

  SECTION("nested under NOT and another conjunction")
  {
    auto const nested_ab = negate(throwing_conj(conj_type, false));
    auto const nested_ba = negate(throwing_conj(conj_type, true));
    REQUIRE(nested_ab->Equals(*nested_ba));
    CHECK_FALSE(flat::same_expression(*nested_ab, *nested_ba));
    CHECK_FALSE(flat::same_predicate(*nested_ab, *nested_ba));
    CHECK(flat::same_expression(*nested_ab, *negate(throwing_conj(conj_type, false))));

    auto const outer_type = conj_type == ExpressionType::CONJUNCTION_OR
                              ? ExpressionType::CONJUNCTION_AND
                              : ExpressionType::CONJUNCTION_OR;
    auto const wrap       = [&](bool swapped) {
      return combine(outer_type, eq_const(int_col(0, 2), 7), throwing_conj(conj_type, swapped));
    };
    auto const wrapped_ab = wrap(false);
    auto const wrapped_ba = wrap(true);
    REQUIRE(wrapped_ab->Equals(*wrapped_ba));
    CHECK_FALSE(flat::same_expression(*wrapped_ab, *wrapped_ba));
    CHECK_FALSE(flat::same_predicate(*wrapped_ab, *wrapped_ba));
    CHECK(flat::same_expression(*wrapped_ab, *wrap(false)));
  }

  SECTION("whole condition judged throwing: safe inner conjunction under throwing outer")
  {
    auto const make_safe_inner = [&](bool swapped) {
      return combine(ExpressionType::CONJUNCTION_AND,
                     throwing_cmp(int_col(0, 2), 0),
                     safe_conj(conj_type, swapped));
    };
    auto const ab = make_safe_inner(false);
    auto const ba = make_safe_inner(true);
    REQUIRE(ab->CanThrow());
    REQUIRE(ab->Equals(*ba));
    CHECK_FALSE(flat::same_expression(*ab, *ba));
    CHECK_FALSE(flat::same_predicate(*ab, *ba));
    CHECK(flat::same_expression(*ab, *make_safe_inner(false)));
  }

  SECTION("inside a BoundLambdaExpression body and captures")
  {
    auto const lambda_with_body = [&](bool swapped) {
      return make_uniq<BoundLambdaExpression>(
        ExpressionType::LAMBDA, LogicalType::LAMBDA, throwing_conj(conj_type, swapped), 1);
    };
    auto const lam_ab = lambda_with_body(false);
    auto const lam_ba = lambda_with_body(true);
    REQUIRE(lam_ab->Equals(*lam_ba));
    CHECK_FALSE(flat::same_expression(*lam_ab, *lam_ba));
    CHECK_FALSE(flat::same_predicate(*lam_ab, *lam_ba));
    CHECK(flat::same_expression(*lam_ab, *lambda_with_body(false)));

    auto const lambda_with_capture = [&](bool swapped) {
      auto lam = make_uniq<BoundLambdaExpression>(
        ExpressionType::LAMBDA, LogicalType::LAMBDA, eq_const(int_col(0, 0), 1), 1);
      lam->CapturesMutable().push_back(throwing_conj(conj_type, swapped));
      return lam;
    };
    auto const cap_ab = lambda_with_capture(false);
    auto const cap_ba = lambda_with_capture(true);
    REQUIRE(cap_ab->Equals(*cap_ba));
    CHECK_FALSE(flat::same_expression(*cap_ab, *cap_ba));
    CHECK(flat::same_expression(*cap_ab, *lambda_with_capture(false)));
  }
}

TEST_CASE("flat equality checks operand order inside bound SQL lambda bodies",
          "[flat_tree][planner]")
{
  DuckDB db(nullptr);
  Connection con(db);
  REQUIRE_FALSE(con.Query("CREATE TABLE t (x INTEGER, y INTEGER)")->HasError());

  auto const op_sql = GENERATE(std::string{"OR"}, std::string{"AND"});
  CAPTURE(op_sql);

  auto const throw_ab = bind_expr(
    con, "len(list_filter([x], lambda v: v = 1 " + op_sql + " CAST(v AS TINYINT) > 0)) > 0");
  auto const throw_ab2 = bind_expr(
    con, "len(list_filter([x], lambda v: v = 1 " + op_sql + " CAST(v AS TINYINT) > 0)) > 0");
  auto const throw_ba = bind_expr(
    con, "len(list_filter([x], lambda v: CAST(v AS TINYINT) > 0 " + op_sql + " v = 1)) > 0");
  REQUIRE(throw_ab->CanThrow());
  REQUIRE(throw_ab->Equals(*throw_ba));
  CHECK_FALSE(flat::same_expression(*throw_ab, *throw_ba));
  CHECK_FALSE(flat::same_predicate(*throw_ab, *throw_ba));
  CHECK(flat::same_expression(*throw_ab, *throw_ab2));
  CHECK(flat::same_predicate(*throw_ab, *throw_ab2));

  // A standalone non-throwing lambda body is unaffected across operand order.
  auto const conj_type =
    op_sql == "OR" ? ExpressionType::CONJUNCTION_OR : ExpressionType::CONJUNCTION_AND;
  auto const safe_ab = make_uniq<BoundLambdaExpression>(
    ExpressionType::LAMBDA, LogicalType::LAMBDA, safe_conj(conj_type, false), 1);
  auto const safe_ba = make_uniq<BoundLambdaExpression>(
    ExpressionType::LAMBDA, LogicalType::LAMBDA, safe_conj(conj_type, true), 1);
  REQUIRE_FALSE(safe_ab->CanThrow());
  REQUIRE(safe_ab->Equals(*safe_ba));
  CHECK(flat::same_expression(*safe_ab, *safe_ba));
  CHECK(flat::same_predicate(*safe_ab, *safe_ba));
}

TEST_CASE("flat equality keeps safe conditions unaffected across operand order",
          "[flat_tree][planner]")
{
  auto const conj_type = GENERATE(ExpressionType::CONJUNCTION_OR, ExpressionType::CONJUNCTION_AND);
  CAPTURE(conj_type);

  auto const ab = safe_conj(conj_type, false);
  auto const ba = safe_conj(conj_type, true);
  REQUIRE_FALSE(ab->CanThrow());
  REQUIRE(ab->Equals(*ba));
  CHECK(flat::same_expression(*ab, *ba));
  CHECK(flat::same_predicate(*ab, *ba));

  auto const nested_ab = negate(safe_conj(conj_type, false));
  auto const nested_ba = negate(safe_conj(conj_type, true));
  CHECK(flat::same_expression(*nested_ab, *nested_ba));
  CHECK(flat::same_predicate(*nested_ab, *nested_ba));
}

TEST_CASE("flat same_predicate still pairs a swapped comparison with a throwing operand",
          "[flat_tree][planner]")
{
  auto const make_fx = [] { return throwing_cast(int_col(0, 0)); };
  auto const make_y  = [] { return flat::column(LogicalType::TINYINT, flat::canonical(0, 1)); };

  auto const fx_eq_y =
    BoundComparisonExpression::Create(ExpressionType::COMPARE_EQUAL, make_fx(), make_y());
  auto const y_eq_fx =
    BoundComparisonExpression::Create(ExpressionType::COMPARE_EQUAL, make_y(), make_fx());
  REQUIRE(fx_eq_y->CanThrow());
  CHECK_FALSE(flat::same_expression(*fx_eq_y, *y_eq_fx));
  CHECK(flat::same_predicate(*fx_eq_y, *y_eq_fx));

  auto const fx_lt_y =
    BoundComparisonExpression::Create(ExpressionType::COMPARE_LESSTHAN, make_fx(), make_y());
  auto const y_gt_fx =
    BoundComparisonExpression::Create(ExpressionType::COMPARE_GREATERTHAN, make_y(), make_fx());
  CHECK_FALSE(flat::same_expression(*fx_lt_y, *y_gt_fx));
  CHECK(flat::same_predicate(*fx_lt_y, *y_gt_fx));

  // A swapped comparison still enforces operand order inside a throwing conjunction operand.
  auto const or_eq_b =
    BoundComparisonExpression::Create(ExpressionType::COMPARE_EQUAL,
                                      throwing_conj(ExpressionType::CONJUNCTION_OR, false),
                                      bool_col(0, 2));
  auto const b_eq_swapped_or =
    BoundComparisonExpression::Create(ExpressionType::COMPARE_EQUAL,
                                      bool_col(0, 2),
                                      throwing_conj(ExpressionType::CONJUNCTION_OR, true));
  CHECK_FALSE(flat::same_predicate(*or_eq_b, *b_eq_swapped_or));

  auto const b_eq_same_or =
    BoundComparisonExpression::Create(ExpressionType::COMPARE_EQUAL,
                                      bool_col(0, 2),
                                      throwing_conj(ExpressionType::CONJUNCTION_OR, false));
  CHECK(flat::same_predicate(*or_eq_b, *b_eq_same_or));
}

TEST_CASE("flat optional_filters_covered requires same operand order when a filter can throw",
          "[flat_tree][planner]")
{
  auto const make_leaf_tree = [](std::size_t leaf_ordinal, unique_ptr<Expression> opt_filter) {
    flat::flat_tree tree;
    for (std::size_t i = 0; i <= leaf_ordinal; ++i) {
      tree.leaves.push_back({flat::leaf_kind::scan, nullptr, {}});
    }
    tree.leaves[leaf_ordinal].optional_filters.push_back(std::move(opt_filter));
    return tree;
  };

  auto const bound_ref = [] {
    return make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0);
  };

  struct wrapper_case {
    char const* label;
    std::function<unique_ptr<Expression>(unique_ptr<Expression>)> wrap_inner;
  };
  auto const tc = GENERATE(values<wrapper_case>({
    {"optional filter",
     [](unique_ptr<Expression> inner) {
       return CreateOptionalFilterExpression(std::move(inner), LogicalType::INTEGER);
     }},
    {"selectivity optional filter",
     [](unique_ptr<Expression> inner) {
       return CreateSelectivityOptionalFilterExpression(
         std::move(inner), LogicalType::INTEGER, 0.5f, 6);
     }},
  }));
  CAPTURE(tc.label);

  auto const wrap = [&](std::size_t leaf_ordinal, unique_ptr<Expression> inner) {
    return ExpressionFilter(tc.wrap_inner(std::move(inner)))
      .ToExpression(*int_col(leaf_ordinal, 0));
  };
  auto const or_type = ExpressionType::CONJUNCTION_OR;
  auto const supplier =
    make_leaf_tree(0, wrap(0, throwing_conj(or_type, bound_ref(), bound_ref(), false)));
  auto const user_swapped =
    make_leaf_tree(1, wrap(1, throwing_conj(or_type, bound_ref(), bound_ref(), true)));
  auto const user_same =
    make_leaf_tree(1, wrap(1, throwing_conj(or_type, bound_ref(), bound_ref(), false)));

  CHECK_FALSE(flat::optional_filters_covered(supplier, 0, user_swapped, 1));
  CHECK(flat::optional_filters_covered(supplier, 0, user_same, 1));

  auto const safe_supplier =
    make_leaf_tree(0, wrap(0, safe_conj(or_type, bound_ref(), bound_ref(), false)));
  auto const safe_user =
    make_leaf_tree(1, wrap(1, safe_conj(or_type, bound_ref(), bound_ref(), true)));
  CHECK(flat::optional_filters_covered(safe_supplier, 0, safe_user, 1));
}

TEST_CASE("flat match_predicates accepts both borrowed and owned expression ranges",
          "[flat_tree][planner]")
{
  auto subset_expr = throwing_conj(ExpressionType::CONJUNCTION_OR, false);
  std::vector<Expression const*> borrowed_subset{subset_expr.get()};

  std::vector<unique_ptr<Expression>> same_superset;
  same_superset.push_back(eq_const(int_col(0, 2), 9));
  same_superset.push_back(throwing_conj(ExpressionType::CONJUNCTION_OR, false));
  auto const matched = flat::match_predicates(borrowed_subset, same_superset);
  REQUIRE(matched.has_value());
  CHECK(*matched == std::vector<bool>{false, true});

  std::vector<unique_ptr<Expression>> swapped_superset;
  swapped_superset.push_back(throwing_conj(ExpressionType::CONJUNCTION_OR, true));
  CHECK_FALSE(flat::match_predicates(borrowed_subset, swapped_superset).has_value());
}
