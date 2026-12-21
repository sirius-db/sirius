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
#include <duckdb/function/scalar/generic_functions.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/expression/bound_cast_expression.hpp>
#include <duckdb/planner/expression/bound_comparison_expression.hpp>
#include <duckdb/planner/expression/bound_conjunction_expression.hpp>
#include <duckdb/planner/expression/bound_constant_expression.hpp>
#include <duckdb/planner/expression/bound_default_expression.hpp>
#include <duckdb/planner/expression/bound_lambda_expression.hpp>
#include <duckdb/planner/expression/bound_operator_expression.hpp>
#include <duckdb/planner/expression/bound_parameter_expression.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/expression/bound_subquery_expression.hpp>
#include <duckdb/planner/filter/expression_filter.hpp>
#include <duckdb/planner/filter/table_filter_functions.hpp>
#include <duckdb/planner/operator/logical_projection.hpp>
#include <duckdb/planner/planner.hpp>

#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace duckdb;
namespace flat = sirius::planner::flat;

namespace {

/**
 * @brief Build a canonical @c LogicalType::INTEGER column reference for a flat-tree leaf.
 *
 * @param leaf Zero-based leaf ordinal in the flat tree.
 * @param col  Zero-based column index within @p leaf.
 * @return Bound column reference expression for `canonical(leaf, col)`.
 */
unique_ptr<Expression> int_col(std::size_t leaf, idx_t col)
{
  return flat::column(LogicalType::INTEGER, flat::canonical(leaf, col));
}

/**
 * @brief Build a canonical @c LogicalType::BOOLEAN column reference for a flat-tree leaf.
 *
 * @param leaf Zero-based leaf ordinal in the flat tree.
 * @param col  Zero-based column index within @p leaf.
 * @return Bound column reference expression for `canonical(leaf, col)`.
 */
unique_ptr<Expression> bool_col(std::size_t leaf, idx_t col)
{
  return flat::column(LogicalType::BOOLEAN, flat::canonical(leaf, col));
}

/**
 * @brief Build a bound equality predicate comparing @p lhs against integer literal @p value.
 *
 * @param lhs   Left-hand bound expression.
 * @param value Integer constant compared against @p lhs.
 * @return Bound `COMPARE_EQUAL` expression representing `@p lhs = @p value`.
 */
unique_ptr<Expression> eq_const(unique_ptr<Expression> lhs, int32_t value)
{
  return BoundComparisonExpression::Create(
    ExpressionType::COMPARE_EQUAL,
    std::move(lhs),
    make_uniq<BoundConstantExpression>(Value::INTEGER(value)));
}

/**
 * @brief Wrap @p child in a narrowing cast to @c LogicalType::TINYINT that can throw on overflow.
 *
 * @param child Bound expression to cast.
 * @return Bound default cast expression targeting @c LogicalType::TINYINT.
 */
unique_ptr<Expression> throwing_cast(unique_ptr<Expression> child)
{
  return BoundCastExpression::AddDefaultCastToType(std::move(child), LogicalType::TINYINT);
}

/**
 * @brief Build a throwing comparison `CAST(@p col AS TINYINT) > @p value`.
 *
 * @param col   Bound integer column expression narrowed via @c throwing_cast.
 * @param value `TINYINT` constant compared against the cast result.
 * @return Bound `COMPARE_GREATERTHAN` expression whose left operand can throw.
 */
unique_ptr<Expression> throwing_cmp(unique_ptr<Expression> col, int8_t value)
{
  return BoundComparisonExpression::Create(
    ExpressionType::COMPARE_GREATERTHAN,
    throwing_cast(std::move(col)),
    make_uniq<BoundConstantExpression>(Value::TINYINT(value)));
}

/**
 * @brief Combine @p a and @p b into a @c BoundConjunctionExpression of kind @p type.
 *
 * @param type Conjunction kind (@c ExpressionType::CONJUNCTION_AND or
 *             @c ExpressionType::CONJUNCTION_OR).
 * @param a    First conjunction operand.
 * @param b    Second conjunction operand.
 * @return Bound conjunction expression holding @p a then @p b.
 */
unique_ptr<Expression> combine(ExpressionType type,
                               unique_ptr<Expression> a,
                               unique_ptr<Expression> b)
{
  return make_uniq<BoundConjunctionExpression>(type, std::move(a), std::move(b));
}

/**
 * @brief Combine @p a and @p b into a conjunction in forward or swapped operand order.
 *
 * @param type    Conjunction kind (@c ExpressionType::CONJUNCTION_AND or
 *                @c ExpressionType::CONJUNCTION_OR).
 * @param a       First operand when @p swapped is @c false.
 * @param b       Second operand when @p swapped is @c false.
 * @param swapped When @c true, emits `(@p b, @p a)`; otherwise emits `(@p a, @p b)`.
 * @return Bound conjunction expression in the requested operand order.
 */
unique_ptr<Expression> ordered_conj(ExpressionType type,
                                    unique_ptr<Expression> a,
                                    unique_ptr<Expression> b,
                                    bool swapped)
{
  return swapped ? combine(type, std::move(b), std::move(a))
                 : combine(type, std::move(a), std::move(b));
}

/**
 * @brief Build a conjunction pairing a safe equality on @p a_col with a throwing cast comparison
 *        on @p b_col in forward or swapped operand order.
 *
 * @param type    Conjunction kind (@c ExpressionType::CONJUNCTION_AND or
 *                @c ExpressionType::CONJUNCTION_OR).
 * @param a_col   Column expression for the safe equality operand.
 * @param b_col   Column expression for the throwing comparison operand.
 * @param swapped When @c true, places the throwing operand first.
 * @return Bound conjunction expression that satisfies @c flat::can_throw.
 */
unique_ptr<Expression> throwing_conj(ExpressionType type,
                                     unique_ptr<Expression> a_col,
                                     unique_ptr<Expression> b_col,
                                     bool swapped)
{
  return ordered_conj(
    type, eq_const(std::move(a_col), 1), throwing_cmp(std::move(b_col), 0), swapped);
}

/**
 * @brief Build a throwing conjunction over default canonical integer columns `(0, 0)` and
 *        `(0, 1)`.
 *
 * @param type    Conjunction kind (@c ExpressionType::CONJUNCTION_AND or
 *                @c ExpressionType::CONJUNCTION_OR).
 * @param swapped When @c true, places the throwing operand first.
 * @return Bound conjunction expression that satisfies @c flat::can_throw.
 */
unique_ptr<Expression> throwing_conj(ExpressionType type, bool swapped)
{
  return throwing_conj(type, int_col(0, 0), int_col(0, 1), swapped);
}

/**
 * @brief Build a non-throwing conjunction pairing two constant equalities on @p a_col and
 *        @p b_col in forward or swapped operand order.
 *
 * @param type    Conjunction kind (@c ExpressionType::CONJUNCTION_AND or
 *                @c ExpressionType::CONJUNCTION_OR).
 * @param a_col   Column expression for the first equality operand.
 * @param b_col   Column expression for the second equality operand.
 * @param swapped When @c true, swaps the two equality operands.
 * @return Bound non-throwing conjunction expression.
 */
unique_ptr<Expression> safe_conj(ExpressionType type,
                                 unique_ptr<Expression> a_col,
                                 unique_ptr<Expression> b_col,
                                 bool swapped)
{
  return ordered_conj(type, eq_const(std::move(a_col), 1), eq_const(std::move(b_col), 2), swapped);
}

/**
 * @brief Build a non-throwing conjunction over default canonical integer columns `(0, 0)` and
 *        `(0, 1)`.
 *
 * @param type    Conjunction kind (@c ExpressionType::CONJUNCTION_AND or
 *                @c ExpressionType::CONJUNCTION_OR).
 * @param swapped When @c true, swaps the two equality operands.
 * @return Bound non-throwing conjunction expression.
 */
unique_ptr<Expression> safe_conj(ExpressionType type, bool swapped)
{
  return safe_conj(type, int_col(0, 0), int_col(0, 1), swapped);
}

/**
 * @brief Wrap @p child in a logical negation (@c ExpressionType::OPERATOR_NOT).
 *
 * @param child Boolean expression to negate.
 * @return Bound @c BoundOperatorExpression applying `NOT` to @p child.
 */
unique_ptr<Expression> negate(unique_ptr<Expression> child)
{
  auto expr =
    make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_NOT, LogicalType::BOOLEAN);
  expr->GetChildrenMutable().push_back(std::move(child));
  return expr;
}

/**
 * @brief Parse and bind a single SQL projection expression against table `t` using @p con without
 *        running DuckDB's optimizer.
 *
 * @param con      DuckDB connection whose catalog defines table `t`.
 * @param expr_sql SQL expression text to bind inside `SELECT <expr_sql> FROM t`.
 * @return Copy of the bound projection expression produced by @c Planner::CreatePlan.
 */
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

  // A swapped comparison applies the whole-condition throwing rule across both operands.
  auto const safe_or_eq_throwing = BoundComparisonExpression::Create(
    ExpressionType::COMPARE_EQUAL,
    safe_conj(ExpressionType::CONJUNCTION_OR, false),
    BoundComparisonExpression::Create(ExpressionType::COMPARE_EQUAL, make_fx(), make_y()));
  auto const throwing_eq_swapped_safe_or = BoundComparisonExpression::Create(
    ExpressionType::COMPARE_EQUAL,
    BoundComparisonExpression::Create(ExpressionType::COMPARE_EQUAL, make_fx(), make_y()),
    safe_conj(ExpressionType::CONJUNCTION_OR, true));
  auto const throwing_eq_same_safe_or = BoundComparisonExpression::Create(
    ExpressionType::COMPARE_EQUAL,
    BoundComparisonExpression::Create(ExpressionType::COMPARE_EQUAL, make_fx(), make_y()),
    safe_conj(ExpressionType::CONJUNCTION_OR, false));
  CHECK_FALSE(flat::same_predicate(*safe_or_eq_throwing, *throwing_eq_swapped_safe_or));
  CHECK(flat::same_predicate(*safe_or_eq_throwing, *throwing_eq_same_safe_or));

  // Swapped comparisons with floating-point zeros match bit-exact equal zeros and reject +0.0 vs
  // -0.0.
  auto const double_col = [] { return flat::column(LogicalType::DOUBLE, flat::canonical(0, 3)); };
  auto const x_gt_pos_zero =
    BoundComparisonExpression::Create(ExpressionType::COMPARE_GREATERTHAN,
                                      double_col(),
                                      make_uniq<BoundConstantExpression>(Value::DOUBLE(0.0)));
  auto const pos_zero_lt_x =
    BoundComparisonExpression::Create(ExpressionType::COMPARE_LESSTHAN,
                                      make_uniq<BoundConstantExpression>(Value::DOUBLE(0.0)),
                                      double_col());
  auto const neg_zero_lt_x =
    BoundComparisonExpression::Create(ExpressionType::COMPARE_LESSTHAN,
                                      make_uniq<BoundConstantExpression>(Value::DOUBLE(-0.0)),
                                      double_col());
  auto const x_gt_neg_zero =
    BoundComparisonExpression::Create(ExpressionType::COMPARE_GREATERTHAN,
                                      double_col(),
                                      make_uniq<BoundConstantExpression>(Value::DOUBLE(-0.0)));
  CHECK(flat::same_predicate(*x_gt_pos_zero, *pos_zero_lt_x));
  CHECK_FALSE(flat::same_predicate(*x_gt_pos_zero, *neg_zero_lt_x));
  CHECK(flat::same_predicate(*x_gt_neg_zero, *neg_zero_lt_x));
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
  CHECK(*matched == std::vector<std::optional<std::size_t>>{std::nullopt, 0});

  std::vector<unique_ptr<Expression>> swapped_superset;
  swapped_superset.push_back(throwing_conj(ExpressionType::CONJUNCTION_OR, true));
  CHECK_FALSE(flat::match_predicates(borrowed_subset, swapped_superset).has_value());
}

TEST_CASE("flat same_throwing_predicate_order preserves relative order around throwing predicates",
          "[flat_tree][planner]")
{
  auto const make_guard_a = [] { return eq_const(int_col(0, 0), 1); };
  auto const make_guard_b = [] { return eq_const(int_col(0, 1), 2); };
  auto const make_throw   = [] { return throwing_cmp(int_col(0, 2), 0); };

  // Same relative order: guard_a, guard_b, throw vs guard_b, guard_a, throw (non-throwing guards
  // may reorder relative to each other while both stay before the throwing predicate).
  std::vector<unique_ptr<Expression>> sub_same;
  sub_same.push_back(make_guard_a());
  sub_same.push_back(make_guard_b());
  sub_same.push_back(make_throw());

  std::vector<unique_ptr<Expression>> super_reordered_guards;
  super_reordered_guards.push_back(make_guard_b());
  super_reordered_guards.push_back(make_guard_a());
  super_reordered_guards.push_back(make_throw());

  auto const paired_same = flat::match_predicates(sub_same, super_reordered_guards);
  REQUIRE(paired_same.has_value());
  CHECK(flat::same_throwing_predicate_order(sub_same, super_reordered_guards, *paired_same));

  // Throwing predicate crosses guard_b: must decline.
  std::vector<unique_ptr<Expression>> super_crossed;
  super_crossed.push_back(make_guard_a());
  super_crossed.push_back(make_throw());
  super_crossed.push_back(make_guard_b());

  auto const paired_crossed = flat::match_predicates(sub_same, super_crossed);
  REQUIRE(paired_crossed.has_value());
  CHECK_FALSE(flat::same_throwing_predicate_order(sub_same, super_crossed, *paired_crossed));

  // Non-throwing predicates only: arbitrary reordering is allowed.
  std::vector<unique_ptr<Expression>> safe_a;
  safe_a.push_back(make_guard_a());
  safe_a.push_back(make_guard_b());
  std::vector<unique_ptr<Expression>> safe_b;
  safe_b.push_back(make_guard_b());
  safe_b.push_back(make_guard_a());
  auto const paired_safe = flat::match_predicates(safe_a, safe_b);
  REQUIRE(paired_safe.has_value());
  CHECK(flat::same_throwing_predicate_order(safe_a, safe_b, *paired_safe));
}

TEST_CASE("flat equality distinguishes STRUCT and UNION field-name casing and string collations",
          "[flat_tree][planner]")
{
  DuckDB db(nullptr);
  Connection con(db);
  REQUIRE_FALSE(
    con.Query("CREATE TABLE t (x INTEGER, y INTEGER, s VARCHAR, d DOUBLE)")->HasError());

  struct type_case {
    char const* label;
    char const* lhs_sql;
    char const* rhs_sql;
    bool expected;
  };
  auto const tc = GENERATE(values<type_case>({
    // struct_pack call returning STRUCT (and cast to VARCHAR).
    {"struct_pack different case", "{'A': 1}", "{'a': 1}", false},
    {"struct_pack identical case", "{'A': 1}", "{'A': 1}", true},
    {"struct_pack cast to VARCHAR different case", "{'A': x}::VARCHAR", "{'a': x}::VARCHAR", false},
    {"struct_pack cast to VARCHAR identical case", "{'A': x}::VARCHAR", "{'A': x}::VARCHAR", true},
    // CAST to STRUCT with different field casing.
    {"CAST to STRUCT different case",
     "CAST(row(x) AS STRUCT(B INTEGER))",
     "CAST(row(x) AS STRUCT(b INTEGER))",
     false},
    {"CAST to STRUCT identical case",
     "CAST(row(x) AS STRUCT(B INTEGER))",
     "CAST(row(x) AS STRUCT(B INTEGER))",
     true},
    // UNION member-name casing (union_value and CAST).
    {"union_value different case", "union_value(A := x)", "union_value(a := x)", false},
    {"union_value identical case", "union_value(A := x)", "union_value(A := x)", true},
    {"CAST to UNION different case",
     "CAST(x AS UNION(A INTEGER, B VARCHAR))",
     "CAST(x AS UNION(a INTEGER, B VARCHAR))",
     false},
    {"CAST to UNION identical case",
     "CAST(x AS UNION(A INTEGER, B VARCHAR))",
     "CAST(x AS UNION(A INTEGER, B VARCHAR))",
     true},
    // Nested inside LIST, ARRAY, MAP, and STRUCT.
    {"STRUCT inside LIST different case", "[{'A': x}]", "[{'a': x}]", false},
    {"STRUCT inside LIST identical case", "[{'A': x}]", "[{'A': x}]", true},
    {"STRUCT inside ARRAY different case",
     "[{'A': x}]::STRUCT(A INTEGER)[1]",
     "[{'a': x}]::STRUCT(a INTEGER)[1]",
     false},
    {"STRUCT inside ARRAY identical case",
     "[{'A': x}]::STRUCT(A INTEGER)[1]",
     "[{'A': x}]::STRUCT(A INTEGER)[1]",
     true},
    {"STRUCT inside MAP value different case", "MAP {1: {'A': x}}", "MAP {1: {'a': x}}", false},
    {"STRUCT inside MAP value identical case", "MAP {1: {'A': x}}", "MAP {1: {'A': x}}", true},
    {"nested STRUCT different case", "{'outer': {'A': x}}", "{'outer': {'a': x}}", false},
    {"nested STRUCT identical case", "{'outer': {'A': x}}", "{'outer': {'A': x}}", true},
    // NULL constant carrying STRUCT with different field casing.
    {"NULL STRUCT cast different case",
     "NULL::STRUCT(A INTEGER)",
     "NULL::STRUCT(a INTEGER)",
     false},
    {"NULL STRUCT cast identical case", "NULL::STRUCT(A INTEGER)", "NULL::STRUCT(A INTEGER)", true},
    // VARCHAR collations must match exactly.
    {"VARCHAR collation mismatch", "s COLLATE NOCASE", "s", false},
    {"VARCHAR collation match", "s COLLATE NOCASE", "s COLLATE NOCASE", true},
  }));
  CAPTURE(tc.label, tc.lhs_sql, tc.rhs_sql);

  auto const lhs = bind_expr(con, tc.lhs_sql);
  auto const rhs = bind_expr(con, tc.rhs_sql);
  CHECK(flat::same_expression(*lhs, *rhs) == tc.expected);
  CHECK(flat::same_expression(*rhs, *lhs) == tc.expected);
}

TEST_CASE("flat equality distinguishes BoundConstantExpression STRUCT and UNION field casing",
          "[flat_tree][planner]")
{
  auto const make_struct_const = [](std::string field) {
    child_list_t<Value> children;
    children.emplace_back(std::move(field), Value::INTEGER(1));
    return make_uniq<BoundConstantExpression>(Value::STRUCT(std::move(children)));
  };
  auto const upper_struct = make_struct_const("A");
  auto const lower_struct = make_struct_const("a");
  REQUIRE(upper_struct->Equals(*lower_struct));
  CHECK_FALSE(flat::same_expression(*upper_struct, *lower_struct));
  CHECK(flat::same_expression(*upper_struct, *make_struct_const("A")));

  auto const make_union_const = [](std::string member) {
    child_list_t<LogicalType> members;
    members.emplace_back(std::move(member), LogicalType::INTEGER);
    members.emplace_back("B", LogicalType::VARCHAR);
    return make_uniq<BoundConstantExpression>(
      Value::UNION(std::move(members), 0, Value::INTEGER(1)));
  };
  auto const upper_union = make_union_const("A");
  auto const lower_union = make_union_const("a");
  REQUIRE(upper_union->Equals(*lower_union));
  CHECK_FALSE(flat::same_expression(*upper_union, *lower_union));
  CHECK(flat::same_expression(*upper_union, *make_union_const("A")));

  child_list_t<LogicalType> upper_fields{{"A", LogicalType::INTEGER}};
  child_list_t<LogicalType> lower_fields{{"a", LogicalType::INTEGER}};
  auto const null_upper =
    make_uniq<BoundConstantExpression>(Value(LogicalType::STRUCT(std::move(upper_fields))));
  auto const null_lower =
    make_uniq<BoundConstantExpression>(Value(LogicalType::STRUCT(std::move(lower_fields))));
  REQUIRE(null_upper->Equals(*null_lower));
  CHECK_FALSE(flat::same_expression(*null_upper, *null_lower));
}

TEST_CASE("flat equality compares constants lockstep and bit-exactly", "[flat_tree][planner]")
{
  SECTION("direct BoundConstantExpression values")
  {
    auto const make_const = [](Value v) {
      return make_uniq<BoundConstantExpression>(std::move(v));
    };

    // Top-level FLOAT / DOUBLE: +0.0 vs -0.0, identical +0.0 / -0.0, NaN.
    CHECK_FALSE(
      flat::same_expression(*make_const(Value::DOUBLE(0.0)), *make_const(Value::DOUBLE(-0.0))));
    CHECK(flat::same_expression(*make_const(Value::DOUBLE(0.0)), *make_const(Value::DOUBLE(0.0))));
    CHECK(
      flat::same_expression(*make_const(Value::DOUBLE(-0.0)), *make_const(Value::DOUBLE(-0.0))));
    CHECK_FALSE(
      flat::same_expression(*make_const(Value::FLOAT(0.0f)), *make_const(Value::FLOAT(-0.0f))));
    CHECK(flat::same_expression(*make_const(Value::FLOAT(0.0f)), *make_const(Value::FLOAT(0.0f))));
    CHECK(
      flat::same_expression(*make_const(Value::FLOAT(-0.0f)), *make_const(Value::FLOAT(-0.0f))));
    CHECK_FALSE(
      flat::same_expression(*make_const(Value::DOUBLE(std::numeric_limits<double>::quiet_NaN())),
                            *make_const(Value::DOUBLE(std::numeric_limits<double>::quiet_NaN()))));
    CHECK_FALSE(
      flat::same_expression(*make_const(Value::FLOAT(std::numeric_limits<float>::quiet_NaN())),
                            *make_const(Value::FLOAT(std::numeric_limits<float>::quiet_NaN()))));

    // Nested LIST / ARRAY / STRUCT / MAP with floats, NaN, and NULL DOUBLE[].
    auto const list_pos = make_const(Value::LIST(LogicalType::DOUBLE, {Value::DOUBLE(0.0)}));
    auto const list_neg = make_const(Value::LIST(LogicalType::DOUBLE, {Value::DOUBLE(-0.0)}));
    auto const list_12 =
      make_const(Value::LIST(LogicalType::DOUBLE, {Value::DOUBLE(1.0), Value::DOUBLE(2.0)}));
    auto const list_nan = make_const(
      Value::LIST(LogicalType::DOUBLE, {Value::DOUBLE(std::numeric_limits<double>::quiet_NaN())}));
    CHECK_FALSE(flat::same_expression(*list_pos, *list_neg));
    CHECK(flat::same_expression(*list_pos, *list_pos->Copy()));
    CHECK(flat::same_expression(*list_12, *list_12->Copy()));
    CHECK_FALSE(flat::same_expression(*list_nan, *list_nan->Copy()));

    auto const arr_pos = make_const(Value::ARRAY(LogicalType::DOUBLE, {Value::DOUBLE(0.0)}));
    auto const arr_neg = make_const(Value::ARRAY(LogicalType::DOUBLE, {Value::DOUBLE(-0.0)}));
    CHECK_FALSE(flat::same_expression(*arr_pos, *arr_neg));
    CHECK(flat::same_expression(*arr_pos, *arr_pos->Copy()));

    auto const map_pos = make_const(Value::MAP(
      LogicalType::INTEGER, LogicalType::DOUBLE, {Value::INTEGER(1)}, {Value::DOUBLE(0.0)}));
    auto const map_neg = make_const(Value::MAP(
      LogicalType::INTEGER, LogicalType::DOUBLE, {Value::INTEGER(1)}, {Value::DOUBLE(-0.0)}));
    CHECK_FALSE(flat::same_expression(*map_pos, *map_neg));
    CHECK(flat::same_expression(*map_pos, *map_pos->Copy()));

    auto const struct_pos = make_const(Value::STRUCT({{"v", Value::DOUBLE(0.0)}}));
    auto const struct_neg = make_const(Value::STRUCT({{"v", Value::DOUBLE(-0.0)}}));
    CHECK_FALSE(flat::same_expression(*struct_pos, *struct_neg));
    CHECK(flat::same_expression(*struct_pos, *struct_pos->Copy()));

    auto const null_list = make_const(Value(LogicalType::LIST(LogicalType::DOUBLE)));
    CHECK(flat::same_expression(*null_list, *null_list->Copy()));

    // Intervals: top-level and nested 1 month vs 30 days.
    auto const month = Value::INTERVAL(1, 0, 0);
    auto const days  = Value::INTERVAL(0, 30, 0);
    CHECK_FALSE(flat::same_expression(*make_const(month), *make_const(days)));
    CHECK(flat::same_expression(*make_const(month), *make_const(month)));
    auto const list_month = make_const(Value::LIST(LogicalType::INTERVAL, {month}));
    auto const list_days  = make_const(Value::LIST(LogicalType::INTERVAL, {days}));
    CHECK_FALSE(flat::same_expression(*list_month, *list_days));
    CHECK(flat::same_expression(*list_month, *list_month->Copy()));

    // NULL VARIANT matches; non-NULL VARIANT fails closed (top-level and nested).
    auto const null_variant = make_const(Value(LogicalType::VARIANT()));
    CHECK(flat::same_expression(*null_variant, *null_variant->Copy()));
  }

  SECTION("bound SQL constant expressions")
  {
    DuckDB db(nullptr);
    Connection con(db);
    REQUIRE_FALSE(
      con.Query("CREATE TABLE t (x INTEGER, y INTEGER, d DOUBLE, f FLOAT)")->HasError());

    struct const_case {
      char const* label;
      char const* lhs_sql;
      char const* rhs_sql;
      bool expected;
    };
    auto const tc = GENERATE(values<const_case>({
      {"DOUBLE 0.0 vs -0.0 top-level", "0e0", "-0e0", false},
      {"DOUBLE 0.0 vs 0.0 arithmetic", "d / 0e0 > 0", "d / 0e0 > 0", true},
      {"DOUBLE -0.0 vs -0.0 arithmetic", "d / -0e0 > 0", "d / -0e0 > 0", true},
      {"DOUBLE 0.0 vs -0.0 arithmetic", "d / 0e0 > 0", "d / -0e0 > 0", false},
      {"DOUBLE 0.0 vs -0.0 direct comparison", "d > 0e0", "d > -0e0", false},
      {"FLOAT 0.0 vs -0.0 direct comparison", "f > '0.0'::FLOAT", "f > '-0.0'::FLOAT", false},
      {"FLOAT 0.0 vs 0.0 arithmetic", "f / '0.0'::FLOAT > 0", "f / '0.0'::FLOAT > 0", true},
      {"lambda body 0.0 vs -0.0",
       "list_transform([d], lambda v: v / 0e0)",
       "list_transform([d], lambda v: v / -0e0)",
       false},
      {"lambda body 0.0 vs 0.0",
       "list_transform([d], lambda v: v / 0e0)",
       "list_transform([d], lambda v: v / 0e0)",
       true},
      {"safe unordered OR with identical 0.0 comparison",
       "(d > 0e0 OR d < -1e0)",
       "(d < -1e0 OR d > 0e0)",
       true},
      {"safe unordered OR with 0.0 vs -0.0 comparison",
       "(d > 0e0 OR d < -1e0)",
       "(d < -1e0 OR d > -0e0)",
       false},
    }));
    CAPTURE(tc.label, tc.lhs_sql, tc.rhs_sql);

    auto const lhs = bind_expr(con, tc.lhs_sql);
    auto const rhs = bind_expr(con, tc.rhs_sql);
    CHECK(flat::same_expression(*lhs, *rhs) == tc.expected);
    CHECK(flat::same_expression(*rhs, *lhs) == tc.expected);
  }

  SECTION("non-NULL VARIANT constant fails closed")
  {
    DuckDB db(nullptr);
    Connection con(db);
    auto variant_res = con.Query("SELECT 1::VARIANT");
    REQUIRE_FALSE(variant_res->HasError());
    auto chunk = variant_res->Fetch();
    REQUIRE(chunk);
    REQUIRE(chunk->size() == 1);
    Value const var_val = chunk->GetValue(0, 0);
    auto const var_a    = make_uniq<BoundConstantExpression>(var_val);
    auto const var_b    = make_uniq<BoundConstantExpression>(var_val);
    CHECK_FALSE(flat::same_expression(*var_a, *var_b));
    auto const var_list_a =
      make_uniq<BoundConstantExpression>(Value::LIST(LogicalType::VARIANT(), {var_val}));
    auto const var_list_b =
      make_uniq<BoundConstantExpression>(Value::LIST(LogicalType::VARIANT(), {var_val}));
    CHECK_FALSE(flat::same_expression(*var_list_a, *var_list_b));
  }

  SECTION("ambiguous constants inside BoundLambdaExpression capture and optional filter")
  {
    auto const make_lambda_capture = [](double val) {
      auto lam = make_uniq<BoundLambdaExpression>(
        ExpressionType::LAMBDA, LogicalType::LAMBDA, eq_const(int_col(0, 0), 1), 1);
      lam->CapturesMutable().push_back(make_uniq<BoundConstantExpression>(Value::DOUBLE(val)));
      return lam;
    };
    CHECK(flat::same_expression(*make_lambda_capture(0.0), *make_lambda_capture(0.0)));
    CHECK_FALSE(flat::same_expression(*make_lambda_capture(0.0), *make_lambda_capture(-0.0)));
    CHECK_FALSE(
      flat::same_expression(*make_lambda_capture(std::numeric_limits<double>::quiet_NaN()),
                            *make_lambda_capture(std::numeric_limits<double>::quiet_NaN())));

    auto const make_opt = [](double val) {
      auto inner = BoundComparisonExpression::Create(
        ExpressionType::COMPARE_EQUAL,
        make_uniq<BoundReferenceExpression>(LogicalType::DOUBLE, 0),
        make_uniq<BoundConstantExpression>(Value::DOUBLE(val)));
      return ExpressionFilter(CreateOptionalFilterExpression(std::move(inner), LogicalType::DOUBLE))
        .ToExpression(*flat::column(LogicalType::DOUBLE, flat::canonical(0, 0)));
    };
    CHECK(flat::same_expression(*make_opt(0.0), *make_opt(0.0)));
    CHECK_FALSE(flat::same_expression(*make_opt(0.0), *make_opt(-0.0)));
  }
}

TEST_CASE("flat equality fails closed on unvetted FunctionData and unknown expression classes",
          "[flat_tree][planner]")
{
  DuckDB db(nullptr);
  Connection con(db);
  REQUIRE_FALSE(con.Query("CREATE TABLE t (x INTEGER, y INTEGER, s VARCHAR)")->HasError());

  SECTION("getvariable folds in SQL and unfolded GetVariableBindData fails closed")
  {
    REQUIRE_FALSE(con.Query("SET VARIABLE v = 0e0")->HasError());
    auto const pos_a = bind_expr(con, "getvariable('v')");
    auto const pos_b = bind_expr(con, "getvariable('v')");
    REQUIRE_FALSE(con.Query("SET VARIABLE v = -0e0")->HasError());
    auto const neg = bind_expr(con, "getvariable('v')");

    CHECK_FALSE(flat::same_expression(*pos_a, *neg));
    CHECK(flat::same_expression(*pos_a, *pos_b));

    // Directly exercise `GetVariableBindData` attached as non-null `BindInfo()` without running
    // `BindGetVariableExpression` constant folding.
    auto const make_unfolded_getvariable = [&con](char const* name) {
      vector<unique_ptr<Expression>> args;
      args.push_back(make_uniq<BoundConstantExpression>(Value(name)));
      BoundScalarFunction fn(GetVariableFun::GetFunction());
      BindScalarFunctionInput input(*con.context, fn, args);
      auto bind_info = fn.GetBindCallback()(input);
      return make_uniq<BoundFunctionExpression>(
        std::move(fn), std::move(args), std::move(bind_info));
    };
    REQUIRE_FALSE(con.Query("SET VARIABLE v = 0e0")->HasError());
    auto const unfolded_pos_a = make_unfolded_getvariable("v");
    auto const unfolded_pos_b = make_unfolded_getvariable("v");
    REQUIRE_FALSE(con.Query("SET VARIABLE v = -0e0")->HasError());
    auto const unfolded_neg = make_unfolded_getvariable("v");

    REQUIRE(unfolded_pos_a->BindInfo() != nullptr);
    REQUIRE(unfolded_pos_a->Equals(*unfolded_neg));
    CHECK_FALSE(flat::same_expression(*unfolded_pos_a, *unfolded_neg));
    CHECK_FALSE(flat::same_expression(*unfolded_pos_a, *unfolded_pos_b));
  }

  SECTION("constant_or_null fails closed except for non-NULL BOOLEAN")
  {
    auto const pos_a = bind_expr(con, "constant_or_null(0e0, x)");
    auto const pos_b = bind_expr(con, "constant_or_null(0e0, x)");
    auto const neg   = bind_expr(con, "constant_or_null(-0e0, x)");
    REQUIRE(pos_a->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION);
    CHECK_FALSE(flat::same_expression(*pos_a, *neg));
    CHECK_FALSE(flat::same_expression(*pos_a, *pos_b));

    auto const int_a = bind_expr(con, "constant_or_null(1, x)");
    auto const int_b = bind_expr(con, "constant_or_null(1, x)");
    REQUIRE(int_a->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION);
    CHECK_FALSE(flat::same_expression(*int_a, *int_b));

    auto const true_a  = bind_expr(con, "constant_or_null(true, x)");
    auto const true_b  = bind_expr(con, "constant_or_null(true, x)");
    auto const false_a = bind_expr(con, "constant_or_null(false, x)");
    REQUIRE(true_a->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION);
    CHECK(flat::same_expression(*true_a, *true_b));
    CHECK_FALSE(flat::same_expression(*true_a, *false_a));
  }

  SECTION("other unvetted FunctionData subclasses fail closed")
  {
    auto const setting_a = bind_expr(con, "current_setting('threads')");
    auto const setting_b = bind_expr(con, "current_setting('threads')");
    CHECK_FALSE(flat::same_expression(*setting_a, *setting_b));

    auto const keys_upper = bind_expr(con, "struct_keys({'A': x})");
    auto const keys_lower = bind_expr(con, "struct_keys({'a': x})");
    auto const keys_same  = bind_expr(con, "struct_keys({'A': x})");
    CHECK_FALSE(flat::same_expression(*keys_upper, *keys_lower));
    CHECK_FALSE(flat::same_expression(*keys_upper, *keys_same));
  }

  SECTION("built-in scope matches across system.main and synthetic empty scope")
  {
    auto const synthetic_cmp =
      BoundComparisonExpression::Create(ExpressionType::COMPARE_LESSTHANOREQUALTO,
                                        int_col(0, 0),
                                        make_uniq<BoundConstantExpression>(Value::INTEGER(40)));
    auto catalog_cmp = synthetic_cmp->Copy();
    catalog_cmp->Cast<BoundFunctionExpression>().FunctionMutable().SetQualifiedName(
      QualifiedName("system", "main", "<="));
    CHECK(flat::same_expression(*catalog_cmp, *synthetic_cmp));
    CHECK(flat::same_predicate(*catalog_cmp, *synthetic_cmp));

    // Non-built-in schemas must match strictly.
    auto user_a = synthetic_cmp->Copy();
    auto user_b = synthetic_cmp->Copy();
    user_a->Cast<BoundFunctionExpression>().FunctionMutable().SetQualifiedName(
      QualifiedName("memory", "s1", "<="));
    user_b->Cast<BoundFunctionExpression>().FunctionMutable().SetQualifiedName(
      QualifiedName("memory", "s2", "<="));
    CHECK_FALSE(flat::same_expression(*user_a, *user_b));
    CHECK_FALSE(flat::same_predicate(*user_a, *user_b));
    CHECK(flat::same_expression(*user_a, *user_a->Copy()));
  }

  SECTION("mutated scalar function callback fails comparison")
  {
    auto const fn_a = bind_expr(con, "length(s)");
    auto fn_b       = fn_a->Copy();
    auto const noop = [](DataChunk&, ExpressionState&, Vector&) {};
    fn_b->Cast<BoundFunctionExpression>().FunctionMutable().SetFunctionCallback(
      static_cast<void (*)(DataChunk&, ExpressionState&, Vector&)>(noop));
    REQUIRE(fn_a->Equals(*fn_b));
    CHECK_FALSE(flat::same_expression(*fn_a, *fn_b));

    auto const lt =
      BoundComparisonExpression::Create(ExpressionType::COMPARE_LESSTHAN,
                                        int_col(0, 0),
                                        make_uniq<BoundConstantExpression>(Value::INTEGER(40)));
    auto gt =
      BoundComparisonExpression::Create(ExpressionType::COMPARE_GREATERTHAN,
                                        make_uniq<BoundConstantExpression>(Value::INTEGER(40)),
                                        int_col(0, 0));
    CHECK(flat::same_predicate(*lt, *gt));
    gt->Cast<BoundFunctionExpression>().FunctionMutable().SetFunctionCallback(
      static_cast<void (*)(DataChunk&, ExpressionState&, Vector&)>(noop));
    CHECK_FALSE(flat::same_predicate(*lt, *gt));
  }

  SECTION("unvetted regexp FunctionData fails closed")
  {
    auto const dot_nl  = bind_expr(con, "regexp_matches(s, 'a.b', 's')");
    auto const dot_nl2 = bind_expr(con, "regexp_matches(s, 'a.b', 's')");
    auto const plain   = bind_expr(con, "regexp_matches(s, 'a.b', '')");
    auto const lit     = bind_expr(con, "regexp_matches(s, 'a.b', 'l')");

    CHECK_FALSE(flat::same_expression(*dot_nl, *dot_nl2));
    CHECK_FALSE(flat::same_expression(*dot_nl, *plain));
    CHECK_FALSE(flat::same_expression(*lit, *plain));
  }

  SECTION("non-allow-listed expression classes fail closed")
  {
    auto const param_a = make_uniq<BoundParameterExpression>("1");
    auto const param_b = make_uniq<BoundParameterExpression>("1");
    CHECK_FALSE(flat::same_expression(*param_a, *param_b));

    auto const subq_a = make_uniq<BoundSubqueryExpression>(LogicalType::BOOLEAN);
    auto const subq_b = make_uniq<BoundSubqueryExpression>(LogicalType::BOOLEAN);
    CHECK_FALSE(flat::same_expression(*subq_a, *subq_b));

    auto const def_a = make_uniq<BoundDefaultExpression>(LogicalType::INTEGER);
    auto const def_b = make_uniq<BoundDefaultExpression>(LogicalType::INTEGER);
    CHECK_FALSE(flat::same_expression(*def_a, *def_b));
  }
}
