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
#include <duckdb/main/config.hpp>
#include <duckdb/parser/parsed_data/create_scalar_function_info.hpp>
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
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/operator/logical_projection.hpp>
#include <duckdb/planner/planner.hpp>

#include <algorithm>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>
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
 * @return Bound `COMPARE_EQUAL` expression comparing @p lhs with @p value.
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
 * @brief Build a throwing comparison testing whether `TINYINT`-cast @p col exceeds @p value.
 *
 * @param col   Bound integer column expression narrowed via @c throwing_cast.
 * @param value `TINYINT` constant compared against the cast result.
 * @return Bound @c ExpressionType::COMPARE_GREATERTHAN expression whose left operand can throw.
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
 * @param swapped When @c true, emits @p b before @p a; otherwise emits @p a before @p b.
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

struct flat_tree_fixture {
  DuckDB db{nullptr};
  Connection con{db};

  void exec(std::string const& sql)
  {
    INFO(sql);
    REQUIRE_FALSE(con.Query(sql)->HasError());
  }

  /// Parse and bind a single SQL projection expression against table `t` without running DuckDB's
  /// optimizer.
  unique_ptr<Expression> bind_expr(std::string const& expr_sql)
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
};

}  // namespace

TEST_CASE_METHOD(flat_tree_fixture,
                 "flat equality requires same operand order when a condition can throw",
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
    CHECK_FALSE(flat::same_predicate(*con.context, *ab, *ba));
    CHECK(flat::same_expression(*ab, *throwing_conj(conj_type, false)));
    CHECK(flat::same_predicate(*con.context, *ab, *throwing_conj(conj_type, false)));
  }

  SECTION("nested under NOT and another conjunction")
  {
    auto const nested_ab = negate(throwing_conj(conj_type, false));
    auto const nested_ba = negate(throwing_conj(conj_type, true));
    REQUIRE(nested_ab->Equals(*nested_ba));
    CHECK_FALSE(flat::same_expression(*nested_ab, *nested_ba));
    CHECK_FALSE(flat::same_predicate(*con.context, *nested_ab, *nested_ba));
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
    CHECK_FALSE(flat::same_predicate(*con.context, *wrapped_ab, *wrapped_ba));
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
    CHECK_FALSE(flat::same_predicate(*con.context, *ab, *ba));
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
    CHECK_FALSE(flat::same_predicate(*con.context, *lam_ab, *lam_ba));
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

TEST_CASE_METHOD(flat_tree_fixture,
                 "flat equality checks operand order inside bound SQL lambda bodies",
                 "[flat_tree][planner]")
{
  exec("CREATE TABLE t (x INTEGER, y INTEGER)");

  auto const op_sql = GENERATE(std::string{"OR"}, std::string{"AND"});
  CAPTURE(op_sql);

  auto const throw_ab =
    bind_expr("len(list_filter([x], lambda v: v = 1 " + op_sql + " CAST(v AS TINYINT) > 0)) > 0");
  auto const throw_ab2 =
    bind_expr("len(list_filter([x], lambda v: v = 1 " + op_sql + " CAST(v AS TINYINT) > 0)) > 0");
  auto const throw_ba =
    bind_expr("len(list_filter([x], lambda v: CAST(v AS TINYINT) > 0 " + op_sql + " v = 1)) > 0");
  REQUIRE(throw_ab->CanThrow());
  REQUIRE(throw_ab->Equals(*throw_ba));
  CHECK_FALSE(flat::same_expression(*throw_ab, *throw_ba));
  CHECK_FALSE(flat::same_predicate(*con.context, *throw_ab, *throw_ba));
  CHECK(flat::same_expression(*throw_ab, *throw_ab2));
  CHECK(flat::same_predicate(*con.context, *throw_ab, *throw_ab2));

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
  CHECK(flat::same_predicate(*con.context, *safe_ab, *safe_ba));
}

TEST_CASE_METHOD(flat_tree_fixture,
                 "flat equality keeps safe conditions unaffected across operand order",
                 "[flat_tree][planner]")
{
  auto const conj_type = GENERATE(ExpressionType::CONJUNCTION_OR, ExpressionType::CONJUNCTION_AND);
  CAPTURE(conj_type);

  auto const ab = safe_conj(conj_type, false);
  auto const ba = safe_conj(conj_type, true);
  REQUIRE_FALSE(ab->CanThrow());
  REQUIRE(ab->Equals(*ba));
  CHECK(flat::same_expression(*ab, *ba));
  CHECK(flat::same_predicate(*con.context, *ab, *ba));

  auto const nested_ab = negate(safe_conj(conj_type, false));
  auto const nested_ba = negate(safe_conj(conj_type, true));
  CHECK(flat::same_expression(*nested_ab, *nested_ba));
  CHECK(flat::same_predicate(*con.context, *nested_ab, *nested_ba));
}

TEST_CASE_METHOD(flat_tree_fixture,
                 "flat same_predicate still pairs a swapped comparison with a throwing operand",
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
  CHECK(flat::same_predicate(*con.context, *fx_eq_y, *y_eq_fx));

  auto const fx_lt_y =
    BoundComparisonExpression::Create(ExpressionType::COMPARE_LESSTHAN, make_fx(), make_y());
  auto const y_gt_fx =
    BoundComparisonExpression::Create(ExpressionType::COMPARE_GREATERTHAN, make_y(), make_fx());
  CHECK_FALSE(flat::same_expression(*fx_lt_y, *y_gt_fx));
  CHECK(flat::same_predicate(*con.context, *fx_lt_y, *y_gt_fx));

  // A swapped comparison still enforces operand order inside a throwing conjunction operand.
  auto const or_eq_b =
    BoundComparisonExpression::Create(ExpressionType::COMPARE_EQUAL,
                                      throwing_conj(ExpressionType::CONJUNCTION_OR, false),
                                      bool_col(0, 2));
  auto const b_eq_swapped_or =
    BoundComparisonExpression::Create(ExpressionType::COMPARE_EQUAL,
                                      bool_col(0, 2),
                                      throwing_conj(ExpressionType::CONJUNCTION_OR, true));
  CHECK_FALSE(flat::same_predicate(*con.context, *or_eq_b, *b_eq_swapped_or));

  auto const b_eq_same_or =
    BoundComparisonExpression::Create(ExpressionType::COMPARE_EQUAL,
                                      bool_col(0, 2),
                                      throwing_conj(ExpressionType::CONJUNCTION_OR, false));
  CHECK(flat::same_predicate(*con.context, *or_eq_b, *b_eq_same_or));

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
  CHECK_FALSE(
    flat::same_predicate(*con.context, *safe_or_eq_throwing, *throwing_eq_swapped_safe_or));
  CHECK(flat::same_predicate(*con.context, *safe_or_eq_throwing, *throwing_eq_same_safe_or));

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
  CHECK(flat::same_predicate(*con.context, *x_gt_pos_zero, *pos_zero_lt_x));
  CHECK_FALSE(flat::same_predicate(*con.context, *x_gt_pos_zero, *neg_zero_lt_x));
  CHECK(flat::same_predicate(*con.context, *x_gt_neg_zero, *neg_zero_lt_x));
}

TEST_CASE_METHOD(flat_tree_fixture,
                 "flat optional_filters_covered requires same operand order when a filter can "
                 "throw",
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

  CHECK_FALSE(flat::optional_filters_covered(*con.context, supplier, 0, user_swapped, 1));
  CHECK(flat::optional_filters_covered(*con.context, supplier, 0, user_same, 1));

  auto const safe_supplier =
    make_leaf_tree(0, wrap(0, safe_conj(or_type, bound_ref(), bound_ref(), false)));
  auto const safe_user =
    make_leaf_tree(1, wrap(1, safe_conj(or_type, bound_ref(), bound_ref(), true)));
  CHECK(flat::optional_filters_covered(*con.context, safe_supplier, 0, safe_user, 1));

  CHECK(flat::can_throw(*supplier.leaves[0].optional_filters[0]));
  CHECK_FALSE(flat::can_throw(*safe_supplier.leaves[0].optional_filters[0]));
}

TEST_CASE_METHOD(flat_tree_fixture,
                 "flat match_predicates and same_predicates accept borrowed and owned ranges",
                 "[flat_tree][planner]")
{
  auto subset_expr = throwing_conj(ExpressionType::CONJUNCTION_OR, false);
  std::vector<Expression const*> borrowed_subset{subset_expr.get()};

  std::vector<unique_ptr<Expression>> same_superset;
  same_superset.push_back(eq_const(int_col(0, 2), 9));
  same_superset.push_back(throwing_conj(ExpressionType::CONJUNCTION_OR, false));
  auto const matched = flat::match_predicates(*con.context, borrowed_subset, same_superset);
  REQUIRE(matched.has_value());
  CHECK(*matched == std::vector<bool>{false, true});
  CHECK_FALSE(flat::same_predicates(*con.context, borrowed_subset, same_superset));

  std::vector<unique_ptr<Expression>> exact_match;
  exact_match.push_back(throwing_conj(ExpressionType::CONJUNCTION_OR, false));
  CHECK(flat::same_predicates(*con.context, borrowed_subset, exact_match));

  std::vector<unique_ptr<Expression>> swapped_superset;
  swapped_superset.push_back(throwing_conj(ExpressionType::CONJUNCTION_OR, true));
  CHECK_FALSE(flat::match_predicates(*con.context, borrowed_subset, swapped_superset).has_value());
  CHECK_FALSE(flat::same_predicates(*con.context, borrowed_subset, swapped_superset));
}

TEST_CASE_METHOD(
  flat_tree_fixture,
  "flat equality distinguishes STRUCT and UNION field-name casing and string collations",
  "[flat_tree][planner]")
{
  exec("CREATE TABLE t (x INTEGER, y INTEGER, s VARCHAR, d DOUBLE)");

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
    // UNION member-name casing (union_value matches on identical case; CAST to UNION carries
    // file-local UnionMemberBoundCastData whose child member casts are opaque and fail closed).
    {"union_value different case", "union_value(A := x)", "union_value(a := x)", false},
    {"union_value identical case", "union_value(A := x)", "union_value(A := x)", true},
    {"CAST to UNION different case",
     "CAST(x AS UNION(A INTEGER, B VARCHAR))",
     "CAST(x AS UNION(a INTEGER, B VARCHAR))",
     false},
    {"CAST to UNION opaque cast data fails closed",
     "CAST(x AS UNION(A INTEGER, B VARCHAR))",
     "CAST(x AS UNION(A INTEGER, B VARCHAR))",
     false},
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

  auto const lhs = bind_expr(tc.lhs_sql);
  auto const rhs = bind_expr(tc.rhs_sql);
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
    flat_tree_fixture f;
    f.exec("CREATE TABLE t (x INTEGER, y INTEGER, d DOUBLE, f FLOAT)");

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

    auto const lhs = f.bind_expr(tc.lhs_sql);
    auto const rhs = f.bind_expr(tc.rhs_sql);
    CHECK(flat::same_expression(*lhs, *rhs) == tc.expected);
    CHECK(flat::same_expression(*rhs, *lhs) == tc.expected);
  }

  SECTION("non-NULL VARIANT constant fails closed")
  {
    flat_tree_fixture f;
    auto variant_res = f.con.Query("SELECT 1::VARIANT");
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

TEST_CASE_METHOD(
  flat_tree_fixture,
  "flat equality fails closed on unvetted FunctionData and unknown expression classes",
  "[flat_tree][planner]")
{
  exec("CREATE TABLE t (x INTEGER, y INTEGER, s VARCHAR)");

  SECTION("getvariable folds in SQL and unfolded GetVariableBindData fails closed")
  {
    exec("SET VARIABLE v = 0e0");
    auto const pos_a = bind_expr("getvariable('v')");
    auto const pos_b = bind_expr("getvariable('v')");
    exec("SET VARIABLE v = -0e0");
    auto const neg = bind_expr("getvariable('v')");

    CHECK_FALSE(flat::same_expression(*pos_a, *neg));
    CHECK(flat::same_expression(*pos_a, *pos_b));

    // Directly exercise `GetVariableBindData` attached as non-null `BindInfo()` without running
    // `BindGetVariableExpression` constant folding.
    auto const make_unfolded_getvariable = [this](char const* name) {
      vector<unique_ptr<Expression>> args;
      args.push_back(make_uniq<BoundConstantExpression>(Value(name)));
      BoundScalarFunction fn(GetVariableFun::GetFunction());
      BindScalarFunctionInput input(*con.context, fn, args);
      auto bind_info = fn.GetBindCallback()(input);
      return make_uniq<BoundFunctionExpression>(
        std::move(fn), std::move(args), std::move(bind_info));
    };
    exec("SET VARIABLE v = 0e0");
    auto const unfolded_pos_a = make_unfolded_getvariable("v");
    auto const unfolded_pos_b = make_unfolded_getvariable("v");
    exec("SET VARIABLE v = -0e0");
    auto const unfolded_neg = make_unfolded_getvariable("v");

    REQUIRE(unfolded_pos_a->BindInfo() != nullptr);
    REQUIRE(unfolded_pos_a->Equals(*unfolded_neg));
    CHECK_FALSE(flat::same_expression(*unfolded_pos_a, *unfolded_neg));
    CHECK_FALSE(flat::same_expression(*unfolded_pos_a, *unfolded_pos_b));
  }

  SECTION("constant_or_null fails closed except for non-NULL BOOLEAN")
  {
    auto const pos_a = bind_expr("constant_or_null(0e0, x)");
    auto const pos_b = bind_expr("constant_or_null(0e0, x)");
    auto const neg   = bind_expr("constant_or_null(-0e0, x)");
    REQUIRE(pos_a->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION);
    CHECK_FALSE(flat::same_expression(*pos_a, *neg));
    CHECK_FALSE(flat::same_expression(*pos_a, *pos_b));

    auto const int_a = bind_expr("constant_or_null(1, x)");
    auto const int_b = bind_expr("constant_or_null(1, x)");
    REQUIRE(int_a->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION);
    CHECK_FALSE(flat::same_expression(*int_a, *int_b));

    auto const true_a  = bind_expr("constant_or_null(true, x)");
    auto const true_b  = bind_expr("constant_or_null(true, x)");
    auto const false_a = bind_expr("constant_or_null(false, x)");
    REQUIRE(true_a->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION);
    CHECK(flat::same_expression(*true_a, *true_b));
    CHECK_FALSE(flat::same_expression(*true_a, *false_a));
  }

  SECTION("other unvetted FunctionData subclasses fail closed")
  {
    auto const setting_a = bind_expr("current_setting('threads')");
    auto const setting_b = bind_expr("current_setting('threads')");
    CHECK_FALSE(flat::same_expression(*setting_a, *setting_b));

    auto const keys_upper = bind_expr("struct_keys({'A': x})");
    auto const keys_lower = bind_expr("struct_keys({'a': x})");
    auto const keys_same  = bind_expr("struct_keys({'A': x})");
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
    CHECK(flat::same_predicate(*con.context, *catalog_cmp, *synthetic_cmp));

    // Non-built-in schemas must match strictly.
    auto user_a = synthetic_cmp->Copy();
    auto user_b = synthetic_cmp->Copy();
    user_a->Cast<BoundFunctionExpression>().FunctionMutable().SetQualifiedName(
      QualifiedName("memory", "s1", "<="));
    user_b->Cast<BoundFunctionExpression>().FunctionMutable().SetQualifiedName(
      QualifiedName("memory", "s2", "<="));
    CHECK_FALSE(flat::same_expression(*user_a, *user_b));
    CHECK_FALSE(flat::same_predicate(*con.context, *user_a, *user_b));
    CHECK(flat::same_expression(*user_a, *user_a->Copy()));
  }

  SECTION("mutated scalar function callback fails comparison")
  {
    auto const fn_a = bind_expr("length(s)");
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
    CHECK(flat::same_predicate(*con.context, *lt, *gt));
    gt->Cast<BoundFunctionExpression>().FunctionMutable().SetFunctionCallback(
      static_cast<void (*)(DataChunk&, ExpressionState&, Vector&)>(noop));
    CHECK_FALSE(flat::same_predicate(*con.context, *lt, *gt));
  }

  SECTION("deserialized system.main flipped comparisons validate against the host catalog")
  {
    unique_ptr<Expression> lt_host;
    unique_ptr<Expression> gt_host;
    con.context->RunFunctionInTransaction([&] {
      Parser parser(*con.context);
      parser.ParseQuery("SELECT x < y, y > x FROM t");
      REQUIRE(parser.statements.size() == 1);
      Planner planner(*con.context);
      planner.CreatePlan(std::move(parser.statements[0]));
      auto const plan_copy = planner.plan->Copy(*con.context);
      auto& proj           = plan_copy->Cast<LogicalProjection>();
      REQUIRE(proj.expressions.size() == 2);
      lt_host = proj.expressions[0]->Copy();
      gt_host = proj.expressions[1]->Copy();
    });

    REQUIRE(lt_host->Cast<BoundFunctionExpression>().Function().GetCatalogName() == "system");
    REQUIRE(gt_host->Cast<BoundFunctionExpression>().Function().GetCatalogName() == "system");
    CHECK(flat::same_predicate(*con.context, *lt_host, *gt_host));

    // A synthetic comparison (with ANY arguments and empty scope) matches a host-deserialized
    // comparison (with concrete INTEGER arguments and system.main scope) in both directions.
    auto const& lt_children = lt_host->Cast<BoundFunctionExpression>().GetChildren();
    auto const lt_synth     = BoundComparisonExpression::Create(
      ExpressionType::COMPARE_LESSTHAN, lt_children[0]->Copy(), lt_children[1]->Copy());
    auto const gt_synth = BoundComparisonExpression::Create(
      ExpressionType::COMPARE_GREATERTHAN, lt_children[1]->Copy(), lt_children[0]->Copy());
    CHECK(flat::same_predicate(*con.context, *lt_host, *lt_synth));
    CHECK(flat::same_predicate(*con.context, *lt_host, *gt_synth));

    // Mutating a system.main comparison's callback must fail closed even though local fallback
    // exists for empty-scope synthetic comparisons.
    auto gt_mutated = gt_host->Copy();
    auto const noop = [](DataChunk&, ExpressionState&, Vector&) {};
    gt_mutated->Cast<BoundFunctionExpression>().FunctionMutable().SetFunctionCallback(
      static_cast<void (*)(DataChunk&, ExpressionState&, Vector&)>(noop));
    CHECK_FALSE(flat::same_predicate(*con.context, *lt_host, *gt_mutated));
  }

  SECTION("unvetted regexp FunctionData fails closed")
  {
    auto const dot_nl  = bind_expr("regexp_matches(s, 'a.b', 's')");
    auto const dot_nl2 = bind_expr("regexp_matches(s, 'a.b', 's')");
    auto const plain   = bind_expr("regexp_matches(s, 'a.b', '')");
    auto const lit     = bind_expr("regexp_matches(s, 'a.b', 'l')");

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

TEST_CASE_METHOD(
  flat_tree_fixture,
  "flat can_throw_after_expression_rewrite discounts foldable constants and simplified "
  "cast comparisons",
  "[flat_tree][planner]")
{
  exec("CREATE TABLE t (x INTEGER, d DATE, ts TIMESTAMP)");

  // Unfolded DATE literals, DATE + INTERVAL, and finite DATE < DATE + INTERVAL comparisons
  // simplify via DuckDB's ConstantFoldingRule and ComparisonSimplificationRule in pre-optimizer
  // plans. Static flat::can_throw stays conservative because post-optimizer plans will not run
  // ExpressionRewriter again. Non-invertible comparisons (infinite timestamp, narrowing column
  // cast, or failing constant cast) remain throwing under both checks.
  auto const date_filter = bind_expr("d >= DATE '1994-06-01'");
  auto const date_range  = bind_expr("d < DATE '1994-01-01' + INTERVAL '1' YEAR");
  auto const ts_range    = bind_expr("ts < DATE '1994-01-01' + INTERVAL '1' YEAR");
  auto const safe_case =
    bind_expr("CASE WHEN false THEN CAST('not-a-date' AS DATE) ELSE DATE '1994-06-01' END");
  auto const inf_ts_cmp     = bind_expr("d < TIMESTAMP 'infinity'");
  auto const bad_const_cast = bind_expr("d >= CAST('not-a-date' AS DATE)");
  auto const bad_int_cast   = bind_expr("x > CAST(200 AS TINYINT)");
  auto const bad_col_cast   = bind_expr("CAST(x AS TINYINT) > 0");
  auto const bad_col_case =
    bind_expr("CASE WHEN x > 0 THEN CAST('not-a-date' AS DATE) ELSE DATE '1994-06-01' END");

  CHECK(flat::can_throw(*date_filter));
  CHECK(flat::can_throw(*date_range));
  CHECK(flat::can_throw(*ts_range));
  CHECK(flat::can_throw(*safe_case));
  CHECK(flat::can_throw(*inf_ts_cmp));
  CHECK(flat::can_throw(*bad_const_cast));
  CHECK(flat::can_throw(*bad_int_cast));
  CHECK(flat::can_throw(*bad_col_cast));
  CHECK(flat::can_throw(*bad_col_case));

  con.context->RunFunctionInTransaction([&] {
    CHECK_FALSE(flat::can_throw_after_expression_rewrite(*date_filter, *con.context));
    CHECK_FALSE(flat::can_throw_after_expression_rewrite(*date_range, *con.context));
    CHECK_FALSE(flat::can_throw_after_expression_rewrite(*ts_range, *con.context));
    CHECK_FALSE(flat::can_throw_after_expression_rewrite(*safe_case, *con.context));
    CHECK(flat::can_throw_after_expression_rewrite(*inf_ts_cmp, *con.context));
    CHECK(flat::can_throw_after_expression_rewrite(*bad_const_cast, *con.context));
    CHECK(flat::can_throw_after_expression_rewrite(*bad_int_cast, *con.context));
    CHECK(flat::can_throw_after_expression_rewrite(*bad_col_cast, *con.context));
    CHECK(flat::can_throw_after_expression_rewrite(*bad_col_case, *con.context));

    // Hidden FunctionData children (such as optional-filter inner expressions) are not visited by
    // DuckDB's ExpressionRewriter, so they remain conservative even when the inner expression would
    // fold at top level.
    auto const hidden_date =
      ExpressionFilter(CreateOptionalFilterExpression(date_filter->Copy(), LogicalType::DATE))
        .ToExpression(*flat::column(LogicalType::DATE, flat::canonical(0, 0)));
    CHECK(flat::can_throw_after_expression_rewrite(*hidden_date, *con.context));

    // When EXPRESSION_REWRITER is disabled, DuckDB will not simplify the casts, so
    // can_throw_after_expression_rewrite stays conservative.
    auto& disabled      = DBConfig::GetConfig(*con.context).options.disabled_optimizers;
    auto const original = disabled;
    disabled.insert(OptimizerType::EXPRESSION_REWRITER);
    CHECK(flat::can_throw_after_expression_rewrite(*date_filter, *con.context));
    CHECK(flat::can_throw_after_expression_rewrite(*date_range, *con.context));
    disabled = original;
  });
}

TEST_CASE("flat equality_is_identity classifies identity-preserving SQL types",
          "[flat_tree][planner]")
{
  CHECK(flat::equality_is_identity(LogicalType::BOOLEAN));
  CHECK(flat::equality_is_identity(LogicalType::INTEGER));
  CHECK(flat::equality_is_identity(LogicalType::BIGINT));
  CHECK(flat::equality_is_identity(LogicalType::DECIMAL(15, 2)));
  CHECK(flat::equality_is_identity(LogicalType::DATE));
  CHECK(flat::equality_is_identity(LogicalType::TIMESTAMP_TZ));
  CHECK(flat::equality_is_identity(LogicalType::UUID));
  CHECK(flat::equality_is_identity(LogicalType::VARCHAR));

  CHECK_FALSE(flat::equality_is_identity(LogicalType::FLOAT));
  CHECK_FALSE(flat::equality_is_identity(LogicalType::DOUBLE));
  CHECK_FALSE(flat::equality_is_identity(LogicalType::INTERVAL));
  CHECK_FALSE(flat::equality_is_identity(LogicalType::TIME_TZ));
  CHECK_FALSE(flat::equality_is_identity(LogicalType::VARCHAR_COLLATION("NOCASE")));
  CHECK_FALSE(flat::equality_is_identity(LogicalType::LIST(LogicalType::INTEGER)));
  CHECK_FALSE(flat::equality_is_identity(LogicalType::STRUCT({{"a", LogicalType::INTEGER}})));
}

TEST_CASE_METHOD(flat_tree_fixture,
                 "flat match_predicates pairs reversed wide comparisons and rejects malformed ones",
                 "[flat_tree][planner]")
{
  // Pair 128 distinct equalities against their exact reverse.
  constexpr std::size_t n = 128;
  std::vector<unique_ptr<Expression>> forward;
  std::vector<unique_ptr<Expression>> reversed;
  forward.reserve(n);
  reversed.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    forward.push_back(
      BoundComparisonExpression::Create(ExpressionType::COMPARE_EQUAL,
                                        int_col(0, i),
                                        make_uniq<BoundConstantExpression>(Value::INTEGER(101))));
  }
  for (std::size_t i = n; i-- > 0;) {
    reversed.push_back(forward[i]->Copy());
  }

  auto const matched = flat::match_predicates(*con.context, forward, reversed);
  REQUIRE(matched.has_value());
  REQUIRE(matched->size() == n);
  CHECK(std::ranges::all_of(*matched, std::identity{}));
  CHECK(flat::same_predicates(*con.context, forward, reversed));

  // Reversed flipped comparisons match, while a missing predicate or unmatched duplicate fails.
  std::vector<unique_ptr<Expression>> flipped_reversed;
  flipped_reversed.reserve(n);
  for (std::size_t i = n; i-- > 0;) {
    flipped_reversed.push_back(
      BoundComparisonExpression::Create(ExpressionType::COMPARE_EQUAL,
                                        make_uniq<BoundConstantExpression>(Value::INTEGER(101)),
                                        int_col(0, i)));
  }
  CHECK(flat::same_predicates(*con.context, forward, flipped_reversed));

  std::vector<unique_ptr<Expression>> missing;
  missing.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    missing.push_back(i == n - 1 ? BoundComparisonExpression::Create(
                                     ExpressionType::COMPARE_EQUAL,
                                     int_col(0, i),
                                     make_uniq<BoundConstantExpression>(Value::INTEGER(102)))
                                 : forward[i]->Copy());
  }
  CHECK_FALSE(flat::match_predicates(*con.context, forward, missing).has_value());

  std::vector<unique_ptr<Expression>> dup_subset;
  dup_subset.push_back(forward[0]->Copy());
  dup_subset.push_back(forward[0]->Copy());
  CHECK_FALSE(flat::match_predicates(*con.context, dup_subset, reversed).has_value());

  // Malformed comparisons (missing child or wrong argument count) fail closed without crashing.
  auto const good_lt = BoundComparisonExpression::Create(
    ExpressionType::COMPARE_LESSTHAN, int_col(0, 0), int_col(0, 1));
  auto bad_gt = BoundComparisonExpression::Create(
    ExpressionType::COMPARE_GREATERTHAN, int_col(0, 1), int_col(0, 0));
  bad_gt->Cast<BoundFunctionExpression>().GetChildrenMutable()[1].reset();
  CHECK_FALSE(flat::same_predicate(*con.context, *good_lt, *bad_gt));

  auto short_gt = BoundComparisonExpression::Create(
    ExpressionType::COMPARE_GREATERTHAN, int_col(0, 1), int_col(0, 0));
  short_gt->Cast<BoundFunctionExpression>().GetChildrenMutable().pop_back();
  CHECK_FALSE(flat::same_predicate(*con.context, *good_lt, *short_gt));
}

TEST_CASE("flat column_equality requires exact matching types and null bind info",
          "[flat_tree][planner]")
{
  auto const plain =
    BoundComparisonExpression::Create(ExpressionType::COMPARE_EQUAL, int_col(0, 1), int_col(2, 3));
  auto const matched = flat::column_equality(*plain);
  REQUIRE(matched.has_value());
  CHECK(matched->lhs == flat::canonical(0, 1));
  CHECK(matched->rhs == flat::canonical(2, 3));
  CHECK(flat::same_exact_type(matched->type, LogicalType::INTEGER));

  // Different VARCHAR collations compare equal under DuckDB's LogicalType::operator== but must be
  // rejected by column_equality.
  auto const diff_collation = BoundComparisonExpression::Create(
    ExpressionType::COMPARE_EQUAL,
    flat::column(LogicalType::VARCHAR, flat::canonical(0, 0)),
    flat::column(LogicalType::VARCHAR_COLLATION("NOCASE"), flat::canonical(1, 0)));
  CHECK_FALSE(flat::column_equality(*diff_collation).has_value());

  // Different STRUCT field-name casing must also be rejected.
  auto const upper_struct = LogicalType::STRUCT({{"A", LogicalType::INTEGER}});
  auto const lower_struct = LogicalType::STRUCT({{"a", LogicalType::INTEGER}});
  auto const diff_struct =
    BoundComparisonExpression::Create(ExpressionType::COMPARE_EQUAL,
                                      flat::column(upper_struct, flat::canonical(0, 0)),
                                      flat::column(lower_struct, flat::canonical(1, 0)));
  CHECK_FALSE(flat::column_equality(*diff_struct).has_value());

  // A comparison carrying non-null BindInfo is rejected.
  struct dummy_bind_data : FunctionData {
    unique_ptr<FunctionData> Copy() const override { return make_uniq<dummy_bind_data>(); }
    bool Equals(FunctionData const&) const override { return true; }
  };
  auto const& plain_fn = plain->Cast<BoundFunctionExpression>();
  duckdb::vector<unique_ptr<Expression>> cmp_children;
  cmp_children.push_back(int_col(0, 1));
  cmp_children.push_back(int_col(2, 3));
  auto const with_bind_info = make_uniq<BoundFunctionExpression>(
    plain_fn.Function(), std::move(cmp_children), make_uniq<dummy_bind_data>(), true);
  CHECK_FALSE(flat::column_equality(*with_bind_info).has_value());
}

namespace {

struct tagged_custom_cast_data final : BoundCastData {
  explicit tagged_custom_cast_data(int tag_p) : tag(tag_p) {}
  int tag;
  unique_ptr<BoundCastData> Copy() const override
  {
    return make_uniq<tagged_custom_cast_data>(tag);
  }
};

BoundCastInfo bind_tagged_custom_cast(BindCastInput&, LogicalType const&, LogicalType const&)
{
  static int next_tag = 0;
  auto const fn       = +[](Vector&, Vector& result, idx_t count, CastParameters& params) {
    auto const& data = params.cast_data->Cast<tagged_custom_cast_data>();
    auto const text  = std::to_string(data.tag);
    for (idx_t i = 0; i < count; ++i) {
      result.SetValue(i, Value(text));
    }
    return true;
  };
  BoundCastInfo info(fn, make_uniq<tagged_custom_cast_data>(++next_tag));
  info.SetStability(FunctionStability::CONSISTENT);
  return info;
}

struct local_state_cast_tag final : FunctionLocalState {
  explicit local_state_cast_tag(int value_p) : value(value_p) {}
  int value;
};

template <int Tag>
unique_ptr<FunctionLocalState> init_local_state_cast(CastLocalStateParameters&)
{
  return make_uniq<local_state_cast_tag>(Tag);
}

bool run_local_state_cast(Vector&, Vector& result, idx_t count, CastParameters& params)
{
  auto const text = std::to_string(params.local_state->Cast<local_state_cast_tag>().value);
  for (idx_t i = 0; i < count; ++i) {
    result.SetValue(i, Value(text));
  }
  return true;
}

template <int Tag>
void register_local_state_cast_fn(ClientContext& context, char const* name)
{
  ScalarFunction fn(Identifier(name), {LogicalType::DOUBLE}, LogicalType::VARCHAR, nullptr);
  fn.SetBindExpressionCallback([](FunctionBindExpressionInput& input) {
    BoundCastInfo info(run_local_state_cast, nullptr, init_local_state_cast<Tag>);
    info.SetStability(FunctionStability::CONSISTENT);
    return BoundCastExpression::Create(
      std::move(input.children[0]), LogicalType::VARCHAR, std::move(info));
  });
  CreateScalarFunctionInfo info(std::move(fn));
  context.RegisterFunction(info);
}

template <int Tag>
BoundCastInfo bind_local_state_null_data_cast(BindCastInput&,
                                              LogicalType const&,
                                              LogicalType const&)
{
  BoundCastInfo info(run_local_state_cast, nullptr, init_local_state_cast<Tag>);
  info.SetStability(FunctionStability::CONSISTENT);
  return info;
}

}  // namespace

TEST_CASE("flat same_expression rejects custom nested casts with opaque BoundCastData",
          "[flat_tree][planner]")
{
  // Built-in nested-to-VARCHAR cast (public StructBoundCastData with null child cast data) and
  // ENUM-to-VARCHAR cast (null cast data) still match.
  {
    flat_tree_fixture f;
    f.exec("CREATE TYPE mood AS ENUM ('ok', 'bad')");
    f.exec("CREATE TABLE t (x INTEGER, m mood)");

    auto const s1 = f.bind_expr("CAST({'A': x} AS VARCHAR)");
    auto const s2 = f.bind_expr("CAST({'A': x} AS VARCHAR)");
    CHECK(flat::same_expression(*s1, *s2));

    auto const e1 = f.bind_expr("CAST(m AS VARCHAR)");
    auto const e2 = f.bind_expr("CAST(m AS VARCHAR)");
    CHECK(flat::same_expression(*e1, *e2));
  }

  // Custom registered cast on STRUCT carrying opaque BoundCastData (no statistics callback) fails
  // closed even when marked FunctionStability::CONSISTENT.
  {
    flat_tree_fixture f;
    f.exec("CREATE TABLE t (x INTEGER)");

    auto const struct_type = LogicalType::STRUCT({{"a", LogicalType::INTEGER}});
    DBConfig::GetConfig(*f.con.context)
      .GetCastFunctions()
      .RegisterCastFunction(struct_type, LogicalType::VARCHAR, bind_tagged_custom_cast);

    auto const c1 = f.bind_expr("CAST({'a': x} AS VARCHAR)");
    auto const c2 = f.bind_expr("CAST({'a': x} AS VARCHAR)");
    CHECK_FALSE(flat::same_expression(*c1, *c2));
  }

  // Custom registered cast on a field type (INTEGER -> VARCHAR) inside a built-in nested-to-VARCHAR
  // cast (STRUCT / LIST) must also fail closed rather than inheriting parent trust.
  {
    flat_tree_fixture f;
    f.exec("CREATE TABLE t (x INTEGER)");

    DBConfig::GetConfig(*f.con.context)
      .GetCastFunctions()
      .RegisterCastFunction(LogicalType::INTEGER, LogicalType::VARCHAR, bind_tagged_custom_cast);

    auto const s1 = f.bind_expr("CAST({'a': x} AS VARCHAR)");
    auto const s2 = f.bind_expr("CAST({'a': x} AS VARCHAR)");
    CHECK_FALSE(flat::same_expression(*s1, *s2));

    auto const l1 = f.bind_expr("CAST([x] AS VARCHAR)");
    auto const l2 = f.bind_expr("CAST([x] AS VARCHAR)");
    CHECK_FALSE(flat::same_expression(*l1, *l2));
  }

  // Null-data custom casts that carry a local-state initializer fail closed (both directly and
  // inside nested casts) because BoundCastInfo does not expose initializer callback identity.
  {
    flat_tree_fixture f;
    f.exec("CREATE TABLE t (x INTEGER, d DOUBLE)");
    register_local_state_cast_fn<1>(*f.con.context, "format_one");
    register_local_state_cast_fn<2>(*f.con.context, "format_two");

    auto const one_a = f.bind_expr("format_one(d)");
    auto const one_b = f.bind_expr("format_one(d)");
    auto const two   = f.bind_expr("format_two(d)");
    CHECK_FALSE(flat::same_expression(*one_a, *two));
    CHECK_FALSE(flat::same_expression(*one_a, *one_b));

    DBConfig::GetConfig(*f.con.context)
      .GetCastFunctions()
      .RegisterCastFunction(
        LogicalType::INTEGER, LogicalType::VARCHAR, bind_local_state_null_data_cast<1>);

    auto const s1 = f.bind_expr("CAST({'a': x} AS VARCHAR)");
    auto const s2 = f.bind_expr("CAST({'a': x} AS VARCHAR)");
    CHECK_FALSE(flat::same_expression(*s1, *s2));

    auto const l1 = f.bind_expr("CAST([x] AS VARCHAR)");
    auto const l2 = f.bind_expr("CAST([x] AS VARCHAR)");
    CHECK_FALSE(flat::same_expression(*l1, *l2));
  }
}

TEST_CASE_METHOD(flat_tree_fixture,
                 "flat exact_expression_map deduplicates safely with DuckDB hashing",
                 "[flat_tree][planner]")
{
  exec("CREATE TABLE t (id INTEGER, d DOUBLE)");

  // Unordered conjunctions that match under same_expression hash identically via DuckDB's XOR
  // combination and deduplicate to one map entry.
  {
    auto const lhs = bind_expr("id > 1 AND id < 10");
    auto const rhs = bind_expr("id < 10 AND id > 1");
    REQUIRE(flat::same_expression(*lhs, *rhs));
    flat::exact_expression_map<int> map;
    auto const [first, first_inserted] = map.try_emplace(*lhs, 1);
    REQUIRE(first_inserted);
    auto const [second, second_inserted] = map.try_emplace(*rhs, 2);
    CHECK_FALSE(second_inserted);
    CHECK(second->second == 1);
  }

  // Distinct predicates across doubling widths keep same_expression comparisons linear under
  // DuckDB's ExpressionHashFunction rather than growing quadratically.
  struct counting_equal {
    std::size_t* count;
    bool operator()(const_reference<Expression> lhs, const_reference<Expression> rhs) const
    {
      ++(*count);
      return flat::same_expression_or_identity{}(lhs, rhs);
    }
  };
  std::vector<std::size_t> total_comparisons;
  for (std::size_t const width :
       {std::size_t{64}, std::size_t{128}, std::size_t{256}, std::size_t{512}}) {
    std::vector<unique_ptr<Expression>> masks;
    masks.reserve(width);
    for (std::size_t i = 0; i < width; ++i) {
      masks.push_back(bind_expr("id = " + std::to_string(i)));
    }
    std::size_t comparisons = 0;
    std::unordered_map<const_reference<Expression>,
                       std::size_t,
                       ExpressionHashFunction<Expression>,
                       counting_equal>
      table(0, ExpressionHashFunction<Expression>{}, counting_equal{&comparisons});
    for (std::size_t i = 0; i < width; ++i) {
      auto const [entry, inserted] = table.try_emplace(*masks[i], i);
      REQUIRE(inserted);
      REQUIRE(entry->second == i);
    }
    CHECK(comparisons <= width / 8);

    auto const comparisons_before_hits = comparisons;
    for (std::size_t i = 0; i < width; ++i) {
      auto const copy              = masks[i]->Copy();
      auto const [entry, inserted] = table.try_emplace(*copy, width + i);
      REQUIRE_FALSE(inserted);
      REQUIRE(entry->second == i);
    }
    CHECK(comparisons - comparisons_before_hits == width);
    total_comparisons.push_back(comparisons);
  }
  REQUIRE(total_comparisons.size() == 4);
  for (std::size_t i = 1; i < total_comparisons.size(); ++i) {
    CHECK(total_comparisons[i] <= total_comparisons[i - 1] * 2 + 4);
  }

  // Hash collisions still enforce full same_expression semantics: ambiguous constants (+0.0 vs
  // -0.0), NaNs, STRUCT field casing, and opaque custom casts never merge, while same-address
  // lookups of non-reflexive keys still match.
  {
    DBConfig::GetConfig(*con.context)
      .GetCastFunctions()
      .RegisterCastFunction(LogicalType::INTEGER, LogicalType::VARCHAR, bind_tagged_custom_cast);

    auto const pos_zero = bind_expr("d / '0.0'::DOUBLE");
    auto const neg_zero = bind_expr("d / '-0.0'::DOUBLE");
    auto const pos_copy = pos_zero->Copy();
    auto const nan_a    = bind_expr("d + 'NaN'::DOUBLE");
    auto const nan_b    = bind_expr("d + 'NaN'::DOUBLE");
    auto const upper_s  = bind_expr("{'A': d}");
    auto const lower_s  = bind_expr("{'a': d}");
    auto const custom_a = bind_expr("CAST({'a': id} AS VARCHAR)");
    auto const custom_b = bind_expr("CAST({'a': id} AS VARCHAR)");

    flat::exact_expression_map<int> map;
    CHECK(map.try_emplace(*pos_zero, 1).second);
    CHECK(map.try_emplace(*neg_zero, 2).second);
    auto const [reused, reused_inserted] = map.try_emplace(*pos_copy, 99);
    CHECK_FALSE(reused_inserted);
    CHECK(reused->second == 1);
    CHECK(map.try_emplace(*nan_a, 3).second);
    CHECK(map.try_emplace(*nan_b, 4).second);
    CHECK_FALSE(map.try_emplace(*nan_a, 99).second);
    CHECK(map.try_emplace(*upper_s, 5).second);
    CHECK(map.try_emplace(*lower_s, 6).second);
    CHECK(map.try_emplace(*custom_a, 7).second);
    CHECK(map.try_emplace(*custom_b, 8).second);
    CHECK_FALSE(map.try_emplace(*custom_a, 99).second);
    CHECK(map.size() == 8);
  }
}

TEST_CASE_METHOD(flat_tree_fixture,
                 "flat flatten enforces throw_policy on operators and scan filters",
                 "[flat_tree][planner]")
{
  exec("CREATE TABLE t (x INTEGER, d DATE)");

  auto const plan_unoptimized = [&](std::string const& sql) {
    unique_ptr<LogicalOperator> root;
    con.context->RunFunctionInTransaction([&] {
      Parser parser(*con.context);
      parser.ParseQuery(sql);
      REQUIRE(parser.statements.size() == 1);
      Planner planner(*con.context);
      planner.CreatePlan(std::move(parser.statements[0]));
      REQUIRE(planner.plan);
      root = std::move(planner.plan);
    });
    return root;
  };

  // Pre-optimizer DATE literal filter throws as written, simplifies under ExpressionRewriter.
  {
    auto root = plan_unoptimized("SELECT x FROM t WHERE d >= DATE '1994-06-01'");
    flat::flat_tree tree;
    CHECK_FALSE(flat::flatten(*root, tree, nullptr, flat::throw_policy::reject()));
    tree = {};
    CHECK(flat::flatten(*root, tree, nullptr, flat::throw_policy::ignore()));
    con.context->RunFunctionInTransaction([&] {
      flat::flat_tree rewritten;
      CHECK(flat::flatten(
        *root, rewritten, nullptr, flat::throw_policy::reject_after_rewrite(*con.context)));
    });
  }

  // Narrowing cast throws under both reject and reject_after_rewrite, accepted only under ignore.
  {
    auto root = plan_unoptimized("SELECT x FROM t WHERE CAST(x AS TINYINT) > 0");
    flat::flat_tree tree;
    CHECK_FALSE(flat::flatten(*root, tree, nullptr, flat::throw_policy::reject()));
    con.context->RunFunctionInTransaction([&] {
      flat::flat_tree rewritten;
      CHECK_FALSE(flat::flatten(
        *root, rewritten, nullptr, flat::throw_policy::reject_after_rewrite(*con.context)));
    });
    tree = {};
    CHECK(flat::flatten(*root, tree, nullptr, flat::throw_policy::ignore()));
  }

  // A scan carrying a throwing optional filter must fail under reject (not degrade to opaque).
  {
    auto root = plan_unoptimized("SELECT x FROM t");
    auto* op  = root.get();
    while (op->type != LogicalOperatorType::LOGICAL_GET) {
      REQUIRE(op->children.size() == 1);
      op = op->children[0].get();
    }
    auto& get         = op->Cast<LogicalGet>();
    auto throwing_opt = CreateOptionalFilterExpression(
      throwing_cmp(make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0), 0),
      LogicalType::INTEGER);
    get.table_filters.PushFilter(ProjectionIndex(0),
                                 make_uniq<ExpressionFilter>(std::move(throwing_opt)));

    flat::flat_tree rejected;
    CHECK_FALSE(flat::flatten(get, rejected, nullptr, flat::throw_policy::reject()));
    con.context->RunFunctionInTransaction([&] {
      flat::flat_tree rewritten;
      CHECK_FALSE(flat::flatten(
        get, rewritten, nullptr, flat::throw_policy::reject_after_rewrite(*con.context)));
    });
    flat::flat_tree ignored;
    REQUIRE(flat::flatten(get, ignored, nullptr, flat::throw_policy::ignore()));
    REQUIRE(ignored.leaves.size() == 1);
    CHECK(ignored.leaves[0].kind == flat::leaf_kind::scan);
  }
}
