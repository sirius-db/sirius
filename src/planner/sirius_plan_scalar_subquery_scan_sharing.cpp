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

#include "planner/sirius_plan_scalar_subquery_scan_sharing.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/hash.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/optimizer/column_binding_replacer.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/table_filter_functions.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_cteref.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "expression/aggregate_id.hpp"
#include "log/logging.hpp"
#include "planner/sirius_plan_flat_tree.hpp"
#include "planner/sirius_plan_rewrite_utils.hpp"

#include <algorithm>
#include <concepts>
#include <map>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sirius::planner {

namespace {

using duckdb::ColumnBinding;
using duckdb::Expression;
using duckdb::ExpressionClass;
using duckdb::ExpressionType;
using duckdb::LogicalOperator;
using duckdb::LogicalOperatorType;
using duckdb::LogicalType;
using duckdb::ProjectionIndex;
using duckdb::TableIndex;
using duckdb::unique_ptr;
using namespace sirius::planner::flat;     // NOLINT(google-build-using-namespace)
using namespace sirius::planner::rewrite;  // NOLINT(google-build-using-namespace)

constexpr std::string_view shared_rows_prefix = "__sirius_shared_scan_";

// ---------------------------------------------------------------------------------------------
// Matching: which subqueries share the outer scan's rows, and what their aggregates read
// ---------------------------------------------------------------------------------------------

/**
 * @brief A subquery the rewrite shares a scan with, as `match_shareable_subquery` decides it
 *
 * The mechanism (`share_rows`) builds the plan from this alone. Expressions read the outer scan's
 * base-table columns as `canonical(0, column)`.
 */
struct shareable_subquery {
  std::size_t outer_child             = 0;  ///< The join child that holds the outer scan's rows
  duckdb::LogicalAggregate* aggregate = nullptr;  ///< The subquery's ungrouped aggregate
  std::vector<std::vector<unique_ptr<Expression>>>
    arguments;  ///< Per aggregate expression, its arguments over the outer scan's rows
  std::vector<unique_ptr<Expression>>
    added_conditions;  ///< The subquery's added conditions, which become `FILTER` clauses
};

/**
 * @brief Whether @p expression is an aggregate the rewrite can move into a `FILTER` clause
 *
 * Supported aggregates are a non-DISTINCT `AVG`, `SUM`, `MIN`, `MAX` or `COUNT`, without a FILTER
 * or ORDER BY, over a value the GPU can mask with a FILTER. DuckDB plans `AVG` of a DECIMAL as
 * `sum_no_overflow` and `count_star`, both of which count too.
 *
 * @param expression Aggregate expression to check
 * @return true if @p expression is a supported aggregate
 */
bool supported_aggregate(Expression const& expression)
{
  auto const* const aggregate = plain_aggregate(expression);
  if (!aggregate) { return false; }
  auto const id = from_duckdb_aggregate_name(aggregate->Function().GetName().GetIdentifierName());
  if (!id) { return false; }
  auto const& children = aggregate->GetChildren();
  switch (*id) {
    case aggregate_id::count_star: return children.empty();
    case aggregate_id::count:
    case aggregate_id::sum:
    case aggregate_id::sum_no_overflow:
    case aggregate_id::min:
    case aggregate_id::max:
    case aggregate_id::avg: return children.size() == 1 && !children[0]->GetReturnType().IsNested();
    default: return false;
  }
}

/**
 * @brief Find the ungrouped aggregate below @p op and any projections over it
 *
 * @param op Join child that may hold the subquery
 * @return The ungrouped aggregate, or null when there is none or it computes an unsupported
 * aggregate
 */
duckdb::LogicalAggregate* scalar_aggregate(LogicalOperator& op)
{
  auto* node = &op;
  while (node->type == LogicalOperatorType::LOGICAL_PROJECTION) {
    node = node->children[0].get();
  }
  if (node->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) { return nullptr; }
  auto& aggregate = node->Cast<duckdb::LogicalAggregate>();
  // Several grouping sets, even empty ones, return a row each.
  bool const ungrouped = aggregate.groups.empty() && aggregate.grouping_functions.empty() &&
                         aggregate.grouping_sets.size() <= 1;
  if (!ungrouped || aggregate.children.size() != 1 || aggregate.expressions.empty() ||
      !std::ranges::all_of(aggregate.expressions, [](auto const& expression) {
        return supported_aggregate(*expression);
      })) {
    return nullptr;
  }
  return &aggregate;
}

// ---------------------------------------------------------------------------------------------
// Expansion budget: bound the number of expression nodes the optimizer may copy while it
//                   explores one candidate join for scan sharing
// ---------------------------------------------------------------------------------------------

/**
 * @brief A budget for the number of expression nodes that the optimizer may copy while it explores
 * one candidate join for scan sharing
 *
 * Two techniques bound the expansion of the plan tree:
 *  - selective resolution (below): refuse to expand expressions that are not needed to determine
 * the validity of any potential scan sharing
 *  - expansion budget (this): bound the total number of nodes copied for one candidate join
 *
 * @invariant Both scans and all aggregate filters share one budget per candidate. Each successful
 * call to `consume` permanently deducts its charge. A failed call leaves the balance unchanged.
 * The matcher discards the candidate on failure, so earlier charges never need to be rolled back.
 */
class expansion_budget {
  static constexpr std::size_t default_budget = 4096;

 public:
  /**
   * @brief Consume a number of expression nodes from the budget.
   * @param nodes The number of nodes to consume.
   * @return True if the nodes were consumed, false if @p nodes exceeds the remaining budget.
   */
  [[nodiscard]] bool consume(std::size_t nodes) noexcept
  {
    if (nodes > remaining_) { return false; }
    remaining_ -= nodes;
    return true;
  }

  /**
   * @brief Get the number of expression nodes remaining in the budget.
   * @return The number of nodes remaining.
   */
  [[nodiscard]] std::size_t remaining() const noexcept { return remaining_; }

 private:
  std::size_t remaining_ = default_budget;
};

/// Expanded node count per binding. `std::nullopt` marks a validated projection never substituted.
using column_node_counts = duckdb::column_binding_map_t<std::optional<std::size_t>>;

/**
 * @brief Charge the expansion budget for copying @p expression @p copies times without column
 *        substitution
 *
 * Walks the expression tree without allocating copies, including lambda bodies and captures.
 *
 * @param expression Expression whose copy cost is charged against @p budget.
 * @param budget     Remaining expression-node budget for the scan-sharing candidate.
 * @param copies     Number of identical expression copies to account for.
 * @return True if the copies fit within the remaining budget, false otherwise.
 */
bool charge_copy(Expression const& expression, expansion_budget& budget, std::size_t copies = 1)
{
  if (!budget.consume(copies)) { return false; }
  if (!visit_lambda_children(
        expression, [&](Expression const& child) { return charge_copy(child, budget, copies); })) {
    return false;
  }
  bool fits = true;
  duckdb::ExpressionIterator::EnumerateChildren(expression, [&](Expression const& child) {
    fits = fits && charge_copy(child, budget, copies);
  });
  return fits;
}

/**
 * @brief Charge the expansion budget for copying @p expression and substituting its column
 *        references with their resolved definitions
 *
 * Walks the expression tree without allocating copies. Each column reference incurs the additional
 * cost of copying its resolved definition, matching the substitutions performed by `flat::resolve`.
 * Lambda bodies and captures contribute to the copy cost without column substitution, matching
 * DuckDB's expression traversal.
 *
 * @param expression  Expression whose resolution cost is charged against @p budget.
 * @param budget      Remaining expression-node budget for the scan-sharing candidate.
 * @param node_counts Expanded node count for each resolved column binding.
 * @return True if the expression fits within the remaining budget and every required column binding
 *         has been resolved, false otherwise.
 */
bool charge_resolve(Expression const& expression,
                    expansion_budget& budget,
                    column_node_counts const& node_counts)
{
  if (!budget.consume(1)) { return false; }
  if (is_column(expression)) {
    auto const it = node_counts.find(binding_of(expression));
    return it != node_counts.end() && it->second.has_value() && budget.consume(*it->second);
  }
  // DuckDB copies lambda bodies and captures but skips them during column substitution.
  if (!visit_lambda_children(expression,
                             [&](Expression const& child) { return charge_copy(child, budget); })) {
    return false;
  }
  bool fits = true;
  duckdb::ExpressionIterator::EnumerateChildren(expression, [&](Expression const& child) {
    fits = fits && charge_resolve(child, budget, node_counts);
  });
  return fits;
}

/**
 * @brief Charge the expansion budget for converting a scan's pushed-down filters
 *        into expressions over base-table columns.
 *
 * DuckDB's `ExpressionFilter::ToExpression` copies each filter expression and
 * replaces every `BOUND_REF` with a copy of the corresponding column expression.
 * Both operations are charged against @p budget before the scan is flattened.
 *
 * Filters whose expansion cost cannot be determined disqualify the candidate
 * from scan sharing.
 *
 * @param scan Logical scan whose pushed-down filters are to be converted.
 * @param budget Remaining expression-node budget for the scan-sharing candidate.
 * @return True if every filter is supported and its conversion fits within the
 *         remaining budget, false otherwise.
 */
bool charge_scan_filters(duckdb::LogicalGet const& scan, expansion_budget& budget)
{
  for (auto const& entry : scan.table_filters) {
    auto const& filter = entry.Filter();
    if (filter.filter_type != duckdb::TableFilterType::EXPRESSION_FILTER) { return false; }
    auto const& expr = filter.Cast<duckdb::ExpressionFilter>().expr;
    if (!expr || !charge_copy(*expr, budget)) { return false; }
    bool fits = true;
    duckdb::ExpressionIterator::VisitExpressionClass(
      *expr, ExpressionClass::BOUND_REF, [&](Expression const&) {
        fits = fits && budget.consume(1);
      });
    if (!fits) { return false; }
  }
  return true;
}

/**
 * @brief Charge the expansion budget for each aggregate's filter expressions.
 *
 * Each aggregate in the subquery receives its own copy of the combined FILTER,
 * including each AND. The cost of each copy is charged against the @p budget.
 *
 * @param match The subquery match for which to charge the filter expressions.
 * @param budget The expansion budget to charge against.
 * @return True if all filter expressions can be copied within the budget, false otherwise.
 */
bool charge_aggregate_filters(shareable_subquery const& match, expansion_budget& budget)
{
  auto const copies = match.aggregate->expressions.size();
  for (std::size_t i = 0; i < match.added_conditions.size(); ++i) {
    if (!charge_copy(*match.added_conditions[i], budget, copies)) { return false; }
    if (i > 0 && (!budget.consume(1) || !budget.consume(copies))) { return false; }
  }
  return true;
}

// ---------------------------------------------------------------------------------------------
// Selective resolution: refuse to expand expressions that are not needed to determine the
//                       validity of any potential scan sharing
// ---------------------------------------------------------------------------------------------

/**
 * @brief Origin of a flattened predicate in @c flattened_scan::tree, used to compare relative
 *        evaluation order around throwing predicates.
 */
struct predicate_origin {
  bool from_scan =
    false;  ///< True when the predicate came from @c duckdb::LogicalGet::table_filters
  std::optional<duckdb::idx_t>
    scan_column;  ///< Base-table column of a pushed-down scan filter, if it reads one
};

/**
 * @brief Single flattened scan together with the expanded node counts of its resolved bindings and
 *        the origin of each predicate in @c flat_tree::predicates.
 */
struct flattened_scan {
  flat_tree tree;                  ///< Flattened scan leaves, resolved columns, and predicates
  column_node_counts node_counts;  ///< Expanded expression node count per resolved column binding
  std::vector<predicate_origin>
    predicate_origins;  ///< Evaluation origin parallel to @c flat_tree::predicates
};

/**
 * @brief Charge @p budget and resolve @p expr against @p scan's resolved column definitions
 */
unique_ptr<Expression> resolve_with_budget(Expression const& expr,
                                           flattened_scan const& scan,
                                           expansion_budget& budget)
{
  if (!charge_resolve(expr, budget, scan.node_counts)) { return nullptr; }
  return resolve(expr, scan.tree);
}

/**
 * @brief Collect column bindings that @p expr is guaranteed to evaluate on every row without
 *        suppressing errors, separating eager value slots from short-circuiting condition slots.
 *
 * Conservatively descends only into child slots that both DuckDB and Sirius evaluate
 * unconditionally on every input row: the first @c duckdb::BoundCaseExpression @c WHEN clause,
 * the first @c duckdb::BoundConjunctionExpression operand, the first operand of
 * @c ExpressionType::OPERATOR_COALESCE / @c ExpressionType::COMPARE_IN /
 * @c ExpressionType::COMPARE_NOT_IN, unary @c ExpressionType::OPERATOR_NOT /
 * @c ExpressionType::OPERATOR_IS_NULL / @c ExpressionType::OPERATOR_IS_NOT_NULL, plain
 * @c duckdb::BoundAggregateExpression arguments, and non-lambda
 * @c duckdb::BoundFunctionExpression arguments. Anything else -- including
 * @c ExpressionType::OPERATOR_TRY, later short-circuit operands, @c CASE @c THEN / @c ELSE
 * branches, and @c ExpressionClass::BOUND_LAMBDA nodes -- is skipped.
 *
 * Bindings read while @p in_condition is @c true (the first @c CASE @c WHEN clause and any
 * @c AND / @c OR chain directly beneath it) are inserted into @p condition_out rather than
 * @p eager_out. Substituting a @c duckdb::BoundConjunctionExpression (or an alias chain reaching
 * one) from a dropped @c duckdb::LogicalProjection into a condition slot converts eager projection
 * evaluation into short-circuit predicate evaluation and can suppress errors from later operands.
 *
 * @param expr          Bound expression to inspect.
 * @param in_condition  True when @p expr sits in a short-circuiting condition position (first
 *                      @c CASE @c WHEN clause or operand 0 of an enclosing condition conjunction).
 * @param eager_out     Set receiving column bindings evaluated unconditionally in eager value
 *                      position.
 * @param condition_out Set receiving column bindings evaluated unconditionally in short-circuiting
 *                      condition position.
 */
void collect_unconditional_reads(Expression const& expr,
                                 bool in_condition,
                                 duckdb::column_binding_set_t& eager_out,
                                 duckdb::column_binding_set_t& condition_out)
{
  switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_COLUMN_REF:
      (in_condition ? condition_out : eager_out).insert(binding_of(expr));
      return;
    case ExpressionClass::BOUND_CONSTANT: return;
    case ExpressionClass::BOUND_AGGREGATE: {
      auto const& aggr = expr.Cast<duckdb::BoundAggregateExpression>();
      if (aggr.GetFilter()) { return; }
      for (auto const& child : aggr.GetChildren()) {
        collect_unconditional_reads(*child, /*in_condition=*/false, eager_out, condition_out);
      }
      return;
    }
    case ExpressionClass::BOUND_CASE: {
      auto const& case_expr = expr.Cast<duckdb::BoundCaseExpression>();
      if (!case_expr.CaseChecks().empty()) {
        collect_unconditional_reads(
          *case_expr.CaseChecks()[0].when_expr, /*in_condition=*/true, eager_out, condition_out);
      }
      return;
    }
    case ExpressionClass::BOUND_CONJUNCTION: {
      auto const& conj = expr.Cast<duckdb::BoundConjunctionExpression>();
      if (!conj.GetChildren().empty()) {
        collect_unconditional_reads(*conj.GetChildren()[0], in_condition, eager_out, condition_out);
      }
      return;
    }
    case ExpressionClass::BOUND_OPERATOR: {
      auto const& op = expr.Cast<duckdb::BoundOperatorExpression>();
      switch (op.GetExpressionType()) {
        case ExpressionType::OPERATOR_NOT:
        case ExpressionType::OPERATOR_IS_NULL:
        case ExpressionType::OPERATOR_IS_NOT_NULL:
        case ExpressionType::OPERATOR_COALESCE:
        case ExpressionType::COMPARE_IN:
        case ExpressionType::COMPARE_NOT_IN:
          if (!op.GetChildren().empty()) {
            collect_unconditional_reads(
              *op.GetChildren()[0], /*in_condition=*/false, eager_out, condition_out);
          }
          return;
        default: return;
      }
    }
    case ExpressionClass::BOUND_FUNCTION: {
      auto const& fn = expr.Cast<duckdb::BoundFunctionExpression>();
      for (auto const& child : fn.GetChildren()) {
        // `BOUND_LAMBDA` hits default and is skipped, so lambda bodies and captures are never
        // treated as unconditional.
        collect_unconditional_reads(*child, /*in_condition=*/false, eager_out, condition_out);
      }
      return;
    }
    default: return;
  }
}

/**
 * @brief Flatten a single @c duckdb::LogicalGet under @c duckdb::LogicalFilter and
 *        @c duckdb::LogicalProjection operators, expanding only the expressions required to
 *        determine whether scalar subquery scan sharing can apply.
 *
 * The first pass walks from @p op down to the @c duckdb::LogicalGet, collecting the column
 * bindings required by filter predicates and @p required_expressions, including their transitive
 * dependencies through projections. The second pass walks back up from the @c duckdb::LogicalGet,
 * resolving only those bindings into expressions over canonical base-table columns and recording a
 * parallel @c predicate_origin entry in @c flattened_scan::predicate_origins for every predicate.
 *
 * Projections used only by the outer query's output remain in the materialized CTE definition as
 * written and are validated without expanding their expressions. When @p projections_removed is
 * @c true (the subquery side, whose projections @c share_rows drops), any throwing projection
 * expression (under @c flat::can_throw) must sit above every @c duckdb::LogicalFilter and preserve
 * eager evaluation when substituted into @p required_expressions; otherwise dropping the
 * projection could suppress errors by omitting the expression, moving it behind a filter or
 * short-circuit guard, or turning an eager @c duckdb::BoundConjunctionExpression into a
 * short-circuiting @c CASE @c WHEN predicate.
 *
 * Each expression expansion is charged against @p budget before copying. Both sides of a
 * candidate join share the same @c expansion_budget.
 *
 * @param op                   Root of the logical subtree to flatten.
 * @param required_expressions Additional expressions above @p op (such as
 *                             @c duckdb::LogicalAggregate::expressions) whose referenced columns
 *                             must be resolved.
 * @param budget               Remaining expression-node budget for the scalar subquery scan
 *                             sharing candidate.
 * @param projections_removed  True when @c share_rows drops @p op's @c duckdb::LogicalProjection
 *                             operators (the subquery side).
 * @return The resulting @c flattened_scan, or @c std::nullopt if the subtree is unsupported, a
 *         throwing projection cannot be removed safely, an expression cannot be resolved, or
 *         @p budget is exhausted.
 */
std::optional<flattened_scan> flatten_scan(
  LogicalOperator& op,
  std::span<unique_ptr<Expression> const> required_expressions,
  expansion_budget& budget,
  bool projections_removed)
{
  duckdb::column_binding_set_t needed;
  duckdb::column_binding_set_t eager;
  duckdb::column_binding_set_t condition;
  auto const require_inputs = [&](Expression const& expr) {
    for (auto binding : columns_read(expr)) {
      needed.insert(binding);
    }
  };
  for (auto const& expr : required_expressions) {
    require_inputs(*expr);
    if (projections_removed) {
      collect_unconditional_reads(*expr, /*in_condition=*/false, eager, condition);
    }
  }

  std::vector<LogicalOperator*> path;
  auto* scan = &op;
  while (scan->type != LogicalOperatorType::LOGICAL_GET) {
    if (scan->type == LogicalOperatorType::LOGICAL_FILTER) {
      // Removing a projection below a filter can move a throwing expression after a filter that
      // drops rows or behind a short-circuit guard (e.g. `keep = 1 OR v * v > k`), suppressing
      // errors the projection would have raised.
      eager.clear();
      condition.clear();
      for (auto const& expr : scan->expressions) {
        require_inputs(*expr);
      }
    } else if (scan->type == LogicalOperatorType::LOGICAL_PROJECTION) {
      auto const table = scan->Cast<duckdb::LogicalProjection>().table_index;
      for (std::size_t i = 0; i < scan->expressions.size(); ++i) {
        ColumnBinding const binding(table, ProjectionIndex(i));
        auto const& expr        = *scan->expressions[i];
        bool const in_eager     = projections_removed && eager.contains(binding);
        bool const in_condition = projections_removed && !in_eager && condition.contains(binding);
        bool const evaluated_eagerly =
          in_eager ||
          (in_condition && expr.GetExpressionClass() != ExpressionClass::BOUND_CONJUNCTION);
        if (projections_removed && !evaluated_eagerly && can_throw(expr)) { return std::nullopt; }
        if (in_eager) {
          collect_unconditional_reads(expr, /*in_condition=*/false, eager, condition);
        } else if (in_condition) {
          collect_unconditional_reads(expr, /*in_condition=*/true, eager, condition);
        }
        if (needed.contains(binding)) { require_inputs(expr); }
      }
    } else {
      return std::nullopt;
    }
    path.push_back(scan);
    scan = scan->children[0].get();
  }

  flattened_scan result;
  if (!charge_scan_filters(scan->Cast<duckdb::LogicalGet>(), budget) ||
      !flatten(*scan, result.tree, nullptr) || result.tree.leaves[0].kind != leaf_kind::scan) {
    return std::nullopt;
  }
  result.predicate_origins.reserve(result.tree.predicates.size());
  for (auto const& predicate : result.tree.predicates) {
    auto const read = columns_read(*predicate);
    std::optional<duckdb::idx_t> scan_column;
    if (!read.empty() && std::ranges::all_of(read, [&](ColumnBinding const& binding) {
          return binding.column_index == read[0].column_index;
        })) {
      scan_column = read[0].column_index;
    }
    result.predicate_origins.push_back(
      predicate_origin{.from_scan = true, .scan_column = scan_column});
  }
  for (auto const& [binding, value] : result.tree.columns) {
    result.node_counts.emplace(binding, std::size_t{1});
  }

  // Resolve bottom up. Validate all bindings, including projections the matcher never copies.
  for (auto* node : path | std::views::reverse) {
    for (std::size_t i = 0; i < node->expressions.size(); ++i) {
      auto const& expr = *node->expressions[i];
      if (node->type == LogicalOperatorType::LOGICAL_FILTER) {
        auto predicate = resolve_with_budget(expr, result, budget);
        if (!predicate) { return std::nullopt; }
        result.tree.predicates.push_back(std::move(predicate));
        result.predicate_origins.push_back(predicate_origin{.from_scan = false});
        continue;
      }

      ColumnBinding const binding(node->Cast<duckdb::LogicalProjection>().table_index,
                                  ProjectionIndex(i));
      auto const inputs = columns_read(expr);
      if (!needed.contains(binding)) {
        if (expr.IsVolatile() || !std::ranges::all_of(inputs, [&](auto input) {
              return result.node_counts.contains(input);
            })) {
          return std::nullopt;
        }
        result.node_counts.emplace(binding, std::nullopt);
        continue;
      }
      auto const before = budget.remaining();
      auto value        = resolve_with_budget(expr, result, budget);
      if (!value) { return std::nullopt; }
      // The copied references are discarded when resolve substitutes their definitions.
      result.node_counts.emplace(binding, before - budget.remaining() - inputs.size());
      result.tree.columns.emplace(binding, std::move(value));
    }
  }
  return result;
}

/**
 * @brief Relative evaluation order of one predicate with respect to another within a
 *        @c flattened_scan.
 */
enum class predicate_order {
  before,            ///< Guaranteed to evaluate strictly before the target predicate
  peer_scan_filter,  ///< Unordered peer in @c duckdb::LogicalGet::table_filters on another column
  after              ///< Evaluates strictly after the target predicate
};

/**
 * @brief Determine the relative evaluation order of predicate @p other with respect to predicate
 *        @p target in @p scan.
 *
 * @c duckdb::LogicalFilter predicates evaluate strictly in order after every pushed-down
 * @c duckdb::LogicalGet::table_filters term. Within @c duckdb::LogicalGet::table_filters, terms
 * pushed onto the same base-table column evaluate in conjunction order while filters on different
 * columns form an unordered filter set.
 *
 * @param scan   Flattened scan owning @c flattened_scan::predicate_origins.
 * @param other  Index in @c flat_tree::predicates of the predicate being ordered against @p target.
 * @param target Index in @c flat_tree::predicates of the reference predicate.
 * @return A @c predicate_order classifying whether @p other runs before, after, or as an unordered
 *         scan-filter peer of @p target.
 */
predicate_order relative_order(flattened_scan const& scan, std::size_t other, std::size_t target)
{
  auto const& o = scan.predicate_origins[other];
  auto const& t = scan.predicate_origins[target];
  if (!t.from_scan) { return other < target ? predicate_order::before : predicate_order::after; }
  if (!o.from_scan) { return predicate_order::after; }
  if (t.scan_column && o.scan_column == t.scan_column) {
    return other < target ? predicate_order::before : predicate_order::after;
  }
  return predicate_order::peer_scan_filter;
}

/**
 * @brief Pair each predicate of @p outer with a distinct matching predicate of @p sub under
 *        @c flat::match_predicates while preserving the relative evaluation order of every throwing
 *        predicate and its guards.
 *
 * Replacing the subquery's filter chain with @p outer's filter chain in @c share_rows is sound
 * only when every paired predicate that satisfies @c flat::can_throw has the same
 * @c relative_order with respect to every other paired predicate on both sides; otherwise a guard
 * running earlier in @p outer could exclude rows before a throwing predicate and suppress errors
 * that the subquery raised.
 *
 * @param outer Flattened outer query scan chain.
 * @param sub   Flattened scalar subquery scan chain.
 * @return Per predicate of @p sub, the index in @p outer paired with it (@c std::nullopt entries
 *         become added conditions), or @c std::nullopt if any predicate of @p outer has no match or
 *         any throwing predicate changes relative order.
 */
std::optional<std::vector<std::optional<std::size_t>>> pair_predicates(flattened_scan const& outer,
                                                                       flattened_scan const& sub)
{
  auto paired = match_predicates(outer.tree.predicates, sub.tree.predicates);
  if (!paired) { return std::nullopt; }

  std::vector<std::size_t> sub_index(outer.tree.predicates.size(), 0);
  for (std::size_t j = 0; j < paired->size(); ++j) {
    if ((*paired)[j].has_value()) { sub_index[*(*paired)[j]] = j; }
  }

  for (std::size_t i = 0; i < outer.tree.predicates.size(); ++i) {
    if (!can_throw(*outer.tree.predicates[i]) && !can_throw(*sub.tree.predicates[sub_index[i]])) {
      continue;
    }
    for (std::size_t k = 0; k < outer.tree.predicates.size(); ++k) {
      if (k == i) { continue; }
      if (relative_order(outer, k, i) != relative_order(sub, sub_index[k], sub_index[i])) {
        return std::nullopt;
      }
    }
  }
  return paired;
}

/**
 * @brief Resolve every aggregate expression's arguments against the flattened subquery scan within
 *        @p budget
 */
std::optional<std::vector<std::vector<unique_ptr<Expression>>>> resolve_aggregate_arguments(
  duckdb::LogicalAggregate const& aggregate, flattened_scan const& sub, expansion_budget& budget)
{
  std::vector<std::vector<unique_ptr<Expression>>> all_arguments;
  all_arguments.reserve(aggregate.expressions.size());
  for (auto const& expr : aggregate.expressions) {
    auto& arguments = all_arguments.emplace_back();
    for (auto const& arg : expr->Cast<duckdb::BoundAggregateExpression>().GetChildren()) {
      auto value = resolve_with_budget(*arg, sub, budget);
      if (!value) { return std::nullopt; }
      arguments.push_back(std::move(value));
    }
  }
  return all_arguments;
}

/**
 * @brief Whether @p expression reads a pushed-down runtime filter
 *
 * DuckDB turns pushed-down runtime filters (dynamic, optional, Bloom) into function calls. Those
 * are hints for a scan, not conditions an aggregate can evaluate.
 *
 * @param expression Condition to check
 * @return true if @p expression calls one of those functions
 */
bool reads_runtime_filter(Expression const& expression)
{
  bool found = false;
  duckdb::ExpressionIterator::VisitExpressionClass(
    expression, ExpressionClass::BOUND_FUNCTION, [&](Expression const& call) {
      found = found || duckdb::TableFilterFunctions::IsTableFilterFunction(
                         call.Cast<duckdb::BoundFunctionExpression>().Function());
    });
  return found;
}

/**
 * @brief Lightweight schema key used to partition @c duckdb::LogicalGet nodes before capturing
 *        bound read views.
 *
 * Two scans can satisfy @c same_source only when their table function name, output column types,
 * and output column names match. Partitioning scans by @c scan_schema_key lets
 * @c source_scan_counter avoid capturing read views for scans whose schema differs from every
 * candidate pair.
 */
struct scan_schema_key {
  duckdb::Identifier function_name;                    ///< Bound table function name
  duckdb::vector<duckdb::LogicalType> returned_types;  ///< Full output column types of the scan
  duckdb::vector<duckdb::Identifier> names;            ///< Full output column names of the scan

  /**
   * @brief Compare two @c scan_schema_key values for equality.
   *
   * @return True if the table function name, column types, and column names are all equal.
   */
  bool operator==(scan_schema_key const&) const = default;
};

/**
 * @brief Hash functor for @c scan_schema_key compatible with @c scan_schema_key::operator==.
 */
struct scan_schema_key_hash {
  /**
   * @brief Compute a combined hash of @p key's table function name, column types, and column names.
   *
   * @param key Schema key to hash.
   * @return Hash value consistent with @c scan_schema_key::operator==.
   */
  std::size_t operator()(scan_schema_key const& key) const noexcept
  {
    auto seed = key.function_name.Hash();
    for (auto const& type : key.returned_types) {
      seed = duckdb::CombineHash(seed, type.Hash());
    }
    for (auto const& name : key.names) {
      seed = duckdb::CombineHash(seed, name.Hash());
    }
    return static_cast<std::size_t>(seed);
  }
};

/**
 * @brief Extract the @c scan_schema_key of @p scan.
 *
 * @param scan Logical table scan whose schema metadata is extracted.
 * @return A @c scan_schema_key holding @p scan's function name, returned types, and column names.
 */
scan_schema_key schema_of(duckdb::LogicalGet const& scan)
{
  return {scan.function.GetName(), scan.returned_types, scan.names};
}

/**
 * @brief Hash functor for @c scan_source delegating to @c scan_source::hash.
 */
struct scan_source_hash {
  /**
   * @brief Compute the hash of @p source.
   *
   * @param source Captured scan source identity to hash.
   * @return Hash value returned by @c scan_source::hash.
   */
  std::size_t operator()(scan_source const& source) const noexcept { return source.hash(); }
};

/**
 * @brief Counts scans per source view during scalar subquery scan sharing while capturing each
 *        @c duckdb::LogicalGet's bound read view at most once.
 *
 * Candidate pairs are checked by caching each probed scan's captured @c scan_source in
 * @c cached_sources_. On the first candidate pair whose two scans satisfy @c same_source,
 * @c source_scan_counter walks @c root_ once and partitions every non-sampled @c duckdb::LogicalGet
 * by @c scan_schema_key into @c uncounted_by_schema_. Counting a schema bucket reuses and erases
 * any entries already in @c cached_sources_, captures each remaining unprobed scan in that bucket
 * once via @c capture_scan_source, groups equivalent scans by @c scan_source, records each scan's
 * group identifier and group size in @c scan_groups_, and erases the bucket from
 * @c uncounted_by_schema_.
 *
 * @invariant Once a schema bucket is erased from @c uncounted_by_schema_ and recorded in
 *            @c counted_schemas_, every scan in that bucket has also been removed from
 *            @c cached_sources_. Therefore @c share_rows may safely destroy the rewritten
 *            subquery's @c duckdb::LogicalGet because no live pointer to that scan remains in
 *            @c uncounted_by_schema_ or @c cached_sources_, and @c scan_groups_ is queried by
 *            pointer address only.
 */
class source_scan_counter {
 public:
  /**
   * @brief Construct a @c source_scan_counter for a single rewrite pass over @p root.
   *
   * @param context            DuckDB client context used by @c capture_scan_source.
   * @param root               Reference to the plan root pointer, which @c share_rows may replace
   *                           with a new @c duckdb::LogicalMaterializedCTE.
   * @param read_view_captures Optional counter incremented on every @c capture_scan_source call,
   *                           or @c nullptr when capture counting is not requested.
   */
  source_scan_counter(duckdb::ClientContext& context,
                      unique_ptr<LogicalOperator> const& root,
                      std::size_t* read_view_captures)
    : context_(context), root_(root), read_view_captures_(read_view_captures)
  {
  }

  /**
   * @brief Check whether @p outer_scan and @p sub_scan read the same source view and are the only
   *        two scans of that view in the plan.
   *
   * Rejects sampled scans and schema mismatches without capturing read views. If the schema of
   * @p outer_scan has already been counted, answers directly from @c scan_groups_ without further
   * captures; otherwise caches captures for @p outer_scan and @p sub_scan in @c cached_sources_
   * and counts their schema bucket only when they match.
   *
   * @param outer_scan The outer query's @c duckdb::LogicalGet.
   * @param sub_scan   The scalar aggregate subquery's @c duckdb::LogicalGet.
   * @return True if @p outer_scan and @p sub_scan are distinct scans reading the same source view
   *         and no third scan in @c root_ reads that view; false otherwise.
   */
  [[nodiscard]] bool is_only_pair_of_source(duckdb::LogicalGet const& outer_scan,
                                            duckdb::LogicalGet const& sub_scan)
  {
    if (&outer_scan == &sub_scan || outer_scan.extra_info.sample_options ||
        sub_scan.extra_info.sample_options ||
        outer_scan.function.GetName() != sub_scan.function.GetName() ||
        outer_scan.returned_types != sub_scan.returned_types ||
        outer_scan.names != sub_scan.names) {
      return false;
    }

    if (auto const outer_it = scan_groups_.find(&outer_scan); outer_it != scan_groups_.end()) {
      auto const sub_it = scan_groups_.find(&sub_scan);
      return sub_it != scan_groups_.end() && outer_it->second.group_id == sub_it->second.group_id &&
             outer_it->second.count == 2;
    }
    auto const schema = schema_of(outer_scan);
    if (counted_schemas_.contains(schema)) { return false; }

    if (!capture_cached(outer_scan) || !capture_cached(sub_scan)) { return false; }
    if (!(*cached_sources_.at(&outer_scan) == *cached_sources_.at(&sub_scan))) { return false; }

    if (!scans_collected_) {
      collect_uncounted_scans(*root_);
      scans_collected_ = true;
    }
    count_schema(schema);
    auto const it = scan_groups_.find(&outer_scan);
    return it != scan_groups_.end() && it->second.count == 2;
  }

 private:
  /**
   * @brief Equivalence-class identifier and member count assigned to a counted @c
   * duckdb::LogicalGet.
   */
  struct group_info {
    std::size_t group_id = 0;  ///< Pass-unique identifier for the scan's source-view group
    std::size_t count    = 0;  ///< Total number of scans in the plan belonging to this group
  };

  /**
   * @brief Capture @p scan's @c scan_source and increment @c read_view_captures_ if set.
   *
   * @param scan Logical table scan to capture.
   * @return The captured @c scan_source, or @c std::nullopt if @p scan is ineligible or cannot be
   *         captured.
   */
  std::optional<scan_source> capture(duckdb::LogicalGet const& scan)
  {
    if (read_view_captures_) { ++(*read_view_captures_); }
    return capture_scan_source(context_, scan);
  }

  /**
   * @brief Ensure @p scan has a cached capture entry in @c cached_sources_, capturing it at most
   *        once.
   *
   * @param scan Logical table scan to probe and cache.
   * @return True if @p scan produced a valid @c scan_source; false if capture yielded
   *         @c std::nullopt.
   */
  bool capture_cached(duckdb::LogicalGet const& scan)
  {
    auto [it, inserted] = cached_sources_.try_emplace(&scan, std::nullopt);
    if (inserted) { it->second = capture(scan); }
    return it->second.has_value();
  }

  /**
   * @brief Recursively collect all non-sampled @c duckdb::LogicalGet nodes under @p op into
   *        @c uncounted_by_schema_.
   *
   * @param op Root of the logical operator subtree to traverse.
   */
  void collect_uncounted_scans(LogicalOperator const& op)
  {
    if (op.type == LogicalOperatorType::LOGICAL_GET) {
      auto const& get = op.Cast<duckdb::LogicalGet>();
      if (!get.extra_info.sample_options) { uncounted_by_schema_[schema_of(get)].push_back(&get); }
    }
    for (auto const& child : op.children) {
      collect_uncounted_scans(*child);
    }
  }

  /**
   * @brief Capture and group all scans in the @p schema bucket, reusing any entries already in
   *        @c cached_sources_.
   *
   * Moves the bucket out of @c uncounted_by_schema_, marks @p schema in @c counted_schemas_,
   * consumes and erases any cached captures for scans in the bucket, captures every remaining
   * unprobed scan once, groups equal @c scan_source values, and writes the resulting @c group_info
   * entries into @c scan_groups_.
   *
   * @param schema Schema bucket key to count.
   */
  void count_schema(scan_schema_key const& schema)
  {
    counted_schemas_.insert(schema);
    auto const bucket_it = uncounted_by_schema_.find(schema);
    if (bucket_it == uncounted_by_schema_.end()) { return; }
    auto const scans = std::move(bucket_it->second);
    uncounted_by_schema_.erase(bucket_it);

    std::unordered_map<scan_source, std::size_t, scan_source_hash> local_groups;
    std::vector<std::size_t> local_sizes;
    std::vector<std::pair<duckdb::LogicalGet const*, std::size_t>> assignments;
    assignments.reserve(scans.size());

    auto const record = [&](duckdb::LogicalGet const* scan, scan_source source) {
      auto const [it, inserted] = local_groups.try_emplace(std::move(source), local_sizes.size());
      if (inserted) {
        local_sizes.push_back(1);
      } else {
        ++local_sizes[it->second];
      }
      assignments.emplace_back(scan, it->second);
    };

    for (auto const* scan : scans) {
      if (auto const cached_it = cached_sources_.find(scan); cached_it != cached_sources_.end()) {
        auto source = std::move(cached_it->second);
        cached_sources_.erase(cached_it);
        if (source) { record(scan, std::move(*source)); }
      } else if (auto source = capture(*scan)) {
        record(scan, std::move(*source));
      }
    }

    auto const base_group_id = next_group_id_;
    next_group_id_ += local_sizes.size();
    for (auto const& [scan, local_id] : assignments) {
      scan_groups_.emplace(scan, group_info{base_group_id + local_id, local_sizes[local_id]});
    }
  }

  duckdb::ClientContext& context_;             ///< DuckDB client context for read-view capture
  unique_ptr<LogicalOperator> const& root_;    ///< Live reference to the plan root pointer
  std::size_t* read_view_captures_ = nullptr;  ///< Optional counter of @c capture_scan_source calls
  bool scans_collected_            = false;    ///< Whether @c collect_uncounted_scans has run
  std::size_t next_group_id_       = 0;        ///< Next unused source-view group identifier
  /// Non-sampled scans not yet captured, partitioned by @c scan_schema_key.
  std::unordered_map<scan_schema_key, std::vector<duckdb::LogicalGet const*>, scan_schema_key_hash>
    uncounted_by_schema_;
  /// Schema keys whose buckets have already been counted and removed from @c uncounted_by_schema_.
  std::unordered_set<scan_schema_key, scan_schema_key_hash> counted_schemas_;
  /// Cached @c capture_scan_source results for scans probed before their schema bucket is counted.
  std::unordered_map<duckdb::LogicalGet const*, std::optional<scan_source>> cached_sources_;
  /// Source-view group membership and count for each eligible scan in a counted schema bucket.
  std::unordered_map<duckdb::LogicalGet const*, group_info> scan_groups_;
};

/**
 * @brief The scan under a chain of filters and projections
 *
 * @param op Root of the chain
 * @return The scan, or null when an operator other than a filter or a projection lies above it
 */
duckdb::LogicalGet const* scan_below(LogicalOperator const& op)
{
  auto const* node = &op;
  while (node->type == LogicalOperatorType::LOGICAL_FILTER ||
         node->type == LogicalOperatorType::LOGICAL_PROJECTION) {
    node = node->children[0].get();
  }
  return node->type == LogicalOperatorType::LOGICAL_GET ? &node->Cast<duckdb::LogicalGet>()
                                                        : nullptr;
}

/**
 * @brief Whether any non-optional conjunct of @p expression satisfies @p predicate, without copying
 */
template <std::predicate<Expression const&> Predicate>
bool any_required_term(Expression const& expression, Predicate const& predicate)
{
  if (duckdb::ExpressionFilter::IsRootOptionalExpression(expression)) { return false; }
  if (expression.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
    return std::ranges::any_of(
      expression.Cast<duckdb::BoundConjunctionExpression>().GetChildren(),
      [&](auto const& term) { return any_required_term(*term, predicate); });
  }
  return predicate(expression);
}

/**
 * @brief Whether any filter expression or non-optional pushed-down table filter on the scan chain
 *        rooted at @p op satisfies @p predicate, without copying or flattening
 *
 * @param op        Root of a chain of filters and projections over a `LogicalGet`
 * @param predicate Predicate tested on each filter expression and required pushed-down term
 * @return true if any such condition satisfies @p predicate
 */
template <std::predicate<Expression const&> Predicate>
bool any_condition(LogicalOperator const& op, Predicate const& predicate)
{
  auto const* node = &op;
  while (node->type != LogicalOperatorType::LOGICAL_GET) {
    if (node->type == LogicalOperatorType::LOGICAL_FILTER &&
        std::ranges::any_of(node->expressions,
                            [&](auto const& expr) { return predicate(*expr); })) {
      return true;
    }
    node = node->children[0].get();
  }
  for (auto const& entry : node->Cast<duckdb::LogicalGet>().table_filters) {
    auto const& filter = entry.Filter();
    if (filter.filter_type == duckdb::TableFilterType::EXPRESSION_FILTER) {
      auto const& expr = filter.Cast<duckdb::ExpressionFilter>().expr;
      if (expr && any_required_term(*expr, predicate)) { return true; }
    }
  }
  return false;
}

// ---------------------------------------------------------------------------------------------
// Rewriting: materialize the outer scan's rows once and read them twice
// ---------------------------------------------------------------------------------------------

/**
 * @brief Make the chain of filters and projections over a scan rooted at @p op output a base-table
 *        column of that scan
 *
 * @param op   Root of the chain of filters and projections
 * @param base Base-table column of the scan to output
 * @param type Type of column @p base
 * @return The binding @p op outputs the column under
 */
ColumnBinding expose_base_column(LogicalOperator& op, duckdb::idx_t base, LogicalType const& type)
{
  switch (op.type) {
    case LogicalOperatorType::LOGICAL_GET: {
      auto& get = op.Cast<duckdb::LogicalGet>();
      return ColumnBinding(get.table_index, ProjectionIndex(ensure_scan_column(get, base)));
    }
    case LogicalOperatorType::LOGICAL_FILTER: {
      auto const below = expose_base_column(*op.children[0], base, type);
      auto& filter     = op.Cast<duckdb::LogicalFilter>();
      if (filter.HasProjectionMap()) {
        auto const passed = op.children[0]->GetColumnBindings();
        auto const it     = std::ranges::find(passed, below);
        if (it == passed.end()) {
          throw duckdb::InternalException(
            "Scalar subquery scan sharing: exposed column missing below filter");
        }
        ProjectionIndex const position(static_cast<duckdb::idx_t>(it - passed.begin()));
        if (std::ranges::find(filter.projection_map, position) == filter.projection_map.end()) {
          filter.projection_map.push_back(position);
        }
      }
      return below;
    }
    case LogicalOperatorType::LOGICAL_PROJECTION: {
      auto const below = expose_base_column(*op.children[0], base, type);
      auto& projection = op.Cast<duckdb::LogicalProjection>();
      auto& outputs    = projection.expressions;
      auto const at    = static_cast<duckdb::idx_t>(
        std::ranges::find_if(
          outputs,
          [&](auto const& output) { return is_column(*output) && binding_of(*output) == below; }) -
        outputs.begin());
      if (at == outputs.size()) { outputs.push_back(column(type, below)); }
      return ColumnBinding(projection.table_index, ProjectionIndex(at));
    }
    default:
      throw duckdb::InternalException(
        "Scalar subquery scan sharing: the outer rows are not a scan under filters and "
        "projections");
  }
}

/**
 * @brief Point @p expression's reads of the outer scan's base-table columns at a scan of the shared
 *        rows
 *
 * @param expression Expression to rewrite
 * @param position   Maps base-table column `c` to its column `position.at(c)` in the shared rows
 * @param scan_index Table index of the scan of the shared rows
 * @return The rewritten expression
 */
unique_ptr<Expression> onto_shared_rows(unique_ptr<Expression> expression,
                                        std::map<duckdb::idx_t, duckdb::idx_t> const& position,
                                        TableIndex scan_index)
{
  return rebind_columns(std::move(expression), [&](ColumnBinding binding) {
    return ColumnBinding(scan_index, ProjectionIndex(position.at(binding.column_index)));
  });
}

/**
 * @brief Rewrite a join into a CTE of the shared rows that the outer side and the
 *        subquery's aggregate both scan
 *
 * Everything in @p root that read the outer side's columns reads them from the CTE instead.
 *
 * @param binder Binder that hands out the table indexes of the new CTE and its scans
 * @param root   Root of the plan
 * @param slot   Slot in the plan that holds the join to rewrite
 * @param match  What `match_shareable_subquery` found for the join
 */
void share_rows(duckdb::Binder& binder,
                unique_ptr<LogicalOperator>& root,
                unique_ptr<LogicalOperator>& slot,
                shareable_subquery& match)
{
  auto& join               = *slot;
  auto& aggregate          = *match.aggregate;
  auto definition          = std::move(join.children[match.outer_child]);
  auto const outer_columns = definition->GetColumnBindings();

  // The shared rows output the outer side's columns and every base-table column the aggregate
  // reads.
  std::map<duckdb::idx_t, ColumnBinding> exposed;
  auto const expose_reads = [&](Expression const& expression) {
    duckdb::ExpressionIterator::VisitExpressionClass(
      expression, ExpressionClass::BOUND_COLUMN_REF, [&](Expression const& ref) {
        auto const base = binding_of(ref).column_index;
        if (!exposed.contains(base)) {
          exposed.emplace(base, expose_base_column(*definition, base, ref.GetReturnType()));
        }
      });
  };
  for (auto const& arguments : match.arguments) {
    for (auto const& argument : arguments) {
      expose_reads(*argument);
    }
  }
  for (auto const& added_condition : match.added_conditions) {
    expose_reads(*added_condition);
  }
  definition->ResolveOperatorTypes();
  auto const rows_columns = definition->GetColumnBindings();
  auto const position_of  = [&](ColumnBinding binding) {
    auto const it = std::ranges::find(rows_columns, binding);
    if (it == rows_columns.end()) {
      throw duckdb::InternalException(
        "Scalar subquery scan sharing: exposed column missing from CTE definition");
    }
    return static_cast<duckdb::idx_t>(it - rows_columns.begin());
  };
  std::map<duckdb::idx_t, duckdb::idx_t> position;
  for (auto const& [base, binding] : exposed) {
    position.emplace(base, position_of(binding));
  }

  auto const cte_index      = binder.GenerateTableIndex();
  auto const outer_scan     = binder.GenerateTableIndex();
  auto const aggregate_scan = binder.GenerateTableIndex();
  unique_ptr<LogicalOperator> outer_rows =
    cte_scan(outer_scan, cte_index, *definition, shared_rows_prefix);

  // The outer side keeps its own columns: operators above may address them by position.
  duckdb::vector<ColumnBinding> read_columns;
  if (rows_columns == outer_columns) {
    for (std::size_t i = 0; i < outer_columns.size(); ++i) {
      read_columns.emplace_back(outer_scan, ProjectionIndex(i));
    }
  } else {
    auto const projection_index = binder.GenerateTableIndex();
    duckdb::vector<unique_ptr<Expression>> kept;
    for (std::size_t i = 0; i < outer_columns.size(); ++i) {
      auto const at = position_of(outer_columns[i]);
      kept.push_back(column(definition->types[at], ColumnBinding(outer_scan, ProjectionIndex(at))));
      read_columns.emplace_back(projection_index, ProjectionIndex(i));
    }
    auto projection =
      duckdb::make_uniq<duckdb::LogicalProjection>(projection_index, std::move(kept));
    projection->SetEstimatedCardinality(outer_rows->estimated_cardinality);
    projection->children.push_back(std::move(outer_rows));
    projection->ResolveOperatorTypes();
    outer_rows = std::move(projection);
  }
  join.children[match.outer_child] = std::move(outer_rows);

  // The aggregate reads all of the shared rows, with the subquery's added conditions as its FILTER.
  unique_ptr<Expression> condition;
  for (auto& added_condition : match.added_conditions) {
    condition =
      combine_conditions(ExpressionType::CONJUNCTION_AND,
                         std::move(condition),
                         onto_shared_rows(std::move(added_condition), position, aggregate_scan));
  }
  for (std::size_t i = 0; i < aggregate.expressions.size(); ++i) {
    auto& expression = aggregate.expressions[i]->Cast<duckdb::BoundAggregateExpression>();
    auto& children   = expression.GetChildrenMutable();
    for (std::size_t c = 0; c < children.size(); ++c) {
      children[c] = onto_shared_rows(std::move(match.arguments[i][c]), position, aggregate_scan);
    }
    if (condition) { expression.GetFilterMutable() = condition->Copy(); }
  }
  aggregate.children[0] = cte_scan(aggregate_scan, cte_index, *definition, shared_rows_prefix);
  aggregate.ResolveOperatorTypes();

  // The CTE wraps the join, below anything above it that could narrow the outer rows.
  auto* const rows = definition.get();
  slot = materialize(shared_rows_prefix, cte_index, std::move(definition), std::move(slot));
  duckdb::ColumnBindingReplacer replacer;
  replacer.AddReplacements(outer_columns, read_columns);
  replacer.stop_operator = rows;
  replacer.VisitOperator(*root);
}

/// Walks the plan matching and rewriting shareable scalar subqueries. A rewrite consumes the only
/// two scans of its view (see `match_shareable_subquery`), so `source_counter` stays accurate for
/// every remaining scan.
struct rewriter {
  duckdb::Binder& binder;
  unique_ptr<LogicalOperator>& root;
  source_scan_counter source_counter;
  std::size_t rewrites = 0;

  /**
   * @brief Decide whether the subquery joined by @p join can read its rows from the outer scan
   *        joined beside it.
   *
   * Let `T` be the scan on the outer side of the join with conditions `P`, and let the subquery's
   * ungrouped aggregate read a scan of the same view of `T` with conditions `Q`. When every
   * condition of `P` pairs with a distinct condition of `Q` via @c pair_predicates (preserving
   * relative evaluation order around throwing predicates), the subquery's rows are `T`'s rows that
   * satisfy `P` (the outer side's rows, `R`), narrowed by the unpaired conditions of `Q` (the
   * added conditions). Aggregating `R` with those added conditions as `FILTER` clauses gives the
   * subquery's result, provided no added condition or (when added conditions exist) aggregate
   * argument satisfies @c flat::can_throw and no added condition reads a runtime filter. Both
   * sides must be a scan under filters and projections only: an outer side that joins further
   * tables, or reads `T` twice, does not hold `R`. The rest of the plan must not read `T`'s view
   * either, keeping scalar subquery scan sharing from stacking with subquery aggregate reuse
   * (@c reuse_subquery_aggregates) on the same table.
   *
   * @param join Inner join or cross product of the outer scan and the scalar aggregate subquery.
   * @return The matched @c shareable_subquery describing the outer child, aggregate, resolved
   *         arguments, and added conditions, or @c std::nullopt when the subquery cannot safely
   *         share the outer scan's rows.
   */
  std::optional<shareable_subquery> match_shareable_subquery(LogicalOperator& join)
  {
    bool const inner =
      join.type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT ||
      (join.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
       join.Cast<duckdb::LogicalComparisonJoin>().join_type == duckdb::JoinType::INNER);
    if (!inner || join.children.size() != 2) { return std::nullopt; }
    for (std::size_t side = 0; side < 2; ++side) {
      auto* const aggregate = scalar_aggregate(*join.children[side]);
      if (!aggregate) { continue; }
      auto const* const outer_scan = scan_below(*join.children[1 - side]);
      auto const* const sub_scan   = scan_below(*aggregate->children[0]);
      // The outer scan and the subquery's scan must be the only scans of T's view in the plan.
      if (!outer_scan || !sub_scan ||
          !source_counter.is_only_pair_of_source(*outer_scan, *sub_scan)) {
        continue;
      }
      // Reject unpaired runtime filters before flattening or copying.
      if (any_condition(*aggregate->children[0], reads_runtime_filter) &&
          !any_condition(*join.children[1 - side], reads_runtime_filter)) {
        continue;
      }
      expansion_budget budget;
      auto const outer =
        flatten_scan(*join.children[1 - side], {}, budget, /*projections_removed=*/false);
      if (!outer) { continue; }
      // optional_filters_covered copies the outer hints to rebind them to the subquery scan.
      if (!std::ranges::all_of(outer->tree.leaves[0].optional_filters,
                               [&](auto const& hint) { return charge_copy(*hint, budget); })) {
        continue;
      }
      auto sub = flatten_scan(
        *aggregate->children[0], aggregate->expressions, budget, /*projections_removed=*/true);
      if (!sub) { continue; }
      auto arguments = resolve_aggregate_arguments(*aggregate, *sub, budget);
      if (!arguments) { continue; }
      shareable_subquery result{
        .outer_child = 1 - side, .aggregate = aggregate, .arguments = std::move(*arguments)};
      // A hint on the outer scan may skip rows the subquery needs, so it must be one of the
      // subquery scan's hints or the rewrite declines: the scan of the shared rows carries only
      // hints the subquery's scan carries too. A hint only the subquery's scan carries skips only
      // rows it does not need, so the shared rows may keep them.
      // The shared rows ignore `LogicalGet::dynamic_filters` from DuckDB's join filter pushdown:
      // safe while Sirius never reads them and its runtime filters enter only `__duckdb_delim_N`
      // CTEs.
      if (!optional_filters_covered(outer->tree, 0, sub->tree, 0)) { continue; }
      auto const paired = pair_predicates(*outer, *sub);
      if (!paired) { continue; }

      for (std::size_t i = 0; i < sub->tree.predicates.size(); ++i) {
        if (!(*paired)[i].has_value()) {
          result.added_conditions.push_back(std::move(sub->tree.predicates[i]));
        }
      }
      // An added condition moved into an aggregate FILTER can lose an earlier filter's guard,
      // and a runtime filter is a scan hint rather than a condition an aggregate can evaluate.
      if (std::ranges::any_of(result.added_conditions, [](auto const& added_condition) {
            return can_throw(*added_condition) || reads_runtime_filter(*added_condition);
          })) {
        continue;
      }
      if (!charge_aggregate_filters(result, budget)) { continue; }
      // Added conditions can expose arguments to rows the original aggregate never read.
      if (!result.added_conditions.empty() &&
          std::ranges::any_of(result.arguments | std::views::join,
                              [](auto const& argument) { return can_throw(*argument); })) {
        continue;
      }
      return result;
    }
    return std::nullopt;
  }

  void visit(unique_ptr<LogicalOperator>& slot)
  {
    if (auto match = match_shareable_subquery(*slot)) {
      share_rows(binder, root, slot, *match);
      ++rewrites;
    }
    for (auto& child : slot->children) {
      visit(child);
    }
  }
};

}  // namespace

std::size_t share_scans_with_scalar_subqueries(duckdb::ClientContext& context,
                                               duckdb::Binder& binder,
                                               duckdb::unique_ptr<duckdb::LogicalOperator>& plan,
                                               std::size_t* read_view_captures)
{
  if (read_view_captures) { *read_view_captures = 0; }
  rewriter pass{binder, plan, source_scan_counter{context, plan, read_view_captures}};
  pass.visit(plan);
  if (pass.rewrites > 0) {
    plan->ResolveOperatorTypes();
    SIRIUS_LOG_INFO(
      "[sirius_plan_scalar_subquery_scan_sharing] Computed {} scalar subquery aggregate(s) from "
      "the outer query's scan of the same table instead of scanning it again",
      pass.rewrites);
  }
  return pass.rewrites;
}

}  // namespace sirius::planner
