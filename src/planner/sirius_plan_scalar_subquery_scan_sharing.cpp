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
#include "duckdb/main/client_context.hpp"
#include "duckdb/optimizer/column_binding_replacer.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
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
#include <map>
#include <optional>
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
 * @brief A subquery the rewrite shares a scan with, as `match_share` decides it
 *
 * The mechanism (`share_rows`) builds the plan from this alone. Expressions read the outer scan's
 * base-table columns as `canonical(0, column)`.
 */
struct share {
  /** @brief The join child that holds the outer scan's rows */
  std::size_t outer_child = 0;
  /** @brief The subquery's ungrouped aggregate */
  duckdb::LogicalAggregate* aggregate = nullptr;
  /** @brief Per aggregate expression, its arguments over the outer scan's rows */
  std::vector<std::vector<unique_ptr<Expression>>> arguments;
  /** @brief The conditions the subquery adds to the outer scan's, which become `FILTER` clauses */
  std::vector<unique_ptr<Expression>> extras;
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
  if (expression.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) { return false; }
  auto const& aggregate = expression.Cast<duckdb::BoundAggregateExpression>();
  if (aggregate.IsDistinct() || aggregate.GetFilter() || aggregate.GetOrderBys()) { return false; }
  auto const id = from_duckdb_aggregate_name(aggregate.Function().GetName().GetIdentifierName());
  if (!id) { return false; }
  auto const& children = aggregate.GetChildren();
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

/**
 * @brief Flatten @p op when it is one table scan under filters and projections
 *
 * A subquery whose rows flatten this way reads nothing of the outer query: it is uncorrelated.
 *
 * @param op Root of the operators to flatten
 * @return @p op flattened, or `std::nullopt` when it is not one scan under filters and projections
 */
std::optional<flat_tree> flatten_scan(LogicalOperator& op)
{
  flat_tree tree;
  if (!flatten(op, tree, nullptr) || tree.leaves.size() != 1 ||
      tree.leaves[0].kind != leaf_kind::scan) {
    return std::nullopt;
  }
  return tree;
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
 * @brief Decide whether the subquery joined by @p join can read its rows from the outer scan joined
 *        beside it
 *
 * Let T be the scan on the outer side of the join, with conditions P, and let the subquery's
 * ungrouped aggregate read a scan of the same view of the same table with conditions Q. When every
 * condition of P is also one of Q, the subquery's rows are T's rows that satisfy P (the outer
 * side's rows, R), narrowed by the rest of Q. Aggregating R with that rest as a `FILTER` then gives
 * the subquery's result. Both sides must be a scan under filters and projections only: an outer
 * side that joins further tables, or reads T twice, does not hold R.
 *
 * @param context Client context of the query
 * @param join    Inner join or cross product of the outer scan and the subquery
 * @return The share to apply, or `std::nullopt` when the subquery cannot read the outer scan's rows
 */
std::optional<share> match_share(duckdb::ClientContext& context, LogicalOperator& join)
{
  bool const inner =
    join.type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT ||
    (join.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
     join.Cast<duckdb::LogicalComparisonJoin>().join_type == duckdb::JoinType::INNER);
  if (!inner || join.children.size() != 2) { return std::nullopt; }
  for (std::size_t side = 0; side < 2; ++side) {
    auto* const aggregate = scalar_aggregate(*join.children[side]);
    if (!aggregate) { continue; }
    auto const outer = flatten_scan(*join.children[1 - side]);
    auto sub         = flatten_scan(*aggregate->children[0]);
    if (!outer || !sub || !same_rows(context, outer->leaves[0], sub->leaves[0])) { continue; }
    auto const paired = match_predicates(outer->predicates, sub->predicates);
    if (!paired) { continue; }

    share result{.outer_child = 1 - side, .aggregate = aggregate};
    for (std::size_t i = 0; i < sub->predicates.size(); ++i) {
      if (!(*paired)[i]) { result.extras.push_back(std::move(sub->predicates[i])); }
    }
    if (std::ranges::any_of(result.extras,
                            [](auto const& extra) { return reads_runtime_filter(*extra); })) {
      continue;
    }
    bool readable = true;
    for (auto const& expression : aggregate->expressions) {
      auto& arguments = result.arguments.emplace_back();
      for (auto const& child : expression->Cast<duckdb::BoundAggregateExpression>().GetChildren()) {
        auto argument = resolve(*child, *sub);
        // The subquery computed its arguments only on its own rows; the shared rows hold more,
        // where an argument that can throw might.
        readable = readable && argument && (result.extras.empty() || !argument->CanThrow());
        arguments.push_back(std::move(argument));
      }
    }
    if (readable) { return result; }
  }
  return std::nullopt;
}

// ---------------------------------------------------------------------------------------------
// Rewriting: materialize the outer scan's rows once and read them twice
// ---------------------------------------------------------------------------------------------

/**
 * @brief Make the chain of filters and projections over a scan rooted at @p op output a base-table
 * column of that scan
 *
 * @param op   Root of the chain of filters and projections
 * @param base Base-table column of the scan to output
 * @param type Type of column @p base
 * @return The binding @p op outputs the column under
 */
ColumnBinding expose(LogicalOperator& op, duckdb::idx_t base, LogicalType const& type)
{
  switch (op.type) {
    case LogicalOperatorType::LOGICAL_GET: {
      auto& get = op.Cast<duckdb::LogicalGet>();
      return ColumnBinding(get.table_index, ProjectionIndex(widen(get, base)));
    }
    case LogicalOperatorType::LOGICAL_FILTER: {
      auto const below = expose(*op.children[0], base, type);
      auto& filter     = op.Cast<duckdb::LogicalFilter>();
      if (filter.HasProjectionMap()) {
        auto const passed = op.children[0]->GetColumnBindings();
        ProjectionIndex const position(
          static_cast<duckdb::idx_t>(std::ranges::find(passed, below) - passed.begin()));
        if (std::ranges::find(filter.projection_map, position) == filter.projection_map.end()) {
          filter.projection_map.push_back(position);
        }
      }
      return below;
    }
    case LogicalOperatorType::LOGICAL_PROJECTION: {
      auto const below = expose(*op.children[0], base, type);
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
 * rows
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
  duckdb::ExpressionIterator::VisitExpressionClassMutable(
    expression, ExpressionClass::BOUND_COLUMN_REF, [&](unique_ptr<Expression>& ref) {
      ref = column(
        ref->GetReturnType(),
        ColumnBinding(scan_index, ProjectionIndex(position.at(binding_of(*ref).column_index))));
    });
  return expression;
}

/**
 * @brief Rewrite a join into a CTE of the outer scan's rows R that the outer side and the
 * subquery's aggregate both scan
 *
 * Everything in @p root that read the outer side's columns reads them from the CTE instead.
 *
 * @param binder Binder that hands out the table indexes of the new CTE and its scans
 * @param root   Root of the plan
 * @param slot   Slot in the plan that holds the join to rewrite
 * @param match  The share `match_share` found for the join
 */
void share_rows(duckdb::Binder& binder,
                unique_ptr<LogicalOperator>& root,
                unique_ptr<LogicalOperator>& slot,
                share& match)
{
  auto& join               = *slot;
  auto& aggregate          = *match.aggregate;
  auto definition          = std::move(join.children[match.outer_child]);
  auto const outer_columns = definition->GetColumnBindings();

  // R outputs the outer side's columns and every base-table column the aggregate reads.
  std::map<duckdb::idx_t, ColumnBinding> exposed;
  auto const expose_reads = [&](Expression const& expression) {
    duckdb::ExpressionIterator::VisitExpressionClass(
      expression, ExpressionClass::BOUND_COLUMN_REF, [&](Expression const& ref) {
        auto const base = binding_of(ref).column_index;
        if (!exposed.contains(base)) {
          exposed.emplace(base, expose(*definition, base, ref.GetReturnType()));
        }
      });
  };
  for (auto const& arguments : match.arguments) {
    for (auto const& argument : arguments) {
      expose_reads(*argument);
    }
  }
  for (auto const& extra : match.extras) {
    expose_reads(*extra);
  }
  definition->ResolveOperatorTypes();
  auto const rows_columns = definition->GetColumnBindings();
  auto const position_of  = [&](ColumnBinding binding) {
    return static_cast<duckdb::idx_t>(std::ranges::find(rows_columns, binding) -
                                      rows_columns.begin());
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

  // The aggregate reads all of R, with the subquery's further conditions as its FILTER.
  unique_ptr<Expression> condition;
  for (auto& extra : match.extras) {
    condition = both(ExpressionType::CONJUNCTION_AND,
                     std::move(condition),
                     onto_shared_rows(std::move(extra), position, aggregate_scan));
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

void rewrite_tree(duckdb::ClientContext& context,
                  duckdb::Binder& binder,
                  unique_ptr<LogicalOperator>& root,
                  unique_ptr<LogicalOperator>& slot,
                  std::size_t& rewrites)
{
  if (auto match = match_share(context, *slot)) {
    share_rows(binder, root, slot, *match);
    ++rewrites;
  }
  for (auto& child : slot->children) {
    rewrite_tree(context, binder, root, child, rewrites);
  }
}

}  // namespace

std::size_t share_scans_with_scalar_subqueries(duckdb::ClientContext& context,
                                               duckdb::Binder& binder,
                                               duckdb::unique_ptr<duckdb::LogicalOperator>& plan)
{
  plan->ResolveOperatorTypes();
  std::size_t rewrites = 0;
  rewrite_tree(context, binder, plan, plan, rewrites);
  if (rewrites > 0) {
    SIRIUS_LOG_INFO(
      "[sirius_plan_scalar_subquery_scan_sharing] Computed {} scalar subquery aggregate(s) from "
      "the outer query's scan of the same table instead of scanning it again",
      rewrites);
  }
  return rewrites;
}

}  // namespace sirius::planner
