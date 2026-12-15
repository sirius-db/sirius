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
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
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

/// A single flattened scan together with the expanded node counts of its resolved bindings.
struct flattened_scan {
  flat_tree tree;
  column_node_counts node_counts;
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
 * @brief Flatten a single scan under filters and projections, expanding only the
 *        expressions required to determine whether the scan can be shared.
 *
 * The first pass walks from @p op down to the scan, collecting the column bindings
 * required by filter predicates and @p required_expressions, including their transitive
 * dependencies through projections. The second pass walks back up from the scan,
 * resolving only those bindings into expressions over base-table columns.
 *
 * Projections used only by the outer query's output remain in the CTE definition
 * as written. They are validated without expanding their expressions.
 *
 * Each expression expansion is charged against @p budget before copying. Both
 * sides of a candidate share the same budget.
 *
 * @param op                   Root of the logical subtree to flatten.
 * @param required_expressions Additional expressions above @p op (such as aggregate expressions)
 *                             whose referenced columns must be resolved.
 * @param budget               Remaining expression-node budget for the scan-sharing candidate.
 * @return The flattened scan and its per-binding node counts, or `std::nullopt` if the subtree is
 *         unsupported, an expression cannot be resolved safely, or the budget is exhausted.
 */
std::optional<flattened_scan> flatten_scan(
  LogicalOperator& op,
  std::span<unique_ptr<Expression> const> required_expressions,
  expansion_budget& budget)
{
  duckdb::column_binding_set_t needed;
  auto const require_inputs = [&](Expression const& expr) {
    for (auto binding : columns_read(expr)) {
      needed.insert(binding);
    }
  };
  for (auto const& expr : required_expressions) {
    require_inputs(*expr);
  }

  std::vector<LogicalOperator*> path;
  auto* scan = &op;
  while (scan->type != LogicalOperatorType::LOGICAL_GET) {
    if (scan->type == LogicalOperatorType::LOGICAL_FILTER) {
      for (auto const& expr : scan->expressions) {
        require_inputs(*expr);
      }
    } else if (scan->type == LogicalOperatorType::LOGICAL_PROJECTION) {
      auto const table = scan->Cast<duckdb::LogicalProjection>().table_index;
      for (std::size_t i = 0; i < scan->expressions.size(); ++i) {
        if (needed.contains(ColumnBinding(table, ProjectionIndex(i)))) {
          require_inputs(*scan->expressions[i]);
        }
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
        continue;
      }

      ColumnBinding const binding(node->Cast<duckdb::LogicalProjection>().table_index,
                                  ProjectionIndex(i));
      auto const inputs = columns_read(expr);
      if (!needed.contains(binding)) {
        if (expr.IsVolatile() ||
            !std::ranges::all_of(inputs,
                                 [&](auto input) { return result.node_counts.contains(input); })) {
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
 * @brief Resolve every aggregate expression's arguments against the flattened subquery scan within
 *        @p budget
 */
std::optional<std::vector<std::vector<unique_ptr<Expression>>>> resolve_aggregate_arguments(
  duckdb::LogicalAggregate const& aggregate,
  flattened_scan const& sub,
  expansion_budget& budget)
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

/// Per scan of a plan, the number of the plan's scans, itself included, that read the same view of
/// the same source.
using source_scan_counts = std::unordered_map<duckdb::LogicalGet const*, std::size_t>;

void collect_scans(LogicalOperator const& op, std::vector<duckdb::LogicalGet const*>& scans)
{
  if (op.type == LogicalOperatorType::LOGICAL_GET) {
    scans.push_back(&op.Cast<duckdb::LogicalGet>());
  }
  for (auto const& child : op.children) {
    collect_scans(*child, scans);
  }
}

/**
 * @brief Count, for each scan of a plan, the scans that read the same view of the same source
 *
 * @param context Client context of the query
 * @param plan    Root of the plan
 * @return The count per scan of @p plan
 */
source_scan_counts count_scans_per_source(duckdb::ClientContext& context,
                                          LogicalOperator const& plan)
{
  std::vector<duckdb::LogicalGet const*> scans;
  collect_scans(plan, scans);
  source_scan_counts counts;
  for (auto const* scan : scans) {
    counts.emplace(scan, std::ranges::count_if(scans, [&](auto const* other) {
                     return same_source(context, *scan, *other);
                   }));
  }
  return counts;
}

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
/// two scans of its view (see `match_shareable_subquery`), so `counts` stays accurate for every
/// remaining scan.
struct rewriter {
  duckdb::ClientContext& context;
  duckdb::Binder& binder;
  unique_ptr<LogicalOperator>& root;
  std::optional<source_scan_counts> counts;
  std::size_t rewrites = 0;

  /**
   * @brief Decide whether the subquery joined by @p join can read its rows from the outer scan
   *        joined beside it
   *
   * Let T be the scan on the outer side of the join, with conditions P, and let the subquery's
   * ungrouped aggregate read a scan of the same view of the same table with conditions Q. When
   * every condition of P is also one of Q, the subquery's rows are T's rows that satisfy P (the
   * outer side's rows, R), narrowed by the conditions of Q that are not in P (the added
   * conditions). Aggregating R with the added conditions as `FILTER` clauses then gives the
   * subquery's result. Both sides must be a scan under filters and projections only: an outer side
   * that joins further tables, or reads T twice, does not hold R. The rest of the plan must not
   * read T's view either. That is not needed for a correct result: it keeps this rewrite from
   * stacking with subquery aggregate reuse (`reuse_subquery_aggregates`) on the same table.
   *
   * @param join Inner join or cross product of the outer scan and the subquery
   * @return The subquery and what its aggregate reads, or `std::nullopt` when the subquery cannot
   *         read the outer scan's rows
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
      if (!outer_scan || !sub_scan || !same_source(context, *outer_scan, *sub_scan)) { continue; }
      // The outer scan and the subquery's scan must be the only scans of T's view in the plan.
      if (!counts) { counts = count_scans_per_source(context, *root); }
      if (auto const count = counts->find(outer_scan);
          count == counts->end() || count->second != 2) {
        continue;
      }
      // Reject throwing subquery conditions and unpaired runtime filters before flattening or
      // copying.
      if (any_condition(*aggregate->children[0],
                        [](Expression const& expr) { return expr.CanThrow(); })) {
        continue;
      }
      if (any_condition(*aggregate->children[0], reads_runtime_filter) &&
          !any_condition(*join.children[1 - side], reads_runtime_filter)) {
        continue;
      }
      expansion_budget budget;
      auto const outer = flatten_scan(*join.children[1 - side], {}, budget);
      if (!outer) { continue; }
      // optional_filters_covered copies the outer hints to rebind them to the subquery scan.
      if (!std::ranges::all_of(outer->tree.leaves[0].optional_filters,
                               [&](auto const& hint) { return charge_copy(*hint, budget); })) {
        continue;
      }
      auto sub = flatten_scan(*aggregate->children[0], aggregate->expressions, budget);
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
      // Re-check resolved predicates in case a filter reads a throwing projection expression.
      // DuckDB pairs reordered AND/OR operands even when their short-circuit order determines
      // whether a cast throws. An added condition can also lose its guard in an aggregate FILTER.
      if (std::ranges::any_of(sub->tree.predicates,
                              [](auto const& predicate) { return predicate->CanThrow(); })) {
        continue;
      }
      auto const paired = match_predicates(outer->tree.predicates, sub->tree.predicates);
      if (!paired) { continue; }

      for (std::size_t i = 0; i < sub->tree.predicates.size(); ++i) {
        if (!(*paired)[i]) {
          result.added_conditions.push_back(std::move(sub->tree.predicates[i]));
        }
      }
      if (std::ranges::any_of(result.added_conditions, [](auto const& added_condition) {
            return reads_runtime_filter(*added_condition);
          })) {
        continue;
      }
      if (!charge_aggregate_filters(result, budget)) { continue; }
      // Added conditions can expose arguments to rows the original aggregate never read.
      if (!result.added_conditions.empty() &&
          std::ranges::any_of(result.arguments | std::views::join,
                              [](auto const& argument) { return argument->CanThrow(); })) {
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
                                               duckdb::unique_ptr<duckdb::LogicalOperator>& plan)
{
  rewriter pass{context, binder, plan};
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
