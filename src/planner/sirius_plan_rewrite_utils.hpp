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

#pragma once

#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "planner/sirius_plan_flat_tree.hpp"

#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace duckdb {
class BoundAggregateExpression;
class LogicalCTERef;
class LogicalGet;
class LogicalProjection;
}  // namespace duckdb

/**
 * @brief Building blocks shared by the subquery rewrites of the transparent path
 *
 * The following:
 * - `reuse_delim_rows_for_subquery_aggregates`
 * - `rewrite_correlated_inequality_exists`
 * - `share_scans_with_scalar_subqueries`
 * use these helpers to peel a subquery down to its scan, re-address expressions between scans of
 * one table, match a subquery's conditions to the outer query's, and materialize rows in a CTE that
 * several readers scan. Like those rewrites, every helper works on DuckDB's optimized, unresolved
 * plan, where expressions read columns through `ColumnBinding`s.
 */
namespace sirius::planner::rewrite {

/**
 * @brief Follow a column down through projections that pass it through unchanged
 *
 * @param projections Projections the column passes through, outermost first
 * @param binding     Column read above the outermost projection
 * @return The column below the innermost projection, or nothing when a projection computes the
 *         column rather than passing it through
 */
std::optional<duckdb::ColumnBinding> see_through(
  std::vector<duckdb::LogicalProjection const*> const& projections, duckdb::ColumnBinding binding);

/**
 * @brief A subquery's scan with its filters peeled off, as `peel_scan` finds it
 */
struct peeled_scan {
  duckdb::LogicalGet* get = nullptr;  ///< The scan
  duckdb::unique_ptr<duckdb::LogicalOperator>* get_owner =
    nullptr;  ///< The slot of the plan that holds 'get'
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>>
    predicates;  ///< The conditions on the scan's rows
  std::vector<duckdb::LogicalProjection const*>
    projections;  ///< The projections above the scan, outermost first
};

/**
 * @brief Peel filters and plain-column projections from a subtree down to its scan
 *
 * The plan is left unchanged; the peeled filters are copied into the result.
 *
 * @param root Slot holding the root of the subtree
 * @return The scan and its conditions, or nothing when an operator other than a filter or a
 *         projection lies above the scan, or when a condition cannot be expressed over the scan's
 *         own columns
 */
std::optional<peeled_scan> peel_scan(duckdb::unique_ptr<duckdb::LogicalOperator>& root);

/**
 * @brief Find, or add, the slot of a scan that outputs a base-table column
 *
 * @param[in,out] get  Scan to read the column from
 * @param[in]     base Base-table column to read
 * @return The slot of @p get that outputs @p base
 */
duckdb::idx_t widen(duckdb::LogicalGet& get, duckdb::idx_t base);

/**
 * @brief Whether every column an expression reads is a plain base-table column of one scan
 *
 * @param expression Expression to inspect
 * @param get        Scan the expression should read from
 * @return True when every column @p expression reads is a plain base-table column of @p get
 */
bool reads_only(duckdb::Expression const& expression, duckdb::LogicalGet const& get);

/**
 * @brief A callable that maps a column an expression reads to the column to read instead
 *
 * It returns a `std::optional<duckdb::ColumnBinding>` that is empty when the column has no
 * replacement, or a `duckdb::ColumnBinding` when a replacement always exists.
 *
 * @tparam F Type of the callable
 */
template <class F>
concept column_rebinder =
  std::is_invocable_r_v<std::optional<duckdb::ColumnBinding>, F&, duckdb::ColumnBinding>;

/**
 * @brief Replace every column an expression reads
 *
 * @param expression Expression to rewrite
 * @param rebind     Maps each column read to its replacement
 * @return @p expression reading the replacement columns, or null when a column has no replacement
 */
duckdb::unique_ptr<duckdb::Expression> rebind_columns(
  duckdb::unique_ptr<duckdb::Expression> expression, column_rebinder auto&& rebind)
{
  bool rebound = true;
  duckdb::ExpressionIterator::VisitExpressionClassMutable(
    expression,
    duckdb::ExpressionClass::BOUND_COLUMN_REF,
    [&](duckdb::unique_ptr<duckdb::Expression>& ref) {
      std::optional<duckdb::ColumnBinding> const target = rebind(flat::binding_of(*ref));
      rebound                                           = rebound && target;
      if (target) { ref = flat::column(ref->GetReturnType(), *target); }
    });
  return rebound ? std::move(expression) : nullptr;
}

/**
 * @brief Re-address an expression from one scan of a table onto another scan of that table
 *
 * Each column read keeps its base-table column.
 *
 * @param[in]     expression Expression that satisfies `reads_only` for @p from
 * @param[in]     from       Scan @p expression reads
 * @param[in,out] to         Scan to read instead, widened with any base-table column it does not
 * read yet
 * @return The re-addressed expression
 */
duckdb::unique_ptr<duckdb::Expression> move_onto(duckdb::unique_ptr<duckdb::Expression> expression,
                                                 duckdb::LogicalGet const& from,
                                                 duckdb::LogicalGet& to);

/**
 * @brief Apply a boolean operator, such as `IS NULL` or `NOT`, to one operand
 *
 * @param type    Operator to apply
 * @param operand Its operand
 * @return The boolean operator expression
 */
duckdb::unique_ptr<duckdb::Expression> unary(duckdb::ExpressionType type,
                                             duckdb::unique_ptr<duckdb::Expression> operand);

/**
 * @brief Combine two conditions with `AND` or `OR`
 *
 * A null @p a yields @p b alone, so that a conjunction can be accumulated starting from null.
 *
 * @param type `CONJUNCTION_AND` or `CONJUNCTION_OR`
 * @param a    First condition, or null
 * @param b    Second condition
 * @return The combined condition
 */
duckdb::unique_ptr<duckdb::Expression> combine_conditions(duckdb::ExpressionType type,
                                                          duckdb::unique_ptr<duckdb::Expression> a,
                                                          duckdb::unique_ptr<duckdb::Expression> b);

/**
 * @brief The aggregate an expression computes, when it is an aggregate without DISTINCT, a FILTER
 * clause or an ORDER BY
 *
 * @param expression Expression to inspect
 * @return The aggregate, or null when @p expression is not such an aggregate
 */
duckdb::BoundAggregateExpression const* plain_aggregate(duckdb::Expression const& expression);

/**
 * @brief Pair each condition of one set with a distinct, same condition of another
 *
 * Conditions are the same when `flat::same_predicate` says so, so both sets must read the same
 * columns, such as the leaf columns of two flattened trees whose leaves read the same rows.
 *
 * @param subset   Conditions to pair
 * @param superset Conditions to pair them with
 * @return Per condition of @p superset, whether it was paired, so that the unpaired ones are the
 * conditions @p superset adds; or nothing when a condition of @p subset has no pair
 */
std::optional<std::vector<bool>> match_predicates(
  std::span<duckdb::unique_ptr<duckdb::Expression> const> subset,
  std::span<duckdb::unique_ptr<duckdb::Expression> const> superset);

/**
 * @brief Drop each optional filter of one scan that another scan of the same rows lacks
 *
 * An optional filter (a Top-N dynamic filter, or a zone-map hint for an OR or an IN list) prunes
 * only rows its own scan's consumer does not need. When @p kept comes to serve the consumer of
 * @p dropped as well, an optional filter of @p kept stays only when @p dropped carries an equal one
 * on the same base-table column. Other filters of @p kept stay as they are.
 *
 * @param kept    Scan that serves both consumers
 * @param dropped Scan of the same rows that @p kept replaces
 */
void keep_shared_optional_filters(duckdb::LogicalGet& kept, duckdb::LogicalGet const& dropped);

/**
 * @brief Build a scan of the CTE that materializes some rows
 *
 * The scan outputs every column of @p rows, with the same types and estimated cardinality.
 *
 * @param scan_index  Table index of the new scan's columns
 * @param cte_index   Table index of the CTE
 * @param rows        Operator whose rows the CTE materializes
 * @param name_prefix Column names are this prefix followed by the column's position
 * @return The CTE scan
 */
duckdb::unique_ptr<duckdb::LogicalCTERef> cte_scan(duckdb::TableIndex scan_index,
                                                   duckdb::TableIndex cte_index,
                                                   duckdb::LogicalOperator const& rows,
                                                   std::string_view name_prefix);

/**
 * @brief Materialize rows in a CTE read by the `cte_scan`s of a consumer
 *
 * The CTE outputs what @p consumer outputs, with its estimated cardinality, and has its operator
 * types resolved.
 *
 * @param name_prefix The CTE's name is this prefix followed by @p cte_index
 * @param cte_index   Table index of the CTE
 * @param definition  Rows to materialize, with resolved operator types
 * @param consumer    Plan that reads the rows; it must hold every scan of the CTE
 * @return The CTE operator
 */
duckdb::unique_ptr<duckdb::LogicalOperator> materialize(
  std::string_view name_prefix,
  duckdb::TableIndex cte_index,
  duckdb::unique_ptr<duckdb::LogicalOperator> definition,
  duckdb::unique_ptr<duckdb::LogicalOperator> consumer);

}  // namespace sirius::planner::rewrite
