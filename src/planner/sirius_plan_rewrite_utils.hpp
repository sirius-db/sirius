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
#include "duckdb/planner/logical_operator.hpp"

#include <optional>
#include <string_view>
#include <vector>

namespace duckdb {
class LogicalCTERef;
class LogicalGet;
class LogicalProjection;
}  // namespace duckdb

/**
 * @brief Building blocks shared by the subquery rewrites of the transparent path
 *
 * `reuse_delim_rows_for_subquery_aggregates` and `rewrite_correlated_inequality_exists` use these
 * helpers to peel a subquery down to its scan, re-address expressions between scans of one table,
 * and materialize rows in a CTE that several readers scan. Like those rewrites, every helper works
 * on DuckDB's optimized, unresolved plan, where expressions read columns through `ColumnBinding`s.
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
  /**
   * @brief The scan
   */
  duckdb::LogicalGet* get = nullptr;
  /**
   * @brief The slot of the plan that holds `get`
   */
  duckdb::unique_ptr<duckdb::LogicalOperator>* get_owner = nullptr;
  /**
   * @brief Every condition on the scan's rows, over the scan's own columns
   *
   * The conditions come from the filters above the scan and from its pushed-down table filters.
   */
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> predicates;
  /**
   * @brief The projections above the scan, outermost first
   */
  std::vector<duckdb::LogicalProjection const*> projections;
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
duckdb::unique_ptr<duckdb::Expression> both(duckdb::ExpressionType type,
                                            duckdb::unique_ptr<duckdb::Expression> a,
                                            duckdb::unique_ptr<duckdb::Expression> b);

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
