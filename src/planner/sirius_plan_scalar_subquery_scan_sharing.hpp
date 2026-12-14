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

#include "duckdb/common/unique_ptr.hpp"

#include <cstddef>

namespace duckdb {
class Binder;
class ClientContext;
class LogicalOperator;
}  // namespace duckdb

namespace sirius::planner {

namespace scan_sharing {

/**
 * @brief A budget for the number of expression nodes that the optimizer may copy during exploration
 *        of candidate joins for scan sharing.
 *
 * 2 techniques to bound the expansion of the plan tree are used:
 *  - selective resolution: refuse to expand expressions that are not needed to determine the
 *    validity of any potential scan sharing
 *  - expansion budget (this): bound the total number of nodes copied for one candidate join
 *
 * @invariant Both scans and all aggregate filters share one budget per candidate.
 * Each successful call to @c consume permanently deducts its charge. A failed call
 * leaves the balance unchanged. The matcher discards the candidate on failure, so
 * earlier charges never need to be rolled back.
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

}  // namespace scan_sharing

/**
 * @brief Compute each uncorrelated scalar aggregate subquery from the outer query's scan of the
 *        same table, so that the table is scanned once.
 *
 * When an inner join or cross product joins the one-row result of an ungrouped aggregate (scalar
 * subquery) to the rows of a scan, and the rows the aggregate reads are those same rows narrowed by
 * the subquery's added conditions, the rewrite materializes the scan's rows once in a CTE. One scan
 * of the CTE replaces the outer scan; the other feeds the aggregate, whose added conditions become
 * `FILTER` clauses on its aggregates. The CTE wraps the join, so the aggregate reads every row of
 * the scan before any operator above the join, such as an anti-join, removes some.
 *
 * Works on DuckDB's optimized, unresolved plan, like the other subquery rewrites of the transparent
 * path. The aggregate keeps its table indexes and result types, so nothing above it changes.
 *
 * @param context Client context of the query
 * @param binder  Binder that hands out the table indexes of the new CTE and its scans
 * @param plan    Root of the plan to rewrite in place
 * @return The number of subqueries rewritten
 */
std::size_t share_scans_with_scalar_subqueries(duckdb::ClientContext& context,
                                               duckdb::Binder& binder,
                                               duckdb::unique_ptr<duckdb::LogicalOperator>& plan);

}  // namespace sirius::planner
