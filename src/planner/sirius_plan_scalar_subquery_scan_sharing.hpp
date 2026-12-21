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
 * @param context            Client context of the query
 * @param binder             Binder that hands out the table indexes of the new CTE and its scans
 * @param plan               Root of the plan to rewrite in place
 * @param read_view_captures Optional counter receiving the number of scan read views captured
 *                           during this pass
 * @return The number of subqueries rewritten
 */
[[nodiscard]] std::size_t share_scans_with_scalar_subqueries(
  duckdb::ClientContext& context,
  duckdb::Binder& binder,
  duckdb::unique_ptr<duckdb::LogicalOperator>& plan,
  std::size_t* read_view_captures = nullptr);

}  // namespace sirius::planner
