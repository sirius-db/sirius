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

#include <cstddef>

namespace duckdb {
class Binder;
class ClientContext;
class LogicalOperator;
}  // namespace duckdb

namespace sirius::planner {

/// Compute two aggregates from one pass over their tables when one reads the rows of the other
/// under further restrictions: more joined tables, more conditions, or an `IN` subquery.
///
///   AGGREGATE sum(x) <- R                    CTE c = AGGREGATE(GROUP BY k: sum(x)) <- R
///   AGGREGATE sum(x) <- R JOIN P ON k   ->   AGGREGATE sum(c.x) <- c
///                                            AGGREGATE sum(c.x) <- c JOIN P ON k
///
/// `k` holds every column of `R` that something above it reads. Rows of `R` that agree on `k` meet
/// the same rows of `P` and the same conditions, so they can be added up first.
///
/// Runs on DuckDB's own plan before its optimizer. Each edit is decided and built in full before it
/// changes the plan, so the plan is valid whenever this throws. Returns the number of pairs shared.
std::size_t share_contained_aggregates(duckdb::ClientContext& context,
                                       duckdb::Binder& binder,
                                       duckdb::LogicalOperator& plan);

}  // namespace sirius::planner
