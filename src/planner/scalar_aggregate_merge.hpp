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

#include <cstddef>

namespace duckdb {
class Binder;
class ClientContext;
class LogicalOperator;
}  // namespace duckdb

namespace sirius::planner {

/// Compute aggregates without GROUP BY over the same tables in one pass over them.
///
///   CROSS_PRODUCT                               AGGREGATE avg(x) FILTER (WHERE q <= 20),
///    ├─ AGGREGATE avg(x) <- q <= 20 <- T   ->             avg(y) FILTER (WHERE q > 20)
///    └─ AGGREGATE avg(y) <- q > 20 <- T          └─ q <= 20 OR q > 20 <- T
///
/// Such an aggregate returns one row whatever it reads, so its place in a cross product does not
/// matter. The conditions all the aggregates share stay below the merged one; the others become its
/// FILTER clauses.
///
/// Runs on DuckDB's own plan before its optimizer, which then pushes the filters down and orders
/// the joins. Each merge is decided and built in full before it changes the plan, so the plan is
/// valid whenever this throws. Returns the number of aggregates merged into another one.
std::size_t merge_scalar_aggregates(duckdb::ClientContext& context,
                                    duckdb::Binder& binder,
                                    duckdb::LogicalOperator& plan);

}  // namespace sirius::planner
