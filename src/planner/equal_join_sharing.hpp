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
 * @brief Computes two equal inner-join regions under one operator once, as a materialized CTE read
 *        in both places.
 *
 * DuckDB's common-subplan optimizer does not share the two joins over Parquet scans, so both are
 * computed:
 *
 * ```
 * BEFORE                                  AFTER
 * SLOT (any operator with two children)   CTE c
 *  |- ...single-child operators... - A     |- A                                (the definition)
 *  `- ...single-child operators... - B     `- SLOT                             (the consumer)
 *                                              |- ...single-child operators... - CTE_REF c
 *                                              `- ...single-child operators... - PROJECTION
 *                                                                                `- CTE_REF c
 * ```
 *
 * Fires when the first operators with other than one child below SLOT's two children are inner
 * joins or cross products over scans that hold the same rows (`flat::same_relation`), with no
 * predicate or column that can throw, and the region kept as the definition has cardinality
 * estimates on its root and leaf scans, does not estimate more output rows than its largest leaf
 * scan, and outputs every column of the other. Each scan of the definition keeps only the optional
 * filters its paired scan in the removed region also has, so a Top-N's dynamic filter on one side
 * only, or different ones on the two sides, are removed. The projection rebuilds the removed
 * region's output columns in their order, so nothing above it changes.
 *
 * Call after `convert_mark_joins` and before `duckdb::ColumnBindingResolver`. The optimizer hook
 * runs sharing after subquery aggregate reuse and partial aggregate pushdown. New table indexes
 * are allocated from @p binder, strictly above every index already bound in @p plan (including any
 * pre-optimizer CTE reads recorded in `delim_cte_proofs`) and leaving @p binder strictly past them
 * for subsequent passes. If it throws, discard the plan.
 *
 * Each removed scan reads the same view as a scan the plan keeps, which read-view validation
 * accepts as a plan that reads an identical view fewer times.
 *
 * @param context The client context, used to compare the scans' read views
 * @param binder The statement's binder, from which new table indexes are allocated
 * @param plan The optimized logical plan, edited in place
 * @return The number of pairs of joins now computed once, 0 when nothing was rewritten
 */
[[nodiscard]] std::size_t share_equal_joins(duckdb::ClientContext& context,
                                            duckdb::Binder& binder,
                                            duckdb::unique_ptr<duckdb::LogicalOperator>& plan);

/**
 * @brief Computes equal aggregates over scans once, as a materialized CTE read in every place.
 *
 * DuckDB's common-subplan optimizer does this for its own tables, but skips Parquet scans. TPC-DS
 * q44 and q65 each write one `GROUP BY` subquery twice.
 *
 * Two aggregates are equal when their inputs hold the same rows (`flat::same_relation`), with no
 * predicate or column that can throw, and they group by the same values. The one that computes the
 * most becomes the definition; the others may compute a subset of it. Unlike `share_equal_joins`,
 * they can stand anywhere below a common operator with two children, in any number.
 *
 * Call it before `share_equal_joins`, which would share the larger input of two equal aggregates.
 * The same rules for the caller hold.
 *
 * @return The number of aggregates removed, 0 when nothing was rewritten
 */
[[nodiscard]] std::size_t share_equal_aggregates(duckdb::ClientContext& context,
                                                 duckdb::Binder& binder,
                                                 duckdb::unique_ptr<duckdb::LogicalOperator>& plan);

}  // namespace sirius::planner
