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

#include "duckdb/common/typedefs.hpp"
#include "duckdb/common/unique_ptr.hpp"

#include <cstddef>

namespace duckdb {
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
 * joins or cross products over scans that hold the same rows (`flat::same_relation`), and the
 * region kept as the definition outputs every column of the other. The projection rebuilds the
 * removed region's output columns in their order, so nothing above it changes.
 *
 * Call after `convert_mark_joins` and before `duckdb::ColumnBindingResolver`. New table indexes
 * are above every index in @p plan and at least @p reserved_table_indices, the indexes the caller
 * keeps state for outside the plan (`delim_cte_proofs::table_index_bound`). If it throws, discard
 * the plan.
 *
 * Each removed scan reads the same view as a scan the plan keeps, which read-view validation
 * accepts as a plan that reads an identical view fewer times.
 *
 * @param context The client context, used to compare the scans' read views
 * @param plan The optimized logical plan, edited in place
 * @param reserved_table_indices The lowest table index a new operator may take
 * @return The number of pairs of joins now computed once, 0 when nothing was rewritten
 */
[[nodiscard]] std::size_t share_equal_joins(duckdb::ClientContext& context,
                                            duckdb::unique_ptr<duckdb::LogicalOperator>& plan,
                                            duckdb::idx_t reserved_table_indices);

}  // namespace sirius::planner
