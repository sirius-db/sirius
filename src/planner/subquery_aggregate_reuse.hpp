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

#include <duckdb/common/unique_ptr.hpp>

#include <cstddef>

namespace duckdb {
class Binder;
class ClientContext;
class LogicalOperator;
}  // namespace duckdb

namespace sirius::planner {

/**
 * @brief Rewrites Sirius's copy of DuckDB's optimized plan so that an aggregate takes its per-key
 * values from an IN subquery that already aggregated the same rows by that key.
 *
 * For tables `t(k, v)` and `d(id)`, the rewrite turns the first query's plan into the second's:
 * @code{.sql}
 * -- Before: t is read by both the outer query and the IN subquery.
 * SELECT d.id,
 *        SUM(t.v) AS total,
 *        COUNT(*) AS n
 * FROM d
 * JOIN t ON t.k = d.id
 * WHERE d.id IN (SELECT t.k
 *                FROM t
 *                GROUP BY t.k
 *                HAVING SUM(t.v) > value_literal)
 * GROUP BY d.id;
 *
 * -- After: the subquery's per-key partial aggregates are carried up and combined.
 * SELECT d.id,
 *        SUM(s.total) AS total,
 *        CAST(SUM(s.n) AS BIGINT) AS n
 * FROM d
 * JOIN (SELECT t.k,
 *              SUM(t.v) AS total,
 *              COUNT(*) AS n
 *        FROM t
 *        GROUP BY t.k
 *        HAVING SUM(t.v) > value_literal) s
 *   ON s.k = d.id
 * GROUP BY d.id;
 * @endcode
 *
 * The subquery emits one row per qualifying key. The replacement inner join emits each qualifying
 * probe row with a non-NULL key once, and its partial aggregates cover exactly the rows the removed
 * join matched. The rewrite applies when:
 * - the outer join is an INNER join on one or more `=` between plain columns, one side of which,
 *   `L`, holds the same rows as the subquery aggregate's input (`flat::same_relation`), and the
 *   subquery groups by exactly the columns of `L` the join compares;
 * - the membership join compares those probe keys with `=` or `IS NOT DISTINCT FROM`. The
 *   replacement uses `=` to preserve the removed inner join's exclusion of NULL probe keys.
 *   Rejecting NULL keys earlier requires a path free of volatile or fallible expressions.
 * - only projections, filters, inner joins and cross products lie between the outer aggregate and
 *   the outer join, and they and the outer groups read `L` only through those key columns, whose
 *   type's `=` must then imply identical values;
 * - every outer aggregate is a plain SUM of an exactly summed type
 *   (`sum_blocker(..., sum_grouping::MULTIPLE_KEYS_PER_GROUP)`), COUNT, COUNT(*), MIN or MAX over
 *   columns of `L`. Missing partials are appended to the subquery aggregate when its input emits
 *   the columns they read and their arguments contain no casts and cannot throw before HAVING
 *   filters the groups.
 *
 * Call after `convert_mark_joins` and before `ColumnBindingResolver`. The rewrite checks the full
 * match before editing the plan. If it throws, the plan is left partly rewritten; discard it.
 *
 * Each reuse removes reads whose views duplicate ones the plan still reads, so read-view
 * validation needs no record of them.
 *
 * @param context The client context, for binding the replacement aggregates
 * @param binder The query's binder, for the table index of a projection added above an aggregate
 * @param plan The plan to rewrite in place
 * @return The number of IN subqueries whose aggregates were reused
 */
[[nodiscard]] std::size_t reuse_subquery_aggregates(
  duckdb::ClientContext& context,
  duckdb::Binder& binder,
  duckdb::unique_ptr<duckdb::LogicalOperator>& plan);

}  // namespace sirius::planner
