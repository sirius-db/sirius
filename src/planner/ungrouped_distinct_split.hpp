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
#include "duckdb/common/vector.hpp"
#include "expression/ast/node.hpp"

#include <memory>
#include <optional>

namespace duckdb {
class ClientContext;
class LogicalAggregate;
}  // namespace duckdb

namespace sirius::planner {

/// An ungrouped aggregate computed in two steps (see split_ungrouped_distinct).
struct ungrouped_distinct_split {
  /// The ungrouped aggregate over the one grouped by the distinct column.
  duckdb::unique_ptr<duckdb::LogicalAggregate> aggregate;
  /// The original results over @c aggregate's output, one per original aggregate.
  duckdb::vector<std::unique_ptr<sirius::ast::node>> outputs;
};

/**
 * @brief Computes an ungrouped COUNT(DISTINCT d) from an aggregate grouped by d.
 *
 * `count(DISTINCT d), sum(x), avg(y), count(*)` becomes a GROUP BY d of `sum(x), sum(y), count(y),
 * count(*)` under an ungrouped `count(d)` and sums of those. No step holds a set of values, so
 * several workers share both: the groups meet by d, and each worker sends one row of counts and
 * sums.
 *
 * An AVG divides its sum by its count in DOUBLE, so it can differ from the unsplit aggregate in the
 * last bit.
 *
 * Left alone: COUNT(DISTINCT) of more than one expression or with a FILTER, and any aggregate
 * beside it other than COUNT, SUM, AVG, MIN and MAX, or whose sum cannot be split (`sum_blocker`):
 * a floating-point one, for example.
 *
 * @param context The client context whose catalog holds the aggregates
 * @param op An aggregate with resolved column references. Its input moves into the result.
 * @return The two steps, or nullopt, with @p op unchanged, when it is left alone
 */
[[nodiscard]] std::optional<ungrouped_distinct_split> split_ungrouped_distinct(
  duckdb::ClientContext& context, duckdb::LogicalAggregate& op);

}  // namespace sirius::planner
