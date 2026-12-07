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

#include "duckdb/common/types.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"

#include <cstdint>

namespace duckdb {
class ClientContext;
}  // namespace duckdb

namespace sirius::planner {

/**
 * @brief Binds DuckDB's built-in aggregate @p name over one argument, with an optional FILTER, as
 * the binder would for a query that calls it.
 *
 * The function comes from the host's system catalog.
 *
 * @throws duckdb::Exception when the aggregate has no overload for @p type
 *
 * @param context The client context whose catalog holds the aggregate
 * @param name The aggregate's name, such as `sum`
 * @param type The type of @p argument
 * @param argument The aggregate's argument
 * @param filter The FILTER condition, or null for none
 * @return The bound aggregate
 */
[[nodiscard]] duckdb::unique_ptr<duckdb::BoundAggregateExpression> bind_builtin_aggregate(
  duckdb::ClientContext& context,
  char const* name,
  duckdb::LogicalType const& type,
  duckdb::unique_ptr<duckdb::Expression> argument,
  duckdb::unique_ptr<duckdb::Expression> filter = nullptr);

/**
 * @brief Binds DuckDB's built-in aggregate @p name over @p arguments, as the binder would for a
 *        query that calls it.
 *
 * @throws duckdb::Exception when the aggregate has no overload for the arguments' types
 *
 * @param context The client context whose catalog holds the aggregate
 * @param name The aggregate's name, such as `count_star`, which takes no argument
 * @param arguments The aggregate's arguments
 * @return The bound aggregate
 */
[[nodiscard]] duckdb::unique_ptr<duckdb::BoundAggregateExpression> bind_builtin_aggregate(
  duckdb::ClientContext& context,
  char const* name,
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> arguments);

/**
 * @brief Whether a final group can combine subtotals from different partial-aggregation keys.
 *
 * This distinction is necessary for floating-point aggregates, where `MULTIPLE_KEYS_PER_GROUP` can
 * produce inconsistent results. See `sum_blocker` for more details.
 */
enum class sum_grouping : std::uint8_t {
  SINGLE_KEY_PER_GROUP,    ///< Each final group draws from at most one partial key.
  MULTIPLE_KEYS_PER_GROUP  ///< A final group may draw from more than one partial key.
};

/**
 * @brief Returns the reason a `SUM` cannot be split into per-key subtotals and a final `SUM`.
 *
 * The unrewritten `SUM` already returns a 128-bit result for these inputs. Signed integers up to
 * 64 bits sum to `HUGEINT`, and `DECIMAL(p, s)` inputs with `p <= 18` sum to `DECIMAL(38, s)`.
 * Both result types can combine subtotals exactly. For `HUGEINT` and wider decimal inputs, the GPU
 * can reject a subtotal whose accumulation risks overflowing 128 bits.
 *
 * GPU floating-point sums already allow the addition order to vary within a group. When a final
 * group spans several keys, the rewrite forces each key's values to be added first. That can
 * round away a value or overflow a subtotal before values from another key can cancel it, so
 * the planner permits floating-point inputs only when each final group stays within one key.
 *
 * @param argument The input type of the original `SUM`
 * @param grouping Whether a final group can span several partial-aggregation keys
 * @return A blocker such as `"sum:floating"`, or `nullptr` when this check permits the rewrite
 */
[[nodiscard]] char const* sum_blocker(duckdb::LogicalType const& argument, sum_grouping grouping);

/**
 * @brief Whether @p expression is non-throwing or can fail only through allowed arithmetic.
 *
 * Partial-aggregate pushdown accepts possible overflow from `+`, `-`, and `*` so it can move
 * computed inputs below a join. The check also accepts these operations inside `CASE`, `AND`, `OR`,
 * and scalar functions that cannot themselves throw. It rejects other potential failures, such as a
 * cast that can fail on invalid input.
 *
 * So NOTE: An accepted expression can still overflow on a row the join would have discarded.
 * Rewrites that require non-throwing arguments, such as appending a new partial before `HAVING`,
 * check `Expression::CanThrow()` directly.
 *
 * @param expression The aggregate argument to check
 * @return Whether the argument passes the pushdown rule for potential runtime errors
 */
[[nodiscard]] bool fails_only_through_arithmetic(duckdb::Expression const& expression);

}  // namespace sirius::planner
