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

#include <cstddef>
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
 * @brief Whether @p function is DuckDB's built-in COUNT overload of @p arity arguments.
 *
 * Compares the bound callbacks against the host system catalog's overload. The loadable extension
 * carries its own hidden DuckDB copy, so callbacks obtained from this DSO (e.g.
 * CountStarFun::GetFunction()) have different addresses from the host-bound ones; only two
 * host-owned function objects compare equal. This also rejects user aggregates that reuse COUNT's
 * name.
 *
 * @param context The client context whose system catalog holds COUNT
 * @param function The bound aggregate to check
 * @param arity 1 for COUNT(col), 0 for COUNT(*)
 */
[[nodiscard]] bool is_host_builtin_count(duckdb::ClientContext& context,
                                         duckdb::BoundAggregateFunction const& function,
                                         std::size_t arity);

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
 * @brief Whether the GPU can compute @p aggregate with a FILTER clause, which it does by turning
 * the rows the FILTER drops into NULL inputs.
 *
 * That takes an unordered aggregate that skips NULLs. COUNT(DISTINCT) is one: its COLLECT_SET
 * excludes NULLs, so the masked rows never reach the set. The GPU runs no other DISTINCT aggregate.
 * The input must not be nested, such as the STRUCT of COUNT(DISTINCT (a, b)): the GPU evaluator has
 * no scalar of a nested type for the NULL.
 *
 * @param aggregate The aggregate; a FILTER it has already is not looked at
 */
[[nodiscard]] bool supports_aggregate_filter(duckdb::BoundAggregateExpression const& aggregate);

}  // namespace sirius::planner
