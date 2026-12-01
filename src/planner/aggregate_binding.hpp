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
 * @brief Tells why the results of a SUM over @p argument are not added up.
 *
 * The sum of sums of integers of up to 64 bits, or of DECIMALs of up to 18 digits, is the same
 * total in the same type, and the GPU never refuses it. It can refuse a 128-bit sum, and below the
 * join one huge value on a key that matches nothing would then send to the CPU a query it answers
 * today.
 *
 * A floating-point sum depends on the order of addition, which the GPU does not fix. Adding per key
 * first is one more order only while each group above takes its rows from a single key: were
 * several keys to share a group, each could overflow alone where their sum would not.
 *
 * @param argument The type SUM adds up
 * @return The reason, or null when the results are added up
 */
[[nodiscard]] char const* sum_blocker(duckdb::LogicalType const& argument);

}  // namespace sirius::planner
