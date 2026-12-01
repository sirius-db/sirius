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

#include "op/sirius_physical_operator.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/main/config.hpp>
#include <duckdb/main/settings.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/planner.hpp>

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

/**
 * @file
 * @brief Plan a query the way the transparent path sees it, so that a planner test can apply a plan
 * rewrite of `src/planner` to it and inspect the result
 */
namespace sirius::test {

/**
 * @brief Plan and optimize a query, hand the optimized plan to a rewrite, then hand the result to a
 * consumer
 *
 * Runs inside a transaction, with DuckDB's `IN_CLAUSE` and `COMPRESSED_MATERIALIZATION` optimizers
 * disabled as Sirius disables them, so that the plan has the shape the transparent path's rewrites
 * see. DuckDB's optimizer runs only when the connection enables it. After the rewrite, the plan's
 * operator types are resolved and its column bindings are verified, without resolving them. The
 * connection's disabled optimizers are restored, and the transaction committed, or rolled back when
 * a callable throws.
 *
 * @tparam Rewrite Callable taking the `duckdb::ClientContext&`, the `duckdb::Binder&` that planned
 * the query, and the `duckdb::unique_ptr<duckdb::LogicalOperator>&` plan
 * @tparam Consume Callable taking the `duckdb::ClientContext&` and the
 * `duckdb::unique_ptr<duckdb::LogicalOperator>&` plan
 * @param con           Connection to plan @p query on
 * @param query         SQL query to plan
 * @param rewrite       Rewrites the optimized plan in place
 * @param consume       Receives the rewritten plan
 * @param also_disabled Further optimizers to disable while planning
 */
template <class Rewrite, class Consume>
void with_rewritten_plan(duckdb::Connection& con,
                         std::string const& query,
                         Rewrite&& rewrite,
                         Consume&& consume,
                         std::vector<duckdb::OptimizerType> const& also_disabled = {})
{
  auto& context            = *con.context;
  auto& disabled           = duckdb::DBConfig::GetConfig(context).options.disabled_optimizers;
  auto const original      = disabled;
  auto const restore_flags = [&] { disabled = original; };
  disabled.insert(duckdb::OptimizerType::IN_CLAUSE);
  disabled.insert(duckdb::OptimizerType::COMPRESSED_MATERIALIZATION);
  disabled.insert(also_disabled.begin(), also_disabled.end());

  con.Query("BEGIN TRANSACTION");
  try {
    duckdb::Parser parser(context);
    parser.ParseQuery(query);
    REQUIRE(!parser.statements.empty());

    duckdb::Planner planner(context);
    planner.CreatePlan(std::move(parser.statements[0]));
    REQUIRE(planner.plan);
    auto plan = std::move(planner.plan);
    if (duckdb::Settings::Get<duckdb::EnableOptimizerSetting>(context)) {
      duckdb::Optimizer optimizer(*planner.binder, context);
      plan = optimizer.Optimize(std::move(plan));
    }
    rewrite(context, *planner.binder, plan);
    plan->ResolveOperatorTypes();
    duckdb::ColumnBindingResolver verifier(true);
    verifier.VisitOperator(*plan);
    consume(context, plan);
  } catch (...) {
    con.Query("ROLLBACK");
    restore_flags();
    throw;
  }
  con.Query("COMMIT");
  restore_flags();
}

/**
 * @brief Replace the column bindings of a logical plan by the positions they read, as DuckDB does
 * before it builds a physical plan
 *
 * @param plan Logical plan whose operator types are resolved
 */
inline void resolve_bindings(duckdb::LogicalOperator& plan)
{
  duckdb::ColumnBindingResolver resolver;
  resolver.VisitOperator(plan);
}

/**
 * @brief Collect the operators of a physical plan that have one type
 *
 * @param root Root of the physical plan, or null
 * @param type Operator type to collect
 * @return The operators of type @p type, in depth-first order from @p root
 */
inline std::vector<sirius::op::sirius_physical_operator*> collect_operators(
  sirius::op::sirius_physical_operator* root, sirius::op::SiriusPhysicalOperatorType type)
{
  std::vector<sirius::op::sirius_physical_operator*> found;
  auto const visit = [&](auto const& self, sirius::op::sirius_physical_operator* op) -> void {
    if (!op) { return; }
    if (op->type == type) { found.push_back(op); }
    for (auto const& child : op->children) {
      self(self, child.get());
    }
  };
  visit(visit, root);
  return found;
}

/**
 * @brief Count the operators of a physical plan that have one type
 *
 * @param root Root of the physical plan, or null
 * @param type Operator type to count
 * @return The number of operators of type @p type
 */
inline std::size_t count_operators(sirius::op::sirius_physical_operator* root,
                                   sirius::op::SiriusPhysicalOperatorType type)
{
  return collect_operators(root, type).size();
}

}  // namespace sirius::test
