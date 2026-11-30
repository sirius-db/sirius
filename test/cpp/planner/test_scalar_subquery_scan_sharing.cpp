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

#include "op/sirius_physical_operator.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "planner/sirius_plan_scalar_subquery_scan_sharing.hpp"
#include "sirius_context.hpp"
#include "utils/parquet_fixture_utils.hpp"
#include "utils/scoped_sirius_setting.hpp"
#include "utils/sirius_test_env.hpp"
#include "utils/tpch_queries.hpp"
#include "utils/transparent_execution_test_utils.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/main/config.hpp>
#include <duckdb/main/settings.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/expression/bound_aggregate_expression.hpp>
#include <duckdb/planner/operator/logical_aggregate.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/planner.hpp>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>

using namespace duckdb;
using T = sirius::op::SiriusPhysicalOperatorType;

namespace {

/**
 * @brief Parse and optimize @p query, apply the rewrite when @p rewrite is set, then resolve it and
 * hand the logical plan to @p consume inside a transaction
 *
 * @tparam Consume Callable taking the `ClientContext&` and the resolved plan
 * @param con     Connection to run @p query on
 * @param query   SQL query to plan
 * @param rewrite Whether to apply `share_scans_with_scalar_subqueries`
 * @param consume Receives the resolved logical plan
 * @return The number of subqueries rewritten
 */
template <class Consume>
std::size_t with_resolved_plan(Connection& con,
                               std::string const& query,
                               bool rewrite,
                               Consume&& consume)
{
  std::size_t rewrites = 0;
  auto& context        = *con.context;

  auto original_disabled = DBConfig::GetConfig(context).options.disabled_optimizers;
  auto& disabled         = DBConfig::GetConfig(context).options.disabled_optimizers;
  disabled.insert(OptimizerType::IN_CLAUSE);
  disabled.insert(OptimizerType::COMPRESSED_MATERIALIZATION);

  con.Query("BEGIN TRANSACTION");
  try {
    Parser parser(context);
    parser.ParseQuery(query);
    REQUIRE(!parser.statements.empty());

    Planner planner(context);
    planner.CreatePlan(std::move(parser.statements[0]));
    REQUIRE(planner.plan);
    auto plan = std::move(planner.plan);
    Optimizer optimizer(*planner.binder, context);
    plan = optimizer.Optimize(std::move(plan));
    if (rewrite) {
      rewrites =
        sirius::planner::share_scans_with_scalar_subqueries(context, *planner.binder, plan);
    }
    plan->ResolveOperatorTypes();
    duckdb::ColumnBindingResolver verifier(true);
    verifier.VisitOperator(*plan);
    ColumnBindingResolver resolver;
    resolver.VisitOperator(*plan);
    consume(context, plan);
  } catch (...) {
    con.Query("ROLLBACK");
    DBConfig::GetConfig(context).options.disabled_optimizers = original_disabled;
    throw;
  }
  con.Query("COMMIT");
  DBConfig::GetConfig(context).options.disabled_optimizers = original_disabled;
  return rewrites;
}

std::size_t count(sirius::op::sirius_physical_operator const* root, T type)
{
  if (!root) { return 0; }
  std::size_t found = root->type == type ? 1 : 0;
  for (auto const& child : root->children) {
    found += count(child.get(), type);
  }
  return found;
}

/**
 * @brief Count the scans in a logical plan of the table, or Parquet file, that has the column @p
 * column
 *
 * @param op     Root of the logical plan
 * @param column Name of a column of the scanned table
 * @return The number of such scans
 */
std::size_t scans_of(LogicalOperator const& op, std::string const& column)
{
  std::size_t found = 0;
  if (op.type == LogicalOperatorType::LOGICAL_GET) {
    auto const& names = op.Cast<LogicalGet>().names;
    found = std::ranges::any_of(names, [&](auto const& name) { return name == column; }) ? 1 : 0;
  }
  for (auto const& child : op.children) {
    found += scans_of(*child, column);
  }
  return found;
}

/**
 * @brief Whether any aggregate of the plan carries a FILTER clause
 *
 * @param op Root of the logical plan
 * @return true if some aggregate carries a FILTER clause
 */
bool has_aggregate_filter(LogicalOperator const& op)
{
  if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
      std::ranges::any_of(op.Cast<LogicalAggregate>().expressions, [](auto const& expression) {
        return expression->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE &&
               expression->template Cast<BoundAggregateExpression>().GetFilter() != nullptr;
      })) {
    return true;
  }
  return std::ranges::any_of(op.children,
                             [](auto const& child) { return has_aggregate_filter(*child); });
}

std::string replace_all(std::string text, std::string const& from, std::string const& to)
{
  for (auto at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) {
    text.replace(at, from.size(), to);
  }
  return text;
}

/**
 * @brief TPC-H q22 over the Parquet views of `customer` and `orders`
 *
 * @return The SQL text of the query
 */
std::string parquet_q22()
{
  return replace_all(
    replace_all(sirius::test::kTpchQ22, "customer", "pq_customer"), "orders", "pq_orders");
}

struct scan_sharing_fixture {
  scan_sharing_fixture()
  {
    auto cfg = std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test" / "cpp" / "config" / "data" /
               "minimal.yaml";
    // The GPU seq_scan ingestible requires a single-file block manager: an on-disk database.
    db  = sirius::test::open_sirius_db(db_dir.file("scan_sharing.db").c_str(), cfg);
    con = std::make_unique<Connection>(*db);
    for (std::string const& sql :
         {std::string{"CREATE TABLE customer (c_custkey BIGINT, c_phone VARCHAR, "
                      "c_acctbal DECIMAL(15, 2), c_nationkey INTEGER, c_name VARCHAR)"},
          std::string{"INSERT INTO customer SELECT range, (10 + range % 25) || '-555-' || range, "
                      "(range % 2000) - 500.25, range % 25, 'C' || range FROM range(1, 3001)"},
          std::string{"CREATE TABLE customer_copy AS SELECT * FROM customer"},
          std::string{"CREATE TABLE orders (o_orderkey BIGINT, o_custkey BIGINT)"},
          std::string{"INSERT INTO orders SELECT range, (range * 7) % 3000 + 1 FROM range(5000)"},
          "COPY customer TO " + files.file_literal("customer.parquet") + " (FORMAT PARQUET)",
          "COPY orders TO " + files.file_literal("orders.parquet") + " (FORMAT PARQUET)",
          "CREATE VIEW pq_customer AS SELECT * FROM read_parquet(" +
            files.file_literal("customer.parquet") + ")",
          "CREATE VIEW pq_orders AS SELECT * FROM read_parquet(" +
            files.file_literal("orders.parquet") + ")"}) {
      auto result = con->Query(sql);
      INFO(sql);
      REQUIRE_FALSE(result->HasError());
    }
  }

  std::size_t rewrites(std::string const& query)
  {
    return with_resolved_plan(*con, query, true, [](ClientContext&, auto&) {});
  }

  /**
   * @brief Print @p query's logical plan, with or without the rewrite
   *
   * @param query   SQL query to plan
   * @param rewrite Whether to apply the rewrite
   * @return The printed plan
   */
  std::string printed(std::string const& query, bool rewrite)
  {
    std::string text;
    with_resolved_plan(
      *con, query, rewrite, [&](ClientContext&, auto& plan) { text = plan->ToString(); });
    return text;
  }

  /**
   * @brief Count the scans of a table, with the rewrite
   *
   * @param query  SQL query to plan
   * @param column Name of a column of the table whose scans to count
   * @return The scans of the table with @p column, then of every table on the GPU
   */
  std::pair<std::size_t, std::size_t> scans(std::string const& query, std::string const& column)
  {
    std::size_t logical = 0, physical = 0;
    with_resolved_plan(*con, query, true, [&](ClientContext& context, auto& plan) {
      logical = scans_of(*plan, column);
      sirius::planner::sirius_physical_plan_generator gen(context);
      auto const operators = gen.create_plan(std::move(plan));
      REQUIRE(operators);
      physical = count(operators.get(), T::GPU_SCAN);
    });
    return {logical, physical};
  }

  bool filtered(std::string const& query)
  {
    bool any = false;
    with_resolved_plan(
      *con, query, true, [&](ClientContext&, auto& plan) { any = has_aggregate_filter(*plan); });
    return any;
  }

  /**
   * @brief Plan @p query, keeping DuckDB's plan and the copy the transparent path captured from it
   *
   * Both have their column bindings resolved, as DuckDB resolves its own plan, so that they print
   * alike.
   *
   * @param query SQL query to plan
   * @return The plan DuckDB keeps, then the captured copy
   */
  std::pair<unique_ptr<LogicalOperator>, unique_ptr<LogicalOperator>> captured(
    std::string const& query)
  {
    auto original = con->ExtractPlan(query);
    REQUIRE(original);
    auto state = get_sirius_connection_state(*con->context);
    REQUIRE(state);
    auto copy = state->take_captured_plan_if_current();
    REQUIRE(copy);
    copy->ResolveOperatorTypes();
    ColumnBindingResolver resolver;
    resolver.VisitOperator(*copy);
    return {std::move(original), std::move(copy)};
  }

  sirius::test::scratch_dir db_dir{"scan_sharing"};
  sirius::test::scratch_dir files{"scan_sharing_files"};
  std::unique_ptr<DuckDB> db;
  std::unique_ptr<Connection> con;
};

/**
 * @brief Build an outer query over `customer` compared to an aggregate over `customer`
 *
 * @param outer_filter    Condition of the outer query
 * @param aggregate       Aggregate the subquery computes
 * @param subquery_filter Condition of the subquery
 * @return The SQL text of the query
 */
std::string shared(std::string const& outer_filter,
                   std::string const& aggregate,
                   std::string const& subquery_filter)
{
  return "SELECT c_custkey, c_acctbal FROM customer WHERE " + outer_filter + " AND c_acctbal > " +
         "(SELECT " + aggregate + " FROM customer WHERE " + subquery_filter + ")";
}

constexpr char const* country = "substring(c_phone, 1, 2) IN ('24', '31', '11', '16')";

}  // namespace

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing reads customer once for TPC-H q22",
                 "[scan_sharing][plan]")
{
  auto const [query, column] =
    GENERATE(std::pair{std::string{sirius::test::kTpchQ22}, std::string{"c_acctbal"}},
             std::pair{parquet_q22(), std::string{"c_acctbal"}});
  CAPTURE(query);
  CHECK(rewrites(query) == 1);
  // One scan of customer, and the scan of orders for the NOT EXISTS.
  CHECK(scans(query, column) == std::pair<std::size_t, std::size_t>{1, 2});
  CHECK(filtered(query));
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing computes each supported aggregate from the shared rows",
                 "[scan_sharing][plan]")
{
  auto const aggregate = GENERATE("avg(c_acctbal)",
                                  "sum(c_acctbal)",
                                  "min(c_acctbal)",
                                  "max(c_acctbal)",
                                  "count(c_acctbal)",
                                  "count(*)",
                                  "max(c_acctbal) - min(c_acctbal) + count(*)");
  auto const query     = shared(country, aggregate, std::string{country} + " AND c_acctbal > 0");
  CAPTURE(query);
  CHECK(rewrites(query) == 1);
  CHECK(scans(query, "c_acctbal") == std::pair<std::size_t, std::size_t>{1, 1});
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing reads the shared rows' union of both sides' columns",
                 "[scan_sharing][plan]")
{
  // The outer rows need neither the aggregated column nor the column of the extra condition.
  auto const query =
    "SELECT c_custkey FROM customer WHERE c_nationkey < 10 AND c_custkey > "
    "(SELECT avg(c_acctbal) FROM customer WHERE c_nationkey < 10 AND c_name LIKE 'C1%')";
  CHECK(rewrites(query) == 1);
  CHECK(scans(query, "c_acctbal") == std::pair<std::size_t, std::size_t>{1, 1});
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing without an extra condition leaves the aggregate unfiltered",
                 "[scan_sharing][plan]")
{
  auto const query = GENERATE(shared(country, "avg(c_acctbal)", country),
                              std::string{"SELECT c_custkey FROM customer WHERE c_acctbal > "
                                          "(SELECT avg(c_acctbal) FROM customer)"});
  CAPTURE(query);
  CHECK(rewrites(query) == 1);
  CHECK(scans(query, "c_acctbal") == std::pair<std::size_t, std::size_t>{1, 1});
  CHECK_FALSE(filtered(query));
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing leaves the plan unchanged when it cannot prove the rows shared",
                 "[scan_sharing][plan]")
{
  auto const query = GENERATE(
    // The outer rows have a condition the subquery lacks, as a filter or a pushed-down filter.
    shared(country, "avg(c_acctbal)", "c_acctbal > 0"),
    shared(std::string{country} + " AND c_nationkey = 3", "avg(c_acctbal)", country),
    // customer twice below the subquery's join.
    std::string{"SELECT a.c_custkey FROM customer a JOIN customer b ON a.c_custkey = b.c_nationkey "
                "WHERE a.c_acctbal + b.c_acctbal > (SELECT avg(c_acctbal) FROM customer)"},
    // Another table with the same columns.
    std::string{"SELECT c_custkey FROM customer WHERE c_acctbal > "
                "(SELECT avg(c_acctbal) FROM customer_copy)"},
    // Another view of the same rows.
    std::string{"SELECT c_custkey FROM customer WHERE c_acctbal > "
                "(SELECT avg(c_acctbal) FROM pq_customer)"},
    // DISTINCT, and aggregates the rewrite does not support.
    shared(country, "avg(DISTINCT c_acctbal)", country),
    shared(country, "count(DISTINCT c_acctbal)", country),
    shared(country, "stddev_samp(c_acctbal)", country),
    shared(country, "first(c_acctbal)", country),
    // Correlated.
    std::string{"SELECT c_custkey FROM customer c WHERE c_acctbal > (SELECT avg(c_acctbal) "
                "FROM customer d WHERE d.c_nationkey = c.c_nationkey)"});
  CAPTURE(query);
  CHECK(rewrites(query) == 0);
  CHECK(printed(query, true) == printed(query, false));
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing follows its flag and falls back when it fails",
                 "[scan_sharing][plan]")
{
  std::string const query{sirius::test::kTpchQ22};
  auto const shares = [&] {
    return sirius::test::get_transparent_execution_stats(*con).scalar_subquery_scan_shares;
  };

  auto const before = shares();
  {
    auto [original, copy] = captured(query);
    CHECK(scans_of(*original, "c_acctbal") == 2);
    CHECK(scans_of(*copy, "c_acctbal") == 1);
    CHECK(shares() == before + 1);
  }
  {
    sirius::test::scoped_sirius_setting off{*con, "enable_scalar_subquery_scan_sharing", false};
    auto [original, copy] = captured(query);
    CHECK(copy->ToString() == original->ToString());
    CHECK(shares() == before + 1);
  }
  {
    sirius::test::scoped_sirius_setting fail{
      *con, "sirius_test_inject_scalar_subquery_scan_sharing_failure", true};
    auto [original, copy] = captured(query);
    CHECK(copy->ToString() == original->ToString());
    CHECK(shares() == before + 1);
  }
}
