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
#include "utils/planner_rewrite_test_utils.hpp"
#include "utils/scoped_sirius_setting.hpp"
#include "utils/sirius_test_env.hpp"
#include "utils/tpch_queries.hpp"
#include "utils/transparent_execution_test_utils.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/planner/expression/bound_aggregate_expression.hpp>
#include <duckdb/planner/expression/bound_conjunction_expression.hpp>
#include <duckdb/planner/filter/expression_filter.hpp>
#include <duckdb/planner/operator/logical_aggregate.hpp>
#include <duckdb/planner/operator/logical_get.hpp>

#include <algorithm>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <utility>

using namespace duckdb;
using physical_operator_type = sirius::op::SiriusPhysicalOperatorType;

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
  sirius::test::with_rewritten_plan(
    con,
    query,
    [&](ClientContext& context, Binder& binder, unique_ptr<LogicalOperator>& plan) {
      if (rewrite) {
        rewrites = sirius::planner::share_scans_with_scalar_subqueries(context, binder, plan);
      }
    },
    [&](ClientContext& context, unique_ptr<LogicalOperator>& plan) {
      sirius::test::resolve_bindings(*plan);
      consume(context, plan);
    });
  return rewrites;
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
 * @brief Whether @p expression is, or is a conjunction holding, one of DuckDB's optional filters
 *
 * @param expression Pushed-down filter expression to check
 * @return true if @p expression holds an optional filter
 */
bool holds_optional_filter(Expression const& expression)
{
  if (ExpressionFilter::IsRootOptionalExpression(expression)) { return true; }
  if (expression.GetExpressionType() != ExpressionType::CONJUNCTION_AND) { return false; }
  return std::ranges::any_of(expression.Cast<BoundConjunctionExpression>().GetChildren(),
                             [](auto const& term) { return holds_optional_filter(*term); });
}

/**
 * @brief Count the scans in a logical plan of the table with the column @p column that carry an
 * optional filter: a pruning hint, such as a Top-N dynamic filter or a zone-map hint
 *
 * @param op     Root of the logical plan
 * @param column Name of a column of the scanned table
 * @return The number of such scans
 */
std::size_t hinted_scans_of(LogicalOperator const& op, std::string const& column)
{
  std::size_t found = 0;
  if (op.type == LogicalOperatorType::LOGICAL_GET && scans_of(op, column) == 1) {
    for (auto const& entry : op.Cast<LogicalGet>().table_filters) {
      auto const& filter = entry.Filter();
      if (filter.filter_type == TableFilterType::EXPRESSION_FILTER &&
          filter.Cast<ExpressionFilter>().expr &&
          holds_optional_filter(*filter.Cast<ExpressionFilter>().expr)) {
        found = 1;
        break;
      }
    }
  }
  for (auto const& child : op.children) {
    found += hinted_scans_of(*child, column);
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

/**
 * @brief Replace every occurrence of one text in another
 *
 * @param text Text to search
 * @param from Text to replace
 * @param to   Replacement
 * @return @p text with every occurrence of @p from replaced by @p to
 */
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

/**
 * @brief An on-disk Sirius database with `customer` and `orders` tables, Parquet views of them
 * (`pq_customer`, `pq_orders`), and `customer_copy`, a second table with the rows of `customer`
 */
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

  /**
   * @brief Plan @p query with the rewrite
   *
   * @param query SQL query to plan
   * @return The number of subqueries rewritten
   */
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
      physical = sirius::test::count_operators(operators.get(), physical_operator_type::GPU_SCAN);
    });
    return {logical, physical};
  }

  /**
   * @brief Count the scans of a table that carry a hint, with or without the rewrite
   *
   * @param query   SQL query to plan
   * @param column  Name of a column of the table whose scans to count
   * @param rewrite Whether to apply the rewrite
   * @return The number of scans of the table with @p column that carry a hint
   */
  std::size_t hinted_scans(std::string const& query, std::string const& column, bool rewrite)
  {
    std::size_t found = 0;
    with_resolved_plan(*con, query, rewrite, [&](ClientContext&, auto& plan) {
      found = hinted_scans_of(*plan, column);
    });
    return found;
  }

  /**
   * @brief Whether the rewrite gives some aggregate of @p query a FILTER clause
   *
   * @param query SQL query to plan
   * @return true if some aggregate of the rewritten plan carries a FILTER clause
   */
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
    sirius::test::resolve_bindings(*copy);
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

/** @brief The outer condition of TPC-H q22, on the country code of a customer's phone number */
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
  // The outer rows need neither the aggregated column nor the column of the added condition.
  auto const query =
    "SELECT c_custkey FROM customer WHERE c_nationkey < 10 AND c_custkey > "
    "(SELECT avg(c_acctbal) FROM customer WHERE c_nationkey < 10 AND c_name LIKE 'C1%')";
  CHECK(rewrites(query) == 1);
  CHECK(scans(query, "c_acctbal") == std::pair<std::size_t, std::size_t>{1, 1});
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing without an added condition leaves the aggregate unfiltered",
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
    // The outer query reads customer twice: below the subquery's join, or beside it.
    std::string{"SELECT a.c_custkey FROM customer a JOIN customer b ON a.c_custkey = b.c_nationkey "
                "WHERE a.c_acctbal + b.c_acctbal > (SELECT avg(c_acctbal) FROM customer)"},
    shared(country, "avg(c_acctbal)", country) +
      " UNION ALL SELECT c_custkey, c_acctbal FROM customer",
    std::string{"SELECT c_custkey FROM customer WHERE c_acctbal > (SELECT avg(c_acctbal) FROM "
                "customer) AND c_nationkey IN (SELECT c_nationkey FROM customer WHERE c_custkey < "
                "10)"},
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
                 "scan sharing declines a throwing added condition beside another added condition",
                 "[scan_sharing][plan]")
{
  // The narrowing cast throws on rows `c_nationkey = 3` may exclude first in the original plan.
  auto const query = shared(
    country,
    "avg(c_acctbal)",
    std::string{country} + " AND c_nationkey = 3 AND CAST(c_acctbal AS TINYINT) > c_nationkey");
  CHECK(rewrites(query) == 0);
  CHECK(printed(query, true) == printed(query, false));
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing shares with added conditions beside each other when none can throw",
                 "[scan_sharing][plan]")
{
  auto const query = shared(
    country, "avg(c_acctbal)", std::string{country} + " AND c_nationkey = 3 AND c_acctbal > 0");
  CHECK(rewrites(query) == 1);
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing pairs conditions on a column the subquery filters further",
                 "[scan_sharing][plan]")
{
  // DuckDB pushes both subquery conditions on c_acctbal into one AND filter; flattening splits it.
  auto const query =
    shared("c_acctbal > 0", "avg(c_acctbal)", "c_acctbal > 0 AND c_acctbal < 1000");
  CHECK(rewrites(query) == 1);
  CHECK(scans(query, "c_acctbal") == std::pair<std::size_t, std::size_t>{1, 1});
  CHECK(filtered(query));
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing declines a throwing added condition guarded on the same column",
                 "[scan_sharing][plan]")
{
  // DuckDB pushes both added conditions on c_acctbal into one AND filter; flattening splits it,
  // so they count as two added conditions, one of which can throw.
  auto const query =
    shared(country,
           "avg(c_acctbal)",
           std::string{country} + " AND c_acctbal < 100 AND CAST(c_acctbal AS TINYINT) > 0");
  CHECK(rewrites(query) == 0);
  CHECK(printed(query, true) == printed(query, false));
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing declines a lone added condition that can throw",
                 "[scan_sharing][plan]")
{
  auto const query = shared(country,
                            "avg(c_acctbal)",
                            std::string{country} + " AND CAST(c_acctbal AS TINYINT) > c_nationkey");
  CHECK(rewrites(query) == 0);
  CHECK(printed(query, true) == printed(query, false));
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing never pairs conditions that hold an ambiguous constant",
                 "[scan_sharing][plan]")
{
  // DuckDB's expression equality treats 0.0 and -0.0 as equal, alone, inside a list or inside a
  // lambda body, and any two NaNs, yet dividing by 0.0 and by -0.0 gives infinities of opposite
  // sign, and two NaNs may differ in their bits. Inside a list it also treats an interval of 1
  // month as equal to one of 30 days, though adding them to a date gives different dates. DuckDB
  // drops a comparison with NaN it can prove true, so the NaN sits in arithmetic.
  auto const [outer_filter, subquery_filter] = GENERATE(table<std::string, std::string>({
    {"c_acctbal::DOUBLE / '0.0'::DOUBLE > 0", "c_acctbal::DOUBLE / '-0.0'::DOUBLE > 0"},
    {"c_acctbal::DOUBLE + 'NaN'::DOUBLE > c_nationkey",
     "c_acctbal::DOUBLE + 'NaN'::DOUBLE > c_nationkey"},
    {"1.0 / list_extract([0.0, 1.0]::DOUBLE[], c_nationkey % 2 + 1) > 0",
     "1.0 / list_extract(['-0.0'::DOUBLE, 1.0], c_nationkey % 2 + 1) > 0"},
    {"DATE '2008-05-17' + list_extract([INTERVAL 1 MONTH], c_nationkey % 1 + 1) > DATE "
     "'2008-06-16'",
     "DATE '2008-05-17' + list_extract([INTERVAL 30 DAY], c_nationkey % 1 + 1) > DATE "
     "'2008-06-16'"},
    {"len(list_filter([c_acctbal::DOUBLE], lambda x: x / 0e0 > 0)) > 0",
     "len(list_filter([c_acctbal::DOUBLE], lambda x: x / -0e0 > 0)) > 0"},
  }));
  auto const query = shared(outer_filter, "avg(c_acctbal)", subquery_filter);
  CAPTURE(query);
  CHECK(rewrites(query) == 0);
  CHECK(printed(query, true) == printed(query, false));
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing pairs conditions on the same unambiguous constant",
                 "[scan_sharing][plan]")
{
  // A top-level interval compares exactly. Use CASE because make_date can throw.
  auto const condition = GENERATE(
    as<std::string>{},
    "c_acctbal::DOUBLE / '0.0'::DOUBLE > 0",
    "CASE WHEN c_nationkey = 1 THEN INTERVAL 1 MONTH ELSE INTERVAL 2 MONTH END > INTERVAL 30 DAY");
  auto const query = shared(condition, "avg(c_acctbal)", condition + " AND c_nationkey = 3");
  CAPTURE(query);
  CHECK(rewrites(query) == 1);
  CHECK(filtered(query));
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing keeps an ambiguous constant in a condition the subquery adds",
                 "[scan_sharing][plan]")
{
  // The added condition pairs with nothing, so its constant is evaluated, never compared.
  auto const query = shared("c_nationkey = 3",
                            "avg(c_acctbal)",
                            "c_nationkey = 3 AND c_acctbal::DOUBLE / '-0.0'::DOUBLE > 0");
  CHECK(rewrites(query) == 1);
  CHECK(filtered(query));
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing never prunes the subquery's rows by the outer query's hints",
                 "[scan_sharing][plan]")
{
  // The Top-N pushes a dynamic filter into the outer scan alone. The rewrite shares a scan only
  // when every condition of the outer scan, its pushed-down filters included, is also one of the
  // subquery's, so it declines here and the average still reads every row of customer.
  std::string const query =
    "SELECT c_custkey, c_acctbal FROM customer WHERE c_acctbal > "
    "(SELECT avg(c_acctbal) FROM customer) ORDER BY c_acctbal DESC LIMIT 5";
  REQUIRE(hinted_scans(query, "c_acctbal", false) == 1);
  CHECK(rewrites(query) == 0);
  CHECK(printed(query, true) == printed(query, false));
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing keeps the hints both sides carry",
                 "[scan_sharing][plan]")
{
  // DuckDB pushes the OR into each scan as a zone-map hint, besides the filter itself.
  std::string const hinted = "(c_nationkey = 3 OR c_nationkey = 7)";
  auto const query         = shared(hinted, "avg(c_acctbal)", hinted);
  REQUIRE(hinted_scans(query, "c_acctbal", false) == 2);
  CHECK(rewrites(query) == 1);
  CHECK(hinted_scans(query, "c_acctbal", true) == 1);
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing follows its flag and falls back when it fails",
                 "[scan_sharing][plan]")
{
  std::string const query{sirius::test::kTpchQ22};
  // Both passes can convert Q22's MARK join to ANTI even when scan sharing is off.
  sirius::test::scoped_sirius_setting no_equal_joins{*con, "enable_equal_join_sharing", false};
  sirius::test::scoped_sirius_setting no_aggregate_reuse{
    *con, "enable_subquery_aggregate_reuse", false};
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

TEST_CASE_METHOD(
  scan_sharing_fixture,
  "scan sharing declines paired conditions that can throw regardless of operand order",
  "[scan_sharing][plan]")
{
  std::string const guard = "c_nationkey = 1";
  std::string const cast  = "CAST(c_acctbal AS TINYINT) > c_custkey";

  for (std::string const op : {" OR ", " AND "}) {
    CAPTURE(op);
    std::string const safe = op == " OR " ? "c_nationkey = 3" : "c_custkey > 100";
    auto const condition   = "(" + guard + op + cast + ")";
    CHECK(rewrites(shared(condition, "sum(c_custkey)", condition)) == 0);
    CHECK(rewrites(shared(condition, "sum(c_custkey)", "(" + cast + op + guard + ")")) == 0);
    CHECK(rewrites(shared(
            "(" + guard + op + safe + ")", "sum(c_custkey)", "(" + safe + op + guard + ")")) == 1);
  }
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing declines a paired date expression that can throw",
                 "[scan_sharing][plan]")
{
  std::string const condition =
    "make_date(1992, 1, c_custkey % 28 + 1) + INTERVAL 1 MONTH > DATE '1992-02-10'";
  CHECK(rewrites(shared(condition, "avg(c_acctbal)", condition + " AND c_nationkey = 3")) == 0);
}

TEST_CASE("scan sharing charges expression copies cumulatively without overflow",
          "[scan_sharing][plan]")
{
  sirius::planner::scan_sharing::expansion_budget budget;
  auto const limit = budget.remaining();
  REQUIRE(budget.consume(1));
  CHECK_FALSE(budget.consume(std::numeric_limits<std::size_t>::max()));
  CHECK_FALSE(budget.consume(limit));
  CHECK(budget.consume(limit - 1));
  CHECK_FALSE(budget.consume(1));
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing expands only required projections within one candidate budget",
                 "[scan_sharing][plan]")
{
  auto const chain = [](int levels, std::string const& term) {
    std::string sql = "SELECT c_custkey AS v FROM customer";
    for (int i = 0; i < levels; ++i) {
      sql = "SELECT v + " + term + " AS v FROM (" + sql + ")";
    }
    return sql;
  };
  auto const aggregate_over = [](std::string const& rows, std::string const& aggregate) {
    return "SELECT c_custkey, (SELECT " + aggregate + " FROM (" + rows + ")) FROM customer";
  };

  // Only the outer reader uses v. Expanding it would retain over 260,000 nodes.
  CHECK(rewrites("SELECT v, (SELECT sum(c_custkey) FROM customer) FROM (" + chain(16, "v") + ")") ==
        1);
  CHECK(rewrites("SELECT v, (SELECT sum(c_custkey) FROM customer) FROM "
                 "(SELECT random() AS v FROM customer)") == 0);
  CHECK(rewrites(aggregate_over(chain(16, "1"), "sum(v)")) == 1);
  CHECK(rewrites(aggregate_over(chain(12, "v"), "sum(v)")) == 0);
  // Each argument fits alone. Together they exceed the candidate's allowance.
  auto const rows = chain(9, "v");
  CHECK(rewrites(aggregate_over(rows, "sum(v)")) == 1);
  CHECK(rewrites(aggregate_over(rows, "min(v)")) == 1);
  CHECK(rewrites(aggregate_over(rows, "sum(v) + min(v)")) == 0);
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing budgets both scans and every aggregate filter copy",
                 "[scan_sharing][plan]")
{
  auto const query = [](int constants) {
    std::string argument = "greatest(c_custkey";
    for (int i = 0; i < constants; ++i) {
      argument += ", 1";
    }
    return "SELECT c_custkey, (SELECT sum(" + argument +
           ")) + min(c_custkey) FROM customer WHERE c_nationkey = 1 AND c_custkey > 10) "
           "FROM customer WHERE c_nationkey = 1";
  };
  // Three pushed comparisons cost four nodes each (including the replacement column).
  // Two FILTER copies cost three each. The two arguments cost five plus the constants.
  constexpr int at_limit = 4096 - (3 * 4 + 2 * 3 + 5);
  CHECK(rewrites(query(at_limit)) == 1);
  CHECK(rewrites(query(at_limit + 1)) == 0);
}
