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
#include <duckdb/common/string_util.hpp>
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/main/config.hpp>
#include <duckdb/main/settings.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/expression/bound_aggregate_expression.hpp>
#include <duckdb/planner/expression/bound_conjunction_expression.hpp>
#include <duckdb/planner/filter/dynamic_filter.hpp>
#include <duckdb/planner/filter/expression_filter.hpp>
#include <duckdb/planner/filter/table_filter_functions.hpp>
#include <duckdb/planner/operator/logical_aggregate.hpp>
#include <duckdb/planner/operator/logical_cteref.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/operator/logical_materialized_cte.hpp>
#include <duckdb/planner/planner.hpp>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace duckdb;
using physical_operator_type = sirius::op::SiriusPhysicalOperatorType;

namespace {

/// RAII guard that disables DuckDB's `IN_CLAUSE` and `COMPRESSED_MATERIALIZATION` optimizers as
/// Sirius does, restoring the previous set on scope exit.
struct disabled_optimizers_guard {
  explicit disabled_optimizers_guard(ClientContext& context)
    : disabled(DBConfig::GetConfig(context).options.disabled_optimizers), original(disabled)
  {
    disabled.insert(OptimizerType::IN_CLAUSE);
    disabled.insert(OptimizerType::COMPRESSED_MATERIALIZATION);
  }
  ~disabled_optimizers_guard() { disabled = original; }
  disabled_optimizers_guard(disabled_optimizers_guard const&)            = delete;
  disabled_optimizers_guard& operator=(disabled_optimizers_guard const&) = delete;

  duckdb::set<OptimizerType>& disabled;
  duckdb::set<OptimizerType> original;
};

/// RAII guard for a DuckDB transaction that rolls back on scope exit unless `commit()` succeeded.
struct transaction_guard {
  explicit transaction_guard(Connection& connection) : con(connection)
  {
    auto result = con.Query("BEGIN TRANSACTION");
    REQUIRE_FALSE(result->HasError());
  }
  ~transaction_guard()
  {
    if (!committed) { con.Query("ROLLBACK"); }
  }
  void commit()
  {
    auto result = con.Query("COMMIT");
    REQUIRE_FALSE(result->HasError());
    committed = true;
  }
  transaction_guard(transaction_guard const&)            = delete;
  transaction_guard& operator=(transaction_guard const&) = delete;

  Connection& con;
  bool committed = false;
};

/**
 * @brief Plan and optimize @p query as the transparent path sees it, apply the rewrite when @p
 * rewrite is set, then resolve the plan's column bindings and hand it to @p consume
 *
 * Runs inside a transaction, with DuckDB's `IN_CLAUSE` and `COMPRESSED_MATERIALIZATION` optimizers
 * disabled as Sirius disables them. After the rewrite, the plan's operator types are resolved and
 * its column bindings verified. The connection's disabled optimizers are restored, and the
 * transaction committed, or rolled back when a callable throws.
 *
 * @tparam Consume       Callable taking the `ClientContext&` and the resolved plan
 * @tparam BeforeRewrite Optional hook invoked on the optimized logical plan before the rewrite
 * @param con            Connection to plan @p query on
 * @param query          SQL query to plan
 * @param rewrite            Whether to apply `share_scans_with_scalar_subqueries`
 * @param consume            Receives the resolved logical plan
 * @param before_rewrite     Optional hook to inspect or mutate the optimized plan before rewriting
 * @param read_view_captures Optional counter receiving the number of scan read views captured
 * @return The number of subqueries rewritten
 */
template <class Consume, class BeforeRewrite = decltype([](LogicalOperator&) {})>
std::size_t with_resolved_plan(Connection& con,
                               std::string const& query,
                               bool rewrite,
                               Consume&& consume,
                               BeforeRewrite&& before_rewrite  = {},
                               std::size_t* read_view_captures = nullptr)
{
  auto& context = *con.context;
  disabled_optimizers_guard optimizer_guard(context);
  transaction_guard tx(con);

  Parser parser(context);
  parser.ParseQuery(query);
  REQUIRE(!parser.statements.empty());

  Planner planner(context);
  planner.CreatePlan(std::move(parser.statements[0]));
  REQUIRE(planner.plan);
  auto plan = std::move(planner.plan);
  if (Settings::Get<EnableOptimizerSetting>(context)) {
    Optimizer optimizer(*planner.binder, context);
    plan = optimizer.Optimize(std::move(plan));
  }
  before_rewrite(*plan);
  std::size_t rewrites = 0;
  if (rewrite) {
    rewrites = sirius::planner::share_scans_with_scalar_subqueries(
      context, *planner.binder, plan, read_view_captures);
  }
  plan->ResolveOperatorTypes();
  ColumnBindingResolver verifier(true);
  verifier.VisitOperator(*plan);
  ColumnBindingResolver resolver;
  resolver.VisitOperator(*plan);
  consume(context, plan);
  tx.commit();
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
 * @brief Count the operators of a physical plan that have one type
 *
 * @param op   Root of the physical plan, or null
 * @param type Operator type to count
 * @return The number of operators of type @p type
 */
std::size_t count_operators(sirius::op::sirius_physical_operator const* op,
                            physical_operator_type type)
{
  if (!op) { return 0; }
  std::size_t found = op->type == type ? 1 : 0;
  for (auto const& child : op->children) {
    found += count_operators(child.get(), type);
  }
  return found;
}

/**
 * @brief TPC-H q22 over the Parquet views of `customer` and `orders`
 *
 * @return The SQL text of the query
 */
std::string parquet_q22()
{
  return StringUtil::Replace(
    StringUtil::Replace(sirius::test::read_tpch_query_file(22), "customer", "pq_customer"),
    "orders",
    "pq_orders");
}

/// A column of `customer`, of its copy and of its Parquet view, naming their scans.
constexpr char const* customer_column = "c_acctbal";

/**
 * @brief Count materialized CTEs added by scan sharing and CTE scans reading them
 */
void count_shared_ctes(LogicalOperator const& op,
                       std::vector<idx_t>& shared_cte_indexes,
                       std::size_t& materialized_ctes,
                       std::size_t& cte_scans)
{
  if (op.type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE) {
    auto const& cte = op.Cast<LogicalMaterializedCTE>();
    if (cte.ctename.GetIdentifierName().starts_with("__sirius_shared_scan_")) {
      ++materialized_ctes;
      shared_cte_indexes.push_back(cte.table_index.index);
    }
  } else if (op.type == LogicalOperatorType::LOGICAL_CTE_REF) {
    auto const cte_index = op.Cast<LogicalCTERef>().cte_index.index;
    if (std::ranges::find(shared_cte_indexes, cte_index) != shared_cte_indexes.end()) {
      ++cte_scans;
    }
  }
  for (auto const& child : op.children) {
    count_shared_ctes(*child, shared_cte_indexes, materialized_ctes, cte_scans);
  }
}

/**
 * @brief What one planning of a query shows, with or without the rewrite
 */
struct plan_inspection {
  std::size_t rewrites           = 0;      ///< The number of subqueries rewritten
  std::size_t read_view_captures = 0;      ///< The number of scan read views captured
  std::size_t scans              = 0;      ///< The scans of `customer`
  std::size_t shared_ctes        = 0;      ///< Materialized CTEs created by scan sharing
  std::size_t shared_cte_scans   = 0;      ///< CTE scans reading those materialized CTEs
  std::size_t gpu_scans          = 0;      ///< The GPU scans of the physical plan, when built
  std::size_t hinted_scans       = 0;      ///< The scans of `customer` that carry a hint
  bool filtered                  = false;  ///< Whether some aggregate carries a FILTER clause
  std::string text;                        ///< The printed logical plan
};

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
   * @brief Plan @p query once and inspect the logical plan (and optionally the physical plan)
   *
   * @param query          SQL query to plan
   * @param rewrite        Whether to apply the rewrite
   * @param build_physical Whether to also build the Sirius physical plan and count its GPU scans
   * @return What the plan shows
   */
  plan_inspection inspect(std::string const& query,
                          bool rewrite        = true,
                          bool build_physical = false)
  {
    plan_inspection result;
    result.rewrites = with_resolved_plan(
      *con,
      query,
      rewrite,
      [&](ClientContext& context, auto& plan) {
        result.scans        = scans_of(*plan, customer_column);
        result.hinted_scans = hinted_scans_of(*plan, customer_column);
        result.filtered     = has_aggregate_filter(*plan);
        std::vector<idx_t> shared_cte_indexes;
        count_shared_ctes(*plan, shared_cte_indexes, result.shared_ctes, result.shared_cte_scans);
        result.text = plan->ToString();
        if (build_physical) {
          sirius::planner::sirius_physical_plan_generator gen(context);
          auto const operators = gen.create_plan(std::move(plan));
          REQUIRE(operators);
          result.gpu_scans = count_operators(operators.get(), physical_operator_type::GPU_SCAN);
        }
      },
      [](LogicalOperator&) {},
      &result.read_view_captures);
    return result;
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

/** @brief The outer condition of TPC-H q22, on the country code of a customer's phone number */
constexpr char const* country = "substring(c_phone, 1, 2) IN ('24', '31', '11', '16')";

/**
 * @brief Find the first scan of `customer` inside an ungrouped aggregate subquery
 */
LogicalGet* subquery_customer_scan(LogicalOperator& op)
{
  if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
    auto* node = op.children[0].get();
    while (node->type == LogicalOperatorType::LOGICAL_FILTER ||
           node->type == LogicalOperatorType::LOGICAL_PROJECTION) {
      node = node->children[0].get();
    }
    if (node->type == LogicalOperatorType::LOGICAL_GET && scans_of(*node, customer_column) == 1) {
      return &node->Cast<LogicalGet>();
    }
  }
  for (auto& child : op.children) {
    if (auto* found = subquery_customer_scan(*child)) { return found; }
  }
  return nullptr;
}

}  // namespace

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing computes shareable scalar subqueries from the outer scan",
                 "[scan_sharing][plan]")
{
  struct positive_case {
    std::string query;
    bool filtered;
    std::optional<std::size_t> expected_gpu_scans;
  };
  auto const tc = GENERATE(values<positive_case>({
    // TPC-H q22 over native tables and Parquet views: one scan of customer, plus orders.
    {sirius::test::read_tpch_query_file(22), true, 2},
    {parquet_q22(), true, 2},
    // Each supported aggregate kind, and a compound aggregate expression.
    {shared(country, "avg(c_acctbal)", std::string{country} + " AND c_acctbal > 0"), true, 1},
    {shared(country, "sum(c_acctbal)", std::string{country} + " AND c_acctbal > 0"), true, 1},
    {shared(country, "min(c_acctbal)", std::string{country} + " AND c_acctbal > 0"), true, 1},
    {shared(country, "max(c_acctbal)", std::string{country} + " AND c_acctbal > 0"), true, 1},
    {shared(country, "count(c_acctbal)", std::string{country} + " AND c_acctbal > 0"), true, 1},
    {shared(country, "count(*)", std::string{country} + " AND c_acctbal > 0"), true, 1},
    {shared(country,
            "max(c_acctbal) - min(c_acctbal) + count(*)",
            std::string{country} + " AND c_acctbal > 0"),
     true,
     1},
    // The outer rows need neither the aggregated column nor the column of the added condition.
    {"SELECT c_custkey FROM customer WHERE c_nationkey < 10 AND c_custkey > "
     "(SELECT avg(c_acctbal) FROM customer WHERE c_nationkey < 10 AND c_name LIKE 'C1%')",
     true,
     1},
    // Without an added condition, the aggregate stays unfiltered.
    {shared(country, "avg(c_acctbal)", country), false, 1},
    {"SELECT c_custkey FROM customer WHERE c_acctbal > (SELECT avg(c_acctbal) FROM customer)",
     false,
     1},
    // Multiple non-throwing added conditions beside each other.
    {shared(
       country, "avg(c_acctbal)", std::string{country} + " AND c_nationkey = 3 AND c_acctbal > 0"),
     true,
     1},
    // DuckDB pushes both subquery conditions on c_acctbal into one AND filter; flattening splits
    // it.
    {shared("c_acctbal > 0", "avg(c_acctbal)", "c_acctbal > 0 AND c_acctbal < 1000"), true, 1},
    // Non-throwing OR and AND pair across operand order.
    {shared("(c_nationkey = 1 OR c_nationkey = 3)",
            "sum(c_custkey)",
            "(c_nationkey = 3 OR c_nationkey = 1)"),
     false,
     1},
    {shared("(c_nationkey = 1 AND c_custkey > 100)",
            "sum(c_custkey)",
            "(c_custkey > 100 AND c_nationkey = 1)"),
     false,
     1},
    // Identical floating-point constants (including +0.0) pair under lockstep bit-exact comparison.
    {shared("c_acctbal::DOUBLE / '2.0'::DOUBLE > 0",
            "avg(c_acctbal)",
            "c_acctbal::DOUBLE / '2.0'::DOUBLE > 0 AND c_nationkey = 3"),
     true,
     std::nullopt},
    {shared("c_acctbal::DOUBLE / '0.0'::DOUBLE > 0",
            "avg(c_acctbal)",
            "c_acctbal::DOUBLE / '0.0'::DOUBLE > 0"),
     false,
     std::nullopt},
    // Identical nested floating-point and interval constants pair under lockstep exact comparison.
    {shared("len(CASE WHEN c_nationkey = 1 THEN [0.0, 1.0]::DOUBLE[] "
            "ELSE CAST(NULL AS DOUBLE[]) END) > 0",
            "avg(c_acctbal)",
            "len(CASE WHEN c_nationkey = 1 THEN [0.0, 1.0]::DOUBLE[] "
            "ELSE CAST(NULL AS DOUBLE[]) END) > 0"),
     false,
     std::nullopt},
    {shared("len(CASE WHEN c_nationkey = 1 THEN [INTERVAL 1 MONTH] "
            "ELSE CAST(NULL AS INTERVAL[]) END) > 0",
            "avg(c_acctbal)",
            "len(CASE WHEN c_nationkey = 1 THEN [INTERVAL 1 MONTH] "
            "ELSE CAST(NULL AS INTERVAL[]) END) > 0"),
     false,
     std::nullopt},
    // Top-level intervals compare exactly (unlike intervals inside a nested list), so they pair.
    {shared("CASE WHEN c_nationkey = 1 THEN INTERVAL 1 MONTH ELSE INTERVAL 2 MONTH END > "
            "INTERVAL 30 DAY",
            "avg(c_acctbal)",
            "CASE WHEN c_nationkey = 1 THEN INTERVAL 1 MONTH ELSE INTERVAL 2 MONTH END > "
            "INTERVAL 30 DAY AND c_nationkey = 3"),
     true,
     std::nullopt},
    // An ambiguous constant in an added condition pairs with nothing, so it is kept.
    {shared("c_nationkey = 3",
            "avg(c_acctbal)",
            "c_nationkey = 3 AND c_acctbal::DOUBLE / '-0.0'::DOUBLE > 0"),
     true,
     std::nullopt},
  }));
  CAPTURE(tc.query);
  auto const plan = inspect(tc.query, true, tc.expected_gpu_scans.has_value());
  CHECK(plan.rewrites == 1);
  CHECK(plan.scans == 1);
  CHECK(plan.shared_ctes == 1);
  CHECK(plan.shared_cte_scans == 2);
  CHECK(plan.filtered == tc.filtered);
  if (tc.expected_gpu_scans) { CHECK(plan.gpu_scans == *tc.expected_gpu_scans); }
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing leaves the plan unchanged when it cannot prove the rows shared",
                 "[scan_sharing][plan]")
{
  auto const query = GENERATE(
    // The outer rows have a condition the subquery lacks, as a filter or a pushed-down filter.
    shared(country, "avg(c_acctbal)", "c_acctbal > 0"),
    shared(std::string{country} + " AND c_nationkey = 3", "avg(c_acctbal)", country),
    // Either side is more than one scan under filters and projections.
    std::string{"SELECT a.c_custkey FROM customer a JOIN customer b ON a.c_custkey = b.c_nationkey "
                "WHERE a.c_acctbal + b.c_acctbal > (SELECT avg(c_acctbal) FROM customer)"},
    std::string{"SELECT c_custkey FROM customer WHERE c_acctbal > "
                "(SELECT avg(c.c_acctbal) FROM customer c JOIN orders o "
                "ON c.c_custkey = o.o_custkey)"},
    // The outer query reads customer elsewhere.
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
    // Non-plain aggregates (DISTINCT, FILTER) and unsupported aggregates.
    shared(country, "avg(DISTINCT c_acctbal)", country),
    shared(country, "count(DISTINCT c_acctbal)", country),
    shared(country, "avg(c_acctbal) FILTER (WHERE c_nationkey = 3)", country),
    shared(country, "stddev_samp(c_acctbal)", country),
    shared(country, "first(c_acctbal)", country),
    // Throwing aggregate argument when there is an added condition.
    shared(
      country, "avg(CAST(c_acctbal AS TINYINT))", std::string{country} + " AND c_nationkey = 3"),
    // Grouped subquery (single GROUP BY and multiple GROUPING SETS).
    std::string{"SELECT c.c_custkey FROM customer c JOIN (SELECT c_nationkey, avg(c_acctbal) AS a "
                "FROM customer GROUP BY c_nationkey) s ON c.c_acctbal > s.a"},
    std::string{"SELECT c_custkey FROM customer CROSS JOIN (SELECT avg(c_acctbal) AS a FROM "
                "customer GROUP BY GROUPING SETS ((), ())) s WHERE c_acctbal > s.a"},
    // Correlated.
    std::string{"SELECT c_custkey FROM customer c WHERE c_acctbal > (SELECT avg(c_acctbal) "
                "FROM customer d WHERE d.c_nationkey = c.c_nationkey)"},
    // A throwing added condition beside another: the narrowing cast throws on rows
    // `c_nationkey = 3` may exclude first in the original plan.
    shared(
      country,
      "avg(c_acctbal)",
      std::string{country} + " AND c_nationkey = 3 AND CAST(c_acctbal AS TINYINT) > c_nationkey"),
    // A throwing added condition guarded on the same column. DuckDB pushes both added conditions
    // on c_acctbal into one AND filter; flattening splits it, so they count as two added
    // conditions, one of which can throw.
    shared(country,
           "avg(c_acctbal)",
           std::string{country} + " AND c_acctbal < 100 AND CAST(c_acctbal AS TINYINT) > 0"),
    // A lone added condition that can throw.
    shared(country,
           "avg(c_acctbal)",
           std::string{country} + " AND CAST(c_acctbal AS TINYINT) > c_nationkey"),
    // Any throwing predicate in the subquery declines, regardless of operand or filter order,
    // because flattening discards operator boundaries (scan filter sets vs. LogicalFilter).
    shared("make_date(1992, 1, c_custkey % 28 + 1) + INTERVAL 1 MONTH > DATE '1992-02-10'",
           "avg(c_acctbal)",
           "make_date(1992, 1, c_custkey % 28 + 1) + INTERVAL 1 MONTH > DATE '1992-02-10' AND "
           "c_nationkey = 3"),
    shared("(c_nationkey = 1 OR CAST(c_acctbal AS TINYINT) > c_custkey)",
           "sum(c_custkey)",
           "(c_nationkey = 1 OR CAST(c_acctbal AS TINYINT) > c_custkey)"),
    shared("(c_nationkey = 1 OR CAST(c_acctbal AS TINYINT) > c_custkey)",
           "sum(c_custkey)",
           "(CAST(c_acctbal AS TINYINT) > c_custkey OR c_nationkey = 1)"),
    shared("(c_nationkey = 1 AND CAST(c_acctbal AS TINYINT) > c_custkey)",
           "sum(c_custkey)",
           "(c_nationkey = 1 AND CAST(c_acctbal AS TINYINT) > c_custkey)"),
    shared("(c_nationkey = 1 AND CAST(c_acctbal AS TINYINT) > c_custkey)",
           "sum(c_custkey)",
           "(CAST(c_acctbal AS TINYINT) > c_custkey AND c_nationkey = 1)"),
    shared("(c_nationkey = 2 OR (c_nationkey = 1 AND CAST(c_acctbal AS TINYINT) > c_custkey))",
           "sum(c_custkey)",
           "(c_nationkey = 2 OR (c_nationkey = 1 AND CAST(c_acctbal AS TINYINT) > c_custkey))"),
    shared("(c_nationkey = 2 OR (c_nationkey = 1 AND CAST(c_acctbal AS TINYINT) > c_custkey))",
           "sum(c_custkey)",
           "(c_nationkey = 2 OR (CAST(c_acctbal AS TINYINT) > c_custkey AND c_nationkey = 1))"),
    std::string{"SELECT c_custkey, "
                "(SELECT sum(c_custkey) FROM customer "
                " WHERE c_custkey % 2 = 0 AND CAST(c_acctbal AS TINYINT) > 0) "
                "FROM customer "
                "WHERE c_custkey % 2 = 0 AND CAST(c_acctbal AS TINYINT) > 0"},
    std::string{"SELECT c_custkey, "
                "(SELECT sum(c_custkey) FROM customer "
                " WHERE CAST(c_acctbal AS TINYINT) > 0 AND c_custkey % 2 = 0) "
                "FROM customer "
                "WHERE c_custkey % 2 = 0 AND CAST(c_acctbal AS TINYINT) > 0"},
    std::string{"SELECT c_custkey, "
                "(SELECT sum(c_custkey) FROM customer "
                " WHERE c_custkey % 2 = 0 AND CAST(c_acctbal AS TINYINT) > 0) "
                "FROM customer "
                "WHERE CAST(c_acctbal AS TINYINT) > 0 AND c_custkey % 2 = 0"},
    // Outer scan pushes the AND into table_filters while the subquery keeps a LogicalFilter.
    std::string{"SELECT c_custkey, "
                "(SELECT sum(c_custkey) FROM customer "
                " WHERE CAST(c_acctbal AS TINYINT) > 0 AND CAST(c_acctbal AS INTEGER) % 2 = 0) "
                "FROM customer "
                "WHERE c_acctbal < -10000 OR "
                "(CAST(c_acctbal AS TINYINT) > 0 AND CAST(c_acctbal AS INTEGER) % 2 = 0)"},
    // Throwing projection on the outer side declines because lifting the outer scan into a CTE
    // above the join loses any runtime filter from the join.
    std::string{"SELECT k, c FROM (SELECT c_custkey AS k, c_nationkey AS w, "
                "CAST(c_acctbal AS TINYINT) AS c FROM customer WHERE c_custkey > 0) o "
                "WHERE w = (SELECT max(c_nationkey) FROM customer WHERE c_custkey > 0)"},
    // Any throwing projection dropped from the subquery chain declines.
    std::string{"SELECT c_custkey, "
                "(SELECT sum(c_custkey) "
                " FROM (SELECT c_custkey, c_nationkey, CAST(c_acctbal AS TINYINT) AS v "
                "       FROM customer) a "
                " WHERE c_nationkey = 1 OR v * v > c_custkey) "
                "FROM customer "
                "WHERE c_nationkey = 1 OR CAST(c_acctbal AS TINYINT) * CAST(c_acctbal AS TINYINT) "
                "      > c_custkey"},
    std::string{"SELECT c_custkey, "
                "(SELECT sum(CASE WHEN c_nationkey = 1 THEN 0 ELSE v END) "
                " FROM (SELECT c_custkey, c_nationkey, CAST(c_acctbal AS TINYINT) AS v "
                "       FROM customer) a) "
                "FROM customer"},
    std::string{"SELECT c_custkey, "
                "(SELECT sum(CASE WHEN v AND c_nationkey = 1 THEN 1 WHEN v THEN 2 ELSE 0 END) "
                " FROM (SELECT c_nationkey, CAST(c_acctbal AS TINYINT) > 0 AS v "
                "       FROM customer WHERE c_custkey % 2 = 1) t) "
                "FROM customer WHERE c_custkey % 2 = 1"},
    std::string{"SELECT c_custkey, "
                "(SELECT sum(CASE WHEN v AND c_nationkey = 1 THEN 1 WHEN v THEN 2 ELSE 0 END) "
                " FROM (SELECT c_nationkey, c_nationkey = 1 OR CAST(c_acctbal AS TINYINT) > 0 AS v "
                "       FROM customer WHERE c_custkey % 2 = 1) t) "
                "FROM customer WHERE c_custkey % 2 = 1"},
    std::string{"SELECT c_custkey, "
                "(SELECT sum(CASE WHEN v AND c_nationkey = 1 THEN 1 WHEN v THEN 2 ELSE 0 END) "
                " FROM (SELECT c_nationkey, w AND c_custkey > 0 AS v "
                "       FROM (SELECT c_custkey, c_nationkey, "
                "                    c_nationkey = 1 OR CAST(c_acctbal AS TINYINT) > 0 AS w "
                "             FROM customer WHERE c_custkey % 2 = 1) t1) t2) "
                "FROM customer WHERE c_custkey % 2 = 1"},
    // Conditions holding differing ambiguous constants (0.0 vs -0.0, 1 MONTH vs 30 DAY) or NaN
    // never pair under lockstep exact comparison. DuckDB drops a comparison with NaN it can prove
    // true, so the NaN sits in arithmetic.
    shared("c_acctbal::DOUBLE / '0.0'::DOUBLE > 0",
           "avg(c_acctbal)",
           "c_acctbal::DOUBLE / '-0.0'::DOUBLE > 0"),
    shared("c_acctbal::DOUBLE + 'NaN'::DOUBLE > c_nationkey",
           "avg(c_acctbal)",
           "c_acctbal::DOUBLE + 'NaN'::DOUBLE > c_nationkey"),
    // Non-throwing nested constant mismatches exercise flat::same_expression rather than declining
    // early on flat::can_throw.
    shared("len(CASE WHEN c_nationkey = 1 THEN [0.0, 1.0]::DOUBLE[] "
           "ELSE CAST(NULL AS DOUBLE[]) END) > 0",
           "avg(c_acctbal)",
           "len(CASE WHEN c_nationkey = 1 THEN ['-0.0'::DOUBLE, 1.0] "
           "ELSE CAST(NULL AS DOUBLE[]) END) > 0"),
    shared("len(CASE WHEN c_nationkey = 1 THEN [INTERVAL 1 MONTH] "
           "ELSE CAST(NULL AS INTERVAL[]) END) > 0",
           "avg(c_acctbal)",
           "len(CASE WHEN c_nationkey = 1 THEN [INTERVAL 30 DAY] "
           "ELSE CAST(NULL AS INTERVAL[]) END) > 0"));
  CAPTURE(query);
  auto const plan = inspect(query);
  CHECK(plan.rewrites == 0);
  CHECK(plan.text == inspect(query, false).text);
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing guards throwing aggregate arguments under added conditions",
                 "[scan_sharing][plan]")
{
  // DuckDB keeps `min(CAST(c_acctbal AS TINYINT))` directly inside LogicalAggregate rather than
  // pulling the cast into a LogicalProjection below it. Without an added condition the rows seen
  // by the aggregate are unchanged so sharing applies; with an added condition the post-pairing
  // aggregate-argument check must decline.
  auto const without_added = inspect(shared(country, "min(CAST(c_acctbal AS TINYINT))", country));
  INFO(without_added.text);
  CHECK(without_added.rewrites == 1);
  CHECK(without_added.scans == 1);
  CHECK_FALSE(without_added.filtered);

  auto const with_added_query = shared(
    country, "min(CAST(c_acctbal AS TINYINT))", std::string{country} + " AND c_nationkey = 3");
  auto const with_added = inspect(with_added_query);
  INFO(with_added.text);
  CHECK(with_added.rewrites == 0);
  CHECK(with_added.text == inspect(with_added_query, false).text);
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing declines unsimplified cast arguments resolved from a lower "
                 "projection",
                 "[scan_sharing][plan]")
{
  REQUIRE_FALSE(con->Query("CREATE TABLE dated (id INTEGER, d DATE)")->HasError());
  REQUIRE_FALSE(
    con->Query("INSERT INTO dated VALUES (1, DATE '1994-01-01'), (2, DATE '500000-01-01')")
      ->HasError());

  // `k` comes from a lower projection so DuckDB's expression rewriter leaves
  // `CAST(d AS TIMESTAMP) < k` unsimplified. Scan sharing substitutes `k` into the aggregate
  // argument and installs it without re-running the expression rewriter; under an added filter it
  // must check the unsimplified argument as it will actually execute and decline.
  std::string const throwing_query =
    "SELECT id, ("
    "  SELECT max(CAST(d AS TIMESTAMP) < k)"
    "  FROM (SELECT id, d, TIMESTAMP '1995-01-01 00:00:00' AS k"
    "        FROM dated WHERE id >= 1 AND id = 1) s"
    ") "
    "FROM (SELECT id, d FROM dated WHERE id >= 1) o";
  auto const declined = inspect(throwing_query);
  INFO(declined.text);
  CHECK(declined.rewrites == 0);
  CHECK(declined.text == inspect(throwing_query, false).text);

  // Control: the same projected-constant shape without a throwing cast still shares.
  std::string const safe_query =
    "SELECT id, ("
    "  SELECT max(d < k)"
    "  FROM (SELECT id, d, DATE '1995-01-01' AS k"
    "        FROM dated WHERE id >= 1 AND id = 1) s"
    ") "
    "FROM (SELECT id, d FROM dated WHERE id >= 1) o";
  auto const shared_plan = inspect(safe_query);
  INFO(shared_plan.text);
  CHECK(shared_plan.rewrites == 1);
  CHECK(shared_plan.filtered);
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing declines a runtime filter among the subquery's added conditions",
                 "[scan_sharing][plan]")
{
  std::string const query =
    "SELECT c_custkey FROM customer WHERE c_acctbal > (SELECT avg(c_acctbal) FROM customer)";
  auto const attach_runtime_filter = [](LogicalOperator& plan) {
    auto* const sub_scan = subquery_customer_scan(plan);
    REQUIRE(sub_scan != nullptr);
    auto const filter_data = make_shared_ptr<DynamicFilterData>(ExpressionType::COMPARE_GREATERTHAN,
                                                                Value::DECIMAL(0, 15, 2));
    sub_scan->table_filters.PushFilter(ProjectionIndex(0),
                                       make_uniq<ExpressionFilter>(CreateDynamicFilterExpression(
                                         filter_data, LogicalType::DECIMAL(15, 2))));
  };
  auto const run = [&](bool rewrite) {
    std::string text;
    auto const count = with_resolved_plan(
      *con,
      query,
      rewrite,
      [&](ClientContext&, auto& plan) { text = plan->ToString(); },
      attach_runtime_filter);
    return std::pair{count, std::move(text)};
  };
  auto const [rewrites, with_sharing] = run(true);
  auto const [_, without_sharing]     = run(false);
  CHECK(rewrites == 0);
  CHECK(with_sharing == without_sharing);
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
  auto const unshared = inspect(query, false);
  REQUIRE(unshared.hinted_scans == 1);
  auto const plan = inspect(query);
  CHECK(plan.rewrites == 0);
  CHECK(plan.text == unshared.text);
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing keeps the hints both sides carry",
                 "[scan_sharing][plan]")
{
  // DuckDB pushes the OR into each scan as a zone-map hint, besides the filter itself.
  std::string const hinted = "(c_nationkey = 3 OR c_nationkey = 7)";
  auto const query         = shared(hinted, "avg(c_acctbal)", hinted);
  REQUIRE(inspect(query, false).hinted_scans == 2);
  auto const plan = inspect(query);
  CHECK(plan.rewrites == 1);
  CHECK(plan.hinted_scans == 1);
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing ignores hints carried only by the subquery",
                 "[scan_sharing][plan]")
{
  // Only the subquery carries the OR, so DuckDB pushes a zone-map hint into the subquery scan
  // alone. The rewrite still shares the unhinted outer scan without adopting the subquery's hint.
  std::string const query =
    "SELECT c_custkey, c_acctbal FROM customer WHERE c_acctbal > "
    "(SELECT avg(c_acctbal) FROM customer WHERE c_nationkey = 3 OR c_nationkey = 7)";
  REQUIRE(inspect(query, false).hinted_scans == 1);
  auto const plan = inspect(query);
  CHECK(plan.rewrites == 1);
  CHECK(plan.scans == 1);
  CHECK(plan.shared_ctes == 1);
  CHECK(plan.shared_cte_scans == 2);
  CHECK(plan.hinted_scans == 0);
  CHECK(plan.filtered);
}

TEST_CASE_METHOD(scan_sharing_fixture, "scan sharing follows its flag", "[scan_sharing][plan]")
{
  std::string const query = sirius::test::read_tpch_query_file(22);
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
  auto const check_declined = [&](std::string const& query) {
    CAPTURE(query);
    auto const plan = inspect(query);
    CHECK(plan.rewrites == 0);
    CHECK(plan.text == inspect(query, false).text);
  };

  // Only the outer reader uses v, so the deep chain is left unexpanded and still shares.
  CHECK(inspect("SELECT v, (SELECT sum(c_custkey) FROM customer) FROM (" + chain(16, "v") + ")")
          .rewrites == 1);
  check_declined(
    "SELECT v, (SELECT sum(c_custkey) FROM customer) FROM "
    "(SELECT random() AS v FROM customer)");
  // A linear (shallow-expansion) projection chain fits within the budget; a doubling chain does
  // not.
  CHECK(inspect(aggregate_over(chain(16, "1"), "sum(v)")).rewrites == 1);
  check_declined(aggregate_over(chain(16, "v"), "sum(v)"));
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing counts each scan source at most once",
                 "[scan_sharing][plan]")
{
  auto copy_res =
    con->Query("COPY customer TO " + files.file_literal("customer2.parquet") + " (FORMAT PARQUET)");
  REQUIRE_FALSE(copy_res->HasError());
  auto view_res = con->Query("CREATE VIEW pq_customer2 AS SELECT * FROM read_parquet(" +
                             files.file_literal("customer2.parquet") + ")");
  REQUIRE_FALSE(view_res->HasError());

  // Unrelated UNION ALL branches over a second Parquet file with the same schema must capture
  // each scan once rather than comparing every pair quadratically.
  for (std::size_t const total_scans : {4u, 8u, 16u, 32u}) {
    CAPTURE(total_scans);
    std::string sql =
      "SELECT c_custkey, c_acctbal FROM pq_customer WHERE c_acctbal > "
      "(SELECT avg(c_acctbal) FROM pq_customer)";
    for (std::size_t i = 2; i < total_scans; ++i) {
      sql += " UNION ALL SELECT c_custkey, c_acctbal FROM pq_customer2";
    }
    auto const plan = inspect(sql);
    CHECK(plan.rewrites == 1);
    CHECK(plan.shared_ctes == 1);
    CHECK(plan.shared_cte_scans == 2);
    CHECK(plan.read_view_captures == total_scans);
  }

  // A third scan of the candidate's own Parquet view still prevents sharing, with linear captures.
  {
    std::string sql =
      "SELECT c_custkey, c_acctbal FROM pq_customer WHERE c_acctbal > "
      "(SELECT avg(c_acctbal) FROM pq_customer)"
      " UNION ALL SELECT c_custkey, c_acctbal FROM pq_customer";
    for (std::size_t i = 3; i < 8; ++i) {
      sql += " UNION ALL SELECT c_custkey, c_acctbal FROM pq_customer2";
    }
    auto const plan = inspect(sql);
    CHECK(plan.rewrites == 0);
    CHECK(plan.text == inspect(sql, false).text);
    CHECK(plan.read_view_captures == 8);
  }

  // Unrelated scans with a different schema are never captured.
  {
    std::string const sql =
      "SELECT c_custkey FROM pq_customer WHERE c_acctbal > "
      "(SELECT avg(c_acctbal) FROM pq_customer)"
      " UNION ALL SELECT o_orderkey FROM pq_orders"
      " UNION ALL SELECT o_orderkey FROM pq_orders"
      " UNION ALL SELECT o_orderkey FROM pq_orders";
    auto const plan = inspect(sql);
    CHECK(plan.rewrites == 1);
    CHECK(plan.read_view_captures == 2);
  }

  // Multiple independent candidate pairs sharing one schema reuse the first counting pass.
  {
    std::string const sql =
      "SELECT c_custkey, c_acctbal FROM pq_customer WHERE c_acctbal > "
      "(SELECT avg(c_acctbal) FROM pq_customer)"
      " UNION ALL "
      "SELECT c_custkey, c_acctbal FROM pq_customer2 WHERE c_acctbal > "
      "(SELECT avg(c_acctbal) FROM pq_customer2)";
    auto const plan = inspect(sql);
    CHECK(plan.rewrites == 2);
    CHECK(plan.shared_ctes == 2);
    CHECK(plan.shared_cte_scans == 4);
    CHECK(plan.read_view_captures == 4);
  }

  // Multiple independent candidate pairs across different schemas count each schema once even
  // after the first pair has been rewritten.
  {
    std::string const sql =
      "SELECT c_custkey FROM pq_customer WHERE c_acctbal > "
      "(SELECT avg(c_acctbal) FROM pq_customer)"
      " UNION ALL "
      "SELECT o_orderkey FROM pq_orders WHERE o_custkey > "
      "(SELECT avg(o_custkey) FROM pq_orders)";
    auto const plan = inspect(sql);
    CHECK(plan.rewrites == 2);
    CHECK(plan.shared_ctes == 2);
    CHECK(plan.shared_cte_scans == 4);
    CHECK(plan.read_view_captures == 4);
  }

  // Mismatched same-schema candidates preceding a matching candidate still capture each scan once.
  {
    auto copy3 = con->Query("COPY customer TO " + files.file_literal("customer3.parquet") +
                            " (FORMAT PARQUET)");
    REQUIRE_FALSE(copy3->HasError());
    auto view3 = con->Query("CREATE VIEW pq_customer3 AS SELECT * FROM read_parquet(" +
                            files.file_literal("customer3.parquet") + ")");
    REQUIRE_FALSE(view3->HasError());

    std::string sql;
    for (int i = 0; i < 15; ++i) {
      if (i > 0) { sql += " UNION ALL "; }
      sql +=
        "SELECT c_custkey, c_acctbal FROM pq_customer WHERE c_acctbal > "
        "(SELECT avg(c_acctbal) FROM pq_customer2)";
    }
    sql +=
      " UNION ALL "
      "SELECT c_custkey, c_acctbal FROM pq_customer3 WHERE c_acctbal > "
      "(SELECT avg(c_acctbal) FROM pq_customer3)";
    auto const plan = inspect(sql);
    CHECK(plan.rewrites == 1);
    CHECK(plan.shared_ctes == 1);
    CHECK(plan.shared_cte_scans == 2);
    CHECK(plan.read_view_captures == 32);
  }

  // Plans with no shareable candidate or with sampled scans capture zero read views.
  {
    auto const no_candidate =
      inspect("SELECT c_custkey FROM pq_customer UNION ALL SELECT c_custkey FROM pq_customer2");
    CHECK(no_candidate.rewrites == 0);
    CHECK(no_candidate.read_view_captures == 0);

    std::string const sampled_sql =
      "SELECT c_custkey FROM pq_customer TABLESAMPLE BERNOULLI(50 PERCENT) WHERE c_acctbal > "
      "(SELECT avg(c_acctbal) FROM pq_customer)";
    auto const sampled = inspect(sampled_sql);
    CHECK(sampled.rewrites == 0);
    CHECK(sampled.read_view_captures == 0);
  }
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing charges hidden optional IN filter children against the budget",
                 "[scan_sharing][plan]")
{
  // Both scans carry an optional IN hint whose inner predicate lives in bind data. Three deep
  // copies (two scan filter conversions plus optional_filters_covered) fit at 100 values and
  // exceed the 4,096-node budget at 1,500 and 2,100 values.
  for (int const width : {100, 1500, 2100}) {
    CAPTURE(width);
    std::string list = "c_custkey IN (1";
    for (int i = 1; i < width; ++i) {
      list += "," + std::to_string(2 * i + 1);
    }
    list += ")";
    auto const sql = "SELECT c_custkey, (SELECT max(c_custkey) FROM customer WHERE " + list +
                     ") FROM customer WHERE " + list;
    auto const plain = inspect(sql, false);
    REQUIRE(plain.hinted_scans == 2);
    auto const plan = inspect(sql);
    CHECK(plan.rewrites == (width == 100 ? 1 : 0));
  }
}

TEST_CASE_METHOD(scan_sharing_fixture,
                 "scan sharing declines selective subqueries that add a variable-width scan "
                 "column",
                 "[scan_sharing][plan]")
{
  // Selective subquery over a VARCHAR column (c_phone) that the outer scan does not read: decline
  // so the subquery keeps its own pruned scan instead of widening the full outer scan.
  {
    std::string const sql =
      "SELECT c_custkey FROM customer WHERE c_acctbal > "
      "(SELECT avg(length(c_phone)) FROM customer WHERE c_nationkey < 5)";
    auto const plain = inspect(sql, false);
    auto const plan  = inspect(sql);
    CHECK(plan.rewrites == 0);
    CHECK(plan.text == plain.text);
  }

  // Controls that still share:
  // 1. No added condition (both scans already read all rows of c_phone).
  CHECK(inspect("SELECT c_custkey FROM customer WHERE c_acctbal > "
                "(SELECT avg(length(c_phone)) FROM customer)")
          .rewrites == 1);
  // 2. Outer scan already reads c_phone.
  CHECK(inspect("SELECT c_custkey, c_phone FROM customer WHERE c_acctbal > "
                "(SELECT avg(length(c_phone)) FROM customer WHERE c_nationkey < 5)")
          .rewrites == 1);
  // 3. Selective subquery over a fixed-width column only.
  CHECK(inspect("SELECT c_custkey FROM customer WHERE c_acctbal > "
                "(SELECT avg(c_acctbal) FROM customer WHERE c_nationkey < 5)")
          .rewrites == 1);
}
