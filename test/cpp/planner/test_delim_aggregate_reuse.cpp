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
#include "planner/sirius_plan_delim_aggregate_reuse.hpp"
#include "utils/parquet_fixture_utils.hpp"
#include "utils/sirius_test_env.hpp"
#include "utils/table_filter_test_utils.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/catalog/catalog_entry/table_catalog_entry.hpp>
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/main/config.hpp>
#include <duckdb/main/settings.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/expression/bound_cast_expression.hpp>
#include <duckdb/planner/expression/bound_columnref_expression.hpp>
#include <duckdb/planner/expression/bound_constant_expression.hpp>
#include <duckdb/planner/expression/bound_lambda_expression.hpp>
#include <duckdb/planner/expression_iterator.hpp>
#include <duckdb/planner/operator/logical_aggregate.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/operator/logical_projection.hpp>
#include <duckdb/planner/planner.hpp>

#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace duckdb;
using T = sirius::op::SiriusPhysicalOperatorType;

namespace {

/// Parse and optimize @p query and let @p prepare edit the optimized plan. Then, with @p rewrite
/// set, apply the rewrite; resolve the plan and hand it to @p consume inside a transaction. Returns
/// the number of aggregates rewritten.
template <class Prepare, class Consume>
std::size_t with_resolved_plan(
  Connection& con, std::string const& query, bool rewrite, Prepare&& prepare, Consume&& consume)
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
    prepare(*plan);
    if (rewrite) {
      rewrites =
        sirius::planner::reuse_delim_rows_for_subquery_aggregates(context, *planner.binder, plan);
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

std::size_t count(sirius::op::sirius_physical_operator* root, T type)
{
  if (!root) { return 0; }
  std::size_t found = root->type == type ? 1 : 0;
  for (auto& child : root->children) {
    found += count(child.get(), type);
  }
  return found;
}

struct delim_reuse_fixture {
  delim_reuse_fixture()
  {
    auto cfg = std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test" / "cpp" / "config" / "data" /
               "minimal.yaml";
    // The GPU seq_scan ingestible requires a single-file block manager: an on-disk database.
    db  = sirius::test::open_sirius_db(db_dir.file("delim_reuse.db").c_str(), cfg);
    con = std::make_unique<Connection>(*db);
    for (char const* sql :
         {"CREATE TABLE part (p_partkey BIGINT, p_brand VARCHAR, p_container VARCHAR, "
          "p_size INTEGER, p_mfgr VARCHAR)",
          "INSERT INTO part SELECT range, 'Brand#' || (range % 5), 'C' || (range % 4), "
          "range % 7, 'M' || (range % 3) FROM range(1, 201)",
          "CREATE TABLE lineitem (l_partkey BIGINT, l_suppkey BIGINT, l_quantity DECIMAL(15, 2), "
          "l_extendedprice DECIMAL(15, 2), l_shipmode VARCHAR, l_discount DOUBLE)",
          "INSERT INTO lineitem SELECT (range * 7) % 200 + 1, range % 40 + 1, range % 50 + 1, "
          "(range % 1000) * 1.5, CASE WHEN range % 3 = 0 THEN 'AIR' ELSE 'RAIL' END, "
          "(range % 10) / 100.0 FROM range(5000)",
          "CREATE TABLE partsupp (ps_partkey BIGINT, ps_suppkey BIGINT, "
          "ps_supplycost DECIMAL(15, 2))",
          "INSERT INTO partsupp SELECT p, (p + s * 10) % 40 + 1, ((p * 31 + s * 17) % 997) / 10 "
          "FROM range(1, 201) t(p), range(4) u(s)",
          "CREATE TABLE supplier (s_suppkey BIGINT, s_name VARCHAR, s_nationkey INTEGER, "
          "s_acctbal DECIMAL(15, 2))",
          "INSERT INTO supplier SELECT range, 'S' || range, range % 25, range * 3.25 "
          "FROM range(1, 41)",
          "CREATE TABLE nation (n_nationkey INTEGER, n_name VARCHAR, n_regionkey INTEGER)",
          "INSERT INTO nation SELECT range, 'N' || range, range % 5 FROM range(25)",
          "CREATE TABLE region (r_regionkey INTEGER, r_name VARCHAR)",
          "INSERT INTO region VALUES (0, 'AFRICA'), (1, 'AMERICA'), (2, 'ASIA'), (3, 'EUROPE'), "
          "(4, 'MIDDLE EAST')",
          "CREATE TABLE widths (k BIGINT, i INTEGER, b BIGINT, d9 DECIMAL(9, 2), "
          "d18 DECIMAL(18, 2), s SMALLINT, d4 DECIMAL(4, 1), h HUGEINT, d38 DECIMAL(38, 0))",
          "INSERT INTO widths SELECT range % 7, range, range, range, range, range, range / 10, "
          "range, range FROM range(100)"}) {
      auto result = con->Query(sql);
      INFO(sql);
      REQUIRE_FALSE(result->HasError());
    }
  }

  std::size_t rewrites(std::string const& query)
  {
    return rewrites(query, [](LogicalOperator&) {});
  }

  /// The aggregates rewritten in @p query's plan once @p prepare has edited it.
  template <class Prepare>
  std::size_t rewrites(std::string const& query, Prepare&& prepare)
  {
    return with_resolved_plan(
      *con, query, true, std::forward<Prepare>(prepare), [](ClientContext&, auto&) {});
  }

  /// The rewritten count and plan text for @p query with @p rewrite toggled.
  template <class Prepare = decltype([](LogicalOperator&) {})>
  std::pair<std::size_t, std::string> plan_text(std::string const& query,
                                                bool rewrite,
                                                Prepare&& prepare = {})
  {
    std::string text;
    auto const count = with_resolved_plan(
      *con, query, rewrite, std::forward<Prepare>(prepare), [&](ClientContext&, auto& plan) {
        text = plan->ToString();
      });
    return {count, std::move(text)};
  }

  /// Assert that @p query rewrites @p expected aggregates and, when declined, leaves the plan
  /// unchanged.
  template <class Prepare = decltype([](LogicalOperator&) {})>
  void check_rewrites(std::string const& query, std::size_t expected, Prepare&& prepare = {})
  {
    auto const [actual, after] = plan_text(query, true, prepare);
    INFO(after);
    CHECK(actual == expected);
    if (expected == 0) { CHECK(after == plan_text(query, false, prepare).second); }
  }

  /// Scans in @p query's physical plan, with and without the rewrite.
  std::pair<std::size_t, std::size_t> scans(std::string const& query)
  {
    std::size_t rewritten = 0, original = 0;
    for (bool const rewrite : {true, false}) {
      with_resolved_plan(
        *con,
        query,
        rewrite,
        [](LogicalOperator&) {},
        [&](ClientContext& context, auto& plan) {
          sirius::planner::sirius_physical_plan_generator gen(context);
          auto physical = gen.create_plan(std::move(plan));
          REQUIRE(physical);
          (rewrite ? rewritten : original) = count(physical.get(), T::GPU_SCAN);
        });
    }
    return {rewritten, original};
  }

  sirius::test::scratch_dir db_dir{"delim_reuse"};
  std::unique_ptr<DuckDB> db;
  std::unique_ptr<Connection> con;
};

/// TPC-H q17's shape: an AVG over every lineitem of the outer row's part.
std::string q17_shape(std::string const& outer_filter    = "",
                      std::string const& subquery        = "0.2 * avg(l_quantity)",
                      std::string const& subquery_filter = "l_partkey = p_partkey")
{
  return "SELECT sum(l_extendedprice) / 7.0 AS avg_yearly FROM lineitem, part "
         "WHERE p_partkey = l_partkey AND p_brand = 'Brand#3' AND p_container = 'C1' " +
         outer_filter + " AND l_quantity < (SELECT " + subquery + " FROM lineitem WHERE " +
         subquery_filter + ")";
}

/// TPC-H q2's shape: a MIN over the part's suppliers in one region, joined the same way.
std::string q2_shape(std::string const& subquery_tables = "partsupp, supplier, nation, region",
                     std::string const& subquery_filter =
                       "s_suppkey = ps_suppkey AND s_nationkey = n_nationkey AND "
                       "n_regionkey = r_regionkey AND r_name = 'EUROPE'")
{
  return "SELECT s_acctbal, s_name, n_name, p_partkey, p_mfgr "
         "FROM part, supplier, partsupp, nation, region "
         "WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey AND p_size = 3 "
         "AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey AND r_name = 'EUROPE' "
         "AND ps_supplycost = (SELECT min(ps_supplycost) FROM " +
         subquery_tables + " WHERE p_partkey = ps_partkey AND " + subquery_filter + ")";
}

void collect_lineitem_scans(LogicalOperator& op, std::vector<LogicalGet*>& found)
{
  if (op.type == LogicalOperatorType::LOGICAL_GET) {
    auto& get = op.Cast<LogicalGet>();
    if (auto const table = get.GetTable(); table && table->name == "lineitem") {
      found.push_back(&get);
    }
  }
  for (auto& child : op.children) {
    collect_lineitem_scans(*child, found);
  }
}

LogicalOperator* find_materialized_cte(LogicalOperator& op)
{
  if (op.type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE) { return &op; }
  for (auto& child : op.children) {
    if (auto* found = find_materialized_cte(*child)) { return found; }
  }
  return nullptr;
}

/// The two `lineitem` scans of a q17-shaped plan.
struct lineitem_scans {
  LogicalGet* outer_rows;  ///< In the delim CTE's definition: the outer rows'
  LogicalGet* subquery;    ///< In the CTE's consumer: the subquery aggregate's
};

lineitem_scans find_lineitem_scans(LogicalOperator& plan)
{
  auto* const cte = find_materialized_cte(plan);
  REQUIRE(cte != nullptr);
  std::vector<LogicalGet*> outer_rows;
  std::vector<LogicalGet*> subquery;
  collect_lineitem_scans(*cte->children[0], outer_rows);
  collect_lineitem_scans(*cte->children[1], subquery);
  REQUIRE(outer_rows.size() == 1);
  REQUIRE(subquery.size() == 1);
  return {outer_rows[0], subquery[0]};
}

/// The optional filter `l_partkey IN (1, 2)`, as DuckDB adds one to prune a scan.
void add_optional_partkey_filter(LogicalGet& get)
{
  sirius::test::add_optional_in_filter(get, "l_partkey", {Value::BIGINT(1), Value::BIGINT(2)});
}

void collect_lambdas(LogicalOperator& op, std::vector<BoundLambdaExpression*>& found)
{
  auto const visit_expr = [&](unique_ptr<Expression>& expr) {
    if (!expr) { return; }
    ExpressionIterator::VisitExpressionClassMutable(
      expr, ExpressionClass::BOUND_LAMBDA, [&](unique_ptr<Expression>& lambda) {
        found.push_back(&lambda->Cast<BoundLambdaExpression>());
      });
  };
  for (auto& expr : op.expressions) {
    visit_expr(expr);
  }
  if (op.type == LogicalOperatorType::LOGICAL_GET) {
    auto& get = op.Cast<LogicalGet>();
    for (auto const& entry : get.table_filters) {
      if (entry.Filter().filter_type == TableFilterType::EXPRESSION_FILTER) {
        auto& filter = get.table_filters.GetFilterByColumnIndexMutable(entry.GetIndex())
                         .Cast<ExpressionFilter>();
        visit_expr(filter.expr);
      }
    }
  }
  for (auto& child : op.children) {
    collect_lambdas(*child, found);
  }
}

/// The two `BoundLambdaExpression` nodes (outer rows and subquery) of a q17-shaped plan.
struct lambda_pair {
  BoundLambdaExpression* outer_rows;
  BoundLambdaExpression* subquery;
};

lambda_pair find_lambdas(LogicalOperator& plan)
{
  auto* const cte = find_materialized_cte(plan);
  REQUIRE(cte != nullptr);
  std::vector<BoundLambdaExpression*> outer_rows;
  std::vector<BoundLambdaExpression*> subquery;
  collect_lambdas(*cte->children[0], outer_rows);
  collect_lambdas(*cte->children[1], subquery);
  REQUIRE(outer_rows.size() == 1);
  REQUIRE(subquery.size() == 1);
  return {outer_rows[0], subquery[0]};
}

}  // namespace

TEST_CASE_METHOD(delim_reuse_fixture,
                 "delim reuse computes q17- and q2-shaped aggregates from the outer rows",
                 "[delim_reuse][plan]")
{
  CHECK(rewrites(q17_shape()) == 1);
  CHECK(rewrites(q2_shape()) == 1);
  // The subquery's second scan of lineitem, and of partsupp, go. DuckDB already shares
  // supplier, nation and region between the two sides as a CTE.
  CHECK(scans(q17_shape()) == std::pair<std::size_t, std::size_t>{2, 3});
  CHECK(scans(q2_shape()) == std::pair<std::size_t, std::size_t>{5, 6});
}

TEST_CASE_METHOD(delim_reuse_fixture,
                 "delim reuse covers MIN and MAX, and outer rows keyed by the subquery's column",
                 "[delim_reuse][plan]")
{
  CHECK(rewrites(q17_shape("", "max(l_quantity) - min(l_quantity)")) == 1);
  // Keyed by the lineitems' own, nullable, column, each repeated once per region.
  CHECK(rewrites("SELECT l_partkey, r_name, l_quantity, (SELECT avg(l2.l_quantity) FROM "
                 "lineitem l2 WHERE l2.l_partkey = l1.l_partkey) FROM lineitem l1, region "
                 "WHERE r_regionkey < 2") == 1);
  // The outer rows do not keep the aggregated column.
  CHECK(rewrites("SELECT l_partkey, r_name, (SELECT avg(l2.l_quantity) FROM lineitem l2 "
                 "WHERE l2.l_partkey = l1.l_partkey) FROM lineitem l1, region "
                 "WHERE r_regionkey < 2") == 0);
  // DuckDB decorrelates this one itself, into a join with an aggregate over all of lineitem.
  CHECK(rewrites("SELECT l_partkey, l_quantity FROM lineitem l1 WHERE l_quantity > "
                 "(SELECT avg(l_quantity) FROM lineitem l2 WHERE l2.l_partkey = l1.l_partkey)") ==
        0);
}

TEST_CASE_METHOD(delim_reuse_fixture,
                 "delim reuse leaves subqueries whose rows differ from the outer rows alone",
                 "[delim_reuse][plan]")
{
  // The outer rows drop lineitems the subquery counts.
  CHECK(rewrites(q17_shape("AND l_shipmode = 'AIR'")) == 0);
  // The subquery keeps fewer lineitems than the outer rows.
  CHECK(rewrites(q17_shape(
          "", "0.2 * avg(l_quantity)", "l_partkey = p_partkey AND l_shipmode = 'AIR'")) == 0);
  // Correlated on another column than the join key.
  CHECK(rewrites(q17_shape("", "0.2 * avg(l_quantity)", "l_suppkey = p_partkey")) == 0);
  // Aggregates that count repeated rows, and an AVG whose sum depends on the order.
  CHECK(rewrites(q17_shape("", "0.01 * sum(l_quantity)")) == 0);
  CHECK(rewrites(q17_shape("", "0.01 * count(*)")) == 0);
  CHECK(rewrites(q17_shape("", "avg(l_discount)")) == 0);
  // A subquery over another table.
  CHECK(rewrites("SELECT sum(l_extendedprice) FROM lineitem, part WHERE p_partkey = l_partkey "
                 "AND p_brand = 'Brand#3' AND l_quantity < "
                 "(SELECT min(ps_supplycost) FROM partsupp WHERE ps_partkey = p_partkey)") == 0);
  // Another region, or every supplier rather than the outer rows' region.
  CHECK(rewrites(q2_shape("partsupp, supplier, nation, region",
                          "s_suppkey = ps_suppkey AND s_nationkey = n_nationkey AND "
                          "n_regionkey = r_regionkey AND r_name = 'ASIA'")) == 0);
  CHECK(rewrites(q2_shape("partsupp, supplier", "s_suppkey = ps_suppkey")) == 0);
}

TEST_CASE_METHOD(
  delim_reuse_fixture,
  "delim reuse leaves subqueries whose conditions differ in an ambiguous constant alone",
  "[delim_reuse][plan]")
{
  auto const by_divisor = [](std::string const& divisor) {
    return "l_discount / '" + divisor + "'::DOUBLE > 0";
  };
  // Control: the same unambiguous condition on both sides (`> 0` binds a directly compared 0.0).
  CHECK(rewrites(q17_shape("AND " + by_divisor("2.0"),
                           "0.2 * avg(l_quantity)",
                           "l_partkey = p_partkey AND " + by_divisor("2.0"))) == 1);
  // Control: identical 0.0 on both sides pairs under lockstep bit-exact comparison.
  CHECK(rewrites(q17_shape("AND " + by_divisor("0.0"),
                           "0.2 * avg(l_quantity)",
                           "l_partkey = p_partkey AND " + by_divisor("0.0"))) == 1);
  // DuckDB's expression equality treats 0.0 and -0.0 as equal, yet dividing by them gives
  // infinities of opposite sign.
  CHECK(rewrites(q17_shape("AND " + by_divisor("0.0"),
                           "0.2 * avg(l_quantity)",
                           "l_partkey = p_partkey AND " + by_divisor("-0.0"))) == 0);
}

TEST_CASE_METHOD(delim_reuse_fixture,
                 "delim reuse declines conditions holding ambiguous constants",
                 "[delim_reuse][plan]")
{
  struct constant_case {
    char const* label;
    char const* outer_cond;
    char const* sub_cond;
    std::size_t expected;
  };
  auto const tc = GENERATE(values<constant_case>({
    // Negative zero as a direct comparison operand, and symmetry when swapped.
    {"negative zero direct comparison (subquery)",
     "l_discount > '0.0'::DOUBLE",
     "l_discount > '-0.0'::DOUBLE",
     0},
    {"negative zero direct comparison (outer)",
     "l_discount > '-0.0'::DOUBLE",
     "l_discount > '0.0'::DOUBLE",
     0},
    {"negative zero arithmetic (outer)",
     "l_discount / '-0.0'::DOUBLE > 0",
     "l_discount / '0.0'::DOUBLE > 0",
     0},
    {"positive zero arithmetic",
     "l_discount / '0.0'::DOUBLE > 0",
     "l_discount / '0.0'::DOUBLE > 0",
     1},
    {"negative zero FLOAT direct comparison",
     "l_discount::FLOAT > '0.0'::FLOAT",
     "l_discount::FLOAT > '-0.0'::FLOAT",
     0},
    {"positive zero direct comparison control",
     "l_discount > '0.0'::DOUBLE",
     "l_discount > '0.0'::DOUBLE",
     1},
    // NaN constants (DOUBLE and FLOAT).
    {"NaN DOUBLE",
     "l_discount + 'NaN'::DOUBLE > l_suppkey",
     "l_discount + 'NaN'::DOUBLE > l_suppkey",
     0},
    {"NaN FLOAT",
     "l_discount::FLOAT + 'NaN'::FLOAT > l_suppkey",
     "l_discount::FLOAT + 'NaN'::FLOAT > l_suppkey",
     0},
    // Nested constants compare lockstep element by element; non-NULL VARIANT fails closed.
    {"nested float constant",
     "list_contains([0.01, 0.02]::DOUBLE[], l_discount)",
     "list_contains([0.01, 0.02]::DOUBLE[], l_discount)",
     1},
    {"nested interval constant",
     "len(CASE WHEN l_suppkey > 10 THEN [INTERVAL 1 MONTH, INTERVAL 2 MONTH] "
     "ELSE CAST(NULL AS INTERVAL[]) END) > 0",
     "len(CASE WHEN l_suppkey > 10 THEN [INTERVAL 1 MONTH, INTERVAL 2 MONTH] "
     "ELSE CAST(NULL AS INTERVAL[]) END) > 0",
     1},
    {"nested interval 1 month vs 30 days",
     "len(CASE WHEN l_suppkey > 10 THEN [INTERVAL 1 MONTH, INTERVAL 2 MONTH] "
     "ELSE CAST(NULL AS INTERVAL[]) END) > 0",
     "len(CASE WHEN l_suppkey > 10 THEN [INTERVAL 30 DAY, INTERVAL 60 DAY] "
     "ELSE CAST(NULL AS INTERVAL[]) END) > 0",
     0},
    {"non-NULL VARIANT constant",
     "variant_typeof(CASE WHEN l_suppkey > 10 THEN TRY_CAST(l_discount AS VARIANT) ELSE "
     "1::VARIANT END) = 'INT32'",
     "variant_typeof(CASE WHEN l_suppkey > 10 THEN TRY_CAST(l_discount AS VARIANT) ELSE "
     "1::VARIANT END) = 'INT32'",
     0},
    // Control: nested constants of integers or strings still pair.
    {"nested integer constant control",
     "list_contains([1::BIGINT, 2::BIGINT], l_suppkey)",
     "list_contains([1::BIGINT, 2::BIGINT], l_suppkey)",
     1},
    {"nested string constant control",
     "list_contains(['AIR', 'RAIL'], l_shipmode)",
     "list_contains(['AIR', 'RAIL'], l_shipmode)",
     1},
    // Top-level INTERVAL compares exact.
    {"top-level interval constant",
     "CASE WHEN l_suppkey > 10 THEN INTERVAL 1 MONTH ELSE INTERVAL 2 MONTH END > INTERVAL 30 DAY",
     "CASE WHEN l_suppkey > 10 THEN INTERVAL 1 MONTH ELSE INTERVAL 2 MONTH END > INTERVAL 30 DAY",
     1},
    // DuckDB marks list_transform / list_filter fallible, so delim reuse declines them under
    // flat::can_throw (lambda constant equality is exercised directly in test_flat_tree.cpp).
    {"lambda body negative zero (outer)",
     "list_transform([l_discount], lambda x: x / '-0.0'::DOUBLE)[1] > 0",
     "list_transform([l_discount], lambda x: x / '0.0'::DOUBLE)[1] > 0",
     0},
    {"lambda body negative zero (subquery)",
     "list_transform([l_discount], lambda x: x / '0.0'::DOUBLE)[1] > 0",
     "list_transform([l_discount], lambda x: x / '-0.0'::DOUBLE)[1] > 0",
     0},
    {"lambda body positive zero arithmetic (fallible list_transform declines)",
     "list_transform([l_discount], lambda x: x / '0.0'::DOUBLE)[1] > 0",
     "list_transform([l_discount], lambda x: x / '0.0'::DOUBLE)[1] > 0",
     0},
    {"lambda body positive zero filter (fallible list_filter declines)",
     "len(list_filter([l_discount], lambda x: x > '0.0'::DOUBLE)) > 0",
     "len(list_filter([l_discount], lambda x: x > '0.0'::DOUBLE)) > 0",
     0},
    // NULL constants of scalar, nested, and VARIANT types pair when their exact types match.
    {"NULL DOUBLE constant",
     "CASE WHEN l_suppkey > 10 THEN l_discount ELSE CAST(NULL AS DOUBLE) END > 0",
     "CASE WHEN l_suppkey > 10 THEN l_discount ELSE CAST(NULL AS DOUBLE) END > 0",
     1},
    {"NULL INTERVAL constant",
     "CASE WHEN l_suppkey > 10 THEN INTERVAL 1 DAY ELSE CAST(NULL AS INTERVAL) END > INTERVAL 0 "
     "DAY",
     "CASE WHEN l_suppkey > 10 THEN INTERVAL 1 DAY ELSE CAST(NULL AS INTERVAL) END > INTERVAL 0 "
     "DAY",
     1},
    {"NULL nested DOUBLE[] constant",
     "len(CASE WHEN l_suppkey > 10 THEN [l_discount] ELSE CAST(NULL AS DOUBLE[]) END) > 0",
     "len(CASE WHEN l_suppkey > 10 THEN [l_discount] ELSE CAST(NULL AS DOUBLE[]) END) > 0",
     1},
    {"NULL VARIANT constant",
     "variant_typeof(CASE WHEN l_suppkey > 10 THEN TRY_CAST(l_discount AS VARIANT) "
     "ELSE CAST(NULL AS VARIANT) END) = 'DOUBLE'",
     "variant_typeof(CASE WHEN l_suppkey > 10 THEN TRY_CAST(l_discount AS VARIANT) "
     "ELSE CAST(NULL AS VARIANT) END) = 'DOUBLE'",
     1},
  }));
  CAPTURE(tc.label, tc.outer_cond, tc.sub_cond);
  auto const query = q17_shape(std::string{"AND "} + tc.outer_cond,
                               "0.2 * avg(l_quantity)",
                               std::string{"l_partkey = p_partkey AND "} + tc.sub_cond);
  check_rewrites(query, tc.expected);
}

TEST_CASE_METHOD(delim_reuse_fixture,
                 "delim reuse declines throwing subquery predicates and projections",
                 "[delim_reuse][plan]")
{
  struct order_case {
    char const* label;
    char const* outer_cond;
    char const* sub_cond;
    std::size_t expected;
  };
  auto const tc = GENERATE(values<order_case>({
    {"same-order throwing OR declines",
     "(l_suppkey = 1 OR CAST(l_quantity AS TINYINT) > l_partkey)",
     "(l_suppkey = 1 OR CAST(l_quantity AS TINYINT) > l_partkey)",
     0},
    {"swapped throwing OR declines",
     "(l_suppkey = 1 OR CAST(l_quantity AS TINYINT) > l_partkey)",
     "(CAST(l_quantity AS TINYINT) > l_partkey OR l_suppkey = 1)",
     0},
    {"same-order throwing nested AND declines",
     "(l_suppkey = 2 OR (l_suppkey = 1 AND CAST(l_quantity AS TINYINT) > l_partkey))",
     "(l_suppkey = 2 OR (l_suppkey = 1 AND CAST(l_quantity AS TINYINT) > l_partkey))",
     0},
    {"swapped throwing nested AND declines",
     "(l_suppkey = 2 OR (l_suppkey = 1 AND CAST(l_quantity AS TINYINT) > l_partkey))",
     "(l_suppkey = 2 OR (CAST(l_quantity AS TINYINT) > l_partkey AND l_suppkey = 1))",
     0},
    {"swapped non-throwing OR still reuses",
     "(l_suppkey = 1 OR l_suppkey > 35)",
     "(l_suppkey > 35 OR l_suppkey = 1)",
     1},
  }));
  CAPTURE(tc.label, tc.outer_cond, tc.sub_cond);
  auto const query = q17_shape(std::string{"AND "} + tc.outer_cond,
                               "0.2 * avg(l_quantity)",
                               std::string{"l_partkey = p_partkey AND "} + tc.sub_cond);
  check_rewrites(query, tc.expected);
}

TEST_CASE_METHOD(delim_reuse_fixture,
                 "delim reuse declines a throwing subquery projection",
                 "[delim_reuse][plan]")
{
  // Wrap the subquery aggregate's input in a LogicalProjection that passes through its columns
  // plus one extra column (either a plain column ref or a throwing TINYINT cast). The non-throwing
  // control must still reuse (1), while the throwing projection must decline under can_throw(sub).
  auto const wrap_subquery_with_projection = [](bool throwing) {
    return [throwing](LogicalOperator& plan) {
      auto* const cte = find_materialized_cte(plan);
      REQUIRE(cte != nullptr);
      LogicalAggregate* sub_agg = nullptr;
      auto const find_agg       = [&](auto const& self, LogicalOperator& op) -> void {
        if (sub_agg) { return; }
        if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
            !op.expressions.empty()) {
          sub_agg = &op.Cast<LogicalAggregate>();
          return;
        }
        for (auto& child : op.children) {
          self(self, *child);
        }
      };
      find_agg(find_agg, *cte->children[1]);
      REQUIRE(sub_agg != nullptr);
      REQUIRE(sub_agg->children.size() == 1);

      auto& input = *sub_agg->children[0];
      input.ResolveOperatorTypes();
      auto const bindings = input.GetColumnBindings();
      REQUIRE(bindings.size() == input.types.size());
      TableIndex const proj_index(9000);
      vector<unique_ptr<Expression>> proj_exprs;
      for (std::size_t i = 0; i < bindings.size(); ++i) {
        proj_exprs.push_back(make_uniq<BoundColumnRefExpression>(input.types[i], bindings[i]));
      }
      // Append one extra projected column over the first numeric input column.
      auto extra = proj_exprs[0]->Copy();
      if (throwing) {
        extra = BoundCastExpression::AddDefaultCastToType(std::move(extra), LogicalType::TINYINT);
        REQUIRE(extra->CanThrow());
      } else {
        REQUIRE_FALSE(extra->CanThrow());
      }
      proj_exprs.push_back(std::move(extra));

      auto proj = make_uniq<LogicalProjection>(proj_index, std::move(proj_exprs));
      proj->children.push_back(std::move(sub_agg->children[0]));
      proj->ResolveOperatorTypes();
      sub_agg->children[0] = std::move(proj);

      auto const rebind = [&](unique_ptr<Expression>& expr) {
        ExpressionIterator::VisitExpressionClassMutable(
          expr, ExpressionClass::BOUND_COLUMN_REF, [&](unique_ptr<Expression>& ref) {
            auto& col = ref->Cast<BoundColumnRefExpression>();
            for (std::size_t i = 0; i < bindings.size(); ++i) {
              if (col.Binding() == bindings[i]) {
                col.BindingMutable() = ColumnBinding(proj_index, ProjectionIndex(i));
                return;
              }
            }
          });
      };
      for (auto& g : sub_agg->groups) {
        rebind(g);
      }
      for (auto& e : sub_agg->expressions) {
        rebind(e);
      }
    };
  };

  auto const query = q17_shape();
  check_rewrites(query, 1, wrap_subquery_with_projection(/*throwing=*/false));
  check_rewrites(query, 0, wrap_subquery_with_projection(/*throwing=*/true));

  // A throwing filter only on the outer rows' non-subquery table (`part`) also declines under
  // `can_throw(rows)` (control: a non-throwing filter on `p_mfgr` still reuses).
  check_rewrites(q17_shape("AND p_mfgr = 'M1'"), 1);
  check_rewrites(q17_shape("AND CAST(p_mfgr AS INTEGER) > 0"), 0);
}

TEST_CASE_METHOD(delim_reuse_fixture,
                 "delim reuse declines separate filter predicates around a throwing cast",
                 "[delim_reuse][plan]")
{
  auto const find_subquery_lineitem_filter = [](LogicalOperator& plan) -> LogicalOperator* {
    auto* const cte = find_materialized_cte(plan);
    REQUIRE(cte != nullptr);
    LogicalOperator* found = nullptr;
    auto const walk        = [&](auto const& self, LogicalOperator& op) -> void {
      if (op.type == LogicalOperatorType::LOGICAL_FILTER && op.children.size() == 1 &&
          op.children[0]->type == LogicalOperatorType::LOGICAL_GET) {
        auto const& get = op.children[0]->Cast<LogicalGet>();
        if (auto const table = get.GetTable(); table && table->name == "lineitem") {
          found = &op;
          return;
        }
      }
      for (auto& child : op.children) {
        self(self, *child);
      }
    };
    // Search only the CTE consumer side (where the subquery lives), leaving the outer side intact.
    walk(walk, *cte->children[1]);
    return found;
  };

  std::string const throwing_cond = "l_suppkey % 2 = 0 AND CAST(l_partkey AS TINYINT) > l_suppkey";
  auto const throwing_query       = q17_shape(
    "AND " + throwing_cond, "0.2 * avg(l_quantity)", "l_partkey = p_partkey AND " + throwing_cond);
  // Both same-order and swapped filter expressions around a throwing cast decline.
  check_rewrites(throwing_query, 0);
  check_rewrites(throwing_query, 0, [&](LogicalOperator& plan) {
    auto* const sub_filter = find_subquery_lineitem_filter(plan);
    REQUIRE(sub_filter != nullptr);
    REQUIRE(sub_filter->expressions.size() == 2);
    std::swap(sub_filter->expressions[0], sub_filter->expressions[1]);
  });

  // Control: swapping truly non-throwing separate filter expressions still reuses.
  std::string const safe_cond =
    "(CASE WHEN l_suppkey > 5 THEN true ELSE l_partkey > 10 END) AND "
    "(CASE WHEN l_suppkey > 3 THEN true ELSE l_partkey > 20 END)";
  auto const safe_query = q17_shape(
    "AND " + safe_cond, "0.2 * avg(l_quantity)", "l_partkey = p_partkey AND " + safe_cond);
  check_rewrites(safe_query, 1, [&](LogicalOperator& plan) {
    auto* const sub_filter = find_subquery_lineitem_filter(plan);
    REQUIRE(sub_filter != nullptr);
    REQUIRE(sub_filter->expressions.size() == 2);
    REQUIRE_FALSE(sub_filter->expressions[0]->CanThrow());
    REQUIRE_FALSE(sub_filter->expressions[1]->CanThrow());
    std::swap(sub_filter->expressions[0], sub_filter->expressions[1]);
  });
}

TEST_CASE_METHOD(delim_reuse_fixture,
                 "delim reuse declines fallible lambda predicates regardless of captures",
                 "[delim_reuse][plan]")
{
  // DuckDB marks list_transform fallible, so flat::can_throw declines the subquery regardless of
  // capture constants (lambda capture equality is exercised directly in test_flat_tree.cpp).
  std::string const cond = "list_transform([l_discount], lambda x: x + 1.0)[1] > 0";
  auto const query =
    q17_shape("AND " + cond, "0.2 * avg(l_quantity)", "l_partkey = p_partkey AND " + cond);
  auto const [label, outer_val, sub_val] = GENERATE(table<char const*, double, double>({
    {"non-zero control", 1.0, 1.0},
    {"positive zero on both", 0.0, 0.0},
    {"negative zero on subquery", 0.0, -0.0},
    {"negative zero on outer", -0.0, 0.0},
    {"NaN on both",
     std::numeric_limits<double>::quiet_NaN(),
     std::numeric_limits<double>::quiet_NaN()},
  }));
  CAPTURE(label);
  check_rewrites(query, 0, [&](LogicalOperator& plan) {
    auto const lambdas = find_lambdas(plan);
    REQUIRE(lambdas.outer_rows->Captures().empty());
    REQUIRE(lambdas.subquery->Captures().empty());
    lambdas.outer_rows->CapturesMutable().push_back(
      make_uniq<BoundConstantExpression>(Value::DOUBLE(outer_val)));
    lambdas.subquery->CapturesMutable().push_back(
      make_uniq<BoundConstantExpression>(Value::DOUBLE(sub_val)));
  });
}

TEST_CASE_METHOD(delim_reuse_fixture,
                 "delim reuse limits AVG to inputs whose repeated sum cannot overflow",
                 "[delim_reuse][plan]")
{
  // Each row of widths is repeated once per region, which scales the AVG's sum.
  auto const repeated_avg = [](std::string const& column) {
    return "SELECT a.k, a." + column + ", r_name, (SELECT avg(b." + column +
           ") FROM widths b WHERE b.k = a.k) FROM widths a, region WHERE r_regionkey < 2";
  };
  for (char const* column : {"i", "b", "d9", "d18"}) {
    CAPTURE(column);
    CHECK(rewrites(repeated_avg(column)) == 1);
  }
  for (char const* column : {"s", "d4", "h", "d38"}) {
    CAPTURE(column);
    CHECK(rewrites(repeated_avg(column)) == 0);
  }
  // MIN and MAX do not sum, so any width is reused.
  CHECK(rewrites("SELECT a.k, a.d38, r_name, (SELECT max(b.d38) FROM widths b WHERE b.k = a.k) "
                 "FROM widths a, region WHERE r_regionkey < 2") == 1);
}

TEST_CASE_METHOD(delim_reuse_fixture,
                 "delim reuse declines outer rows with an optional filter the subquery lacks",
                 "[delim_reuse][plan]")
{
  // The outer rows supply the subquery aggregate's rows. An optional filter on their scan may have
  // removed rows its own branch does not need but the subquery does.
  SECTION("only the outer rows' scan carries it")
  {
    CHECK(rewrites(q17_shape(), [](LogicalOperator& plan) {
            auto const scans = find_lineitem_scans(plan);
            add_optional_partkey_filter(*scans.outer_rows);
            REQUIRE(sirius::test::has_optional_filter(*scans.outer_rows));
            REQUIRE_FALSE(sirius::test::has_optional_filter(*scans.subquery));
          }) == 0);
  }
  // Rows the subquery's own optional filter may remove are rows it does not need.
  SECTION("only the subquery's scan carries it")
  {
    CHECK(rewrites(q17_shape(), [](LogicalOperator& plan) {
            auto const scans = find_lineitem_scans(plan);
            add_optional_partkey_filter(*scans.subquery);
            REQUIRE_FALSE(sirius::test::has_optional_filter(*scans.outer_rows));
            REQUIRE(sirius::test::has_optional_filter(*scans.subquery));
          }) == 1);
  }
  SECTION("both scans carry it")
  {
    CHECK(rewrites(q17_shape(), [](LogicalOperator& plan) {
            auto const scans = find_lineitem_scans(plan);
            add_optional_partkey_filter(*scans.outer_rows);
            add_optional_partkey_filter(*scans.subquery);
          }) == 1);
  }
  SECTION("optional filter holding an ambiguous constant declines")
  {
    auto const query = q17_shape("AND l_discount < 0.05",
                                 "0.2 * avg(l_quantity)",
                                 "l_partkey = p_partkey AND l_discount < 0.05");
    auto const [label, outer_val, sub_val, expected] =
      GENERATE(table<char const*, double, double, std::size_t>({
        {"non-zero control", 0.02, 0.02, 1},
        {"positive zero on both", 0.0, 0.0, 1},
        {"negative zero on subquery", 0.0, -0.0, 0},
        {"negative zero on outer", -0.0, 0.0, 0},
        {"NaN on both",
         std::numeric_limits<double>::quiet_NaN(),
         std::numeric_limits<double>::quiet_NaN(),
         0},
      }));
    CAPTURE(label);
    auto const attach = [&](LogicalOperator& plan) {
      auto const scans = find_lineitem_scans(plan);
      sirius::test::add_optional_in_filter(
        *scans.outer_rows, "l_discount", {Value::DOUBLE(outer_val)});
      sirius::test::add_optional_in_filter(*scans.subquery, "l_discount", {Value::DOUBLE(sub_val)});
    };
    check_rewrites(query, expected, attach);
  }
}

TEST_CASE_METHOD(delim_reuse_fixture,
                 "delim reuse declines nontrivial cross predicates on non-identity keys",
                 "[delim_reuse][plan]")
{
  for (char const* sql :
       {"CREATE TABLE signed_s (k DOUBLE, x INTEGER, v DOUBLE)",
        "INSERT INTO signed_s VALUES (CAST('0.0' AS DOUBLE), 1, 3.0), "
        "(CAST('-0.0' AS DOUBLE), 5, 4.0)",
        "CREATE TABLE signed_p (k DOUBLE, f INTEGER, d DOUBLE)",
        "INSERT INTO signed_p VALUES (CAST('0.0' AS DOUBLE), 0, CAST('inf' AS DOUBLE))",
        "CREATE TABLE int_s (k BIGINT, x INTEGER)",
        "INSERT INTO int_s VALUES (1, 1), (1, 5)",
        "CREATE TABLE int_p (k BIGINT, d BIGINT)",
        "INSERT INTO int_p VALUES (1, 2)"}) {
    auto result = con->Query(sql);
    INFO(sql);
    REQUIRE_FALSE(result->HasError());
  }

  // `1.0 / s.k = p.d` separates `+0.0` from `-0.0` even though `p.k = s.k` equates them, so
  // reusing the outer rows would lose the `-0.0` group member. Both divisor `0.0` and `1.0` must
  // decline.
  for (char const* divisor : {"CAST('0.0' AS DOUBLE)", "1.0"}) {
    CAPTURE(divisor);
    std::string const query =
      "SELECT s.k, s.x, "
      "(SELECT max(t.x) FROM signed_s t WHERE t.k = p.k AND t.v / " +
      std::string(divisor) +
      " > 0) AS mx "
      "FROM signed_s s, signed_p p "
      "WHERE p.k = s.k AND p.f = 0 AND 1.0 / s.k = p.d AND s.v / " +
      std::string(divisor) + " > 0";
    check_rewrites(query, 0);
  }

  // Positive control: a plain equality on the DOUBLE key preserves uniform repetition per group.
  for (char const* divisor : {"CAST('0.0' AS DOUBLE)", "1.0"}) {
    CAPTURE(divisor);
    std::string const query =
      "SELECT s.k, s.x, "
      "(SELECT max(t.x) FROM signed_s t WHERE t.k = p.k AND t.v / " +
      std::string(divisor) +
      " > 0) AS mx "
      "FROM signed_s s, signed_p p "
      "WHERE p.k = s.k AND p.f = 0 AND s.v / " +
      std::string(divisor) + " > 0";
    check_rewrites(query, 1);
  }

  // Identity-preserving keys (BIGINT) still allow non-throwing nontrivial cross predicates over
  // the key (unlike DOUBLE, where a cross inequality or function over the key declines).
  check_rewrites("SELECT s.k, s.x, (SELECT max(t.x) FROM int_s t WHERE t.k = p.k) AS mx "
                 "FROM int_s s, int_p p WHERE p.k = s.k AND s.k < p.d",
                 1);
}
