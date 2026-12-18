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

// Which projection expressions transparent/push_narrowing_expressions.hpp moves below an inner
// join, on DuckDB's optimized plans with Sirius's optimizer settings, and that DuckDB's CPU engine
// returns the original rows from the rewritten plan.

#include "transparent/push_narrowing_expressions.hpp"

#include <catch.hpp>
#include <duckdb.hpp>  // IWYU pragma: keep
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/main/client_context.hpp>
#include <duckdb/main/config.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/optimizer/optimizer_extension.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/logical_operator.hpp>
#include <duckdb/planner/planner.hpp>
#include <unistd.h>

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <system_error>

namespace {

/// Whether the fixture's optimizer extension rewrites the next plans DuckDB optimizes.
struct pushdown_request : duckdb::OptimizerExtensionInfo {
  bool enabled      = false;
  std::size_t moved = 0;
};

void push_down(duckdb::OptimizerExtensionInput& input,
               duckdb::unique_ptr<duckdb::LogicalOperator>& plan)
{
  auto& request = static_cast<pushdown_request&>(*input.info);
  if (request.enabled) {
    request.moved += sirius::transparent::push_narrowing_expressions(*plan, input.optimizer.binder);
  }
}

/// The optimizers Sirius plans without (sirius_extension.cpp: publish_transparent_optimizer_mask).
constexpr char const* disabled_optimizers =
  "in_clause,compressed_materialization,partial_aggregate_pushdown,grouping_sets,aggregate_reuse,"
  "distinct_aggregate_rewrite,scalar_fn_pushdown,late_materialization";

/// lineitem and orders as Parquet files read through views, as Sirius plans TPC-H.
struct pushdown_fixture {
  duckdb::DuckDB db{nullptr};
  duckdb::Connection con{db};
  std::filesystem::path dir;
  duckdb::shared_ptr<pushdown_request> request = duckdb::make_shared_ptr<pushdown_request>();

  void run(std::string const& sql)
  {
    auto result = con.Query(sql);
    INFO(sql);
    REQUIRE_FALSE(result->HasError());
  }

  void parquet_table(std::string const& name, std::string const& select)
  {
    auto const file = (dir / (name + ".parquet")).string();
    run("COPY (" + select + ") TO '" + file + "' (FORMAT parquet)");
    run("CREATE VIEW " + name + " AS FROM read_parquet('" + file + "')");
  }

  pushdown_fixture()
  {
    static std::atomic<unsigned> counter{0};
    dir = std::filesystem::temp_directory_path() /
          ("sirius_pushdown_" + std::to_string(getpid()) + "_" + std::to_string(counter++));
    std::filesystem::create_directories(dir);
    run("SET disabled_optimizers = '" + std::string{disabled_optimizers} + "'");
    parquet_table(
      "lineitem",
      "SELECT (i % 500)::BIGINT AS l_orderkey, (i % 37)::BIGINT AS l_partkey, (i % "
      "7)::INTEGER AS l_linenumber, ((i % 50) + 1)::DECIMAL(15, 2) AS l_quantity, (i * "
      "1.5)::DECIMAL(15, 2) AS l_extendedprice, ((i % 10) / 100.0)::DECIMAL(15, 2) AS "
      "l_discount, ((i % 8) / 100.0)::DECIMAL(15, 2) AS l_tax, ((i % 50) + 1)::DOUBLE AS "
      "f_quantity, (i * 1.5)::DOUBLE AS f_extendedprice, ((i % 10) / 100.0)::DOUBLE AS "
      "f_discount, ((i % 8) / 100.0)::DOUBLE AS f_tax, (i * 2.24e16)::DECIMAL(38, 18) AS "
      "w_price, (i * 2.24e16)::DECIMAL(38, 18) AS w_rate FROM range(4000) t(i)");
    parquet_table("orders",
                  "SELECT i::BIGINT AS o_orderkey, DATE '1995-01-01' + (i % 300)::INTEGER AS "
                  "o_orderdate, (i * 3.25)::DECIMAL(15, 2) AS o_totalprice FROM range(500) t(i)");

    duckdb::OptimizerExtension extension;
    extension.optimize_function = push_down;
    extension.optimizer_info    = request;
    duckdb::OptimizerExtension::Register(duckdb::DBConfig::GetConfig(*db.instance),
                                         std::move(extension));
  }

  /// Checks that the rewrite moves @p moved expressions in DuckDB's optimized plan for @p sql, and
  /// that DuckDB then returns the rows of the original plan.
  void expect_same_rows(std::size_t moved, std::string const& sql)
  {
    INFO(sql);
    auto original = con.Query(sql);
    REQUIRE_FALSE(original->HasError());
    request->moved   = 0;
    request->enabled = true;
    auto rewritten   = con.Query(sql);
    request->enabled = false;
    REQUIRE_FALSE(rewritten->HasError());
    CHECK(request->moved == moved);
    CHECK(rewritten->ToString() == original->ToString());
  }

  ~pushdown_fixture()
  {
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
  }

  /// DuckDB's optimized plan for @p sql, as Sirius gets it (bindings, not yet resolved), rewritten;
  /// @p moved gets the number of moved expressions.
  duckdb::unique_ptr<duckdb::LogicalOperator> rewritten(
    std::string const& sql, std::size_t& moved, std::optional<std::size_t> join_rows = std::nullopt)
  {
    duckdb::unique_ptr<duckdb::LogicalOperator> plan;
    con.context->RunFunctionInTransaction([&] {
      duckdb::Parser parser(*con.context);
      parser.ParseQuery(sql);
      duckdb::Planner planner(*con.context);
      planner.CreatePlan(std::move(parser.statements[0]));
      duckdb::Optimizer optimizer(*planner.binder, *con.context);
      plan = optimizer.Optimize(std::move(planner.plan));
      if (join_rows) {
        // Keep the cutoff independent of DuckDB's estimates and choice of build side.
        auto* join = plan.get();
        while (join->children.size() == 1) {
          join = join->children[0].get();
        }
        REQUIRE(join->type == duckdb::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
        join->SetEstimatedCardinality(*join_rows);
        for (auto& input : join->children) {
          input->SetEstimatedCardinality(4000);
        }
      }
      moved = sirius::transparent::push_narrowing_expressions(*plan, *planner.binder);
      // The rewritten plan still resolves: every binding it reads exists below it, with its type.
      plan->ResolveOperatorTypes();
      duckdb::ColumnBindingResolver resolver;
      resolver.VisitOperator(*plan);
    });
    return plan;
  }
};

/// TPC-H Q9's shape: a yearly SUM of @p amount over lineitem joined to orders with @p join.
std::string yearly_sum(std::string const& amount,
                       std::string const& also        = "",
                       std::string const& join        = "join",
                       std::string const& outer_extra = "")
{
  return "select extract(year from o_orderdate) as o_year, sum(amount)" + outer_extra +
         " from (select o_orderdate, " + amount + " as amount" + also + " from lineitem " + join +
         " orders on o_orderkey = l_orderkey) group by o_year";
}

constexpr char const* q9_amount = "l_extendedprice * (1 - l_discount) - l_tax * l_quantity";
/// The same amount over the DOUBLE columns of a dataset without DECIMAL.
constexpr char const* q9_amount_double = "f_extendedprice * (1 - f_discount) - f_tax * f_quantity";

}  // namespace

TEST_CASE_METHOD(pushdown_fixture,
                 "pushdown limits extra evaluations on selective joins",
                 "[planner][push_narrowing_expressions]")
{
  std::size_t moved = 0;
  // Each input is estimated at 4000 rows: 800 is the 20% boundary.
  for (auto rows : {0, 40, 799, 800, 801}) {
    CAPTURE(rows);
    (void)rewritten(yearly_sum(q9_amount), moved, rows);
    CHECK(moved == (rows > 800 ? 1 : 0));
  }
}

TEST_CASE_METHOD(pushdown_fixture,
                 "a join estimated with DuckDB's default filter selectivity keeps the arithmetic "
                 "above it",
                 "[planner][push_narrowing_expressions]")
{
  // Without DuckDB's run-time join filters, as Sirius runs the plan.
  run("SET disabled_optimizers = '" + std::string{disabled_optimizers} + ",join_filter_pushdown'");
  parquet_table("boundary_facts",
                "SELECT (i % 100)::BIGINT AS k, (i % 17)::DOUBLE AS a, (i % 13)::DOUBLE AS b "
                "FROM range(200000) t(i)");
  parquet_table("boundary_dim",
                "SELECT i::BIGINT AS id, CASE WHEN i = 42 THEN 'acceptable' ELSE 'reject' END AS "
                "label FROM range(100) t(i)");
  // DuckDB estimates the LIKE at its default 20%, so the join at a fifth of the facts; 1% join.
  std::size_t moved = 0;
  auto const plan   = rewritten(
    "SELECT sum(amount), count(*) FROM (SELECT a * b AS amount FROM boundary_facts JOIN "
      "boundary_dim ON k = id WHERE label LIKE '%accept%') q",
    moved);
  INFO(plan->ToString());
  CHECK(moved == 0);
}

TEST_CASE_METHOD(pushdown_fixture,
                 "repeated references count once for width and must have a single consumer",
                 "[planner][push_narrowing_expressions]")
{
  expect_same_rows(1, yearly_sum("f_extendedprice * f_discount + f_extendedprice"));
  expect_same_rows(0, yearly_sum("f_extendedprice * f_extendedprice"));
  expect_same_rows(0,
                   yearly_sum("f_extendedprice * f_discount + f_extendedprice",
                              ", f_extendedprice * f_tax as other",
                              "join",
                              ", max(other)"));
}

TEST_CASE_METHOD(pushdown_fixture,
                 "independent products in a wide projection move together",
                 "[planner][push_narrowing_expressions]")
{
  constexpr std::size_t products = 64;
  std::string columns            = "SELECT i AS k";
  std::string sql                = "SELECT ";
  for (std::size_t i = 0; i < products; ++i) {
    auto const suffix = std::to_string(i);
    columns += ", (i + 1)::DOUBLE AS a" + suffix + ", (i + 2)::DOUBLE AS b" + suffix;
    if (i != 0) { sql += ", "; }
    sql += "a" + suffix + " * b" + suffix;
  }
  parquet_table("wide", columns + " FROM range(500) t(i)");
  std::size_t moved = 0;
  (void)rewritten(sql + " FROM wide JOIN orders ON k = o_orderkey", moved);
  CHECK(moved == products);
}

TEST_CASE_METHOD(pushdown_fixture,
                 "a DECIMAL expression narrower than its inputs is computed below the inner join",
                 "[planner][push_narrowing_expressions]")
{
  std::size_t moved = 0;
  (void)rewritten(yearly_sum(q9_amount), moved);
  CHECK(moved == 1);
}

TEST_CASE_METHOD(pushdown_fixture,
                 "a DOUBLE expression narrower than its inputs is computed below the inner join",
                 "[planner][push_narrowing_expressions]")
{
  std::size_t moved = 0;
  (void)rewritten(yearly_sum(q9_amount_double), moved);
  CHECK(moved == 1);
}

TEST_CASE_METHOD(
  pushdown_fixture,
  "expressions that would not narrow the rows, or are not DECIMAL or DOUBLE arithmetic, stay above "
  "the join",
  "[planner][push_narrowing_expressions]")
{
  struct variant {
    char const* why;
    std::string sql;
  };
  for (auto const& [why, sql] : {
         variant{"inputs from both sides of the join",
                 yearly_sum("l_extendedprice * (1 - l_discount) - o_totalprice * l_quantity")},
         variant{"a result as wide as its one input", yearly_sum("l_extendedprice * 2")},
         variant{"an input the projection also returns",
                 yearly_sum(q9_amount, ", l_quantity", "join", ", max(l_quantity)")},
         variant{"an outer join", yearly_sum(q9_amount, "", "left join")},
         variant{"integer arithmetic",
                 yearly_sum("l_orderkey * l_partkey - l_linenumber * l_partkey")},
         // DuckDB caps these results at 38 digits, and the inputs' statistics allow a value
         // above them: below the join, a row the join drops could overflow.
         variant{"a DECIMAL product that can leave its type", yearly_sum("w_price * w_rate")},
         variant{"a DECIMAL sum that can leave its type", yearly_sum("w_price + w_rate")},
       }) {
    INFO(why);
    std::size_t moved = 0;
    (void)rewritten(sql, moved);
    CHECK(moved == 0);
  }
}

TEST_CASE_METHOD(pushdown_fixture,
                 "an expression computed below the inner join gives the rows it gave above it",
                 "[planner][push_narrowing_expressions]")
{
  // Orders 250 to 1249: the join drops the line items of orders 0 to 249. A scan filter would not
  // do here, since DuckDB estimates it at 20%, where the rewrite stops.
  parquet_table("late_orders",
                "SELECT (i + 250)::BIGINT AS o_orderkey, DATE '1995-01-01' + (i % 300)::INTEGER "
                "AS o_orderdate FROM range(1000) t(i)");
  auto const yearly = [](std::string const& amount) {
    return "select extract(year from o_orderdate) as o_year, sum(amount), min(amount), count(*) "
           "from (select o_orderdate, " +
           amount +
           " as amount from lineitem join late_orders on o_orderkey = l_orderkey) group by o_year "
           "order by o_year";
  };
  expect_same_rows(1, yearly(q9_amount));
  expect_same_rows(1, yearly(q9_amount_double));
}

TEST_CASE_METHOD(pushdown_fixture,
                 "rows the join drops do not change what an expression computed below it returns",
                 "[planner][push_narrowing_expressions]")
{
  // DuckDB's run-time join filters would remove the dropped rows in the scan. Without them the
  // projection below the join computes every row, as Sirius does.
  run("SET disabled_optimizers = '" + std::string{disabled_optimizers} + ",join_filter_pushdown'");
  // Only the even keys have an order. Rows 2 to 7 hold the largest values, each on a row the join
  // keeps (even) and on one it drops (odd). In `a_over` and `d_over` the dropped row holds one
  // more, so `a_over * b` and `c + d_over` overflow on a row the original plan never computes.
  parquet_table(
    "items",
    "SELECT * EXCLUDE (i), CASE WHEN i = 3 THEN 10000000.02::DECIMAL(10, 2) ELSE a END AS a_over, "
    "CASE WHEN i = 7 THEN 50000000000000000000000000000000000001::DECIMAL(38, 0) ELSE d END AS "
    "d_over FROM (SELECT i, (i % 1000)::BIGINT AS k, CASE WHEN i IN (2, 3) THEN "
    "10000000.01::DECIMAL(10, 2) WHEN i IN (4, 5) THEN -10000000.01::DECIMAL(10, 2) ELSE (((i * "
    "37) % 20001 - 10000) / 100.0)::DECIMAL(10, 2) END AS a, CASE WHEN i IN (2, 3, 4, 5) THEN "
    "9999999.99::DECIMAL(9, 2) WHEN i % 13 = 0 THEN NULL ELSE (((i * 53) % 2001 - 1000) / "
    "100.0)::DECIMAL(9, 2) END AS b, CASE WHEN i IN (6, 7) THEN "
    "49999999999999999999999999999999999999::DECIMAL(38, 0) WHEN i % 17 = 0 THEN NULL ELSE (i * "
    "1000003 - 2000000000)::DECIMAL(38, 0) END AS c, CASE WHEN i IN (6, 7) THEN "
    "50000000000000000000000000000000000000::DECIMAL(38, 0) ELSE (i * 7 - 14000)::DECIMAL(38, 0) "
    "END AS d, CASE WHEN i % 5 = 0 THEN NULL ELSE (((i * 37) % 20001 - 10000) / "
    "100.0)::DECIMAL(15, 2) END AS s1, CASE WHEN i % 6 = 0 THEN NULL ELSE (((i * 53) % 201 - 100) "
    "/ 100.0)::DECIMAL(15, 2) END AS s2, CASE WHEN i = 9 THEN 1e308 WHEN i = 11 THEN "
    "'NaN'::DOUBLE WHEN i = 13 THEN '-Infinity'::DOUBLE WHEN i % 31 = 0 THEN NULL ELSE ((i * 41) "
    "% 2001 - 1000) / 4.0 END AS f1, CASE WHEN i = 9 THEN 1e308 ELSE ((i * 43) % 201 - 100) / 8.0 "
    "END AS f2 FROM range(2000) t(i))");
  parquet_table("evens",
                "SELECT (2 * i)::BIGINT AS even_k, (i % 7)::INTEGER AS g FROM range(500) t(i)");
  auto const grouped = [](std::string const& expression) {
    return "select g, count(*), count(e), min(e), max(e) from (select g, " + expression +
           " as e from items join evens on even_k = k) group by g order by g";
  };
  // The inputs' statistics reach exactly the largest value of the result type.
  expect_same_rows(1, grouped("a * b"));
  expect_same_rows(1, grouped("c + d"));
  // One more on a dropped row: computed below the join, DuckDB would raise.
  expect_same_rows(0, grouped("a_over * b"));
  expect_same_rows(0, grouped("c + d_over"));
  // NULL and negative inputs; 1e308 squared, NaN and an infinity on dropped rows.
  expect_same_rows(1, grouped("s1 * s2"));
  expect_same_rows(1, grouped("f1 * f2"));
}
