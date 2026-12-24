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

#include "planner/scalar_aggregate_merge.hpp"
#include "planner/sirius_plan_flat_tree.hpp"
#include "sirius_context.hpp"
#include "utils/parquet_fixture_utils.hpp"
#include "utils/sirius_test_env.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/expression/bound_aggregate_expression.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/planner.hpp>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <vector>

using namespace duckdb;

namespace {

struct plan_stats {
  std::size_t merged     = 0;  ///< What `merge_scalar_aggregates` returned
  std::size_t scans      = 0;
  std::size_t aggregates = 0;              ///< Aggregate operators
  std::size_t filtered   = 0;              ///< Aggregate functions with a FILTER
  std::set<std::string> filtered_columns;  ///< Read by the filter right below an aggregate
  std::string text;
};

void inspect(LogicalOperator& op, plan_stats& stats)
{
  if (op.type == LogicalOperatorType::LOGICAL_GET) { ++stats.scans; }
  if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
    ++stats.aggregates;
    for (auto const& expression : op.expressions) {
      if (expression->Cast<BoundAggregateExpression>().GetFilter()) { ++stats.filtered; }
    }
    auto& input = *op.children[0];
    sirius::planner::flat::flat_tree tree;
    if (input.type == LogicalOperatorType::LOGICAL_FILTER &&
        sirius::planner::flat::flatten(input, tree, nullptr)) {
      for (auto const& predicate : tree.predicates) {
        for (auto const& column : sirius::planner::flat::columns_read(*predicate)) {
          auto const& leaf = tree.leaves.at(column.table_index.index);
          if (leaf.kind != sirius::planner::flat::leaf_kind::scan) { continue; }
          stats.filtered_columns.insert(
            leaf.op->Cast<LogicalGet>().names[column.column_index].GetIdentifierName());
        }
      }
    }
  }
  for (auto const& child : op.children) {
    inspect(*child, stats);
  }
}

unique_ptr<LogicalOperator> bind(Planner& planner, Connection& con, std::string const& sql)
{
  Parser parser(*con.context);
  parser.ParseQuery(sql);
  REQUIRE(parser.statements.size() == 1);
  planner.CreatePlan(std::move(parser.statements[0]));
  REQUIRE(planner.plan);
  return std::move(planner.plan);
}

/// The plan as the binder leaves it, with the merge applied to it.
plan_stats merged(Connection& con, std::string const& sql)
{
  plan_stats stats;
  con.context->RunFunctionInTransaction([&] {
    Planner planner(*con.context);
    auto plan    = bind(planner, con, sql);
    stats.merged = sirius::planner::merge_scalar_aggregates(*con.context, *planner.binder, *plan);
    CHECK(sirius::planner::merge_scalar_aggregates(*con.context, *planner.binder, *plan) == 0);
    plan->ResolveOperatorTypes();
    inspect(*plan, stats);
    stats.text = plan->ToString();
    // DuckDB checks in debug builds only that every column an operator reads is one its children
    // output.
    ColumnBindingResolver verifier(/*verify_only=*/true);
    REQUIRE_NOTHROW(verifier.VisitOperator(*plan));
  });
  return stats;
}

/// The plan after DuckDB's optimizer, Sirius's hooks included.
plan_stats optimized(Connection& con, std::string const& sql)
{
  plan_stats stats;
  con.context->RunFunctionInTransaction([&] {
    Planner planner(*con.context);
    auto plan = bind(planner, con, sql);
    Optimizer optimizer(*planner.binder, *con.context);
    plan = optimizer.Optimize(std::move(plan));
    if (auto state = get_sirius_connection_state(*con.context)) { state->clear_captured_plan(); }
    inspect(*plan, stats);
    stats.text = plan->ToString();
  });
  return stats;
}

/// Parquet files, as DuckDB has rewrites of its own for its tables.
struct scalar_merge_fixture {
  scalar_merge_fixture()
  {
    auto const config = std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test" / "cpp" / "config" /
                        "data" / "minimal.yaml";
    db  = sirius::test::open_sirius_db(dir.file("merge.db").c_str(), config);
    con = std::make_unique<Connection>(*db);
    parquet("sales",
            "SELECT range AS id, (range % 100)::INTEGER AS q, (range % 37)::DECIMAL(7,2) AS price, "
            "(range % 91)::DECIMAL(7,2) AS coupon, (range % 7)::INTEGER AS store, "
            "(range % 48)::INTEGER AS half_hour, (range % 9)::VARCHAR AS code, (range % "
            "5)::DECIMAL(4,1) AS small FROM range(2000)");
    parquet("returns", "SELECT (range % 100)::INTEGER AS q, range AS loss FROM range(300)");
    parquet("stores", "SELECT range::INTEGER AS s, 'n' || (range % 3) AS name FROM range(7)");
    parquet(
      "times",
      "SELECT range::INTEGER AS t, (range // 2)::INTEGER AS h, (range % 2 * 30)::INTEGER AS m "
      "FROM range(48)");
  }

  void run(std::string const& sql)
  {
    auto const result = con->Query(sql);
    INFO(sql);
    REQUIRE_FALSE(result->HasError());
  }

  void parquet(std::string const& name, std::string const& rows)
  {
    auto const file = sirius::test::sql_literal(dir.file(name + ".parquet"));
    run("COPY (" + rows + ") TO " + file + " (FORMAT parquet)");
    run("CREATE VIEW " + name + " AS FROM read_parquet(" + file + ")");
  }

  sirius::test::scratch_dir dir{"scalar_aggregate_merge"};
  std::unique_ptr<DuckDB> db;
  std::unique_ptr<Connection> con;
};

using columns = std::set<std::string>;

std::string count_at(std::string const& hour, std::string const& more = "")
{
  return "(SELECT count(*) AS n FROM sales, stores, times WHERE store = s AND half_hour = t AND "
         "name = 'n1' AND h = " +
         hour + more + ")";
}

}  // namespace

TEST_CASE_METHOD(scalar_merge_fixture,
                 "scalar aggregate merge - subqueries over one table read it once",
                 "[scalar_aggregate_merge][plan]")
{
  // The shape of TPC-DS q9: scalar subqueries beside the row of another table.
  auto const bucket = [](std::string const& range) {
    std::string const rows = " FROM sales WHERE q BETWEEN " + range + ")";
    return "CASE WHEN (SELECT count(*)" + rows + " > 10 THEN (SELECT avg(price)" + rows +
           " ELSE (SELECT avg(coupon)" + rows + " END";
  };
  auto const q9 =
    "SELECT " + bucket("1 AND 20") + ", " + bucket("21 AND 40") + " FROM stores WHERE s = 1";
  auto const result = merged(*con, q9);
  INFO(result.text);
  CHECK(result.merged == 5);
  CHECK(result.scans == 2);
  CHECK(result.aggregates == 1);
  CHECK(result.filtered == 6);
  CHECK(result.filtered_columns == columns{"q"});

  // The hook applies it.
  auto const after = optimized(*con, q9);
  INFO(after.text);
  CHECK(after.scans == 2);
  CHECK(after.aggregates == 1);
}

TEST_CASE_METHOD(scalar_merge_fixture,
                 "scalar aggregate merge - subqueries over one join compute it once",
                 "[scalar_aggregate_merge][plan]")
{
  // The shape of TPC-DS q88. The conditions all of them have stay below the aggregate.
  auto const result =
    merged(*con,
           "SELECT * FROM " + count_at("8", " AND m >= 30") + " a, " +
             count_at("9", " AND m < 30") + " b, " + count_at("9", " AND m >= 30") + " c");
  INFO(result.text);
  CHECK(result.merged == 2);
  CHECK(result.scans == 3);
  CHECK(result.aggregates == 1);
  CHECK(result.filtered == 3);
  CHECK(result.filtered_columns == columns{"store", "s", "half_hour", "t", "name", "h", "m"});

  // Scans are matched by what they read, not by their place in the FROM clause.
  auto const reordered = merged(*con,
                                "SELECT * FROM (SELECT sum(price) FROM sales, stores WHERE store = "
                                "s AND q = 1) a, (SELECT sum(coupon) FROM stores, sales WHERE s = "
                                "store AND q = 2) b");
  INFO(reordered.text);
  CHECK(reordered.merged == 1);
  CHECK(reordered.scans == 2);
}

TEST_CASE_METHOD(scalar_merge_fixture,
                 "scalar aggregate merge - only conditions on one shared column filter the rows",
                 "[scalar_aggregate_merge][plan]")
{
  // The shape of TPC-DS q28. The OR over three columns stays in the FILTER clauses.
  auto const bucket = [](std::string const& range, std::string const& from) {
    return "(SELECT avg(price), count(price), count(DISTINCT price) FROM sales WHERE q BETWEEN " +
           range + " AND (price BETWEEN " + from + " AND " + from + " + 10 OR coupon BETWEEN " +
           from + " AND " + from + " + 5))";
  };
  auto const result = merged(
    *con, "SELECT * FROM " + bucket("0 AND 5", "8") + " a, " + bucket("6 AND 10", "20") + " b");
  INFO(result.text);
  CHECK(result.merged == 1);
  CHECK(result.scans == 1);
  CHECK(result.filtered == 6);
  CHECK(result.filtered_columns == columns{"q"});
}

TEST_CASE_METHOD(
  scalar_merge_fixture,
  "scalar aggregate merge - equal rows need no FILTER, and each source has its group",
  "[scalar_aggregate_merge][plan]")
{
  auto const same_rows =
    merged(*con, "SELECT (SELECT sum(price) FROM sales), (SELECT max(coupon) + 1 FROM sales)");
  INFO(same_rows.text);
  CHECK(same_rows.merged == 1);
  CHECK(same_rows.scans == 1);
  CHECK(same_rows.filtered == 0);

  auto const two_sources = merged(*con,
                                  "SELECT (SELECT sum(price) FROM sales WHERE q = 1), "
                                  "(SELECT sum(loss) FROM returns WHERE q = 1), "
                                  "(SELECT sum(price) FROM sales WHERE q = 2), "
                                  "(SELECT sum(loss) FROM returns WHERE q = 2)");
  INFO(two_sources.text);
  CHECK(two_sources.merged == 2);
  CHECK(two_sources.scans == 2);
  CHECK(two_sources.aggregates == 2);
}

TEST_CASE_METHOD(scalar_merge_fixture,
                 "scalar aggregate merge - the columns above a cross product keep their places",
                 "[scalar_aggregate_merge][plan]")
{
  // DuckDB decorrelates `d` into a join whose projection map holds positions of the cross product
  // below it, where `d` stands between two aggregates that are merged. With the columns moved, its
  // optimizer raised an INTERNAL error or crashed.
  std::string const from =
    "SELECT t.s, u0 FROM stores t LEFT JOIN ((SELECT sum(price) x FROM sales WHERE q = 1) a CROSS "
    "JOIN (SELECT count(*) u0 FROM stores) u CROSS JOIN (SELECT store y FROM sales WHERE store = "
    "t.s GROUP BY store) d CROSS JOIN (SELECT sum(price) z, count(*) z1 FROM sales WHERE q = 2) b) "
    "ON true ";
  auto const end    = GENERATE("WHERE u0 IN (SELECT s + 4 FROM stores)",
                            "JOIN stores w ON w.s = t.s WHERE u0 > 1",
                            "WHERE u0 > (SELECT avg(s) FROM stores)");
  auto const result = merged(*con, from + end);
  INFO(result.text);
  CHECK(result.merged == 1);
  REQUIRE_NOTHROW(optimized(*con, from + end));
}

TEST_CASE_METHOD(scalar_merge_fixture,
                 "scalar aggregate merge - other subqueries are left as they are",
                 "[scalar_aggregate_merge][plan]")
{
  auto const [label, a, b] = GENERATE(table<std::string, std::string, std::string>({
    {"different tables", "sum(q) FROM sales WHERE q = 1", "sum(q) FROM returns WHERE q = 2"},
    // Merged, the scan could skip no row group for either condition.
    {"conditions on different columns",
     "sum(price) FROM sales WHERE q = 1",
     "sum(price) FROM sales WHERE store = 2"},
    {"one more condition on one side",
     "sum(price) FROM sales WHERE q = 1",
     "sum(price) FROM sales WHERE q = 2 AND store = 2"},
    {"a condition on one side only", "sum(price) FROM sales", "sum(price) FROM sales WHERE q = 2"},
    {"no condition on one column alone",
     "sum(price) FROM sales WHERE q = 1 OR store = 1",
     "sum(price) FROM sales WHERE q = 2 OR store = 2"},
    // Without its join condition, the merged input would be a cross product.
    {"different join conditions",
     "sum(price) FROM sales, stores WHERE store = s AND q = 1",
     "sum(price) FROM sales, stores WHERE q = s AND q = 2"},
    {"one more table",
     "sum(price) FROM sales WHERE q = 1",
     "sum(price) FROM sales, stores WHERE store = s AND q = 2"},
    {"a self-join",
     "count(*) FROM sales x, sales y WHERE x.id = y.id AND x.q = 1",
     "count(*) FROM sales x, sales y WHERE x.id = y.id AND x.q = 2"},
    {"an outer join",
     "count(*) FROM sales LEFT JOIN stores ON store = s WHERE q = 1",
     "count(*) FROM sales LEFT JOIN stores ON store = s WHERE q = 2"},
    // The cast could throw on a row that only the other subquery selects.
    {"a condition that can throw",
     "sum(price) FROM sales WHERE q = 1 AND code::INTEGER = 3",
     "sum(price) FROM sales WHERE q = 2 AND code::INTEGER = 3"},
    {"an argument that can throw",
     "sum(code::INTEGER) FROM sales WHERE q = 1",
     "sum(code::INTEGER) FROM sales WHERE q = 2"},
    // The GPU scan cannot filter by the OR of the two.
    {"a condition the GPU cannot combine",
     "sum(price) FROM sales WHERE starts_with(code, '1')",
     "sum(price) FROM sales WHERE starts_with(code, '2')"},
    // The scan can filter by this column, but not output it for a FILTER.
    {"a condition on a column without a cuDF type",
     "sum(price) FROM sales WHERE small = 1",
     "sum(price) FROM sales WHERE small = 2"},
    {"a random condition",
     "sum(price) FROM sales WHERE q = 1 AND random() < 0.5",
     "sum(price) FROM sales WHERE q = 2 AND random() < 0.5"},
    {"an aggregate the GPU cannot filter",
     "first(price) FROM sales WHERE q = 1",
     "first(price) FROM sales WHERE q = 2"},
    {"a FILTER of its own",
     "sum(price) FILTER (WHERE store = 1) FROM sales WHERE q = 1",
     "sum(price) FILTER (WHERE store = 1) FROM sales WHERE q = 2"},
    {"a sample",
     "sum(price) FROM sales TABLESAMPLE 10% WHERE q = 1",
     "sum(price) FROM sales TABLESAMPLE 10% WHERE q = 2"},
    {"a limit below",
     "sum(price) FROM (SELECT * FROM sales LIMIT 5) WHERE q = 1",
     "sum(price) FROM (SELECT * FROM sales LIMIT 5) WHERE q = 2"},
    // These may return another number of rows than one.
    {"HAVING",
     "sum(price) FROM sales WHERE q = 1 HAVING sum(price) > 5",
     "sum(price) FROM sales WHERE q = 2 HAVING sum(price) > 5"},
    {"GROUP BY",
     "sum(price) FROM sales WHERE q = 1 GROUP BY store",
     "sum(price) FROM sales WHERE q = 2 GROUP BY store"},
  }));
  auto const result = merged(*con, "SELECT * FROM (SELECT " + a + ") a, (SELECT " + b + ") b");
  INFO(label);
  INFO(result.text);
  CHECK(result.merged == 0);
  CHECK(result.aggregates == 2);
}
