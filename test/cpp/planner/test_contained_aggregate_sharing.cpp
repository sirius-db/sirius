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

#include "planner/contained_aggregate_sharing.hpp"
#include "sirius_context.hpp"
#include "transparent/parquet_footer_statistics.hpp"
#include "utils/parquet_fixture_utils.hpp"
#include "utils/sirius_test_env.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/planner.hpp>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <tuple>

using namespace duckdb;

namespace {

struct plan_stats {
  std::size_t shared = 0;  ///< What `share_contained_aggregates` returned
  std::size_t scans  = 0;
  std::size_t ctes   = 0;
  std::string text;
};

void inspect(LogicalOperator const& op, plan_stats& stats)
{
  if (op.type == LogicalOperatorType::LOGICAL_GET) { ++stats.scans; }
  if (op.type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE) { ++stats.ctes; }
  for (auto const& child : op.children) {
    inspect(*child, stats);
  }
}

struct contained_fixture {
  contained_fixture()
  {
    auto const config = std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test" / "cpp" / "config" /
                        "data" / "minimal.yaml";
    db  = sirius::test::open_sirius_db(dir.file("contained.db").c_str(), config);
    con = std::make_unique<Connection>(*db);
    parquet("sales",
            "SELECT range AS id, (range % 20)::INTEGER AS promo, (range % 12)::INTEGER AS store, "
            "(range % 60)::INTEGER AS day, (range % 997)::DECIMAL(7,2) AS price, (range % "
            "997)::DOUBLE AS weight, (range % 9)::VARCHAR AS code FROM range(50000)");
    parquet("promos", "SELECT range::INTEGER AS p, 'c' || (range % 3) AS channel FROM range(20)");
    parquet("stores",
            "SELECT range::INTEGER AS s, 'state' || (range % 4) AS state, 'county' || (range % 6) "
            "AS county FROM range(12)");
    parquet("days", "SELECT range::INTEGER AS d, (range // 30)::INTEGER AS month FROM range(60)");
  }

  void parquet(std::string const& name, std::string const& rows)
  {
    auto const file = sirius::test::sql_literal(dir.file(name + ".parquet"));
    for (auto const& sql : {"COPY (" + rows + ") TO " + file + " (FORMAT parquet)",
                            "CREATE VIEW " + name + " AS FROM read_parquet(" + file + ")"}) {
      INFO(sql);
      REQUIRE_FALSE(con->Query(sql)->HasError());
    }
  }

  /// The plan as the binder leaves it, with the rule applied to it, or optimized with the hooks.
  plan_stats plan(std::string const& sql, bool optimize = false)
  {
    plan_stats stats;
    con->context->RunFunctionInTransaction([&] {
      auto& context = *con->context;
      Parser parser(context);
      parser.ParseQuery(sql);
      Planner planner(context);
      planner.CreatePlan(std::move(parser.statements[0]));
      auto plan = std::move(planner.plan);
      if (optimize) {
        Optimizer optimizer(*planner.binder, context);
        plan = optimizer.Optimize(std::move(plan));
        if (auto state = get_sirius_connection_state(context)) { state->clear_captured_plan(); }
      } else {
        // The hook reads the footers first: the rule needs the row counts and value ranges.
        sirius::transparent::add_parquet_footer_statistics(context, *plan);
        stats.shared = sirius::planner::share_contained_aggregates(context, *planner.binder, *plan);
      }
      inspect(*plan, stats);
      stats.text = plan->ToString();
      plan->ResolveOperatorTypes();
      ColumnBindingResolver verifier(/*verify_only=*/true);
      REQUIRE_NOTHROW(verifier.VisitOperator(*plan));
    });
    return stats;
  }

  sirius::test::scratch_dir dir{"contained_aggregate_sharing"};
  std::unique_ptr<DuckDB> db;
  std::unique_ptr<Connection> con;
};

/// The shape of TPC-DS q70: states ranked by their sales, and the sales of the best ones.
std::string best_states(std::string const& month = "month = 1", std::string const& value = "price")
{
  std::string const rows =
    " FROM sales, days, stores WHERE day = d AND store = s AND " + month + " ";
  return "SELECT sum(" + value +
         ") AS total, state, county, rank() OVER (PARTITION BY "
         "grouping(county) ORDER BY sum(" +
         value +
         ") DESC) FROM sales, days, stores WHERE day = "
         "d AND store = s AND month = 1 AND state IN (SELECT state FROM (SELECT state, rank() OVER "
         "(PARTITION BY state ORDER BY sum(" +
         value + ") DESC) AS ranking" + rows +
         "GROUP BY state) t WHERE ranking <= 5) GROUP BY ROLLUP (state, county)";
}

}  // namespace

TEST_CASE_METHOD(contained_fixture,
                 "contained aggregate sharing reads the tables of a restricted sum once",
                 "[contained_aggregate_sharing][plan]")
{
  // The shape of TPC-DS q61: all sales, and the ones with a promotion.
  std::string const q61 =
    "SELECT promoted, total, promoted / total FROM (SELECT sum(price) AS promoted FROM sales, "
    "stores, promos, days WHERE store = s AND promo = p AND day = d AND month = 1 AND state = "
    "'state1' AND (channel = 'c1' OR channel = 'c2')) a, (SELECT sum(price) AS total FROM sales, "
    "stores, days WHERE store = s AND day = d AND month = 1 AND state = 'state1') b";
  auto const result = plan(q61);
  INFO(result.text);
  CHECK(result.shared == 1);
  CHECK(result.ctes == 1);
  CHECK(result.scans == 4);
  // The hook applies it.
  auto const optimized = plan(q61, true);
  INFO(optimized.text);
  CHECK(optimized.scans == 4);
}

TEST_CASE_METHOD(contained_fixture,
                 "contained aggregate sharing feeds a sum and the subquery that restricts it",
                 "[contained_aggregate_sharing][plan]")
{
  auto const result = plan(best_states());
  INFO(result.text);
  CHECK(result.shared == 1);
  CHECK(result.ctes == 1);
  CHECK(result.scans == 3);
  auto const optimized = plan(best_states(), true);
  INFO(optimized.text);
  CHECK(optimized.scans == 3);
}

TEST_CASE_METHOD(contained_fixture,
                 "contained aggregate sharing joins more tables next to an IN over the shared sum",
                 "[contained_aggregate_sharing][plan]")
{
  // The wide aggregate stands inside the IN subquery, below the restricted one, which also joins
  // `promos`. Both lose their scans.
  std::string const query =
    "SELECT sum(price) FROM sales, promos WHERE store = p AND channel = 'c1' AND store IN (SELECT "
    "store FROM sales GROUP BY store HAVING sum(price) > 100)";
  auto const result = plan(query);
  INFO(result.text);
  CHECK(result.shared == 1);
  CHECK(result.scans == 2);
  REQUIRE_NOTHROW(plan(query, true));
}

TEST_CASE_METHOD(contained_fixture,
                 "contained aggregate sharing leaves other pairs as they are",
                 "[contained_aggregate_sharing][plan]")
{
  auto const [label, all, some] = GENERATE(table<std::string, std::string, std::string>({
    {"a condition that only the wider one has",
     "sum(price) FROM sales WHERE day < 9",
     "sum(price) FROM sales, promos WHERE promo = p AND channel = 'c1'"},
    {"another table",
     "sum(price) FROM sales, stores WHERE store = s",
     "sum(price) FROM sales, promos WHERE promo = p"},
    {"a restriction on nearly unique values",
     "sum(price) FROM sales",
     "sum(price) FROM sales, promos WHERE id = p"},
    {"a floating-point sum, which depends on the order",
     "sum(weight) FROM sales",
     "sum(weight) FROM sales, promos WHERE promo = p"},
    {"an average", "avg(price) FROM sales", "avg(price) FROM sales, promos WHERE promo = p"},
    {"an integer sum, whose partial results the GPU cannot hold in an empty table",
     "sum(day) FROM sales",
     "sum(day) FROM sales, promos WHERE promo = p"},
    {"only MIN and MAX, which the footers may answer",
     "max(price) FROM sales",
     "max(price) FROM sales, promos WHERE promo = p"},
    {"a DISTINCT sum",
     "sum(DISTINCT price) FROM sales",
     "sum(DISTINCT price) FROM sales, promos WHERE promo = p"},
    {"an argument of the restricting table",
     "sum(price) FROM sales",
     "sum(price * p) FROM sales, promos WHERE promo = p"},
    {"a restriction by a self-join",
     "sum(price) FROM sales",
     "sum(x.price) FROM sales x, sales y WHERE x.promo = y.store"},
    {"a restriction by an outer join",
     "sum(price) FROM sales",
     "sum(price) FROM sales LEFT JOIN promos ON promo = p WHERE channel IS NULL"},
    {"a cast that can throw",
     "sum(price) FROM sales",
     "sum(price) FROM sales, promos WHERE code::INTEGER = p"},
    {"a random restriction",
     "sum(price) FROM sales",
     "sum(price) FROM sales, promos WHERE promo = p AND random() < 0.5"},
    {"a group that only a cross-joined table gives",
     "sum(price) FROM sales",
     "sum(price) FROM sales, promos GROUP BY channel"},
  }));
  auto const result = plan("SELECT * FROM (SELECT " + all + ") a, (SELECT " + some + ") b");
  INFO(label);
  INFO(result.text);
  CHECK(result.shared == 0);
}

TEST_CASE_METHOD(contained_fixture,
                 "contained aggregate sharing keeps the scans that a condition above can prune",
                 "[contained_aggregate_sharing][plan]")
{
  std::string const by_store = "(SELECT store, sum(price) x FROM sales GROUP BY store)";
  std::string const promoted =
    "(SELECT store, sum(price) y FROM sales, promos WHERE promo = p AND channel = 'c1' GROUP BY "
    "store)";
  // DuckDB pushes the join or the filter on `store` below each aggregate.
  CHECK(
    plan("SELECT * FROM " + by_store + " a, " + promoted + " b WHERE a.store = b.store").shared ==
    0);
  CHECK(plan("SELECT * FROM (SELECT * FROM " + by_store + " WHERE store = 3) a, (SELECT * FROM " +
             promoted + " WHERE store = 4) b")
          .shared == 0);
  // Also through a second aggregate.
  CHECK(plan("SELECT * FROM (SELECT day, max(x) FROM (SELECT day, store, sum(price) x FROM sales "
             "GROUP BY day, store) GROUP BY day HAVING day = 3) a, (SELECT sum(price) FROM sales, "
             "promos WHERE promo = p) b")
          .shared == 0);
}
