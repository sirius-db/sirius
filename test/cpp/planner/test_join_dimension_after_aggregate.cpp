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

// Which lookup joins transparent/join_dimension_after_aggregate.hpp moves above their aggregate,
// on DuckDB's optimized plans with Sirius's optimizer settings, and that DuckDB's CPU engine
// returns the original rows from the rewritten plan.

// Include first to check that the scan proof declarations supply their own DuckDB types.
#include "planner/proven_unique_scan_columns.hpp"  // IWYU pragma: keep

// Exercise the rewrite and observe its private Parquet queries.
#include "planner/connector_registry.hpp"
#include "transparent/join_dimension_after_aggregate.hpp"

#include <catch.hpp>
#include <duckdb.hpp>  // IWYU pragma: keep
#include <duckdb/main/client_context.hpp>
#include <duckdb/main/config.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/optimizer/optimizer_extension.hpp>
#include <duckdb/planner/logical_operator.hpp>
#include <unistd.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <system_error>

namespace {

/// What the fixture's optimizer extension does to the next plans DuckDB optimizes.
struct rewrite_request : duckdb::OptimizerExtensionInfo {
  bool enabled = false;
  /// The estimate every aggregate of the plan gets before the rewrite, instead of DuckDB's.
  std::optional<duckdb::idx_t> aggregate_estimate;
  std::uint64_t min_carried_bytes = 1;
  std::size_t moved               = 0;
  /// DuckDB's estimate of the rows that reach the plan's first aggregate.
  duckdb::idx_t rows = 0;
  std::string plan;
};

void estimate_aggregates(duckdb::LogicalOperator& op, duckdb::idx_t estimate)
{
  if (op.type == duckdb::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
    op.SetEstimatedCardinality(estimate);
  }
  for (auto& child : op.children) {
    estimate_aggregates(*child, estimate);
  }
}

duckdb::LogicalOperator const* first_aggregate(duckdb::LogicalOperator const& op)
{
  if (op.type == duckdb::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) { return &op; }
  for (auto const& child : op.children) {
    if (auto const* found = first_aggregate(*child)) { return found; }
  }
  return nullptr;
}

void rewrite(duckdb::OptimizerExtensionInput& input,
             duckdb::unique_ptr<duckdb::LogicalOperator>& plan)
{
  auto& request = static_cast<rewrite_request&>(*input.info);
  if (!request.enabled) { return; }
  if (request.aggregate_estimate) { estimate_aggregates(*plan, *request.aggregate_estimate); }
  auto const* aggregate = first_aggregate(*plan);
  request.rows          = aggregate ? aggregate->children[0]->estimated_cardinality : 0;
  request.moved         = sirius::transparent::join_dimensions_after_aggregate(
    input.context, plan, input.optimizer.binder, request.min_carried_bytes);
  request.plan = plan->ToString();
}

/// Parquet files read through views, as Sirius plans TPC-H.
///
/// TPC-H Q9's tables: nations 3 and 4 share one name; supplier 9 has no nation and supplier 10 one
/// that is not in the table. Every supplier supplies every part, and every second part is green.
/// `nation_twice` is nation with key 1 again under its name and key 2 again under OTHER.
///
/// Readings of meters at sites, in batches: the lookup table `sites` has a VARCHAR key, and sites
/// S0 and S1 share one label and zone; meter 38 has no site and meter 39 one that is not in the
/// table.
struct late_join_fixture {
  duckdb::DuckDB db{nullptr};
  duckdb::Connection con{db};
  std::filesystem::path dir;
  duckdb::shared_ptr<rewrite_request> request = duckdb::make_shared_ptr<rewrite_request>();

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

  /// A DuckDB table holding @p select, whose @p key is its PRIMARY KEY: the planner's proof that
  /// a lookup label holds no value twice.
  void keyed_table(std::string const& name, std::string const& columns, std::string const& select)
  {
    run("CREATE TABLE " + name + " (" + columns + ")");
    run("INSERT INTO " + name + " " + select);
  }

  late_join_fixture()
  {
    static std::atomic<unsigned> counter{0};
    dir = std::filesystem::temp_directory_path() /
          ("sirius_late_join_" + std::to_string(getpid()) + "_" + std::to_string(counter++));
    std::filesystem::create_directories(dir);
    // Sirius plans with these optimizers off
    // (sirius_extension.cpp: publish_transparent_optimizer_mask).
    run(
      "SET disabled_optimizers = 'in_clause,compressed_materialization,"
      "partial_aggregate_pushdown,grouping_sets,aggregate_reuse,distinct_aggregate_rewrite,"
      "scalar_fn_pushdown,late_materialization'");
    parquet_table("lineitem",
                  "SELECT (i % 500)::BIGINT AS l_orderkey, (i % 37)::BIGINT AS l_partkey, (i % "
                  "11)::BIGINT AS l_suppkey, ((i % 50) + 1)::DECIMAL(15, 2) AS l_quantity, (i * "
                  "1.5)::DECIMAL(15, 2) AS l_extendedprice, ((i % 10) / 100.0)::DECIMAL(15, 2) AS "
                  "l_discount FROM range(4000) t(i)");
    parquet_table("orders",
                  "SELECT i::BIGINT AS o_orderkey, DATE '1995-01-01' + i::INTEGER AS o_orderdate "
                  "FROM range(500) t(i)");
    parquet_table("supplier",
                  "SELECT i::BIGINT AS s_suppkey, CASE WHEN i = 9 THEN NULL WHEN i = 10 THEN 7 "
                  "ELSE i % 5 END::BIGINT AS s_nationkey FROM range(11) t(i)");
    parquet_table("nation",
                  "SELECT i::BIGINT AS n_nationkey, CASE WHEN i >= 3 THEN 'SHARED' ELSE 'N' || i "
                  "END AS n_name, (i % 2)::BIGINT AS n_regionkey FROM range(5) t(i)");
    parquet_table("nation_twice",
                  "FROM nation UNION ALL SELECT 1, 'N1', 1 UNION ALL SELECT 2, 'OTHER', 0");
    parquet_table("part",
                  "SELECT i::BIGINT AS p_partkey, CASE WHEN i % 2 = 0 THEN 'dark green' ELSE "
                  "'pale red' END AS p_name FROM range(37) t(i)");
    parquet_table("partsupp",
                  "SELECT (i % 37)::BIGINT AS ps_partkey, (i % 11)::BIGINT AS ps_suppkey, ((i * "
                  "13) % 100 + 1)::DECIMAL(15, 2) AS ps_supplycost FROM range(407) t(i)");
    parquet_table("readings",
                  "SELECT (i % 40)::BIGINT AS meter, (i % 21)::BIGINT AS batch, i::BIGINT AS "
                  "reading FROM range(3000) t(i)");
    parquet_table("batches",
                  "SELECT i::BIGINT AS batch_id, (i % 3)::INTEGER AS shift FROM range(21) t(i)");
    parquet_table("meters",
                  "SELECT i::BIGINT AS meter_id, CASE WHEN i = 38 THEN NULL WHEN i = 39 THEN "
                  "'S9' ELSE 'S' || (i % 6) END AS site FROM range(40) t(i)");
    parquet_table("sites",
                  "SELECT 'S' || i AS code, CASE WHEN i <= 1 THEN 'north' ELSE 'L' || i END AS "
                  "label, CASE WHEN i <= 1 THEN 1 ELSE i END::INTEGER AS zone FROM range(6) t(i)");

    duckdb::OptimizerExtension extension;
    extension.optimize_function = rewrite;
    extension.optimizer_info    = request;
    duckdb::OptimizerExtension::Register(duckdb::DBConfig::GetConfig(*db.instance),
                                         std::move(extension));
  }

  ~late_join_fixture()
  {
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
  }

  /// Checks that the rewrite moves @p moved lookup joins in DuckDB's optimized plan for @p sql,
  /// and that DuckDB then returns the rows of the original plan, @p rows of them.
  void expect_moved(std::size_t moved, std::string const& sql, duckdb::idx_t rows)
  {
    INFO(sql);
    auto original = con.Query(sql);
    REQUIRE_FALSE(original->HasError());
    request->moved   = 0;
    request->enabled = true;
    auto rewritten   = con.Query(sql);
    request->enabled = false;
    INFO(request->plan);
    INFO(rewritten->ToString());
    REQUIRE_FALSE(rewritten->HasError());
    CHECK(request->moved == moved);
    CHECK(original->RowCount() == rows);
    CHECK(rewritten->ToString() == original->ToString());
  }
};

/// TPC-H Q9's shape: @p aggregates of lineitem joined to orders, and to supplier joined to
/// nation with @p nation_join, by nation name and order year.
std::string by_nation_and_year(
  std::string const& aggregates  = "sum(amount)",
  std::string const& nation_join = "join nation on s_nationkey = n_nationkey",
  std::string const& lineitem    = "lineitem")
{
  return "select nation, o_year, " + aggregates +
         " from (select n_name as nation, extract(year from o_orderdate) as o_year, "
         "l_extendedprice * (1 - l_discount) as amount, l_quantity, l_suppkey from " +
         lineitem +
         " join orders on o_orderkey = l_orderkey join supplier on s_suppkey = l_suppkey " +
         nation_join + ") group by nation, o_year order by nation, o_year";
}

/// TPC-H Q9 over @p lineitem, @p partsupp and @p nation.
std::string tpch_q9(std::string const& lineitem = "lineitem",
                    std::string const& partsupp = "partsupp",
                    std::string const& nation   = "nation")
{
  return "select nation, o_year, sum(amount) as sum_profit from (select n_name as nation, "
         "extract(year from o_orderdate) as o_year, l_extendedprice * (1 - l_discount) - "
         "ps_supplycost * l_quantity as amount from part, supplier, " +
         lineitem + ", " + partsupp + ", orders, " + nation +
         " where s_suppkey = l_suppkey and ps_suppkey = l_suppkey and ps_partkey "
         "= l_partkey and p_partkey = l_partkey and o_orderkey = l_orderkey and s_nationkey = "
         "n_nationkey and p_name like '%green%') as profits group by nation, o_year order by "
         "nation, o_year desc";
}

// Four names over two order years: suppliers 0 to 8 have nations 0 to 4, which carry the names
// N0, N1, N2 and SHARED (twice).
constexpr duckdb::idx_t names_and_years = 4 * 2;

}  // namespace

TEST_CASE_METHOD(late_join_fixture,
                 "a lookup table that only names GROUP BY keys is joined after the aggregate",
                 "[planner][join_dimension_after_aggregate]")
{
  SECTION("TPC-H Q9's shape") { expect_moved(1, by_nation_and_year(), names_and_years); }
  SECTION("min, max and a narrow sum")
  {
    expect_moved(
      1, by_nation_and_year("min(l_quantity), max(amount), sum(l_quantity)"), names_and_years);
  }
  SECTION("two lookup columns after another key")
  {
    // N0 and N2 are in region 0, N1 in region 1, and SHARED in both.
    expect_moved(
      1,
      "select extract(year from o_orderdate) as o_year, n_name, n_regionkey, sum(l_quantity), "
      "min(l_extendedprice) from lineitem join orders on o_orderkey = l_orderkey join supplier "
      "on s_suppkey = l_suppkey join nation on s_nationkey = n_nationkey group by o_year, "
      "n_name, n_regionkey order by o_year, n_name, n_regionkey",
      2 * 5);
  }
  SECTION("a lookup table with a VARCHAR key, on another branch than the largest table")
  {
    // The six sites have five (label, zone) pairs. A VARCHAR key is as wide as the columns it
    // replaces, so the rows carry nothing less: the size bound is off here.
    request->min_carried_bytes = 0;
    expect_moved(1,
                 "select label, zone, sum(reading), min(reading) from readings join batches on "
                 "batch = batch_id join meters on meter = meter_id join sites on site = code "
                 "group by label, zone order by label, zone",
                 5);
  }
  SECTION("a lookup table with repeated keys")
  {
    // The rows of key 1 count twice under N1, and the rows of key 2 under N2 and OTHER.
    expect_moved(1,
                 by_nation_and_year("sum(amount), min(l_quantity), max(amount)",
                                    "join nation_twice on s_nationkey = n_nationkey"),
                 names_and_years + 2);
  }
  SECTION("an aggregate estimated at the bound")
  {
    request->aggregate_estimate = sirius::transparent::max_late_join_rows;
    expect_moved(1, by_nation_and_year(), names_and_years);
  }
}

TEST_CASE_METHOD(late_join_fixture,
                 "a lookup join below DOUBLE arithmetic, which DuckDB calls fallible, moves when "
                 "each name has one key",
                 "[planner][join_dimension_after_aggregate]")
{
  // Halves and quarters keep every sum exact in any order of addition.
  parquet_table("lineitem_double",
                "SELECT (i % 500)::BIGINT AS l_orderkey, (i % 37)::BIGINT AS l_partkey, (i % "
                "11)::BIGINT AS l_suppkey, ((i % 50) + 1)::DOUBLE AS l_quantity, ((i % 100) * "
                "0.5)::DOUBLE AS l_extendedprice, ((i % 4) * 0.25)::DOUBLE AS l_discount FROM "
                "range(4000) t(i)");
  parquet_table("partsupp_double",
                "SELECT ps_partkey, ps_suppkey, ps_supplycost::DOUBLE AS ps_supplycost FROM "
                "partsupp");
  // A DOUBLE sum split by nation key adds each key's values first. That is the original order
  // only when no two keys share a name: n_name must be proven unique.
  keyed_table("nation_keyed",
              "n_nationkey BIGINT, n_name VARCHAR PRIMARY KEY, n_regionkey BIGINT",
              "SELECT i, 'N' || i, i % 2 FROM range(5) t(i)");
  SECTION("TPC-H Q9, each name a PRIMARY KEY")
  {
    expect_moved(1, tpch_q9("lineitem_double", "partsupp_double", "nation_keyed"), 5 * 2);
  }
  SECTION("TPC-H Q9, Parquet names read distinct")
  {
    parquet_table("nation_distinct",
                  "SELECT i::BIGINT AS n_nationkey, 'N' || i AS n_name, (i % 2)::BIGINT AS "
                  "n_regionkey FROM range(5) t(i)");
    expect_moved(1, tpch_q9("lineitem_double", "partsupp_double", "nation_distinct"), 5 * 2);
  }
  SECTION("TPC-H Q9, a name read twice")
  {
    expect_moved(0, tpch_q9("lineitem_double", "partsupp_double"), names_and_years);
  }
  SECTION("a lookup table with repeated keys")
  {
    expect_moved(0,
                 by_nation_and_year("sum(amount), min(l_quantity), max(amount)",
                                    "join nation_twice on s_nationkey = n_nationkey",
                                    "lineitem_double"),
                 names_and_years + 2);
  }
}

TEST_CASE_METHOD(late_join_fixture,
                 "a floating-point SUM moves only when each group draws from one lookup key",
                 "[planner][join_dimension_after_aggregate]")
{
  // Keys 1 and 3 share a label. Added in row order the values cancel to 0; added by key first
  // they overflow to infinity and minus infinity, whose sum is NaN.
  parquet_table("facts",
                "SELECT CASE WHEN i % 2 = 0 THEN 1 ELSE 3 END::BIGINT AS k, CASE WHEN i % 2 = 0 "
                "THEN 1e308 ELSE -1e308 END::DOUBLE AS v FROM range(4) t(i)");
  parquet_table("labels", "SELECT * FROM (VALUES (1::BIGINT, 'same'), (3, 'same')) t(id, label)");
  expect_moved(
    0, "SELECT label, sum(v) FROM facts JOIN labels ON k = id GROUP BY label HAVING sum(v) = 0", 1);
  // MIN and MAX do not depend on the order, and an integer sum is exact.
  expect_moved(1,
               "SELECT label, min(v), max(v), sum(k) FROM facts JOIN labels ON k = id GROUP BY "
               "label",
               1);
  // Grouped by a PRIMARY KEY label, each group is one key's values.
  keyed_table(
    "labels_keyed", "id BIGINT, label VARCHAR PRIMARY KEY", "VALUES (1, 'one'), (3, 'three')");
  expect_moved(1,
               "SELECT label, sum(v) FROM facts JOIN labels_keyed ON k = id GROUP BY label ORDER "
               "BY label",
               2);
}

TEST_CASE_METHOD(late_join_fixture,
                 "a floating-point SUM moves when reading the lookup table proves its label "
                 "distinct",
                 "[planner][join_dimension_after_aggregate]")
{
  parquet_table("facts",
                "SELECT CASE WHEN i % 2 = 0 THEN 1 ELSE 3 END::BIGINT AS k, CASE WHEN i % 2 = 0 "
                "THEN 1e308 ELSE -1e308 END::DOUBLE AS v FROM range(4) t(i)");
  auto const by_label = [](std::string const& labels) {
    return "SELECT label, sum(v) FROM facts JOIN " + labels +
           " ON k = id GROUP BY label ORDER BY label";
  };
  SECTION("each label once in a Parquet file")
  {
    parquet_table("labels_once",
                  "SELECT * FROM (VALUES (1::BIGINT, 'one'), (3, 'three')) t(id, label)");
    expect_moved(1, by_label("labels_once"), 2);
  }
  SECTION("only the second grouped lookup column is distinct")
  {
    parquet_table("labels",
                  "SELECT * FROM (VALUES (1::BIGINT, 'same', 'A'), (3, 'same', 'B')) "
                  "t(id, region, label)");
    expect_moved(1,
                 "SELECT region, label, sum(v) FROM facts JOIN labels ON k = id "
                 "GROUP BY region, label ORDER BY label",
                 2);
  }
  SECTION("a generated filename shadows the virtual row number")
  {
    run("SET threads = 1");
    parquet_table("labels", "SELECT * FROM (VALUES (1::BIGINT), (3)) t(id)");
    // The filename repeats. A scan without the filename option would see distinct row numbers.
    auto const before = sirius::planner::testing::host_parquet_queries;
    expect_moved(0,
                 "SELECT d.file_row_number, sum(v) FROM facts JOIN read_parquet('" +
                   (dir / "labels.parquet").string() +
                   "', filename='file_row_number') d ON k = d.id "
                   "GROUP BY d.file_row_number HAVING sum(v) = 0",
                 1);
    CHECK(sirius::planner::testing::host_parquet_queries == before);
  }
  SECTION("a resolved filename would expand to a different lookup")
  {
    run("SET threads = 1");
    // dim?1? selects dim[1]. Rebinding dim[1] as a pattern instead selects dim1, where only
    // the second grouped column is distinct.
    run(
      "COPY (SELECT * FROM (VALUES (1::BIGINT, 'R', 'same'), (3, 'R', 'same')) "
      "t(id, region, label)) TO '" +
      (dir / "dim[1].parquet").string() + "' (FORMAT parquet)");
    parquet_table(
      "dim1", "SELECT * FROM (VALUES (1::BIGINT, 'R', 'A'), (3, 'R', 'B')) t(id, region, label)");
    run("CREATE VIEW labels AS FROM read_parquet('" + (dir / "dim?1?.parquet").string() + "')");
    auto const before = sirius::planner::testing::host_parquet_queries;
    expect_moved(0,
                 "SELECT region, label, sum(v) FROM facts JOIN labels ON k = id "
                 "GROUP BY region, label HAVING sum(v) = 0",
                 1);
    CHECK(sirius::planner::testing::host_parquet_queries == before);
  }
  SECTION("one label for two keys")
  {
    parquet_table("labels_shared",
                  "SELECT * FROM (VALUES (1::BIGINT, 'same'), (3, 'same')) t(id, label)");
    expect_moved(0, by_label("labels_shared"), 1);
  }
  SECTION("NULL labels, which group together")
  {
    parquet_table("labels_null",
                  "SELECT * FROM (VALUES (1::BIGINT, NULL::VARCHAR), (3, NULL)) t(id, label)");
    expect_moved(0, by_label("labels_null"), 1);
  }
  SECTION("distinct labels in a table over the read limit")
  {
    // More facts than labels, over every key, so the labels stay the unfiltered build side.
    auto const labels = std::to_string(sirius::transparent::max_read_lookup_rows + 1);
    parquet_table("labels_large",
                  "SELECT i::BIGINT AS id, 'L' || i AS label FROM range(" + labels + ") t(i)");
    parquet_table("facts_large",
                  "SELECT (i % " + labels + ")::BIGINT AS k, (i % 7)::DOUBLE AS v FROM range(2 * " +
                    labels + ") t(i)");
    auto const totals = [](std::string const& sum) {
      return "SELECT count(*), sum(s) FROM (SELECT label, " + sum +
             " AS s FROM facts_large JOIN labels_large ON k = id GROUP BY label)";
    };
    expect_moved(0, totals("sum(v)"), 1);
    // Only the floating-point sum needs the read: an integer sum moves.
    expect_moved(1, totals("sum(k)"), 1);
  }
}

TEST_CASE_METHOD(late_join_fixture,
                 "a multi-file lookup proves labels in the scan's column order and types",
                 "[planner][join_dimension_after_aggregate]")
{
  run("SET threads = 1");
  parquet_table("facts",
                "SELECT CASE WHEN i % 2 = 0 THEN 1 ELSE 3 END::BIGINT AS k, CASE WHEN i % 2 = 0 "
                "THEN 1e308 ELSE -1e308 END::DOUBLE AS v FROM range(4) t(i)");
  auto const by_label = "SELECT label, sum(v) FROM facts JOIN read_parquet('" +
                        (dir / "lookup_*.parquet").string() + "') ON k = id GROUP BY label";
  SECTION("a repeated label changes position")
  {
    parquet_table("lookup_a", "SELECT 1::BIGINT AS id, 'same' AS label, 'A' AS extra");
    parquet_table("lookup_b", "SELECT 3::BIGINT AS id, 'B' AS extra, 'same' AS label");
    expect_moved(0, by_label + " HAVING sum(v) = 0", 1);
  }
  SECTION("distinct labels change position")
  {
    parquet_table("lookup_a", "SELECT 1::BIGINT AS id, 'one' AS label, 'A' AS extra");
    parquet_table("lookup_b", "SELECT 3::BIGINT AS id, 'one' AS extra, 'three' AS label");
    expect_moved(1, by_label + " ORDER BY label", 2);
  }
  SECTION("labels coincide in the first file's type")
  {
    // The scan reads 1.25 as INTEGER 1. The label is narrower than the key.
    request->min_carried_bytes = 0;
    parquet_table("lookup_a", "SELECT 1::BIGINT AS id, 1::INTEGER AS label");
    parquet_table("lookup_b", "SELECT 3::BIGINT AS id, 1.25::DOUBLE AS label");
    expect_moved(0, by_label + " HAVING sum(v) = 0", 1);
  }
}

TEST_CASE_METHOD(late_join_fixture,
                 "a lookup proof must use the scan's INT96 timestamp precision",
                 "[planner][join_dimension_after_aggregate][proof_int96]")
{
  run("SET threads = 1");
  parquet_table("facts",
                "SELECT CASE WHEN i % 2 = 0 THEN 1 ELSE 3 END::INTEGER AS k, CASE WHEN i % 2 = 0 "
                "THEN 1e308 ELSE -1e308 END::DOUBLE AS v FROM range(4) t(i)");
  // Both dates become infinity at nanosecond precision. Reading them as ordinary timestamps
  // would distinguish the labels and split a sum that cancels to zero into overflowing subtotals.
  run("COPY (SELECT 1 AS id, TIMESTAMP '2300-01-01' AS label) TO '" +
      (dir / "lookup_a.parquet").string() + "' (FORMAT parquet, write_timestamp_as_int96 true)");
  run("COPY (SELECT 3 AS id, TIMESTAMP '2400-01-01' AS label) TO '" +
      (dir / "lookup_b.parquet").string() + "' (FORMAT parquet, write_timestamp_as_int96 true)");
  auto const by_label = "SELECT label, sum(v) FROM facts JOIN read_parquet('" +
                        (dir / "lookup_*.parquet").string() + "'";
  auto const before = sirius::planner::testing::host_parquet_queries;
  expect_moved(
    0, by_label + ", int96_as='timestamp_ns') ON k = id GROUP BY label HAVING sum(v) = 0", 1);
  CHECK(sirius::planner::testing::host_parquet_queries == before);
  expect_moved(1, by_label + ") ON k = id GROUP BY label ORDER BY label", 2);
}

TEST_CASE_METHOD(late_join_fixture,
                 "a lookup proof cannot distinguish labels merged by lossy UTF-8 decoding",
                 "[planner][join_dimension_after_aggregate][proof_utf8]")
{
  run("SET threads = 1");
  parquet_table("facts",
                "SELECT CASE WHEN i % 2 = 0 THEN 1 ELSE 3 END::INTEGER AS k, CASE WHEN i % 2 = 0 "
                "THEN 1e308 ELSE -1e308 END::DOUBLE AS v FROM range(4) t(i)");
  parquet_table("labels",
                "SELECT * FROM (VALUES (1, unhex('41ff')), (3, unhex('41fe'))) t(id, label)");
  // Both labels decode to 'A'. Splitting their group by key first would lose its HAVING row.
  auto const before = sirius::planner::testing::host_parquet_queries;
  expect_moved(0,
               "SELECT label, sum(v) FROM facts JOIN read_parquet('" +
                 (dir / "labels.parquet").string() +
                 "', binary_as_string=true, utf8_validation='ignore') ON k = id "
                 "GROUP BY label HAVING sum(v) = 0",
               1);
  CHECK(sirius::planner::testing::host_parquet_queries == before);
  // The default reader keeps the two BLOB values distinct.
  expect_moved(
    1, "SELECT label, sum(v) FROM facts JOIN labels ON k = id GROUP BY label ORDER BY label", 2);
  CHECK(sirius::planner::testing::host_parquet_queries > before);
}

TEST_CASE_METHOD(late_join_fixture,
                 "a lookup proof reads Parquet only when the aggregate can use it",
                 "[planner][join_dimension_after_aggregate]")
{
  parquet_table("facts", "SELECT (i % 2)::BIGINT AS k, i::DOUBLE AS v FROM range(4) t(i)");
  parquet_table("labels", "SELECT * FROM (VALUES (0::BIGINT, 'A'), (1, 'B')) t(id, label)");
  auto const query = [](std::string const& aggregate) {
    return "SELECT label, " + aggregate +
           " FROM facts JOIN labels ON k = id GROUP BY label ORDER BY label";
  };
  auto const before = sirius::planner::testing::host_parquet_queries;
  for (auto const* aggregate : {"avg(v)", "count(*)", "sum(DISTINCT v)", "sum(v), avg(v)"}) {
    expect_moved(0, query(aggregate), 2);
    CHECK(sirius::planner::testing::host_parquet_queries == before);
  }
  expect_moved(1, query("sum(v)"), 2);
  CHECK(sirius::planner::testing::host_parquet_queries > before);
}

TEST_CASE_METHOD(late_join_fixture,
                 "a distinct parent struct does not prove its grouped field distinct",
                 "[planner][join_dimension_after_aggregate][proof_nested]")
{
  run("SET threads = 1");
  parquet_table("facts",
                "SELECT CASE WHEN i % 2 = 0 THEN 1 ELSE 3 END::BIGINT AS k, CASE WHEN i % 2 = 0 "
                "THEN 1e308 ELSE -1e308 END::DOUBLE AS v FROM range(4) t(i)");
  parquet_table("labels",
                "SELECT * FROM (VALUES (1::BIGINT, 'R', {'label':'same', 'n':1}), "
                "(3::BIGINT, 'R', {'label':'same', 'n':2})) t(id, region, detail)");
  expect_moved(0,
               "SELECT region, d.detail.label, sum(v) FROM facts JOIN labels d ON k = d.id "
               "GROUP BY region, d.detail.label HAVING sum(v) = 0",
               1);
}

TEST_CASE_METHOD(late_join_fixture,
                 "a two-argument MIN or MAX keeps its lookup join",
                 "[planner][join_dimension_after_aggregate]")
{
  // min(v, n) and max(v, n) return lists; merged by label they would be compared as whole lists.
  parquet_table("facts", "SELECT * FROM (VALUES (1, 1), (1, 4), (3, 2), (3, 3)) t(k, v)");
  parquet_table("labels", "SELECT * FROM (VALUES (1, 'same'), (3, 'same')) t(id, label)");
  expect_moved(
    0, "SELECT label, min(v, 2), max(v, 2) FROM facts JOIN labels ON k = id GROUP BY label", 1);
}

TEST_CASE_METHOD(late_join_fixture,
                 "a lookup join that filters, feeds an expression or cannot be merged stays below "
                 "the aggregate",
                 "[planner][join_dimension_after_aggregate]")
{
  struct variant {
    char const* why;
    std::string sql;
    duckdb::idx_t rows;
  };
  for (auto const& [why, sql, rows] : {
         variant{"a filter on the lookup table",
                 by_nation_and_year("sum(amount)",
                                    "join nation on s_nationkey = n_nationkey and n_regionkey = 0"),
                 3 * 2},
         variant{"a lookup column inside an aggregate's argument",
                 by_nation_and_year("sum(case when nation = 'N1' then amount else 0 end)"),
                 names_and_years},
         variant{"avg", by_nation_and_year("avg(amount)"), names_and_years},
         variant{
           "count(DISTINCT)", by_nation_and_year("count(distinct l_suppkey)"), names_and_years},
         variant{"sum(DISTINCT)", by_nation_and_year("sum(distinct l_quantity)"), names_and_years},
         variant{"a LEFT join, which keeps the suppliers without a nation",
                 by_nation_and_year("sum(amount)", "left join nation on s_nationkey = n_nationkey"),
                 (4 + 1) * 2},
       }) {
    INFO(why);
    expect_moved(0, sql, rows);
  }
}

TEST_CASE_METHOD(late_join_fixture,
                 "a late lookup preserves the rows on which fallible and volatile expressions run",
                 "[planner][join_dimension_after_aggregate]")
{
  // Key 2 lies inside the lookup range but has no match. Only the join removes its bad values.
  parquet_table("facts",
                "SELECT (i % 4)::BIGINT AS k, CASE WHEN i % 4 = 2 THEN 'bad' ELSE '1' END AS v, "
                "CASE WHEN i % 4 = 2 THEN 'bad' ELSE '2026-01-01' END AS d, CASE WHEN i % 4 = 2 "
                "THEN 1e308 ELSE 1 END::DOUBLE AS x FROM range(3000) t(i)");
  parquet_table("labels",
                "SELECT i::BIGINT AS id, 'label' || i AS label FROM range(4) t(i) WHERE i <> 2");
  expect_moved(0,
               "SELECT label, sum(CAST(v AS INTEGER)) FROM facts JOIN labels ON k = id GROUP BY "
               "label ORDER BY label",
               3);
  // DOUBLE arithmetic overflows to infinity on key 2 without throwing. A DOUBLE sum moves only
  // where each label is one key.
  keyed_table("labels_keyed",
              "id BIGINT, label VARCHAR PRIMARY KEY",
              "SELECT i, 'label' || i FROM range(4) t(i) WHERE i <> 2");
  expect_moved(1,
               "SELECT label, sum(x * 10) FROM facts JOIN labels_keyed ON k = id GROUP BY label "
               "ORDER BY label",
               3);
  // A cast of that infinity to INTEGER throws.
  expect_moved(0,
               "SELECT label, sum(CAST(x * 10 AS INTEGER)) FROM facts JOIN labels_keyed ON k = id "
               "GROUP BY label ORDER BY label",
               3);
  // A cast feeding year() can throw even though extracting the year of a DATE column is safe.
  expect_moved(0,
               "SELECT label, year(CAST(d AS DATE)) AS y, sum(k) FROM facts JOIN labels ON k = id "
               "GROUP BY label, y ORDER BY label",
               3);
  // Keep the result reproducible while checking that a volatile input prevents the move.
  expect_moved(0,
               "SELECT label, min(random() * 0) FROM facts JOIN labels ON k = id GROUP BY label "
               "ORDER BY label",
               3);
}

TEST_CASE_METHOD(late_join_fixture,
                 "a SUM that can overflow on a key the lookup join drops keeps its lookup join",
                 "[planner][join_dimension_after_aggregate]")
{
  // Key 2 has no label: the join drops its 750 values of 9e37, whose sum overflows 128 bits.
  parquet_table(
    "facts",
    "SELECT (i % 4)::BIGINT AS k, CASE WHEN i % 4 = 2 THEN 9e37 ELSE 1 END::DECIMAL(38, "
    "0) AS x, (i % 10)::DECIMAL(18, 2) AS y, (i % 10)::DECIMAL(19, 4) AS z, (i % "
    "10)::DECIMAL(20, 4) AS w FROM range(3000) t(i)");
  parquet_table("labels",
                "SELECT i::BIGINT AS id, 'label' || i AS label FROM range(4) t(i) WHERE i <> 2");
  expect_moved(
    0, "SELECT label, sum(x) FROM facts JOIN labels ON k = id GROUP BY label ORDER BY label", 3);
  expect_moved(0,
               "SELECT label, sum(x::HUGEINT) FROM facts JOIN labels ON k = id GROUP BY label "
               "ORDER BY label",
               3);
  // A DECIMAL(18) or integer input sums to 128 bits, which no subtotal can overflow.
  expect_moved(1,
               "SELECT label, sum(y), sum(k) FROM facts JOIN labels ON k = id GROUP BY label "
               "ORDER BY label",
               3);
  // A DECIMAL(19) input is below 10^19, so even 2^63 rows of it sum below 10^38. A DECIMAL(20)
  // input could overflow on enough rows.
  expect_moved(1,
               "SELECT label, sum(z) FROM facts JOIN labels ON k = id "
               "GROUP BY label ORDER BY label",
               3);
  expect_moved(0,
               "SELECT label, sum(w) FROM facts JOIN labels ON k = id "
               "GROUP BY label ORDER BY label",
               3);
  // TPC-H Q9 over DECIMAL(15, 2) columns sums a DECIMAL(19, 4).
  expect_moved(1, tpch_q9(), names_and_years);
}

TEST_CASE_METHOD(late_join_fixture,
                 "an aggregate estimated above the bound keeps its lookup join",
                 "[planner][join_dimension_after_aggregate]")
{
  request->aggregate_estimate = sirius::transparent::max_late_join_rows + 1;
  expect_moved(0, by_nation_and_year(), names_and_years);
}

TEST_CASE_METHOD(late_join_fixture,
                 "a lookup join moves only when the rows above it carry enough of its columns",
                 "[planner][join_dimension_after_aggregate]")
{
  // The join emits n_name, 16 bytes as a variable-size column, and not the 8-byte s_nationkey
  // that replaces it. DuckDB estimates 2,500 rows into this aggregate, which makes 20,000 bytes.
  constexpr std::uint64_t width = 16 - 8;
  expect_moved(1, by_nation_and_year(), names_and_years);
  auto const carried = request->rows * width;
  CAPTURE(request->rows);
  REQUIRE(carried > 0);

  request->min_carried_bytes = carried;
  expect_moved(1, by_nation_and_year(), names_and_years);
  request->min_carried_bytes = carried + 1;
  expect_moved(0, by_nation_and_year(), names_and_years);
}

TEST_CASE_METHOD(late_join_fixture,
                 "a lookup join whose key is as wide as its columns is not moved",
                 "[planner][join_dimension_after_aggregate]")
{
  // Every meter is read in every batch, so each of the three shifts has the five (label, zone)
  // pairs of the six sites. Neither the batches join (shift for batch) nor the sites join (label
  // and zone for two copies of the VARCHAR site) leaves the rows narrower.
  expect_moved(0,
               "select shift, label, zone, sum(reading), min(reading) from readings join "
               "batches on batch = batch_id join meters on meter = meter_id join sites on site "
               "= code group by shift, label, zone order by shift, label, zone",
               3 * 5);
}
