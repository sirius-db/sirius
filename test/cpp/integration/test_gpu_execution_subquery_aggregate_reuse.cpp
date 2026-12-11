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

// Answers of the subquery aggregate reuse rewrite (`reuse_subquery_aggregates`) on the GPU, with
// the rewrite on and off, against DuckDB on the CPU. Plan-level cases, including shapes the GPU
// does not run, are in test/cpp/planner/test_subquery_aggregate_reuse.cpp.

#include <catch.hpp>
#include <duckdb.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/scoped_sirius_setting.hpp>
#include <utils/tpch_queries.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>

namespace {

/// Whether a query's rewrite must fire, must not fire (it would change the answer, or the rule does
/// not cover it), or may do either (the answer is the same both ways).
enum class reuse { FIRES, DECLINES, EITHER };

/// How a query's group keys compare with DuckDB's. `FLOATING` is for a floating-point key:
/// `-0.0` and `0.0` are one group, and either may be the key an engine returns.
enum class group_keys { EXACT, FLOATING };

/// TPC-H Q18 without its ORDER BY and LIMIT (ties would make the kept rows engine-dependent), with
/// its tables, aggregates and predicates as parameters. An empty `groups` gives an ungrouped outer
/// aggregate.
struct q18_query {
  std::string outer_aggregates  = "sum(l_quantity)";
  std::string orders            = "syn.orders";
  std::string outer_lineitem    = "syn.lineitem";
  std::string subquery_lineitem = "syn.lineitem";
  std::string subquery_where    = "";
  std::string subquery_groups   = "l_orderkey";
  std::string having            = "having sum(l_quantity) > 120";
  std::string membership        = "o_orderkey in";
  std::string outer_where       = "";
  std::string groups            = "c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice";

  [[nodiscard]] std::string sql() const
  {
    return "select " + (groups.empty() ? "" : groups + ", ") + outer_aggregates +
           " from syn.customer, " + orders + ", " + outer_lineitem + " where " + membership +
           " (select l_orderkey from " + subquery_lineitem + " " + subquery_where + " group by " +
           subquery_groups + " " + having +
           ") and c_custkey = o_custkey and o_orderkey = l_orderkey" + outer_where +
           (groups.empty() ? "" : " group by " + groups);
  }
};

// TPC-H's customer, orders and lineitem as Parquet views, as TPC-H runs read them, and a small
// schema `syn` of the same tables with NULL keys on both sides of the join, orders that share a
// key, and an order whose quantities are all NULL. `syn` also reads the same lineitem rows
// hive-partitioned, through views that filter or rename them, and with other reader options, plus
// tables with keys and sums of other types.
class SubqueryAggregateReuseFixture : public sirius::test::GpuExecutionFixture {
 public:
  SubqueryAggregateReuseFixture()
  {
    enable_guard.emplace(*con, "enable_subquery_aggregate_reuse", true);
    auto const tpch = std::filesystem::path(__FILE__).parent_path() / "data/parquet";
    for (char const* table : {"customer", "orders", "lineitem"}) {
      run_ok("CREATE VIEW " + std::string(table) + " AS SELECT * FROM read_parquet(" +
             sirius::test::sql_literal((tpch / (std::string(table) + ".parquet")).string()) + ");");
    }

    run_ok("CREATE SCHEMA syn;");
    auto const lineitem = std::string(
      "SELECT CASE WHEN i % 31 = 0 THEN NULL ELSE (i % 400)::BIGINT END AS l_orderkey, "
      "(i % 7)::INTEGER AS l_linenumber, CASE WHEN i % 400 = 9 THEN NULL ELSE "
      "((i * 7) % 50 + 1)::DECIMAL(15, 2) END AS l_quantity, ((i * 13) % 9000 / "
      "100)::DECIMAL(15, 2) AS l_extendedprice, DATE '1994-01-01' + (i % 700)::INTEGER "
      "AS l_shipdate, (i % 3)::INTEGER AS l_part FROM range(4000) t(i)");
    parquet_view("lineitem", lineitem);
    parquet_view("lineitem2", lineitem);
    auto const file = data.file_literal("lineitem.parquet");
    run_ok("CREATE VIEW syn.lineitem_filtered AS SELECT * FROM read_parquet(" + file +
           ") WHERE l_linenumber <> 3;");
    run_ok("CREATE VIEW syn.lineitem_binary_as_string AS SELECT * FROM read_parquet(" + file +
           ", binary_as_string = true);");
    auto const hive = data.path() / "lineitem_hive";
    run_ok("COPY (" + lineitem + ") TO " + sirius::test::sql_literal(hive.string()) +
           " (FORMAT parquet, PARTITION_BY (l_part));");
    auto const hive_files = sirius::test::sql_literal((hive / "**" / "*.parquet").string());
    run_ok("CREATE VIEW syn.lineitem_hive AS SELECT * FROM read_parquet(" + hive_files +
           ", hive_partitioning = true);");
    run_ok("CREATE VIEW syn.lineitem_filename AS SELECT * FROM read_parquet(" + hive_files +
           ", hive_partitioning = true, filename = true);");
    // Keys 0..449: 400..449 have no lineitem; every 50th key appears twice; some keys are NULL.
    auto const orders = std::string(
      "SELECT CASE WHEN i % 37 = 0 THEN NULL ELSE i % 450 END::BIGINT AS o_orderkey, (i % "
      "60)::BIGINT AS o_custkey, DATE '1995-01-01' + (i % 300)::INTEGER AS o_orderdate, ((i * 37) "
      "% 20000 / 4)::DECIMAL(15, 2) AS o_totalprice FROM range(450) t(i) UNION ALL SELECT "
      "i::BIGINT, 1, DATE '1996-01-01', 1.00 FROM range(0, 450, 50) t(i)");
    parquet_view("orders", orders);
    // So few orders that DuckDB builds the semi join on them, each of their keys three times. The
    // keys span lineitem's, so the join implies no filter on the outer lineitem alone.
    parquet_view(
      "orders_repeated",
      "SELECT ((i % 12) * 399 // 11)::BIGINT AS o_orderkey, (i % 60)::BIGINT AS o_custkey, DATE "
      "'1995-01-01' + (i % 300)::INTEGER AS o_orderdate, ((i * 37) % 20000 / "
      "4)::DECIMAL(15, 2) AS o_totalprice FROM range(36) t(i)");
    // Orders keyed by order and line number, and the parts of `l_part`.
    parquet_view("orders_lines",
                 "SELECT (i % 400)::BIGINT AS o_orderkey, (i % 7)::INTEGER AS o_linenumber, (i % "
                 "60)::BIGINT AS o_custkey FROM range(1200) t(i)");
    parquet_view("part",
                 "SELECT i::INTEGER AS p_partkey, (i * 10)::INTEGER AS p_size FROM range(3) t(i)");
    parquet_view("customer",
                 "SELECT i::BIGINT AS c_custkey, 'Customer#' || i AS c_name FROM range(60) t(i)");
    // Native tables have statistics, which make DuckDB pick `sum_no_overflow` for a SUM whose
    // input's bounds rule out an overflow.
    for (auto const& [name, select] :
         {std::pair{"orders", orders}, std::pair{"lineitem", lineitem}}) {
      run_ok("CREATE TABLE syn." + std::string(name) + "_native AS " + select + ";");
    }
    run_ok("CHECKPOINT;");
    // DECIMALs stored in 32 and 64 bits, the latter near the 64-bit limit.
    parquet_view(
      "lineitem_decimal",
      "SELECT (i % 400)::BIGINT AS l_orderkey, ((i * 7) % 99999 / 100)::DECIMAL(9, 2) AS "
      "d9, (900000000000000000 - i * 1000003)::DECIMAL(18, 0) AS d18, "
      "(-900000000000000000 + i * 7)::DECIMAL(18, 0) AS d18_negative FROM range(4000) "
      "t(i)");
    // VARCHAR keys with NULLs, and DOUBLE keys with -0.0, 0.0 and NaN.
    parquet_view("lineitem_varchar",
                 "SELECT CASE WHEN i % 31 = 0 THEN NULL ELSE 'k' || (i % 400) END AS l_orderkey, "
                 "((i * 7) % 50 + 1)::DECIMAL(15, 2) AS l_quantity FROM range(4000) t(i)");
    parquet_view(
      "orders_varchar",
      "SELECT 'k' || i AS o_orderkey, (i % 60)::BIGINT AS o_custkey FROM range(450) t(i)");
    parquet_view("lineitem_double",
                 "SELECT CASE i % 5 WHEN 0 THEN -0.0::DOUBLE WHEN 1 THEN 0.0::DOUBLE WHEN 2 THEN "
                 "'nan'::DOUBLE ELSE (i % 40)::DOUBLE END AS l_orderkey, ((i * 7) % 50 + "
                 "1)::DECIMAL(15, 2) AS l_quantity FROM range(400) t(i)");
    parquet_view("orders_double",
                 "SELECT CASE i WHEN 0 THEN 0.0::DOUBLE WHEN 1 THEN -0.0::DOUBLE WHEN 2 THEN "
                 "'nan'::DOUBLE ELSE i::DOUBLE END AS o_orderkey, (i % 60)::BIGINT AS o_custkey "
                 "FROM range(45) t(i)");
  }

  std::uint64_t rewrites()
  {
    return sirius::test::get_transparent_execution_stats(*con).subquery_aggregate_reuses;
  }

  std::uint64_t pushdowns()
  {
    return sirius::test::get_transparent_execution_stats(*con).partial_aggregate_pushdowns;
  }

  /// DuckDB's physical plan for @p query, as EXPLAIN prints it.
  std::string cpu_plan(std::string const& query)
  {
    sirius::test::scoped_sirius_setting cpu{*con, "gpu_execution", false};
    auto plan = con->Query("EXPLAIN " + query);
    REQUIRE_FALSE(plan->HasError());
    return plan->ToString();
  }

  /// The GPU plans with and without the rewrite against the CPU. The rewrite must fire exactly
  /// @p times times, or not, as @p expected says when enabled, and never when disabled.
  void compare_reused_and_not(std::string const& query,
                              reuse expected,
                              std::uint64_t times = 1,
                              group_keys keys     = group_keys::EXACT)
  {
    INFO(query);
    auto const compare = [&] {
      if (keys == group_keys::FLOATING) {
        compare_gpu_vs_cpu_canonical(query);
      } else {
        compare_gpu_vs_cpu(query);
      }
    };
    auto const before = rewrites();
    compare();
    auto const after = rewrites();
    if (expected == reuse::FIRES) { CHECK(after - before == times); }
    if (expected == reuse::DECLINES) { CHECK(after == before); }
    sirius::test::scoped_sirius_setting off{*con, "enable_subquery_aggregate_reuse", false};
    compare();
    CHECK(rewrites() == after);
  }

  std::optional<sirius::test::scoped_sirius_setting> enable_guard;

 protected:
  void parquet_view(std::string const& name, std::string const& select)
  {
    auto const file = data.file_literal(name + ".parquet");
    run_ok("COPY (" + select + ") TO " + file + " (FORMAT parquet);");
    run_ok("CREATE VIEW syn." + name + " AS SELECT * FROM read_parquet(" + file + ");");
  }

 private:
  sirius::test::scratch_dir data{"subquery_aggregate_reuse"};
};

/// Q18 grouped by order over the `syn` tables @p orders and @p lineitem, summing @p column.
std::string per_order(std::string const& orders,
                      std::string const& lineitem,
                      std::string const& column,
                      std::string const& having)
{
  return "select o_custkey, sum(" + column + ") from " + orders + ", " + lineitem +
         " where o_orderkey in (select l_orderkey from " + lineitem +
         " group by l_orderkey having sum(" + column + ") " + having +
         ") and o_orderkey = l_orderkey group by o_custkey";
}

}  // namespace

TEST_CASE_METHOD(SubqueryAggregateReuseFixture,
                 "gpu_execution TPC-H Q18 reuses its IN-subquery sums",
                 "[integration][gpu_execution][subquery_aggregate_reuse]")
{
  compare_reused_and_not(sirius::test::kTpchQ18, reuse::FIRES);
  // A lower threshold keeps more orders.
  auto lower = std::string(sirius::test::kTpchQ18);
  lower.replace(lower.find("> 300"), 5, "> 250");
  compare_reused_and_not(lower, reuse::FIRES);
}

TEST_CASE_METHOD(SubqueryAggregateReuseFixture,
                 "gpu_execution subquery aggregate reuse excludes NULL keys matched by a semi join",
                 "[integration][gpu_execution][subquery_aggregate_reuse]")
{
  parquet_view("nullable_orders", "SELECT * FROM (VALUES (1::BIGINT), (NULL)) AS t(o_orderkey)");
  parquet_view("nullable_lineitem",
               "SELECT * FROM (VALUES (1::BIGINT, 10), (NULL, 90)) AS t(l_orderkey, l_quantity)");
  auto const prefix = std::string(
    "select o_orderkey, sum(l_quantity) from "
    "(select o_orderkey from syn.nullable_orders semi join "
    "(select l_orderkey from syn.nullable_lineitem group by l_orderkey having sum(l_quantity) > 0) "
    "qualifying on o_orderkey is not distinct from qualifying.l_orderkey) o "
    "join syn.nullable_lineitem l on o_orderkey");
  // The NULL group passes HAVING and the semi join matches it. The outer join excludes it.
  compare_reused_and_not(prefix + " = l.l_orderkey group by o_orderkey", reuse::FIRES);
  // A null-safe outer join also returns the NULL group and must stay in place.
  compare_reused_and_not(prefix + " is not distinct from l.l_orderkey group by o_orderkey",
                         reuse::DECLINES);
}

TEST_CASE_METHOD(SubqueryAggregateReuseFixture,
                 "gpu_execution Q18 shapes the subquery aggregate reuse rewrites",
                 "[integration][gpu_execution][subquery_aggregate_reuse]")
{
  compare_reused_and_not(q18_query{}.sql(), reuse::FIRES);
  compare_reused_and_not(q18_query{.outer_aggregates = "sum(l_quantity), sum(l_extendedprice)",
                                   .having           = "having sum(l_quantity) > 120 and "
                                                       "sum(l_extendedprice) > 100"}
                           .sql(),
                         reuse::FIRES);
  compare_reused_and_not(
    q18_query{.outer_aggregates = "sum(l_quantity), sum(l_quantity) * 2"}.sql(), reuse::FIRES);
  // So few orders that DuckDB builds the semi join on them (RIGHT_SEMI).
  compare_reused_and_not(
    q18_query{.outer_where =
                " and o_totalprice > 4900 and o_custkey < 3 and o_orderdate > DATE '1995-06-01'"}
      .sql(),
    reuse::FIRES);
  // HAVING that keeps nothing, that keeps the order whose sum is NULL, and that reads another
  // aggregate.
  compare_reused_and_not(q18_query{.having = "having sum(l_quantity) > 1000000"}.sql(),
                         reuse::FIRES);
  compare_reused_and_not(
    q18_query{.having = "having sum(l_quantity) is null or count(*) > 5"}.sql(), reuse::FIRES);
  compare_reused_and_not(
    q18_query{.having = "having sum(l_quantity) > 100 and max(l_quantity) < 50"}.sql(),
    reuse::FIRES);
  // Ungrouped, with and without rows, and grouped by an expression over the orders key.
  compare_reused_and_not(q18_query{.groups = ""}.sql(), reuse::FIRES);
  compare_reused_and_not(q18_query{.having = "having sum(l_quantity) > 1e9", .groups = ""}.sql(),
                         reuse::FIRES);
  compare_reused_and_not(
    "select o_orderkey % 7 as g, sum(l_quantity) from syn.orders, "
    "syn.lineitem where o_orderkey in (select l_orderkey from syn.lineitem "
    "group by l_orderkey having sum(l_quantity) > 120) and o_orderkey = "
    "l_orderkey group by o_orderkey % 7",
    reuse::FIRES);
  // The same filter on both scans, on another column or on the key.
  compare_reused_and_not(q18_query{.subquery_where = "where l_shipdate > DATE '1994-06-01'",
                                   .outer_where    = " and l_shipdate > DATE '1994-06-01'"}
                           .sql(),
                         reuse::FIRES);
  compare_reused_and_not(
    q18_query{.subquery_where = "where l_orderkey < 300", .outer_where = " and l_orderkey < 300"}
      .sql(),
    reuse::FIRES);
  compare_reused_and_not(
    q18_query{.outer_lineitem = "syn.lineitem_hive", .subquery_lineitem = "syn.lineitem_hive"}
      .sql(),
    reuse::FIRES);
}

TEST_CASE_METHOD(
  SubqueryAggregateReuseFixture,
  "gpu_execution subquery aggregate reuse over DECIMAL sums and VARCHAR and DOUBLE keys",
  "[integration][gpu_execution][subquery_aggregate_reuse]")
{
  for (char const* column : {"d9", "d18", "d18_negative"}) {
    compare_reused_and_not(per_order("syn.orders", "syn.lineitem_decimal", column, "<> 0"),
                           reuse::FIRES);
  }
  compare_reused_and_not(
    per_order("syn.orders_varchar", "syn.lineitem_varchar", "l_quantity", "> 100"), reuse::FIRES);
  compare_reused_and_not(per_order("syn.orders_double", "syn.lineitem_double", "l_quantity", "> 0"),
                         reuse::FIRES);
}

TEST_CASE_METHOD(SubqueryAggregateReuseFixture,
                 "gpu_execution subquery aggregate reuse in larger plans",
                 "[integration][gpu_execution][subquery_aggregate_reuse]")
{
  auto const base = q18_query{}.sql();
  compare_reused_and_not(
    base + " union all " + q18_query{.having = "having sum(l_quantity) > 150"}.sql(),
    reuse::FIRES,
    2);
  compare_reused_and_not(
    "with q as materialized (" + base +
      ") select a.o_orderkey, a.\"sum(l_quantity)\" + b.\"sum(l_quantity)\" from q a join q b "
      "using (o_orderkey)",
    reuse::FIRES);
  compare_reused_and_not("select sum(s), max(s), count(*) from (" +
                           q18_query{.outer_aggregates = "sum(l_quantity) as s"}.sql() + ")",
                         reuse::FIRES);
  // Another join and a residual predicate between the two joins.
  compare_reused_and_not(
    "select c.c_name, c2.c_name, sum(l_quantity) from syn.customer c, syn.customer c2, "
    "syn.orders, syn.lineitem where o_orderkey in (select l_orderkey from syn.lineitem group by "
    "l_orderkey having sum(l_quantity) > 120) and c.c_custkey = o_custkey and c2.c_custkey = "
    "(o_custkey + 1) % 60 and o_orderkey = l_orderkey and o_totalprice > c2.c_custkey "
    "group by c.c_name, c2.c_name",
    reuse::FIRES);
  // The subquery read from a CTE, and a second IN subquery over another file.
  compare_reused_and_not(
    "with s as materialized (select l_orderkey from syn.lineitem group by l_orderkey having "
    "sum(l_quantity) > 120) select o_orderkey, sum(l_quantity) from syn.orders, syn.lineitem "
    "where o_orderkey in (select l_orderkey from s) and o_orderkey = l_orderkey group by "
    "o_orderkey",
    reuse::EITHER);
  compare_reused_and_not(
    q18_query{.outer_where = " and o_orderkey in (select l_orderkey from syn.lineitem2 group by "
                             "l_orderkey having sum(l_quantity) > 50)"}
      .sql(),
    reuse::EITHER);
}

TEST_CASE_METHOD(SubqueryAggregateReuseFixture,
                 "gpu_execution Q18 shapes the subquery aggregate reuse leaves alone",
                 "[integration][gpu_execution][subquery_aggregate_reuse]")
{
  // No SUM to reuse: every order with a lineitem.
  compare_reused_and_not(q18_query{.having = ""}.sql(), reuse::DECLINES);
  compare_reused_and_not(q18_query{.subquery_groups = "l_orderkey, l_linenumber"}.sql(),
                         reuse::DECLINES);
  compare_reused_and_not(q18_query{.membership = "o_custkey in"}.sql(), reuse::DECLINES);
  // Aggregates the rule does not reuse: a filtered one, a floating-point sum, and a sum of a column
  // the subquery's input does not read.
  for (char const* aggregates : {"sum(l_quantity) filter (where o_totalprice > 100)",
                                 "sum(l_quantity::DOUBLE)",
                                 "sum(l_quantity), sum(l_extendedprice)"}) {
    compare_reused_and_not(q18_query{.outer_aggregates = aggregates}.sql(), reuse::DECLINES);
  }
  compare_reused_and_not(
    q18_query{.groups = "c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, l_linenumber"}
      .sql(),
    reuse::DECLINES);
  // A predicate on the outer lineitem the subquery does not have.
  compare_reused_and_not(q18_query{.outer_where = " and l_shipdate > DATE '1995-01-01'"}.sql(),
                         reuse::DECLINES);
  compare_reused_and_not(q18_query{.subquery_where = "where l_shipdate > DATE '1994-06-01'",
                                   .outer_where    = " and l_shipdate > DATE '1994-07-01'"}
                           .sql(),
                         reuse::DECLINES);
  compare_reused_and_not(q18_query{.outer_where = " and l_quantity > o_totalprice / 1000"}.sql(),
                         reuse::DECLINES);
}

TEST_CASE_METHOD(SubqueryAggregateReuseFixture,
                 "gpu_execution subquery aggregate reuse leaves alone scans of different rows",
                 "[integration][gpu_execution][subquery_aggregate_reuse]")
{
  compare_reused_and_not(q18_query{.subquery_lineitem = "syn.lineitem2"}.sql(), reuse::DECLINES);
  compare_reused_and_not(q18_query{.outer_lineitem = "syn.lineitem_filtered"}.sql(),
                         reuse::DECLINES);
  compare_reused_and_not(q18_query{.subquery_lineitem = "syn.lineitem_filtered"}.sql(),
                         reuse::DECLINES);
  // Partition and file name filters select files, not rows.
  auto const hive =
    q18_query{.outer_lineitem = "syn.lineitem_hive", .subquery_lineitem = "syn.lineitem_hive"};
  auto outer_only        = hive;
  outer_only.outer_where = " and l_part = 1";
  compare_reused_and_not(outer_only.sql(), reuse::DECLINES);
  auto subquery_only           = hive;
  subquery_only.subquery_where = "where l_part = 1";
  compare_reused_and_not(subquery_only.sql(), reuse::DECLINES);
  auto differ           = subquery_only;
  differ.subquery_where = "where l_part = 2";
  differ.outer_where    = " and l_part = 1";
  compare_reused_and_not(differ.sql(), reuse::DECLINES);
  compare_reused_and_not(q18_query{.outer_lineitem    = "syn.lineitem_filename",
                                   .subquery_lineitem = "syn.lineitem_filename",
                                   .outer_where       = " and filename like '%l_part=1%'"}
                           .sql(),
                         reuse::DECLINES);
  // Same rows either way, whether or not the rule proves it.
  compare_reused_and_not(q18_query{.outer_lineitem = "syn.lineitem_binary_as_string"}.sql(),
                         reuse::EITHER);
  compare_reused_and_not(q18_query{.subquery_where = "where l_orderkey < 300"}.sql(),
                         reuse::EITHER);
  compare_reused_and_not(q18_query{.outer_where = " and l_orderkey < 300"}.sql(), reuse::EITHER);
  compare_reused_and_not(q18_query{.outer_where = " and o_orderkey < 200"}.sql(), reuse::EITHER);
  compare_reused_and_not(q18_query{.subquery_where = "where l_quantity is not null"}.sql(),
                         reuse::EITHER);
}

TEST_CASE_METHOD(SubqueryAggregateReuseFixture,
                 "gpu_execution subquery aggregate reuse combines COUNT, MIN and MAX",
                 "[integration][gpu_execution][subquery_aggregate_reuse]")
{
  compare_reused_and_not(
    q18_query{.outer_aggregates = "count(l_quantity), count(*), min(l_quantity), max(l_quantity)"}
      .sql(),
    reuse::FIRES);
  // INTEGER sums, whose partials are 128-bit.
  compare_reused_and_not(
    q18_query{.outer_aggregates = "sum(l_linenumber)",
              .having           = "having sum(l_quantity) > 120 and sum(l_linenumber) > 0"}
      .sql(),
    reuse::FIRES);
  // Without groups, with and without rows: COUNT is 0 where SUM is NULL.
  for (char const* having : {"having sum(l_quantity) > 120", "having sum(l_quantity) > 1e9"}) {
    compare_reused_and_not(
      q18_query{.outer_aggregates = "count(*), sum(l_quantity)", .having = having, .groups = ""}
        .sql(),
      reuse::FIRES);
  }
}

TEST_CASE_METHOD(SubqueryAggregateReuseFixture,
                 "gpu_execution subquery aggregate reuse sees AVG lowered by DuckDB",
                 "[integration][gpu_execution][subquery_aggregate_reuse]")
{
  compare_reused_and_not(q18_query{.outer_aggregates = "avg(l_quantity)"}.sql(), reuse::DECLINES);
  // DuckDB lowers an ungrouped AVG or a grouped AVG with a matching SUM before Sirius sees it.
  compare_reused_and_not(q18_query{.outer_aggregates = "sum(l_quantity), avg(l_quantity)"}.sql(),
                         reuse::FIRES);
  compare_reused_and_not(q18_query{.outer_aggregates = "avg(l_quantity)", .groups = ""}.sql(),
                         reuse::FIRES);
}

TEST_CASE_METHOD(SubqueryAggregateReuseFixture,
                 "gpu_execution subquery aggregate reuse appends the partials the subquery lacks",
                 "[integration][gpu_execution][subquery_aggregate_reuse]")
{
  compare_reused_and_not(
    q18_query{.outer_aggregates = "sum(l_extendedprice)",
              .having           = "having sum(l_quantity) > 120 and max(l_extendedprice) > 10"}
      .sql(),
    reuse::FIRES);
  compare_reused_and_not(
    q18_query{.having = "having sum(l_quantity) filter (where l_linenumber = 1) > 10"}.sql(),
    reuse::FIRES);
}

TEST_CASE_METHOD(SubqueryAggregateReuseFixture,
                 "gpu_execution subquery aggregate reuse declines appending casts before HAVING",
                 "[integration][gpu_execution][subquery_aggregate_reuse]")
{
  parquet_view("lineitem_timestamps",
               "SELECT * FROM (VALUES (1::BIGINT, TIMESTAMP '2020-01-01', 10::INTEGER), "
               "(1, TIMESTAMP '2020-01-02', 10), (2, TIMESTAMP '2300-01-01', 0)) t(k, ts, qty)");
  parquet_view("orders_timestamps", "SELECT * FROM (VALUES (1::BIGINT), (2)) t(k)");

  // The subquery reads ts for MAX. The year-2300 row is discarded by HAVING, but converting it
  // to nanoseconds would fail if Sirius appends a MIN that evaluates the cast before HAVING.
  sirius::test::scoped_sirius_setting fallback{*con, "enable_duckdb_fallback", false};
  for (std::string const argument : {"try_cast(l.ts AS TIMESTAMP_NS)",
                                     "coalesce(try_cast(l.ts AS TIMESTAMP_NS), "
                                     "TIMESTAMP_NS '2019-01-01')"}) {
    compare_reused_and_not(
      "SELECT min(" + argument +
        ") "
        "FROM syn.orders_timestamps o JOIN syn.lineitem_timestamps l USING (k) "
        "WHERE o.k IN (SELECT k FROM syn.lineitem_timestamps GROUP BY k "
        "HAVING sum(qty) > 5 AND max(ts) > TIMESTAMP '2000-01-01')",
      reuse::DECLINES);
  }
}

TEST_CASE_METHOD(SubqueryAggregateReuseFixture,
                 "gpu_execution subquery aggregate reuse preserves errors in removed projections",
                 "[integration][gpu_execution][subquery_aggregate_reuse]")
{
  parquet_view("lineitem_overflow",
               "SELECT * FROM (VALUES (1::BIGINT, true, 7::INTEGER), "
               "(1, false, '-2147483648'::INTEGER), (2, false, 3)) t(k, take_v, v)");
  parquet_view("orders_overflow", "SELECT * FROM (VALUES (1::BIGINT), (2)) t(k)");

  // The outer projection evaluates ABS before CASE, while the subquery's CASE skips it.
  auto const* query = R"SQL(
    SELECT sum(CASE WHEN take_v THEN magnitude ELSE 0 END)
    FROM syn.orders_overflow o
    JOIN (SELECT k, take_v, abs(v) AS magnitude FROM syn.lineitem_overflow) p USING (k)
    WHERE o.k IN (
      SELECT k FROM syn.lineitem_overflow GROUP BY k
      HAVING sum(CASE WHEN take_v THEN abs(v) ELSE 0 END) > 5
    )
  )SQL";
  sirius::test::scoped_sirius_setting gpu{*con, "gpu_execution", true};
  sirius::test::scoped_sirius_setting fallback{*con, "enable_duckdb_fallback", false};
  auto const before = rewrites();
  auto const error  = query_error(query);
  CHECK(error.find("abs") != std::string::npos);
  CHECK(
    (error.find("Overflow") != std::string::npos || error.find("overflow") != std::string::npos));
  CHECK(rewrites() == before);
}

TEST_CASE_METHOD(SubqueryAggregateReuseFixture,
                 "gpu_execution subquery aggregate reuse groups on the join key",
                 "[integration][gpu_execution][subquery_aggregate_reuse]")
{
  auto const by = [](std::string const& orders, std::string const& lineitem, char const* group) {
    return "select " + std::string(group) + ", sum(l_quantity) from " + orders + ", " + lineitem +
           " where o_orderkey in (select l_orderkey from " + lineitem +
           " group by l_orderkey having sum(l_quantity) > 0) and o_orderkey = l_orderkey group "
           "by " +
           group;
  };
  compare_reused_and_not(by("syn.orders", "syn.lineitem", "l_orderkey"), reuse::FIRES);
  // -0.0 = 0.0, yet they are different values.
  compare_reused_and_not(by("syn.orders_double", "syn.lineitem_double", "l_orderkey"),
                         reuse::DECLINES,
                         1,
                         group_keys::FLOATING);
}

TEST_CASE_METHOD(SubqueryAggregateReuseFixture,
                 "gpu_execution subquery aggregate reuse across operators above the outer join",
                 "[integration][gpu_execution][subquery_aggregate_reuse]")
{
  auto const kept_orders = std::string(
    "(select * from syn.orders where o_orderkey in (select l_orderkey from syn.lineitem group by "
    "l_orderkey having sum(l_quantity) > 120)) o");
  compare_reused_and_not("select c_name, sum(l_quantity), count(*) from " + kept_orders +
                           ", syn.lineitem, syn.customer where o_orderkey = l_orderkey and "
                           "c_custkey = o_custkey and c_custkey + l_orderkey > 5 group by c_name",
                         reuse::FIRES);
  compare_reused_and_not(
    "select g, k, sum(q), count(*) from (select o_orderkey % 7 as g, "
    "l_quantity as q, l_orderkey + 1 as k from " +
      kept_orders + ", syn.lineitem where o_orderkey = l_orderkey) group by g, k",
    reuse::FIRES);
}

TEST_CASE_METHOD(SubqueryAggregateReuseFixture,
                 "gpu_execution subquery aggregate reuse on a two-column key",
                 "[integration][gpu_execution][subquery_aggregate_reuse]")
{
  compare_reused_and_not(
    "select o_custkey, sum(l_quantity) from syn.orders_lines, syn.lineitem where (o_orderkey, "
    "o_linenumber) in (select l_orderkey, l_linenumber from syn.lineitem group by l_orderkey, "
    "l_linenumber having sum(l_quantity) > 20) and o_orderkey = l_orderkey and o_linenumber = "
    "l_linenumber group by o_custkey",
    reuse::FIRES);
}

TEST_CASE_METHOD(SubqueryAggregateReuseFixture,
                 "gpu_execution subquery aggregate reuse over filtered and joined inputs",
                 "[integration][gpu_execution][subquery_aggregate_reuse]")
{
  compare_reused_and_not(q18_query{.subquery_where = "where l_quantity * 2 > 10",
                                   .outer_where    = " and l_quantity * 2 > 10"}
                           .sql(),
                         reuse::FIRES);
  auto const parts = [](char const* size) {
    return "syn.lineitem, syn.part where l_part = p_partkey and p_size < " + std::string(size);
  };
  auto const query = [&](char const* outer_size, char const* subquery_size) {
    return "select o_orderkey, sum(l_quantity) from (select * from syn.orders where o_orderkey in "
           "(select l_orderkey from " +
           parts(subquery_size) +
           " group by l_orderkey having sum(l_quantity) > 50)) o, (select l_orderkey, l_quantity "
           "from " +
           parts(outer_size) + ") li where o_orderkey = l_orderkey group by o_orderkey";
  };
  // DuckDB's join order decides whether the outer lineitem and part stay one input to the join with
  // orders; test/cpp/planner/test_subquery_aggregate_reuse.cpp pins the shape that is rewritten.
  compare_reused_and_not(query("15", "15"), reuse::EITHER);
  compare_reused_and_not(query("15", "25"), reuse::DECLINES);
}

TEST_CASE_METHOD(SubqueryAggregateReuseFixture,
                 "gpu_execution subquery aggregate reuse of a RIGHT_SEMI join over repeated keys",
                 "[integration][gpu_execution][subquery_aggregate_reuse]")
{
  // The INNER join that replaces the RIGHT_SEMI join emits each order once per repeat, as the
  // semi join did, since the subquery's keys are unique.
  auto const query = q18_query{.orders = "syn.orders_repeated"}.sql();
  INFO(query);
  REQUIRE(cpu_plan(query).find("RIGHT_SEMI") != std::string::npos);
  compare_reused_and_not(query, reuse::FIRES);
}

TEST_CASE_METHOD(SubqueryAggregateReuseFixture,
                 "gpu_execution subquery aggregate reuse of sum_no_overflow",
                 "[integration][gpu_execution][subquery_aggregate_reuse]")
{
  // Over a native lineitem the subquery's SUM is `sum_no_overflow`, as
  // test/cpp/planner/test_subquery_aggregate_reuse.cpp checks for this shape. The customers stay in
  // Parquet: the GPU does not scan their names from a native table.
  compare_reused_and_not(q18_query{.orders            = "syn.orders_native",
                                   .outer_lineitem    = "syn.lineitem_native",
                                   .subquery_lineitem = "syn.lineitem_native"}
                           .sql(),
                         reuse::FIRES);
}

TEST_CASE_METHOD(SubqueryAggregateReuseFixture,
                 "gpu_execution subquery aggregate reuse with partial-aggregate pushdown",
                 "[integration][gpu_execution][subquery_aggregate_reuse]")
{
  sirius::test::scoped_sirius_setting pushdown{*con, "enable_partial_aggregate_below_join", true};
  SECTION("Q18 is reused first, whether or not pushdown then applies")
  {
    compare_reused_and_not(sirius::test::kTpchQ18, reuse::FIRES);
    compare_reused_and_not(q18_query{}.sql(), reuse::FIRES);
  }
  SECTION("a sum of orders, which reuse leaves alone, is pushed below the join with customer")
  {
    auto const query = std::string(
      "select c_custkey, c_name, sum(o_totalprice) from syn.customer, syn.orders where o_orderkey "
      "in (select l_orderkey from syn.lineitem group by l_orderkey having sum(l_quantity) > 120) "
      "and c_custkey = o_custkey group by c_custkey, c_name");
    auto const pushed_before = pushdowns();
    compare_reused_and_not(query, reuse::DECLINES);
    CHECK(pushdowns() > pushed_before);
  }
}

TEST_CASE_METHOD(SubqueryAggregateReuseFixture,
                 "gpu_execution subquery aggregate reuse runs before equal join sharing",
                 "[integration][gpu_execution][subquery_aggregate_reuse]")
{
  sirius::test::scoped_sirius_setting sharing{*con, "enable_equal_join_sharing", true};
  parquet_view("lineitem_50parts",
               "SELECT (i % 400)::BIGINT AS l_orderkey, ((i * 7) % 50 + 1)::DECIMAL(15, 2) AS "
               "l_quantity, (i % 50)::INTEGER AS l_part FROM range(4000) t(i)");
  parquet_view("part_50",
               "SELECT i::INTEGER AS p_partkey, (i * 10)::INTEGER AS p_size FROM range(50) t(i)");

  // Both sides of the IN semi join, and the outer join's second input, read the same
  // `lineitem_50parts ⋈ part_50` join region. Running subquery aggregate reuse first eliminates
  // the outer copy of the join region before equal join sharing hoists the remaining two into a
  // shared CTE.
  auto const joined = std::string(
    "(select l_orderkey, l_quantity from syn.lineitem_50parts join syn.part_50 "
    "on l_part = p_partkey where p_size = 10)");
  auto const query =
    "select o.l_orderkey, sum(li.l_quantity) from "
    "(select * from (select distinct l_orderkey from " +
    joined + ") d where d.l_orderkey in (select l_orderkey from " + joined +
    " group by l_orderkey having sum(l_quantity) > 10)) o join " + joined +
    " li on o.l_orderkey = li.l_orderkey group by o.l_orderkey";
  auto const before = sirius::test::get_transparent_execution_stats(*con);
  compare_gpu_vs_cpu(query);
  auto const after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.subquery_aggregate_reuses - before.subquery_aggregate_reuses == 1);
  CHECK(after.equal_join_shares - before.equal_join_shares == 1);
}
