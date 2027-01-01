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

// Which joins planner/build_side_choice.hpp builds on their other side, on DuckDB's
// optimized plans with Sirius's optimizer settings, and that DuckDB's CPU engine returns the
// original rows from the swapped plan.

#include "planner/build_side_choice.hpp"
#include "transparent/parquet_footer_statistics.hpp"

#include <catch.hpp>
#include <duckdb.hpp>  // IWYU pragma: keep
#include <duckdb/main/client_context.hpp>
#include <duckdb/main/config.hpp>
#include <duckdb/optimizer/optimizer_extension.hpp>
#include <duckdb/planner/logical_operator.hpp>
#include <unistd.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>

namespace {

/// What the fixture's optimizer extension does to the next plans DuckDB optimizes.
struct swap_request : duckdb::OptimizerExtensionInfo {
  bool enabled = false;
  /// Give the scans their footers' statistics, as parquet_footer_statistics does.
  bool footer_statistics = false;
  /// Swap from the first join down, as if its output were the plan's, whose column order a
  /// CTE read, a set operation or the query's result depends on.
  bool from_first_join          = false;
  std::uint64_t min_build_bytes = 1;
  std::size_t swapped           = 0;
  std::string plan;
};

void rewrite(duckdb::OptimizerExtensionInput& input,
             duckdb::unique_ptr<duckdb::LogicalOperator>& plan)
{
  auto& request = static_cast<swap_request&>(*input.info);
  if (!request.enabled) { return; }
  auto* from = plan.get();
  while (request.from_first_join &&
         from->type != duckdb::LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
    from = from->children[0].get();
  }
  request.swapped =
    sirius::planner::swap_large_builds(input.context, *from, request.min_build_bytes).size();
  request.plan = plan->ToString();
}

void read_footers(duckdb::OptimizerExtensionInput& input,
                  duckdb::unique_ptr<duckdb::LogicalOperator>& plan)
{
  if (!static_cast<swap_request&>(*input.info).footer_statistics) { return; }
  (void)sirius::transparent::add_parquet_footer_statistics(input.context, *plan);
}

/// Parquet files read through views, as Sirius plans TPC-H.
///
/// 1000 orders of 12 bytes each (a BIGINT key and a DATE), and 4000 items of 8 wide columns, four
/// to an order, every second one green. DuckDB estimates 800 items for a filter it cannot rate,
/// fewer rows than the orders but more bytes, so it builds the join on the orders.
struct build_side_fixture {
  duckdb::DuckDB db{nullptr};
  duckdb::Connection con{db};
  std::filesystem::path dir;
  duckdb::shared_ptr<swap_request> request = duckdb::make_shared_ptr<swap_request>();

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

  build_side_fixture()
  {
    static std::atomic<unsigned> counter{0};
    dir = std::filesystem::temp_directory_path() /
          ("sirius_build_side_" + std::to_string(getpid()) + "_" + std::to_string(counter++));
    std::filesystem::create_directories(dir);
    // Sirius plans with these optimizers off
    // (sirius_extension.cpp: publish_transparent_optimizer_mask).
    run(
      "SET disabled_optimizers = 'in_clause,compressed_materialization,"
      "partial_aggregate_pushdown,grouping_sets,aggregate_reuse,distinct_aggregate_rewrite,"
      "scalar_fn_pushdown,late_materialization'");
    parquet_table("orders",
                  "SELECT i::BIGINT AS o_orderkey, DATE '1995-01-01' + (i % 900)::INTEGER AS "
                  "o_orderdate FROM range(1000) t(i)");
    parquet_table("items",
                  "SELECT (i % 1000)::BIGINT AS i_orderkey, CASE WHEN i % 2 = 0 THEN 'dark green' "
                  "ELSE 'pale red' END AS i_name, 'a' || i AS c1, 'b' || i AS c2, 'c' || i AS c3, "
                  "'d' || i AS c4, 'e' || i AS c5, 'f' || i AS c6 FROM range(4000) t(i)");

    duckdb::OptimizerExtension extension;
    extension.pre_optimize_function = read_footers;
    extension.optimize_function     = rewrite;
    extension.optimizer_info        = request;
    duckdb::OptimizerExtension::Register(duckdb::DBConfig::GetConfig(*db.instance),
                                         std::move(extension));
  }

  ~build_side_fixture()
  {
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
  }

  /// Checks that @p swapped joins of DuckDB's optimized plan for @p sql are swapped when a build
  /// of @p min_build_bytes is one too large to hold, and that DuckDB then returns the rows of the
  /// original plan.
  void expect_swapped(std::size_t swapped, std::string const& sql, std::uint64_t min_build_bytes)
  {
    INFO(sql);
    auto original = con.Query(sql);
    REQUIRE_FALSE(original->HasError());
    request->swapped         = 0;
    request->min_build_bytes = min_build_bytes;
    request->enabled         = true;
    auto rewritten           = con.Query(sql);
    request->enabled         = false;
    INFO(request->plan);
    INFO(rewritten->GetError());
    REQUIRE_FALSE(rewritten->HasError());
    CHECK(request->swapped == swapped);
    CHECK(original->RowCount() > 0);
    CHECK(rewritten->ToString() == original->ToString());
  }
};

/// The items of each order year, @p filter applied to the items.
std::string items_by_year(std::string const& filter)
{
  return "select extract(year from o_orderdate) as o_year, count(*), max(c1), max(c2), max(c3), "
         "max(c4), max(c5), max(c6) from items join orders on i_orderkey = o_orderkey " +
         filter + " group by o_year order by o_year";
}

}  // namespace

TEST_CASE_METHOD(build_side_fixture,
                 "an unfiltered build too large to hold gives way to the filtered probe",
                 "[build_side_choice]")
{
  auto const green = items_by_year("where i_name like '%green%'");
  // The orders are estimated at 1000 rows of 12 bytes.
  expect_swapped(1, green, 1);
  expect_swapped(1, green, 6'000);
}

TEST_CASE_METHOD(build_side_fixture,
                 "a join above a swapped join still takes the columns it took",
                 "[build_side_choice]")
{
  parquet_table("tags", "SELECT i::BIGINT AS t_id, 'tag' || i AS t_name FROM range(10) t(i)");
  parquet_table("tagged_items",
                "SELECT i_orderkey, i_name, (i_orderkey % 10)::BIGINT AS i_tag, c1, c2 FROM items");
  // In the written join order, the tags join is above the orders join and drops i_tag, which
  // nothing above it reads: its projection map holds positions in the orders join's output. The
  // orders are estimated at 12,000 bytes and the tags at 240.
  run(
    "SET disabled_optimizers = 'in_clause,compressed_materialization,"
    "partial_aggregate_pushdown,grouping_sets,aggregate_reuse,distinct_aggregate_rewrite,"
    "scalar_fn_pushdown,late_materialization,join_order'");
  expect_swapped(1,
                 "select t_name, extract(year from o_orderdate) as o_year, count(*), max(c1), "
                 "max(c2) from tagged_items join orders on i_orderkey = o_orderkey join tags on "
                 "i_tag = t_id where i_name like '%green%' group by t_name, o_year order by "
                 "t_name, o_year",
                 6'000);
}

TEST_CASE_METHOD(build_side_fixture,
                 "a join whose column order is read by position keeps its sides",
                 "[build_side_choice]")
{
  request->from_first_join = true;
  expect_swapped(0, items_by_year("where i_name like '%green%'"), 6'000);
}

TEST_CASE_METHOD(build_side_fixture,
                 "an already resolved aggregate keeps its input columns in order",
                 "[build_side_choice]")
{
  auto const sql = items_by_year("where i_name like '%green%'");
  expect_swapped(1, sql, 6'000);
  // ExtractPlan runs the column binding resolver after the optimizer hook above.
  auto plan = con.ExtractPlan(sql);
  CHECK(sirius::planner::swap_large_builds(*con.context, *plan, 6'000).empty());
}

TEST_CASE_METHOD(build_side_fixture,
                 "an unfiltered build that can be held keeps its side",
                 "[build_side_choice]")
{
  expect_swapped(0, items_by_year("where i_name like '%green%'"), 24'000);
}

TEST_CASE_METHOD(build_side_fixture,
                 "a join with no filter on its probe keeps its sides",
                 "[build_side_choice]")
{
  expect_swapped(0, items_by_year(""), 1);
}

namespace {

/// Sales of five years, a calendar of 200 years and the returns of some sales, as in TPC-DS q78.
///
/// 40,000 sales of 5 BIGINT columns, 8,000 of them in year 100 of the calendar, and 10,000 returns
/// of 2. DuckDB estimates the sales of one year at 1/200 of all, so it builds the anti join on
/// them. Some keys are NULL on either side.
struct anti_join_fixture : build_side_fixture {
  anti_join_fixture()
  {
    request->footer_statistics = true;
    parquet_table("calendar",
                  "SELECT i::BIGINT AS d_day, (i // 365)::BIGINT AS d_year FROM range(73000) t(i)");
    sales_from_day(36500, 1825);
    parquet_table("returns",
                  "SELECT CASE WHEN i % 97 = 0 THEN NULL ELSE i * 3 END::BIGINT AS r_ticket, "
                  "(i * 3 % 50)::BIGINT AS r_item FROM range(10000) t(i)");
  }

  /// @p rows returns of 16 bytes: more than DuckDB estimates for the sales of any filter below.
  void many_returns(int rows)
  {
    parquet_table("many_returns",
                  "SELECT (i * 3)::BIGINT AS r_ticket, (i * 3 % 50)::BIGINT AS r_item FROM range(" +
                    std::to_string(rows) + ") t(i)");
  }

  void sales_from_day(int first, int days)
  {
    run("DROP VIEW IF EXISTS sales");
    parquet_table("sales",
                  "SELECT CASE WHEN i % 89 = 0 THEN NULL ELSE i END::BIGINT AS s_ticket, (i % "
                  "50)::BIGINT AS s_item, (i % 700)::BIGINT AS s_customer, (i % 13)::BIGINT AS "
                  "s_quantity, (" +
                    std::to_string(first) + " + i % " + std::to_string(days) +
                    ")::BIGINT AS s_day FROM range(40000) t(i)");
  }

  /// Checks that the anti join of the sales of one year without a return, which DuckDB builds on
  /// the sales, is swapped or not, and that the rows stay the same.
  void expect_unreturned_swapped(bool swapped,
                                 std::string const& returns    = "returns",
                                 std::uint64_t min_build_bytes = 100'000,
                                 std::string const& calendar   = "d_year = 100")
  {
    auto const sql =
      "select d_year, s_item, s_customer, count(*), sum(s_quantity) from sales left join " +
      returns +
      " on r_ticket = s_ticket and r_item = s_item join calendar on s_day = d_day where r_ticket "
      "is null and " +
      calendar + " group by all order by all";
    auto const plan = con.Query("EXPLAIN " + sql)->ToString();
    INFO(plan);
    REQUIRE(plan.find("RIGHT_ANTI") != std::string::npos);
    expect_swapped(swapped ? 1 : 0, sql, min_build_bytes);
    CHECK((request->plan.find("RIGHT_ANTI") == std::string::npos) == swapped);
  }
};

}  // namespace

TEST_CASE_METHOD(anti_join_fixture,
                 "an anti join gives up a kept side that its scan's key range shows to be larger",
                 "[build_side_choice]")
{
  expect_unreturned_swapped(true);
}

TEST_CASE_METHOD(anti_join_fixture,
                 "an anti join swaps where its column order is read by position",
                 "[build_side_choice]")
{
  request->from_first_join = true;
  expect_unreturned_swapped(true);
}

TEST_CASE_METHOD(anti_join_fixture,
                 "an anti join keeps a kept side that can be held",
                 "[build_side_choice]")
{
  expect_unreturned_swapped(false, "returns", 10'000'000);
}

TEST_CASE_METHOD(anti_join_fixture,
                 "an anti join keeps its side when the scan covers the whole calendar",
                 "[build_side_choice]")
{
  sales_from_day(0, 40000);
  expect_unreturned_swapped(false);
}

TEST_CASE_METHOD(anti_join_fixture,
                 "an anti join keeps its side when the other side is filtered",
                 "[build_side_choice]")
{
  expect_unreturned_swapped(false, "(from returns where r_item < 40)");
}

TEST_CASE_METHOD(anti_join_fixture,
                 "an anti join keeps its side without footer statistics",
                 "[build_side_choice]")
{
  request->footer_statistics = false;
  expect_unreturned_swapped(false);
}

TEST_CASE_METHOD(anti_join_fixture,
                 "an anti join keeps a large kept side that is smaller than the other side",
                 "[build_side_choice]")
{
  // The sales of the year are estimated at 8,000 rows of 40 bytes.
  many_returns(60'000);
  expect_unreturned_swapped(false, "many_returns");
}

TEST_CASE_METHOD(anti_join_fixture,
                 "an anti join keeps its side under a filter DuckDB cannot rate",
                 "[build_side_choice]")
{
  // One year of sales. DuckDB counts the range as a fifth of the ten-year calendar, 730 days, which
  // would be 16,000 of the sales by their range of five years: more bytes than the returns.
  run("DROP VIEW calendar");
  parquet_table("calendar",
                "SELECT i::BIGINT AS d_day, (i // 365)::BIGINT AS d_year FROM range(35000, 38650) "
                "t(i)");
  many_returns(30'000);
  expect_unreturned_swapped(false, "many_returns", 100'000, "d_year >= 104");
}

TEST_CASE_METHOD(anti_join_fixture,
                 "an anti join keeps its side when the other side is not a scan",
                 "[build_side_choice]")
{
  expect_unreturned_swapped(false,
                            "(select r_ticket, r_item from returns join range(50) i(r) on r_item = "
                            "r)");
}
