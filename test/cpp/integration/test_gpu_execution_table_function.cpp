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

/**
 * @file test_gpu_execution_table_function.cpp
 * @brief Argument handling of the explicit gpu_execution(sql, ...) table function: the SQL must
 *        hold exactly one statement, and the enable_optimizer option controls whether DuckDB's
 *        optimizer runs on the plan Sirius executes.
 */

#include "planner/build_side_choice.hpp"
#include "sirius_context.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/main/settings.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/scoped_sirius_setting.hpp>
#include <utils/transparent_execution_test_utils.hpp>

#include <string>
#include <tuple>
#include <vector>

namespace {

using rows = std::vector<std::vector<std::string>>;

/// Error text of a plan the Sirius projection translator rejects (sirius_plan_projection.cpp).
constexpr char kProjectionRejection[] = "Unsupported expression in projection";

/// A table with a DATE column: TRY_CAST(DATE AS SMALLINT) is a projection Sirius rejects at plan
/// time. Placed in an unused subquery column, only DuckDB's optimizer removes it.
class GpuExecutionTableFunctionFixture : public sirius::test::GpuExecutionFixture {
 public:
  GpuExecutionTableFunctionFixture()
  {
    run_ok("CREATE TABLE tf_t (x INTEGER, v INTEGER, d DATE);");
    run_ok(
      "INSERT INTO tf_t VALUES (1, 10, DATE '1970-01-02'), (2, 20, DATE '2000-01-01'), "
      "(3, 30, DATE '2024-02-29'), (1, 40, NULL);");
    run_ok("CHECKPOINT;");
    // Keep the outer SELECT over gpu_execution(...) out of transparent interception.
    run_ok("SET gpu_execution = false;");
  }

  /// Fully qualified, so the CPU fallback's separate connection resolves it too.
  std::string table() const { return attach_alias + ".tf_t"; }

  /// Correct with or without the optimizer; GPU-plannable only once the unused column is gone.
  std::string unused_cast_query() const
  {
    return "SELECT count(*), sum(v) FROM (SELECT v, TRY_CAST(d AS SMALLINT) AS unused FROM " +
           table() + ")";
  }

  /// GPU-plannable with or without the optimizer.
  std::string group_query() const
  {
    return "SELECT x, count(*), sum(v) FROM " + table() + " WHERE v > 15 GROUP BY x";
  }

  /// `SELECT * FROM gpu_execution('<sql>'<options>)`.
  static std::string gpu_execution(std::string const& sql, std::string const& options = "")
  {
    return "SELECT * FROM gpu_execution(" + sirius::test::sql_literal(sql) + options + ")";
  }

  rows query_rows(std::string const& sql)
  {
    auto result = con->Query(sql);
    REQUIRE(result);
    if (result->HasError()) { UNSCOPED_INFO("query error: " << result->GetError()); }
    REQUIRE_FALSE(result->HasError());
    return collect_rows(*result);
  }

  bool session_optimizer_enabled() const
  {
    return duckdb::Settings::Get<duckdb::EnableOptimizerSetting>(*con->context);
  }
};

}  // namespace

TEST_CASE_METHOD(GpuExecutionTableFunctionFixture,
                 "gpu_execution rejects SQL that is not exactly one statement",
                 "[integration][gpu_execution][table_function]")
{
  for (std::string const sql : {"", "   "}) {
    INFO("sql: '" << sql << "'");
    auto const error = query_error(gpu_execution(sql));
    CHECK(error.find("gpu_execution expects exactly one SQL statement, got 0") !=
          std::string::npos);
  }

  auto const error = query_error(gpu_execution("SELECT 1; SELECT 2"));
  CHECK(error.find("gpu_execution expects exactly one SQL statement, got 2") != std::string::npos);

  // The session stays usable after a rejected bind.
  REQUIRE(query_rows("SELECT 42") == rows{{"42"}});
}

// With `delim_join_as_cte` off, only a plan that keeps a delim join is left to DuckDB.
TEST_CASE_METHOD(GpuExecutionTableFunctionFixture,
                 "gpu_execution table function leaves a plan with a delim join to DuckDB",
                 "[integration][gpu_execution][table_function]")
{
  // Correlated on an inequality, which keeps the delim join through DuckDB's optimizer.
  auto const correlated = "SELECT count(*) FROM " + table() + " o WHERE v > (SELECT avg(v) FROM " +
                          table() + " i WHERE i.x < o.x)";
  auto const expected_group      = query_rows(group_query());
  auto const expected_correlated = query_rows(correlated);

  sirius::test::scoped_sirius_setting off{*con, "delim_join_as_cte", false};
  CHECK(query_rows(gpu_execution(group_query())) == expected_group);
  CHECK(query_rows(gpu_execution(correlated)) == expected_correlated);

  // Without a CPU fallback, the error names the setting; a plan without a delim join still runs.
  sirius::test::scoped_sirius_setting no_fallback{*con, "enable_duckdb_fallback", false};
  CHECK(query_error(gpu_execution(correlated)).find("delim_join_as_cte = true") !=
        std::string::npos);
  CHECK(query_rows(gpu_execution(group_query())) == expected_group);
}

TEST_CASE_METHOD(GpuExecutionTableFunctionFixture,
                 "gpu_execution honors enable_optimizer",
                 "[integration][gpu_execution][table_function]")
{
  auto const expected = query_rows(unused_cast_query());
  REQUIRE(expected == rows{{"4", "100"}});

  run_ok("SET enable_duckdb_fallback = false;");

  // Optimized (the default): the unused TRY_CAST column is removed and the plan runs on the GPU.
  CHECK(query_rows(gpu_execution(unused_cast_query())) == expected);
  CHECK(query_rows(gpu_execution(unused_cast_query(), ", enable_optimizer = true")) == expected);
  // NULL means the default.
  CHECK(query_rows(gpu_execution(unused_cast_query(), ", enable_optimizer = NULL")) == expected);

  // Unoptimized: the TRY_CAST projection reaches Sirius, which rejects it at plan time.
  auto const error = query_error(gpu_execution(unused_cast_query(), ", enable_optimizer = false"));
  CHECK(error.find(kProjectionRejection) != std::string::npos);

  run_ok("SET enable_duckdb_fallback = true;");
}

TEST_CASE_METHOD(GpuExecutionTableFunctionFixture,
                 "gpu_execution enable_optimizer = false falls back to CPU for unsupported plans",
                 "[integration][gpu_execution][table_function]")
{
  run_ok("SET enable_duckdb_fallback = true;");
  auto const expected = query_rows(unused_cast_query());
  auto const before   = sirius::test::get_transparent_execution_stats(*con);
  CHECK(query_rows(gpu_execution(unused_cast_query(), ", enable_optimizer = false")) == expected);
  auto const after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.runtime_fallbacks == before.runtime_fallbacks + 1);
}

TEST_CASE_METHOD(GpuExecutionTableFunctionFixture,
                 "gpu_execution enable_optimizer = false runs a supported plan on the GPU",
                 "[integration][gpu_execution][table_function]")
{
  auto const expected = query_rows(group_query());
  REQUIRE(expected == rows{{"1", "1", "40"}, {"2", "1", "20"}, {"3", "1", "30"}});

  run_ok("SET enable_duckdb_fallback = false;");
  auto const before = sirius::test::get_transparent_execution_stats(*con);
  CHECK(query_rows(gpu_execution(group_query(), ", enable_optimizer = false")) == expected);
  auto const after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
  run_ok("SET enable_duckdb_fallback = true;");
}

TEST_CASE_METHOD(GpuExecutionTableFunctionFixture,
                 "gpu_execution keeps projected columns in order across a build side swap",
                 "[integration][gpu_execution][table_function][build_side_choice]")
{
  sirius::test::scratch_dir dir{"build_side_choice"};
  auto const lhs = dir.file_literal("lhs.parquet");
  auto const rhs = dir.file_literal("rhs.parquet");
  run_ok("COPY (SELECT 1::BIGINT k, 10::BIGINT v) TO " + lhs + " (FORMAT parquet)");
  run_ok("COPY (SELECT 1::BIGINT k, 20::BIGINT v) TO " + rhs + " (FORMAT parquet)");
  sirius::test::scoped_sirius_setting no_fallback{*con, "enable_duckdb_fallback", false};

  // Keep the written join order until Sirius plans the build. Only the second estimate
  // triggers a swap. Both payloads are BIGINT, so a stale position silently reads the other one.
  for (auto const estimate : {"1", "100000000000"}) {
    CAPTURE(estimate);
    auto const sql =
      "SELECT l.v AS left_payload, r.v AS right_payload FROM (SELECT k, v FROM read_parquet(" +
      lhs + ") WHERE v > 0) l JOIN read_parquet(" + rhs + ", explicit_cardinality=" + estimate +
      ") r ON l.k = r.k";
    auto const expected = query_rows(sql);
    REQUIRE(expected == rows{{"10", "20"}});
    CHECK(query_rows(gpu_execution(sql, ", enable_optimizer = false")) == expected);
    CHECK(query_rows(gpu_execution(sql, ", enable_optimizer = true")) == expected);
  }
}

TEST_CASE_METHOD(GpuExecutionTableFunctionFixture,
                 "an anti join built on its other side returns the same rows on the GPU",
                 "[integration][gpu_execution][build_side_choice]")
{
  sirius::test::scratch_dir dir{"anti_join_side"};
  auto const sales    = dir.file_literal("sales.parquet");
  auto const returns  = dir.file_literal("returns.parquet");
  auto const calendar = dir.file_literal("calendar.parquet");
  run_ok(
    "COPY (SELECT CASE WHEN i % 89 = 0 THEN NULL ELSE i END::BIGINT AS s_ticket, i % 7 AS s_a, "
    "i % 11 AS s_b, 36500 + i % 1825 AS s_day FROM range(40000) t(i)) TO " +
    sales + " (FORMAT parquet)");
  run_ok(
    "COPY (SELECT CASE WHEN i % 97 = 0 THEN NULL ELSE i * 3 END::BIGINT AS r_ticket FROM "
    "range(10000) t(i)) TO " +
    returns + " (FORMAT parquet)");
  run_ok("COPY (SELECT i AS d_day, i // 365 AS d_year FROM range(73000) t(i)) TO " + calendar +
         " (FORMAT parquet)");
  // Sizes that no GPU holds, so that the real memory budget swaps the join.
  auto const sql =
    "SELECT s_a, count(*), count(s_ticket), sum(s_b) FROM read_parquet(" + sales +
    ", explicit_cardinality=10000000000000) LEFT JOIN read_parquet(" + returns +
    ", explicit_cardinality=1000000000000) ON s_ticket = r_ticket JOIN read_parquet(" + calendar +
    ") ON s_day = d_day WHERE r_ticket IS NULL AND d_year = 100 GROUP BY s_a ORDER BY s_a";
  auto const expected = query_rows(sql);

  sirius::test::scoped_sirius_setting footers{*con, "parquet_footer_statistics", true};
  sirius::test::scoped_sirius_setting no_fallback{*con, "enable_duckdb_fallback", false};
  sirius::test::scoped_sirius_setting gpu{*con, "gpu_execution", true};
  run_ok("BEGIN TRANSACTION READ ONLY");
  std::ignore = con->ExtractPlan(sql);
  auto const captured =
    duckdb::get_sirius_connection_state(*con->context)->take_captured_plan_if_current();
  REQUIRE(captured);
  auto const budget = sirius::test::get_registered_sirius_context(*con)
                        ->get_config()
                        .smallest_gpu_downgrade_threshold();
  REQUIRE(budget > 0);
  CHECK(sirius::planner::swap_large_builds(*con->context, *captured, budget).size() == 1);
  run_ok("ROLLBACK");

  auto const before = sirius::test::get_transparent_execution_stats(*con);
  CHECK(query_rows(sql) == expected);
  sirius::test::require_transparent_execution_delta(
    before, sirius::test::get_transparent_execution_stats(*con), 1, 0, 1);
}

TEST_CASE_METHOD(GpuExecutionTableFunctionFixture,
                 "gpu_execution enable_optimizer leaves the session optimizer setting unchanged",
                 "[integration][gpu_execution][table_function]")
{
  auto const expected = query_rows(group_query());

  REQUIRE(session_optimizer_enabled());
  CHECK(query_rows(gpu_execution(group_query(), ", enable_optimizer = false")) == expected);
  CHECK(session_optimizer_enabled());

  run_ok("PRAGMA disable_optimizer;");
  CHECK(query_rows(gpu_execution(group_query(), ", enable_optimizer = true")) == expected);
  CHECK_FALSE(session_optimizer_enabled());
  run_ok("PRAGMA enable_optimizer;");
}
