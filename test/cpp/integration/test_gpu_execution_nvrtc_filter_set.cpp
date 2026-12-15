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
 * @file test_gpu_execution_nvrtc_filter_set.cpp
 * @brief Under `nvrtc_jit` a filter that DuckDB pushed into a scan raises a SQL error only for the
 * rows that no other filter of the same scan excludes, in either written order, and the operands of
 * one FILTER operator keep DuckDB's written order.
 *
 * Every input is a column of a checkpointed table or of a parquet file, so DuckDB folds nothing.
 * Only `nvrtc_jit` is run: the other strategies wrap the casts and sums these queries overflow.
 */

#include <catch.hpp>
#include <duckdb.hpp>
#include <expression_evaluator/expression_evaluator_strategy.hpp>
#include <utils/expression_evaluator_strategies.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/scoped_sirius_setting.hpp>

#include <optional>
#include <string>
#include <vector>

namespace {

using sirius::test::execution_path;

/**
 * @brief Holds the tables whose row 2 (`pairs`), row 0 (`signed_values`), rows 5 and 6 (`doubles`)
 * and first row group (`grouped`) overflow in a filter that another filter of the same query
 * excludes them from.
 *
 * In `pairs`, `CAST(p AS INTEGER)` and `i + j` overflow on row 2 only. In `signed_values`, `abs(x)`
 * overflows on row 0. In `doubles`, `CAST(d AS HUGEINT)` overflows on rows 5 and 6. In `grouped`,
 * `CAST(p AS INTEGER)` overflows on every row of the first row group, which holds no `'Zeta'`.
 * `pairs` also exists as a parquet file and as a hive-partitioned parquet dataset with the single
 * partition `part = 0`. `tags` holds one row per `id` of `pairs`.
 */
class NvrtcFilterSetFixture : public sirius::test::GpuExecutionFixture {
 public:
  NvrtcFilterSetFixture()
  {
    run_ok("SET gpu_execution = false;");
    run_ok(
      "CREATE TABLE pairs (id INTEGER, p BIGINT, q INTEGER, r INTEGER, s VARCHAR, i INTEGER,"
      " j INTEGER, e DOUBLE);");
    run_ok(
      "INSERT INTO pairs VALUES (1, 100, 1, 1, 'Alpha', 12, 5, 0.5),"
      " (2, 1099511627776, 5, 5, 'Bravo', 2147483647, 2147483647, 9.5),"
      " (3, 7, 3, 1, 'Charlie', 1, 1, 0.25);");
    run_ok("CREATE TABLE tags (uid INTEGER, tag VARCHAR);");
    run_ok("INSERT INTO tags VALUES (1, 'a'), (2, 'b'), (3, 'c');");
    run_ok("CREATE TABLE signed_values (id INTEGER, x INTEGER, y INTEGER);");
    run_ok(
      "INSERT INTO signed_values VALUES (0, -2147483648, 1), (1, 3, -1), (2, -2, 0),"
      " (3, NULL, NULL), (4, 4, -7), (5, 5, 9);");
    run_ok("CREATE TABLE doubles (id INTEGER, d DOUBLE);");
    run_ok(
      "INSERT INTO doubles VALUES (1, -2.7), (2, 2.5), (3, -2.5), (4, 3.5), (5, 1.8e38),"
      " (6, -1.9e38);");
    run_ok(
      "CREATE TABLE grouped AS SELECT range AS id,"
      " CASE WHEN range < 122880 THEN 1099511627776 ELSE 100 END AS p,"
      " CASE WHEN range < 122880 THEN 'Alpha' ELSE 'Zeta' END AS s FROM range(245760);");
    run_ok("COPY (SELECT * FROM pairs) TO " + _dir.file_literal("pairs.parquet") +
           " (FORMAT PARQUET);");
    run_ok("COPY (SELECT *, 0 AS part FROM pairs) TO " + _dir.file_literal("pairs_by_part") +
           " (FORMAT PARQUET, PARTITION_BY (part));");
    run_ok("CHECKPOINT;");
    run_ok("SET gpu_execution = true;");
    _strategy.emplace(*con, sirius::expression_evaluator_strategy::NVRTC_JIT);
  }

  /// The SQL that scans the parquet copy of `pairs`.
  [[nodiscard]] std::string parquet_pairs() const
  {
    return "read_parquet(" + _dir.file_literal("pairs.parquet") + ")";
  }

  /// The SQL that scans the hive-partitioned parquet copy of `pairs`.
  [[nodiscard]] std::string partitioned_pairs() const
  {
    return "read_parquet(" + _dir.file_literal("pairs_by_part/*/*.parquet") +
           ", hive_partitioning = true)";
  }

  /// Runs @p query on DuckDB's CPU execution and returns its result, which may hold an error.
  [[nodiscard]] duckdb::unique_ptr<duckdb::QueryResult> run_on_cpu(std::string const& query)
  {
    run_ok("SET gpu_execution = false;");
    auto result = con->Query(query);
    run_ok("SET gpu_execution = true;");
    REQUIRE(result);
    return result;
  }

 private:
  sirius::test::scratch_dir _dir{"nvrtc_filter_set"};
  std::optional<sirius::test::scoped_expression_evaluator_strategy> _strategy;
};

}  // namespace

TEST_CASE_METHOD(NvrtcFilterSetFixture,
                 "nvrtc_jit returns DuckDB's rows when another filter of the scan excludes the "
                 "row that overflows",
                 "[integration][gpu_execution][nvrtc_jit][sql_errors][filter_set]")
{
  // Without CPU Replay a GPU error fails the query instead of returning DuckDB's rows.
  auto const cpu_replay = GENERATE(true, false);
  CAPTURE(cpu_replay);
  sirius::test::scoped_sirius_setting replay_guard{*con, "enable_duckdb_fallback", cpu_replay};

  std::vector<std::string> queries{
    // Both written orders of two filters, the filter that overflows first and last.
    "SELECT id FROM pairs WHERE CAST(p AS INTEGER) = 100 AND id < 2;",
    "SELECT id FROM pairs WHERE id < 2 AND CAST(p AS INTEGER) = 100;",
    "SELECT id FROM doubles WHERE CAST(d AS HUGEINT) = -3 AND id < 5;",
    "SELECT id FROM doubles WHERE id < 5 AND CAST(d AS HUGEINT) = -3;",
    "SELECT id FROM signed_values WHERE (abs(x) > 0) AND (y < 0);",
    "SELECT id FROM signed_values WHERE (y < 0) AND (abs(x) > 0);",
    "SELECT id FROM pairs WHERE CAST(p AS INTEGER) = 100 AND r = 1;",
    // The filter of a derived table and the filter above it reach the same scan.
    "SELECT id FROM (SELECT * FROM pairs WHERE CAST(p AS INTEGER) = 100) WHERE r = 1;",
    // Three filters, the one that overflows in each position.
    "SELECT id FROM pairs WHERE CAST(p AS INTEGER) = 100 AND id < 2 AND r = 1;",
    "SELECT id FROM pairs WHERE id < 2 AND CAST(p AS INTEGER) = 100 AND r = 1;",
    "SELECT id FROM pairs WHERE id < 2 AND r = 1 AND CAST(p AS INTEGER) = 100;",
    // DuckDB skips the row group that overflows by the zone map of `s`.
    "SELECT count(*) FROM grouped WHERE CAST(p AS INTEGER) = 100 AND s = 'Zeta';",
    "SELECT count(*) FROM grouped WHERE s = 'Zeta' AND CAST(p AS INTEGER) = 100;",
    // A filter that reads two columns stays in a FILTER operator above the scan, which sees only
    // the rows the scan's filter kept.
    "SELECT id FROM pairs WHERE i + j = 17 AND id < 2;",
    "SELECT id FROM pairs WHERE id < 2 AND i + j = 17;",
    // The filter that can overflow is a string function's input, which no kernel computes.
    "SELECT id FROM pairs WHERE upper(CAST(i + 1 AS VARCHAR)) <> 'X' AND r < 2;",
    // DuckDB pushes a function filter written after the cast into the scan and keeps the cast in
    // a FILTER operator above it.
    "SELECT id FROM pairs WHERE CAST(p AS INTEGER) = 100 AND upper(s) = 'ALPHA';",
    // In one FILTER operator DuckDB stops at the first operand that is not TRUE.
    "SELECT id FROM pairs WHERE CAST(q AS TINYINT) = 1 AND CAST(p AS INTEGER) = 100;",
    "SELECT id FROM pairs WHERE r + id = 2 AND i + j = 17;",
    "SELECT id FROM pairs WHERE r = 5 OR CAST(p AS INTEGER) = 100;"};
  // The parquet reader and the filter after it share the filters of the scan between them.
  for (auto const* filters : {"CAST(p AS INTEGER) = 100 AND id < 2",
                              "id < 2 AND CAST(p AS INTEGER) = 100",
                              "CAST(p AS INTEGER) = 100 AND r = 1"}) {
    queries.push_back("SELECT id FROM " + parquet_pairs() + " WHERE " + filters + ";");
  }
  // A filter on the partition column makes the scan apply the others while it assembles the
  // partition's columns.
  queries.push_back("SELECT id, part FROM " + partitioned_pairs() +
                    " WHERE CAST(p AS INTEGER) = 100 AND id < 2 AND part = 0;");

  for (auto const& query : queries) {
    expect_result_matches_cpu(query, execution_path::gpu);
  }
}

TEST_CASE_METHOD(NvrtcFilterSetFixture,
                 "nvrtc_jit returns the rows where DuckDB raises only because of the order it "
                 "runs a scan's filters in",
                 "[integration][gpu_execution][nvrtc_jit][sql_errors][filter_set]")
{
  // DuckDB runs the filters of a scan cheapest first by a static estimate, in which each of these
  // second filters costs more than the cast: it casts row 2 before the second filter can exclude
  // it, and raises. Sirius does not reproduce that order (rule 3 of "SQL errors" in
  // docs/super-sirius/expression-executor.md) and returns the row both filters pass. A query that
  // stops raising in DuckDB here means its estimate or its pushdown changed, and rule 3 with it.
  for (std::string const query :
       {// A VARCHAR comparison, in both written orders.
        "SELECT id FROM pairs WHERE CAST(p AS INTEGER) = 100 AND s = 'Alpha';",
        "SELECT id FROM pairs WHERE s = 'Alpha' AND CAST(p AS INTEGER) = 100;",
        // A DOUBLE comparison.
        "SELECT id FROM pairs WHERE CAST(p AS INTEGER) = 100 AND e < 1.0;",
        "SELECT id FROM pairs WHERE e < 1.0 AND CAST(p AS INTEGER) = 100;",
        // Two comparisons on one column, which DuckDB runs as one filter.
        "SELECT id FROM pairs WHERE CAST(p AS INTEGER) = 100 AND r <> 3 AND r < 5;",
        "SELECT id FROM pairs WHERE r <> 3 AND r < 5 AND CAST(p AS INTEGER) = 100;",
        // A function filter. DuckDB pushes both into the scan only when the function is written
        // first.
        "SELECT id FROM pairs WHERE upper(s) = 'ALPHA' AND CAST(p AS INTEGER) = 100;"}) {
    CAPTURE(query);
    CHECK(run_on_cpu(query)->HasError());
    auto result = run_on_path(query, execution_path::gpu);
    REQUIRE_FALSE(result->HasError());
    CHECK(sirius::test::collect_rows(*result) == std::vector<std::vector<std::string>>{{"1"}});
  }
}

TEST_CASE_METHOD(NvrtcFilterSetFixture,
                 "nvrtc_jit returns DuckDB's error for an overflow on a row no filter excludes "
                 "and in the written order of one FILTER operator",
                 "[integration][gpu_execution][nvrtc_jit][sql_errors][filter_set]")
{
  std::vector<std::string> const queries{
    // The row that overflows passes every other filter of the scan.
    "SELECT id FROM pairs WHERE CAST(p AS INTEGER) = 100;",
    "SELECT id FROM pairs WHERE CAST(p AS INTEGER) = 100 AND id < 3;",
    "SELECT id FROM pairs WHERE id < 3 AND CAST(p AS INTEGER) = 100;",
    "SELECT id FROM " + parquet_pairs() + " WHERE CAST(p AS INTEGER) = 100 AND id < 3;",
    // Two filters that can raise, or that read two columns, are one FILTER operator, whose
    // operands DuckDB runs in their written order. Each of these returns rows when swapped.
    "SELECT id FROM pairs WHERE CAST(p AS INTEGER) = 100 AND CAST(q AS TINYINT) = 1;",
    "SELECT id FROM pairs WHERE i + j = 17 AND r + id = 2;",
    "SELECT id FROM pairs WHERE upper(CAST(i + j AS VARCHAR)) <> 'X' AND r + id = 2;",
    // An OR, a CASE WHEN condition and an AND under an OR keep the written order too.
    "SELECT id FROM pairs WHERE CAST(p AS INTEGER) = 100 OR r = 5;",
    "SELECT id, CASE WHEN CAST(p AS INTEGER) = 100 AND r = 1 THEN 1 ELSE 0 END FROM pairs;",
    "SELECT id FROM pairs WHERE (CAST(p AS INTEGER) = 100 AND r = 1) OR id = 99;",
    // As a value, DuckDB evaluates every AND operand on every row.
    "SELECT id, (id < 2 AND CAST(p AS INTEGER) = 100) FROM pairs;"};

  SECTION("with CPU Replay, DuckDB's own error")
  {
    for (auto const& query : queries) {
      expect_error_matches_cpu(query, execution_path::cpu_replay);
    }
  }

  SECTION("without CPU Replay, the GPU's error")
  {
    sirius::test::scoped_sirius_setting no_replay{*con, "enable_duckdb_fallback", false};
    for (auto const& query : queries) {
      CAPTURE(query);
      auto const result = con->Query(query);
      REQUIRE(result);
      REQUIRE(result->HasError());
      CHECK_THAT(result->GetError(),
                 Catch::Matchers::ContainsSubstring("Overflow in NVRTC evaluation"));
    }
  }
}

TEST_CASE_METHOD(NvrtcFilterSetFixture,
                 "nvrtc_jit leaves to CPU Replay an overflow on a row that only DuckDB's join "
                 "filter excludes",
                 "[integration][gpu_execution][nvrtc_jit][sql_errors][filter_set]")
{
  // DuckDB pushes the join's keys into the scan of `pairs` as a filter of its own and runs it
  // first, so the cast never sees row 2. That filter is not part of the Filter Set Sirius
  // receives: the scan casts every row.
  std::string const query =
    "SELECT pairs.id FROM pairs JOIN tags ON pairs.id = tags.uid"
    " WHERE CAST(pairs.p AS INTEGER) = 100 AND tags.tag = 'a';";

  SECTION("with CPU Replay, DuckDB's rows")
  {
    expect_result_matches_cpu(query, execution_path::cpu_replay);
  }

  SECTION("without CPU Replay, the GPU's error")
  {
    REQUIRE_FALSE(run_on_cpu(query)->HasError());
    sirius::test::scoped_sirius_setting no_replay{*con, "enable_duckdb_fallback", false};
    auto const result = con->Query(query);
    REQUIRE(result);
    REQUIRE(result->HasError());
    CHECK_THAT(result->GetError(),
               Catch::Matchers::ContainsSubstring("Overflow in NVRTC evaluation"));
  }
}
