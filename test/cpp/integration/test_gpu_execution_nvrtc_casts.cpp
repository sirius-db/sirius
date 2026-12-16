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
 * @file test_gpu_execution_nvrtc_casts.cpp
 * @brief The numeric and timestamp casts of `nvrtc_jit` return DuckDB's value, NULL or error.
 *
 * Every input is a column of a checkpointed table or of a parquet file (a DECIMAL of more than 18
 * digits reaches the GPU only from parquet), so DuckDB folds nothing. Results are compared as
 * DuckDB's shortest round-trip strings, so a FLOAT or DOUBLE that is one ulp off fails.
 */

#include <catch.hpp>
#include <duckdb.hpp>
#include <expression_evaluator/expression_evaluator_strategy.hpp>
#include <utils/expression_evaluator_strategies.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>

#include <optional>
#include <string>

namespace {

using sirius::test::execution_path;

class NvrtcCastFixture : public sirius::test::GpuExecutionFixture {
 public:
  NvrtcCastFixture() { run_ok("SET gpu_execution = false;"); }

  /// Checkpoints the tables created so far and selects `nvrtc_jit` on the GPU.
  void start_gpu()
  {
    run_ok("CHECKPOINT;");
    run_ok("SET gpu_execution = true;");
    _strategy.emplace(*con, sirius::expression_evaluator_strategy::NVRTC_JIT);
  }

  /// Writes the rows of @p select to a parquet file and returns the SQL that scans it.
  [[nodiscard]] std::string write_parquet(std::string const& name, std::string const& select)
  {
    run_ok("COPY (" + select + ") TO " + _dir.file_literal(name) + " (FORMAT PARQUET);");
    return "read_parquet(" + _dir.file_literal(name) + ")";
  }

 private:
  sirius::test::scratch_dir _dir{"nvrtc_casts"};
  std::optional<sirius::test::scoped_expression_evaluator_strategy> _strategy;
};

/// A pseudo-random integer of at most @p digits decimal digits, of either sign, from the row
/// number `i`.
[[nodiscard]] std::string random_integer(int digits, std::string const& salt)
{
  std::string const limit(static_cast<std::size_t>(digits), '9');
  return "((hash(i + " + salt + ") % (2 * " + limit + "::UBIGINT))::BIGINT - " + limit + ")";
}

}  // namespace

TEST_CASE_METHOD(NvrtcCastFixture,
                 "nvrtc_jit casts a DECIMAL to the FLOAT or DOUBLE nearest to it",
                 "[integration][gpu_execution][nvrtc_jit][cast]")
{
  // The first two rows are 479595.21 and -4555791.21, whose integers a FLOAT does not hold.
  run_ok(
    "CREATE TABLE decimals AS SELECT i::INTEGER AS id,"
    " CAST(n9::DECIMAL(18,0) * 0.01 AS DECIMAL(9,2)) AS d9_2,"
    " CAST(n15::DECIMAL(18,0) * 0.01 AS DECIMAL(15,2)) AS d15_2,"
    " CAST(n18::DECIMAL(18,0) * 0.0001 AS DECIMAL(18,4)) AS d18_4,"
    " CAST(n18::DECIMAL(18,0) * 0.000000000001 AS DECIMAL(18,12)) AS d18_12"
    " FROM (SELECT i,"
    " CASE i WHEN 0 THEN 47959521 WHEN 1 THEN -455579121 ELSE " +
    random_integer(9, "1") + " END AS n9, " + random_integer(15, "2") + " AS n15, " +
    random_integer(18, "3") + " AS n18 FROM range(4096) t(i));");
  // DECIMAL(38, s) at scales on both sides of 22, the last power of ten a DOUBLE holds exactly.
  // The integers have up to 38 digits; `small` ones stay below 2^53.
  std::string const digits =
    "(SELECT i, CASE WHEN i % 2 = 0 THEN '' ELSE '-' END AS sg,"
    " lpad(((hash(i) >> 1)::BIGINT::HUGEINT *"
    " (hash(i + 77777) >> (2 + (i % 60)))::BIGINT::HUGEINT)::VARCHAR, 38, '0') AS dg,"
    " lpad((hash(i + 5) % 9007199254740992)::VARCHAR, 38, '0') AS small FROM range(4096) t(i))";
  std::string wide_columns = "i::INTEGER AS id";
  for (auto const* scale : {"10", "22", "23", "24", "25", "30", "38"}) {
    for (auto const* source : {"dg", "small"}) {
      wide_columns += std::string(", CAST(sg || '0' || left(") + source + ", 38 - " + scale +
                      ") || '.' || right(" + source + ", " + scale + ") AS DECIMAL(38," + scale +
                      ")) AS " + source + "_" + scale;
    }
  }
  auto const wide = write_parquet("wide.parquet", "SELECT " + wide_columns + " FROM " + digits);
  // DuckDB binds a DECIMAL modulo that needs more than 38 digits as a DOUBLE modulo of two casts.
  auto const modulo = write_parquet(
    "modulo.parquet",
    "SELECT * FROM (VALUES (1, 7::DECIMAL(38,0), 2::DECIMAL(38,30)),"
    " (2, 7::DECIMAL(38,0), 2.5::DECIMAL(38,30)), (3, -9::DECIMAL(38,0), 4::DECIMAL(38,30)),"
    " (4, 1234567890123456789::DECIMAL(38,0), 0.000000000000000000000000000003),"
    " (5, NULL, 2::DECIMAL(38,30))) v(id, w, x)");
  start_gpu();

  expect_result_matches_cpu(
    "SELECT id, CAST(d9_2 AS FLOAT), CAST(d9_2 AS DOUBLE), CAST(d15_2 AS FLOAT),"
    " CAST(d15_2 AS DOUBLE) FROM decimals;",
    execution_path::gpu);
  expect_result_matches_cpu(
    "SELECT id, CAST(d18_4 AS FLOAT), CAST(d18_4 AS DOUBLE), CAST(d18_12 AS FLOAT),"
    " CAST(d18_12 AS DOUBLE) FROM decimals;",
    execution_path::gpu);
  for (auto const* scale : {"10", "22", "23", "24", "25", "30", "38"}) {
    CAPTURE(scale);
    expect_result_matches_cpu(std::string("SELECT id, CAST(dg_") + scale +
                                " AS DOUBLE), CAST(small_" + scale + " AS DOUBLE), CAST(dg_" +
                                scale + " AS FLOAT), CAST(small_" + scale + " AS FLOAT) FROM " +
                                wide + ";",
                              execution_path::gpu);
  }
  expect_result_matches_cpu("SELECT id, w % x FROM " + modulo + ";", execution_path::gpu);
}

TEST_CASE_METHOD(NvrtcCastFixture,
                 "nvrtc_jit casts a FLOAT or DOUBLE to the DECIMAL DuckDB rounds it to",
                 "[integration][gpu_execution][nvrtc_jit][cast][sql_errors]")
{
  run_ok(
    "CREATE TABLE ties AS SELECT id, d, d::FLOAT AS f FROM (VALUES"
    " (0, 0.5::DOUBLE), (1, 1.5), (2, 2.5), (3, 2.7), (4, -1.5), (5, -2.7), (6, 3.5),"
    " (7, 99.995), (8, -0.5), (9, -1003.0090270812437), (10, NULL)) v(id, d);");
  // 999999999.5 rounds to ten digits; the last row is the largest DOUBLE below 10^38.
  run_ok(
    "CREATE TABLE limits AS SELECT * FROM (VALUES (0, 999999999.4::DOUBLE),"
    " (1, 999999999.5), (2, -999999999.5), (3, 1e9), (4, 9.99999999999999789e37),"
    " (5, 1e38), (6, 'nan'::DOUBLE), (7, 'inf'::DOUBLE)) v(id, d);");
  start_gpu();

  expect_result_matches_cpu(
    "SELECT id, CAST(d AS DECIMAL(9,0)), CAST(d AS DECIMAL(18,2)), CAST(f AS DECIMAL(9,2)) FROM"
    " ties;",
    execution_path::gpu);
  // 10^25 is not exact in a DOUBLE, and the multiplier is the double nearest to it.
  expect_result_matches_cpu(
    "SELECT id, CAST(d AS DECIMAL(38,25)), CAST(f AS DECIMAL(38,25)) FROM ties;",
    execution_path::gpu);

  expect_result_matches_cpu(
    "SELECT id, TRY_CAST(d AS DECIMAL(9,0)), TRY_CAST(d AS DECIMAL(38,0)) FROM limits;",
    execution_path::gpu);
  expect_result_matches_cpu("SELECT id, CAST(d AS DECIMAL(9,0)) FROM limits WHERE id = 0;",
                            execution_path::gpu);
  expect_error_matches_cpu("SELECT id, CAST(d AS DECIMAL(9,0)) FROM limits WHERE id <= 1;",
                           execution_path::cpu_replay);
}

TEST_CASE_METHOD(NvrtcCastFixture,
                 "nvrtc_jit casts a FLOAT or DOUBLE to HUGEINT as DuckDB casts to an integer",
                 "[integration][gpu_execution][nvrtc_jit][cast][hugeint][sql_errors]")
{
  // Rows 0-6 are ties and fractions, rows 7-12 have 39 digits, and rows 13-16 do not fit.
  run_ok(
    "CREATE TABLE reals AS SELECT id, d, d::FLOAT AS f FROM (VALUES"
    " (0, 0.5::DOUBLE), (1, 1.5), (2, 2.5), (3, 2.7), (4, 3.5), (5, -1.5), (6, -2.7),"
    " (7, 1e38), (8, 1.0000000000000002e38), (9, 1.5e38), (10, -1.5e38), (11, 1.7e38),"
    " (12, -1.7e38), (13, 1.8e38), (14, -1.8e38), (15, 'inf'::DOUBLE), (16, 'nan'::DOUBLE),"
    " (17, NULL)) v(id, d);");
  start_gpu();

  expect_result_matches_cpu(
    "SELECT id, CAST(d AS HUGEINT), CAST(f AS HUGEINT) FROM reals WHERE id <= 12;",
    execution_path::gpu);
  expect_result_matches_cpu("SELECT id, TRY_CAST(d AS HUGEINT), TRY_CAST(f AS HUGEINT) FROM reals;",
                            execution_path::gpu);
  expect_error_matches_cpu("SELECT id, CAST(d AS HUGEINT) FROM reals WHERE id <= 13;",
                           execution_path::cpu_replay);
}

TEST_CASE_METHOD(NvrtcCastFixture,
                 "nvrtc_jit fails a timestamp cast that rounds past DuckDB's timestamp range",
                 "[integration][gpu_execution][nvrtc_jit][cast][timestamp_bounds][sql_errors]")
{
  // 294247-01-10 04:00:54.775806 is DuckDB's last timestamp. Rows 0, 1 and 3 round up to a second
  // that has no microsecond timestamp, and row 0 does so for milliseconds too.
  run_ok(
    "CREATE TABLE stamps AS SELECT * FROM (VALUES"
    " (0, TIMESTAMP '294247-01-10 04:00:54.775806'),"
    " (1, TIMESTAMP '294247-01-10 04:00:54.5'),"
    " (2, TIMESTAMP '294247-01-10 04:00:54.499999'),"
    " (3, TIMESTAMP '294247-01-10 04:00:54.775499'),"
    " (4, TIMESTAMP '2024-03-15 12:34:56.5'),"
    " (5, TIMESTAMP '1969-12-31 23:59:59.6'),"
    " (6, TIMESTAMP '2024-03-15 12:34:56.499999'),"
    " (7, TIMESTAMP '2024-03-15 12:34:56.0005'),"
    " (8, 'infinity'::TIMESTAMP), (9, '-infinity'::TIMESTAMP), (10, NULL)) v(id, ts);");
  start_gpu();

  expect_result_matches_cpu(
    "SELECT id, TRY_CAST(ts AS TIMESTAMP_S), TRY_CAST(ts AS TIMESTAMP_MS) FROM stamps;",
    execution_path::gpu);
  expect_result_matches_cpu(
    "SELECT id, CAST(ts AS TIMESTAMP_S), CAST(ts AS TIMESTAMP_MS) FROM stamps WHERE id >= 4;",
    execution_path::gpu);
  expect_result_matches_cpu("SELECT id, CAST(ts AS TIMESTAMP_MS) FROM stamps WHERE id >= 1;",
                            execution_path::gpu);
  expect_error_matches_cpu("SELECT id, CAST(ts AS TIMESTAMP_S) FROM stamps;",
                           execution_path::cpu_replay);
  expect_error_matches_cpu("SELECT id, CAST(ts AS TIMESTAMP_MS) FROM stamps;",
                           execution_path::cpu_replay);
}

TEST_CASE_METHOD(NvrtcCastFixture,
                 "nvrtc_jit casts TIMESTAMP_NS and truncates infinite timestamps like DuckDB",
                 "[integration][gpu_execution][nvrtc_jit][cast][timestamp_ns][date_trunc]")
{
  // DuckDB takes the date of a TIMESTAMP_NS from its value rounded to microseconds, so rows 1, 2
  // and 4 fall on the day after the one their nanoseconds are in.
  run_ok(
    "CREATE TABLE stamps AS SELECT id, make_timestamp_ns(ns) AS ns, make_timestamp(ns // 1000) AS"
    " us, DATE '2020-01-01' + id AS d FROM (VALUES"
    " (0, 86399999999499), (1, 86399999999500), (2, -499), (3, -500), (4, -86400000000499),"
    " (5, -86400000000500), (6, 1700000000123456789), (7, 499500), (8, -499500)) v(id, ns)"
    " UNION ALL SELECT 9, 'infinity'::TIMESTAMP_NS, 'infinity'::TIMESTAMP, 'infinity'::DATE"
    " UNION ALL SELECT 10, '-infinity'::TIMESTAMP_NS, '-infinity'::TIMESTAMP, '-infinity'::DATE"
    " UNION ALL SELECT 11, NULL, NULL, NULL;");
  start_gpu();

  expect_result_matches_cpu(
    "SELECT id, CAST(ns AS DATE), CAST(ns AS TIMESTAMP), CAST(ns AS TIMESTAMP_MS) FROM stamps;",
    execution_path::gpu);
  // An infinite timestamp truncates to itself.
  expect_result_matches_cpu(
    "SELECT id, date_trunc('day', us), date_trunc('hour', us), date_trunc('second', us),"
    " date_trunc('hour', ns), date_trunc('day', d) FROM stamps;",
    execution_path::gpu);
  // DuckDB has no cast from TIMESTAMP_NS to TIMESTAMP_S.
  expect_error_matches_cpu("SELECT id, CAST(ns AS TIMESTAMP_S) FROM stamps;",
                           execution_path::plan_time_fallback);
  expect_result_matches_cpu("SELECT id, TRY_CAST(ns AS TIMESTAMP_S) FROM stamps;",
                            execution_path::plan_time_fallback);
}
