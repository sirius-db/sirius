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
 * @file test_gpu_result_types.cpp
 * @brief A GPU result has the column types, and with them the column count, of DuckDB's CPU result.
 *
 * The SQL tests in test/sql/gpu compare printed values, so a SUM that came back BIGINT in place of
 * HUGEINT, or a DECIMAL of another width, would pass there. These cases keep the type comparison
 * for the type-sensitive queries of those files: sums, averages, casts, decimals, HUGEINT,
 * temporal extraction, timestamp precision casts and date_trunc. Values are not compared here.
 */

#include <catch.hpp>
#include <duckdb.hpp>
#include <utils/dynamic_filter_test_utils.hpp>
#include <utils/expression_evaluator_strategies.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>

#include <cstddef>
#include <string>
#include <vector>

using ResultTypesFixture = sirius::test::GpuExecutionFixture;

namespace {

std::vector<std::string> type_names(duckdb::QueryResult& result)
{
  std::vector<std::string> names;
  for (auto const& type : result.GetTypes()) {
    names.push_back(type.ToString());
  }
  return names;
}

/// Requires that @p query runs on the GPU and returns the column types of DuckDB's CPU result.
/// Returns the names of those types.
std::vector<std::string> require_cpu_result_types(ResultTypesFixture& fx, std::string const& query)
{
  INFO(query);
  auto gpu = fx.run_on_path(query, sirius::test::execution_path::gpu);
  REQUIRE_FALSE(gpu->HasError());
  fx.run_ok("SET gpu_execution = false;");
  auto cpu = fx.con->Query(query);
  fx.run_ok("SET gpu_execution = true;");
  REQUIRE(cpu);
  REQUIRE_FALSE(cpu->HasError());
  auto gpu_types = type_names(*gpu);
  REQUIRE(gpu_types == type_names(*cpu));
  return gpu_types;
}

}  // namespace

TEST_CASE_METHOD(ResultTypesFixture,
                 "result types - SUM and AVG over integer columns",
                 "[integration][gpu_execution][result_types]")
{
  run_ok(
    "CREATE TABLE big AS SELECT 4000000000000000000::BIGINT AS x, (i % 2)::INTEGER AS g "
    "FROM range(10) t(i);");
  run_ok(
    "CREATE TABLE narrow AS SELECT (i % 4)::INTEGER g, (2147483647 - i)::INTEGER i32, "
    "(-2147483648 + i)::INTEGER n32, (32767 - (i % 7))::SMALLINT i16, "
    "(-128 + (i % 5))::TINYINT i8, (4294967295 - i)::UINTEGER u32, "
    "(65535 - i % 3)::USMALLINT u16 FROM range(5000) t(i);");
  // DuckDB proves these sums fit INT64 and plans sum_no_overflow; the type is HUGEINT all the same.
  run_ok(
    "CREATE TABLE small AS SELECT (i % 7)::INTEGER g, (i % 1000)::BIGINT x, "
    "(i % 1000)::INTEGER y FROM range(100000) t(i);");
  run_ok(
    "CREATE TABLE wide_sum AS SELECT * FROM (VALUES (0, 9223372036854775807::BIGINT), "
    "(0, 1::BIGINT), (1, -9223372036854775807::BIGINT), (1, -2::BIGINT)) t(g, x);");
  run_ok("CHECKPOINT;");

  for (auto const* query : {
         "SELECT g, SUM(x), AVG(x) FROM big GROUP BY g;",
         "SELECT g, SUM(i32), SUM(i16), SUM(u32) FROM narrow GROUP BY g;",
         "SELECT SUM(i32) a, SUM(n32) b, SUM(i16) c, SUM(i8) d, SUM(u32) e, SUM(u16) f FROM "
         "narrow;",
         "SELECT g, AVG(i32) a, AVG(n32) b, AVG(i16) c, AVG(i8) d, AVG(u32) e FROM narrow "
         "GROUP BY g;",
         "SELECT g, SUM(x), AVG(x) FROM small GROUP BY g;",
       }) {
    require_cpu_result_types(*this, query);
  }
  // A total one past INT64_MAX and one past INT64_MIN.
  auto const types =
    require_cpu_result_types(*this, "SELECT g, SUM(x) s FROM wide_sum GROUP BY g ORDER BY g;");
  REQUIRE(types == std::vector<std::string>{"INTEGER", "HUGEINT"});
}

TEST_CASE_METHOD(ResultTypesFixture,
                 "result types - expressions and aggregates over HUGEINT sums",
                 "[integration][gpu_execution][result_types]")
{
  // Groups 0-2 sum to 4e19 and group 3 to -4e19, all past BIGINT; y and u stay small.
  run_ok(
    "CREATE TABLE h AS SELECT (i % 4)::INTEGER k, "
    "CASE WHEN i % 4 = 3 THEN -4000000000000000000 ELSE 4000000000000000000 END::BIGINT x, "
    "(i % 7)::BIGINT y, (i % 5)::UBIGINT * 4000000000000000000::UBIGINT u "
    "FROM range(40) t(i);");
  run_ok("CHECKPOINT;");
  std::string const sums = "(SELECT k, SUM(x) s, SUM(y) t FROM h GROUP BY k)";

  for (auto const& query : {
         std::string{"SELECT k, SUM(x) + SUM(y) a, SUM(x) - SUM(y) b FROM h GROUP BY k;"},
         "SELECT k, COALESCE(s, 0) c, CASE WHEN s > 0 THEN s ELSE t END e FROM " + sums + ";",
         // DuckDB casts the sum to DECIMAL(38, s) to meet a decimal.
         "SELECT k, s * 1.5 m FROM " + sums + ";",
         "SELECT s FROM " + sums + " UNION ALL SELECT 1.5;",
         "SELECT k, t::BIGINT a, t::INTEGER b, t::DECIMAL(10, 2) c FROM " + sums + ";",
         "SELECT MIN(s), MAX(s), COUNT(DISTINCT s), SUM(s) FROM " + sums + ";",
         std::string{"SELECT k, SUM(u) s FROM h GROUP BY k;"},
       }) {
    require_cpu_result_types(*this, query);
  }
}

TEST_CASE_METHOD(ResultTypesFixture,
                 "result types - UBIGINT alone and widened to HUGEINT beside signed operands",
                 "[integration][gpu_execution][result_types]")
{
  run_ok("CREATE TABLE u (id INTEGER, k UBIGINT);");
  run_ok(
    "INSERT INTO u VALUES (1,0),(2,9223372036854775807),"
    "(3,9223372036854775808),(4,9223372036854775809),"
    "(5,18446744073709551615),(6,NULL),(7,0),"
    "(8,4294967295),(9,4294967296);");
  run_ok("CHECKPOINT;");

  for (auto const* query : {
         "SELECT k % 3::INTEGER,COUNT(*) FROM u GROUP BY k % 3::INTEGER",
         "SELECT id,CASE WHEN id=1 THEN -1::BIGINT ELSE k END FROM u",
         "SELECT id,TRY_CAST(k AS HUGEINT) FROM u",
         "SELECT id,k,k % 3::UBIGINT,k > 9223372036854775807::UBIGINT FROM u",
       }) {
    require_cpu_result_types(*this, query);
  }
}

TEST_CASE_METHOD(ResultTypesFixture,
                 "result types - SUM and AVG over DECIMAL columns",
                 "[integration][gpu_execution][result_types]")
{
  // The sums over d32 and d64 exceed the 32-bit and 64-bit storage of their inputs.
  run_ok(
    "CREATE TABLE d32 AS SELECT (i % 3)::INTEGER g, (99999.99 - (i % 7))::DECIMAL(7,2) v "
    "FROM range(60000) r(i);");
  run_ok(
    "CREATE TABLE d64 AS SELECT (i % 2)::INTEGER g, "
    "(9000000000000000.00 - i)::DECIMAL(18,2) v FROM range(40) r(i);");
  run_ok(
    "CREATE TABLE mixed AS SELECT (i % 3)::INTEGER g, (i % 100)::DECIMAL(15,2) narrow, "
    "9999999999999999.99::DECIMAL(18,2) wide FROM range(30) r(i);");
  // v - w is DECIMAL(19,4) and v::DECIMAL(38,0) * scale is DECIMAL(38,0): computed 128-bit inputs.
  run_ok(
    "CREATE TABLE near8 AS SELECT 0::INTEGER g, 99999999999999.9999::DECIMAL(18,4) v, "
    "-99999999999999.9999::DECIMAL(18,4) w FROM range(8) r(i);");
  run_ok(
    "CREATE TABLE beyond AS SELECT (i % 2)::INTEGER g, (100000000000000000 + i)::DECIMAL(18,0) v, "
    "1000000000000::DECIMAL(18,0) scale FROM range(8) r(i);");
  run_ok(
    "CREATE TABLE eqn AS SELECT (i % 4)::INTEGER g, "
    "CASE WHEN i % 4 = 3 OR i % 5 = 0 THEN NULL ELSE 626554.3479 END::DECIMAL(18,4) v "
    "FROM range(40) r(i);");
  run_ok("CHECKPOINT;");

  for (auto const* query : {
         "SELECT g, sum(v) s, avg(v) a, count(v) c FROM d32 GROUP BY g;",
         "SELECT avg(v) a, sum(v) s FROM d32;",
         "SELECT g, sum(v) s, avg(v) a FROM d64 GROUP BY g;",
         "SELECT g, sum(narrow) sn, min(narrow) mn, sum(wide) sw, max(wide) mw, "
         "sum(narrow * 2) se FROM mixed GROUP BY g ORDER BY g;",
         "SELECT g, sum(v - w) s, min(v - w) mn FROM near8 GROUP BY g ORDER BY g;",
         "SELECT g, sum(v::DECIMAL(38,0) * scale) s, max(v::DECIMAL(38,0) * scale) mx FROM beyond "
         "GROUP BY g ORDER BY g;",
         "SELECT a FROM (SELECT g, avg(v) a FROM eqn GROUP BY g) GROUP BY a;",
       }) {
    require_cpu_result_types(*this, query);
  }
}

TEST_CASE_METHOD(ResultTypesFixture,
                 "result types - DECIMAL to integer casts",
                 "[integration][gpu_execution][result_types]")
{
  run_ok(
    "CREATE TABLE dec_cast AS SELECT id, v::DECIMAL(9,2) AS d9, v::DECIMAL(18,2) AS d18 "
    "FROM (VALUES (1,1.49), (2,1.50), (3,1.51), (4,-1.49), (5,-1.50), (6,-1.51), "
    "(7,0.49), (8,0.50), (9,-0.49), (10,-0.50), (11,NULL), (12,0.00)) t(id,v);");
  run_ok("CHECKPOINT;");

  for (auto const* target : {"TINYINT", "BIGINT", "HUGEINT"}) {
    require_cpu_result_types(*this,
                             "SELECT id, CAST(d9 AS " + std::string(target) + ") FROM dec_cast;");
  }
  for (auto const* target : {"UTINYINT", "UBIGINT", "UHUGEINT"}) {
    require_cpu_result_types(
      *this, "SELECT id, TRY_CAST(d18 AS " + std::string(target) + ") FROM dec_cast;");
  }
  require_cpu_result_types(*this,
                           "SELECT d18::INTEGER k, SUM(d9::BIGINT) FROM dec_cast GROUP BY k;");
}

TEST_CASE_METHOD(ResultTypesFixture,
                 "result types - integer to VARCHAR casts and checked division",
                 "[integration][gpu_execution][result_types]")
{
  run_ok(
    "CREATE TABLE integer_strings(id INTEGER, category INTEGER, s8 TINYINT, s16 SMALLINT, "
    "s64 BIGINT, u8 UTINYINT, u16 USMALLINT, u32 UINTEGER, u64 UBIGINT)");
  run_ok(
    "INSERT INTO integer_strings VALUES "
    "(50,1,-128,-32768,-9223372036854775808,0,0,0,0),"
    "(51,9,127,32767,9223372036854775807,255,65535,4294967295,18446744073709551615),"
    "(54,NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL)");
  run_ok(
    "CREATE TABLE div_t AS SELECT id::INTEGER id, a::BIGINT a, b::BIGINT b FROM (VALUES "
    "(0, 12, 3), (1, -12, 5), (2, 7, -3), (3, NULL, 0), (4, 9, NULL), (5, 0, -1)) t(id, a, b);");
  run_ok("CHECKPOINT;");

  require_cpu_result_types(
    *this,
    "SELECT id::VARCHAR, category::VARCHAR, s8::VARCHAR, s16::VARCHAR, "
    "s64::VARCHAR, u8::VARCHAR, u16::VARCHAR, u32::VARCHAR, u64::VARCHAR FROM integer_strings");
  for (auto const* type : {"TINYINT", "HUGEINT", "FLOAT"}) {
    auto const a = "a::" + std::string(type);
    auto const b = "b::" + std::string(type);
    require_cpu_result_types(
      *this, "SELECT id, " + a + " // " + b + " q, " + a + " % " + b + " r FROM div_t");
  }
  for (auto const* type : {"DECIMAL(9,2)", "DECIMAL(38,2)"}) {
    require_cpu_result_types(
      *this, "SELECT id, a::" + std::string(type) + " % b::" + type + " r FROM div_t");
  }
}

TEST_CASE_METHOD(ResultTypesFixture,
                 "result types - round, abs and unary minus keep the input type",
                 "[integration][gpu_execution][result_types]")
{
  run_ok(
    "CREATE TABLE round_t AS SELECT id, d, TRY_CAST(d AS FLOAT) AS f FROM ("
    " SELECT row_number() OVER () AS id, d FROM (VALUES"
    " (2.675::DOUBLE), (-2.675), (0.5), (123456.789), (NULL)) v(d));");
  run_ok(
    "CREATE TABLE abs_t AS SELECT id, CAST((id % 200) - 100 AS TINYINT) AS i8,"
    " CAST(((id * 7919) % 200000 - 100000) / 100.0 AS DECIMAL(9, 2)) AS dec9,"
    " CAST(((id * 7919) % 200000 - 100000) / 100.0 AS DECIMAL(18, 4)) AS dec18"
    " FROM range(1, 201) t(id);");
  run_ok(
    "CREATE TABLE abs_max AS SELECT * FROM (VALUES (CAST(255 AS UTINYINT), CAST(65535 AS "
    "USMALLINT),"
    " CAST(4294967295 AS UINTEGER), CAST(18446744073709551615 AS UBIGINT)),"
    " (NULL, NULL, NULL, NULL)) v(u8, u16, u32, u64);");
  run_ok(
    "CREATE TABLE neg_t AS SELECT id, t::TINYINT AS t, s::SMALLINT AS s, i::INTEGER AS i,"
    " b::BIGINT AS b, f::FLOAT AS f, d::DOUBLE AS d,"
    " d9::DECIMAL(9, 2) AS d9, d18::DECIMAL(18, 4) AS d18, k::INTEGER AS k FROM ("
    " SELECT * FROM (VALUES"
    " (1, 5, 300, 7, -5, 2.5, 2.5, 1234.56, 12345678901234.5678, 3),"
    " (2, -7, -300, -3, 9, '-0.0', '-0.0', -0.01, -0.0001, -4),"
    " (3, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL)"
    ") v(id, t, s, i, b, f, d, d9, d18, k)"
    " UNION ALL SELECT 100 + n, n % 100 - 50, n % 20000 - 10000, n * 7919 % 100003 - 50000,"
    " n * 104729 - 2000000, n / 7.0 - 300, n / 3.0 - 1000,"
    " (n * 13 % 200001 - 100000) * 0.01, (n * 104729 - 2000000) * 0.0001, n % 7 - 3"
    " FROM range(50) r(n));");
  run_ok("CHECKPOINT;");

  for (auto const* column : {"d", "f"}) {
    require_cpu_result_types(*this,
                             std::string("SELECT id, round(") + column + ", 2) AS r FROM round_t");
  }
  // DECIMAL128 columns of a native table do not scan on the GPU, so that width comes from a cast.
  for (auto const* column : {"i8", "dec9", "CAST(dec18 AS DECIMAL(38, 4))"}) {
    require_cpu_result_types(*this, std::string("SELECT id, abs(") + column + ") AS a FROM abs_t");
  }
  require_cpu_result_types(*this, "SELECT abs(u8), abs(u16), abs(u32), abs(u64) FROM abs_max");
  for (auto const* column : {"t", "f", "d9"}) {
    require_cpu_result_types(*this, std::string("SELECT id, -") + column + " AS n FROM neg_t");
  }
  require_cpu_result_types(
    *this, "SELECT id, -(i * k) AS a, - -i AS b, -(-d18) AS c, -d9 + d9 AS z FROM neg_t");
  require_cpu_result_types(
    *this,
    "SELECT sum(-i), sum(-b), sum(-d18), min(-d), max(-s), count(-t) FROM neg_t WHERE id >= 100");
}

TEST_CASE_METHOD(
  ResultTypesFixture,
  "result types - millisecond and microsecond extraction is BIGINT in every precision",
  "[integration][gpu_execution][result_types]")
{
  auto const type     = GENERATE("TIMESTAMP_S", "TIMESTAMP_MS", "TIMESTAMP", "TIMESTAMP_NS");
  auto const strategy = GENERATE(sirius::test::each_expression_evaluator_strategy());
  CAPTURE(type, strategy);
  run_ok(std::string("CREATE TABLE timestamps (id BIGINT, t ") + type + ")");
  run_ok(
    "INSERT INTO timestamps VALUES (0, '1970-01-01 00:00:23.040000'), "
    "(1, '1969-12-31 23:59:59.999999'), (2, '2000-02-29 12:34:59.999999'), (3, 'infinity'), "
    "(4, NULL)");
  run_ok("CHECKPOINT");
  sirius::test::scoped_expression_evaluator_strategy strategy_guard{*con, strategy};

  // A wrong integer width prints the same values, so test/sql/gpu/timestamp_extraction.test
  // cannot see it in any of the four precisions.
  for (auto const* query : {
         "SELECT id, millisecond(t), microsecond(t) FROM timestamps",
         "SELECT id, millisecond(CASE WHEN id % 2 = 0 THEN t ELSE NULL END), "
         "microsecond(CASE WHEN id % 2 = 1 THEN t ELSE NULL END) FROM timestamps",
         "SELECT id, millisecond(t) * 1000 + microsecond(t), microsecond(t) + 1 FROM timestamps",
         "SELECT id, millisecond(t), microsecond(t) FROM timestamps "
         "WHERE millisecond(t) >= 23000 AND microsecond(t) < 59999999",
       }) {
    auto const types = require_cpu_result_types(*this, query);
    REQUIRE(types == std::vector<std::string>(types.size(), "BIGINT"));
  }
}

TEST_CASE_METHOD(ResultTypesFixture,
                 "result types - date and timestamp extraction is BIGINT",
                 "[integration][gpu_execution][result_types]")
{
  auto const strategy = GENERATE(sirius::test::each_expression_evaluator_strategy());
  CAPTURE(strategy);
  run_ok("CREATE TABLE timestamps (id BIGINT, d DATE, t TIMESTAMP)");
  run_ok(
    "INSERT INTO timestamps VALUES "
    "(0, '1994-12-31', '1994-01-01 00:00:00'), "
    "(1, '1995-01-01', '1995-02-02 01:01:01'), "
    "(2, '1996-12-31', '1996-03-03 02:02:02'), "
    "(3, '1997-01-01', '1997-04-04 03:03:03'), "
    "(4, NULL, NULL)");
  run_ok("CHECKPOINT");
  sirius::test::scoped_expression_evaluator_strategy strategy_guard{*con, strategy};

  // Issue #2292: the extracted column must be BIGINT before it reaches the BETWEEN comparisons or
  // the CASE branch, not just at the result boundary.
  for (auto const* query : {
         "SELECT id, CASE WHEN extract(year FROM d) BETWEEN 1995 AND 1996 "
         "THEN extract(year FROM d) ELSE NULL END FROM timestamps",
         "SELECT id, CASE WHEN id BETWEEN 1 AND 2 THEN extract(year FROM d) ELSE NULL END "
         "FROM timestamps",
         "SELECT id, extract(hour FROM t) FROM timestamps WHERE extract(hour FROM t) BETWEEN 1 AND "
         "2",
       }) {
    auto const types = require_cpu_result_types(*this, query);
    REQUIRE(types == std::vector<std::string>(types.size(), "BIGINT"));
  }
}

TEST_CASE_METHOD(ResultTypesFixture,
                 "result types - a timestamp cast returns the target precision",
                 "[integration][gpu_execution][result_types]")
{
  // A widened timestamp prints the same text in every precision, so
  // test/sql/gpu/timestamp_extraction.test cannot see a result of the wrong precision.
  std::vector<std::string> const precisions = {
    "TIMESTAMP_S", "TIMESTAMP_MS", "TIMESTAMP", "TIMESTAMP_NS"};
  auto const source   = static_cast<size_t>(GENERATE(0, 1, 2, 3));
  auto const strategy = GENERATE("materialize", "ast_interpret", "ast_jit");
  CAPTURE(precisions[source], strategy);
  run_ok("CREATE TABLE timestamps (id BIGINT, t " + precisions[source] + ")");
  run_ok(
    "INSERT INTO timestamps VALUES (0, '1970-01-01 00:00:00'), (1, '2024-03-10 01:02:03.123456'), "
    "(2, '1700-01-01 12:34:56.789'), (3, 'infinity'), (4, NULL)");
  run_ok("CHECKPOINT");
  run_ok(std::string("SET expression_evaluator_strategy = '") + strategy + "'");

  // Every finer precision, and the rounding cast from nanoseconds to microseconds.
  std::vector<std::string> targets(precisions.begin() + static_cast<std::ptrdiff_t>(source) + 1,
                                   precisions.end());
  if (targets.empty()) { targets.push_back("TIMESTAMP"); }
  for (auto const& target : targets) {
    for (std::string const cast : {"CAST", "TRY_CAST"}) {
      auto const types = require_cpu_result_types(
        *this, "SELECT id, " + cast + "(t AS " + target + ") FROM timestamps");
      REQUIRE(types == std::vector<std::string>{"BIGINT", target});
    }
  }
}

TEST_CASE_METHOD(ResultTypesFixture,
                 "result types - a parent of date_trunc on DATE has DuckDB's timestamp type",
                 "[integration][gpu_execution][result_types]")
{
  // The CASE and COALESCE parents of test/sql/gpu/expression_fallback.test: date_trunc on a DATE
  // is a TIMESTAMP, beside a TIMESTAMP or a TIMESTAMP_MS branch.
  run_ok("CREATE TABLE trunc_t(k INTEGER, d DATE, ts TIMESTAMP, ts_ms TIMESTAMP_MS);");
  run_ok(
    "INSERT INTO trunc_t VALUES"
    " (1, DATE '2024-06-15', TIMESTAMP '2024-06-15 12:34:56.123456',"
    "  TIMESTAMP_MS '2024-06-16 01:02:03.456'),"
    " (2, DATE '1969-12-31', NULL, TIMESTAMP_MS '1970-01-01 00:00:00.001'),"
    " (3, NULL, TIMESTAMP '2020-01-01 12:30:45', NULL);");
  run_ok("CHECKPOINT;");
  for (auto const* unit : {"day", "hour", "minute", "second", "millisecond", "microsecond"}) {
    auto const trunc = std::string("date_trunc('") + unit + "', d)";
    for (auto const& query :
         {"SELECT k, CASE WHEN k % 2 = 0 THEN " + trunc + " ELSE ts END FROM trunc_t;",
          "SELECT k, CASE WHEN k > 2 THEN " + trunc + " ELSE ts_ms END FROM trunc_t;",
          "SELECT k, coalesce(" + trunc + ", ts) FROM trunc_t;"}) {
      require_cpu_result_types(*this, query);
    }
  }
  // Fuzz finding 022-gpu_internal_error-e13f6ef8: a DATE THEN beside TIMESTAMP_MS branches.
  require_cpu_result_types(
    *this,
    "SELECT k, CASE WHEN ts IS NULL THEN date_trunc('day', d) WHEN k = 1 THEN ts_ms"
    " ELSE CAST(TIMESTAMP '1991-09-07 09:07:46.337000' AS TIMESTAMP_MS) END FROM trunc_t;");
}

TEST_CASE_METHOD(
  ResultTypesFixture,
  "result types - an ARRAY column through TOP-N, with rows and with every row pruned",
  "[integration][gpu_execution][result_types]")
{
  // The TOP-N case of test/sql/gpu/array.test. A label there compares a hash of the cells, so a
  // result without rows checks neither the types nor the number of columns.
  run_ok("CREATE TABLE arr_prune_topn (id INTEGER, a INTEGER[3]);");
  run_ok("INSERT INTO arr_prune_topn SELECT i, [i, i + 1, i + 2] FROM range(3000) t(i);");
  run_ok("CHECKPOINT;");
  // The false filter must reach the scan: without this, DuckDB folds it into an empty result.
  sirius::test::disabled_optimizers_guard guard(*con, "statistics_propagation");
  for (auto const* query :
       {"SELECT id, a FROM arr_prune_topn ORDER BY id LIMIT 5;",
        "SELECT id, a FROM arr_prune_topn WHERE id >= 1000000 ORDER BY id LIMIT 5;"}) {
    auto const types = require_cpu_result_types(*this, query);
    REQUIRE(types == std::vector<std::string>{"INTEGER", "INTEGER[3]"});
  }
}

TEST_CASE_METHOD(ResultTypesFixture,
                 "result types - a whole-partition window over no rows keeps its columns",
                 "[integration][gpu_execution][result_types]")
{
  // "empty whole-partition SQL windows return zero rows" of test/sql/gpu/window.test, on the
  // columns of its table w that the query reads.
  run_ok(
    "CREATE TABLE w AS SELECT i::INTEGER id, "
    "CASE WHEN i%5=0 OR i%7=3 THEN NULL ELSE (i%17)::INTEGER END v, "
    "CASE WHEN i%5=0 THEN NULL ELSE (i%13*0.25)::DECIMAL(18,2) END d FROM range(3000) r(i);");
  run_ok("CHECKPOINT;");
  sirius::test::disabled_optimizers_guard guard(*con, "window_self_join");
  run_ok("SET hash_partition_bytes = 1024;");
  auto const types = require_cpu_result_types(
    *this, "SELECT id, sum(v) OVER (), avg(d) OVER () FROM w WHERE id < 0;");
  REQUIRE(types == std::vector<std::string>{"INTEGER", "HUGEINT", "DOUBLE"});
  auto const extrema = require_cpu_result_types(*this,
                                                "SELECT count(*) OVER (), count(v) OVER (), min(v) "
                                                "OVER (), max(v) OVER () FROM w WHERE id < 0;");
  REQUIRE(extrema == std::vector<std::string>{"BIGINT", "BIGINT", "INTEGER", "INTEGER"});
}

TEST_CASE_METHOD(ResultTypesFixture,
                 "result types - a result without rows has the column types of the CPU result",
                 "[integration][gpu_execution][result_types]")
{
  // The shapes in which the SQL files return no rows: an aggregate, a join, a cross product, a
  // sort and a DISTINCT over an empty table or a filter that keeps nothing.
  run_ok("CREATE TABLE some_t (g INTEGER, v BIGINT, s VARCHAR, d DECIMAL(18,2));");
  run_ok("INSERT INTO some_t SELECT i % 7, i, 'k' || (i % 5), i * 0.25 FROM range(3000) r(i);");
  run_ok("CREATE TABLE empty_t (g INTEGER, v BIGINT, s VARCHAR, d DECIMAL(18,2));");
  run_ok("CHECKPOINT;");
  // A filter that keeps nothing must reach the scan: DuckDB folds it into an empty result.
  sirius::test::disabled_optimizers_guard guard(*con, "statistics_propagation");
  for (auto const* query : {
         "SELECT g, sum(v), avg(v), min(s), sum(d), count(*) FROM empty_t GROUP BY g;",
         "SELECT g, sum(v), avg(d), max(s) FROM some_t WHERE v < 0 GROUP BY g;",
         "SELECT a.g, a.s, b.v, b.d FROM some_t a JOIN empty_t b ON a.g = b.g;",
         "SELECT a.g, a.d FROM some_t a WHERE a.g IN (SELECT g FROM empty_t);",
         "SELECT a.v, b.s FROM some_t a, empty_t b;",
         "SELECT g, v, s, d FROM some_t WHERE v < 0 ORDER BY g, v;",
         "SELECT DISTINCT g, s FROM some_t WHERE v < 0;",
       }) {
    require_cpu_result_types(*this, query);
  }
}

TEST_CASE_METHOD(
  ResultTypesFixture,
  "result types - a NULL-padded ARRAY join, an empty LIST aggregate and empty ranking windows",
  "[integration][gpu_execution][result_types]")
{
  // test/sql/gpu/array.test (the join that pads an ARRAY side with NULL),
  // aggregate_nulls.test (a grouped list() over no rows) and window.test (rank() over no rows).
  // The printed cells are NULL or there are none, so a label there does not see a changed type.
  run_ok("CREATE TABLE dim AS SELECT i::INTEGER id FROM range(5) r(i);");
  run_ok("CREATE TABLE arr_prune_join (id INTEGER, a INTEGER[3]);");
  run_ok("INSERT INTO arr_prune_join SELECT i, [i, i + 1, i + 2] FROM range(3000) t(i);");
  run_ok("CREATE TABLE agg_n AS SELECT (i % 4)::INTEGER g, i::INTEGER v FROM range(3000) r(i);");
  run_ok(
    "CREATE TABLE w AS SELECT i::INTEGER id, (i % 7)::INTEGER p, (i % 17)::INTEGER v "
    "FROM range(3000) r(i);");
  run_ok("CHECKPOINT;");
  // A filter that keeps nothing must reach the scan: DuckDB folds it into an empty result.
  sirius::test::disabled_optimizers_guard guard(*con, "statistics_propagation");
  for (auto const* query : {
         "SELECT d.id, t.a FROM dim d LEFT JOIN "
         "(SELECT * FROM arr_prune_join WHERE id >= 1000000) t USING (id);",
         "SELECT g, list(v) FROM agg_n WHERE g = 999 GROUP BY g;",
         "SELECT id, rank() OVER (ORDER BY v) FROM w WHERE id < 0;",
         "SELECT id, rank() OVER (PARTITION BY p ORDER BY v) FROM w WHERE id < 0;",
       }) {
    require_cpu_result_types(*this, query);
  }
}

TEST_CASE_METHOD(ResultTypesFixture,
                 "result types - ungrouped LIST over no rows retains its element type",
                 "[integration][gpu_execution][result_types]")
{
  // aggregate_nulls.test returns one NULL in both cases, unlike the grouped LIST above.
  run_ok("CREATE TABLE agg_n (g INTEGER, v INTEGER);");
  run_ok(
    "INSERT INTO agg_n VALUES (1,10), (1,20), (1,NULL), (2,5), (2,NULL), "
    "(NULL,100), (NULL,200), (3,NULL);");
  run_ok("CREATE TABLE list_empty_text(g INTEGER, v VARCHAR);");
  run_ok("CHECKPOINT;");
  auto const integers = require_cpu_result_types(*this, "SELECT list(v) FROM agg_n WHERE g = 999");
  REQUIRE(integers == std::vector<std::string>{"INTEGER[]"});
  auto const strings = require_cpu_result_types(*this, "SELECT list(v) FROM list_empty_text");
  REQUIRE(strings == std::vector<std::string>{"VARCHAR[]"});
}

TEST_CASE_METHOD(ResultTypesFixture,
                 "result types - IN with only NULLs projects a BOOLEAN even without rows",
                 "[integration][gpu_execution][result_types]")
{
  auto const strategy = GENERATE(sirius::test::each_expression_evaluator_strategy());
  CAPTURE(strategy);
  run_ok("CREATE TABLE nt (id INTEGER, i INTEGER);");
  run_ok(
    "INSERT INTO nt VALUES (1,10), (2,NULL), (3,10), (4,NULL), (5,20), (6,0), (7,10), (8,NULL);");
  run_ok("CHECKPOINT;");
  sirius::test::disabled_optimizers_guard guard(*con, "in_clause");
  sirius::test::scoped_expression_evaluator_strategy strategy_guard{*con, strategy};
  auto const types =
    require_cpu_result_types(*this, "SELECT id, i IN (NULL, NULL) AS r FROM nt WHERE FALSE");
  REQUIRE(types == std::vector<std::string>{"INTEGER", "BOOLEAN"});
}

TEST_CASE_METHOD(ResultTypesFixture,
                 "result types - native scans preserve all-NULL scalar and array types",
                 "[integration][gpu_execution][result_types]")
{
  // The labels in allnull_scan.test and array.test see the same NULL for every logical type.
  run_ok(
    "CREATE TABLE ans (id INTEGER, n_int INTEGER, n_big BIGINT, n_dbl DOUBLE, "
    "n_dec DECIMAL(10,2), n_date DATE, part INTEGER);");
  run_ok(
    "INSERT INTO ans SELECT i, NULL, NULL, NULL, NULL, NULL, "
    "CASE WHEN i % 2 = 0 THEN i END FROM range(1, 9) t(i);");
  run_ok("CREATE TABLE ans_str AS SELECT i::INTEGER id, NULL::VARCHAR s FROM range(1, 9) t(i);");
  run_ok(
    "CREATE TABLE arr_allnull AS SELECT i::INTEGER id, NULL::INTEGER[3] a FROM range(3000) t(i);");
  run_ok(
    "CREATE TABLE arr_nullelems AS SELECT i::INTEGER id, [NULL, NULL, NULL]::INTEGER[3] a "
    "FROM range(3000) t(i);");
  run_ok("CHECKPOINT;");
  require_cpu_result_types(*this, "SELECT id, n_int, n_big, n_dbl, n_dec, n_date FROM ans");
  require_cpu_result_types(*this, "SELECT id, s FROM ans_str");
  require_cpu_result_types(*this, "SELECT id, a FROM arr_allnull ORDER BY id");
  require_cpu_result_types(*this, "SELECT id, a FROM arr_nullelems ORDER BY id");
}

TEST_CASE_METHOD(ResultTypesFixture,
                 "result types - projections and aggregates over all-NULL Parquet columns",
                 "[integration][gpu_execution][result_types]")
{
  // Keep the scan and the physical types of parquet_nulls.test.
  sirius::test::scratch_dir directory("result_types");
  auto const file = directory.file_literal("nulls.parquet");
  run_ok("SET gpu_execution = false;");
  run_ok(
    "COPY (SELECT i::INTEGER id, NULL::INTEGER n_int, NULL::BIGINT n_big, NULL::DOUBLE n_dbl, "
    "NULL::FLOAT n_flt, NULL::DECIMAL(9,2) n_dec32, NULL::DECIMAL(18,2) n_dec64, "
    "NULL::DATE n_date, NULL::TIMESTAMP n_ts, NULL::BOOLEAN n_bool, NULL::VARCHAR n_str "
    "FROM range(1, 17) t(i)) TO " +
    file + " (FORMAT PARQUET);");
  run_ok("SET gpu_execution = true;");
  auto const scan = " FROM read_parquet(" + file + ")";
  require_cpu_result_types(*this,
                           "SELECT id, n_int, n_big, n_dbl, n_flt, n_dec32, n_dec64, n_date, "
                           "n_ts, n_bool, n_str" +
                             scan);
  // Reading only one leaf exercises column pruning. Both decimal widths print sixteen NULLs.
  for (auto const* column : {"n_int", "n_str", "n_dec32", "n_dec64", "n_bool", "n_ts"}) {
    require_cpu_result_types(*this, std::string("SELECT ") + column + scan);
  }
  require_cpu_result_types(*this, "SELECT SUM(n_int), MIN(n_int), MAX(n_int)" + scan);
  auto const decimal =
    require_cpu_result_types(*this, "SELECT SUM(n_dec32), MIN(n_dec32), MAX(n_dec32)" + scan);
  REQUIRE(decimal == std::vector<std::string>{"DECIMAL(38,2)", "DECIMAL(9,2)", "DECIMAL(9,2)"});
  require_cpu_result_types(*this, "SELECT SUM(n_dec64), MIN(n_dec64), MAX(n_dec64)" + scan);
  require_cpu_result_types(*this, "SELECT MIN(n_date), MAX(n_date), MIN(n_ts), MAX(n_ts)" + scan);
}

TEST_CASE_METHOD(ResultTypesFixture,
                 "result types - empty results from materialized CTEs",
                 "[integration][gpu_execution][result_types]")
{
  // cte.test folds away all references (folded_1/2) or skips the definition's scan (skipped_1/2).
  run_ok("CREATE TABLE ct AS SELECT range::BIGINT AS k, (range % 5)::BIGINT AS g FROM range(50);");
  run_ok("CHECKPOINT;");
  for (auto const* query : {
         "WITH c AS MATERIALIZED (SELECT g AS c0, max(k) AS c1 FROM ct WHERE (673 IS NULL) "
         "GROUP BY g HAVING max(k) < 188) SELECT c1, count(*) FROM c WHERE c1 IS NULL GROUP BY c1",
         "WITH o AS MATERIALIZED (SELECT k FROM ct), c AS MATERIALIZED (SELECT k AS c0, "
         "max(k) AS c1 FROM o WHERE (673 IS NULL) GROUP BY k HAVING max(k) < 188) "
         "SELECT c1, count(*) FROM c WHERE c1 IS NULL GROUP BY c1",
         "WITH c AS MATERIALIZED (SELECT k FROM ct) SELECT min(k) AS m FROM c HAVING min(k) > 100",
         "WITH o AS MATERIALIZED (SELECT k FROM ct), c AS MATERIALIZED (SELECT k FROM o) "
         "SELECT min(k) AS m FROM c HAVING min(k) > 100",
       }) {
    require_cpu_result_types(*this, query);
  }
}

TEST_CASE_METHOD(ResultTypesFixture,
                 "result types - empty and NULL results of LIST reductions and stddev_samp",
                 "[integration][gpu_execution][result_types]")
{
  // In aggregate_nulls.test group 2 has one non-NULL value and group 999 has no rows.
  run_ok("CREATE TABLE agg_n (g INTEGER, v INTEGER, d DECIMAL(10,2), f DOUBLE, allnull INTEGER);");
  run_ok(
    "INSERT INTO agg_n VALUES (1,10,1.00,1.5,NULL), (1,20,2.00,NULL,NULL), "
    "(1,NULL,NULL,2.5,NULL), (2,5,5.00,5.0,NULL), (2,NULL,NULL,NULL,NULL), "
    "(NULL,100,10.00,10.0,NULL), (NULL,200,NULL,NULL,NULL), (3,NULL,NULL,NULL,NULL);");
  run_ok("CHECKPOINT;");
  require_cpu_result_types(*this,
                           "WITH empty_input AS (SELECT list(v) AS vals FROM agg_n WHERE g = 999) "
                           "SELECT list_sum(vals), list_avg(vals), len(vals) FROM empty_input");
  run_ok("SET lambda_syntax = 'ENABLE_SINGLE_ARROW';");
  require_cpu_result_types(
    *this,
    "WITH groups AS (SELECT g, list(v) AS vals, list(d) AS decimals FROM agg_n WHERE g = 999 "
    "GROUP BY g) SELECT g, list_sum(list_transform(list_zip(vals, decimals), "
    "x -> x[1] * (1 - x[2]))) FROM groups");
  run_ok("RESET lambda_syntax;");
  require_cpu_result_types(*this, "SELECT stddev_samp(v) FROM agg_n WHERE g = 2");
  require_cpu_result_types(*this, "SELECT stddev_samp(v) FROM agg_n WHERE g = 999");
  require_cpu_result_types(*this, "SELECT g, stddev_samp(v) FROM agg_n WHERE g = 999 GROUP BY g");
}

TEST_CASE_METHOD(ResultTypesFixture,
                 "result types - aggregates over an all-NULL Parquet DECIMAL(38,4)",
                 "[integration][gpu_execution][result_types]")
{
  // parquet_nulls.test uses precision 38 to force FIXED_LEN_BYTE_ARRAY storage.
  sirius::test::scratch_dir directory("result_types");
  auto const file = directory.file_literal("flba_dec.parquet");
  run_ok("SET gpu_execution = false;");
  run_ok(
    "COPY (SELECT i AS id, CASE WHEN i % 3 <> 0 THEN CAST(i AS DECIMAL(38,4)) ELSE NULL END "
    "AS big_dec, CAST(NULL AS DECIMAL(38,4)) AS n_big_dec FROM range(1, 41) AS t(i)) TO " +
    file + " (FORMAT PARQUET);");
  run_ok("SET gpu_execution = true;");
  require_cpu_result_types(
    *this, "SELECT SUM(n_big_dec), MIN(n_big_dec), MAX(n_big_dec) FROM read_parquet(" + file + ")");
}
