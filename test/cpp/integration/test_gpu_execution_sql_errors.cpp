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
 * @file
 * @brief Checks that GPU queries return the same rows or SQL error as DuckDB.
 *
 * Each case also checks whether the query completed on the GPU or used CPU Replay.
 */

#include <catch.hpp>
#include <duckdb.hpp>
#include <utils/expression_evaluator_strategies.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/scoped_sirius_setting.hpp>

#include <cstdint>
#include <string>

using SqlErrorFixture = sirius::test::GpuExecutionFixture;

using sirius::test::execution_path;
using sirius::test::guarded_error_path;

namespace {

/**
 * Creates the tables of the cases whose guard and guarded operation no single kernel holds.
 *
 * In `t`, `a + b` and `CAST(a AS SMALLINT)` overflow and `a // g` and `a % g` divide by zero
 * exactly on the rows where `g = 1` is not TRUE, and `abs(a)` and `-a` overflow on row 4. In `u`,
 * `n // k` and `n % k` divide by zero on row 2, and `k` is NULL on row 4.
 */
void create_split_guard_tables(SqlErrorFixture& fixture)
{
  fixture.run_ok(
    "CREATE TABLE t AS SELECT * FROM (VALUES"
    " (1, 1, 10, 20, 'abc'), (2, 0, 2147483647, 2147483647, 'def'), (3, 1, 5, 6, 'ghi'),"
    " (4, 0, (-2147483648)::INTEGER, 2000000000, 'jkl'), (5, NULL, 2147483647, 1, 'mno'))"
    " v(id, g, a, b, s);");
  fixture.run_ok(
    "CREATE TABLE u AS SELECT * FROM (VALUES"
    " (1, 4, 2, 'abc', DATE '2000-01-01'), (2, 9, 0, 'def', DATE '2000-01-02'),"
    " (3, 9, 4, 'ghi', DATE '2000-01-03'), (4, 7, NULL, 'jkl', DATE '2000-01-04'))"
    " v(id, n, k, s, d);");
  fixture.run_ok("CHECKPOINT;");
}

}  // namespace

TEST_CASE_METHOD(SqlErrorFixture,
                 "an overflow excluded by a Row-exact Guard returns DuckDB's value",
                 "[integration][gpu_execution][sql_errors]")
{
  auto const strategy = GENERATE(sirius::test::each_expression_evaluator_strategy());
  CAPTURE(strategy);
  run_ok(
    "CREATE TABLE guarded AS SELECT * FROM (VALUES"
    " (1, (-2147483648)::INTEGER, 0, DATE '2000-01-01'),"
    " (2, 5, NULL, DATE '2000-01-02'),"
    " (3, NULL, NULL, NULL)) v(id, x, y, d);");
  run_ok("CHECKPOINT;");
  sirius::test::scoped_expression_evaluator_strategy strategy_guard{*con, strategy};

  expect_result_matches_cpu(
    "SELECT id, CASE WHEN x = -2147483648 THEN 0 ELSE abs(x) END FROM guarded;",
    guarded_error_path(strategy));
  expect_result_matches_cpu("SELECT id, COALESCE(y, abs(x)) FROM guarded;",
                            guarded_error_path(strategy));
  // No strategy fuses DATE + INTEGER, so every strategy, `nvrtc_jit` included, evaluates the ELSE
  // branch over every row. Under `nvrtc_jit` the `abs(x)` inside it runs as a Nested Kernel, which
  // reports the row it overflows on to the CASE instead of raising, and the CASE drops it because
  // that row selects the THEN branch.
  expect_result_matches_cpu(
    "SELECT id, CASE WHEN x = -2147483648 THEN d ELSE d + abs(x) END FROM guarded;",
    guarded_error_path(strategy));
}

TEST_CASE_METHOD(SqlErrorFixture,
                 "an evaluated overflow returns DuckDB's error even when the row's value is NULL",
                 "[integration][gpu_execution][sql_errors]")
{
  auto const strategy = GENERATE(sirius::test::each_expression_evaluator_strategy());
  CAPTURE(strategy);
  run_ok(
    "CREATE TABLE null_sums AS SELECT * FROM (VALUES"
    " (1, NULL::INTEGER, (-2147483648)::INTEGER),"
    " (2, 1, 5)) v(id, n, x);");
  run_ok("CHECKPOINT;");
  sirius::test::scoped_expression_evaluator_strategy strategy_guard{*con, strategy};

  expect_error_matches_cpu("SELECT id, n + abs(x) FROM null_sums;", execution_path::cpu_replay);
  expect_error_matches_cpu("SELECT id FROM null_sums WHERE n + abs(x) > 0;",
                           execution_path::cpu_replay);
  // No row selects the THEN branch, so DuckDB never evaluates the overflowing abs(x). The guard
  // depends on the row, so the optimizer cannot fold the branch away.
  expect_result_matches_cpu("SELECT id, CASE WHEN id < 0 THEN abs(x) ELSE 1 END FROM null_sums;",
                            guarded_error_path(strategy));
}

TEST_CASE_METHOD(SqlErrorFixture,
                 "a temporal conversion overflow returns DuckDB's value when guarded and DuckDB's "
                 "error otherwise",
                 "[integration][gpu_execution][sql_errors]")
{
  auto const strategy = GENERATE(sirius::test::each_expression_evaluator_strategy());
  CAPTURE(strategy);
  // DATE reaches past TIMESTAMP: midnight of year 300000 overflows its int64 microseconds.
  run_ok(
    "CREATE TABLE far_dates AS SELECT * FROM (VALUES (1, DATE '2000-01-01'),"
    " (2, DATE '300000-01-01'), (3, NULL)) v(id, d);");
  // SQL cannot spell a TIMESTAMP_MS past the microsecond range, so the row binds its raw ticks.
  run_ok("CREATE TABLE far_millis (id INTEGER, ms TIMESTAMP_MS);");
  run_ok("INSERT INTO far_millis VALUES (1, TIMESTAMP_MS '2000-01-01'), (3, NULL);");
  auto insert = con->Prepare("INSERT INTO far_millis VALUES (2, $1);");
  REQUIRE_FALSE(insert->HasError());
  auto constexpr past_microsecond_range = std::int64_t{9'223'372'036'854'776};
  REQUIRE_FALSE(
    insert->Execute(duckdb::Value::TIMESTAMPMS(duckdb::timestamp_ms_t{past_microsecond_range}))
      ->HasError());
  run_ok("CHECKPOINT;");
  sirius::test::scoped_expression_evaluator_strategy strategy_guard{*con, strategy};

  expect_result_matches_cpu(
    "SELECT id, CASE WHEN d < DATE '200000-01-01' THEN CAST(d AS TIMESTAMP) END FROM far_dates;",
    guarded_error_path(strategy));
  expect_result_matches_cpu(
    "SELECT id, CASE WHEN id <> 2 THEN CAST(ms AS TIMESTAMP) END FROM far_millis;",
    guarded_error_path(strategy));
  expect_error_matches_cpu("SELECT id, CAST(ms AS TIMESTAMP) FROM far_millis;",
                           execution_path::cpu_replay);
}

TEST_CASE_METHOD(SqlErrorFixture,
                 "an AND, OR or IN operand returns DuckDB's error wherever DuckDB evaluates it",
                 "[integration][gpu_execution][sql_errors]")
{
  auto const strategy = GENERATE(sirius::test::each_expression_evaluator_strategy());
  CAPTURE(strategy);
  // Row 0 holds the lowest INTEGER, whose abs overflows. `m` is a column rather than a constant so
  // that DuckDB cannot push `x <> m` into the scan, and `w` equals `x` on row 0 so that its IN list
  // matches before reaching abs(x).
  run_ok(
    "CREATE TABLE operands AS SELECT * FROM (VALUES"
    " (0, (-2147483648)::INTEGER, 1, (-2147483648)::INTEGER, (-2147483648)::INTEGER),"
    " (1, 3, -1, 0, 3), (2, -2, 0, 0, 0), (3, NULL, NULL, 0, NULL), (4, 4, -7, 0, 9),"
    " (5, 5, 9, 1, 5)) v(id, x, y, m, w);");
  run_ok("CHECKPOINT;");
  sirius::test::scoped_expression_evaluator_strategy strategy_guard{*con, strategy};

  // DuckDB evaluates every AND and OR operand of a select-list expression on every row, so the
  // overflow raises whichever side holds it and whatever the other side decides. DuckDB rewrites a
  // BETWEEN whose bound is not a constant into an AND of its two comparisons, so only native tests
  // reach Sirius's own BETWEEN with an overflowing bound.
  for (auto const* query : {"SELECT id, (abs(x) > 0) AND (y < 0) FROM operands;",
                            "SELECT id, (y < 0) AND (abs(x) > 0) FROM operands;",
                            "SELECT id, (abs(x) > 0) OR (y > 0) FROM operands;",
                            "SELECT id, (y > 0) OR (abs(x) > 0) FROM operands;",
                            "SELECT id, y BETWEEN abs(x) AND -id FROM operands;"}) {
    expect_error_matches_cpu(query, execution_path::cpu_replay);
  }

  // DuckDB evaluates every IN list value on every row, after a match too, in a select list and in a
  // filter alike.
  expect_error_matches_cpu("SELECT id, x IN (w, abs(x)) FROM operands;",
                           execution_path::cpu_replay);
  expect_error_matches_cpu("SELECT id FROM operands WHERE x IN (w, abs(x));",
                           execution_path::cpu_replay);

  // A filter predicate and a CASE WHEN condition run a later AND operand only on the rows every
  // earlier operand made TRUE, so DuckDB never computes abs(x) for row 0. Every strategy completes
  // the filter on the GPU; only `nvrtc_jit` also completes the CASE there, as the other strategies
  // compute its condition on every row.
  expect_result_matches_cpu("SELECT id FROM operands WHERE (x <> m) AND abs(x) > 0;",
                            execution_path::gpu);
  expect_result_matches_cpu(
    "SELECT id, CASE WHEN (x <> m) AND abs(x) > 0 THEN 1 ELSE 0 END FROM operands;",
    guarded_error_path(strategy));
}

TEST_CASE_METHOD(SqlErrorFixture,
                 "TRY_CAST returns NULL for its own conversion failure and DuckDB's error for an "
                 "overflow in its input",
                 "[integration][gpu_execution][sql_errors]")
{
  run_ok(
    "CREATE TABLE try_inputs AS SELECT * FROM (VALUES"
    " (0, 9223372036854775807::BIGINT), (1, 2), (2, NULL)) v(id, z);");
  run_ok("CHECKPOINT;");
  // Only `nvrtc_jit` checks BIGINT addition and narrowing integer casts: the other strategies wrap
  // both on the GPU, so they return wrong rows for these queries rather than NULL or an error.
  sirius::test::scoped_expression_evaluator_strategy strategy_guard{
    *con, sirius::expression_evaluator_strategy::NVRTC_JIT};

  expect_result_matches_cpu("SELECT id, TRY_CAST(z AS INTEGER) FROM try_inputs;",
                            execution_path::gpu);
  expect_error_matches_cpu("SELECT id, TRY_CAST(z + 1 AS INTEGER) FROM try_inputs;",
                           execution_path::cpu_replay);
}

TEST_CASE_METHOD(SqlErrorFixture,
                 "a zero divisor returns DuckDB's error wherever DuckDB evaluates the division",
                 "[integration][gpu_execution][sql_errors]")
{
  // Row 1 divides by zero in every type, row 3 has a NULL dividend over a zero divisor and row 4 a
  // NULL divisor.
  run_ok(
    "CREATE TABLE divisions AS SELECT * FROM (VALUES"
    " (1, 10::BIGINT, 0::BIGINT, 10::INTEGER, 0::INTEGER, 10.5::DOUBLE, 0.0::DOUBLE,"
    "  1.50::DECIMAL(18,2), 0.00::DECIMAL(18,2)),"
    " (2, 7, 2, 7, 2, 7.5, 2.0, 7.25, 2.00),"
    " (3, NULL, 0, NULL, 0, NULL, 0.0, NULL, 0.00),"
    " (4, 5, NULL, 5, NULL, 5.5, NULL, 5.25, NULL)) v(id, a, b, ia, ib, fa, fb, da, db);");
  run_ok("CHECKPOINT;");
  // Only `nvrtc_jit` checks a divisor: the other strategies hand it to cuDF, which leaves the row
  // of a zero divisor undefined, so they return a wrong value for these queries.
  sirius::test::scoped_expression_evaluator_strategy strategy_guard{
    *con, sirius::expression_evaluator_strategy::NVRTC_JIT};

  // `//` raises in every type, `%` in the integer and DECIMAL types.
  for (auto const* query : {"SELECT id, a % b FROM divisions;",
                            "SELECT id, a // b FROM divisions;",
                            "SELECT id, ia % ib FROM divisions;",
                            "SELECT id, ia // ib FROM divisions;",
                            "SELECT id, da % db FROM divisions;",
                            "SELECT id, fa // fb FROM divisions;",
                            "SELECT id, a % 0 FROM divisions;",
                            "SELECT id FROM divisions WHERE a % b = 1;"}) {
    expect_error_matches_cpu(query, execution_path::cpu_replay);
  }

  // A NULL operand, a CASE branch the row does not select and a filter's AND operand that an
  // earlier one decides keep the division from the zero divisor, as they do in DuckDB.
  expect_result_matches_cpu(
    "SELECT id, a % b, a // b, da % db, fa // fb FROM divisions"
    " WHERE id <> 1;",
    execution_path::gpu);
  expect_result_matches_cpu(
    "SELECT id, CASE WHEN b <> ib - ib THEN a % b ELSE -1 END FROM divisions;",
    execution_path::gpu);
  expect_result_matches_cpu("SELECT id FROM divisions WHERE (b <> ib - ib) AND a % b = 1;",
                            execution_path::gpu);

  // DOUBLE `/` follows IEEE 754, and BIGINT and DECIMAL `/` are DOUBLE divisions.
  expect_result_matches_cpu("SELECT id, fa / fb, a / b, da / db FROM divisions;",
                            execution_path::gpu);

  // With the setting off DuckDB returns NULL for a zero divisor. Sirius does not read the setting:
  // it still detects the zero divisor, and CPU Replay returns DuckDB's NULL.
  run_ok("SET error_on_division_by_zero = false;");
  expect_result_matches_cpu("SELECT id, a % b, a // b, da % db, fa // fb FROM divisions;",
                            execution_path::cpu_replay);
}

TEST_CASE_METHOD(SqlErrorFixture,
                 "a non-finite STDDEV_SAMP returns DuckDB's value through CPU Replay",
                 "[integration][gpu_execution][sql_errors]")
{
  // The GPU rejects a non-finite sample deviation, which DuckDB returns as infinity.
  run_ok("CREATE TABLE wide AS SELECT * FROM (VALUES (1e200::DOUBLE), (-1e200::DOUBLE)) v(v);");
  run_ok("CHECKPOINT;");
  expect_result_matches_cpu("SELECT stddev_samp(v) FROM wide;", execution_path::cpu_replay);
}

TEST_CASE_METHOD(SqlErrorFixture,
                 "an overflow or zero divisor returns DuckDB's value when a guard outside its "
                 "kernel excludes the row",
                 "[integration][gpu_execution][sql_errors]")
{
  auto const strategy = GENERATE(sirius::test::each_expression_evaluator_strategy());
  CAPTURE(strategy);
  create_split_guard_tables(*this);
  sirius::test::scoped_expression_evaluator_strategy strategy_guard{*con, strategy};

  // Every query guards an operation that raises on the rows the guard excludes, and no `nvrtc_jit`
  // kernel holds both: the operation is under a string function, a cast to VARCHAR or a
  // concatenation, which no kernel computes, or the guard itself is evaluated outside a kernel.
  // The cuDF strategies wrap these operations on the excluded rows and discard the result.
  for (auto const* query :
       {// The guard is in the kernel that reads the string function's result.
        "SELECT id, CASE WHEN g = 1 THEN length(upper(CAST(a + b AS VARCHAR))) ELSE -1 END FROM t;",
        "SELECT id, CASE WHEN g = 1 THEN length(upper(CAST(CAST(a AS SMALLINT) AS VARCHAR)))"
        " ELSE -1 END FROM t;",
        "SELECT id, CASE WHEN g <> 0 THEN length(upper(CAST(a % g AS VARCHAR))) ELSE 0 END FROM t;",
        "SELECT id, CASE WHEN g = 1 AND upper(CAST(a + b AS VARCHAR)) <> 'X' THEN 1 ELSE 0 END"
        " FROM t;",
        "SELECT id, COALESCE(CASE WHEN g = 1 THEN NULL ELSE id END,"
        " length(upper(CAST(a + b AS VARCHAR)))) FROM t;",
        "SELECT id FROM t WHERE (g = 1 AND upper(CAST(a + b AS VARCHAR)) <> 'X') OR id = 100;",
        "SELECT id FROM t WHERE g + id = 1 + id AND upper(CAST(a + b AS VARCHAR)) <> 'X';",
        // The CASE has a VARCHAR result, which no kernel computes.
        "SELECT id, CASE WHEN g = 1 THEN CAST(a + b AS VARCHAR) ELSE 'n' END FROM t;",
        "SELECT id, CASE WHEN g = 1 THEN s || CAST(a + b AS VARCHAR) ELSE s END FROM t;",
        "SELECT id, CASE WHEN g <> 0 THEN concat('r=', CAST(a // g AS VARCHAR)) ELSE 'none' END"
        " FROM t;",
        "SELECT id, CASE WHEN k <> 0 THEN s || '-' || CAST(n % k AS VARCHAR) ELSE upper(s) END"
        " FROM u;",
        "SELECT id, CASE WHEN k <> 0 AND n % k = 1 THEN 'odd' ELSE 'other' END FROM u;",
        "SELECT id, CASE WHEN k = 0 OR n % k = 1 THEN s ELSE 'other' END FROM u;",
        "SELECT id, COALESCE(CASE WHEN k = 0 THEN s END, CAST(n % k AS VARCHAR)) FROM u;",
        // Guard and operation are both under the string function.
        "SELECT id, length(upper(CASE WHEN k <> 0 THEN CAST(n // k AS VARCHAR) ELSE 'none' END))"
        " FROM u;",
        // DATE + INTEGER keeps the predicate out of a filter kernel.
        "SELECT id FROM u WHERE k + id <> id AND d + (n % k) > DATE '2000-01-01';"}) {
    expect_result_matches_cpu(query, execution_path::gpu);
  }

  // `abs` and negation check their whole input under the cuDF strategies, which therefore detect
  // the overflow on the excluded row 4.
  expect_result_matches_cpu(
    "SELECT id, CASE WHEN g = 1 THEN length(upper(CAST(abs(a) AS VARCHAR))) ELSE -1 END FROM t;",
    guarded_error_path(strategy));
  expect_result_matches_cpu(
    "SELECT id, CASE WHEN g = 1 THEN CAST(-a AS VARCHAR) ELSE 'n' END FROM t;",
    guarded_error_path(strategy));
}

TEST_CASE_METHOD(SqlErrorFixture,
                 "an overflow or zero divisor outside the consuming kernel returns DuckDB's error "
                 "on a row DuckDB evaluates",
                 "[integration][gpu_execution][sql_errors]")
{
  create_split_guard_tables(*this);
  // Only `nvrtc_jit` checks integer addition and a divisor: the other strategies wrap both on the
  // GPU, so they return wrong rows for these queries rather than an error.
  sirius::test::scoped_expression_evaluator_strategy strategy_guard{
    *con, sirius::expression_evaluator_strategy::NVRTC_JIT};

  for (auto const* query :
       {// No guard.
        "SELECT id, length(upper(CAST(a + b AS VARCHAR))) FROM t;",
        "SELECT id, CAST(a + b AS VARCHAR) FROM t;",
        "SELECT id, s || '-' || CAST(n % k AS VARCHAR) FROM u;",
        // The guard selects the rows that raise.
        "SELECT id, CASE WHEN g = 0 THEN length(upper(CAST(a + b AS VARCHAR))) ELSE -1 END FROM t;",
        "SELECT id, CASE WHEN g = 0 THEN CAST(a + b AS VARCHAR) ELSE 'n' END FROM t;",
        "SELECT id, COALESCE(CASE WHEN k <> 0 THEN s END, CAST(n % k AS VARCHAR)) FROM u;",
        "SELECT id, length(upper(CASE WHEN k = 0 THEN CAST(n // k AS VARCHAR) ELSE 'none' END))"
        " FROM u;",
        // The WHEN itself raises on a row no earlier WHEN took, and DuckDB evaluates every AND
        // operand of a select-list expression on every row.
        "SELECT id, CASE WHEN n % k = 1 THEN 'odd' ELSE 'other' END FROM u;",
        "SELECT id, (k + id <> id) AND (d + (n % k) > DATE '2000-01-01') FROM u;"}) {
    expect_error_matches_cpu(query, execution_path::cpu_replay);
  }
}

TEST_CASE_METHOD(SqlErrorFixture,
                 "a guard outside the kernel of the operation it excludes needs no CPU Replay",
                 "[integration][gpu_execution][sql_errors]")
{
  create_split_guard_tables(*this);
  sirius::test::scoped_expression_evaluator_strategy strategy_guard{
    *con, sirius::expression_evaluator_strategy::NVRTC_JIT};
  // Without CPU Replay a GPU error fails the query.
  sirius::test::scoped_sirius_setting no_replay{*con, "enable_duckdb_fallback", false};

  for (std::string const query :
       {"SELECT id, CASE WHEN g = 1 THEN length(upper(CAST(a + b AS VARCHAR))) ELSE -1 END FROM t",
        "SELECT id, length(upper(CASE WHEN k <> 0 THEN CAST(n // k AS VARCHAR) ELSE 'none' END))"
        " FROM u"}) {
    expect_result_matches_cpu(query, execution_path::gpu);

    INFO(query);
    std::string quoted;
    for (char const c : query) {
      quoted += c;
      if (c == '\'') { quoted += c; }
    }
    auto called = con->Query("CALL gpu_execution('" + quoted + "');");
    REQUIRE(called);
    if (called->HasError()) { UNSCOPED_INFO("gpu_execution error: " << called->GetError()); }
    REQUIRE_FALSE(called->HasError());
    run_ok("SET gpu_execution = false;");
    auto cpu = con->Query(query);
    run_ok("SET gpu_execution = true;");
    REQUIRE(cpu);
    REQUIRE_FALSE(cpu->HasError());
    CHECK(collect_rows(*called) == collect_rows(*cpu));
  }
}
