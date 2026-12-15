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

// Arithmetic on 8- and 16-bit integers under the cuDF strategies. cuDF AST arithmetic returns
// INT32 for such operands, so comparing its result with a constant of the column's type gave
// the AST operands of two types (#2974). The materialized + - * must not wrap on overflow, and
// neither must a cast into one of these types.

#include <catch.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>

#include <string>
#include <vector>

namespace {

struct NarrowIntegerArithmeticFixture : sirius::test::GpuExecutionFixture {
  NarrowIntegerArithmeticFixture()
  {
    run_ok("SET threads = 1;");
    run_ok(
      "CREATE TABLE narrow_t AS SELECT id::INTEGER id, "
      "a::TINYINT a_t, b::TINYINT b_t, a::SMALLINT a_s, b::SMALLINT b_s, "
      "a::UTINYINT a_ut, b::UTINYINT b_ut, a::USMALLINT a_us, b::USMALLINT b_us "
      "FROM (VALUES (0, 8, 2), (1, 9, 3), (2, 12, 3), (3, 15, 2), (4, 16, 3), "
      "(5, NULL, 3), (6, 14, NULL)) t(id, a, b);");
    run_ok("CHECKPOINT;");
    // The two files of gateway/test/sql/distributed/sort.test.
    run_ok("COPY (SELECT (i % 64)::TINYINT AS k FROM range(8192) t(i)) TO " +
           dir.file_literal("k_0.parquet") + " (FORMAT PARQUET, COMPRESSION UNCOMPRESSED);");
    run_ok("COPY (SELECT (64 + i % 64)::TINYINT AS k FROM range(8192) t(i)) TO " +
           dir.file_literal("k_1.parquet") + " (FORMAT PARQUET, COMPRESSION UNCOMPRESSED);");
  }

  [[nodiscard]] std::string files() const
  {
    return "read_parquet(" + dir.file_literal("k_*.parquet") + ")";
  }

  void use_strategy(std::string const& strategy)
  {
    run_ok("SET expression_evaluator_strategy = '" + strategy + "';");
    run_ok("SET enable_duckdb_fallback = false;");
  }

  sirius::test::scratch_dir dir{"narrow_integer_arithmetic"};
};

}  // namespace

TEST_CASE_METHOD(NarrowIntegerArithmeticFixture,
                 "narrow integer arithmetic - results compare with constants on the GPU",
                 "[integration][gpu_execution][narrow_integer_arithmetic]")
{
  auto const strategy = GENERATE("materialize", "ast_interpret", "ast_jit");
  use_strategy(strategy);
  for (auto const* type : {"t", "s", "ut", "us"}) {
    CAPTURE(strategy, type);
    auto const a = "a_" + std::string(type);
    auto const b = "b_" + std::string(type);
    // Two columns for + - *: DuckDB moves a constant operand across the comparison.
    compare_gpu_vs_cpu("SELECT id FROM narrow_t WHERE " + a + " + " + b + " = 15");
    compare_gpu_vs_cpu("SELECT id FROM narrow_t WHERE " + a + " - " + b + " = 13");
    compare_gpu_vs_cpu("SELECT id FROM narrow_t WHERE " + a + " * " + b + " = 36");
    compare_gpu_vs_cpu("SELECT id FROM narrow_t WHERE " + a + " // 3 = 4");
    compare_gpu_vs_cpu("SELECT id FROM narrow_t WHERE " + a + " % 3 = 0");
    compare_gpu_vs_cpu("SELECT id FROM narrow_t WHERE " + a + " % 7 = 1 AND " + a + " % 2 = 0");
    compare_gpu_vs_cpu("SELECT id, (" + a + " * " + b + ") + " + a + " FROM narrow_t");
  }
}

TEST_CASE_METHOD(NarrowIntegerArithmeticFixture,
                 "narrow integer arithmetic - a remainder filters a TINYINT Parquet column",
                 "[integration][gpu_execution][narrow_integer_arithmetic]")
{
  auto const strategy = GENERATE("materialize", "ast_interpret", "ast_jit");
  use_strategy(strategy);
  CAPTURE(strategy);
  compare_gpu_vs_cpu("SELECT count(*) FROM " + files() + " WHERE k % 8 = 0");
  compare_gpu_vs_cpu("SELECT count(*) FROM " + files() + " WHERE k % 14 = 0 AND k % 7 = 1");
  // Only the sort key is returned, so equal keys cannot change the output.
  compare_gpu_vs_cpu_ordered("SELECT k FROM " + files() +
                             " WHERE k % 8 = 0 ORDER BY k LIMIT 16 OFFSET 1016");
}

TEST_CASE_METHOD(NarrowIntegerArithmeticFixture,
                 "narrow integer arithmetic - an overflow raises DuckDB's error",
                 "[integration][gpu_execution][narrow_integer_arithmetic]")
{
  auto const strategy = GENERATE("materialize", "ast_interpret", "ast_jit");
  CAPTURE(strategy);
  run_ok("SET expression_evaluator_strategy = '" + std::string(strategy) + "';");
  run_ok("SET enable_duckdb_fallback = true;");

  // One row (a, b, c) per table. When a <op> b overflows, c is the value it would wrap to.
  struct edge {
    char const* type;
    char const* op;
    char const* row;
    bool overflows;
  };
  auto table = 0;
  for (auto const& e : {edge{"TINYINT", "+", "127, 1, -128", true},
                        edge{"TINYINT", "+", "126, 1, 127", false},
                        edge{"SMALLINT", "*", "16384, 2, -32768", true},
                        edge{"UTINYINT", "-", "0, 1, 255", true},
                        edge{"USMALLINT", "*", "65535, 65535, 1", true},
                        edge{"USMALLINT", "*", "32767, 2, 65534", false}}) {
    CAPTURE(e.type, e.op, e.row);
    auto const name = "edge_" + std::to_string(table++);
    auto const type = std::string(e.type);
    run_ok("CREATE TABLE " + name + " AS SELECT a::" + type + " a, b::" + type + " b, c::" + type +
           " c FROM (VALUES (" + e.row + ")) t(a, b, c);");
    run_ok("CHECKPOINT;");
    for (auto const& query : {"SELECT a " + std::string(e.op) + " b FROM " + name,
                              "SELECT count(*) FROM " + name + " WHERE a " + e.op + " b = c"}) {
      if (e.overflows) {
        expect_error_matches_cpu(query, sirius::test::execution_path::cpu_replay);
      } else {
        expect_result_matches_cpu(query, sirius::test::execution_path::gpu);
      }
    }
  }
}

TEST_CASE_METHOD(NarrowIntegerArithmeticFixture,
                 "narrow integer arithmetic - a cast into the type checks its range",
                 "[integration][gpu_execution][narrow_integer_arithmetic]")
{
  auto const strategy = GENERATE("materialize", "ast_interpret", "ast_jit");
  CAPTURE(strategy);
  run_ok("SET expression_evaluator_strategy = '" + std::string(strategy) + "';");
  run_ok("SET enable_duckdb_fallback = true;");
  run_ok("CREATE TABLE wide_t(i INTEGER);");
  run_ok("INSERT INTO wide_t VALUES (0), (7), (128), (256), (NULL);");
  run_ok("CHECKPOINT;");
  run_ok("COPY wide_t TO " + dir.file_literal("wide.parquet") + " (FORMAT PARQUET);");

  // 128 and 256 are no TINYINT. Wrapped, they are -128 and 0, which pass `% 8 = 0`.
  for (auto const& source :
       {std::string("wide_t"), "read_parquet(" + dir.file_literal("wide.parquet") + ")"}) {
    expect_result_matches_cpu("SELECT i FROM " + source + " WHERE TRY_CAST(i AS TINYINT) % 8 = 0",
                              sirius::test::execution_path::gpu);
  }
  expect_error_matches_cpu("SELECT i FROM wide_t WHERE CAST(i AS TINYINT) % 8 = 0",
                           sirius::test::execution_path::cpu_replay);
  expect_error_matches_cpu("SELECT CAST(i AS TINYINT) FROM wide_t",
                           sirius::test::execution_path::cpu_replay);
}

TEST_CASE_METHOD(NarrowIntegerArithmeticFixture,
                 "narrow integer arithmetic - a nested cast checks its inner cast",
                 "[integration][gpu_execution][narrow_integer_arithmetic]")
{
  auto const strategy = GENERATE("materialize", "ast_interpret", "ast_jit");
  CAPTURE(strategy);
  run_ok("SET expression_evaluator_strategy = '" + std::string(strategy) + "';");
  run_ok("SET enable_duckdb_fallback = true;");
  run_ok("CREATE TABLE big_t(i BIGINT);");
  run_ok("INSERT INTO big_t VALUES (0), (4294967296), (-4294967296), (NULL);");
  run_ok("CHECKPOINT;");
  run_ok("COPY big_t TO " + dir.file_literal("big.parquet") + " (FORMAT PARQUET);");

  // Neither 4294967296 nor its negation is an INTEGER. Wrapped, each is 0, which the outer cast
  // keeps and `% 8 = 0` passes.
  for (auto const& source :
       {std::string("big_t"), "read_parquet(" + dir.file_literal("big.parquet") + ")"}) {
    expect_result_matches_cpu(
      "SELECT i FROM " + source + " WHERE TRY_CAST(TRY_CAST(i AS INTEGER) AS TINYINT) % 8 = 0",
      sirius::test::execution_path::gpu);
  }
  expect_error_matches_cpu("SELECT i FROM big_t WHERE CAST(CAST(i AS INTEGER) AS TINYINT) % 8 = 0",
                           sirius::test::execution_path::cpu_replay);
}

TEST_CASE_METHOD(NarrowIntegerArithmeticFixture,
                 "narrow integer arithmetic - a scan filter does not square a row DuckDB skips",
                 "[integration][gpu_execution][narrow_integer_arithmetic]")
{
  auto const strategy = GENERATE("materialize", "ast_interpret", "ast_jit");
  use_strategy(strategy);
  CAPTURE(strategy);
  // 127 * 127 overflows TINYINT.
  run_ok("CREATE TABLE square_t(i TINYINT, keep TINYINT);");
  run_ok("INSERT INTO square_t VALUES (127, 0), (2, 1);");
  run_ok("CHECKPOINT;");

  struct skipped {
    std::string name;
    std::string filters;
    std::vector<std::vector<std::string>> rows;
  };
  std::vector<skipped> const cases{
    // DuckDB pushes the OR into the scan as one filter, which squares only the rows that
    // `i = 127` does not pass.
    {"or", "i = 127 OR abs(i * i) = 4", {{"127"}, {"2"}}},
    // DuckDB pushes both filters into the scan and runs `keep = 1` first.
    {"and", "keep = 1 AND (i = 2 OR abs(i * i) = 4)", {{"2"}}}};
  for (auto const& skipped_case : cases) {
    CAPTURE(skipped_case.filters);
    auto const query = "SELECT i FROM square_t WHERE " + skipped_case.filters;
    expect_result_matches_cpu(query, sirius::test::execution_path::gpu);

    // COPY cannot be replayed on the CPU, so an overflow error on the GPU would fail it.
    auto const copy_to = [&](std::string const& engine) {
      auto const out = engine + "_" + skipped_case.name;
      run_ok("COPY (" + query + ") TO " + dir.file_literal(out) +
             " (FORMAT PARQUET, PER_THREAD_OUTPUT true);");
      return "SELECT i FROM read_parquet(" + dir.file_literal(out + "/*.parquet") + ")";
    };
    run_ok("SET gpu_execution = false;");
    auto const cpu_rows = copy_to("cpu");
    run_ok("SET gpu_execution = true;");
    auto const before   = sirius::test::get_transparent_execution_stats(*con);
    auto const gpu_rows = copy_to("gpu");
    auto const after    = sirius::test::get_transparent_execution_stats(*con);
    REQUIRE(after.executions == before.executions + 1);
    REQUIRE(after.fallbacks == before.fallbacks);
    REQUIRE(after.runtime_fallbacks == before.runtime_fallbacks);

    run_ok("SET gpu_execution = false;");
    auto cpu_result = con->Query(cpu_rows);
    auto gpu_result = con->Query(gpu_rows);
    run_ok("SET gpu_execution = true;");
    REQUIRE_FALSE(cpu_result->HasError());
    REQUIRE_FALSE(gpu_result->HasError());
    CHECK(collect_rows(*cpu_result) == skipped_case.rows);
    CHECK(collect_rows(*gpu_result) == skipped_case.rows);
  }
}

TEST_CASE_METHOD(NarrowIntegerArithmeticFixture,
                 "narrow integer arithmetic - sibling wide expressions retain SQL semantics",
                 "[integration][gpu_execution][narrow_integer_arithmetic]")
{
  auto const strategy = GENERATE("materialize", "ast_interpret", "ast_jit");
  CAPTURE(strategy);
  run_ok("CREATE TABLE sibling_t(d DOUBLE, i INTEGER, k TINYINT);");
  run_ok("INSERT INTO sibling_t VALUES (7.75, 0, 8), (0.75, 65536, 8);");
  run_ok("CHECKPOINT;");
  run_ok("COPY sibling_t TO " + dir.file_literal("siblings.parquet") + " (FORMAT PARQUET);");
  use_strategy(strategy);
  for (auto const& source :
       {std::string("sibling_t"), "read_parquet(" + dir.file_literal("siblings.parquet") + ")"}) {
    CAPTURE(source);
    for (auto const* target : {"BIGINT", "UBIGINT"}) {
      expect_result_matches_cpu(
        "SELECT d FROM " + source + " WHERE d::" + target + " % 8 = 0 AND k % 8 = 0",
        sirius::test::execution_path::gpu);
    }
    run_ok("SET enable_duckdb_fallback = true;");
    expect_error_matches_cpu("SELECT i FROM " + source + " WHERE i*i = 0 AND k % 8 = 0",
                             sirius::test::execution_path::cpu_replay);
    run_ok("SET enable_duckdb_fallback = false;");
    auto const result = con->Query("SELECT i FROM " + source + " WHERE i*i = 0 AND k % 8 = 0");
    REQUIRE(result->HasError());
    CHECK(result->GetError().find("Overflow in multiplication of INT32") != std::string::npos);
  }
}

TEST_CASE_METHOD(NarrowIntegerArithmeticFixture,
                 "wide integer arithmetic cannot wrap beside a narrow scan filter",
                 "[integration][gpu_execution][narrow_integer_arithmetic][wide_arithmetic]")
{
  auto const strategy = GENERATE("materialize", "ast_interpret", "ast_jit");
  CAPTURE(strategy);
  run_ok(
    "CREATE TABLE wide_ops(b BIGINT, m BIGINT, u UINTEGER, v UINTEGER, "
    "ub UBIGINT, w UBIGINT, k TINYINT);");
  run_ok(
    "INSERT INTO wide_ops VALUES (0,0,0,0,0,0,8), (4294967296,0,65536,0,4294967296,0,8), "
    "(9223372036854775807,2,4294967295,0,18446744073709551615,0,8), "
    "(-9223372036854775808,1,0,2,0,2,8);");
  run_ok("CHECKPOINT;");
  run_ok("COPY wide_ops TO " + dir.file_literal("wide_ops.parquet") + " (FORMAT PARQUET);");
  use_strategy(strategy);
  struct overflow_case {
    char const* predicate;
    char const* error;
  };
  for (auto const& source :
       {std::string("wide_ops"), "read_parquet(" + dir.file_literal("wide_ops.parquet") + ")"}) {
    for (auto const& [predicate, error] :
         {overflow_case{"b*b = 0", "multiplication of INT64"},
          overflow_case{"u*u = 0", "multiplication of UINT32"},
          overflow_case{"ub*ub = 0", "multiplication of UINT64"},
          overflow_case{"b+b = -2", "addition of INT64"},
          overflow_case{"u+u = 4294967294", "addition of UINT32"},
          overflow_case{"ub+ub = 18446744073709551614", "addition of UINT64"},
          overflow_case{"b-m = 9223372036854775807", "subtraction of INT64"},
          overflow_case{"u-v = 4294967294", "subtraction of UINT32"},
          overflow_case{"ub-w = 18446744073709551614", "subtraction of UINT64"},
          // A wrapped sum of -2 would make the multiplication succeed and match -4.
          overflow_case{"(b+b)*m = -4", "addition of INT64"}}) {
      CAPTURE(source, predicate);
      auto const query = "SELECT k FROM " + source + " WHERE " + predicate + " AND k % 8 = 0";
      run_ok("SET enable_duckdb_fallback = false;");
      auto const result = con->Query(query);
      REQUIRE(result->HasError());
      CHECK(result->GetError().find(std::string("Overflow in ") + error) != std::string::npos);
      run_ok("SET enable_duckdb_fallback = true;");
      expect_error_matches_cpu(query, sirius::test::execution_path::cpu_replay);
    }
  }
}
