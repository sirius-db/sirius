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
// the AST operands of two types (#2974).

#include <catch.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>

#include <string>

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
