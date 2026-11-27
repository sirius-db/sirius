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
 * @file test_gpu_execution_nvrtc_in_list.cpp
 * @brief IN and NOT IN under `nvrtc_jit` return DuckDB's rows for lists of any length, and a long
 *        list costs no kernel of its own.
 *
 * A filter's probe is an expression (`x + 0`, `substring(s, 1, 6)`), because DuckDB pushes a bare
 * `column IN (...)` into the scan, where the evaluator never sees it. Bare columns are tested in
 * the select list.
 */

#include "codegen/jit/kernel_cache.hpp"
#include "codegen/jit/nvrtc_compiler.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <expression_evaluator/expression_evaluator_strategy.hpp>
#include <utils/expression_evaluator_strategies.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>

#include <cstdint>
#include <optional>
#include <string>

namespace {

using sirius::test::execution_path;

/**
 * A table of 9000 rows whose columns hold a few thousand distinct values each, NULLs in `x` and
 * `s`, and a NaN and both zeros in `f`, and a parquet file with a DECIMAL(38,4) column.
 */
class NvrtcInListFixture : public sirius::test::GpuExecutionFixture {
 public:
  NvrtcInListFixture()
  {
    run_ok("SET gpu_execution = false;");
    run_ok(
      "CREATE TABLE t AS SELECT i::INTEGER AS id,"
      " CASE WHEN i % 11 = 0 THEN NULL ELSE (i % 6100)::INTEGER END AS x,"
      " CASE WHEN i % 13 = 0 THEN NULL ELSE 'row' || lpad((i % 700)::VARCHAR, 3, '0') || 'tail'"
      " END AS s,"
      " CAST((i % 4000) * 0.25 AS DECIMAL(18,2)) AS d,"
      " CASE i % 9 WHEN 0 THEN 'NaN'::DOUBLE WHEN 1 THEN -0.0::DOUBLE ELSE (i % 3000) * 0.5 END"
      " AS f,"
      " DATE '2020-01-01' + (i % 5000)::INTEGER AS dt,"
      " TIMESTAMP '2020-01-01 00:00:00' + INTERVAL (i % 5000) HOUR AS ts"
      " FROM range(9000) r(i);");
    // A DECIMAL of more than 18 digits reaches the GPU only from parquet.
    run_ok(
      "COPY (SELECT i::INTEGER AS id,"
      " CAST((i % 4000)::HUGEINT * 100000000000000000000 AS DECIMAL(38,4)) AS w"
      " FROM range(9000) r(i)) TO " +
      _dir.file_literal("wide.parquet") + " (FORMAT PARQUET);");
    run_ok("CHECKPOINT;");
    run_ok("SET gpu_execution = true;");
    _strategy.emplace(*con, sirius::expression_evaluator_strategy::NVRTC_JIT);
  }

  /** The SQL that scans `id` and the DECIMAL(38,4) column `w`. */
  [[nodiscard]] std::string wide_table() const
  {
    return "read_parquet(" + _dir.file_literal("wide.parquet") + ")";
  }

 private:
  sirius::test::scratch_dir _dir{"nvrtc_in_list"};
  std::optional<sirius::test::scoped_expression_evaluator_strategy> _strategy;
};

/** The comma-separated values `make(1), ..., make(count)`. */
template <typename MakeValue>
[[nodiscard]] std::string list_of(int count, MakeValue make)
{
  std::string list;
  for (int i = 1; i <= count; ++i) {
    if (i > 1) { list += ", "; }
    list += make(i);
  }
  return list;
}

/** The multiples of three `3, 6, ..., 3 * count`. */
[[nodiscard]] std::string multiples_of_three(int count)
{
  return list_of(count, [](int i) { return std::to_string(3 * i); });
}

[[nodiscard]] std::uint64_t kernels_loaded() { return codegen::jit::compile_stats().loads; }

}  // namespace

TEST_CASE_METHOD(NvrtcInListFixture,
                 "nvrtc_jit filters by an integer IN list of every length from 2 to 40",
                 "[integration][gpu_execution][nvrtc_jit][in_list]")
{
  for (int length = 2; length <= 40; ++length) {
    expect_result_matches_cpu(
      "SELECT count(*), sum(id) FROM t WHERE x + 0 IN (" + multiples_of_three(length) + ");",
      execution_path::gpu);
  }
}

TEST_CASE_METHOD(NvrtcInListFixture,
                 "nvrtc_jit runs long IN lists of every length through one kernel",
                 "[integration][gpu_execution][nvrtc_jit][in_list]")
{
  auto const query = [](int length) {
    return "SELECT count(*), sum(id) FROM t WHERE x + 0 IN (" + multiples_of_three(length) + ");";
  };
  // Twice, so that everything the query needs besides the predicate kernel is loaded as well.
  codegen::jit::KernelCache::instance().clear();
  auto const loaded_before = kernels_loaded();
  expect_result_matches_cpu(query(100), execution_path::gpu);
  expect_result_matches_cpu(query(100), execution_path::gpu);
  auto const loaded_by_first = kernels_loaded();
  // A kernel evaluated the predicate; the materialize path would have loaded none.
  CHECK(loaded_by_first > loaded_before);

  for (int const length : {33, 34, 40, 500, 2000}) {
    expect_result_matches_cpu(query(length), execution_path::gpu);
  }
  CHECK(kernels_loaded() == loaded_by_first);
}

TEST_CASE_METHOD(NvrtcInListFixture,
                 "nvrtc_jit returns DuckDB's NULLs for IN and NOT IN over long lists",
                 "[integration][gpu_execution][nvrtc_jit][in_list]")
{
  auto const values = multiples_of_three(300);
  expect_result_matches_cpu("SELECT id, x + 0 IN (" + values + ") FROM t;", execution_path::gpu);
  expect_result_matches_cpu("SELECT id, x + 0 NOT IN (" + values + ") FROM t;",
                            execution_path::gpu);
  expect_result_matches_cpu("SELECT id, x + 0 IN (NULL, " + values + ", NULL) FROM t;",
                            execution_path::gpu);
  expect_result_matches_cpu("SELECT id, x + 0 NOT IN (" + values + ", NULL) FROM t;",
                            execution_path::gpu);
  expect_result_matches_cpu("SELECT count(*) FROM t WHERE x + 0 NOT IN (" + values + ");",
                            execution_path::gpu);
  expect_result_matches_cpu("SELECT count(*) FROM t WHERE x + 0 NOT IN (" + values + ", NULL);",
                            execution_path::gpu);
  // A bare nullable column in the select list.
  expect_result_matches_cpu("SELECT id, x IN (" + values + "), x NOT IN (" + values + ") FROM t;",
                            execution_path::gpu);
}

TEST_CASE_METHOD(NvrtcInListFixture,
                 "nvrtc_jit matches long string IN lists by their bytes",
                 "[integration][gpu_execution][nvrtc_jit][in_list]")
{
  auto const row_names = [](int count) {
    return list_of(count, [](int i) {
      auto const digits = std::to_string(i - 1);
      return "'row" + std::string(3 - digits.size(), '0') + digits + "'";
    });
  };
  for (int const length : {2, 8, 9, 400}) {
    expect_result_matches_cpu(
      "SELECT count(*), sum(id) FROM t WHERE substring(s, 1, 6) IN (" + row_names(length) + ");",
      execution_path::gpu);
  }
  expect_result_matches_cpu(
    "SELECT id, substring(s, 1, 6) NOT IN (" + row_names(400) + ", NULL) FROM t;",
    execution_path::gpu);
  // Values of other lengths than the probe's, the empty string among them.
  expect_result_matches_cpu("SELECT id, s IN ('', 'row', 'row001tail', 'row002tail!', " +
                              row_names(20) + ", 'row699tail') FROM t;",
                            execution_path::gpu);
}

TEST_CASE_METHOD(NvrtcInListFixture,
                 "nvrtc_jit evaluates long DECIMAL, DOUBLE, DATE and TIMESTAMP IN lists",
                 "[integration][gpu_execution][nvrtc_jit][in_list]")
{
  auto const decimals =
    list_of(60, [](int i) { return std::to_string(i * 7) + "." + (i % 2 == 0 ? "25" : "50"); });
  expect_result_matches_cpu(
    "SELECT id, d IN (" + decimals + "), d NOT IN (" + decimals + ", NULL) FROM t;",
    execution_path::gpu);

  auto const wide = list_of(
    60, [](int i) { return std::to_string(i * 13) + "00000000000000000000::DECIMAL(38,4)"; });
  expect_result_matches_cpu("SELECT id, w IN (" + wide + ") FROM " + wide_table() + ";",
                            execution_path::gpu);

  // NaN equals NaN and -0.0 equals 0.0, as in DuckDB.
  auto const doubles = list_of(60, [](int i) { return std::to_string(i * 4) + ".5"; });
  expect_result_matches_cpu(
    "SELECT id, f IN (" + doubles + ", 'NaN'::DOUBLE, 0.0), f IN (" + doubles + ") FROM t;",
    execution_path::gpu);

  auto const dates =
    list_of(60, [](int i) { return "DATE '2020-01-01' + " + std::to_string(i * 31); });
  expect_result_matches_cpu("SELECT id, dt IN (" + dates + ") FROM t;", execution_path::gpu);

  auto const timestamps = list_of(60, [](int i) {
    return "TIMESTAMP '2020-01-01 00:00:00' + INTERVAL " + std::to_string(i * 17) + " HOUR";
  });
  expect_result_matches_cpu(
    "SELECT id, ts IN (" + timestamps + "), ts NOT IN (" + timestamps + ") FROM t;",
    execution_path::gpu);
}

TEST_CASE_METHOD(NvrtcInListFixture,
                 "nvrtc_jit evaluates a long IN list inside CASE and under AND and OR",
                 "[integration][gpu_execution][nvrtc_jit][in_list]")
{
  auto const values = multiples_of_three(200);
  expect_result_matches_cpu(
    "SELECT id, CASE WHEN x + 0 IN (" + values + ") THEN x ELSE -1 END FROM t;",
    execution_path::gpu);
  expect_result_matches_cpu(
    "SELECT count(*), sum(id) FROM t WHERE id % 3 = 1 AND x + 0 IN (" + values + ");",
    execution_path::gpu);
  expect_result_matches_cpu(
    "SELECT count(*), sum(id) FROM t WHERE id % 97 = 1 OR x + 0 IN (" + values + ");",
    execution_path::gpu);
  // A list with a column and an expression among its constants.
  expect_result_matches_cpu("SELECT id, x + 0 IN (" + values + ", id, id % 50 + 1) FROM t;",
                            execution_path::gpu);
}
