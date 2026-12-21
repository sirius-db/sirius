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

// transparent/push_narrowing_expressions.hpp through the optimizer hook: the GPU returns the CPU's
// rows with `enable_narrowing_expression_pushdown` on and off, and the rewrite fires only when on.

#include <catch.hpp>
#include <duckdb.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/log_test_utils.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/scoped_sirius_setting.hpp>

#include <cstddef>
#include <string>

namespace {

/// Parquet files behind views, as Sirius plans TPC-H. `items` is two files, so the statistics that
/// prove a DECIMAL product cannot overflow are the ones Sirius merges from the footers.
///
/// Only the even keys have a row in `evens`. Rows 2 to 5 hold the largest values, each on a row the
/// join keeps (even) and on one it drops (odd); in `a_over` the dropped row holds one more, so
/// `a_over * b` overflows on a row the original plan never computes.
class NarrowingPushdownFixture : public sirius::test::GpuExecutionFixture {
 public:
  NarrowingPushdownFixture()
  {
    sirius::test::scoped_sirius_setting const cpu{*con, "gpu_execution", false};
    run_ok(
      "CREATE TEMP TABLE item_rows AS SELECT * EXCLUDE (i), CASE WHEN i = 3 THEN "
      "10000000.02::DECIMAL(10, 2) ELSE a END AS a_over FROM (SELECT i, (i % 1000)::BIGINT AS k, "
      "CASE WHEN i IN (2, 3) THEN 10000000.01::DECIMAL(10, 2) WHEN i IN (4, 5) THEN "
      "-10000000.01::DECIMAL(10, 2) ELSE (((i * 37) % 20001 - 10000) / 100.0)::DECIMAL(10, 2) END "
      "AS a, CASE WHEN i IN (2, 3, 4, 5) THEN 9999999.99::DECIMAL(9, 2) WHEN i % 13 = 0 THEN NULL "
      "ELSE (((i * 53) % 2001 - 1000) / 100.0)::DECIMAL(9, 2) END AS b, CASE WHEN i % 5 = 0 THEN "
      "NULL ELSE (((i * 37) % 20001 - 10000) / 100.0)::DECIMAL(15, 2) END AS s1, CASE WHEN i % 6 "
      "= 0 THEN NULL ELSE (((i * 53) % 201 - 100) / 100.0)::DECIMAL(15, 2) END AS s2, (((i * 29) "
      "% 10001 - 5000) / 100.0)::DECIMAL(15, 2) AS s3, CASE WHEN i % 8 = 0 THEN NULL ELSE ((i % "
      "50) + 1)::DECIMAL(15, 2) END AS s4, CASE WHEN i = 9 THEN 1e308 WHEN i = 11 THEN "
      "'NaN'::DOUBLE WHEN i = 13 THEN '-Infinity'::DOUBLE WHEN i % 31 = 0 THEN NULL ELSE ((i * "
      "41) % 2001 - 1000) / 4.0 END AS f1, CASE WHEN i = 9 THEN 1e308 ELSE ((i * 43) % 201 - "
      "100) / 8.0 END AS f2 FROM range(4000) t(i))");
    auto const even = sirius::test::sql_literal(dir.file("items_even.parquet"));
    auto const odd  = sirius::test::sql_literal(dir.file("items_odd.parquet"));
    run_ok("COPY (FROM item_rows WHERE k % 2 = 0) TO " + even + " (FORMAT parquet)");
    run_ok("COPY (FROM item_rows WHERE k % 2 = 1) TO " + odd + " (FORMAT parquet)");
    run_ok("CREATE VIEW items AS FROM read_parquet([" + even + ", " + odd + "])");
    auto const evens = sirius::test::sql_literal(dir.file("evens.parquet"));
    run_ok(
      "COPY (SELECT (2 * i)::BIGINT AS even_k, (i % 7)::INTEGER AS g, ((i % 9) - "
      "4)::DECIMAL(9, 2) AS weight FROM range(500) t(i)) TO " +
      evens + " (FORMAT parquet)");
    run_ok("CREATE VIEW evens AS FROM read_parquet(" + evens + ")");
  }

  /// The expressions the rewrite moved while @p run ran, from its log line.
  template <typename Run>
  static std::size_t moved_during(Run&& run)
  {
    sirius::test::scoped_recording_log_sink logs{"info"};
    run();
    std::size_t moved         = 0;
    std::string const prefix  = "Moved ";
    std::string const subject = " projection expression(s) below an inner join";
    for (auto const& record : logs.records()) {
      if (record.message.starts_with(prefix) && record.message.ends_with(subject)) {
        moved += std::stoul(record.message.substr(prefix.size()));
      }
    }
    return moved;
  }

  /// The GPU's rows against the CPU's with the setting on, where the rewrite moves @p moved
  /// expressions, and off, where it moves none.
  void compare_on_and_off(std::size_t moved,
                          std::string const& select_list,
                          std::string const& also = "")
  {
    auto const query = "select g, count(*), count(e), min(e), max(e), sum(e)" + also +
                       " from (select g, " + select_list +
                       " from items join evens on even_k = k) group by g";
    INFO(query);
    CHECK(moved_during([&] { compare_gpu_vs_cpu(query); }) == moved);
    sirius::test::scoped_sirius_setting const off{
      *con, "enable_narrowing_expression_pushdown", false};
    CHECK(moved_during([&] { compare_gpu_vs_cpu(query); }) == 0);
  }

  sirius::test::scratch_dir dir{"narrowing_pushdown"};
};

}  // namespace

TEST_CASE_METHOD(NarrowingPushdownFixture,
                 "gpu_execution an expression computed below the inner join",
                 "[integration][gpu_execution][narrowing_expression_pushdown]")
{
  // TPC-H Q9's form, over inputs with NULLs and negative values.
  compare_on_and_off(1, "s1 * (1 - s2) - s3 * s4 as e");
  // The inputs' statistics reach exactly the largest DECIMAL(18, 4).
  compare_on_and_off(1, "a * b as e");
  // 1e308 squared, NaN and an infinity, all on rows the join drops.
  compare_on_and_off(1, "f1 * f2 as e");
}

TEST_CASE_METHOD(NarrowingPushdownFixture,
                 "gpu_execution an expression that stays above the inner join",
                 "[integration][gpu_execution][narrowing_expression_pushdown]")
{
  // A row the join drops holds a product past the largest DECIMAL(18, 4).
  compare_on_and_off(0, "a_over * b as e");
  // Inputs from both join sides.
  compare_on_and_off(0, "a * weight as e");
  // An input the projection also returns.
  compare_on_and_off(0, "s1 * s2 as e, s2", ", max(s2)");
}

TEST_CASE_METHOD(NarrowingPushdownFixture,
                 "gpu_execution a join retaining only one percent of the input",
                 "[integration][gpu_execution][narrowing_expression_pushdown]")
{
  // Spread ten keys over the full range so a min/max filter cannot prune most inputs.
  auto const sparse = sirius::test::sql_literal(dir.file("sparse.parquet"));
  run_ok(
    "COPY (SELECT (111 * i)::BIGINT AS even_k, (i % 7)::INTEGER AS g "
    "FROM range(10) t(i)) TO " +
    sparse + " (FORMAT parquet)");
  run_ok("CREATE OR REPLACE VIEW evens AS FROM read_parquet(" + sparse + ")");
  compare_on_and_off(0, "s1 * (1 - s2) - s3 * s4 as e");
}
