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
 * @file test_gpu_execution_row_selectors.cpp
 * @brief GPU-vs-CPU correctness for grouped aggregates that pick a row: FIRST and LAST under a
 * FILTER or several ORDER BYs, the arg_min and arg_max family, and any_value.
 *
 * `compare_gpu_vs_cpu` asserts a GPU execution with no fallback before comparing against the CPU
 * run. Every ORDER BY here names one row per group, so the CPU answer is fixed.
 */

#include <catch.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/scoped_sirius_setting.hpp>
#include <utils/scoped_temp_directory.hpp>

#include <cstdint>
#include <string>

namespace {

/// Every group holds distinct `t` and distinct `u`. Group 1's first row under `t` has a NULL `v`
/// and a FALSE `p`. Group 2 has no row with `p` TRUE, one FALSE and one NULL. Group 3 is a lone row
/// with a NULL `t`. `o` has at most one non-NULL value per group, and none in group 2.
class RowSelectorFixture : public sirius::test::GpuExecutionFixture {
 public:
  RowSelectorFixture()
  {
    run_ok(
      "CREATE TABLE sel (k INTEGER, t INTEGER, v INTEGER, w INTEGER, u INTEGER, p BOOLEAN, "
      "s VARCHAR, o INTEGER);");
    run_ok(
      "INSERT INTO sel VALUES "
      "(1, 1,    NULL, 100,  5, false, 'x1', NULL),"
      "(1, 2,    20,   200,  9, true,  'x2', 7),"
      "(1, 3,    30,   300,  1, true,  'X3', NULL),"
      "(1, NULL, 40,   NULL, 7, true,  'x4', NULL),"
      "(2, NULL, 50,   500,  3, false, 'y1', NULL),"
      "(2, 5,    NULL, 600,  4, NULL,  'y2', NULL),"
      "(3, NULL, 70,   700,  2, true,  'z1', 9);");
    // Ties on `t` that `u` breaks: DuckDB feeds an ordered arg_min its rows in `u` order and keeps
    // the first of equal `t`.
    run_ok("CREATE TABLE sel_tie (k INTEGER, t INTEGER, u INTEGER, v INTEGER);");
    run_ok(
      "INSERT INTO sel_tie VALUES (1, 1, 1, 10), (1, 1, 5, 20), (1, 2, 9, 30), "
      "(2, NULL, 6, 60), (2, 3, 2, 40), (2, 3, 8, 50);");
    // In every group the smallest `a` and the smallest `b` sit on different rows.
    run_ok("CREATE TABLE sel_pair (k INTEGER, a INTEGER, b INTEGER);");
    run_ok(
      "INSERT INTO sel_pair VALUES (1, 10, 1), (1, 1, 10), (2, 5, 6), (2, 6, 5), (3, 2, 9), "
      "(3, 9, 2), (3, 4, 4);");
    run_ok("CREATE TABLE sel_mode (k INTEGER, x VARCHAR);");
    run_ok(
      "INSERT INTO sel_mode VALUES (1, 'a'), (1, 'b'), (1, 'b'), (2, 'c'), (2, 'c'), (2, 'c'), "
      "(2, 'a'), (2, 'a'), (3, NULL), (3, NULL), (3, 'd'), (4, NULL);");
    // Group 1's first row under `t` has a NULL `l`, and group 2's an empty one.
    run_ok(
      "COPY (SELECT * FROM (VALUES (1, 1, NULL::BIGINT[]), (1, 2, [20, 200]), (1, 3, [30]), "
      "(2, 5, []), (2, 6, [50, NULL]), (3, NULL, [70])) v(k, t, l)) TO '" +
      temp.directory + "/sel_list.parquet' (FORMAT PARQUET);");
    run_ok("CHECKPOINT;");
  }

 protected:
  sirius::test::scoped_temp_directory temp;
  /// Parquet, because the DuckDB-native scan does not read a LIST column.
  std::string const sel_list = "read_parquet('" + temp.directory + "/sel_list.parquet')";
};

/// Two million rows over a thousand keys, with `t` and `u` distinct. Groups with `k % 10 = 0` have
/// eligible `p` rows only after row 1,800,000, so in late scan batches, and groups with
/// `k % 10 = 1` have none. `sel_typed` carries the same rows as DECIMAL, VARCHAR and DATE, and
/// `sel_list_big` as a LIST.
class RowSelectorBulkFixture : public sirius::test::GpuExecutionFixture {
 public:
  RowSelectorBulkFixture()
  {
    run_ok(
      "CREATE TABLE sel_big AS SELECT i % 1000 AS k, (i * 7919) % 2000003 AS t, "
      "CASE WHEN i % 7 = 0 THEN NULL ELSE i END AS v, i AS w, (i * 104729) % 2000003 AS u, "
      "(i % 1000 % 10 <> 1) AND (i % 1000 % 10 <> 0 OR i > 1800000) AS p "
      "FROM range(2000000) r(i);");
    run_ok(
      "CREATE TABLE sel_typed AS SELECT k, t, u, p, CAST(v AS DECIMAL(18, 2)) AS d, "
      "CAST(w AS VARCHAR) AS s, DATE '2000-01-01' + CAST(w % 3650 AS INTEGER) AS dt FROM sel_big;");
    run_ok(
      "COPY (SELECT k, t, "
      "CASE WHEN v IS NULL THEN NULL WHEN w % 5 = 0 THEN []::BIGINT[] ELSE [v, w] END AS l "
      "FROM sel_big) TO '" +
      temp.directory + "/sel_list_big.parquet' (FORMAT PARQUET);");
    run_ok("CHECKPOINT;");
  }

 protected:
  sirius::test::scoped_temp_directory temp;
  std::string const sel_list_big = "read_parquet('" + temp.directory + "/sel_list_big.parquet')";
};

}  // namespace

TEST_CASE_METHOD(RowSelectorFixture,
                 "gpu_execution FIRSTs under different ORDER BYs run on the GPU",
                 "[integration][gpu_execution][aggregate][row_selector]")
{
  // Group 1 keeps w = 200 for the largest u, from a row that is not the first under t.
  SECTION("two orders")
  {
    compare_gpu_vs_cpu(
      "SELECT k, first(v ORDER BY t), first(w ORDER BY u DESC), sum(w) FROM sel GROUP BY k");
  }

  // LAST is a FIRST under the reversed order, so the pair is two selectors.
  SECTION("the OHLC pair beside other aggregates")
  {
    compare_gpu_vs_cpu(
      "SELECT k, first(v ORDER BY t), last(v ORDER BY t), min(v), max(v), count(*) FROM sel "
      "GROUP BY k");
  }

  // 'none' lies between the smallest and largest `s`, so the scan statistics cannot prune it.
  SECTION("no rows")
  {
    compare_gpu_vs_cpu(
      "SELECT k, first(w ORDER BY t) FILTER (WHERE p), arg_min(v, t), last(v ORDER BY t) FROM sel "
      "WHERE s = 'none' GROUP BY k");
  }
}

TEST_CASE_METHOD(RowSelectorFixture,
                 "gpu_execution FIRST with a FILTER runs on the GPU",
                 "[integration][gpu_execution][aggregate][row_selector]")
{
  // Ignoring the filter keeps w = 100 for group 1, and masking the value instead keeps NULL. Group
  // 2 has no eligible row, so it is NULL. The SUM beside it shares the predicate.
  SECTION("beside a filtered SUM")
  {
    compare_gpu_vs_cpu(
      "SELECT k, first(w ORDER BY t) FILTER (WHERE p), sum(u) FILTER (WHERE p) FROM sel GROUP BY "
      "k");
  }

  SECTION("unordered, over a VARCHAR")
  {
    compare_gpu_vs_cpu(
      "SELECT k, first(s ORDER BY t) FILTER (WHERE p), first(s) FILTER (WHERE t = 1) FROM sel "
      "GROUP BY k");
  }

  // Opposite filters must not share a selector.
  SECTION("two FILTERs")
  {
    compare_gpu_vs_cpu(
      "SELECT k, first(v ORDER BY t) FILTER (WHERE p), first(w ORDER BY t) FILTER (WHERE NOT p) "
      "FROM sel GROUP BY k");
  }
}

TEST_CASE_METHOD(RowSelectorFixture,
                 "gpu_execution arg_min and arg_max run on the GPU",
                 "[integration][gpu_execution][aggregate][row_selector]")
{
  // arg_min skips a NULL v where arg_min_null keeps it (group 1: 20 against NULL), and neither
  // takes a NULL t (group 3).
  SECTION("the min forms")
  {
    compare_gpu_vs_cpu(
      "SELECT k, arg_min(v, t), argmin(v, t), min_by(v, t), arg_min_null(v, t), "
      "arg_min_null(w, t) FROM sel GROUP BY k");
  }

  // Reversed, a NULL t would sort first.
  SECTION("the max forms")
  {
    compare_gpu_vs_cpu(
      "SELECT k, arg_max(v, t), argmax(v, t), max_by(v, t), arg_max_null(v, t) FROM sel GROUP BY "
      "k");
  }

  // Group 2's largest u has a NULL v, which arg_max skips (50) and arg_max_null keeps (NULL).
  SECTION("the max forms skip a NULL value")
  {
    compare_gpu_vs_cpu(
      "SELECT k, arg_max(v, u), argmax(v, u), max_by(v, u), arg_max_null(v, u) FROM sel GROUP BY "
      "k");
  }

  SECTION("with a FILTER")
  {
    compare_gpu_vs_cpu("SELECT k, arg_min(w, u) FILTER (WHERE p) FROM sel GROUP BY k");
  }

  // Group 3's only p row has a NULL t, and group 1's first row with t <> 2 has a NULL v, so the
  // FILTER must narrow the NULL checks rather than replace them.
  SECTION("a FILTER on top of the NULL checks")
  {
    compare_gpu_vs_cpu(
      "SELECT k, arg_min(v, t) FILTER (WHERE p), arg_min(v, t) FILTER (WHERE t <> 2) FROM sel "
      "GROUP BY k");
  }

  // The function's own ORDER BY breaks ties on t in its own direction, for the max forms too.
  SECTION("with its own ORDER BY")
  {
    compare_gpu_vs_cpu(
      "SELECT k, arg_min_null(v, t ORDER BY u DESC), arg_max_null(v, t ORDER BY u DESC), "
      "arg_min(v, t ORDER BY u DESC) FROM sel_tie GROUP BY k");
  }
}

// DuckDB's answer on tied counts depends on its hash aggregate's output order, so every group here
// has one most frequent value. NULLs are the most frequent in group 3 and are skipped.
TEST_CASE_METHOD(RowSelectorFixture,
                 "gpu_execution mode runs on the GPU",
                 "[integration][gpu_execution][aggregate][row_selector]")
{
  compare_gpu_vs_cpu("SELECT k, mode(x) FROM sel_mode GROUP BY k");
}

// Three orders over one key column, each differing from the next in one modifier: NULL placement
// (first two) or direction (last two). Neither pair may share a sort.
TEST_CASE_METHOD(RowSelectorFixture,
                 "gpu_execution FIRSTs over one key column that differ in one modifier",
                 "[integration][gpu_execution][aggregate][row_selector]")
{
  compare_gpu_vs_cpu(
    "SELECT k, first(v ORDER BY t NULLS FIRST), first(w ORDER BY t NULLS LAST), "
    "first(u ORDER BY t DESC NULLS LAST) FROM sel GROUP BY k");
}

// A LIST value is carried through the selector's gather like any other column.
TEST_CASE_METHOD(RowSelectorFixture,
                 "gpu_execution NULL-keeping selectors over a LIST run on the GPU",
                 "[integration][gpu_execution][aggregate][row_selector][list]")
{
  compare_gpu_vs_cpu("SELECT k, first(l ORDER BY t), last(l ORDER BY t), arg_min_null(l, t) FROM " +
                     sel_list + " GROUP BY k");
}

TEST_CASE_METHOD(RowSelectorFixture,
                 "gpu_execution any_value runs on the GPU",
                 "[integration][gpu_execution][aggregate][row_selector]")
{
  // Ordered, it skips group 1's NULL v at the smallest t.
  SECTION("ordered")
  {
    compare_gpu_vs_cpu("SELECT k, any_value(v ORDER BY t) FROM sel GROUP BY k");
  }

  // Unordered, any non-NULL value is correct. `o` has at most one per group, and NOT p drops it.
  SECTION("unordered")
  {
    compare_gpu_vs_cpu(
      "SELECT k, any_value(o), any_value(o) FILTER (WHERE p), any_value(o) FILTER (WHERE NOT p) "
      "FROM sel GROUP BY k");
  }

  // DuckDB takes each value from the first row it reads, so with no NULL the values share a row.
  // The join keeps a group only when its (a, b) is one of its rows.
  SECTION("unordered over several values with no NULL reads one row")
  {
    compare_gpu_vs_cpu(
      "SELECT count(*) FROM (SELECT k, any_value(a) AS a, any_value(b) AS b FROM sel_pair "
      "GROUP BY k) r JOIN sel_pair s ON s.k = r.k AND s.a = r.a AND s.b = r.b");
  }

  // Each (k, w) group is one row.
  SECTION("unordered over a collated VARCHAR")
  {
    compare_gpu_vs_cpu(
      "SELECT k, w, any_value(s COLLATE NOCASE), any_value(s COLLATE NOCASE) FILTER (WHERE p) "
      "FROM sel GROUP BY k, w");
  }
}

TEST_CASE_METHOD(RowSelectorBulkFixture,
                 "gpu_execution row selectors over many batches and merge partitions",
                 "[integration][gpu_execution][aggregate][row_selector]")
{
  sirius::test::scoped_sirius_setting batch_size{
    *con, "scan_task_batch_size", std::uint64_t{1048576}};
  sirius::test::scoped_sirius_setting partitions{*con, "hash_partition_bytes", std::uint64_t{1000}};
  compare_gpu_vs_cpu(
    "SELECT k, first(v ORDER BY t), first(w ORDER BY u DESC) FROM sel_big GROUP BY k");
  // `v` rises with the row and `u` does not, so two MINs would pick different rows. Counts 1000.
  compare_gpu_vs_cpu(
    "SELECT count(*) FROM (SELECT k, any_value(v) AS v, any_value(u) AS u FROM sel_big "
    "WHERE v IS NOT NULL GROUP BY k) r JOIN sel_big s ON s.k = r.k AND s.v = r.v AND s.u = r.u");
  compare_gpu_vs_cpu(
    "SELECT k, first(w ORDER BY t) FILTER (WHERE p), sum(u) FILTER (WHERE p) FROM sel_big GROUP BY "
    "k");
  compare_gpu_vs_cpu(
    "SELECT k, arg_min(v, t), arg_min_null(v, t), max_by(w, u) FROM sel_big GROUP BY k");
  // Three selectors ranked by `t` with different NULL checks: one local sort, three masks.
  compare_gpu_vs_cpu(
    "SELECT k, arg_max(v, t), arg_max(w, t) FILTER (WHERE p), arg_max(u, t) FROM sel_big "
    "GROUP BY k");
  // last() ranks a partial with no eligible row, whose key is NULL, first: a merge that ignored the
  // carried mask would keep it for k % 10 = 0.
  compare_gpu_vs_cpu(
    "SELECT k, last(w ORDER BY t) FILTER (WHERE p), arg_max(w, t) FILTER (WHERE p) FROM sel_big "
    "GROUP BY k");
  // With no request, a lone FILTERed FIRST must not keep an arbitrary partial, which is NULL for
  // most keys. Each k has one row with w >= 1999000.
  compare_gpu_vs_cpu("SELECT k, first(w) FILTER (WHERE w >= 1999000) FROM sel_big GROUP BY k");
  // Two unordered FIRSTs with different FILTERs share the merge's row positions and mask them
  // apart. Each k has one eligible row for each, in the first and last scan batches.
  compare_gpu_vs_cpu(
    "SELECT k, first(w) FILTER (WHERE w >= 1999000), first(u) FILTER (WHERE w < 1000) FROM "
    "sel_big GROUP BY k");
  // NULLIFY gathers of VARCHAR, DECIMAL and DATE columns through the merge.
  compare_gpu_vs_cpu(
    "SELECT k, last(s ORDER BY t) FILTER (WHERE p), arg_min(d, t), max_by(dt, u) FROM sel_typed "
    "GROUP BY k");
  compare_gpu_vs_cpu("SELECT k, first(l ORDER BY t), last(l ORDER BY t), arg_min_null(l, t) FROM " +
                     sel_list_big + " GROUP BY k");
  // Each value is its own key, so the partials are the output: a partition's lone batch passes
  // through the merge as is, and several merge with no projection after.
  compare_gpu_vs_cpu(
    "SELECT k, first(t ORDER BY t), last(u ORDER BY u), first(v ORDER BY v DESC) FROM sel_big "
    "GROUP BY k");
}

TEST_CASE_METHOD(RowSelectorFixture,
                 "gpu_execution unsupported row selectors fall back at plan time",
                 "[integration][gpu_execution][aggregate][row_selector]")
{
  SECTION("the N-row arg_min")
  {
    expect_plan_fallback_matches_cpu("SELECT k, arg_min(v, t, 2) FROM sel GROUP BY k");
  }

  // These rank a NULL t last instead of skipping it, unlike arg_min and arg_min_null.
  SECTION("the nulls_last forms")
  {
    expect_plan_fallback_matches_cpu(
      "SELECT k, arg_min_nulls_last(v, t), arg_max_nulls_last(v, t) FROM sel GROUP BY k");
  }

  // Only v = 30 passes, so the CPU answer is fixed.
  SECTION("an ungrouped FILTER")
  {
    expect_plan_fallback_matches_cpu("SELECT first(v) FILTER (WHERE v = 30) FROM sel");
  }

  // A collated min binds as arg_min over lower(s), which the GPU folds differently (#2598).
  SECTION("collated min and max")
  {
    expect_plan_fallback_matches_cpu(
      "SELECT k, min(s COLLATE NOCASE), max(s COLLATE NOCASE) FROM sel GROUP BY k");
  }

  SECTION("an ordered FIRST over grouping sets")
  {
    expect_plan_fallback_matches_cpu("SELECT k, first(v ORDER BY t) FROM sel GROUP BY ROLLUP (k)");
  }

  // The decode leaves an unordered any_value over a nested value alone, so it falls back. Each
  // (k, w) group is one row.
  SECTION("an unordered any_value over a STRUCT")
  {
    expect_plan_fallback_matches_cpu("SELECT k, w, any_value({'v': v}) FROM sel GROUP BY k, w");
  }

  // The eligibility mask would test the STRUCT for NULL, which cuDF's AST cannot do.
  SECTION("a NULL-skipping selector over a STRUCT")
  {
    auto const* query = GENERATE("SELECT k, arg_max({'a': v}, t) FROM sel GROUP BY k",
                                 "SELECT k, any_value({'a': v} ORDER BY t) FROM sel GROUP BY k");
    expect_plan_fallback_matches_cpu(query);
  }

  SECTION("a NULL-skipping selector over a LIST")
  {
    auto const* selector = GENERATE("arg_max(l, t)", "any_value(l ORDER BY t)");
    expect_plan_fallback_matches_cpu(std::string("SELECT k, ") + selector + " FROM " + sel_list +
                                     " GROUP BY k");
  }

  SECTION("a NULL-keeping selector over a STRUCT still runs on the GPU")
  {
    compare_gpu_vs_cpu("SELECT k, arg_max_null({'a': v}, t) FROM sel GROUP BY k");
  }
}
