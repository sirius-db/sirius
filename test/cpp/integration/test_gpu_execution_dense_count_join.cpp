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

#include <catch.hpp>
#include <utils/dynamic_filter_test_utils.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/scoped_sirius_setting.hpp>

#include <optional>
#include <string>

namespace {

class DenseCountJoinFixture : public sirius::test::GpuExecutionFixture {
 public:
  DenseCountJoinFixture()
  {
    enable_guard.emplace(*con, "enable_dense_count_join", true);
    run_ok("CREATE TABLE cust (c_id INTEGER, c_grp INTEGER);");
    run_ok(
      "INSERT INTO cust VALUES (1, 0), (2, 1), (3, 0), (3, 1), (4, 0), (5, 1), (6, 0), (7, 1), "
      "(8, 0), (NULL, 0), (NULL, 1);");
    run_ok("CREATE TABLE ord (o_id BIGINT, o_cust INTEGER, o_val INTEGER);");
    run_ok(
      "INSERT INTO ord VALUES (100, 2, 10), (101, 2, NULL), (102, 3, 11), (103, 5, 12), "
      "(104, 5, NULL), (105, 5, 13), (106, 42, 14), (107, NULL, 15);");
    run_ok("CHECKPOINT;");
  }

  // Run `query` fused, then on the unfused GPU join plan, each against CPU.
  void compare_fused_and_unfused(std::string const& query)
  {
    compare_gpu_vs_cpu(query);
    sirius::test::scoped_sirius_setting unfused{*con, "enable_dense_count_join", false};
    compare_gpu_vs_cpu(query);
  }

  std::optional<sirius::test::scoped_sirius_setting> enable_guard;
};

constexpr char const* having_counted_query =
  "SELECT c_id, count(t.o_cust) AS c_count FROM cust LEFT JOIN ("
  "  SELECT o_cust FROM ord GROUP BY o_cust HAVING count(*) > 1"
  ") t ON c_id = t.o_cust GROUP BY c_id";

}  // namespace

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: COUNT(col) grouped by the LEFT-join key",
                 "[integration][gpu_execution][dense_count_join]")
{
  compare_gpu_vs_cpu(
    "SELECT c_id, count(o_id) AS c_count FROM cust LEFT JOIN ord ON c_id = o_cust GROUP BY c_id");
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: COUNT(*) and nullable COUNT(col) semantics",
                 "[integration][gpu_execution][dense_count_join]")
{
  compare_gpu_vs_cpu(
    "SELECT c_id, count(*) AS c_count FROM cust LEFT JOIN ord ON c_id = o_cust GROUP BY c_id");
  compare_gpu_vs_cpu(
    "SELECT c_id, count(o_val) AS c_count FROM cust LEFT JOIN ord ON c_id = o_cust GROUP BY "
    "c_id");
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: RIGHT-join orientation",
                 "[integration][gpu_execution][dense_count_join]")
{
  compare_gpu_vs_cpu(
    "SELECT c_id, count(o_id) AS c_count FROM ord RIGHT JOIN cust ON o_cust = c_id GROUP BY "
    "c_id");
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: full q13 distribution shape with ORDER BY",
                 "[integration][gpu_execution][dense_count_join]")
{
  compare_gpu_vs_cpu_ordered(
    "SELECT c_count, count(*) AS custdist FROM ("
    "  SELECT c_id, count(o_id) AS c_count FROM cust LEFT JOIN ord ON c_id = o_cust GROUP BY "
    "c_id"
    ") t GROUP BY c_count ORDER BY custdist DESC, c_count DESC");
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: a tiny histogram budget declines the fusion "
                 "at plan time",
                 "[integration][gpu_execution][dense_count_join]")
{
  sirius::test::scoped_sirius_setting budget{*con, "dense_count_join_max_bytes", std::uint64_t{8}};
  compare_gpu_vs_cpu(
    "SELECT c_id, count(o_id) AS c_count FROM cust LEFT JOIN ord ON c_id = o_cust GROUP BY c_id");
  compare_gpu_vs_cpu(
    "SELECT c_id, count(*) AS c_count FROM cust LEFT JOIN ord ON c_id = o_cust GROUP BY c_id");
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: sparse key domain takes the operator's runtime "
                 "sparse strategy",
                 "[integration][gpu_execution][dense_count_join]")
{
  run_ok("CREATE TABLE wide_cust (c_id INTEGER);");
  run_ok("INSERT INTO wide_cust VALUES (1), (2000000), (4000000), (6000000), (NULL);");
  run_ok("CREATE TABLE wide_ord (o_id BIGINT, o_cust INTEGER, o_val INTEGER);");
  run_ok(
    "INSERT INTO wide_ord VALUES (200, 2000000, 10), (201, 2000000, NULL), (202, 6000000, 11), "
    "(203, 42, 12), (204, NULL, 13);");
  run_ok("CHECKPOINT;");

  compare_gpu_vs_cpu(
    "SELECT c_id, count(o_id) AS c_count FROM wide_cust LEFT JOIN wide_ord ON c_id = o_cust "
    "GROUP BY c_id");
  compare_gpu_vs_cpu(
    "SELECT c_id, count(*) AS c_count FROM wide_cust LEFT JOIN wide_ord ON c_id = o_cust GROUP "
    "BY c_id");
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: disabled knob keeps the join plan correct",
                 "[integration][gpu_execution][dense_count_join]")
{
  sirius::test::scoped_sirius_setting disabled{*con, "enable_dense_count_join", false};
  compare_gpu_vs_cpu(
    "SELECT c_id, count(o_id) AS c_count FROM cust LEFT JOIN ord ON c_id = o_cust GROUP BY c_id");
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: scoped settings restore during unwinding",
                 "[integration][gpu_execution][dense_count_join]")
{
  auto sirius_ctx          = sirius::test::get_registered_sirius_context(*con);
  auto const enable_before = sirius_ctx->get_config().get_operator_params().enable_dense_count_join;
  auto const budget_before =
    sirius_ctx->get_config().get_operator_params().dense_count_join_max_bytes;

  struct forced_unwind {};
  try {
    sirius::test::scoped_sirius_setting disabled{*con, "enable_dense_count_join", false};
    sirius::test::scoped_sirius_setting budget{
      *con, "dense_count_join_max_bytes", std::uint64_t{8}};
    throw forced_unwind{};
  } catch (forced_unwind const&) {
  }

  CHECK(sirius_ctx->get_config().get_operator_params().enable_dense_count_join == enable_before);
  CHECK(sirius_ctx->get_config().get_operator_params().dense_count_join_max_bytes == budget_before);
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: runtime-empty sides",
                 "[integration][gpu_execution][dense_count_join]")
{
  // Keep scans nonempty at plan time so filters produce empty inputs at runtime.
  compare_gpu_vs_cpu(
    "SELECT c_id, count(o.o_id) AS c_count FROM cust "
    "LEFT JOIN (SELECT * FROM ord WHERE o_val > 1000000) o ON c_id = o.o_cust GROUP BY c_id");
  compare_gpu_vs_cpu(
    "SELECT c.c_id, count(o_id) AS c_count FROM (SELECT * FROM cust WHERE c_grp > 1000000) c "
    "LEFT JOIN ord ON c.c_id = o_cust GROUP BY c.c_id");
  compare_gpu_vs_cpu(
    "SELECT c.c_id, count(o.o_id) AS c_count FROM (SELECT * FROM cust WHERE c_grp > 1000000) c "
    "LEFT JOIN (SELECT * FROM ord WHERE o_val > 1000000) o ON c.c_id = o.o_cust "
    "GROUP BY c.c_id");
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: nested hash join on the counted side",
                 "[integration][gpu_execution][dense_count_join]")
{
  compare_fused_and_unfused(
    "SELECT c_id, count(o.o_id) AS c_count FROM cust LEFT JOIN ("
    "  SELECT o1.o_id, o1.o_cust FROM ord o1 JOIN ord o2 ON o1.o_cust = o2.o_cust"
    ") o ON c_id = o.o_cust GROUP BY c_id");
  compare_fused_and_unfused(
    "SELECT c_id, count(*) AS c_count FROM cust LEFT JOIN ("
    "  SELECT o1.o_id, o1.o_cust FROM ord o1 JOIN ord o2 ON o1.o_cust = o2.o_cust"
    ") o ON c_id = o.o_cust GROUP BY c_id");
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: nested hash join on the preserved side",
                 "[integration][gpu_execution][dense_count_join]")
{
  compare_fused_and_unfused(
    "SELECT c.c_id, count(o_id) AS c_count FROM ("
    "  SELECT c1.c_id FROM cust c1 JOIN cust c2 ON c1.c_grp = c2.c_grp"
    ") c LEFT JOIN ord ON c.c_id = o_cust GROUP BY c.c_id");
  compare_fused_and_unfused(
    "SELECT c.c_id, count(*) AS c_count FROM ("
    "  SELECT c1.c_id FROM cust c1 JOIN cust c2 ON c1.c_grp = c2.c_grp"
    ") c LEFT JOIN ord ON c.c_id = o_cust GROUP BY c.c_id");
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: GROUP BY + HAVING subquery on the counted side",
                 "[integration][gpu_execution][dense_count_join]")
{
  compare_fused_and_unfused(having_counted_query);
  compare_fused_and_unfused(
    "SELECT c_id, count(*) AS c_count FROM cust LEFT JOIN ("
    "  SELECT o_cust FROM ord GROUP BY o_cust HAVING count(*) > 1"
    ") t ON c_id = t.o_cust GROUP BY c_id");
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: merge fusion under a streaming root feeding "
                 "the join",
                 "[integration][gpu_execution][dense_count_join]")
{
  {
    sirius::test::scoped_sirius_setting fused{*con, "fuse_merge_pipelines", true};
    compare_gpu_vs_cpu(having_counted_query);
  }
  {
    sirius::test::scoped_sirius_setting unfused{*con, "fuse_merge_pipelines", false};
    compare_gpu_vs_cpu(having_counted_query);
  }
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: RIGHT-join orientation with a nested preserved "
                 "input",
                 "[integration][gpu_execution][dense_count_join]")
{
  compare_fused_and_unfused(
    "SELECT c.c_id, count(o_id) AS c_count FROM ord RIGHT JOIN ("
    "  SELECT c1.c_id FROM cust c1 JOIN cust c2 ON c1.c_grp = c2.c_grp"
    ") c ON o_cust = c.c_id GROUP BY c.c_id");
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: nested inputs that are empty at runtime",
                 "[integration][gpu_execution][dense_count_join]")
{
  // The nested join stays in the plan; its producer pipeline delivers no rows to the counted port.
  compare_fused_and_unfused(
    "SELECT c_id, count(o.o_id) AS c_count FROM cust LEFT JOIN ("
    "  SELECT o1.o_id, o1.o_cust FROM ord o1 JOIN ord o2 ON o1.o_cust = o2.o_cust"
    "  WHERE o1.o_val > 1000000"
    ") o ON c_id = o.o_cust GROUP BY c_id");
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: correlated join below the preserved input's root",
                 "[integration][gpu_execution][dense_count_join]")
{
  // A correlated EXISTS compared as a value keeps a MARK join under the input's FILTER root;
  // the planner declines the fused shape, so both runs execute the unfused GPU join plan and the
  // second is a control on a plan expected to be identical to the first. The build/probe-side
  // optimizer is disabled so the correlated subtree stays on the outer join's build side, where
  // its sizing partitions run before the join's task hint polls the MARK join; on the probe side
  // the hint reaches the unsized MARK join and the process aborts.
  sirius::test::disabled_optimizers_guard build_side_pin{*con, "build_side_probe_side"};
  compare_fused_and_unfused(
    "SELECT c.c_id, count(o_id) AS c_count FROM ord RIGHT JOIN ("
    "  SELECT c_id FROM cust c1 WHERE (EXISTS (SELECT 1 FROM cust c2"
    "    WHERE c2.c_grp = c1.c_grp AND c2.c_id > c1.c_id)) = (c_id % 2 = 0)"
    ") c ON o_cust = c.c_id GROUP BY c.c_id");
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: a counting RIGHT join that runs STANDARD over "
                 "several build batches",
                 "[integration][gpu_execution][dense_count_join]")
{
  // Every preserved key has two rows, 150000 rows apart, so they land in different build batches;
  // a one-byte hash-table budget keeps the counting join STANDARD.
  run_ok("CREATE TABLE dup_cust AS SELECT (i % 150000)::INTEGER c_id FROM range(300000) r(i);");
  run_ok(
    "CREATE TABLE many_ord AS SELECT i::BIGINT o_id, (i % 200000)::INTEGER o_cust "
    "FROM range(400000) r(i);");
  run_ok("CHECKPOINT;");
  sirius::test::scoped_sirius_setting unfused{*con, "enable_dense_count_join", false};
  sirius::test::scoped_setting const scan_batch{*con, "scan_task_batch_size", 65536};
  sirius::test::scoped_setting const concat_batch{*con, "concat_batch_bytes", 65536};
  sirius::test::scoped_setting const standard{*con, "max_build_hash_table_bytes", 1};
  compare_gpu_vs_cpu(
    "SELECT c_id, count(o_id) AS c_count FROM many_ord RIGHT JOIN dup_cust ON o_cust = c_id "
    "GROUP BY c_id");
  compare_gpu_vs_cpu(
    "SELECT c_id, count(*) AS c_count FROM many_ord RIGHT JOIN dup_cust ON o_cust = c_id "
    "GROUP BY c_id");
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: a streamed RIGHT join over several probe batches",
                 "[integration][gpu_execution][dense_count_join]")
{
  // The build fits, so the join runs BUILD_PROBE: the partition takes many probe batches, then one
  // task emits the build rows that none matched (c_id 100000 and up match no order).
  run_ok("CREATE TABLE dup_cust AS SELECT (i % 150000)::INTEGER c_id FROM range(300000) r(i);");
  run_ok(
    "CREATE TABLE some_ord AS SELECT i::BIGINT o_id, (i % 100000)::INTEGER o_cust, "
    "CASE WHEN i % 3 = 0 THEN NULL ELSE i END o_val FROM range(400000) r(i);");
  run_ok("CHECKPOINT;");
  sirius::test::scoped_sirius_setting unfused{*con, "enable_dense_count_join", false};
  sirius::test::scoped_setting const scan_batch{*con, "scan_task_batch_size", 65536};
  sirius::test::scoped_setting const concat_batch{*con, "concat_batch_bytes", 65536};
  compare_gpu_vs_cpu(
    "SELECT c_id, count(o_val) AS c_count FROM some_ord RIGHT JOIN dup_cust ON o_cust = c_id "
    "GROUP BY c_id");
  compare_gpu_vs_cpu(
    "SELECT c_id, count(*) AS c_count FROM some_ord RIGHT JOIN dup_cust ON o_cust = c_id "
    "GROUP BY c_id");
  compare_gpu_vs_cpu(
    "SELECT c_id, o_id, o_val FROM some_ord RIGHT JOIN dup_cust ON o_cust = c_id "
    "WHERE c_id % 1000 = 0");
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: a RIGHT join that does not stream its probe",
                 "[integration][gpu_execution][dense_count_join]")
{
  // The join of the streamed test, kept STANDARD two ways: by a build over the hash-table budget,
  // and by stream_right_joins off, which also leaves the count to a group-by above the join.
  run_ok("CREATE TABLE dup_cust AS SELECT (i % 150000)::INTEGER c_id FROM range(300000) r(i);");
  run_ok(
    "CREATE TABLE some_ord AS SELECT i::BIGINT o_id, (i % 100000)::INTEGER o_cust, "
    "CASE WHEN i % 3 = 0 THEN NULL ELSE i END o_val FROM range(400000) r(i);");
  run_ok("CHECKPOINT;");
  sirius::test::scoped_sirius_setting unfused{*con, "enable_dense_count_join", false};
  sirius::test::scoped_setting const scan_batch{*con, "scan_task_batch_size", 65536};
  sirius::test::scoped_setting const concat_batch{*con, "concat_batch_bytes", 65536};
  auto const compare = [&] {
    compare_gpu_vs_cpu(
      "SELECT c_id, o_id, o_val FROM some_ord RIGHT JOIN dup_cust ON o_cust = c_id "
      "WHERE c_id % 1000 = 0");
    compare_gpu_vs_cpu(
      "SELECT c_id, count(o_val) AS c_count FROM some_ord RIGHT JOIN dup_cust ON o_cust = c_id "
      "GROUP BY c_id");
  };
  SECTION("the build is over the hash-table budget")
  {
    sirius::test::scoped_setting const standard{*con, "max_build_hash_table_bytes", 1};
    compare();
  }
  SECTION("stream_right_joins is off")
  {
    sirius::test::scoped_sirius_setting probe_driven{*con, "stream_right_joins", false};
    compare();
  }
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: matched key with only NULL COUNT arguments",
                 "[integration][gpu_execution][dense_count_join]")
{
  // c_id 8 matches exactly one order, whose COUNT argument is NULL: a matched group with a
  // legitimate count of zero.
  run_ok("INSERT INTO ord VALUES (108, 8, NULL);");
  run_ok("CHECKPOINT;");

  compare_fused_and_unfused(
    "SELECT c_id, count(o_val) AS c_count FROM cust LEFT JOIN ord ON c_id = o_cust GROUP BY c_id");
  compare_fused_and_unfused(
    "SELECT c_id, count(*) AS c_count FROM cust LEFT JOIN ord ON c_id = o_cust GROUP BY c_id");
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: a counting RIGHT join with NULL keys, in several "
                 "STANDARD partitions, and with a side that is empty at runtime",
                 "[integration][gpu_execution][dense_count_join]")
{
  // One key in a thousand is NULL on either side, every customer id has two rows 150000 rows
  // apart, ids from 100000 up have no order, and every order of an id divisible by 7 has a NULL
  // o_val: a matched key whose count is zero.
  run_ok(
    "CREATE TABLE null_cust AS SELECT CASE WHEN i % 1000 = 999 THEN NULL ELSE "
    "(i % 150000)::INTEGER END c_id FROM range(300000) r(i);");
  run_ok(
    "CREATE TABLE null_ord AS SELECT i::BIGINT o_id, CASE WHEN i % 997 = 0 THEN NULL ELSE "
    "(i % 100000)::INTEGER END o_cust, CASE WHEN (i % 100000) % 7 = 0 OR i % 3 = 0 THEN NULL "
    "ELSE i END o_val FROM range(400000) r(i);");
  run_ok("CHECKPOINT;");
  sirius::test::scoped_sirius_setting unfused{*con, "enable_dense_count_join", false};
  // The customers stay the build side, whatever the filters below estimate.
  sirius::test::disabled_optimizers_guard build_side_pin{*con, "build_side_probe_side"};
  sirius::test::scoped_setting const scan_batch{*con, "scan_task_batch_size", 65536};
  sirius::test::scoped_setting const concat_batch{*con, "concat_batch_bytes", 65536};
  auto const compare_counts = [&](std::string const& orders, std::string const& customers) {
    for (auto const* count : {"count(o_val)", "count(*)"}) {
      compare_gpu_vs_cpu("SELECT c_id, " + std::string(count) + " AS c_count FROM " + orders +
                         " RIGHT JOIN " + customers + " ON o_cust = c_id GROUP BY c_id");
    }
  };

  SECTION("BUILD_PROBE over many probe batches") { compare_counts("null_ord", "null_cust"); }
  SECTION("STANDARD in several partitions")
  {
    sirius::test::scoped_setting const standard{*con, "max_build_hash_table_bytes", 1};
    sirius::test::scoped_setting const partitions{*con, "hash_partition_bytes", 524288};
    compare_counts("null_ord", "null_cust");
  }
  SECTION("no order at runtime: the build is never probed")
  {
    compare_counts("(SELECT * FROM null_ord WHERE o_id < 0) o", "null_cust");
  }
  SECTION("no customer at runtime")
  {
    compare_counts("null_ord", "(SELECT * FROM null_cust WHERE c_id < 0) c");
  }
}

TEST_CASE_METHOD(DenseCountJoinFixture,
                 "gpu_execution dense count-join: a streamed RIGHT join with a nested probe "
                 "payload",
                 "[integration][gpu_execution][dense_count_join]")
{
  // The probe carries a LIST or a STRUCT column. Customers 5 to 8 and the NULL keys match no
  // order, so the emit task NULL-extends that column.
  sirius::test::scratch_dir scratch{"streamed_right_nested"};
  auto const orders = scratch.file_literal("nest_ord.parquet");
  run_ok(
    "COPY (SELECT (i % 5)::INTEGER o_cust, [i, i + 1]::INTEGER[] o_list, "
    "{'a': i, 'b': 'x' || i} o_rec FROM range(20) r(i)) TO " +
    orders + " (FORMAT PARQUET);");
  sirius::test::scoped_sirius_setting unfused{*con, "enable_dense_count_join", false};
  std::string const column = GENERATE("o_list", "o_rec");
  bool const streamed      = GENERATE(true, false);
  sirius::test::scoped_sirius_setting streaming{*con, "stream_right_joins", streamed};
  CAPTURE(streamed);
  compare_gpu_vs_cpu("SELECT c_id, " + column + " FROM read_parquet(" + orders +
                     ") RIGHT JOIN cust ON o_cust = c_id");
}
