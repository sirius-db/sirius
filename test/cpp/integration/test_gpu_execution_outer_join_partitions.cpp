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

// GPU-vs-CPU correctness of hash joins that preserve a side (LEFT, ANTI, RIGHT, RIGHT ANTI, FULL
// OUTER) and run over several hash partitions with a hash table per task. A row of a preserved
// side is padded, or kept, only when no row of the other side of its partition matches it. So
// each case has rows that match and rows that do not on both sides, NULL keys on both sides, and
// both inputs arriving in several batches.
//
// Each case runs twice. With small build batches, the build of a partition reaches the join in
// several batches: the join pairs every probe batch with each of them, and returns a probe
// batch's unmatched rows in one more task. With large build batches, the build of a partition is
// merged into one batch and one task decides every probe row.
//
// A small hash_partition_bytes alone does not give several partitions: a join that keeps its hash
// table takes at most one partition per GPU. The cases therefore also turn the kept table off, and
// each one checks, from the tasks the engine created, that the join did run the way the case
// describes.

#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_operator_type.hpp"
#include "planner/sirius_physical_plan_generator.hpp"

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/main/settings.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/planner.hpp>
#include <unistd.h>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/scoped_sirius_setting.hpp>
#include <utils/sirius_test_env.hpp>
#include <utils/task_count_recorder.hpp>
#include <utils/transparent_execution_test_utils.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

namespace {

using sirius::op::SiriusPhysicalOperatorType;

// A join that keeps its hash table has at most one partition per GPU, so more partitions than a
// test machine has GPUs show that no table was kept.
constexpr std::size_t kMinPartitions = 3;

// Well below the build side of every case, so each join has several partitions.
constexpr std::uint64_t kHashPartitionBytes = 256 * 1024;
// Keeps a scan from merging the row groups of a table into one batch.
constexpr std::uint64_t kScanBatchBytes = 64 * 1024;
// Below what one scan batch contributes to a partition, so CONCAT leaves each side of a
// partition in several batches.
constexpr std::uint64_t kSmallBatchBytes = 1024;
// Above either side of any partition, so CONCAT merges each into one batch.
constexpr std::uint64_t kLargeBatchBytes = 64 * 1024 * 1024;

// Disables a DuckDB optimizer for the current scope and restores the previous set on exit. The
// set is database-wide and shared with the other tests on this connection.
struct disabled_optimizer_guard {
  duckdb::ClientContext& ctx;
  duckdb::set<duckdb::OptimizerType> saved;
  disabled_optimizer_guard(duckdb::ClientContext& c, duckdb::OptimizerType type) : ctx(c)
  {
    auto& opts = duckdb::DBConfig::GetConfig(ctx).options;
    saved      = opts.disabled_optimizers;
    opts.disabled_optimizers.insert(type);
  }
  ~disabled_optimizer_guard()
  {
    duckdb::DBConfig::GetConfig(ctx).options.disabled_optimizers = saved;
  }
};

// Puts a hash join on the table-per-task path with several partitions. CONCAT closes a batch of
// either side at concat_batch_bytes, so that setting decides whether the two sides of a partition
// stay in several batches or are merged into one each.
struct partitioned_join_settings {
  partitioned_join_settings(duckdb::Connection& con, bool several_build_batches)
    : no_kept_table(con, "max_build_hash_table_bytes", std::uint64_t{0}),
      small_partitions(con, "hash_partition_bytes", kHashPartitionBytes),
      small_scan_batches(con, "scan_task_batch_size", kScanBatchBytes),
      concat_batches(
        con, "concat_batch_bytes", several_build_batches ? kSmallBatchBytes : kLargeBatchBytes)
  {
  }

  sirius::test::scoped_sirius_setting no_kept_table;
  sirius::test::scoped_sirius_setting small_partitions;
  sirius::test::scoped_sirius_setting small_scan_batches;
  sirius::test::scoped_sirius_setting concat_batches;
};

// The probe side of every case: 1 row in 16 of `probe`, which keeps the compared results small
// while the rows still come from every row group of the table.
constexpr char const* kProbe = "(SELECT id, k FROM probe WHERE id % 16 = 0)";

// A predicate no row of any table satisfies, for an input that yields no row at run time without
// being provably empty at plan time.
constexpr char const* kNoRows = "id % 300001 = 300000";

// The build and the probe side with that predicate: inputs that are empty at run time.
std::string const kEmptyBuild = std::string("(SELECT * FROM build_unique WHERE ") + kNoRows + ")";
std::string const kEmptyProbe = std::string("(SELECT id, k FROM probe WHERE ") + kNoRows + ")";

// Each table spans three row groups, so a scan delivers it in three batches.
//
// `probe` has 300000 rows over the keys 0 to 199999: half of the keys occur twice, and 1 row in 97
// has a NULL key. `build_unique` has 250000 rows with the distinct keys 1, 4, 7, ..., which a third
// of the probe's keys match, and 1 row in 997 has a NULL key. `build_dup` holds 2000 of those keys,
// 125 times each, so the rows of one key are spread over the build batches of its partition.
// `build_pk` has the keys of `build_unique` without the NULLs, as a primary key: the planner
// proves those keys unique, which selects cuDF's distinct join for the matches.
constexpr char const* kCreateTables[] = {
  "CREATE TABLE probe AS SELECT i AS id, CASE WHEN i % 97 = 0 THEN NULL ELSE (i * 7) % 200000 "
  "END AS k FROM range(300000) AS t(i);",
  "CREATE TABLE build_unique AS SELECT i AS id, CASE WHEN i % 997 = 0 THEN NULL ELSE i * 3 + 1 "
  "END AS k, i % 13 AS v FROM range(250000) AS t(i);",
  "CREATE TABLE build_dup AS SELECT i AS id, (i * 3 + 1) % 6000 AS k, i % 13 AS v "
  "FROM range(250000) AS t(i);",
  "CREATE TABLE build_pk (id BIGINT, k BIGINT PRIMARY KEY, v BIGINT);",
  "INSERT INTO build_pk SELECT i, i * 3 + 1, i % 13 FROM range(250000) AS t(i);",
  "CHECKPOINT;"};

// Plans @p sql with the Sirius plan generator on @p con 's context, without running it.
duckdb::unique_ptr<sirius::op::sirius_physical_operator> sirius_plan(duckdb::Connection& con,
                                                                     std::string const& sql)
{
  auto& context = *con.context;
  con.Query("BEGIN TRANSACTION");
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> result;
  try {
    duckdb::Parser parser(context);
    parser.ParseQuery(sql);
    REQUIRE(!parser.statements.empty());
    duckdb::Planner planner(context);
    planner.CreatePlan(std::move(parser.statements[0]));
    REQUIRE(planner.plan);
    auto plan = std::move(planner.plan);
    if (duckdb::Settings::Get<duckdb::EnableOptimizerSetting>(context)) {
      duckdb::Optimizer optimizer(*planner.binder, context);
      plan = optimizer.Optimize(std::move(plan));
    }
    plan->ResolveOperatorTypes();
    duckdb::ColumnBindingResolver resolver;
    resolver.VisitOperator(*plan);
    sirius::planner::sirius_physical_plan_generator generator(context);
    result = generator.create_plan(std::move(plan));
  } catch (...) {
    con.Query("ROLLBACK");
    throw;
  }
  con.Query("COMMIT");
  return result;
}

void collect_hash_joins(sirius::op::sirius_physical_operator* root,
                        std::vector<sirius::op::sirius_physical_hash_join*>& out)
{
  if (root == nullptr) { return; }
  if (root->type == SiriusPhysicalOperatorType::HASH_JOIN) {
    out.push_back(&root->Cast<sirius::op::sirius_physical_hash_join>());
  }
  for (auto& child : root->children) {
    collect_hash_joins(child.get(), out);
  }
}

// The number of partitions @p sql 's join has that hold rows on both sides. The task events carry
// no partition, so this runs the query once more with each side of a partition merged into one
// batch: a CONCAT then runs one task per partition that holds rows. The number of partitions comes
// from hash_partition_bytes and the size of the join's input, which concat_batch_bytes does not
// change, so it holds for a run of @p sql with small batches under the same other settings.
std::size_t partitions_with_whole_sides(duckdb::Connection& con, std::string const& sql)
{
  sirius::test::scoped_sirius_setting const whole_sides(
    con, "concat_batch_bytes", kLargeBatchBytes);
  auto const publisher =
    sirius::test::get_registered_sirius_context(con)->get_query_event_publisher();
  REQUIRE(publisher != nullptr);
  REQUIRE_FALSE(con.Query("SET gpu_execution = true")->HasError());
  sirius::test::task_count_recorder recorder(*publisher);
  auto const result = con.Query(sql);
  REQUIRE(result);
  REQUIRE_FALSE(result->HasError());
  return recorder.finish().fewest(SiriusPhysicalOperatorType::CONCAT);
}

// Requires that a join ran over @p partitions partitions, at least kMinPartitions, with both
// inputs in several batches and the build of a partition in several batches or in one, as
// @p several_build_batches says. @p partitions comes from partitions_with_whole_sides.
void require_ran_over_partitions(sirius::test::task_counts const& tasks,
                                 bool several_build_batches,
                                 std::size_t partitions)
{
  auto const join_tasks = tasks.total(SiriusPhysicalOperatorType::HASH_JOIN);
  CAPTURE(partitions,
          tasks.fewest(SiriusPhysicalOperatorType::CONCAT),
          tasks.most(SiriusPhysicalOperatorType::CONCAT),
          join_tasks);
  REQUIRE(partitions >= kMinPartitions);
  // A PARTITION runs one task per batch of its input.
  REQUIRE(tasks.fewest(SiriusPhysicalOperatorType::PARTITION) >= 2);
  // A CONCAT runs one task per batch it emits. With one batch per side of a partition, each
  // CONCAT emits one batch per partition and the join runs one task per partition. With several,
  // each CONCAT emits more batches than there are partitions; the join pairs each probe batch with
  // every build batch of its partition and adds a last step, so it runs more tasks than either
  // input has batches.
  if (several_build_batches) {
    REQUIRE(tasks.fewest(SiriusPhysicalOperatorType::CONCAT) > partitions);
    REQUIRE(join_tasks > tasks.most(SiriusPhysicalOperatorType::CONCAT));
  } else {
    REQUIRE(tasks.fewest(SiriusPhysicalOperatorType::CONCAT) == partitions);
    REQUIRE(join_tasks >= partitions);
    REQUIRE(join_tasks <= tasks.most(SiriusPhysicalOperatorType::CONCAT));
  }
}

// Requires that a join that records the matches of its build batches (RIGHT, RIGHT ANTI, FULL
// OUTER) ran that way over at least @p min_partitions partitions, with both inputs in several
// batches. Such a join pairs the batches of the two sides and adds a last step per build batch,
// so it runs more tasks than either input has batches, whether a side of a partition is one batch
// or several. A right-family join takes its number of partitions from its probe side, which is
// the small side of these cases, so it has fewer partitions than kMinPartitions.
void require_recorded_build(sirius::test::task_counts const& tasks, std::size_t min_partitions)
{
  CAPTURE(tasks.fewest(SiriusPhysicalOperatorType::PARTITION),
          tasks.fewest(SiriusPhysicalOperatorType::CONCAT),
          tasks.most(SiriusPhysicalOperatorType::CONCAT),
          tasks.total(SiriusPhysicalOperatorType::HASH_JOIN));
  REQUIRE(tasks.fewest(SiriusPhysicalOperatorType::PARTITION) >= 2);
  REQUIRE(tasks.fewest(SiriusPhysicalOperatorType::CONCAT) >= min_partitions);
  REQUIRE(tasks.total(SiriusPhysicalOperatorType::HASH_JOIN) >
          tasks.most(SiriusPhysicalOperatorType::CONCAT));
}

class PartitionedOuterJoinFixture : public sirius::test::GpuExecutionFixture {
 public:
  PartitionedOuterJoinFixture()
  {
    for (auto const* sql : kCreateTables) {
      run_ok(sql);
    }
  }

  // Requires that DuckDB hands @p query to Sirius as a join of type @p join_type.
  void require_join_type(std::string const& query, std::string const& join_type)
  {
    REQUIRE_THAT(optimized_plan_text(query, /*gpu=*/true),
                 Catch::Matchers::ContainsSubstring("Join Type: " + join_type));
  }

  // Compares the GPU and CPU results of @p query, a join of type @p join_type, and requires that
  // the join ran as require_ran_over_partitions describes.
  void compare_over_partitions(std::string const& query,
                               std::string const& join_type,
                               bool several_build_batches)
  {
    require_join_type(query, join_type);
    auto const partitions = partitions_with_whole_sides(*con, query);
    auto const publisher =
      sirius::test::get_registered_sirius_context(*con)->get_query_event_publisher();
    REQUIRE(publisher != nullptr);
    sirius::test::task_count_recorder recorder(*publisher);
    compare_gpu_vs_cpu(query);
    require_ran_over_partitions(recorder.finish(), several_build_batches, partitions);
  }

  // Requires that Sirius plans @p query as one hash join that records the matches of its build
  // batches. Task counts alone do not tell such a join from one that keeps its build, which a
  // RIGHT ANTI join does when the planner finds the build small enough.
  void require_plans_recorded_build(std::string const& query)
  {
    auto const plan = sirius_plan(*con, query);
    REQUIRE(plan);
    std::vector<sirius::op::sirius_physical_hash_join*> joins;
    collect_hash_joins(plan.get(), joins);
    REQUIRE(joins.size() == 1);
    CHECK_FALSE(joins.front()->kept_build_streaming());
    CHECK(joins.front()->records_build_matches());
  }

  // Compares the GPU and CPU results of @p query, a join of type @p join_type that records the
  // matches of its build batches, and requires that it ran as require_recorded_build describes.
  void compare_recorded_build(std::string const& query,
                              std::string const& join_type,
                              std::size_t min_partitions)
  {
    require_join_type(query, join_type);
    require_plans_recorded_build(query);
    auto const publisher =
      sirius::test::get_registered_sirius_context(*con)->get_query_event_publisher();
    REQUIRE(publisher != nullptr);
    sirius::test::task_count_recorder recorder(*publisher);
    compare_gpu_vs_cpu(query);
    require_recorded_build(recorder.finish(), min_partitions);
  }
};

}  // namespace

TEST_CASE_METHOD(PartitionedOuterJoinFixture,
                 "gpu_execution LEFT join over several partitions matches the CPU",
                 "[integration][gpu_execution][join][outer_join][partition]")
{
  bool const several_build_batches = GENERATE(true, false);
  CAPTURE(several_build_batches);
  // Keeps the join LEFT: DuckDB may otherwise swap its inputs and run it as a RIGHT join.
  disabled_optimizer_guard keep_left(*con->context, duckdb::OptimizerType::BUILD_SIDE_PROBE_SIDE);
  partitioned_join_settings settings(*con, several_build_batches);
  std::string const select = std::string("SELECT p.id, p.k, b.id, b.v FROM ") + kProbe + " p ";

  // Distinct build keys: a probe row has one match or is padded, and a NULL key matches nothing.
  compare_over_partitions(
    select + "LEFT JOIN build_unique b ON p.k = b.k", "LEFT", several_build_batches);
  // Repeated build keys: a matched probe row comes out once per build row of its key.
  compare_over_partitions(
    select + "LEFT JOIN build_dup b ON p.k = b.k", "LEFT", several_build_batches);
  // IS NOT DISTINCT FROM: the NULL keys of both sides match each other, all in one partition.
  compare_over_partitions(select + "LEFT JOIN build_unique b ON p.k IS NOT DISTINCT FROM b.k",
                          "LEFT",
                          several_build_batches);
  // Build keys the planner proves unique: the join takes its path for distinct build keys.
  compare_over_partitions(
    select + "LEFT JOIN build_pk b ON p.k = b.k", "LEFT", several_build_batches);
  // A LIMIT above the join ends the query while tasks of the join may still be queued. Every
  // probe row comes out at least once, so the count is the limit.
  compare_gpu_vs_cpu("SELECT count(*) FROM (" + select +
                     "LEFT JOIN build_dup b ON p.k = b.k LIMIT 1000)");
}

TEST_CASE_METHOD(PartitionedOuterJoinFixture,
                 "gpu_execution ANTI join over several partitions matches the CPU",
                 "[integration][gpu_execution][join][outer_join][partition]")
{
  bool const several_build_batches = GENERATE(true, false);
  CAPTURE(several_build_batches);
  // Keeps the join ANTI: DuckDB may otherwise swap its inputs and run it as a RIGHT ANTI join.
  disabled_optimizer_guard keep_left(*con->context, duckdb::OptimizerType::BUILD_SIDE_PROBE_SIDE);
  partitioned_join_settings settings(*con, several_build_batches);
  std::string const select = std::string("SELECT p.id, p.k FROM ") + kProbe + " p ";

  // A probe row is kept when no build row has its key; a NULL key matches nothing and is kept.
  compare_over_partitions(
    select + "ANTI JOIN build_unique b ON p.k = b.k", "ANTI", several_build_batches);
  // Repeated build keys: one of the build rows of its key removes a probe row.
  compare_over_partitions(
    select + "ANTI JOIN build_dup b ON p.k = b.k", "ANTI", several_build_batches);
  // IS NOT DISTINCT FROM: a NULL probe key is removed by the build's NULL keys.
  compare_over_partitions(select + "ANTI JOIN build_unique b ON p.k IS NOT DISTINCT FROM b.k",
                          "ANTI",
                          several_build_batches);
  // The same join written as NOT EXISTS over the whole table, which DuckDB plans as an ANTI join.
  compare_over_partitions(
    "SELECT p.id, p.k FROM probe p WHERE NOT EXISTS (SELECT 1 FROM build_unique b WHERE b.k = p.k)",
    "ANTI",
    several_build_batches);
}

TEST_CASE_METHOD(PartitionedOuterJoinFixture,
                 "gpu_execution LEFT and ANTI joins with a condition beyond the keys match the CPU "
                 "over several partitions",
                 "[integration][gpu_execution][join][outer_join][partition]")
{
  bool const several_build_batches = GENERATE(true, false);
  CAPTURE(several_build_batches);
  disabled_optimizer_guard keep_left(*con->context, duckdb::OptimizerType::BUILD_SIDE_PROBE_SIDE);
  partitioned_join_settings settings(*con, several_build_batches);

  // `p.id < b.id` holds for some of the 125 build rows of a key and for none of others, so a
  // probe row may match in one build batch of its partition only, or in none.
  compare_over_partitions(std::string("SELECT p.id, p.k, b.id, b.v FROM ") + kProbe +
                            " p LEFT JOIN build_dup b ON p.k = b.k AND p.id < b.id",
                          "LEFT",
                          several_build_batches);
  compare_over_partitions(std::string("SELECT p.id, p.k FROM ") + kProbe +
                            " p ANTI JOIN build_dup b ON p.k = b.k AND p.id < b.id",
                          "ANTI",
                          several_build_batches);
}

TEST_CASE_METHOD(PartitionedOuterJoinFixture,
                 "gpu_execution LEFT and ANTI joins without a kept table handle an input with no "
                 "rows",
                 "[integration][gpu_execution][join][outer_join][partition]")
{
  bool const several_build_batches = GENERATE(true, false);
  CAPTURE(several_build_batches);
  disabled_optimizer_guard keep_left(*con->context, duckdb::OptimizerType::BUILD_SIDE_PROBE_SIDE);
  partitioned_join_settings settings(*con, several_build_batches);

  // A build that yields no row: every probe row is padded, or kept.
  compare_gpu_vs_cpu(std::string("SELECT p.id, p.k, b.id, b.v FROM ") + kProbe + " p LEFT JOIN " +
                     kEmptyBuild + " b ON p.k = b.k");
  compare_gpu_vs_cpu(std::string("SELECT p.id, p.k FROM ") + kProbe + " p ANTI JOIN " +
                     kEmptyBuild + " b ON p.k = b.k");
  // A probe that yields no row: the join returns nothing.
  compare_gpu_vs_cpu("SELECT p.id, p.k, b.id, b.v FROM " + kEmptyProbe +
                     " p LEFT JOIN build_unique b ON p.k = b.k");
  compare_gpu_vs_cpu("SELECT p.id, p.k FROM " + kEmptyProbe +
                     " p ANTI JOIN build_unique b ON p.k = b.k");
}

// RIGHT and FULL OUTER preserve the build side: a build row is padded only when no probe row of
// its partition matches it, so the join records the matches of each build batch across the probe
// batches it is paired with, and FULL OUTER records those of each probe batch as well.
TEST_CASE_METHOD(PartitionedOuterJoinFixture,
                 "gpu_execution RIGHT and FULL OUTER joins over several batches match the CPU",
                 "[integration][gpu_execution][join][outer_join][partition]")
{
  bool const several_batches = GENERATE(true, false);
  bool const full_outer      = GENERATE(false, true);
  CAPTURE(several_batches, full_outer);
  disabled_optimizer_guard keep_sides(*con->context, duckdb::OptimizerType::BUILD_SIDE_PROBE_SIDE);
  partitioned_join_settings settings(*con, several_batches);
  std::string const join      = full_outer ? " p FULL OUTER JOIN " : " p RIGHT JOIN ";
  std::string const join_type = full_outer ? "FULL" : "RIGHT";
  std::string const select    = std::string("SELECT p.id, p.k, b.id, b.v FROM ") + kProbe + join;
  // RIGHT takes its partitions from the small probe side, and may have one.
  std::size_t const min_partitions = full_outer ? kMinPartitions : 1;

  // Unique build keys: a probe row has at most one match, and most build rows have none.
  compare_recorded_build(select + "build_unique b ON p.k = b.k", join_type, min_partitions);
  // The rows of one build key are spread over the build batches of its partition.
  compare_recorded_build(select + "build_dup b ON p.k = b.k", join_type, min_partitions);
  // NULL keys match each other.
  compare_recorded_build(
    select + "build_unique b ON p.k IS NOT DISTINCT FROM b.k", join_type, min_partitions);
  // A residual condition on top of the key.
  compare_recorded_build(
    select + "build_dup b ON p.k = b.k AND p.id < b.id", join_type, min_partitions);
  // The join outputs the columns of one side only.
  compare_recorded_build(
    std::string("SELECT b.id, b.v FROM ") + kProbe + join + "build_unique b ON p.k = b.k",
    join_type,
    min_partitions);
  compare_recorded_build(
    std::string("SELECT p.id, p.k FROM ") + kProbe + join + "build_unique b ON p.k = b.k",
    join_type,
    min_partitions);
}

TEST_CASE_METHOD(PartitionedOuterJoinFixture,
                 "gpu_execution RIGHT and FULL OUTER joins handle an input with no rows",
                 "[integration][gpu_execution][join][outer_join][partition]")
{
  bool const several_batches = GENERATE(true, false);
  bool const full_outer      = GENERATE(false, true);
  CAPTURE(several_batches, full_outer);
  disabled_optimizer_guard keep_sides(*con->context, duckdb::OptimizerType::BUILD_SIDE_PROBE_SIDE);
  partitioned_join_settings settings(*con, several_batches);
  std::string const join = full_outer ? " p FULL OUTER JOIN " : " p RIGHT JOIN ";

  // A build that yields no row: RIGHT returns nothing, FULL OUTER pads every probe row.
  compare_gpu_vs_cpu(std::string("SELECT p.id, p.k, b.id, b.v FROM ") + kProbe + join +
                     kEmptyBuild + " b ON p.k = b.k");
  // A probe that yields no row: every build row is padded.
  compare_gpu_vs_cpu("SELECT p.id, p.k, b.id, b.v FROM " + kEmptyProbe + join +
                     "build_unique b ON p.k = b.k");
}

// DuckDB flips an ANTI join whose kept side is the smaller one to RIGHT ANTI, which builds on that
// side. Over the budget for a kept build, the join pairs batches and records the matches of each
// build batch, as RIGHT does, and returns the build rows no probe batch matched.
TEST_CASE_METHOD(PartitionedOuterJoinFixture,
                 "gpu_execution RIGHT ANTI join that keeps no build matches the CPU over several "
                 "batches",
                 "[integration][gpu_execution][join][outer_join][partition]")
{
  bool const several_batches = GENERATE(true, false);
  CAPTURE(several_batches);
  partitioned_join_settings settings(*con, several_batches);
  sirius::test::scoped_sirius_setting over_budget(
    *con, "max_build_probe_resident_bytes", std::uint64_t{1});
  std::string const select = std::string("SELECT p.id, p.k FROM ") + kProbe + " p ANTI JOIN ";

  compare_recorded_build(select + "build_unique b ON p.k = b.k", "RIGHT_ANTI", 1);
  compare_recorded_build(select + "build_dup b ON p.k = b.k", "RIGHT_ANTI", 1);
  compare_recorded_build(
    select + "build_unique b ON p.k IS NOT DISTINCT FROM b.k", "RIGHT_ANTI", 1);
  compare_recorded_build(select + "build_dup b ON p.k = b.k AND p.id < b.id", "RIGHT_ANTI", 1);
}

// A list column of the padded side is NULL in an unmatched row, and keeps its element type in the
// batch of a side with no unmatched row. The operator's types do not carry the element type, so
// the padding takes it from a batch of that side. The tables are Parquet files: a list column of
// a native table does not reach the GPU.
TEST_CASE_METHOD(PartitionedOuterJoinFixture,
                 "gpu_execution joins that preserve a side pad a list column of the other side",
                 "[integration][gpu_execution][join][outer_join][partition]")
{
  auto const dir = std::filesystem::temp_directory_path() /
                   ("sirius_outer_join_list_" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  absl::Cleanup remove_dir = [&dir] {
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
  };
  auto const left  = (dir / "left.parquet").string();
  auto const right = (dir / "right.parquet").string();
  {
    sirius::test::scoped_sirius_setting on_cpu(*con, "gpu_execution", false);
    // Keys 1 to 3 and 2 to 5: each side has rows the other does not match.
    run_ok(
      "COPY (SELECT i::INTEGER AS k, ['left' || i, 'x'] AS payload FROM range(1, 4) t(i)) "
      "TO '" +
      left + "' (FORMAT PARQUET)");
    run_ok(
      "COPY (SELECT i::INTEGER AS k, ['right' || i] AS payload FROM range(2, 6) t(i)) "
      "TO '" +
      right + "' (FORMAT PARQUET)");
  }
  disabled_optimizer_guard keep_sides(*con->context, duckdb::OptimizerType::BUILD_SIDE_PROBE_SIDE);
  partitioned_join_settings settings(*con, /*several_build_batches=*/true);
  auto const query = [](std::string const& join, std::string const& a, std::string const& b) {
    return "SELECT l.k, l.payload, r.k, r.payload FROM read_parquet('" + a + "') l " + join +
           " JOIN read_parquet('" + b + "') r ON l.k = r.k";
  };

  // Every key matches: each side's last step returns no row, with the columns of both sides.
  compare_gpu_vs_cpu(query("FULL OUTER", left, left));
  compare_gpu_vs_cpu(query("FULL OUTER", left, right));
  compare_gpu_vs_cpu(query("LEFT", left, right));
  compare_gpu_vs_cpu(query("RIGHT", left, right));
}

// On two GPUs each partition is pinned to one of them, so the pairs and the last step of a
// recorded batch run on the GPU of its partition, where the batch's matched bits are.
TEST_CASE(
  "gpu_execution joins that preserve a side match the CPU over several partitions on two "
  "GPUs",
  "[integration][gpu_execution][join][outer_join][partition][multi_gpu]")
{
  if (!sirius::test::has_gpus(2)) { return; }
  auto* env = sirius::test::acquire_integration_env_for(2);
  REQUIRE(env != nullptr);
  REQUIRE(env->is_active());
  auto const database = std::filesystem::temp_directory_path() /
                        ("sirius_outer_join_mgpu_" + std::to_string(::getpid()) + ".db");
  absl::Cleanup remove_database = [&database] {
    std::error_code ignored;
    std::filesystem::remove(database, ignored);
    std::filesystem::remove(database.string() + ".wal", ignored);
  };
  auto con    = std::make_unique<duckdb::Connection>(env->make_connection());
  auto run_ok = [&](std::string const& sql) {
    auto result = con->Query(sql);
    REQUIRE(result);
    if (result->HasError()) { UNSCOPED_INFO("query error: " << result->GetError()); }
    REQUIRE_FALSE(result->HasError());
    return result;
  };
  run_ok("ATTACH '" + database.string() + "' AS outer_join_mgpu");
  run_ok("USE outer_join_mgpu");
  absl::Cleanup detach_database = [&con] {
    con->Query("USE memory");
    con->Query("DETACH outer_join_mgpu");
  };
  run_ok("SET gpu_execution = false");
  for (auto const* sql : kCreateTables) {
    run_ok(sql);
  }

  bool const several_build_batches = GENERATE(true, false);
  CAPTURE(several_build_batches);
  disabled_optimizer_guard keep_left(*con->context, duckdb::OptimizerType::BUILD_SIDE_PROBE_SIDE);
  partitioned_join_settings settings(*con, several_build_batches);
  auto const publisher =
    sirius::test::get_registered_sirius_context(*con)->get_query_event_publisher();
  REQUIRE(publisher != nullptr);

  // Whether the join records the matches of its build batches, as RIGHT and FULL OUTER do.
  struct join_case {
    std::string sql;
    bool records_build;
  };
  std::string const probe = std::string(" FROM ") + kProbe + " p ";
  std::string const both  = "SELECT p.id, p.k, b.id, b.v" + probe;
  for (auto const& [sql, records_build] :
       {join_case{both + "LEFT JOIN build_unique b ON p.k = b.k", false},
        join_case{both + "LEFT JOIN build_dup b ON p.k = b.k", false},
        join_case{"SELECT p.id, p.k" + probe + "ANTI JOIN build_unique b ON p.k = b.k", false},
        join_case{"SELECT p.id, p.k" + probe + "ANTI JOIN build_dup b ON p.k = b.k AND p.id < b.id",
                  false},
        join_case{both + "RIGHT JOIN build_unique b ON p.k = b.k", true},
        join_case{both + "RIGHT JOIN build_dup b ON p.k = b.k AND p.id < b.id", true},
        join_case{both + "FULL OUTER JOIN build_unique b ON p.k = b.k", true},
        join_case{both + "FULL OUTER JOIN build_dup b ON p.k = b.k", true}}) {
    INFO(sql);
    run_ok("SET gpu_execution = false");
    auto const cpu        = sirius::test::collect_rows(*run_ok(sql));
    auto const partitions = records_build ? std::size_t{0} : partitions_with_whole_sides(*con, sql);
    run_ok("SET gpu_execution = true");
    auto const before = sirius::test::get_transparent_execution_stats(*con);
    sirius::test::task_count_recorder recorder(*publisher);
    auto gpu = run_ok(sql);
    // One GPU execution and no fallback.
    sirius::test::require_transparent_execution_delta(
      before, sirius::test::get_transparent_execution_stats(*con), 1, 0, 1);
    REQUIRE(sirius::test::collect_rows(*gpu) == cpu);
    if (records_build) {
      require_recorded_build(recorder.finish(), 1);
    } else {
      require_ran_over_partitions(recorder.finish(), several_build_batches, partitions);
    }
  }
}
