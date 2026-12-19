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

// [pin_unique_join] — a pinned parquet column proven distinct at pin time is a join-key proof.
// GPU required.
//
// Parquet scans declare no PRIMARY KEY, so without pin_table_prove_unique_keys every join over
// them takes cuDF's two-pass hash join. With it (the default), the pin observes every column
// automatically and the planner takes the single-pass distinct hash join for a build key the pin
// proved distinct.
//
// Each case checks two things: the plan (did the proof fire, or correctly not fire) and the
// answer against DuckDB on the CPU. A wrong proof drops matches, so the answer catches it even
// where the plan check alone would not.

#include "op/sirius_physical_hash_join.hpp"
#include "planner/connector_registry.hpp"
#include "planner/distributed_plan.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius_context.hpp"
#include "sirius_interface.hpp"
#include "transparent/join_dimension_after_aggregate.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/main/prepared_statement_data.hpp>
#include <duckdb/main/settings.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/planner.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/pinned_entry_census.hpp>
#include <utils/sirius_test_env.hpp>
#include <utils/transparent_execution_test_utils.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr std::int64_t dim_rows  = 20'000;
constexpr std::int64_t fact_rows = 200'000;

void run_generator(duckdb::Connection& gen, std::string const& sql)
{
  auto result = gen.Query(sql);
  REQUIRE(result);
  if (result->HasError()) { UNSCOPED_INFO("generator error: " << result->GetError()); }
  REQUIRE_FALSE(result->HasError());
}

/// `unique_dim.k` is distinct and `dup_dim.k` repeats every value twice. Both are written in key
/// order, so each pinned chunk is sorted, which is what the automatic probe requires.
void generate_parquet(fs::path const& unique_dim, fs::path const& dup_dim, fs::path const& fact)
{
  sirius::test::scoped_sirius_disable disable_sirius;
  duckdb::DuckDB gen_db(nullptr);
  duckdb::Connection gen(gen_db);
  run_generator(gen,
                "COPY (SELECT range AS k, range * 3 AS payload FROM range(" +
                  std::to_string(dim_rows) + ")) TO " +
                  sirius::test::sql_literal(unique_dim.string()) + " (FORMAT PARQUET);");
  run_generator(gen,
                "COPY (SELECT range // 2 AS k, range AS payload FROM range(" +
                  std::to_string(dim_rows) + ")) TO " +
                  sirius::test::sql_literal(dup_dim.string()) + " (FORMAT PARQUET);");
  run_generator(gen,
                "COPY (SELECT range AS f_id, range % " + std::to_string(dim_rows + 100) +
                  " AS f_k, range % 7 AS v FROM range(" + std::to_string(fact_rows) + ")) TO " +
                  sirius::test::sql_literal(fact.string()) + " (FORMAT PARQUET);");
}

/// Writes the unique dimension anew as @p columns of range(dim_rows), in place of the file a pin
/// was made from.
void write_dim(fs::path const& file, std::string const& columns)
{
  sirius::test::scoped_sirius_disable disable_sirius;
  duckdb::DuckDB gen_db(nullptr);
  duckdb::Connection gen(gen_db);
  run_generator(gen,
                "COPY (SELECT " + columns + " FROM range(" + std::to_string(dim_rows) + ")) TO " +
                  sirius::test::sql_literal(file.string()) + " (FORMAT PARQUET);");
}

std::string join_query(fs::path const& fact, fs::path const& dim)
{
  return "SELECT count(*), sum(f.v + d.payload) FROM read_parquet(" +
         sirius::test::sql_literal(fact.string()) + ") f JOIN read_parquet(" +
         sirius::test::sql_literal(dim.string()) + ") d ON f.f_k = d.k";
}

std::vector<std::string> rows_of(duckdb::QueryResult& result)
{
  std::vector<std::string> rows;
  auto result_rows = result.Collection().GetRows();
  for (duckdb::idx_t row_idx = 0; row_idx < result_rows.size(); ++row_idx) {
    std::string row;
    for (duckdb::idx_t col_idx = 0; col_idx < result.ColumnCount(); ++col_idx) {
      row += result_rows.GetValue(col_idx, row_idx).ToString() + "|";
    }
    rows.push_back(std::move(row));
  }
  return rows;
}

/// The ground truth: the same query on DuckDB with Sirius disabled.
std::vector<std::string> cpu_answer(std::string const& sql)
{
  sirius::test::scoped_sirius_disable disable_sirius;
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  auto result = con.Query(sql);
  REQUIRE(result);
  REQUIRE_FALSE(result->HasError());
  return rows_of(*result);
}

std::vector<std::string> gpu_answer(duckdb::Connection& con, std::string const& sql)
{
  auto result = con.Query(sql);
  REQUIRE(result);
  if (result->HasError()) { UNSCOPED_INFO("query error: " << result->GetError()); }
  REQUIRE_FALSE(result->HasError());
  return rows_of(*result);
}

/// Plans @p sql with the Sirius plan generator on @p con 's context, without running it.
duckdb::unique_ptr<sirius::op::sirius_physical_operator> sirius_plan(
  duckdb::Connection& con,
  std::string const& sql,
  std::size_t* moved_joins                       = nullptr,
  sirius::planner::plan_description* description = nullptr,
  duckdb::PreparedStatementData* prepared        = nullptr)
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
    if (prepared) {
      prepared->names = planner.names;
      prepared->types = planner.types;
    }
    auto plan = std::move(planner.plan);
    if (duckdb::Settings::Get<duckdb::EnableOptimizerSetting>(context)) {
      duckdb::Optimizer optimizer(*planner.binder, context);
      plan = optimizer.Optimize(std::move(plan));
    }
    if (moved_joins) {
      // Exercise the pass on this small fixture even when key and label have the same width.
      *moved_joins =
        sirius::transparent::join_dimensions_after_aggregate(context, plan, *planner.binder, 0);
    }
    // Let the generator choose the build side before it resolves column positions.
    sirius::planner::sirius_physical_plan_generator generator(context);
    // A description lowers each scan to its worker's shard without connecting the exchange.
    generator.describe_into = description;
    result                  = generator.create_plan(std::move(plan));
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
  if (root->type == sirius::op::SiriusPhysicalOperatorType::HASH_JOIN) {
    out.push_back(&root->Cast<sirius::op::sirius_physical_hash_join>());
  }
  for (auto& child : root->children) {
    collect_hash_joins(child.get(), out);
  }
}

/// Whether the plan of @p sql has a proof for its single hash join, including a pin proof
/// that scan preparation still has to confirm.
bool join_proven_unique(duckdb::Connection& con,
                        std::string const& sql,
                        sirius::planner::plan_description* description = nullptr)
{
  auto plan = sirius_plan(con, sql, nullptr, description);
  REQUIRE(plan);
  std::vector<sirius::op::sirius_physical_hash_join*> joins;
  collect_hash_joins(plan.get(), joins);
  REQUIRE(joins.size() == 1);
  auto const& join = *joins.front();
  return join.unique_build_keys || !join.unique_build_pins.empty();
}

/// Writes a distinct key split over two files whose key ranges overlap (even and odd keys), so the
/// pin's chunks overlap in range and only the exact stage can prove the key distinct.
void generate_overlapping_dim(fs::path const& dir)
{
  sirius::test::scoped_sirius_disable disable_sirius;
  duckdb::DuckDB gen_db(nullptr);
  duckdb::Connection gen(gen_db);
  for (int parity = 0; parity < 2; ++parity) {
    run_generator(gen,
                  "COPY (SELECT range * 2 + " + std::to_string(parity) +
                    " AS k, range AS payload FROM range(" + std::to_string(dim_rows / 2) +
                    ")) TO " +
                    sirius::test::sql_literal(
                      (dir / ("part." + std::to_string(parity) + ".parquet")).string()) +
                    " (FORMAT PARQUET);");
  }
}

/// Like generate_overlapping_dim, with a second distinct column `k2` (k + 1) whose chunks overlap
/// in range too, so both columns need the exact stage.
void generate_overlapping_two_key_dim(fs::path const& dir)
{
  sirius::test::scoped_sirius_disable disable_sirius;
  duckdb::DuckDB gen_db(nullptr);
  duckdb::Connection gen(gen_db);
  for (int parity = 0; parity < 2; ++parity) {
    run_generator(gen,
                  "COPY (SELECT range * 2 + " + std::to_string(parity) + " AS k, range * 2 + " +
                    std::to_string(parity) + " + 1 AS k2, range AS payload FROM range(" +
                    std::to_string(dim_rows / 2) + ")) TO " +
                    sirius::test::sql_literal(
                      (dir / ("part." + std::to_string(parity) + ".parquet")).string()) +
                    " (FORMAT PARQUET);");
  }
}

/// Like generate_overlapping_dim, with a distinct string column `name` ahead of `k`, and a
/// `payload` that repeats within each file, so the probe refuses it at its first chunk.
void generate_overlapping_named_dim(fs::path const& dir)
{
  sirius::test::scoped_sirius_disable disable_sirius;
  duckdb::DuckDB gen_db(nullptr);
  duckdb::Connection gen(gen_db);
  for (int parity = 0; parity < 2; ++parity) {
    auto const key = "range * 2 + " + std::to_string(parity);
    run_generator(gen,
                  "COPY (SELECT 'name_' || lpad((" + key + ")::VARCHAR, 6, '0') AS name, " + key +
                    " AS k, range % 100 AS payload FROM range(" + std::to_string(dim_rows / 2) +
                    ")) TO " +
                    sirius::test::sql_literal(
                      (dir / ("part." + std::to_string(parity) + ".parquet")).string()) +
                    " (FORMAT PARQUET);");
  }
}

/// What the string `id` of generate_big_named_dim holds.
enum class big_dim_id {
  distinct,              ///< No value twice.
  repeats_across_files,  ///< No value twice within a file; one in both, under the same label.
  has_null,              ///< No value twice, and one NULL.
};

/// A dimension past the probe's small-table row cap, in the shape of TPC-DS customer: a join key
/// `k`, a string `id` that is not in the rows' order, a string `label` that many rows share and
/// an integer `tier`. It is written as two files in @p dim_dir, so the pin holds at least two
/// chunks and only the exact stage can judge the id across them. The fact holds each key twice,
/// too few for its statistics to show that the keys repeat.
constexpr std::int64_t big_dim_rows = 1'200'000;
void generate_big_named_dim(fs::path const& dim_dir, fs::path const& fact, big_dim_id id)
{
  sirius::test::scoped_sirius_disable disable_sirius;
  duckdb::DuckDB gen_db(nullptr);
  duckdb::Connection gen(gen_db);
  auto const rows = std::to_string(big_dim_rows);
  // 7919 is prime and does not divide the row count, so the ids are a permutation of the rows.
  std::string id_of_row = "'id_' || lpad(((range * 7919) % " + rows + ")::VARCHAR, 7, '0')";
  switch (id) {
    case big_dim_id::distinct: break;
    case big_dim_id::repeats_across_files:
      // A row of the second file takes the id of the first row of the first. Its number is a
      // multiple of 100, so the two also share the label and make one group of two rows.
      id_of_row =
        "CASE WHEN range = " + rows + " - 100 THEN 'id_0000000' ELSE " + id_of_row + " END";
      break;
    case big_dim_id::has_null:
      id_of_row = "CASE WHEN range = 7 THEN NULL ELSE " + id_of_row + " END";
      break;
  }
  auto const half = big_dim_rows / 2;
  for (int part = 0; part < 2; ++part) {
    run_generator(gen,
                  "COPY (SELECT range AS k, " + id_of_row +
                    " AS id, 'label_' || (range % 100) AS label, (range % 3)::INTEGER AS tier "
                    "FROM range(" +
                    std::to_string(part * half) + ", " + std::to_string((part + 1) * half) +
                    ")) TO " +
                    sirius::test::sql_literal(
                      (dim_dir / ("part." + std::to_string(part) + ".parquet")).string()) +
                    " (FORMAT PARQUET);");
  }
  run_generator(gen,
                "COPY (SELECT range % " + rows + " AS f_k, range % 7 AS v FROM range(" +
                  std::to_string(2 * big_dim_rows) + ")) TO " +
                  sirius::test::sql_literal(fact.string()) + " (FORMAT PARQUET);");
}

/// The fact's least and greatest value per group of the big dimension's columns, summed up so
/// that one row answers for every group. Every grouping used holds the label.
std::string per_group_of_big_dim(fs::path const& fact,
                                 fs::path const& dim_glob,
                                 std::string const& groups)
{
  return "SELECT count(*), sum(low), sum(top), max(label) FROM (SELECT d.label AS label, "
         "min(f.v) AS low, max(f.v) AS top FROM read_parquet(" +
         sirius::test::sql_literal(fact.string()) + ") f JOIN read_parquet(" +
         sirius::test::sql_literal(dim_glob.string()) + ") d ON f.f_k = d.k GROUP BY " + groups +
         ")";
}

/// The pin's per-column uniqueness facts for the pinned entry @p name.
std::vector<bool> proven_columns_of(duckdb::Connection& con, std::string const& name)
{
  std::vector<bool> out;
  auto ctx = sirius::test::get_registered_sirius_context(con);
  REQUIRE(ctx);
  ctx->get_scan_manager().visit_pinned_entries(
    [&](std::string_view entry_name, sirius::scan_manager::pinned_entry const& entry) {
      if (entry_name != name) { return true; }
      out = entry.proven_unique_columns;
      return false;
    });
  return out;
}

std::string join_query_on(fs::path const& fact, fs::path const& dim, std::string const& dim_key)
{
  return "SELECT count(*), sum(f.v + d.payload) FROM read_parquet(" +
         sirius::test::sql_literal(fact.string()) + ") f JOIN read_parquet(" +
         sirius::test::sql_literal(dim.string()) + ") d ON f.f_k = d." + dim_key;
}

/// A Hive-partitioned dimension, `year=2020` and `year=2021`, whose files also hold a physical
/// column `year` that is distinct across the table (3000 + n and 5000 + n). Read with Hive
/// partitioning on, the scan's `year` is the directory's value, which repeats. The physical values
/// lie within the fact's keys, so the footers' statistics cannot prove the join empty.
void generate_hive_dim(fs::path const& dir)
{
  sirius::test::scoped_sirius_disable disable_sirius;
  duckdb::DuckDB gen_db(nullptr);
  duckdb::Connection gen(gen_db);
  for (auto const year : {2020, 2021}) {
    auto const part_dir = dir / ("year=" + std::to_string(year));
    fs::create_directories(part_dir);
    run_generator(gen,
                  "COPY (SELECT range + " + std::to_string(year == 2020 ? 3000 : 5000) +
                    " AS year, range AS payload FROM range(500)) TO " +
                    sirius::test::sql_literal((part_dir / "part.parquet").string()) +
                    " (FORMAT PARQUET);");
  }
}

/// @p extra_sections are appended under `sirius:` (indented by two spaces).
void write_config(fs::path const& yaml_path, std::string const& extra_sections = "")
{
  std::ofstream f(yaml_path);
  f << "sirius:\n"
       "  topology:\n"
       "    num_gpus: 1\n"
       "  memory:\n"
       "    gpu:\n"
       "      usage_limit_fraction: 0.4\n"
       "      reservation_limit_fraction: 1.0\n"
       "    host:\n"
       "      capacity_bytes: 32000000000\n"
       "      initial_number_pools: 10\n"
       "      pool_size: 512\n"
       "      block_size: 1048576\n"
       "  executor:\n"
       "    pipeline:\n"
       "      num_threads: 4\n"
       "    task_creator:\n"
       "      num_threads: 2\n"
       "    downgrade:\n"
       "      num_threads: 1\n"
       "      monitor_period: 10ms\n";
  f << extra_sections;
}

/// Pins @p file on the GPU as @p name: every column, or only those of @p cols, a list of quoted
/// names.
void pin(duckdb::Connection& con,
         fs::path const& file,
         std::string const& name,
         std::string const& cols = "")
{
  auto result = con.Query("CALL pin_table(" + sirius::test::sql_literal(file.string()) +
                          ", tier='gpu', name='" + name + "'" +
                          (cols.empty() ? "" : ", cols=[" + cols + "]") + ");");
  REQUIRE(result);
  if (result->HasError()) { UNSCOPED_INFO("pin_table error: " << result->GetError()); }
  REQUIRE_FALSE(result->HasError());
}

void set_option(duckdb::Connection& con, std::string const& sql)
{
  auto result = con.Query(sql);
  REQUIRE(result);
  if (result->HasError()) { UNSCOPED_INFO("option error: " << result->GetError()); }
  REQUIRE_FALSE(result->HasError());
}

}  // namespace

TEST_CASE("a pinned distinct parquet column proves a join's build keys unique",
          "[integration][pin_unique_join]")
{
  if (sirius::test::g_shared_env && sirius::test::g_shared_env->is_active()) {
    sirius::test::g_shared_env->pause();
  }
  if (sirius::test::g_integration_env && sirius::test::g_integration_env->is_active()) {
    sirius::test::g_integration_env->pause();
  }
  if (sirius::test::g_integration_env_2gpu && sirius::test::g_integration_env_2gpu->is_active()) {
    sirius::test::g_integration_env_2gpu->pause();
  }

  sirius::test::scratch_dir scratch{"pin_unique_join"};
  auto const& tmp       = scratch.path();
  auto const unique_dim = tmp / "unique_dim.parquet";
  auto const dup_dim    = tmp / "dup_dim.parquet";
  auto const fact       = tmp / "fact.parquet";
  generate_parquet(unique_dim, dup_dim, fact);

  auto const yaml_path = tmp / "pin_unique_join.yaml";
  write_config(yaml_path);
  sirius::test::shared_test_env local_env(yaml_path);
  auto con      = local_env.make_connection();
  auto fallback = con.Query("SET enable_duckdb_fallback = false;");
  REQUIRE(fallback);
  REQUIRE_FALSE(fallback->HasError());

  pin(con, unique_dim, "pin_unique_join_unique_dim");
  pin(con, dup_dim, "pin_unique_join_dup_dim");

  SECTION("a distinct key takes the distinct hash join and answers right")
  {
    auto const sql = join_query(fact, unique_dim);
    CHECK(join_proven_unique(con, sql));
    CHECK(gpu_answer(con, sql) == cpu_answer(sql));
  }

  SECTION("a repeated key is not proven and keeps every match")
  {
    auto const sql = join_query(fact, dup_dim);
    CHECK_FALSE(join_proven_unique(con, sql));
    CHECK(gpu_answer(con, sql) == cpu_answer(sql));
  }

  SECTION("with pin_table_prove_unique_keys off the planner ignores the pin's facts")
  {
    set_option(con, "SET pin_table_prove_unique_keys = false;");
    auto const sql = join_query(fact, unique_dim);
    CHECK_FALSE(join_proven_unique(con, sql));
    CHECK(gpu_answer(con, sql) == cpu_answer(sql));
    set_option(con, "RESET pin_table_prove_unique_keys;");
  }

  SECTION("column aliases do not move a proof to another column")
  {
    // dup_dim holds a repeated `k` and a distinct `payload`; the aliases trade their names. A
    // proof looked up by alias would call the repeated column distinct and drop its matches.
    auto const aliased = [&](std::string const& key, std::string const& value) {
      return "SELECT count(*), sum(f.v + d." + value + ") FROM read_parquet(" +
             sirius::test::sql_literal(fact.string()) + ") f JOIN read_parquet(" +
             sirius::test::sql_literal(dup_dim.string()) + ") AS d(payload, k) ON f.f_k = d." + key;
    };
    auto const repeated = aliased("payload", "k");
    CHECK_FALSE(join_proven_unique(con, repeated));
    CHECK(gpu_answer(con, repeated) == cpu_answer(repeated));
    auto const distinct = aliased("k", "payload");
    CHECK(join_proven_unique(con, distinct));
    CHECK(gpu_answer(con, distinct) == cpu_answer(distinct));
  }

  for (auto const* name : {"pin_unique_join_unique_dim", "pin_unique_join_dup_dim"}) {
    con.Query("CALL unpin_table('" + std::string{name} + "');");
  }
}

TEST_CASE("the exact-stage byte cap declines a column over the cap",
          "[integration][pin_unique_join]")
{
  if (sirius::test::g_shared_env && sirius::test::g_shared_env->is_active()) {
    sirius::test::g_shared_env->pause();
  }
  if (sirius::test::g_integration_env && sirius::test::g_integration_env->is_active()) {
    sirius::test::g_integration_env->pause();
  }
  if (sirius::test::g_integration_env_2gpu && sirius::test::g_integration_env_2gpu->is_active()) {
    sirius::test::g_integration_env_2gpu->pause();
  }

  sirius::test::scratch_dir scratch{"pin_unique_join_byte_cap"};
  auto const& tmp       = scratch.path();
  auto const dim_dir    = tmp / "overlap_dim";
  auto const unused_dim = tmp / "unused_unique_dim.parquet";
  auto const unused_dup = tmp / "unused_dup_dim.parquet";
  auto const fact       = tmp / "fact.parquet";
  fs::create_directories(dim_dir);
  generate_parquet(unused_dim, unused_dup, fact);
  generate_overlapping_dim(dim_dir);
  auto const dim_glob = dim_dir / "*.parquet";

  // A small scan batch makes each file its own pinned chunk, so the chunks overlap in range.
  auto const yaml_path = tmp / "pin_unique_join_byte_cap.yaml";
  write_config(yaml_path,
               "  operator_params:\n"
               "    scan_task_batch_size: 64KiB\n");
  sirius::test::shared_test_env local_env(yaml_path);
  auto con = local_env.make_connection();
  set_option(con, "SET enable_duckdb_fallback = false;");
  auto const sql = join_query(fact, dim_glob);

  SECTION("under the default cap the exact stage proves the key")
  {
    pin(con, dim_glob, "pin_unique_join_overlap_dim");
    CHECK(join_proven_unique(con, sql));
    CHECK(gpu_answer(con, sql) == cpu_answer(sql));
  }

  SECTION("a column over the cap is left unproven")
  {
    // One chunk of k alone is 80 KB, so a 1 KiB cap declines the column at its first chunk.
    set_option(con, "SET pin_table_unique_exact_max_bytes = 1024;");
    pin(con, dim_glob, "pin_unique_join_overlap_dim");
    CHECK_FALSE(join_proven_unique(con, sql));
    CHECK(gpu_answer(con, sql) == cpu_answer(sql));
    set_option(con, "RESET pin_table_unique_exact_max_bytes;");
  }

  con.Query("CALL unpin_table('pin_unique_join_overlap_dim');");
}

TEST_CASE("the exact-stage byte cap is shared by every column the pin retains",
          "[integration][pin_unique_join]")
{
  if (sirius::test::g_shared_env && sirius::test::g_shared_env->is_active()) {
    sirius::test::g_shared_env->pause();
  }
  if (sirius::test::g_integration_env && sirius::test::g_integration_env->is_active()) {
    sirius::test::g_integration_env->pause();
  }
  if (sirius::test::g_integration_env_2gpu && sirius::test::g_integration_env_2gpu->is_active()) {
    sirius::test::g_integration_env_2gpu->pause();
  }

  sirius::test::scratch_dir scratch{"pin_unique_join_shared_cap"};
  auto const& tmp       = scratch.path();
  auto const dim_dir    = tmp / "two_key_dim";
  auto const unused_dim = tmp / "unused_unique_dim.parquet";
  auto const unused_dup = tmp / "unused_dup_dim.parquet";
  auto const fact       = tmp / "fact.parquet";
  fs::create_directories(dim_dir);
  generate_parquet(unused_dim, unused_dup, fact);
  generate_overlapping_two_key_dim(dim_dir);
  auto const dim_glob = dim_dir / "*.parquet";

  // A small scan batch makes each file its own pinned chunk, so the chunks overlap in range. One
  // column of one chunk is 80 KB, so both chunks of one column are 160 KB.
  auto const yaml_path = tmp / "pin_unique_join_shared_cap.yaml";
  write_config(yaml_path,
               "  operator_params:\n"
               "    scan_task_batch_size: 64KiB\n");
  sirius::test::shared_test_env local_env(yaml_path);
  auto con = local_env.make_connection();
  set_option(con, "SET enable_duckdb_fallback = false;");
  auto const on_k  = join_query_on(fact, dim_glob, "k");
  auto const on_k2 = join_query_on(fact, dim_glob, "k2");

  // The pin retains three columns for the exact stage (k, k2 and payload, whose chunks all overlap
  // in range), 160 KB each; payload is the one that goes first when the cap is short.
  SECTION("a cap that holds k and k2 proves both")
  {
    set_option(con, "SET pin_table_unique_exact_max_bytes = 450000;");
    pin(con, dim_glob, "pin_unique_join_two_key_dim");
    CHECK(join_proven_unique(con, on_k));
    CHECK(join_proven_unique(con, on_k2));
    CHECK(gpu_answer(con, on_k) == cpu_answer(on_k));
    CHECK(gpu_answer(con, on_k2) == cpu_answer(on_k2));
  }

  SECTION("a cap that holds one column keeps the first and leaves the second unproven")
  {
    // Each column alone fits the cap; k and k2 together do not, and the earlier column wins.
    set_option(con, "SET pin_table_unique_exact_max_bytes = 200000;");
    pin(con, dim_glob, "pin_unique_join_two_key_dim");
    CHECK(join_proven_unique(con, on_k));
    CHECK_FALSE(join_proven_unique(con, on_k2));
    CHECK(gpu_answer(con, on_k) == cpu_answer(on_k));
    CHECK(gpu_answer(con, on_k2) == cpu_answer(on_k2));
  }

  set_option(con, "RESET pin_table_unique_exact_max_bytes;");
  con.Query("CALL unpin_table('pin_unique_join_two_key_dim');");
}

TEST_CASE("a proven string column ahead of an integer key neither hides nor crowds out its proof",
          "[integration][pin_unique_join]")
{
  if (sirius::test::g_shared_env && sirius::test::g_shared_env->is_active()) {
    sirius::test::g_shared_env->pause();
  }
  if (sirius::test::g_integration_env && sirius::test::g_integration_env->is_active()) {
    sirius::test::g_integration_env->pause();
  }
  if (sirius::test::g_integration_env_2gpu && sirius::test::g_integration_env_2gpu->is_active()) {
    sirius::test::g_integration_env_2gpu->pause();
  }

  sirius::test::scratch_dir scratch{"pin_unique_join_named_dim"};
  auto const& tmp       = scratch.path();
  auto const dim_dir    = tmp / "named_dim";
  auto const unused_dim = tmp / "unused_unique_dim.parquet";
  auto const unused_dup = tmp / "unused_dup_dim.parquet";
  auto const fact       = tmp / "fact.parquet";
  fs::create_directories(dim_dir);
  generate_parquet(unused_dim, unused_dup, fact);
  generate_overlapping_named_dim(dim_dir);
  auto const dim_glob = dim_dir / "*.parquet";

  // Each file is its own pinned chunk, and the chunks overlap in range, so both name and k need
  // the exact stage. One chunk of k is 80 KB; one chunk of name is about 150 KB.
  auto const yaml_path = tmp / "pin_unique_join_named_dim.yaml";
  write_config(yaml_path,
               "  operator_params:\n"
               "    scan_task_batch_size: 64KiB\n");
  sirius::test::shared_test_env local_env(yaml_path);
  auto con = local_env.make_connection();
  set_option(con, "SET enable_duckdb_fallback = false;");
  // The subquery puts name ahead of k in the dimension scan's output.
  auto const sql = "SELECT count(*), sum(f.v + d.payload), max(d.name) FROM read_parquet(" +
                   sirius::test::sql_literal(fact.string()) + ") f JOIN (SELECT name, k, payload " +
                   "FROM read_parquet(" + sirius::test::sql_literal(dim_glob.string()) +
                   ")) d ON f.f_k = d.k";

  SECTION("both are proven, and the join on k uses k's proof")
  {
    pin(con, dim_glob, "pin_unique_join_named_dim");
    CHECK(proven_columns_of(con, "pin_unique_join_named_dim") ==
          std::vector<bool>{true, true, false});
    CHECK(join_proven_unique(con, sql));
    CHECK(gpu_answer(con, sql) == cpu_answer(sql));
  }

  SECTION("a cap that holds k alone keeps k's exact check over the earlier string column")
  {
    // name's first chunk alone fits, but not beside k's; both of name's chunks do not fit at all.
    set_option(con, "SET pin_table_unique_exact_max_bytes = 200000;");
    pin(con, dim_glob, "pin_unique_join_named_dim");
    CHECK(proven_columns_of(con, "pin_unique_join_named_dim") ==
          std::vector<bool>{false, true, false});
    CHECK(join_proven_unique(con, sql));
    CHECK(gpu_answer(con, sql) == cpu_answer(sql));
    set_option(con, "RESET pin_table_unique_exact_max_bytes;");
  }

  con.Query("CALL unpin_table('pin_unique_join_named_dim');");
}

TEST_CASE("a big dimension's string id is proven at pin time and fixes the key of its join",
          "[integration][pin_unique_join]")
{
  if (sirius::test::g_shared_env && sirius::test::g_shared_env->is_active()) {
    sirius::test::g_shared_env->pause();
  }
  if (sirius::test::g_integration_env && sirius::test::g_integration_env->is_active()) {
    sirius::test::g_integration_env->pause();
  }
  if (sirius::test::g_integration_env_2gpu && sirius::test::g_integration_env_2gpu->is_active()) {
    sirius::test::g_integration_env_2gpu->pause();
  }

  sirius::test::scratch_dir scratch{"pin_unique_join_big_named_dim"};
  auto const& tmp    = scratch.path();
  auto const dim_dir = tmp / "big_named_dim";
  auto const fact    = tmp / "big_fact.parquet";
  fs::create_directories(dim_dir);
  generate_big_named_dim(dim_dir, fact, big_dim_id::distinct);
  auto const dim_glob = dim_dir / "*.parquet";

  auto const yaml_path = tmp / "pin_unique_join_big_named_dim.yaml";
  write_config(yaml_path,
               "  operator_params:\n"
               "    scan_task_batch_size: 8MiB\n");
  sirius::test::shared_test_env local_env(yaml_path);
  auto con = local_env.make_connection();
  set_option(con, "SET enable_duckdb_fallback = false;");

  pin(con, dim_glob, "pin_unique_join_big_named_dim");
  // With one chunk the id would be proven by that chunk's own check, not by the exact stage.
  REQUIRE(sirius::test::census_entry(con, "pin_unique_join_big_named_dim").chunks > 1);
  // The key and the id are proven. The label and the tier repeat.
  CHECK(proven_columns_of(con, "pin_unique_join_big_named_dim") ==
        std::vector<bool>{true, true, false, false});

  auto const pushdowns = [&] {
    return sirius::test::get_transparent_execution_stats(con).partial_aggregate_pushdowns;
  };

  SECTION("grouped by the id, the aggregate goes below the join")
  {
    // As TPC-DS q11 groups by c_customer_id: not by the join key, but one id is one row of the
    // dimension and so one key.
    auto const sql    = per_group_of_big_dim(fact, dim_glob, "d.id, d.label");
    auto const before = pushdowns();
    CHECK(gpu_answer(con, sql) == cpu_answer(sql));
    CHECK(pushdowns() > before);
  }

  SECTION("grouped by columns that repeat, it stays above")
  {
    auto const sql    = per_group_of_big_dim(fact, dim_glob, "d.label, d.tier");
    auto const before = pushdowns();
    CHECK(gpu_answer(con, sql) == cpu_answer(sql));
    CHECK(pushdowns() == before);
  }

  SECTION("with pin_table_prove_unique_keys off the id proves nothing")
  {
    set_option(con, "SET pin_table_prove_unique_keys = false;");
    auto const sql    = per_group_of_big_dim(fact, dim_glob, "d.id, d.label");
    auto const before = pushdowns();
    CHECK(gpu_answer(con, sql) == cpu_answer(sql));
    CHECK(pushdowns() == before);
    set_option(con, "RESET pin_table_prove_unique_keys;");
  }

  con.Query("CALL unpin_table('pin_unique_join_big_named_dim');");
}

TEST_CASE("a big dimension's string id that repeats or holds a NULL proves nothing",
          "[integration][pin_unique_join]")
{
  if (sirius::test::g_shared_env && sirius::test::g_shared_env->is_active()) {
    sirius::test::g_shared_env->pause();
  }
  if (sirius::test::g_integration_env && sirius::test::g_integration_env->is_active()) {
    sirius::test::g_integration_env->pause();
  }
  if (sirius::test::g_integration_env_2gpu && sirius::test::g_integration_env_2gpu->is_active()) {
    sirius::test::g_integration_env_2gpu->pause();
  }

  // An id that repeats only across the pin's chunks passes every chunk's own check, so nothing
  // but the exact stage's sort of the whole column finds it. An id with a NULL is refused at
  // the chunk that holds it.
  auto id = big_dim_id::repeats_across_files;
  SECTION("an id that repeats only across the pin's chunks") {}
  SECTION("an id with a NULL") { id = big_dim_id::has_null; }

  sirius::test::scratch_dir scratch{"pin_unique_join_big_unproven_dim"};
  auto const& tmp    = scratch.path();
  auto const dim_dir = tmp / "big_unproven_dim";
  auto const fact    = tmp / "big_fact.parquet";
  fs::create_directories(dim_dir);
  generate_big_named_dim(dim_dir, fact, id);
  auto const dim_glob = dim_dir / "*.parquet";

  auto const yaml_path = tmp / "pin_unique_join_big_unproven_dim.yaml";
  write_config(yaml_path,
               "  operator_params:\n"
               "    scan_task_batch_size: 8MiB\n");
  sirius::test::shared_test_env local_env(yaml_path);
  auto con = local_env.make_connection();
  set_option(con, "SET enable_duckdb_fallback = false;");

  pin(con, dim_glob, "pin_unique_join_big_unproven_dim");
  // With one chunk the repeat would be within a chunk, and the exact stage would not be tested.
  REQUIRE(sirius::test::census_entry(con, "pin_unique_join_big_unproven_dim").chunks > 1);
  // Only the key is proven.
  CHECK(proven_columns_of(con, "pin_unique_join_big_unproven_dim") ==
        std::vector<bool>{true, false, false, false});

  // Grouped by the id, the aggregate stays above the join: the counter is what shows it. The
  // answer also holds the number of groups, where the two rows that share an id and a label make
  // one group, and the row without an id makes its own.
  auto const sql = per_group_of_big_dim(fact, dim_glob, "d.id, d.label");
  auto const before =
    sirius::test::get_transparent_execution_stats(con).partial_aggregate_pushdowns;
  CHECK(gpu_answer(con, sql) == cpu_answer(sql));
  CHECK(sirius::test::get_transparent_execution_stats(con).partial_aggregate_pushdowns == before);

  con.Query("CALL unpin_table('pin_unique_join_big_unproven_dim');");
}

TEST_CASE("a pin that lacks a column the scan reads proves nothing for that scan",
          "[integration][pin_unique_join]")
{
  if (sirius::test::g_shared_env && sirius::test::g_shared_env->is_active()) {
    sirius::test::g_shared_env->pause();
  }
  if (sirius::test::g_integration_env && sirius::test::g_integration_env->is_active()) {
    sirius::test::g_integration_env->pause();
  }
  if (sirius::test::g_integration_env_2gpu && sirius::test::g_integration_env_2gpu->is_active()) {
    sirius::test::g_integration_env_2gpu->pause();
  }

  sirius::test::scratch_dir scratch{"pin_unique_join_key_only"};
  auto const& tmp       = scratch.path();
  auto const unique_dim = tmp / "unique_dim.parquet";
  auto const dup_dim    = tmp / "dup_dim.parquet";
  auto const fact       = tmp / "fact.parquet";
  generate_parquet(unique_dim, dup_dim, fact);

  auto const yaml_path = tmp / "pin_unique_join_key_only.yaml";
  write_config(yaml_path);
  sirius::test::shared_test_env local_env(yaml_path);
  auto con = local_env.make_connection();
  set_option(con, "SET enable_duckdb_fallback = false;");

  // The pin holds the key alone. A scan that also reads the payload cannot be served from it and
  // reads the file, which need not be what was pinned, so the pin's proof does not speak for it.
  pin(con, unique_dim, "pin_unique_join_key_only", "'k'");
  auto const reads_payload = join_query(fact, unique_dim);
  auto const reads_key     = "SELECT count(*), sum(f.v) FROM read_parquet(" +
                         sirius::test::sql_literal(fact.string()) + ") f JOIN read_parquet(" +
                         sirius::test::sql_literal(unique_dim.string()) + ") d ON f.f_k = d.k";

  SECTION("a scan that reads a column the pin lacks is not proven")
  {
    CHECK_FALSE(join_proven_unique(con, reads_payload));
    CHECK(gpu_answer(con, reads_payload) == cpu_answer(reads_payload));
  }

  SECTION("a scan the pin holds every column of is proven")
  {
    CHECK(join_proven_unique(con, reads_key));
    CHECK(gpu_answer(con, reads_key) == cpu_answer(reads_key));
  }

  SECTION("a second pin of the file that holds the scan's columns proves it")
  {
    pin(con, unique_dim, "pin_unique_join_whole");
    CHECK(join_proven_unique(con, reads_payload));
    CHECK(gpu_answer(con, reads_payload) == cpu_answer(reads_payload));
    con.Query("CALL unpin_table('pin_unique_join_whole');");
  }

  auto const sql =
    "SELECT count(*), sum(total) FROM (SELECT d.payload, sum(f.v::DOUBLE) AS total "
    "FROM read_parquet(" +
    sirius::test::sql_literal(fact.string()) + ") f JOIN read_parquet(" +
    sirius::test::sql_literal(unique_dim.string()) + ") d ON f.f_k = d.k GROUP BY d.payload)";
  auto const moves = [&] {
    std::size_t moved = 0;
    REQUIRE(sirius_plan(con, sql, &moved));
    return moved;
  };

  SECTION("the current file cannot prove a pinned lookup label distinct")
  {
    // Only the second pin covers the label, which repeats there. The replacement file has
    // distinct labels under the same names and types.
    write_dim(unique_dim, "range AS k, range // 2 AS payload");
    pin(con, unique_dim, "pin_unique_join_whole");
    auto const pinned = cpu_answer(sql);
    write_dim(unique_dim, "range AS k, range AS payload");
    REQUIRE(cpu_answer(sql) != pinned);

    auto const queries = sirius::planner::testing::host_parquet_queries;
    CHECK(moves() == 0);
    set_option(con, "SET pin_table_prove_unique_keys = false;");
    CHECK(moves() == 0);
    CHECK(sirius::planner::testing::host_parquet_queries == queries);
    auto const before = sirius::test::get_transparent_execution_stats(con);
    CHECK(gpu_answer(con, sql) == pinned);
    sirius::test::require_execution_path(before,
                                         sirius::test::get_transparent_execution_stats(con),
                                         sirius::test::execution_path::gpu);
    set_option(con, "RESET pin_table_prove_unique_keys;");

    // The remaining key-only pin cannot serve this scan. Its label now comes from the file.
    set_option(con, "CALL unpin_table('pin_unique_join_whole');");
    CHECK(moves() == 1);
  }

  SECTION("a partial pin can retain a repeated label when the key is added after planning")
  {
    // A column-major GPU pin adds the missing columns on re-pin, keeping its existing values.
    auto const add_column = [&](std::string const& column) {
      set_option(con,
                 "CALL pin_table(" + sirius::test::sql_literal(unique_dim.string()) +
                   ", name='pin_unique_join_extend', tier='gpu', compression=false, cols=['" +
                   column + "'])");
    };
    write_dim(unique_dim, "range AS k, range // 2 AS payload");
    add_column("payload");
    auto const pinned = cpu_answer(sql);
    write_dim(unique_dim, "range AS k, range AS payload");
    REQUIRE(cpu_answer(sql) != pinned);

    auto const queries = sirius::planner::testing::host_parquet_queries;
    CHECK(moves() == 0);
    set_option(con, "SET pin_table_prove_unique_keys = false;");
    CHECK(moves() == 0);
    CHECK(sirius::planner::testing::host_parquet_queries == queries);
    set_option(con, "RESET pin_table_prove_unique_keys;");
    add_column("k");
    CHECK(moves() == 0);
    auto const before = sirius::test::get_transparent_execution_stats(con);
    CHECK(gpu_answer(con, sql) == pinned);
    sirius::test::require_execution_path(before,
                                         sirius::test::get_transparent_execution_stats(con),
                                         sirius::test::execution_path::gpu);
    set_option(con, "CALL unpin_table('pin_unique_join_extend');");
    CHECK(moves() == 1);
  }

  SECTION("a pin must match a label by both position and name")
  {
    // The label is now at position 1, where the old pin held another column.
    write_dim(unique_dim, "range // 2 AS payload, range // 2 AS other");
    pin(con, unique_dim, "pin_unique_join_old_schema");
    write_dim(unique_dim, "range AS k, range AS payload");
    CHECK(moves() == 1);
    set_option(con, "CALL unpin_table('pin_unique_join_old_schema');");
  }

  SECTION("a pinned label must also be distinct if the scan falls back to the file")
  {
    write_dim(unique_dim, "range AS k, range AS payload");
    pin(con, unique_dim, "pin_unique_join_whole");
    auto const pinned = cpu_answer(sql);
    CHECK(moves() == 1);
    set_option(con, "SET pin_table_prove_unique_keys = false;");
    CHECK(moves() == 0);
    set_option(con, "RESET pin_table_prove_unique_keys;");

    // The pin still holds distinct labels, but if it fails, the file supplies repeated ones.
    write_dim(unique_dim, "range AS k, range // 2 AS payload");
    auto const disk = cpu_answer(sql);
    REQUIRE(disk != pinned);
    CHECK(moves() == 0);

    auto& scans          = sirius::test::get_registered_sirius_context(con)->get_scan_manager();
    std::size_t attempts = 0;
    scans.probe_pin_serving_for_testing([&](std::string_view) {
      ++attempts;
      throw std::runtime_error("made to fail by the test");
    });
    auto const before = sirius::test::get_transparent_execution_stats(con);
    auto const actual = gpu_answer(con, sql);
    scans.probe_pin_serving_for_testing({});
    CHECK(attempts == 1);
    CHECK(actual == disk);
    sirius::test::require_execution_path(before,
                                         sirius::test::get_transparent_execution_stats(con),
                                         sirius::test::execution_path::gpu);
    set_option(con, "CALL unpin_table('pin_unique_join_whole');");
  }

  con.Query("CALL unpin_table('pin_unique_join_key_only');");
}

TEST_CASE("a swapped build uses a pin's unique keys only when the pin serves the scan",
          "[integration][pin_unique_join][pin_build_proof]")
{
  if (sirius::test::g_shared_env && sirius::test::g_shared_env->is_active()) {
    sirius::test::g_shared_env->pause();
  }
  if (sirius::test::g_integration_env && sirius::test::g_integration_env->is_active()) {
    sirius::test::g_integration_env->pause();
  }
  if (sirius::test::g_integration_env_2gpu && sirius::test::g_integration_env_2gpu->is_active()) {
    sirius::test::g_integration_env_2gpu->pause();
  }
  sirius::test::scratch_dir scratch{"pin_build_proof"};
  auto const& tmp        = scratch.path();
  auto const dim         = tmp / "dim_*.parquet";
  auto const fact        = tmp / "fact.parquet";
  auto const config      = tmp / "pin_build_proof.yaml";
  auto const write_parts = [&](std::string const& key) {
    sirius::test::scoped_sirius_disable disable;
    duckdb::DuckDB db(nullptr);
    duckdb::Connection gen(db);
    for (auto const part : {0, 1}) {
      auto const file = tmp / ("dim_" + std::to_string(part) + ".parquet");
      run_generator(gen,
                    "COPY (SELECT " + key + " AS k, range AS payload FROM range(" +
                      std::to_string(part * dim_rows / 2) + ", " +
                      std::to_string((part + 1) * dim_rows / 2) + ")) TO " +
                      sirius::test::sql_literal(file.string()) +
                      " (FORMAT PARQUET, COMPRESSION UNCOMPRESSED)");
    }
  };
  write_parts("range");
  write_dim(fact, "range AS k, range * 3 AS v");
  write_config(config);
  sirius::test::shared_test_env local_env(config);
  auto con = local_env.make_connection();
  set_option(con, "SET enable_duckdb_fallback = false");
  set_option(con, "SET enable_late_dimension_join = false");
  set_option(con, "SET enable_dynamic_filter = false");
  set_option(con, "SET enable_runtime_distinct_build_probe = false");
  // Leave the filtered input on the probe side until Sirius makes the build decision.
  set_option(con,
             "SET disabled_optimizers = 'statistics_propagation,join_order,build_side_probe_side,"
             "in_clause,compressed_materialization,partial_aggregate_pushdown,grouping_sets,"
             "aggregate_reuse,distinct_aggregate_rewrite,scalar_fn_pushdown,late_materialization'");
  set_option(con, "SET pin_table_prove_unique_keys = true");
  pin(con, dim, "pin_build_proof");
  auto const query = [&](std::string const& estimate) {
    return "SELECT count(*), sum(d.payload + f.v) FROM read_parquet(" +
           sirius::test::sql_literal(dim.string()) + ") d JOIN read_parquet(" +
           sirius::test::sql_literal(fact.string()) + ", explicit_cardinality=" + estimate +
           ") f ON d.k = f.k WHERE d.payload < 18000";
  };
  auto const kept    = query("20000");
  auto const swapped = query("100000000000");
  auto const pinned  = cpu_answer(swapped);
  write_parts("range // 2");
  auto const disk = cpu_answer(swapped);
  REQUIRE(disk == std::vector<std::string>{"18000|404964000|"});
  REQUIRE(disk != pinned);
  REQUIRE_FALSE(join_proven_unique(con, kept));
  REQUIRE(join_proven_unique(con, swapped));
  CHECK(gpu_answer(con, swapped) == pinned);

  SECTION("a failed pin reads the duplicate keys from disk")
  {
    auto& scans           = sirius::test::get_registered_sirius_context(con)->get_scan_manager();
    auto const check_miss = [&](std::string const& sql) {
      std::size_t attempts = 0;
      scans.probe_pin_serving_for_testing([&](std::string_view) {
        ++attempts;
        throw std::runtime_error("made to fail by the test");
      });
      auto const before = sirius::test::get_transparent_execution_stats(con);
      auto const actual = gpu_answer(con, sql);
      scans.probe_pin_serving_for_testing({});
      sirius::test::require_execution_path(before,
                                           sirius::test::get_transparent_execution_stats(con),
                                           sirius::test::execution_path::gpu);
      REQUIRE(attempts == 1);
      CHECK(actual == disk);
    };
    check_miss(kept);
    check_miss(swapped);
    // A one-byte residency budget forces the STANDARD path.
    set_option(con, "SET max_build_probe_resident_bytes = 1");
    check_miss(swapped);
    set_option(con, "SET pin_table_prove_unique_keys = false");
    CHECK_FALSE(join_proven_unique(con, swapped));
    check_miss(swapped);
  }

  SECTION("the pin's snapshot must survive from planning to execution")
  {
    for (bool const replace : {false, true}) {
      CAPTURE(replace);
      auto prepared = duckdb::make_shared_ptr<duckdb::PreparedStatementData>(
        duckdb::StatementType::SELECT_STATEMENT);
      auto plan = sirius_plan(con, swapped, nullptr, nullptr, prepared.get());
      std::vector<sirius::op::sirius_physical_hash_join*> joins;
      collect_hash_joins(plan.get(), joins);
      REQUIRE(joins.size() == 1);
      if (replace) {
        set_option(con, "CALL unpin_table('pin_build_proof')");
        pin(con, dim, "pin_build_proof");
      }
      // Run this exact plan so a replan cannot hide a stale proof.
      auto statement = duckdb::make_shared_ptr<sirius::sirius_prepared_statement_data>(
        std::move(prepared), std::move(plan));
      auto runtime = sirius::test::get_registered_sirius_context(con);
      con.BeginTransaction();
      duckdb::SiriusContext::StandaloneQueryScope window(*runtime, *con.context, "pin_build_proof");
      sirius::sirius_interface interface(*con.context);
      auto result =
        interface.sirius_execute_query(*con.context, swapped, statement, window.query_id());
      REQUIRE(result);
      if (result->HasError()) { UNSCOPED_INFO(result->GetError()); }
      REQUIRE_FALSE(result->HasError());
      CHECK(joins.front()->unique_build_keys == !replace);
      CHECK(rows_of(*result) == (replace ? disk : pinned));
      std::move(window).finish();
      con.Rollback();
    }
  }

  SECTION("neither worker can use the full pin for its shard")
  {
    for (auto const worker : {0, 1}) {
      CAPTURE(worker);
      set_option(con, "SET sirius_exchange_worker = " + std::to_string(worker));
      set_option(con, "SET sirius_exchange_peers = '127.0.0.1:1,127.0.0.1:2'");
      sirius::planner::plan_description description;
      CHECK_FALSE(join_proven_unique(con, swapped, &description));
      // The second scan is the swapped build. Each worker reads just one of its two files.
      REQUIRE(description.scans.size() == 2);
      auto const& build = description.scans.back();
      REQUIRE(build.files.size() == 2);
      REQUIRE(build.shards.size() == 2);
      REQUIRE(build.shards[worker].size() == 1);
      CHECK(build.shards[worker].front().file == worker);
      set_option(con, "SET sirius_exchange_peers = ''");
    }
  }
  set_option(con, "CALL unpin_table('pin_build_proof')");
}

TEST_CASE("a worker's pin can repeat a lookup label from another shard",
          "[integration][pin_unique_join][proof_shard]")
{
  if (sirius::test::g_shared_env && sirius::test::g_shared_env->is_active()) {
    sirius::test::g_shared_env->pause();
  }
  if (sirius::test::g_integration_env && sirius::test::g_integration_env->is_active()) {
    sirius::test::g_integration_env->pause();
  }
  if (sirius::test::g_integration_env_2gpu && sirius::test::g_integration_env_2gpu->is_active()) {
    sirius::test::g_integration_env_2gpu->pause();
  }
  sirius::test::scratch_dir scratch{"pin_unique_join_shard"};
  auto const& tmp   = scratch.path();
  auto const a      = tmp / "dim_a.parquet";
  auto const b      = tmp / "dim_b.parquet";
  auto const fact   = tmp / "fact.parquet";
  auto const config = tmp / "pin_unique_join_shard.yaml";
  auto const write  = [](fs::path const& path, std::string const& select) {
    sirius::test::scoped_sirius_disable disable;
    duckdb::DuckDB db(nullptr);
    duckdb::Connection gen(db);
    run_generator(gen,
                  "COPY (" + select + ") TO " + sirius::test::sql_literal(path.string()) +
                    " (FORMAT PARQUET, COMPRESSION UNCOMPRESSED)");
  };
  // DuckDB substitutes the fact key for a grouped lookup key on integer equijoins.
  // Floating-point keys keep the lookup key in the positive control below.
  write(fact, "SELECT (1 + range % 4)::DOUBLE AS f_k, range AS v FROM range(40)");
  write(a, "SELECT range::DOUBLE AS k, range + 2 AS payload FROM range(1, 3)");
  write(b, "SELECT range::DOUBLE AS k, range AS payload FROM range(3, 5)");
  write_config(config);
  sirius::test::shared_test_env local_env(config);
  auto con = local_env.make_connection();
  set_option(con, "SET enable_duckdb_fallback = false");

  // Each shard is distinct even in the pin. Together the old A and current B repeat 3 and 4.
  pin(con, a, "pin_unique_join_shard");
  write(a, "SELECT range::DOUBLE AS k, range AS payload FROM range(1, 3)");
  REQUIRE(fs::file_size(a) == fs::file_size(b));
  auto const labels = "SELECT k::BIGINT, payload FROM read_parquet(" +
                      sirius::test::sql_literal(a.string()) + ") ORDER BY k";
  auto const before = sirius::test::get_transparent_execution_stats(con);
  CHECK(gpu_answer(con, labels) == std::vector<std::string>{"1|3|", "2|4|"});
  sirius::test::require_execution_path(
    before, sirius::test::get_transparent_execution_stats(con), sirius::test::execution_path::gpu);
  CHECK(cpu_answer(labels) == std::vector<std::string>{"1|1|", "2|2|"});

  auto const query = [&](std::string const& groups) {
    return "SELECT d.payload, sum(f.v::DOUBLE) FROM read_parquet(" +
           sirius::test::sql_literal(fact.string()) + ") f JOIN read_parquet(" +
           sirius::test::sql_literal((tmp / "dim_*.parquet").string()) +
           ") d ON f.f_k = d.k GROUP BY " + groups;
  };
  // A local scan of both files cannot use the single-file pin.
  std::size_t moved = 0;
  REQUIRE(sirius_plan(con, query("d.payload"), &moved));
  CHECK(moved == 1);

  for (auto const worker : {0, 1}) {
    CAPTURE(worker);
    // Set the worker before the peers so SET does not connect.
    set_option(con, "SET sirius_exchange_worker = " + std::to_string(worker));
    set_option(con, "SET sirius_exchange_peers = '127.0.0.1:1,127.0.0.1:2'");
    sirius::planner::plan_description description;
    auto const queries = sirius::planner::testing::host_parquet_queries;
    REQUIRE(sirius_plan(con, query("d.payload"), &moved, &description));
    CHECK(moved == 0);
    CHECK(sirius::planner::testing::host_parquet_queries == queries);
    auto const lookup = std::ranges::find(description.scans,
                                          std::vector<std::string>{a.string(), b.string()},
                                          &sirius::planner::plan_description::scan::files);
    REQUIRE(lookup != description.scans.end());
    REQUIRE(lookup->shards.size() == 2);
    REQUIRE(lookup->shards[worker].size() == 1);
    CHECK(lookup->shards[worker].front().file == worker);
    // Grouping by the join key itself needs no proof about the labels.
    REQUIRE(sirius_plan(con, query("d.k, d.payload"), &moved, &description));
    CHECK(moved == 1);
    set_option(con, "SET sirius_exchange_peers = ''");
  }
  set_option(con, "CALL unpin_table('pin_unique_join_shard')");

  // Without a pin of these files, every worker reads what the proof read (TPC-H q9's nation).
  for (auto const worker : {0, 1}) {
    CAPTURE(worker);
    set_option(con, "SET sirius_exchange_worker = " + std::to_string(worker));
    set_option(con, "SET sirius_exchange_peers = '127.0.0.1:1,127.0.0.1:2'");
    sirius::planner::plan_description description;
    auto const queries = sirius::planner::testing::host_parquet_queries;
    REQUIRE(sirius_plan(con, query("d.payload"), &moved, &description));
    CHECK(moved == 1);
    CHECK(sirius::planner::testing::host_parquet_queries > queries);
    set_option(con, "SET sirius_exchange_peers = ''");
  }
}

TEST_CASE("a scan one pin cannot serve is served from another pin of the same file",
          "[integration][pin_unique_join]")
{
  if (sirius::test::g_shared_env && sirius::test::g_shared_env->is_active()) {
    sirius::test::g_shared_env->pause();
  }
  if (sirius::test::g_integration_env && sirius::test::g_integration_env->is_active()) {
    sirius::test::g_integration_env->pause();
  }
  if (sirius::test::g_integration_env_2gpu && sirius::test::g_integration_env_2gpu->is_active()) {
    sirius::test::g_integration_env_2gpu->pause();
  }

  sirius::test::scratch_dir scratch{"pin_unique_join_two_pins"};
  auto const& tmp       = scratch.path();
  auto const unique_dim = tmp / "unique_dim.parquet";
  auto const dup_dim    = tmp / "dup_dim.parquet";
  auto const fact       = tmp / "fact.parquet";
  generate_parquet(unique_dim, dup_dim, fact);

  auto const yaml_path = tmp / "pin_unique_join_two_pins.yaml";
  write_config(yaml_path);
  sirius::test::shared_test_env local_env(yaml_path);
  auto con = local_env.make_connection();
  set_option(con, "SET enable_duckdb_fallback = false;");

  // Two pins of the dimension, each able to serve its scan, so the planner uses their proof.
  std::string const first  = "pin_unique_join_two_pins_a";
  std::string const second = "pin_unique_join_two_pins_b";
  pin(con, unique_dim, first);
  pin(con, unique_dim, second);
  auto const sql = join_query(fact, unique_dim);
  REQUIRE(join_proven_unique(con, sql));

  // The file gets other payloads once it is pinned, so the answer tells a scan served from a
  // pin from one that read the file.
  auto const pinned_answer = cpu_answer(sql);
  write_dim(unique_dim, "range AS k, range * 5 AS payload");
  auto const file_answer = cpu_answer(sql);
  REQUIRE(pinned_answer != file_answer);

  auto ctx = sirius::test::get_registered_sirius_context(con);
  REQUIRE(ctx);
  auto& scans = ctx->get_scan_manager();

  // The pins are tried in no fixed order, so the test fails pins by their turn, not their name.
  std::size_t failures = 0;
  SECTION("no pin fails") {}
  SECTION("the first pin tried fails") { failures = 1; }
  SECTION("both pins fail, and the scan reads the file") { failures = 2; }

  std::vector<std::string> tried;
  scans.probe_pin_serving_for_testing([&](std::string_view name) {
    tried.emplace_back(name);
    if (tried.size() <= failures) { throw std::runtime_error("made to fail by the test"); }
  });
  auto const answer = gpu_answer(con, sql);
  scans.probe_pin_serving_for_testing({});

  // A sound pin ends the search; a failed one hands the scan to the other.
  REQUIRE(tried.size() == std::min<std::size_t>(failures + 1, 2));
  if (tried.size() == 2) { CHECK(tried[0] != tried[1]); }
  CHECK(answer == (failures == 2 ? file_answer : pinned_answer));

  con.Query("CALL unpin_table('" + first + "');");
  con.Query("CALL unpin_table('" + second + "');");
}

TEST_CASE("a pin does not serve a scan of a file whose columns have since changed places",
          "[integration][pin_unique_join]")
{
  if (sirius::test::g_shared_env && sirius::test::g_shared_env->is_active()) {
    sirius::test::g_shared_env->pause();
  }
  if (sirius::test::g_integration_env && sirius::test::g_integration_env->is_active()) {
    sirius::test::g_integration_env->pause();
  }
  if (sirius::test::g_integration_env_2gpu && sirius::test::g_integration_env_2gpu->is_active()) {
    sirius::test::g_integration_env_2gpu->pause();
  }

  sirius::test::scratch_dir scratch{"pin_unique_join_reordered"};
  auto const& tmp       = scratch.path();
  auto const unique_dim = tmp / "unique_dim.parquet";
  auto const dup_dim    = tmp / "dup_dim.parquet";
  auto const fact       = tmp / "fact.parquet";
  generate_parquet(unique_dim, dup_dim, fact);

  auto const yaml_path = tmp / "pin_unique_join_reordered.yaml";
  write_config(yaml_path);
  sirius::test::shared_test_env local_env(yaml_path);
  auto con = local_env.make_connection();
  set_option(con, "SET enable_duckdb_fallback = false;");

  // The older pin holds (k, payload). The file then holds (payload, k), with other payloads: a
  // scan of it asks for positions at which the older pin holds the other column.
  std::string const older = "pin_unique_join_reordered_older";
  std::string const newer = "pin_unique_join_reordered_newer";
  pin(con, unique_dim, older);
  write_dim(unique_dim, "range * 5 AS payload, range AS k");
  auto const sql         = join_query(fact, unique_dim);
  auto const file_answer = cpu_answer(sql);

  auto ctx = sirius::test::get_registered_sirius_context(con);
  REQUIRE(ctx);
  auto& scans = ctx->get_scan_manager();
  std::vector<std::string> tried;

  SECTION("with the older pin alone, the scan reads the file")
  {
    scans.probe_pin_serving_for_testing([&](std::string_view name) { tried.emplace_back(name); });
    auto const answer = gpu_answer(con, sql);
    scans.probe_pin_serving_for_testing({});
    CHECK(tried.empty());
    CHECK(answer == file_answer);
  }

  SECTION("when a newer pin fails, the scan does not turn to the older one")
  {
    pin(con, unique_dim, newer);
    scans.probe_pin_serving_for_testing([&](std::string_view name) {
      tried.emplace_back(name);
      throw std::runtime_error("made to fail by the test");
    });
    auto const answer = gpu_answer(con, sql);
    scans.probe_pin_serving_for_testing({});
    CHECK(tried == std::vector<std::string>{newer});
    CHECK(answer == file_answer);
    con.Query("CALL unpin_table('" + newer + "');");
  }

  con.Query("CALL unpin_table('" + older + "');");
}

TEST_CASE("a Hive partition column is not proven unique by a same-named file column",
          "[integration][pin_unique_join]")
{
  if (sirius::test::g_shared_env && sirius::test::g_shared_env->is_active()) {
    sirius::test::g_shared_env->pause();
  }
  if (sirius::test::g_integration_env && sirius::test::g_integration_env->is_active()) {
    sirius::test::g_integration_env->pause();
  }
  if (sirius::test::g_integration_env_2gpu && sirius::test::g_integration_env_2gpu->is_active()) {
    sirius::test::g_integration_env_2gpu->pause();
  }

  sirius::test::scratch_dir scratch{"pin_unique_join_hive"};
  auto const& tmp       = scratch.path();
  auto const hive_dir   = tmp / "hive_dim";
  auto const unused_dim = tmp / "unused_unique_dim.parquet";
  auto const unused_dup = tmp / "unused_dup_dim.parquet";
  auto const fact       = tmp / "fact.parquet";
  fs::create_directories(hive_dir);
  generate_parquet(unused_dim, unused_dup, fact);
  generate_hive_dim(hive_dir);
  auto const hive_glob = hive_dir / "*" / "*.parquet";

  auto const yaml_path = tmp / "pin_unique_join_hive.yaml";
  write_config(yaml_path);
  sirius::test::shared_test_env local_env(yaml_path);
  auto con = local_env.make_connection();
  set_option(con, "SET enable_duckdb_fallback = false;");
  pin(con, hive_glob, "pin_unique_join_hive_dim");

  auto const query = [&](std::string const& hive_option) {
    return "SELECT count(*), sum(f.v + d.payload) FROM read_parquet(" +
           sirius::test::sql_literal(fact.string()) + ") f JOIN read_parquet(" +
           sirius::test::sql_literal(hive_glob.string()) + ", hive_partitioning=" + hive_option +
           ") d ON f.f_k = d.year";
  };

  SECTION("with Hive partitioning the scan's year is the directory's and is not proven")
  {
    // f_k reaches 2020 and 2021, each of which matches 500 rows, so a wrong proof would keep one
    // match per row. Sirius cannot execute a Hive-partitioned scan on the GPU yet, so this case
    // checks the plan alone.
    CHECK_FALSE(join_proven_unique(con, query("true")));
  }

  SECTION("without Hive partitioning the file's year column is still proven")
  {
    auto const sql = query("false");
    CHECK(join_proven_unique(con, sql));
    CHECK(gpu_answer(con, sql) == cpu_answer(sql));
  }

  con.Query("CALL unpin_table('pin_unique_join_hive_dim');");
}

TEST_CASE("a scan that does not return the files' own columns is not proven from the pin",
          "[integration][pin_unique_join]")
{
  if (sirius::test::g_shared_env && sirius::test::g_shared_env->is_active()) {
    sirius::test::g_shared_env->pause();
  }
  if (sirius::test::g_integration_env && sirius::test::g_integration_env->is_active()) {
    sirius::test::g_integration_env->pause();
  }
  if (sirius::test::g_integration_env_2gpu && sirius::test::g_integration_env_2gpu->is_active()) {
    sirius::test::g_integration_env_2gpu->pause();
  }

  sirius::test::scratch_dir scratch{"pin_unique_join_raw_columns"};
  auto const& tmp       = scratch.path();
  auto const unique_dim = tmp / "unique_dim.parquet";
  auto const dup_dim    = tmp / "dup_dim.parquet";
  auto const fact       = tmp / "fact.parquet";
  generate_parquet(unique_dim, dup_dim, fact);

  auto const yaml_path = tmp / "pin_unique_join_raw_columns.yaml";
  write_config(yaml_path);
  sirius::test::shared_test_env local_env(yaml_path);
  auto con = local_env.make_connection();
  set_option(con, "SET enable_duckdb_fallback = false;");
  pin(con, unique_dim, "pin_unique_join_raw_columns_dim");

  auto const query = [&](std::string const& options) {
    return "SELECT count(*), sum(f.v + d.payload) FROM read_parquet(" +
           sirius::test::sql_literal(fact.string()) + ") f JOIN read_parquet(" +
           sirius::test::sql_literal(unique_dim.string()) + options + ") d ON f.f_k = d.k";
  };

  SECTION("a plain scan returns the file's columns and is proven")
  {
    CHECK(join_proven_unique(con, query("")));
  }

  SECTION("union_by_name merges the files' schemas, so the pin's facts do not carry over")
  {
    CHECK_FALSE(join_proven_unique(con, query(", union_by_name = true")));
  }

  con.Query("CALL unpin_table('pin_unique_join_raw_columns_dim');");
}
