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

// Tests for the Phase 2 cached-table compression infrastructure:
//
//  [compression][plan_utils]  — plan utility unit tests (no GPU required)
//  [compression][pin_table]      — end-to-end SQL tests (GPU required):
//    * compressed pin → cached scan result equality vs. uncompressed pin
//    * column-subset projection correctness
//    * compressed footprint < uncompressed logical size
//    * automatic plans without a file, and size/ratio fallbacks

#include <catch.hpp>
#include <compression/compressed_scan.hpp>
#include <compression/plan_utils.hpp>
#include <utils/log_test_utils.hpp>

// standard library
#include <string>
#include <vector>

// ─── Plan utility unit tests (no GPU required) ─────────────────────────────

TEST_CASE("select_plan_blocks - picks blocks by full-table index in pinned order",
          "[compression][plan_utils]")
{
  using sirius::compression::select_plan_blocks;
  // Four full-table columns, one block each. select_plan_blocks re-joins the
  // selected blocks with "\n---\n" (blocks are trimmed on split).
  const std::string full =
    "input -> lz4\n---\ninput -> snappy\n---\ninput -> deflate\n---\ninput "
    "-> bitcomp";

  SECTION("subset preserves the requested (pinned) order")
  {
    // Pin columns [2, 0] (full-table indices), in that pinned order.
    auto s = select_plan_blocks(full, {2, 0});
    REQUIRE(s.has_value());
    REQUIRE(*s == "input -> deflate\n---\ninput -> lz4");
  }

  SECTION("identity over all columns returns every block in order")
  {
    auto s = select_plan_blocks(full, {0, 1, 2, 3});
    REQUIRE(s.has_value());
    REQUIRE(*s ==
            "input -> lz4\n---\ninput -> snappy\n---\ninput -> deflate\n---\ninput -> bitcomp");
  }

  SECTION("out-of-range index yields nullopt (plan does not cover the column)")
  {
    REQUIRE_FALSE(select_plan_blocks(full, {4}).has_value());
    REQUIRE_FALSE(select_plan_blocks(full, {0, 9}).has_value());
  }
}

// ─── End-to-end SQL tests require a GPU (Simpatico JIT) ─────────────────────
//
// These tests gate on GPU availability and use an isolated DuckDB with a
// minimal single-GPU Sirius config.  They:
//   1. Create a small in-memory table.
//   2. Pin it with tier='host' and compression enabled.
//   3. SELECT from the cached table and compare against the raw table.
//   4. Verify compressed_bytes < uncompressed_bytes in the pinned_entry.
//   5. Verify automatic plan selection and raw-storage fallbacks.

#include "operator/mgpu_test_utils.hpp"
#include "pin_table.hpp"
#include "sirius_context.hpp"

#include <cudf/column/column.hpp>

#include <cuda_runtime.h>

#include <compression/decompression_pushdown_policy.hpp>
#include <scan_manager/sirius_scan_manager.hpp>
#include <unistd.h>
#include <utils/dynamic_filter_test_utils.hpp>
#include <utils/log_test_utils.hpp>
#include <utils/pinned_entry_census.hpp>
#include <utils/transparent_execution_test_utils.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

namespace {

// Build a minimal single-GPU Sirius YAML with compression enabled. The scan
// batch size is parameterized so fixtures that need one pin chunk per parquet
// row group can shrink it.
void write_compression_yaml(const fs::path& yaml_path, std::size_t scan_batch_bytes = 100000000)
{
  std::ofstream f(yaml_path);
  f << "sirius:\n"
       "  topology:\n"
       "    num_gpus: 1\n"
       "  memory:\n"
       "    gpu:\n"
       "      usage_limit_fraction: 0.2\n"
       "      reservation_limit_fraction: 1.0\n"
       "    host:\n"
       "      capacity_bytes: 2000000000\n"
       "      initial_number_pools: 4\n"
       "      pool_size: 128\n"
       "      block_size: 1048576\n"
       "  executor:\n"
       "    pipeline:\n"
       "      num_threads: 2\n"
       "    task_creator:\n"
       "      num_threads: 2\n"
       "    downgrade:\n"
       "      num_threads: 1\n"
       "      monitor_period: 10ms\n"
       "  operator_params:\n"
       "    scan_task_batch_size: "
    << scan_batch_bytes
    << "\n"
       "    max_sort_partition_bytes: 0\n"
       "    hash_partition_bytes: 100000000\n"
       "    concat_batch_bytes: 100000000\n"
       "    max_build_hash_table_bytes: 90000000\n"
       "  compression:\n"
       "    min_table_device_fraction: 0\n";
}

bool has_gpu()
{
  int count = 0;
  cudaGetDeviceCount(&count);
  return count >= 1;
}

fs::path make_comp_tmp(const std::string& tag)
{
  return fs::temp_directory_path() / ("sirius-comp-test-" + tag + "-" + std::to_string(::getpid()));
}

// Skip guard shared by every GPU test: emits the standard warning and returns
// true when no GPU is present, so callers can write `if (no_gpu()) return;`.
bool no_gpu()
{
  if (has_gpu()) { return false; }
  WARN("Compression test requires a GPU — skipping");
  return true;
}

// A fresh, empty tmp dir tagged @p tag with a single-GPU compression yaml
// written into it. The caller owns cleanup (fs::remove_all(dir)).
struct comp_env_paths {
  fs::path dir;
  fs::path yaml;
};

comp_env_paths make_comp_env(const std::string& tag, std::size_t scan_batch_bytes = 100000000)
{
  auto dir = make_comp_tmp(tag);
  fs::remove_all(dir);
  fs::create_directories(dir);
  auto yaml = dir / "comp.yaml";
  write_compression_yaml(yaml, scan_batch_bytes);
  return {dir, yaml};
}

// Assert that a completed query @p res succeeded, attaching the DuckDB error to
// the failing assertion on error.
void require_ok(const duckdb::unique_ptr<duckdb::QueryResult>& res, const std::string& what)
{
  REQUIRE(res);
  if (res->HasError()) { UNSCOPED_INFO(what << " error: " << res->GetError()); }
  REQUIRE_FALSE(res->HasError());
}

// Run @p sql on @p con, assert it succeeded, and return the result for
// inspection.
duckdb::unique_ptr<duckdb::QueryResult> run_ok(duckdb::Connection& con,
                                               const std::string& sql,
                                               const std::string& what)
{
  auto res = con.Query(sql);
  require_ok(res, what);
  return res;
}

}  // namespace

namespace {

// Write a plan file for table @p table_name into @p plan_dir containing @p dsl.
void write_plan_file(const fs::path& plan_dir,
                     const std::string& table_name,
                     const std::string& dsl)
{
  fs::create_directories(plan_dir);
  std::ofstream f(plan_dir / (table_name + ".txt"));
  f << dsl;
}

// One bitpack block per pinned column, the plan shape the stacking fixtures share: bitpack
// genuinely shrinks small-range columns, so chunks pass the max_compressed_fraction gate and pin in
// the compressed form (a plan whose output stays input-sized would fall back to uncompressed
// storage instead).
std::string bitpack_plan(std::size_t columns)
{
  const std::string block = "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n";
  std::string dsl;
  for (std::size_t i = 0; i < columns; ++i) {
    if (i > 0) { dsl += "---\n"; }
    dsl += block;
  }
  return dsl;
}

void require_cached_gpu_matches_cpu(duckdb::Connection& con, std::string const& query)
{
  run_ok(con, "SET gpu_execution=false", "CPU reference");
  auto expected = con.Query(query);
  require_ok(expected, "CPU reference");
  run_ok(con, "SET gpu_execution=true", "GPU execution");
  auto const before = sirius::test::get_transparent_execution_stats(con);
  auto actual       = con.Query(query);
  require_ok(actual, "GPU cached scan");
  sirius::test::require_transparent_execution_delta(
    before, sirius::test::get_transparent_execution_stats(con), 1, 0, 1);
  REQUIRE(actual->ColumnCount() == expected->ColumnCount());
  REQUIRE(actual->RowCount() == expected->RowCount());
  for (duckdb::idx_t row = 0; row < expected->RowCount(); ++row) {
    for (duckdb::idx_t column = 0; column < expected->ColumnCount(); ++column) {
      CHECK(duckdb::Value::NotDistinctFrom(actual->Collection().GetValue(column, row),
                                           expected->Collection().GetValue(column, row)));
    }
  }
}

}  // anonymous namespace

TEST_CASE("pin_table compression - result equality vs uncompressed pin",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("eq");

  // SELECT range AS k, range * 3 AS v FROM range(10000):
  //   SUM(k) = 9999*10000/2 = 49995000
  //   SUM(v) = 3 * SUM(k)   = 149985000
  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT range AS k, range * 3 AS v FROM range(10000)", /*num_files=*/1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con = env.make_connection();

  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");

  // Write a plan file for the table that matches the parquet glob name
  auto plan_dir = tmp / "plans";
  write_plan_file(
    plan_dir, "t_comp", "input -> delta -> differences\n---\ninput -> delta -> differences\n");
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  auto pin_comp = con.Query("CALL pin_table('" + glob + "', tier='host', name='t_comp');");
  require_ok(pin_comp, "pin");

  // Query via gpu_execution so Sirius serves the result from the compressed cache.
  const std::string select_sql = "SELECT SUM(k), SUM(v) FROM read_parquet('" + glob + "')";
  auto sum_comp                = con.Query("CALL gpu_execution(\"" + select_sql + "\");");
  require_ok(sum_comp, "select");
  REQUIRE(sum_comp->RowCount() == 1);
  REQUIRE(sum_comp->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(49995000LL));
  REQUIRE(sum_comp->Collection().GetValue(1, 0) == duckdb::Value::BIGINT(149985000LL));

  run_ok(con, "CALL unpin_table('t_comp');", "unpin");

  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - compression parameter overrides session setting",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("param");
  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT (range % 1024)::BIGINT AS k FROM range(20000)", /*num_files=*/1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  auto plan_dir = tmp / "plans";
  write_plan_file(plan_dir, "t_param_on", bitpack_plan(1));
  write_plan_file(plan_dir, "t_param_off", bitpack_plan(1));

  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "plan dir");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "min batch");
  run_ok(con, "SET pin_table_compression_max_compressed_fraction = 1.5;", "fraction");

  run_ok(con, "SET pin_table_compression = false;", "existing compression default off");
  auto pin_on = con.Query("CALL pin_table('" + glob +
                          "', tier => 'host', name => 't_param_on', compression => true);");
  require_ok(pin_on, "pin parameter on");
  auto const on = sirius::test::census_entry(con, "t_param_on");
  REQUIRE(on.chunks > 0);
  REQUIRE(on.compressed_chunks == on.chunks);
  run_ok(con, "CALL unpin_table('t_param_on');", "unpin parameter on");

  run_ok(con, "SET pin_table_compression = true;", "existing compression default on");
  auto pin_off = con.Query("CALL pin_table('" + glob +
                           "', tier => 'host', name => 't_param_off', compression => false);");
  require_ok(pin_off, "pin parameter off");
  auto const off = sirius::test::census_entry(con, "t_param_off");
  REQUIRE(off.chunks > 0);
  REQUIRE(off.compressed_chunks == 0);
  run_ok(con, "CALL unpin_table('t_param_off');", "unpin parameter off");

  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - empty plan dir selects plans automatically",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("emptydir");
  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT (range % 1024)::BIGINT AS k FROM range(20000)", /*num_files=*/1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "min batch");
  run_ok(con, "SET pin_table_compression_max_compressed_fraction = 1.5;", "fraction");

  auto pin = con.Query("CALL pin_table('" + glob +
                       "', tier => 'host', name => 't_emptydir', compression => true);");
  require_ok(pin, "pin with empty plan dir");
  auto const census = sirius::test::census_entry(con, "t_emptydir");
  REQUIRE(census.chunks > 0);
  REQUIRE(census.compressed_chunks == census.chunks);

  run_ok(con, "CALL unpin_table('t_emptydir');", "unpin empty plan dir");

  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - automatic GPU staging failure keeps complete raw chunks",
          "[compression][pin_table][automatic_pin][isolated_context]")
{
  if (no_gpu()) { return; }
  auto const fail_at = GENERATE(std::size_t{1}, std::size_t{2});
  CAPTURE(fail_at);
  // Each small file has one row group; the coalescing budget keeps the three
  // groups separate. Remove the compression size gate to exercise staging.
  auto [tmp, yaml_path] = make_comp_env("staging-failure-" + std::to_string(fail_at), 4096);
  sirius::test::mgpu::generate_parquet_surface(
    tmp,
    "SELECT range AS k, CASE WHEN range % 17 = 0 THEN NULL ELSE range % 97 END AS v, "
    "range * 3 AS w FROM range(10000)",
    3);
  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con        = env.make_connection();
  auto const glob = sirius::test::mgpu::parquet_glob(tmp);
  auto const pin =
    "CALL pin_table('" + glob + "', tier='gpu', name='t_stage', cols=['k','v'], compression=true)";
  // The staging fault is thread-local; execute pin_table on the thread that arms it.
  run_ok(con, "SET threads=1", "keep staging fault on the calling thread");
  run_ok(con, "SET enable_compressed_materialization=false", "native carriers");
  run_ok(con, "SET enable_pinned_zone_map_pruning=true", "capture statistics");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes=0", "remove size gate");
  {
    sirius::testing::scoped_pin_staging_failure fault(fail_at);
    run_ok(con, pin, "pin with failed final staging allocation");
    REQUIRE(fault.failed());
    // No later chunk attempts staging after the failed allocation.
    CHECK(fault.attempts() == fail_at);
  }
  auto const census = sirius::test::census_entry(con, "t_stage");
  REQUIRE(census.chunks == 3);
  REQUIRE(census.compressed_chunks == fail_at - 1);
  auto ctx = sirius::test::get_registered_sirius_context(con);
  REQUIRE(ctx);
  bool found = false;
  ctx->get_scan_manager().visit_pinned_entries(
    [&](std::string_view name, sirius::scan_manager::pinned_entry const& entry) {
      if (name != "t_stage") { return true; }
      found = true;
      CHECK(entry.num_rows == 30000);
      REQUIRE(entry.column_storage.size() == 3);
      REQUIRE(entry.zone_maps.has_stats());
      REQUIRE(entry.zone_maps.column_count() == 2);
      for (std::size_t chunk = 0; chunk < 3; ++chunk) {
        REQUIRE(entry.column_storage[chunk].size() == 2);
        for (std::size_t column = 0; column < 2; ++column) {
          CHECK(entry.column_storage[chunk][column].carrier ==
                cudf::data_type{cudf::type_id::INT64});
          CHECK_FALSE(entry.column_storage[chunk][column].narrowed);
          CHECK(entry.zone_maps.cell(column, chunk) != nullptr);
        }
      }
      if (fail_at == 1) {
        CHECK(entry.device_chunks.empty());
        CHECK(entry.data_batches_by_column.size() == 2);
        CHECK(entry.chunk_memory_spaces.size() == 3);
      } else {
        REQUIRE(entry.device_chunks.size() == 3);
        for (std::size_t chunk = 0; chunk < 3; ++chunk) {
          CHECK(static_cast<bool>(entry.device_chunks[chunk].compressed) == (chunk < fail_at - 1));
          if (!entry.device_chunks[chunk].compressed) {
            REQUIRE(entry.device_chunks[chunk].columns.size() == 2);
            CHECK(entry.device_chunks[chunk].columns[0]->size() == 10000);
            CHECK(entry.device_chunks[chunk].columns[1]->size() == 10000);
          }
        }
      }
      return false;
    });
  REQUIRE(found);
  require_cached_gpu_matches_cpu(
    con, "SELECT k, v FROM read_parquet('" + glob + "') ORDER BY k, v NULLS FIRST");
  if (fail_at == 1) {
    run_ok(con, "SET pin_table_compression_max_compressed_fraction=0", "keep added columns raw");
    run_ok(con,
           "CALL pin_table('" + glob + "', tier='gpu', name='t_stage', cols=['k','w'])",
           "merge additional raw column");
    require_cached_gpu_matches_cpu(
      con, "SELECT k, v, w FROM read_parquet('" + glob + "') ORDER BY k, v NULLS FIRST");
  }
  run_ok(con, "CALL unpin_table('t_stage')", "unpin after failure");
  run_ok(con, "SET pin_table_compression_max_compressed_fraction=0.75", "restore retention gate");
  run_ok(con, pin, "pin after failure scope and cleanup");
  REQUIRE(sirius::test::census_entry(con, "t_stage").compressed_chunks == 3);
  run_ok(con, "CALL unpin_table('t_stage')", "unpin");
  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - raw automatic GPU re-pin replaces compressed storage",
          "[compression][pin_table][automatic_pin][isolated_context]")
{
  if (no_gpu()) { return; }
  auto [tmp, yaml_path] = make_comp_env("compressed-to-raw");
  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT range AS k, range * 3 AS v, range % 11 AS w FROM range(10000)", 1);
  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con        = env.make_connection();
  auto const glob = sirius::test::mgpu::parquet_glob(tmp);
  auto const pin =
    "CALL pin_table('" + glob + "', tier='gpu', name='t_repin', cols=['k','v'], compression=true)";
  run_ok(con, "SET enable_compressed_materialization=false", "native carriers");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes=0", "remove size gate");
  run_ok(con, pin, "initial compressed pin");
  REQUIRE(sirius::test::census_entry(con, "t_repin").compressed_chunks > 0);
  run_ok(con, "SET pin_table_compression_max_compressed_fraction=0", "force raw fallback");
  run_ok(con, pin, "replace compressed pin with raw result");
  REQUIRE(sirius::test::census_entry(con, "t_repin").compressed_chunks == 0);
  run_ok(con,
         "CALL pin_table('" + glob + "', tier='gpu', name='t_repin', cols=['k','w'])",
         "merge columns after raw replacement");
  auto ctx = sirius::test::get_registered_sirius_context(con);
  REQUIRE(ctx);
  bool found = false;
  ctx->get_scan_manager().visit_pinned_entries(
    [&](std::string_view name, sirius::scan_manager::pinned_entry const& entry) {
      if (name != "t_repin") { return true; }
      found = true;
      CHECK(entry.device_chunks.empty());
      CHECK(entry.data_batches_by_column.size() == 3);
      return false;
    });
  REQUIRE(found);
  require_cached_gpu_matches_cpu(con,
                                 "SELECT k, v, w FROM read_parquet('" + glob + "') ORDER BY k");
  run_ok(con, "CALL unpin_table('t_repin')", "unpin");
  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - all-identity automatic plans remain raw",
          "[compression][pin_table][automatic_pin][isolated_context]")
{
  if (no_gpu()) { return; }
  auto const tier       = GENERATE(std::string{"host"}, std::string{"gpu"});
  auto [tmp, yaml_path] = make_comp_env("identity-auto-" + tier);
  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT CASE WHEN range % 3 = 0 THEN NULL ELSE 'abc' END AS s FROM range(1000)", 1);
  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes=0", "remove size gate");
  run_ok(con, "SET pin_table_compression_max_compressed_fraction=1.5", "allow expansion");
  run_ok(con, "CALL pin_table('" + glob + "', tier='" + tier + "', name='t_short')", "pin");
  REQUIRE(sirius::test::census_entry(con, "t_short").compressed_chunks == 0);
  auto result = con.Query("SELECT count(*), count(s) FROM read_parquet('" + glob + "')");
  require_ok(result, "short-string scan");
  CHECK(result->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(1000));
  CHECK(result->Collection().GetValue(1, 0) == duckdb::Value::BIGINT(666));
  run_ok(con, "CALL unpin_table('t_short')", "unpin");
  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - device tier result equality vs uncompressed pin",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("eqdev");

  // Same surface as the host case: SUM(k)=49995000, SUM(v)=149985000.
  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT range AS k, range * 3 AS v FROM range(10000)", /*num_files=*/1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con = env.make_connection();

  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");

  auto plan_dir = tmp / "plans";
  write_plan_file(
    plan_dir, "t_comp_dev", "input -> delta -> differences\n---\ninput -> delta -> differences\n");
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  // tier='gpu' → compressed payload kept in device memory, decompressed on query.
  auto pin_comp = con.Query("CALL pin_table('" + glob + "', tier='gpu', name='t_comp_dev');");
  require_ok(pin_comp, "pin");

  const std::string select_sql = "SELECT SUM(k), SUM(v) FROM read_parquet('" + glob + "')";
  auto sum_comp                = con.Query("CALL gpu_execution(\"" + select_sql + "\");");
  require_ok(sum_comp, "select");
  REQUIRE(sum_comp->RowCount() == 1);
  REQUIRE(sum_comp->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(49995000LL));
  REQUIRE(sum_comp->Collection().GetValue(1, 0) == duckdb::Value::BIGINT(149985000LL));

  run_ok(con, "CALL unpin_table('t_comp_dev');", "unpin");

  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - device tier column-subset projection correctness",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("projdev");

  // SUM(b) = 2*(0+1+...+4999) = 24995000.
  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT range AS a, range * 2 AS b, range * 3 AS c FROM range(5000)", 1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con = env.make_connection();

  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");

  auto plan_dir = tmp / "plans";
  write_plan_file(plan_dir,
                  "t_proj_dev",
                  "input -> delta -> differences\n---\ninput -> delta -> differences\n---\ninput "
                  "-> delta -> differences\n");
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  auto pin = con.Query("CALL pin_table('" + glob + "', tier='gpu', name='t_proj_dev');");
  require_ok(pin, "pin");

  const std::string select_sql = "SELECT SUM(b) FROM read_parquet('" + glob + "')";
  auto res                     = con.Query("CALL gpu_execution(\"" + select_sql + "\");");
  require_ok(res, "select");
  REQUIRE(res->RowCount() == 1);
  REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(24995000LL));

  run_ok(con, "CALL unpin_table('t_proj_dev');", "unpin");

  fs::remove_all(tmp);
}

// ─── Decode-time predicate pushdown ──────────────────────────────────────────
//
// The TPC-H q19 shape: a low-cardinality string column that is only ever
// equality-tested and never projected. On a GPU-tier dictionary pin the scan
// hands the predicate to decompression, which answers it against the four-entry
// key set and returns a BOOL8 mask instead of gathering the decoded chars. The
// observable contract is that the answer does not change — including for the
// shapes that must decline the substitution.

TEST_CASE("pin_table compression - dictionary predicate pushdown preserves results",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("dictpred");

  // Four distinct labels over 5000 rows, mirroring l_shipinstruct. Rows with
  // s = 'DELIVER IN PERSON' are range % 4 == 0 (1250 rows) and carry
  // v = range * 2, so SUM(v) = 2 * 4 * (0 + 1 + ... + 1249) = 6245000.
  sirius::test::mgpu::generate_parquet_surface(
    tmp,
    "SELECT CASE range % 4 WHEN 0 THEN 'DELIVER IN PERSON' WHEN 1 THEN 'COLLECT COD' "
    "WHEN 2 THEN 'NONE' ELSE 'TAKE BACK RETURN' END AS s, range * 2 AS v FROM range(5000)",
    1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");

  auto plan_dir = tmp / "plans";
  // The exact l_shipinstruct plan from the SF1000 lineitem plan file — depth 3,
  // with both keys_offsets and indices bitpacked — so the interception is
  // exercised against the shape production actually decodes, where the indices
  // reach the dictionary rep from a JIT bitpack inverse rather than raw storage.
  // v stays raw so it can be summed.
  write_plan_file(plan_dir,
                  "t_dictpred",
                  "input -> dictionary -> keys_offsets, keys_chars, indices\n"
                  "dictionary.keys_offsets -> bitpack -> chunk_min, chunk_count, chunk_bits, "
                  "packed\n"
                  "dictionary.indices -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
                  "---\ninput -> identity\n");
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  auto pin = con.Query("CALL pin_table('" + glob + "', tier='gpu', name='t_dictpred');");
  require_ok(pin, "pin dictpred");

  // s is filter-only — never in the select list — so the scan may replace it
  // with the decode-time mask. This is the case the optimization exists for.
  auto eq = con.Query("CALL gpu_execution(\"SELECT SUM(v) FROM read_parquet('" + glob +
                      "') WHERE s = 'DELIVER IN PERSON'\");");
  require_ok(eq, "equality pushdown");
  REQUIRE(eq->RowCount() == 1);
  REQUIRE(eq->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(6245000LL));

  // IN over two keys exercises the multi-value LUT: range % 4 in {0, 2} →
  // SUM(v) = 2 * ((0+4+...+4996) + (2+6+...+4998)) = 2 * (3122500 + 3125000).
  auto in_res = con.Query("CALL gpu_execution(\"SELECT SUM(v) FROM read_parquet('" + glob +
                          "') WHERE s IN ('DELIVER IN PERSON', 'NONE')\");");
  require_ok(in_res, "in pushdown");
  REQUIRE(in_res->RowCount() == 1);
  REQUIRE(in_res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(12495000LL));

  // A *projected* dictionary column must not be substituted — the mask would
  // replace the very values the query selects.
  auto proj = con.Query("CALL gpu_execution(\"SELECT COUNT(s), MIN(s) FROM read_parquet('" + glob +
                        "') WHERE s = 'DELIVER IN PERSON'\");");
  require_ok(proj, "projected dictionary column");
  REQUIRE(proj->RowCount() == 1);
  REQUIRE(proj->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(1250LL));
  REQUIRE(proj->Collection().GetValue(1, 0).ToString() == "DELIVER IN PERSON");

  // A non-equality filter is not a candidate and must still evaluate normally.
  auto ne = con.Query("CALL gpu_execution(\"SELECT COUNT(*) FROM read_parquet('" + glob +
                      "') WHERE s <> 'DELIVER IN PERSON'\");");
  require_ok(ne, "inequality falls back");
  REQUIRE(ne->RowCount() == 1);
  REQUIRE(ne->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(3750LL));

  run_ok(con, "CALL unpin_table('t_dictpred');", "unpin dictpred");

  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - predicate pushdown mixes substituted and decoded columns",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("dictpredmix");

  // The literal q19 shape: two filter-only string columns, only one of which a
  // dictionary can answer. l_shipinstruct-alike `s` is dictionary-compressed and
  // substitutes; l_shipmode-alike `m` is str_split and must still be decoded and
  // compared. Rows matching both are range % 12 == 0 (417 rows), v = range * 2 →
  // SUM(v) = 2081664. This is the case that would break if one ineligible
  // candidate disabled the pushdown for its eligible sibling.
  sirius::test::mgpu::generate_parquet_surface(
    tmp,
    "SELECT CASE range % 4 WHEN 0 THEN 'DELIVER IN PERSON' WHEN 1 THEN 'COLLECT COD' "
    "WHEN 2 THEN 'NONE' ELSE 'TAKE BACK RETURN' END AS s, "
    "CASE range % 3 WHEN 0 THEN 'AIR' WHEN 1 THEN 'RAIL' ELSE 'SHIP' END AS m, "
    "range * 2 AS v FROM range(5000)",
    1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");

  auto plan_dir = tmp / "plans";
  write_plan_file(plan_dir,
                  "t_dictpred_mix",
                  "input -> dictionary\n---\ninput -> str_split -> offsets, chars\n---\ninput -> "
                  "identity\n");
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  auto pin = con.Query("CALL pin_table('" + glob + "', tier='gpu', name='t_dictpred_mix');");
  require_ok(pin, "pin mixed");

  auto res = con.Query("CALL gpu_execution(\"SELECT SUM(v) FROM read_parquet('" + glob +
                       "') WHERE s = 'DELIVER IN PERSON' AND m = 'AIR'\");");
  require_ok(res, "mixed substitution");
  REQUIRE(res->RowCount() == 1);
  REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(2081664LL));

  run_ok(con, "CALL unpin_table('t_dictpred_mix');", "unpin mixed");

  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - predicate pushdown declines a non-dictionary plan",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("dictpredfb");

  // str_split cannot answer a predicate from its compressed form, so the scan
  // must decode and compare as before. Same 1250-matching-row surface:
  // SUM(v) = 6245000.
  sirius::test::mgpu::generate_parquet_surface(
    tmp,
    "SELECT CASE range % 4 WHEN 0 THEN 'AIR' WHEN 1 THEN 'RAIL' WHEN 2 THEN 'SHIP' "
    "ELSE 'TRUCK' END AS s, range * 2 AS v FROM range(5000)",
    1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");

  auto plan_dir = tmp / "plans";
  write_plan_file(
    plan_dir, "t_dictpred_fb", "input -> str_split -> offsets, chars\n---\ninput -> identity\n");
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  auto pin = con.Query("CALL pin_table('" + glob + "', tier='gpu', name='t_dictpred_fb');");
  require_ok(pin, "pin fallback");

  auto res = con.Query("CALL gpu_execution(\"SELECT SUM(v) FROM read_parquet('" + glob +
                       "') WHERE s = 'AIR'\");");
  require_ok(res, "str_split fallback");
  REQUIRE(res->RowCount() == 1);
  REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(6245000LL));

  run_ok(con, "CALL unpin_table('t_dictpred_fb');", "unpin fallback");

  fs::remove_all(tmp);
}

// The TPC-H q1/q6 shape: a pure-filter column whose range is the scan's whole filter. A GPU-tier
// pin whose decode carries that filter returns only the projected columns, and the scan takes the
// batch over without copying it; every other shape -- a decode that falls back, a count(*) with no
// projected column, a filtered column that is also projected, an equality the scan still has to
// evaluate -- must come back with every column. A join filter published onto the pinned scan (the
// TPC-H q3 shape) is not part of the scan's own filter and does not keep the column. The observable
// contract is that no answer moves.
TEST_CASE("pin_table compression - decode-time pure-filter column omission preserves results",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("dropfilter");

  // k is the filter column (range % 1000); d is a DECIMAL whose values narrow to DECIMAL32 at pin
  // time, so serving it restores a carrier; v is a plain payload; s is a dictionary string column;
  // n is a dictionary string column with nulls.
  sirius::test::mgpu::generate_parquet_surface(
    tmp,
    "SELECT (range % 1000)::INTEGER AS k, ((range % 997) * 1.25)::DECIMAL(15,2) AS d, "
    "range::BIGINT AS v, CASE range % 4 WHEN 0 THEN 'DELIVER IN PERSON' WHEN 1 THEN 'COLLECT COD' "
    "WHEN 2 THEN 'NONE' ELSE 'TAKE BACK RETURN' END AS s, CASE WHEN range % 7 = 0 THEN NULL ELSE "
    "'n_' || (range % 30)::VARCHAR END AS n FROM range(20000)",
    1);
  // A selective dimension to join on v: tag = 'x' keeps the keys that are multiples of 20.
  auto const dim_dir = tmp / "dim";
  sirius::test::mgpu::generate_parquet_surface(
    dim_dir,
    "SELECT (range * 4)::BIGINT AS key, CASE WHEN range % 5 = 0 THEN 'x' ELSE 'y' END AS tag "
    "FROM range(5000)",
    1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");
  run_ok(con, "SET pin_table_compression_max_compressed_fraction = 1.5;", "set fraction");

  auto plan_dir = tmp / "plans";
  write_plan_file(
    plan_dir,
    "t_dropfilter",
    bitpack_plan(3) +
      "---\ninput -> dictionary -> keys_offsets, keys_chars, indices\n"
      "dictionary.indices -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
      // Validity travels beside the encoded column (plan/validity.cpp), so a
      // nullable column's plan names no null_mask channel.
      "---\ninput -> dictionary -> keys_offsets, keys_chars, indices\n"
      "dictionary.indices -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n");
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  auto pin = con.Query("CALL pin_table('" + glob + "', tier='gpu', name='t_dropfilter');");
  require_ok(pin, "pin dropfilter");
  auto const census = sirius::test::census_entry(con, "t_dropfilter");
  REQUIRE(census.chunks > 0);
  REQUIRE(census.compressed_chunks == census.chunks);

  auto const from = "FROM read_parquet('" + glob + "')";
  for (auto const& query : std::vector<std::string>{
         // Selective range on the pure-filter column: the decode drops k.
         "SELECT SUM(d), SUM(v) " + from + " WHERE k < 5",
         "SELECT d, v " + from + " WHERE k < 5 ORDER BY v",
         // Unselective range: whether the decode compacts 90% of the rows or gives up depends on
         // the selectivity ceilings; neither may move the answer.
         "SELECT SUM(d), SUM(v) " + from + " WHERE k < 900",
         // A projected null-masked column comes back compacted with its validity.
         "SELECT n, v " + from + " WHERE k < 5 ORDER BY v",
         // No projected column: the row count rides on the filter column, which stays.
         "SELECT count(*) " + from + " WHERE k < 5",
         // The filter column is also projected, so it is no pure-filter column.
         "SELECT SUM(k), SUM(v) " + from + " WHERE k < 5",
         // An equality the decode answers alongside the range.
         "SELECT SUM(d), SUM(v) " + from + " WHERE s = 'DELIVER IN PERSON' AND k < 5"}) {
    CAPTURE(query);
    sirius::test::mgpu::require_gpu_matches_cpu(con, query, /*force_cpu_reference=*/true);
  }

  // The join on dim publishes a membership filter for the pinned scan. Whether it reaches the
  // decode of a given batch is decided at run time, so these assert the answers and that a filter
  // was built; the decode-time attach itself is covered by the cached-serving tests.
  auto const before = sirius::test::get_dynamic_filter_stats_snapshot(con);
  auto const join   = from + " t JOIN read_parquet('" + sirius::test::mgpu::parquet_glob(dim_dir) +
                    "') dim ON t.v = dim.key WHERE t.k < 5 AND dim.tag = 'x'";
  for (auto const& query : std::vector<std::string>{"SELECT SUM(t.d), SUM(t.v) " + join,
                                                    "SELECT t.d, t.v " + join + " ORDER BY t.v"}) {
    CAPTURE(query);
    sirius::test::mgpu::require_gpu_matches_cpu(con, query, /*force_cpu_reference=*/true);
  }
  CHECK(sirius::test::get_dynamic_filter_stats_snapshot(con).membership_filters_built >
        before.membership_filters_built);

  run_ok(con, "CALL unpin_table('t_dropfilter');", "unpin dropfilter");

  fs::remove_all(tmp);
}

// The TPC-DS q88 shape: a nullable foreign key on a GPU-pinned compressed fact table, joined to a
// selective dimension. The filtered decode probes the key column while decoding, so a NULL key
// must never match an inner or semi join even though the value stored under it may be a member
// (NULL slots decode to 0 here, and the dimension holds key 0). Joins that keep NULL probe rows
// (anti, left, IS NOT DISTINCT FROM) must still see them.
TEST_CASE("pin_table compression - decode-time join filter on a nullable key preserves results",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("nullfk");

  // fk is NULL on every 7th row and otherwise a multiple of 4 in [0, 20000); k is a range filter
  // column; v is a payload; n is a nullable dictionary string carried through the decode.
  sirius::test::mgpu::generate_parquet_surface(
    tmp,
    "SELECT CASE WHEN range % 7 = 0 THEN NULL ELSE ((range % 5000) * 4)::BIGINT END AS fk, "
    "(range % 1000)::INTEGER AS k, range::BIGINT AS v, CASE WHEN range % 3 = 0 THEN NULL ELSE "
    "'n_' || (range % 30)::VARCHAR END AS n FROM range(20000)",
    1);
  // tag = 'x' keeps one key in five, including 0; one extra NULL key matches only under
  // IS NOT DISTINCT FROM.
  auto const dim_dir = tmp / "dim";
  sirius::test::mgpu::generate_parquet_surface(
    dim_dir,
    "SELECT (range * 4)::BIGINT AS key, CASE WHEN range % 5 = 0 THEN 'x' ELSE 'y' END AS tag "
    "FROM range(5000) UNION ALL SELECT NULL::BIGINT, 'x'",
    1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");
  run_ok(con, "SET pin_table_compression_max_compressed_fraction = 1.5;", "set fraction");
  // A fifth of the rows survive the join filter; lift the caps so the decode answers it.
  run_ok(con, "SET fused_scan_max_selectivity = 1;", "set max selectivity");
  run_ok(con, "SET fused_scan_full_route_max_selectivity = 1;", "set full-route selectivity");

  auto plan_dir = tmp / "plans";
  write_plan_file(
    plan_dir,
    "t_nullfk",
    bitpack_plan(3) +
      "---\ninput -> dictionary -> keys_offsets, keys_chars, indices\n"
      "dictionary.indices -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n");
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  auto pin = con.Query("CALL pin_table('" + glob + "', tier='gpu', name='t_nullfk');");
  require_ok(pin, "pin nullfk");
  auto const census = sirius::test::census_entry(con, "t_nullfk");
  REQUIRE(census.chunks > 0);
  REQUIRE(census.compressed_chunks == census.chunks);

  auto const fact   = "read_parquet('" + glob + "')";
  auto const dim    = "read_parquet('" + sirius::test::mgpu::parquet_glob(dim_dir) + "')";
  auto const before = sirius::test::get_dynamic_filter_stats_snapshot(con);
  sirius::test::scoped_recording_log_sink logs{"debug"};
  for (auto const& query : std::vector<std::string>{
         // Inner joins: NULL keys drop, with and without a carried nullable column and a range.
         "SELECT count(*), SUM(t.v) FROM " + fact + " t JOIN " + dim +
           " d ON t.fk = d.key WHERE d.tag = 'x'",
         "SELECT t.v, t.n FROM " + fact + " t JOIN " + dim +
           " d ON t.fk = d.key WHERE d.tag = 'x' ORDER BY t.v",
         "SELECT count(*), SUM(t.v), count(t.n) FROM " + fact + " t JOIN " + dim +
           " d ON t.fk = d.key WHERE d.tag = 'x' AND t.k < 500",
         // Semi join.
         "SELECT count(*), SUM(v) FROM " + fact + " WHERE fk IN (SELECT key FROM " + dim +
           " WHERE tag = 'x')",
         // A range on the nullable key itself.
         "SELECT count(*), SUM(v) FROM " + fact + " WHERE fk < 400",
         // Joins that keep NULL probe rows.
         "SELECT count(*), SUM(v) FROM " + fact + " t WHERE NOT EXISTS (SELECT 1 FROM " + dim +
           " d WHERE d.key = t.fk AND d.tag = 'x')",
         "SELECT count(*), count(d.key) FROM " + fact + " t LEFT JOIN (SELECT key FROM " + dim +
           " WHERE tag = 'x') d ON t.fk = d.key",
         "SELECT count(*), SUM(t.v), count(t.fk) FROM " + fact + " t JOIN " + dim +
           " d ON t.fk IS NOT DISTINCT FROM d.key WHERE d.tag = 'x'"}) {
    CAPTURE(query);
    sirius::test::mgpu::require_gpu_matches_cpu(con, query, /*force_cpu_reference=*/true);
  }
  CHECK(sirius::test::get_dynamic_filter_stats_snapshot(con).membership_filters_built >
        before.membership_filters_built);
  // The nullable key chunks must not decline the decode. With no range or equality, a decode
  // applies only when a join probe was accepted, since one that declines every probe is refused.
  auto const records = logs.records();
  CHECK(std::any_of(records.begin(), records.end(), [](auto const& r) {
    return r.message.find("decode APPLIED") != std::string::npos &&
           r.message.find("ranges=0 equalities=0 join_filters=") != std::string::npos &&
           r.message.find("join_filters=0") == std::string::npos;
  }));

  run_ok(con, "CALL unpin_table('t_nullfk');", "unpin nullfk");

  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - column-subset projection correctness",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("proj");

  // SELECT range AS a, range * 2 AS b, range * 3 AS c FROM range(5000):
  //   SUM(b) = 2 * (0+1+...+4999) = 2 * 4999*5000/2 = 24995000
  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT range AS a, range * 2 AS b, range * 3 AS c FROM range(5000)", 1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con = env.make_connection();

  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");

  auto plan_dir = tmp / "plans";
  write_plan_file(plan_dir,
                  "t_proj",
                  "input -> delta -> differences\n---\ninput -> delta -> differences\n---\ninput "
                  "-> delta -> differences\n");
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  auto pin = con.Query("CALL pin_table('" + glob + "', tier='host', name='t_proj');");
  require_ok(pin, "pin");

  // Project only column b; Sirius must decompress only that column.
  // SUM(b) = 2*(0+1+...+4999) = 2*4999*5000/2 = 24995000
  const std::string select_sql = "SELECT SUM(b) FROM read_parquet('" + glob + "')";
  auto res                     = con.Query("CALL gpu_execution(\"" + select_sql + "\");");
  require_ok(res, "select");
  REQUIRE(res->RowCount() == 1);
  REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(24995000LL));

  run_ok(con, "CALL unpin_table('t_proj');", "unpin");

  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - pinned column subset selects matching plan blocks",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("subset");

  // Four full-table columns; the plan file has one block per column (schema order).
  //   SUM(a) = 0+1+...+4999               = 12497500
  //   SUM(c) = 3*(0+1+...+4999)           = 37492500
  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT range AS a, range * 2 AS b, range * 3 AS c, range * 4 AS d FROM range(5000)", 1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con = env.make_connection();

  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");

  // Distinct op per column so a wrong block↔column mapping would compress with the
  // wrong plan; all ops are valid for INT64 so a correct mapping round-trips cleanly.
  auto plan_dir = tmp / "plans";
  write_plan_file(plan_dir,
                  "t_sub",
                  "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n---\n"
                  "input -> rle -> runs, values\n---\n"
                  "input -> delta -> differences\n---\n"
                  "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n");
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  // Pin a reordered subset [c, a] (full-table indices 2, 0) — exercises per-column
  // block selection (blocks 2 and 0, in that order).
  auto pin =
    con.Query("CALL pin_table('" + glob + "', tier='host', name='t_sub', cols=['c','a']);");
  require_ok(pin, "pin");

  const std::string select_sql = "SELECT SUM(c), SUM(a) FROM read_parquet('" + glob + "')";
  auto res                     = con.Query("CALL gpu_execution(\"" + select_sql + "\");");
  require_ok(res, "select");
  REQUIRE(res->RowCount() == 1);
  REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(37492500LL));
  REQUIRE(res->Collection().GetValue(1, 0) == duckdb::Value::BIGINT(12497500LL));

  run_ok(con, "CALL unpin_table('t_sub');", "unpin");

  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - decimal columns round-trip with scale restored",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("decimal");

  // A DECIMAL(15,2) column is physically INT64 (unscaled) + scale; the integer
  // codecs compress that storage losslessly and the scale is restored on decode.
  //   SUM(k) = 0+1+...+4999                       = 12497500
  //   d      = (range % 100) * 0.25 (2 d.p.)      -> SUM(d) = 50*4950*0.25 = 61875.00
  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT range AS k, ((range % 100) * 0.25)::DECIMAL(15,2) AS d FROM range(5000)", 1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con = env.make_connection();

  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");

  // Integer codegen ops — valid for INT64 and, via storage reinterpret, for DECIMAL64.
  auto plan_dir = tmp / "plans";
  write_plan_file(plan_dir,
                  "t_dec",
                  "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n---\n"
                  "input -> delta -> differences\n");
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  auto pin = con.Query("CALL pin_table('" + glob + "', tier='host', name='t_dec');");
  require_ok(pin, "pin");

  const std::string select_sql = "SELECT SUM(k), SUM(d) FROM read_parquet('" + glob + "')";
  auto res                     = con.Query("CALL gpu_execution(\"" + select_sql + "\");");
  require_ok(res, "select");
  REQUIRE(res->RowCount() == 1);
  REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(12497500LL));
  // The decimal sum must come back with the correct scale (61875.00, not 6187500).
  REQUIRE(res->Collection().GetValue(1, 0).ToString() == "61875.00");

  run_ok(con, "CALL unpin_table('t_dec');", "unpin");

  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - fallback when no plan file for table",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("noplan");

  // No matching plan: automatic compression still observes the default 1 MiB size gate.
  // SUM(k) = 0+1+...+999 = 999*1000/2 = 499500
  auto plan_dir = tmp / "plans";
  fs::create_directories(plan_dir);
  SECTION("no matching plan") {}
  SECTION("missing directory") { fs::remove(plan_dir); }
  SECTION("plan directory is a regular file")
  {
    fs::remove(plan_dir);
    std::ofstream{plan_dir} << "not a directory";
  }
  SECTION("empty matching file") { write_plan_file(plan_dir, "t_noplan", ""); }
  SECTION("matching file status fails")
  {
    fs::create_symlink("t_noplan.txt", plan_dir / "t_noplan.txt");
  }
  SECTION("unrelated file status fails")
  {
    fs::create_symlink("other.txt", plan_dir / "other.txt");
  }

  sirius::test::mgpu::generate_parquet_surface(tmp, "SELECT range AS k FROM range(1000)", 1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con = env.make_connection();

  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  auto pin = con.Query("CALL pin_table('" + glob + "', tier='host', name='t_noplan');");
  require_ok(pin, "pin");
  REQUIRE(sirius::test::census_entry(con, "t_noplan").compressed_chunks == 0);

  // Must still scan correctly via fallback raw host rep
  const std::string select_sql = "SELECT SUM(k) FROM read_parquet('" + glob + "')";
  auto res                     = con.Query("CALL gpu_execution(\"" + select_sql + "\");");
  require_ok(res, "select");
  REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(499500LL));

  run_ok(con, "CALL unpin_table('t_noplan');", "unpin");

  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - skips unusable plans and tries another matching file",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) return;
  auto [tmp, yaml_path] = make_comp_env("retryplan");
  auto plan_dir         = tmp / "plans";
  fs::create_directories(plan_dir);
  std::ofstream{plan_dir / "t_retry.first"};
  std::ofstream{plan_dir / "t_retry.second"};
  // Inspect this filesystem's enumeration order rather than assuming filenames are sorted.
  // Changing file contents/permissions below leaves the directory entries in place.
  std::vector<fs::path> candidates;
  for (auto const& entry : fs::directory_iterator(plan_dir))
    candidates.push_back(entry.path());
  REQUIRE(candidates.size() == 2);
  std::ofstream{candidates[1]} << bitpack_plan(1);
  std::string expected_warning;
  SECTION("empty first candidate") { expected_warning = "is empty"; }
  SECTION("unreadable first candidate")
  {
    if (::geteuid() == 0) SKIP("Permission-denied fixture requires a non-root process");
    fs::permissions(candidates[0], fs::perms::none);
    REQUIRE_FALSE(std::ifstream{candidates[0]}.is_open());
    expected_warning = "cannot open plan file";
  }

  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT (range % 1024)::BIGINT AS k FROM range(20000)", 1);
  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);
  run_ok(con, "SET pin_table_compression=true", "enable compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes=0", "disable size threshold");
  run_ok(con, "SET pin_table_input_compression_plan_dir='" + plan_dir.string() + "'", "plan dir");
  {
    sirius::test::scoped_recording_log_sink logs{"warn"};
    run_ok(con, "CALL pin_table('" + glob + "', tier='host', name='t_retry')", "pin");
    bool warned = false;
    for (auto const& record : logs.records()) {
      if (record.message.find(candidates[0].string()) != std::string::npos &&
          record.message.find(expected_warning) != std::string::npos)
        warned = true;
    }
    REQUIRE(warned);
  }
  REQUIRE(sirius::test::census_entry(con, "t_retry").compressed_chunks > 0);
  auto result = run_ok(con,
                       "CALL gpu_execution(\"SELECT COUNT(*) FROM read_parquet('" + glob + "')\")",
                       "scan compressed pin");
  REQUIRE(result->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(20000));
  run_ok(con, "CALL unpin_table('t_retry')", "unpin");
  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - fallback when batch is below min_batch_size_bytes threshold",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("threshold");

  // Plan file exists but threshold is far above the tiny chunk size — forces
  // fallback to uncompressed host rep.
  // SUM(k) = 0+1+...+99 = 99*100/2 = 4950
  auto plan_dir = tmp / "plans";
  write_plan_file(plan_dir, "t_threshold", "input -> delta -> differences\n");

  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT range AS k FROM range(100)", 1);  // tiny chunk (~800 B uncompressed)

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con = env.make_connection();

  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");
  // Threshold (1 GiB) far above the tiny chunk (~800 B) — forces fallback
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 1000000000;", "set min_batch");

  auto pin = con.Query("CALL pin_table('" + glob + "', tier='host', name='t_threshold');");
  require_ok(pin, "pin");

  const std::string select_sql = "SELECT SUM(k) FROM read_parquet('" + glob + "')";
  auto res                     = con.Query("CALL gpu_execution(\"" + select_sql + "\");");
  require_ok(res, "select");
  REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(4950LL));

  run_ok(con, "CALL unpin_table('t_threshold');", "unpin");

  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - fallback when compression saves too little",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("ratio");

  // A well-compressing plan on well-compressing data, but an impossibly strict
  // max-compressed-fraction (1%) forces the compressed form to be discarded and
  // the batch pinned uncompressed. Result must still be correct.
  // SUM(k) = 0+1+...+999 = 499500
  auto plan_dir = tmp / "plans";
  write_plan_file(plan_dir, "t_ratio", "input -> delta -> differences\n");

  sirius::test::mgpu::generate_parquet_surface(tmp, "SELECT range AS k FROM range(1000)", 1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con = env.make_connection();

  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");
  // Require a 99% saving — no realistic plan meets this, so the compressed form
  // is discarded and the batch is pinned uncompressed.
  run_ok(con, "SET pin_table_compression_max_compressed_fraction = 0.01;", "set max_fraction");

  auto pin = con.Query("CALL pin_table('" + glob + "', tier='host', name='t_ratio');");
  require_ok(pin, "pin");

  const std::string select_sql = "SELECT SUM(k) FROM read_parquet('" + glob + "')";
  auto res                     = con.Query("CALL gpu_execution(\"" + select_sql + "\");");
  require_ok(res, "select");
  REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(499500LL));

  run_ok(con, "CALL unpin_table('t_ratio');", "unpin");

  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - GPU pins small next to GPU memory stay uncompressed",
          "[compression][pin_table][automatic_pin][isolated_context]")
{
  if (no_gpu()) { return; }
  auto [tmp, yaml_path] = make_comp_env("min-table");
  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT (range % 1024)::BIGINT AS k FROM range(4000000)", 1);
  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con       = env.make_connection();
  auto glob      = sirius::test::mgpu::parquet_glob(tmp);
  auto const pin = [&](char const* name, char const* tier) {
    run_ok(
      con, "CALL pin_table('" + glob + "', tier => '" + tier + "', name => '" + name + "')", "pin");
    return sirius::test::census_entry(con, name);
  };

  run_ok(con, "SET pin_table_compression_min_table_device_fraction = 0.5", "size gate");
  CHECK(pin("t_small", "gpu").compressed_chunks == 0);

  run_ok(con, "SET pin_table_compression_min_table_device_fraction = 1e300", "huge size gate");
  CHECK(pin("t_huge_gate", "gpu").compressed_chunks == 0);

  // Host pins are not gated by GPU memory.
  auto const host = pin("t_host", "host");
  CHECK(host.compressed_chunks == host.chunks);

  // An explicit table plan is not gated.
  auto const plan_dir = tmp / "plans";
  write_plan_file(
    plan_dir, "t_planned", "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n");
  run_ok(con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "'", "plan dir");
  auto const planned = pin("t_planned", "gpu");
  CHECK(planned.compressed_chunks == planned.chunks);
  run_ok(con, "SET pin_table_input_compression_plan_dir = ''", "no plan dir");

  run_ok(con, "SET pin_table_compression_min_table_device_fraction = 0", "no size gate");
  auto const ungated = pin("t_ungated", "gpu");
  CHECK(ungated.compressed_chunks == ungated.chunks);

  require_cached_gpu_matches_cpu(con, "SELECT sum(k), count(*) FROM read_parquet('" + glob + "')");
  for (auto const* name : {"t_small", "t_huge_gate", "t_host", "t_planned", "t_ungated"}) {
    run_ok(con, std::string{"CALL unpin_table('"} + name + "')", "unpin");
  }
  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - the table size gate rejects non-finite or negative fractions",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }
  auto [tmp, yaml_path] = make_comp_env("min-table-settings");
  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con = env.make_connection();
  CHECK(con.Query("SET pin_table_compression_min_table_device_fraction = -0.5")->HasError());
  CHECK(con.Query("SET pin_table_compression_min_table_device_fraction = 'inf'")->HasError());
  run_ok(con, "SET pin_table_compression_min_table_device_fraction = 0.5", "size gate");
  fs::remove_all(tmp);
}

// ─── Per-operator sweeps ──────────────────────────────────────────────────────
//
// Each group pins the same parquet surface repeatedly, once per operator, and
// verifies aggregate correctness after decompression.  Codegen (fused JIT) ops
// require explicit output-channel declarations in the plan DSL so the fused
// region materialises transformed streams into recoverable leaf buffers.
// Terminal nvCOMP ops need no output declaration.
//
// Operators intentionally excluded from these sweeps:
//   identity       — excluded from all_compressor_names() (explorable=false)
//   nvcomp_cascaded— excluded from all_compressor_names() (explorable=false)
//   bitextract_f32/f64 — require a float column and a bitfield spec; covered
//                    by test_operator_sweep in the simpatico unit suite
//   str_split      — structural op requiring channel routing; see the
//                    dedicated str_split cascade test below

namespace {

// Every operator an integer plan block can name, with the plan DSL that exercises it. Shared by
// the native-width and narrowed-carrier sweeps so the two cannot drift apart.
struct op_case {
  const char* tag;
  const char* plan;
};

constexpr op_case kOps[] = {
  {"delta", "input -> delta -> differences"},
  {"rle", "input -> rle -> runs, values"},
  {"bitpack", "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed"},
  {"for", "input -> for -> deltas, references"},
  {"zigzag", "input -> zigzag -> zigzag"},
  {"lz4", "input -> lz4"},
  {"snappy", "input -> snappy"},
  {"deflate", "input -> deflate"},
  {"ans", "input -> ans"},
  {"bitcomp", "input -> bitcomp"},
};

}  // namespace

TEST_CASE("pin_table compression - single-op sweep over all INT64 operators",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("sweep_i64");

  // SUM(k) = 0+1+...+4999 = 12497500
  sirius::test::mgpu::generate_parquet_surface(tmp, "SELECT range AS k FROM range(5000)", 1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");

  auto plan_dir = tmp / "plans";
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  const std::string select_sql = "SELECT SUM(k) FROM read_parquet('" + glob + "')";

  for (auto const& tc : kOps) {
    CAPTURE(tc.tag);
    std::string tname = std::string("t_sw_") + tc.tag;
    write_plan_file(plan_dir, tname, tc.plan);

    auto pin = con.Query("CALL pin_table('" + glob + "', tier='host', name='" + tname + "');");
    require_ok(pin, std::string("pin:") + tc.tag);

    auto res = con.Query("CALL gpu_execution(\"" + select_sql + "\");");
    require_ok(res, std::string("select:") + tc.tag);
    REQUIRE(res->RowCount() == 1);
    REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(12497500LL));

    run_ok(con, "CALL unpin_table('" + tname + "');", std::string("unpin:") + tc.tag);
  }

  fs::remove_all(tmp);
}

// The narrowed-carrier counterpart of the INT64 sweep: the same operators against a column the pin
// narrowed, once per carrier width narrowing can select. Where the INT64 sweep asserts only query
// correctness, this one censuses the entry per operator — a pin that silently failed to compress
// still answers SUM(k) correctly, so correctness alone would not notice an operator losing support
// for a carrier width. CAPTURE(tag) names the failing operator and SECTION names the width.
TEST_CASE("pin_table compression - single-op sweep over narrowed carriers",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  // Range expression, the carrier the chooser selects for it from a BIGINT column, and SUM(k) over
  // the 5000 generated rows.
  struct carrier_case {
    const char* label;
    const char* select;
    cudf::type_id carrier;
    std::int64_t sum;
  };
  // Each fixture cycles four values, ten rows each, so the column carries runs every operator in
  // kOps can act on: an all-distinct column expands under rle and would fail the census for a
  // reason unrelated to the carrier. Two of the four values are excursions towards the carrier's
  // limits, which is what makes the sweep sensitive rather than merely green:
  //
  //   * The excursions push zigzag's output past the carrier's signed maximum (int8 reaches 146
  //     against 127, int16 reaches 33097 against 32767), so the stored element goes negative and
  //     the decoder has to narrow it to the element's exact width before the inverse shift. A
  //     decoder that widens a signed element straight to 32 bits sign-extends garbage and returns
  //     wrong values with no error, which correctness assertions alone would catch only here.
  //   * Their span needs the full element width (146 spans 8 bits, 32998 spans 16), so bitpack
  //     takes its flush-width path where elements sit on word boundaries instead of the general
  //     scatter. The int32 case cannot reach that path without a span over 2^31, which would put
  //     the steps below out of range, so it exercises the general path.
  //   * The step between adjacent values stays inside the carrier (81, 16597, 5000097), so delta
  //     re-emits differences the element type can hold.
  auto const cases = std::vector<carrier_case>{
    {"int8",
     "SELECT CASE (range // 10) % 4 WHEN 1 THEN 64 + (range // 10) % 10 "
     "WHEN 3 THEN -64 - (range // 10) % 10 ELSE (range // 10) % 10 END AS k FROM range(5000)",
     cudf::type_id::INT8,
     10000},
    {"int16",
     "SELECT CASE (range // 10) % 4 WHEN 1 THEN 16400 + (range // 10) % 50 "
     "WHEN 3 THEN -16500 - (range // 10) % 50 ELSE (range // 10) % 50 END AS k FROM range(5000)",
     cudf::type_id::INT16,
     -65000},
    {"int32",
     "SELECT CASE (range // 10) % 4 WHEN 1 THEN 5000000 + (range // 10) % 50 "
     "WHEN 3 THEN -5000000 - (range // 10) % 50 ELSE (range // 10) % 50 END AS k FROM range(5000)",
     cudf::type_id::INT32,
     60000},
  };

  for (auto const& cc : cases) {
    DYNAMIC_SECTION(cc.label)
    {
      auto [tmp, yaml_path] = make_comp_env(std::string("sweep_narrow_") + cc.label);
      sirius::test::mgpu::generate_parquet_surface(tmp, cc.select, 1);

      sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
      auto con  = env.make_connection();
      auto glob = sirius::test::mgpu::parquet_glob(tmp);

      run_ok(con, "SET pin_table_compression = true;", "set compression");
      run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");
      // delta, zigzag and for re-emit one element per input element, so they are size-neutral or
      // slightly expanding by construction and the default fraction gate would store their chunks
      // uncompressed. Accept any compressed size: this sweep measures encodability, not ratio.
      run_ok(con, "SET pin_table_compression_max_compressed_fraction = 1.5;", "set fraction");
      run_ok(con, "SET enable_compressed_materialization = true;", "set narrowing");

      auto plan_dir = tmp / "plans";
      run_ok(con,
             "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';",
             "set plan_dir");

      const std::string select_sql = "SELECT SUM(k) FROM read_parquet('" + glob + "')";

      for (auto const& tc : kOps) {
        CAPTURE(cc.label, tc.tag);
        std::string tname = std::string("t_nw_") + cc.label + "_" + tc.tag;
        write_plan_file(plan_dir, tname, tc.plan);

        auto pin = con.Query("CALL pin_table('" + glob + "', tier='host', name='" + tname + "');");
        require_ok(pin, std::string("pin:") + tc.tag);

        auto const census = sirius::test::census_entry(con, tname);
        REQUIRE(census.first_chunk_carriers ==
                std::vector<cudf::data_type>{cudf::data_type{cc.carrier}});
        REQUIRE(census.compressed_chunks == census.chunks);

        auto res = con.Query("CALL gpu_execution(\"" + select_sql + "\");");
        require_ok(res, std::string("select:") + tc.tag);
        REQUIRE(res->RowCount() == 1);
        REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(cc.sum));

        run_ok(con, "CALL unpin_table('" + tname + "');", std::string("unpin:") + tc.tag);
      }

      fs::remove_all(tmp);
    }
  }
}

// A natively 16-bit column reaches the compressor at INT16 whatever the narrowing setting is: no
// carrier is narrower than SMALLINT for these values, so the chooser proposes nothing and the
// column keeps its native carrier. This guards Simpatico's 16-bit support on its own, with carrier
// narrowing entirely uninvolved.
TEST_CASE("pin_table compression - a native SMALLINT column compresses",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("smallint");
  // Values exceed INT8, so the column stays at its native INT16 carrier. 1000 distinct values,
  // ten rows each; SUM(k) = 10 * (0+1+...+999).
  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT (range % 1000)::SMALLINT AS k FROM range(10000)", 1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");
  run_ok(con, "SET pin_table_compression_max_compressed_fraction = 1.5;", "set fraction");
  // enable_compressed_materialization stays at its default (off): this case is about the native
  // carrier, not a narrowed one.

  auto plan_dir = tmp / "plans";
  write_plan_file(plan_dir, "t_smallint", bitpack_plan(1));
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  auto pin = con.Query("CALL pin_table('" + glob + "', tier='host', name='t_smallint');");
  require_ok(pin, "pin smallint");

  auto const census = sirius::test::census_entry(con, "t_smallint");
  REQUIRE(census.compressed_chunks == census.chunks);
  REQUIRE_FALSE(census.any_marker_true);
  REQUIRE(census.first_chunk_carriers ==
          std::vector<cudf::data_type>{cudf::data_type{cudf::type_id::INT16}});

  auto res =
    con.Query("CALL gpu_execution(\"SELECT COUNT(*), SUM(k) FROM read_parquet('" + glob + "')\");");
  require_ok(res, "select smallint");
  REQUIRE(res->RowCount() == 1);
  REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(10000LL));
  REQUIRE(res->Collection().GetValue(1, 0) == duckdb::Value::BIGINT(4995000LL));

  run_ok(con, "CALL unpin_table('t_smallint');", "unpin smallint");
  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - single-op sweep over float operators (ALP / ALP-RD)",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("sweep_float");

  // DOUBLE col d: integer-valued doubles — ideal for ALP (exact representation,
  //   no exceptions).  SUM(d) = 12497500.0 exactly (< 2^53).
  // FLOAT col f: same values cast to FLOAT32.  ALP-RD targets FLOAT32.
  //   12497500 < 2^24 so it is exactly representable; SUM is exact.
  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT CAST(range AS DOUBLE) AS d, CAST(range AS FLOAT) AS f FROM range(5000)", 1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");

  auto plan_dir = tmp / "plans";
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  // Column block 0 (d, DOUBLE) → alp; block 1 (f, FLOAT) → alp_rd.
  // Bare forms: all sub-channels become terminal leaves inside the rep.
  write_plan_file(plan_dir, "t_sw_float", "input -> alp\n---\ninput -> alp_rd\n");

  auto pin = con.Query("CALL pin_table('" + glob + "', tier='host', name='t_sw_float');");
  require_ok(pin, "pin float");

  const std::string select_sql = "SELECT SUM(d), SUM(f) FROM read_parquet('" + glob + "')";
  auto res                     = con.Query("CALL gpu_execution(\"" + select_sql + "\");");
  require_ok(res, "select float");
  REQUIRE(res->RowCount() == 1);
  REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::DOUBLE(12497500.0));
  REQUIRE(res->Collection().GetValue(1, 0) == duckdb::Value::FLOAT(12497500.0f));

  run_ok(con, "CALL unpin_table('t_sw_float');", "unpin float");

  fs::remove_all(tmp);
}

namespace {

constexpr op_case kStrOps[] = {
  {"dict", "input -> dictionary"},
  {"onpair",
   "input -> str_split -> offsets, chars\n"
   "str_split.chars -> onpair\n"
   "str_split.offsets -> bitpack -> chunk_min, chunk_count, chunk_bits, packed"},
  {"onpair_strings",
   "input -> str_split -> offsets, chars\n"
   "str_split.chars -> onpair_strings\n"
   "str_split.offsets -> bitpack -> chunk_min, chunk_count, chunk_bits, packed"},
};

}  // namespace

TEST_CASE("pin_table compression - single-op sweep over string operators",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("sweep_str");

  // 10-char zero-padded strings: '0000000000'..'0000004999'.
  // MAX(s) = '0000004999' (lexicographic max of zero-padded decimal).
  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT printf('%010d', range) AS s FROM range(5000)", 1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");

  auto plan_dir = tmp / "plans";
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  const std::string select_sql = "SELECT COUNT(*), MAX(s) FROM read_parquet('" + glob + "')";

  for (auto const& tc : kStrOps) {
    CAPTURE(tc.tag);
    std::string tname = std::string("t_sw_") + tc.tag;
    write_plan_file(plan_dir, tname, std::string(tc.plan) + "\n");

    auto pin = con.Query("CALL pin_table('" + glob + "', tier='host', name='" + tname + "');");
    require_ok(pin, std::string("pin:") + tc.tag);

    auto res = con.Query("CALL gpu_execution(\"" + select_sql + "\");");
    require_ok(res, std::string("select:") + tc.tag);
    REQUIRE(res->RowCount() == 1);
    REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(5000LL));
    REQUIRE(res->Collection().GetValue(1, 0).ToString() == "0000004999");

    // Equality and IN, which onpair_strings answers from its codes.
    for (auto const& [where, want] : {std::pair<char const*, std::int64_t>{"s = '0000000042'", 1},
                                      {"s IN ('0000000001', '0000004998', 'absent')", 2},
                                      {"s = 'absent'", 0}}) {
      CAPTURE(where);
      auto filtered = con.Query("CALL gpu_execution(\"SELECT COUNT(*) FROM read_parquet('" + glob +
                                "') WHERE " + where + "\");");
      require_ok(filtered, std::string("filter:") + tc.tag);
      REQUIRE(filtered->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(want));
    }

    run_ok(con, "CALL unpin_table('" + tname + "');", std::string("unpin:") + tc.tag);
  }

  fs::remove_all(tmp);
}

// ─── Fused cascade + entropy tail ────────────────────────────────────────────
//
// These tests exercise the fused-region entropy-tail code path: the JIT fused
// region (delta → rle → bitpack) emits `packed` as a raw passthrough channel,
// which the compress walk detects as having a downstream non-fused consumer
// (bitcomp / ans).  The RawFused leaf strips its `data` buffer and hands it to
// the entropy codec; on decode the entropy codec decompresses first, then the
// JIT inverse kernel reconstructs the original values using the stored offsets.
//
// `rle.runs` and `bitpack.{chunk_min,chunk_count,chunk_bits}` are terminal
// within the fused region and stored in the fused rep's internal buffers;
// they do not require explicit routing lines in the plan.

TEST_CASE("pin_table compression - fused delta->rle->bitpack with bitcomp entropy tail",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("fused_bitcomp");

  // SUM(k) = 12497500
  sirius::test::mgpu::generate_parquet_surface(tmp, "SELECT range AS k FROM range(5000)", 1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");

  auto plan_dir = tmp / "plans";
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  write_plan_file(plan_dir,
                  "t_fused_bitcomp",
                  "input -> delta -> differences\n"
                  "delta.differences -> rle -> runs, values\n"
                  "rle.values -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
                  "bitpack.packed -> bitcomp\n");

  auto pin = con.Query("CALL pin_table('" + glob + "', tier='host', name='t_fused_bitcomp');");
  require_ok(pin, "pin");

  const std::string select_sql = "SELECT SUM(k) FROM read_parquet('" + glob + "')";
  auto res                     = con.Query("CALL gpu_execution(\"" + select_sql + "\");");
  require_ok(res, "select");
  REQUIRE(res->RowCount() == 1);
  REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(12497500LL));

  run_ok(con, "CALL unpin_table('t_fused_bitcomp');", "unpin");

  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - fused delta->rle->bitpack with ANS entropy tail",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("fused_ans");

  // SUM(k) = 12497500
  sirius::test::mgpu::generate_parquet_surface(tmp, "SELECT range AS k FROM range(5000)", 1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");

  auto plan_dir = tmp / "plans";
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  write_plan_file(plan_dir,
                  "t_fused_ans",
                  "input -> delta -> differences\n"
                  "delta.differences -> rle -> runs, values\n"
                  "rle.values -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
                  "bitpack.packed -> ans\n");

  auto pin = con.Query("CALL pin_table('" + glob + "', tier='host', name='t_fused_ans');");
  require_ok(pin, "pin");

  const std::string select_sql = "SELECT SUM(k) FROM read_parquet('" + glob + "')";
  auto res                     = con.Query("CALL gpu_execution(\"" + select_sql + "\");");
  require_ok(res, "select");
  REQUIRE(res->RowCount() == 1);
  REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(12497500LL));

  run_ok(con, "CALL unpin_table('t_fused_ans');", "unpin");

  fs::remove_all(tmp);
}

// ─── str_split cascade ────────────────────────────────────────────────────────
//
// str_split decomposes a STRING column into {offsets (INT32), chars (UINT8)}.
// The offsets sub-plan uses a fused codegen cascade (delta → rle → bitpack):
// for fixed-length-10 strings, all offsets differ by exactly 10, so delta
// produces a constant-10 differences stream, RLE collapses it to one run, and
// bitpack packs the tiny values into minimal bits.  The chars sub-plan uses
// snappy (byte-oriented entropy codec).  Together they exercise the "structural
// op with heterogeneous child plans" codepath.

TEST_CASE("pin_table compression - str_split cascade (snappy chars, delta->rle->bitpack offsets)",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("strsplit");

  // Fixed-length 10-char strings: '0000000000'..'0000004999'.
  // COUNT(*) = 5000, MAX(s) = '0000004999'.
  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT printf('%010d', range) AS s FROM range(5000)", 1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");

  auto plan_dir = tmp / "plans";
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  // offsets: 0,10,20,...,50000 — constant delta=10, one RLE run, 4-bit bitpack.
  // chars:   raw ASCII bytes    — snappy on the UINT8 byte stream.
  write_plan_file(plan_dir,
                  "t_strsplit",
                  "input -> str_split -> offsets, chars\n"
                  "str_split.offsets -> delta -> differences\n"
                  "delta.differences -> rle -> runs, values\n"
                  "rle.values -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
                  "str_split.chars -> snappy\n");

  auto pin = con.Query("CALL pin_table('" + glob + "', tier='host', name='t_strsplit');");
  require_ok(pin, "pin");

  const std::string select_sql = "SELECT COUNT(*), MAX(s) FROM read_parquet('" + glob + "')";
  auto res                     = con.Query("CALL gpu_execution(\"" + select_sql + "\");");
  require_ok(res, "select");
  REQUIRE(res->RowCount() == 1);
  REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(5000LL));
  REQUIRE(res->Collection().GetValue(1, 0).ToString() == "0000004999");

  run_ok(con, "CALL unpin_table('t_strsplit');", "unpin");

  fs::remove_all(tmp);
}

// ---------------------------------------------------------------------------
// Composition with compressed materialization (carrier narrowing)
// ---------------------------------------------------------------------------

// Stacking contract: narrowing runs in the pin driver before compression, so a
// compression-enabled pin stores NARROW compressed chunks and Simpatico's
// round-trip contract makes decompression reproduce the narrow carriers
// directly. The residency gate reads the recorded storage metadata, installs a
// narrow sidecar, and the serve is cast-free — scan_columns_restored stays flat
// while the chunks are compressed representations.
TEST_CASE("pin_table compression - narrowing stacks with compression (decompress to narrow)",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("bothflags");

  // k = range % 1000 and v = (range * 3) % 2000 both fit INT16 but not INT8, so both select an
  // INT16 carrier; w spans 0..59999 as UBIGINT, which selects UINT16 and carries the unsigned
  // 16-bit carrier through the same narrow-then-compress path. k takes 1000 distinct values, ten
  // rows each.
  sirius::test::mgpu::generate_parquet_surface(tmp,
                                               "SELECT range % 1000 AS k, (range * 3) % 2000 AS v, "
                                               "((range * 7) % 60000)::UBIGINT AS w "
                                               "FROM range(10000)",
                                               1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");
  run_ok(con, "SET enable_compressed_materialization = true;", "set narrowing");

  auto plan_dir = tmp / "plans";
  write_plan_file(plan_dir, "t_both", bitpack_plan(3));
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  auto const pin_before = sirius::test::get_compressed_materialization_stats(con);
  auto pin              = con.Query("CALL pin_table('" + glob + "', tier='host', name='t_both');");
  require_ok(pin, "pin both-on");
  auto const pin_after = sirius::test::get_compressed_materialization_stats(con);
  REQUIRE(pin_after.pin_columns_narrowed > pin_before.pin_columns_narrowed);

  // Narrowed AND compressed: every chunk is a compressed representation and the recorded metadata
  // shows every column narrowed to a 16-bit carrier, signed and unsigned alike. This triple is the
  // primary guard on Simpatico's 16-bit support — a regression there throws during the pin, latches
  // compression off, and every chunk stores uncompressed, so compressed_chunks == chunks fails.
  auto const both = sirius::test::census_entry(con, "t_both");
  REQUIRE(both.compressed_chunks == both.chunks);
  REQUIRE(both.all_columns_narrowed);
  REQUIRE(both.first_chunk_carriers ==
          std::vector<cudf::data_type>{cudf::data_type{cudf::type_id::INT16},
                                       cudf::data_type{cudf::type_id::INT16},
                                       cudf::data_type{cudf::type_id::UINT16}});

  // The gate reads the recorded carriers and installs the sidecar; the serve
  // decompresses straight into the narrow carriers, so nothing narrows or
  // restores at scan time (the cast-free happy path) and results match DuckDB.
  // Grouping by k gives the carrier a transport use (group keys stay narrow
  // through the aggregate), so no restore lands at the scan — bare aggregate
  // inputs like SUM(k) would be zero-benefit-pruned back to native at plan time
  // and widen at the scan instead (a legitimate, separately tested path).
  auto const before = sirius::test::get_compressed_materialization_stats(con);
  const std::string select_sql =
    "SELECT COUNT(*), MIN(cnt), MAX(cnt) FROM (SELECT k, COUNT(*) AS cnt FROM read_parquet('" +
    glob + "') GROUP BY k)";
  auto res = con.Query("CALL gpu_execution(\"" + select_sql + "\");");
  require_ok(res, "select");
  REQUIRE(res->RowCount() == 1);
  REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(1000LL));
  REQUIRE(res->Collection().GetValue(1, 0) == duckdb::Value::BIGINT(10LL));
  REQUIRE(res->Collection().GetValue(2, 0) == duckdb::Value::BIGINT(10LL));
  auto const after = sirius::test::get_compressed_materialization_stats(con);
  REQUIRE(after.scan_sidecars_installed > before.scan_sidecars_installed);
  REQUIRE(after.scan_columns_narrowed == before.scan_columns_narrowed);
  REQUIRE(after.scan_columns_restored == before.scan_columns_restored);

  run_ok(con, "CALL unpin_table('t_both');", "unpin both");

  fs::remove_all(tmp);
}

// The compression-only contrast to the stacking case above: with narrowing off, a
// compression-enabled pin stores NATIVE carriers inside its compressed chunks, and a later
// narrowing-on query installs no sidecar over them (cached native columns are never narrowed at
// serve time). The discriminating fact is the recorded carriers, not the stored bytes: bitpack
// derives its width from the data, so a narrow and a native input compress to near-identical
// payloads.
TEST_CASE("pin_table compression - compression without narrowing stores native carriers",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("componly");
  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT range % 1000 AS k, (range * 3) % 2000 AS v FROM range(10000)", 1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");
  run_ok(con, "SET enable_compressed_materialization = false;", "narrowing off");
  auto plan_dir = tmp / "plans";
  write_plan_file(plan_dir, "t_only", bitpack_plan(2));
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  auto pin_only = con.Query("CALL pin_table('" + glob + "', tier='host', name='t_only');");
  require_ok(pin_only, "pin compression-only");

  auto const only = sirius::test::census_entry(con, "t_only");
  REQUIRE(only.compressed_chunks == only.chunks);
  REQUIRE_FALSE(only.any_marker_true);
  REQUIRE_FALSE(only.all_columns_narrowed);
  // The columns are BIGINT in the parquet surface, so native means INT64 everywhere.
  for (auto const carrier : only.first_chunk_carriers) {
    REQUIRE(carrier == cudf::data_type{cudf::type_id::INT64});
  }

  run_ok(con, "SET enable_compressed_materialization = true;", "narrowing on");
  auto const before = sirius::test::get_compressed_materialization_stats(con);
  const std::string select_sql =
    "SELECT COUNT(*), MIN(cnt), MAX(cnt) FROM (SELECT k, COUNT(*) AS cnt FROM read_parquet('" +
    glob + "') GROUP BY k)";
  auto res = con.Query("CALL gpu_execution(\"" + select_sql + "\");");
  require_ok(res, "select compression-only");
  REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(1000LL));
  auto const after = sirius::test::get_compressed_materialization_stats(con);
  REQUIRE(after.scan_sidecars_installed == before.scan_sidecars_installed);
  REQUIRE(after.scan_columns_narrowed == before.scan_columns_narrowed);

  run_ok(con, "CALL unpin_table('t_only');", "unpin only");

  fs::remove_all(tmp);
}

// GPU-tier stacking: the compressed payload stays in device memory, the recorded
// metadata still drives the gate, and the tier narrowing policy now applies
// (sidecar_from_gpu_tier_pin). A group-key column has a transport use and serves
// cast-free from the compressed chunk; a filter-and-order-only column retracts
// at plan time and widens during scan normalization.
TEST_CASE("pin_table compression - narrowing stacks on the GPU tier and tier policy retracts",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("bothflags-gpu");
  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT range % 1000 AS k, (range * 3) % 2000 AS v FROM range(10000)", 1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");
  run_ok(con, "SET enable_compressed_materialization = true;", "set narrowing");
  auto plan_dir = tmp / "plans";
  write_plan_file(plan_dir, "t_gpu", bitpack_plan(2));
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  auto const pin_before = sirius::test::get_compressed_materialization_stats(con);
  auto pin              = con.Query("CALL pin_table('" + glob + "', tier='gpu', name='t_gpu');");
  require_ok(pin, "pin gpu both-on");
  auto const pin_after = sirius::test::get_compressed_materialization_stats(con);
  REQUIRE(pin_after.pin_columns_narrowed > pin_before.pin_columns_narrowed);

  auto const census = sirius::test::census_entry(con, "t_gpu");
  REQUIRE(census.compressed_chunks == census.chunks);
  REQUIRE(census.all_columns_narrowed);
  for (auto const carrier : census.first_chunk_carriers) {
    REQUIRE(carrier == cudf::data_type{cudf::type_id::INT16});
  }

  // Group keys are a transport use, so k stays narrow through the aggregate on
  // GPU tier too, and the compressed chunk decompresses straight to the narrow
  // carrier — cast-free.
  {
    auto const before = sirius::test::get_compressed_materialization_stats(con);
    auto res          = con.Query(
      "CALL gpu_execution(\"SELECT COUNT(*), MIN(cnt), MAX(cnt) FROM (SELECT k, COUNT(*) AS cnt "
               "FROM read_parquet('" +
      glob + "') GROUP BY k)\");");
    require_ok(res, "narrow-kept select");
    REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(1000LL));
    REQUIRE(res->Collection().GetValue(1, 0) == duckdb::Value::BIGINT(10LL));
    REQUIRE(res->Collection().GetValue(2, 0) == duckdb::Value::BIGINT(10LL));
    auto const after = sirius::test::get_compressed_materialization_stats(con);
    REQUIRE(after.scan_sidecars_installed > before.scan_sidecars_installed);
    REQUIRE(after.scan_narrow_targets_retracted == before.scan_narrow_targets_retracted);
    REQUIRE(after.scan_columns_narrowed == before.scan_columns_narrowed);
    REQUIRE(after.scan_columns_restored == before.scan_columns_restored);
  }

  // A filter-and-order-only k has no transport use, so the GPU-tier policy
  // retracts the target at plan time. The filter compacts the decode, which then
  // writes k directly in its native restore type, so scan normalization has no
  // widening cast left to count. (The pin-on/query-off leg below has no filter
  // and does count its restore.)
  {
    auto const before = sirius::test::get_compressed_materialization_stats(con);
    auto res          = con.Query("CALL gpu_execution(\"SELECT k FROM read_parquet('" + glob +
                         "') WHERE k < 5 ORDER BY k\");");
    require_ok(res, "retracted select");
    REQUIRE(res->RowCount() == 50);
    REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(0LL));
    REQUIRE(res->Collection().GetValue(0, 49) == duckdb::Value::BIGINT(4LL));
    auto const after = sirius::test::get_compressed_materialization_stats(con);
    REQUIRE(after.scan_sidecars_installed > before.scan_sidecars_installed);
    REQUIRE(after.scan_narrow_targets_retracted > before.scan_narrow_targets_retracted);
    REQUIRE(after.scan_columns_restored == before.scan_columns_restored);
  }

  // Pin-on / query-off over compressed chunks: the entry keeps its narrow carriers, the query
  // installs no sidecar at all, and the chunk that decompresses narrow is restored to native by
  // scan normalization. Same restore path the retraction leg takes, reached without any sidecar.
  {
    run_ok(con, "SET enable_compressed_materialization = false;", "narrowing off");
    auto const before = sirius::test::get_compressed_materialization_stats(con);
    auto res          = con.Query(
      "CALL gpu_execution(\"SELECT COUNT(*), MIN(cnt), MAX(cnt) FROM (SELECT k, COUNT(*) AS cnt "
               "FROM read_parquet('" +
      glob + "') GROUP BY k)\");");
    require_ok(res, "pin-on/query-off select");
    REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(1000LL));
    REQUIRE(res->Collection().GetValue(1, 0) == duckdb::Value::BIGINT(10LL));
    REQUIRE(res->Collection().GetValue(2, 0) == duckdb::Value::BIGINT(10LL));
    auto const after = sirius::test::get_compressed_materialization_stats(con);
    REQUIRE(after.scan_sidecars_installed == before.scan_sidecars_installed);
    REQUIRE(after.scan_columns_narrowed == before.scan_columns_narrowed);
    REQUIRE(after.scan_columns_restored > before.scan_columns_restored);
    run_ok(con, "SET enable_compressed_materialization = true;", "narrowing back on");
  }

  run_ok(con, "CALL unpin_table('t_gpu');", "unpin");
  fs::remove_all(tmp);
}

namespace {

// Write @p select_sql to @p file as parquet with @p row_group_size rows per row
// group (Sirius disabled so generation never touches the GPU under test).
void generate_parquet_row_groups(const fs::path& file,
                                 const std::string& select_sql,
                                 std::size_t row_group_size)
{
  fs::create_directories(file.parent_path());
  setenv("SIRIUS_DISABLE", "1", 1);
  {
    duckdb::DuckDB gen_db(nullptr);
    duckdb::Connection gen(gen_db);
    auto r =
      gen.Query("COPY (" + select_sql + ") TO '" + file.string() +
                "' (FORMAT PARQUET, ROW_GROUP_SIZE " + std::to_string(row_group_size) + ");");
    REQUIRE(r);
    REQUIRE_FALSE(r->HasError());
  }
  unsetenv("SIRIUS_DISABLE");
}

}  // namespace

// Heterogeneous chunk widths under compression: each chunk's blob records its
// own carriers, the plan target is the widest across chunks, and a chunk stored
// narrower widens right after decode (scan_columns_restored counts it).
TEST_CASE("pin_table compression - heterogeneous narrow widths widen post-decode",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  // 8 KiB scan batches (under one 2048-row BIGINT row group's 16 KiB) make each
  // row group its own pin chunk.
  auto [tmp, yaml_path] = make_comp_env("hetero", /*scan_batch_bytes=*/8u << 10);

  // Chunk 0 (rows < 2048) fits INT8; the remaining chunks need INT32 (values
  // over 32767 rule out INT16). The plan target is the widest carrier, INT32,
  // so chunk 0 widens after decode.
  generate_parquet_row_groups(tmp / "hetero.parquet",
                              "SELECT CASE WHEN range < 2048 THEN range % 100 "
                              "ELSE 40000 + range % 1000 END AS k FROM range(8192)",
                              2048);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con        = env.make_connection();
  auto const file = (tmp / "hetero.parquet").string();

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");
  // The INT8 chunk's 7-bit values barely compress, so let it keep the
  // compressed form anyway: this fixture is about heterogeneous widths inside
  // compressed chunks, not the fraction gate (the fail-soft test covers mixed
  // storage forms).
  run_ok(con, "SET pin_table_compression_max_compressed_fraction = 1.5;", "set fraction");
  run_ok(con, "SET enable_compressed_materialization = true;", "set narrowing");
  auto plan_dir = tmp / "plans";
  write_plan_file(
    plan_dir, "t_hetero", "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n");
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  auto pin = con.Query("CALL pin_table('" + file + "', tier='host', name='t_hetero');");
  require_ok(pin, "pin hetero");

  auto const census = sirius::test::census_entry(con, "t_hetero");
  REQUIRE(census.chunks >= 2);
  REQUIRE(census.compressed_chunks == census.chunks);
  REQUIRE(census.all_columns_narrowed);
  REQUIRE(census.first_chunk_carriers ==
          std::vector<cudf::data_type>{cudf::data_type{cudf::type_id::INT8}});

  // Grouping by k gives the carrier a transport use, so the plan target stays
  // the widest recorded carrier (INT32) instead of being zero-benefit-pruned
  // back to native. 1100 distinct values (100 small + 1000 large); the small
  // ones appear 20-21 times (2048 rows) and the large ones 6-7 times (6144).
  auto const before = sirius::test::get_compressed_materialization_stats(con);
  auto res          = con.Query(
    "CALL gpu_execution(\"SELECT COUNT(*), MIN(cnt), MAX(cnt) FROM (SELECT k, COUNT(*) AS cnt "
             "FROM read_parquet('" +
    file + "') GROUP BY k)\");");
  require_ok(res, "select hetero");
  REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(1100LL));
  REQUIRE(res->Collection().GetValue(1, 0) == duckdb::Value::BIGINT(6LL));
  REQUIRE(res->Collection().GetValue(2, 0) == duckdb::Value::BIGINT(21LL));
  auto const after = sirius::test::get_compressed_materialization_stats(con);
  REQUIRE(after.scan_sidecars_installed > before.scan_sidecars_installed);
  // Only the chunks stored narrower than the INT32 target widen post-decode:
  // more than zero restores, but strictly fewer than one per chunk (which is
  // what an all-native plan target would produce).
  auto const restored = after.scan_columns_restored - before.scan_columns_restored;
  REQUIRE(restored > 0);
  REQUIRE(restored < census.chunks);
  REQUIRE(after.scan_columns_narrowed == before.scan_columns_narrowed);

  run_ok(con, "CALL unpin_table('t_hetero');", "unpin");
  fs::remove_all(tmp);
}

// Automatic plans are selected after narrowing and remain active with an absent table override.
TEST_CASE("pin_table compression - automatic plans preserve narrowed carriers",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("noplan");
  // k fits INT16 but not INT8; 1000 distinct values, ten rows each.
  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT range % 1000 AS k FROM range(10000)", 1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");
  run_ok(con, "SET enable_compressed_materialization = true;", "set narrowing");

  // An empty plan-directory setting is the normal automatic-selection path.
  {
    sirius::test::scoped_recording_log_sink logs{"warn"};
    auto pin_without_plan_source =
      con.Query("CALL pin_table('" + glob + "', tier='host', name='t_noplan');");
    require_ok(pin_without_plan_source, "pin without plan source");

    std::size_t missing_plan_source_warnings = 0;
    for (auto const& record : logs.records()) {
      if (record.message.find("pin_table_input_compression_plan_dir is empty") !=
          std::string::npos) {
        ++missing_plan_source_warnings;
      }
    }
    REQUIRE(missing_plan_source_warnings == 0);
  }
  REQUIRE(sirius::test::census_entry(con, "t_noplan").compressed_chunks > 0);
  run_ok(con, "CALL unpin_table('t_noplan');", "unpin without plan source");

  // A plan directory holding a plan for some OTHER table: the resolver finds no plan for this
  // one, so the automatic policy still applies.
  auto plan_dir = tmp / "plans";
  write_plan_file(plan_dir, "some_other_table", bitpack_plan(2));
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  auto pin = con.Query("CALL pin_table('" + glob + "', tier='host', name='t_noplan');");
  require_ok(pin, "pin no-plan");

  auto const census = sirius::test::census_entry(con, "t_noplan");
  REQUIRE(census.compressed_chunks == census.chunks);
  REQUIRE(census.all_columns_narrowed);
  REQUIRE(census.first_chunk_carriers ==
          std::vector<cudf::data_type>{cudf::data_type{cudf::type_id::INT16}});

  // The INT16 carrier serves correctly end to end.
  auto res = con.Query(
    "CALL gpu_execution(\"SELECT COUNT(*), MIN(cnt), MAX(cnt) FROM (SELECT k, COUNT(*) AS cnt "
    "FROM read_parquet('" +
    glob + "') GROUP BY k)\");");
  require_ok(res, "select no-plan");
  REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(1000LL));
  REQUIRE(res->Collection().GetValue(1, 0) == duckdb::Value::BIGINT(10LL));

  run_ok(con, "CALL unpin_table('t_noplan');", "unpin");
  fs::remove_all(tmp);
}

// A width-explicit packed op (bitextract with a 64-bit field spec) cannot encode
// a column narrowed to a different width: that batch's compression fails,
// pin_table warns and latches compression off, and the pin falls back to
// UNCOMPRESSED NARROW chunks — markers intact, results correct.
TEST_CASE("pin_table compression - width-explicit op on a narrowed column fails soft",
          "[compression][pin_table][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("widthop");
  // k fits INT16; 1000 distinct values, five rows each.
  sirius::test::mgpu::generate_parquet_surface(tmp, "SELECT range % 1000 AS k FROM range(5000)", 1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");
  run_ok(con, "SET enable_compressed_materialization = true;", "set narrowing");
  auto plan_dir = tmp / "plans";
  // Valid against the native INT64 column (32 + 32 field bits), unencodable
  // against the INT16 carrier the narrowing stores.
  write_plan_file(plan_dir, "t_widthop", "input -> bitextract_32hi_32lo -> hi, lo\n");
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  auto const pin_before = sirius::test::get_compressed_materialization_stats(con);
  auto pin = con.Query("CALL pin_table('" + glob + "', tier='host', name='t_widthop');");
  require_ok(pin, "pin widthop");
  auto const pin_after = sirius::test::get_compressed_materialization_stats(con);
  REQUIRE(pin_after.pin_columns_narrowed > pin_before.pin_columns_narrowed);

  // Fail-soft outcome: no compressed chunks, but the narrowing survived.
  auto const census = sirius::test::census_entry(con, "t_widthop");
  REQUIRE(census.compressed_chunks == 0);
  REQUIRE(census.all_columns_narrowed);
  REQUIRE(census.first_chunk_carriers ==
          std::vector<cudf::data_type>{cudf::data_type{cudf::type_id::INT16}});

  // Grouping by k keeps the carrier narrow (transport use, see the stacking
  // test), so the uncompressed-narrow serve is cast-free.
  auto const before = sirius::test::get_compressed_materialization_stats(con);
  auto res          = con.Query(
    "CALL gpu_execution(\"SELECT COUNT(*), MIN(cnt), MAX(cnt) FROM (SELECT k, COUNT(*) AS cnt "
             "FROM read_parquet('" +
    glob + "') GROUP BY k)\");");
  require_ok(res, "select widthop");
  REQUIRE(res->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(1000LL));
  REQUIRE(res->Collection().GetValue(1, 0) == duckdb::Value::BIGINT(5LL));
  REQUIRE(res->Collection().GetValue(2, 0) == duckdb::Value::BIGINT(5LL));
  auto const after = sirius::test::get_compressed_materialization_stats(con);
  REQUIRE(after.scan_sidecars_installed > before.scan_sidecars_installed);
  REQUIRE(after.scan_columns_restored == before.scan_columns_restored);

  run_ok(con, "CALL unpin_table('t_widthop');", "unpin");
  fs::remove_all(tmp);
}

namespace {

// The pinned entry's proven-unique markers, positional with its column names.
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

}  // namespace

// A uniqueness verdict proven at pin time must survive the compressed GPU driver and
// reach pinned_entry::proven_unique_columns. The table is set up to actually compress:
// a plan covers every column, and the fraction is loosened so an identity-ish block
// still keeps its chunk compressed.
TEST_CASE("pin_table compression - device tier driver returns uniqueness verdicts",
          "[compression][pin_table][late_mat][isolated_context]")
{
  if (no_gpu()) { return; }

  auto [tmp, yaml_path] = make_comp_env("uniqcompressed");

  // k is strictly increasing (unique table-wide); d repeats (range % 10, not unique).
  sirius::test::mgpu::generate_parquet_surface(
    tmp, "SELECT range AS k, range % 10 AS d FROM range(5000)", 1);

  sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
  auto con  = env.make_connection();
  auto glob = sirius::test::mgpu::parquet_glob(tmp);

  run_ok(con, "SET pin_table_compression = true;", "set compression");
  run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");
  // Loosen the savings gate so a chunk stays compressed regardless of how well
  // either block actually shrinks it — the point here is exercising the
  // compressed driver's verdict wiring, not compression ratio.
  run_ok(con, "SET pin_table_compression_max_compressed_fraction = 1.5;", "set fraction");

  auto plan_dir = tmp / "plans";
  write_plan_file(
    plan_dir, "t_uniqcompressed", "input -> delta -> differences\n---\ninput -> identity\n");
  run_ok(
    con, "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';", "set plan_dir");

  auto pin = con.Query("CALL pin_table('" + glob + "', tier='gpu', name='t_uniqcompressed');");
  require_ok(pin, "pin uniqcompressed");

  // The driver actually took the compressed path — otherwise this would be
  // indistinguishable from the uncompressed GPU driver, which already had
  // coverage.
  auto const census = sirius::test::census_entry(con, "t_uniqcompressed");
  REQUIRE(census.compressed_chunks > 0);

  auto const proven = proven_columns_of(con, "t_uniqcompressed");
  REQUIRE(proven.size() == 2);
  REQUIRE(proven[0]);        // k: distinct table-wide
  REQUIRE_FALSE(proven[1]);  // d: observed, but repeats

  run_ok(con, "CALL unpin_table('t_uniqcompressed');", "unpin");
  fs::remove_all(tmp);
}

TEST_CASE("pin_table compression - nullable columns round-trip through every tier",
          "[compression][pin_table][nullable][isolated_context]")
{
  if (no_gpu()) { return; }

  // m: numeric with ~1/7 nulls (a real bitmask); a: all null; s: dictionary string with nulls;
  // f: nullable DECIMAL (the stored carrier is narrowed). k has no nulls.
  auto const surface =
    "SELECT range::INTEGER AS k, CASE WHEN range % 7 = 0 THEN NULL ELSE range * 3 END::BIGINT AS "
    "m, NULL::BIGINT AS a, CASE WHEN range % 5 = 0 THEN NULL ELSE CASE range % 3 WHEN 0 THEN 'x' "
    "WHEN 1 THEN 'yy' ELSE 'zzz' END END AS s, CASE WHEN range % 11 = 0 THEN NULL ELSE (range % "
    "997) * 1.25 END::DECIMAL(15,2) AS f FROM range(20000)";
  auto const plan = std::string(
    "input -> delta -> differences\n---\ninput -> delta -> differences\n---\n"
    "input -> delta -> differences\n---\n"
    "input -> dictionary -> keys_offsets, keys_chars, indices\n"
    "dictionary.indices -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
    "---\ninput -> delta -> differences\n");

  for (std::string const tier : {"host", "gpu"}) {
    CAPTURE(tier);
    auto const name       = "nullrt_" + tier;
    auto [tmp, yaml_path] = make_comp_env(name);
    sirius::test::mgpu::generate_parquet_surface(tmp, surface, 1);

    sirius::test::mgpu::scoped_mgpu_env env(yaml_path);
    auto con  = env.make_connection();
    auto glob = sirius::test::mgpu::parquet_glob(tmp);

    run_ok(con, "SET pin_table_compression = true;", "set compression");
    run_ok(con, "SET pin_table_compression_min_batch_size_bytes = 0;", "set min_batch");
    run_ok(con, "SET pin_table_compression_max_compressed_fraction = 1.5;", "set fraction");

    auto plan_dir = tmp / "plans";
    write_plan_file(plan_dir, "t_" + name, plan);
    run_ok(con,
           "SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';",
           "set plan_dir");

    require_ok(
      con.Query("CALL pin_table('" + glob + "', tier='" + tier + "', name='t_" + name + "');"),
      "pin nullable");
    auto const census = sirius::test::census_entry(con, "t_" + name);
    REQUIRE(census.chunks > 0);
    REQUIRE(census.compressed_chunks == census.chunks);

    auto const from = "FROM read_parquet('" + glob + "')";
    for (auto const& query : std::vector<std::string>{
           // Every value and every null position, per column.
           "SELECT k, m, a, s, f " + from + " ORDER BY k",
           "SELECT count(*), count(m), count(a), count(s), count(f) " + from,
           "SELECT SUM(m), SUM(f), min(s), max(s) " + from,
           // Null-aware predicates on the nullable columns.
           "SELECT count(*) " + from + " WHERE m IS NULL",
           "SELECT count(*) " + from + " WHERE a IS NOT NULL",
           "SELECT count(*) " + from + " WHERE s = 'yy'",
           // Null and false must stay distinct through an equality answered off the dictionary.
           "SELECT count(*) " + from + " WHERE NOT (s = 'yy')",
           "SELECT count(*) " + from + " WHERE s = 'yy' OR m IS NULL",
           "SELECT count(*) " + from + " WHERE s IN ('x', 'zzz')",
           "SELECT s, count(*) " + from + " GROUP BY s ORDER BY s",
           // A selective filter on the clean column with nullable columns projected.
           "SELECT m, s, f " + from + " WHERE k < 50 ORDER BY k"}) {
      CAPTURE(query);
      sirius::test::mgpu::require_gpu_matches_cpu(con, query, /*force_cpu_reference=*/true);
    }

    run_ok(con, "CALL unpin_table('t_" + name + "');", "unpin nullable");
    fs::remove_all(tmp);
  }
}

// ─── Survivor reporting (no GPU required) ────────────────────────────────────

TEST_CASE("with_survivor_reporting sets the obligation and survives per-batch narrowing",
          "[compression][pushdown_survivors]")
{
  sirius::pushdown_request request;
  request.columns.resize(2);
  request.columns[0].range          = sirius::decode_range{0, 10};
  request.columns[1].equals_any     = {"a"};
  request.ranges_cover_whole_filter = true;

  auto const base = std::make_shared<const sirius::decompression_pushdown_scan>(request);
  REQUIRE_FALSE(base->request().report_survivors);

  auto const asked = base->with_survivor_reporting();
  REQUIRE(asked);
  REQUIRE(asked->request().report_survivors);
  // The obligation is added to a copy; other batches keep reading the original.
  REQUIRE_FALSE(base->request().report_survivors);
  // Nothing else about the request changes.
  REQUIRE(asked->request().columns.size() == 2);
  REQUIRE(asked->request().ranges_cover_whole_filter);

  // A batch that stops compacting still reports for whatever it does drop, and
  // a fresher join-filter snapshot must not silently clear the obligation.
  auto const narrowed = asked->without_row_selection();
  REQUIRE(narrowed);
  REQUIRE(narrowed->request().report_survivors);
  auto const refreshed = asked->with_membership_probes({}, /*generation=*/7);
  REQUIRE(refreshed);
  REQUIRE(refreshed->request().report_survivors);
}

TEST_CASE("a decode that dropped rows is reported apart from one that carried the whole filter",
          "[compression][pushdown_survivors]")
{
  sirius::pushdown_outcome outcome;
  REQUIRE_FALSE(outcome.any());

  // Compaction alone is worth reporting: a consumer addressing the chunk by
  // position needs it even when the residual filter still has to run.
  outcome.compacted = true;
  REQUIRE(outcome.any());
  REQUIRE_FALSE(outcome.row_filtered);
  REQUIRE_FALSE(outcome.survivor_rows);
}
