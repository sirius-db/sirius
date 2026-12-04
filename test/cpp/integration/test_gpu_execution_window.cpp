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

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>
#include <unistd.h>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/sirius_test_env.hpp>
#include <utils/transparent_execution_test_utils.hpp>

#include <filesystem>
#include <memory>
#include <string>
#include <system_error>

// The one-GPU window cases are SQL tests now: test/sql/gpu/window.test. This case stays in C++
// because it needs the two-GPU environment, which the SQL test runner does not start.

TEST_CASE("SQL windows on two GPUs", "[integration][window_sql][multi_gpu]")
{
  if (!sirius::test::has_gpus(2)) { return; }
  auto* env = sirius::test::acquire_integration_env_for(2);
  REQUIRE(env != nullptr);
  REQUIRE(env->is_active());
  auto const database = std::filesystem::temp_directory_path() /
                        ("sirius_window_mgpu_" + std::to_string(::getpid()) + ".db");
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
  run_ok("ATTACH '" + database.string() + "' AS window_mgpu");
  run_ok("USE window_mgpu");
  run_ok("SET gpu_execution=false");
  run_ok(
    "CREATE TABLE w AS SELECT i::INTEGER id, (i%7)::INTEGER p, "
    "CASE WHEN i%5=0 THEN NULL ELSE (i%17)::INTEGER END v FROM range(30000) r(i)");
  run_ok("CHECKPOINT");
  run_ok("SET disabled_optimizers='window_self_join'");
  run_ok("SET hash_partition_bytes=1024");
  for (std::string const sql :
       {"SELECT id,count(*) OVER (PARTITION BY p),count(v) OVER (PARTITION BY p),"
        "min(v) OVER (PARTITION BY p),max(v) OVER (PARTITION BY p),sum(v) OVER (PARTITION BY p) "
        "FROM w",
        "SELECT id,count(v) OVER (),min(v) OVER (),max(v) OVER (),sum(v) OVER () FROM w",
        "SELECT id,rank() OVER (PARTITION BY p ORDER BY v),"
        "dense_rank() OVER (PARTITION BY p ORDER BY v) FROM w",
        "SELECT id,row_number() OVER (PARTITION BY p ORDER BY id DESC) FROM w",
        "SELECT id,rank() OVER (ORDER BY v),dense_rank() OVER (ORDER BY v) FROM w",
        "SELECT id,rank() OVER (PARTITION BY p ORDER BY v),sum(v) OVER (PARTITION BY id%5) FROM "
        "w",
        "SELECT id,sum(v) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND "
        "CURRENT ROW),max(v) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND "
        "CURRENT ROW) FROM w",
        "SELECT id,sum(v) OVER (ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) FROM "
        "w",
        "SELECT id,sum(v) OVER (PARTITION BY id%101 ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING "
        "AND 1 FOLLOWING),"
        "max(v) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING) FROM "
        "w"}) {
    INFO(sql);
    run_ok("SET gpu_execution=false");
    auto cpu = sirius::test::collect_rows(*run_ok(sql));
    run_ok("SET gpu_execution=true");
    auto const before = sirius::test::get_transparent_execution_stats(*con);
    auto gpu          = run_ok(sql);
    sirius::test::require_transparent_execution_delta(
      before, sirius::test::get_transparent_execution_stats(*con), 1, 0, 1);
    REQUIRE(sirius::test::collect_rows(*gpu) == cpu);
  }
  con->Query("USE memory");
  con->Query("DETACH window_mgpu");
}
