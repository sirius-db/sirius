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
#include <duckdb.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/transparent_execution_test_utils.hpp>

#include <cstdint>
#include <string>

using NativeDeleteFixture = sirius::test::GpuExecutionFixture;

TEST_CASE_METHOD(NativeDeleteFixture,
                 "DuckDB native scans respect deletes on unpinned tables",
                 "[integration][gpu_execution][native_mvcc_delete]")
{
  run_ok("CREATE TABLE t AS SELECT i::BIGINT AS id, (17 * i + 3)::BIGINT AS payload "
         "FROM range(300000) r(i)");
  run_ok("CHECKPOINT");

  // Probe deleted rows and their neighbors at word, vector and row group boundaries.
  std::string const boundary_ids = "id IN (0, 31, 32, 2047, 2048, 122879, 122880, 299999)";
  std::string const boundary_query =
    "SELECT id, payload FROM t WHERE id < 35 OR id BETWEEN 2046 AND 2050 "
    "OR id BETWEEN 122878 AND 122882 OR id >= 299997";

  auto const erase_rows = [&](duckdb::Connection& conn,
                              std::string const& predicate,
                              std::int64_t expected) {
    auto result = conn.Query("DELETE FROM " + attach_alias + ".t WHERE " + predicate);
    REQUIRE(result);
    if (result->HasError()) { UNSCOPED_INFO(result->GetError()); }
    REQUIRE_FALSE(result->HasError());
    REQUIRE(result->RowCount() == 1);
    REQUIRE(result->ColumnCount() == 1);
    REQUIRE(result->Collection().GetValue(0, 0) == duckdb::Value::BIGINT(expected));
  };

  auto const check_scan = [&](std::string const& query, duckdb::idx_t expected_rows) {
    auto const before = sirius::test::get_transparent_execution_stats(*con);
    auto result       = run_on_path(query, sirius::test::execution_path::gpu);
    auto const after  = sirius::test::get_transparent_execution_stats(*con);
    REQUIRE_FALSE(result->HasError());
    CHECK(after.read_view_mismatches == before.read_view_mismatches);
    CHECK(after.native_decoder_calls != before.native_decoder_calls);
    REQUIRE(result->RowCount() == expected_rows);
    require_matches_cpu(query, *result);
  };

  SECTION("a commit changes the next snapshot but leaves an active reader unchanged")
  {
    run_ok("BEGIN TRANSACTION");
    check_scan(boundary_query, 48);
    duckdb::Connection writer(*con->context->db);
    erase_rows(writer, boundary_ids, 8);
    check_scan(boundary_query, 48);
    run_ok("COMMIT");
    check_scan(boundary_query, 40);
  }

  SECTION("the first scan after reattaching observes persisted deletes")
  {
    erase_rows(*con, boundary_ids, 8);
    run_ok("CHECKPOINT");
    run_ok("USE memory");
    run_ok("DETACH " + attach_alias);
    run_ok("ATTACH '" + temp_db_path + "' AS " + attach_alias);
    run_ok("USE " + attach_alias);
    check_scan(boundary_query, 40);
  }

  SECTION("a transaction sees its own deletes and rollback restores the rows")
  {
    run_ok("BEGIN TRANSACTION");
    erase_rows(*con, boundary_ids, 8);
    check_scan(boundary_query, 40);
    run_ok("ROLLBACK");
    check_scan(boundary_query, 48);
  }

  SECTION("deleting every row leaves an empty native scan")
  {
    erase_rows(*con, "true", 300000);
    check_scan("SELECT id, payload FROM t", 0);
  }

  SECTION("a self join filters deleted rows on both sides")
  {
    erase_rows(*con, boundary_ids, 8);
    // Of ten possible pairs, the left scan loses 31 and 32. The right loses
    // 122879, which would otherwise match the live left row 7228.
    check_scan("SELECT a.id, b.id FROM t a JOIN t b ON a.payload = b.id "
               "WHERE a.id BETWEEN 29 AND 33 OR a.id BETWEEN 7226 AND 7230",
               7);
  }
}
