// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "paimon_signed_binding.hpp"

TEST_CASE("Signed Paimon CPU scan delegates the bound snapshot",
          "[.][paimon_signed_cpu][isolated_context]")
{
  auto const extension = canonical_input("SIRIUS_PAIMON_TEST_EXTENSION");
  auto const table =
    canonical_input("SIRIUS_METADATA_TEST_WAREHOUSE") / "reference.db" / "append_basic";
  REQUIRE(fs::canonical(table) == table);
  duckdb::DuckDB db(nullptr);
  duckdb::Connection connection(db);
  load_signed_paimon(connection, extension);
  auto const sql = "SELECT id, amount FROM paimon_scan(" +
                   duckdb::Value(table.string()).ToSQLString() + ", snapshot_from_id=2)";
  bool delegated = false;
  decltype(connection.Query(sql)) result;
  {
    cpu_binding_witness witness(
      connection,
      table,
      extension,
      delegated,
      [&](duckdb::ClientContext& context, duckdb::PhysicalTableScan const&) {
        REQUIRE(context.GetCurrentQuery() == sql);
      });
    result = connection.Query(sql);
  }
  REQUIRE(result);
  if (result->HasError()) FAIL(result->GetError());
  REQUIRE(delegated);
  REQUIRE(read_append_rows(*result) == expected_append_rows(2));
  auto live = connection.Query("SELECT 42::BIGINT");
  REQUIRE(live);
  REQUIRE_FALSE(live->HasError());
  REQUIRE(live->RowCount() == 1);
  REQUIRE(live->Collection().GetValue(0, 0).GetValue<int64_t>() == 42);
}
