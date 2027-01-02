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
  auto const prefix =
    "SELECT id, amount FROM paimon_scan(" + duckdb::Value(table.string()).ToSQLString();
  auto check_snapshot = [&](std::string const& sql, int64_t snapshot) {
    bool delegated = false;
    decltype(connection.Query(sql)) result;
    {
      cpu_binding_witness witness(
        connection,
        table,
        extension,
        snapshot,
        delegated,
        [&](duckdb::ClientContext& context, duckdb::PhysicalTableScan const&) {
          REQUIRE(context.GetCurrentQuery() == sql);
        });
      result = connection.Query(sql);
    }
    REQUIRE(result);
    if (result->HasError()) FAIL(result->GetError());
    REQUIRE(delegated);
    REQUIRE(read_append_rows(*result) == expected_append_rows(snapshot));
  };

  check_snapshot(prefix + ", snapshot_from_id=1)", 1);
  auto missing = connection.Query(prefix + ", snapshot_from_id=999)");
  REQUIRE(missing);
  REQUIRE(missing->HasError());
  REQUIRE(missing->GetErrorType() == duckdb::ExceptionType::BINDER);
  auto const& error = missing->GetError();
  REQUIRE(error.substr(0, error.find('\n')) ==
          "Binder Error: Not exist: Paimon requested snapshot does not exist: 999");
  // Resolve latest on the same connection after the binder error.
  check_snapshot(prefix + ")", 2);
}
