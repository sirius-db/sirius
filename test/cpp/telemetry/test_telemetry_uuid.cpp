/*
 * Copyright 2025, Sirius Contributors.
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

#include "telemetry/uuid.hpp"

#include <catch.hpp>
#include <duckdb.hpp>  // IWYU pragma: keep
#include <utils/parquet_fixture_utils.hpp>

#include <cstdint>
#include <string>

using sirius::telemetry::parse_uuid;

namespace {

// DuckDB's UUID storage flips this bit of the upper half (see uuid.cpp).
constexpr std::uint64_t DUCKDB_UUID_FLIPPED_BIT = std::uint64_t{1} << 63;

// Runs a one-value query; e.g. "SELECT 1" -> Value(1).
duckdb::Value query_value(duckdb::Connection& con, std::string const& sql)
{
  auto result = con.Query(sql);
  REQUIRE_FALSE(result->HasError());
  auto chunk = result->Fetch();
  REQUIRE(chunk);
  return chunk->GetValue(0, 0);
}

}  // namespace

// The gateway path: Quent mints an id, it travels as SQL text through DuckDB, the worker parses it.
TEST_CASE("parse_uuid recovers a Quent UUID sent through DuckDB", "[telemetry][uuid]")
{
  // Plain DuckDB: this checks DuckDB's UUID handling, not Sirius execution.
  sirius::test::scoped_sirius_disable disable;
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);

  auto const minted = quent::now_v7();
  auto const text   = quent::to_string(minted);

  SECTION("DuckDB's own UUID text parses back to the minted bits")
  {
    auto const through_duckdb =
      query_value(con, "SELECT '" + text + "'::UUID::VARCHAR").GetValue<std::string>();

    auto const parsed = parse_uuid(through_duckdb);
    REQUIRE(parsed.has_value());
    CHECK(parsed->high_bits == minted.high_bits);
    CHECK(parsed->low_bits == minted.low_bits);
  }

  SECTION("DuckDB stores the upper half with its top bit flipped")
  {
    auto const stored =
      query_value(con, "SELECT '" + text + "'::UUID").GetValueUnsafe<duckdb::hugeint_t>();

    CHECK((static_cast<std::uint64_t>(stored.upper) ^ DUCKDB_UUID_FLIPPED_BIT) ==
          minted.high_bits);
    CHECK(stored.lower == minted.low_bits);
  }
}

// The reverse: a UUID DuckDB generates reads back as the same text through Quent.
TEST_CASE("parse_uuid agrees with DuckDB-generated UUIDs", "[telemetry][uuid]")
{
  sirius::test::scoped_sirius_disable disable;
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);

  auto const text = query_value(con, "SELECT gen_random_uuid()::VARCHAR").GetValue<std::string>();

  auto const parsed = parse_uuid(text);
  REQUIRE(parsed.has_value());
  CHECK(quent::to_string(*parsed) == text);
}

TEST_CASE("parse_uuid rejects text that is not a UUID", "[telemetry][uuid]")
{
  CHECK_FALSE(parse_uuid("").has_value());
  CHECK_FALSE(parse_uuid("not-a-uuid").has_value());
  CHECK_FALSE(parse_uuid("01a25f68-abd9-7075-b3fe").has_value());
}
