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

// Unit tests for cache_entry_info::can_serve_with_columns — the pinned-cache match
// used by sirius_scan_manager::try_match_cached_entry. A pinned entry can serve
// an incoming scan iff it has the same identity (parquet file set OR duckdb
// catalog.schema.table) AND reads a superset of the requested columns; the result
// is the gather projection (positions into the pinned entry's column layout) that
// reproduces the scan's requested column order.
//
// Pure metadata logic — no GPU, no IO — so it directly covers the subset-hit /
// superset-miss / cross-format behaviour without the scan execution path. The
// pinned side is a cache_entry_info; the scan side is an ingestible_table_info.

#include "op/scan/duckdb_native_gpu_ingestible.hpp"
#include "op/scan/iceberg_gpu_ingestible.hpp"
#include "scan_manager/sirius_scan_manager.hpp"

#include <catch.hpp>
#include <duckdb/common/column_index.hpp>
#include <duckdb/common/multi_file/multi_file_reader.hpp>
#include <utils/duckdb_table_identity.hpp>

#include <cstddef>
#include <string>
#include <vector>

using namespace sirius::op::scan;
using sirius::scan_manager::cache_entry_info;

namespace {

struct vetoing_parquet_info final : parquet_ingestible_table_info {
  bool allows_cached_rows() const override { return false; }
};

duckdb::vector<duckdb::ColumnIndex> make_ids(std::vector<duckdb::idx_t> const& storage_indices)
{
  duckdb::vector<duckdb::ColumnIndex> ids;
  for (auto idx : storage_indices) {
    ids.emplace_back(duckdb::ColumnIndex(idx));
  }
  return ids;
}

// Pinned side: the cache descriptor. can_serve_with_columns consults the identity
// (file set / catalog.schema.table) + column_ids, and for Parquet the columns' names, which
// the tests that do not vary them leave empty on both sides.
cache_entry_info parquet_cache(std::vector<std::string> files,
                               std::vector<duckdb::idx_t> storage_indices)
{
  cache_entry_info ci;
  ci.resolved_file_paths = std::move(files);
  ci.column_ids          = make_ids(storage_indices);
  return ci;
}

// Shared catalog object id for tests that do not vary the table incarnation.
constexpr duckdb::idx_t kDefaultOid = 42;

cache_entry_info duckdb_cache(std::string catalog,
                              std::string schema,
                              std::string table,
                              std::vector<duckdb::idx_t> storage_indices,
                              duckdb::idx_t oid = kDefaultOid)
{
  cache_entry_info ci;
  ci.catalog_name   = std::move(catalog);
  ci.schema_name    = std::move(schema);
  ci.table_name     = std::move(table);
  ci.table_identity = sirius::test::test_table_identity(oid);
  ci.column_ids     = make_ids(storage_indices);
  return ci;
}

// Scan side: the incoming request. ingestible_table_info is non-copyable, so it is
// filled by reference; only the fields can_serve_with_columns reads are populated.
void fill(parquet_ingestible_table_info& info,
          std::vector<std::string> files,
          std::vector<duckdb::idx_t> storage_indices)
{
  info.resolved_file_paths = std::move(files);
  info.column_ids          = make_ids(storage_indices);
}

void fill(duckdb_native_ingestible_table_info& info,
          std::string catalog,
          std::string schema,
          std::string table,
          std::vector<duckdb::idx_t> storage_indices,
          duckdb::idx_t oid = kDefaultOid)
{
  info.catalog_name   = std::move(catalog);
  info.schema_name    = std::move(schema);
  info.table_name     = std::move(table);
  info.table_identity = sirius::test::test_table_identity(oid);
  info.column_ids     = make_ids(storage_indices);
}

}  // namespace

TEST_CASE("cache_entry_info: parquet subset request hits with a gather projection",
          "[scan][can_serve]")
{
  // Pinned reads columns [0,1,2] of one file; a scan requesting a reordered subset
  // is served, and the projection gathers from the pinned layout in the scan's
  // requested order (column 2 -> pinned pos 2, column 0 -> pinned pos 0).
  auto pinned = parquet_cache({"a.parquet"}, {0, 1, 2});
  parquet_ingestible_table_info scan;
  fill(scan, {"a.parquet"}, {2, 0});

  REQUIRE(pinned.can_serve_with_columns(scan) == std::vector<std::size_t>{2, 0});
}

TEST_CASE("cache_entry_info: parquet exact match hits with identity projection (files unordered)",
          "[scan][can_serve]")
{
  // The file set is matched order-independently.
  auto pinned = parquet_cache({"a.parquet", "b.parquet"}, {0, 1});
  parquet_ingestible_table_info scan;
  fill(scan, {"b.parquet", "a.parquet"}, {0, 1});

  REQUIRE(pinned.can_serve_with_columns(scan) == std::vector<std::size_t>{0, 1});
}

TEST_CASE("cache_entry_info: parquet request misses where a position holds another column",
          "[scan][can_serve]")
{
  // The pin was made when the file held (k, payload). A file replaced since may hold other
  // columns at those positions, and a pin serves a position only under the name it was pinned.
  auto pinned  = parquet_cache({"a.parquet"}, {0, 1});
  pinned.names = {"k", "payload"};
  parquet_ingestible_table_info scan;
  fill(scan, {"a.parquet"}, {1, 0});

  SECTION("the same names hit")
  {
    scan.names = {"k", "payload"};
    REQUIRE(pinned.can_serve_with_columns(scan) == std::vector<std::size_t>{1, 0});
  }
  SECTION("columns that changed places miss")
  {
    scan.names = {"payload", "k"};
    REQUIRE(pinned.can_serve_with_columns(scan).empty());
  }
  SECTION("a requested column that was renamed misses")
  {
    scan.names = {"k", "amount"};
    REQUIRE(pinned.can_serve_with_columns(scan).empty());
  }
  SECTION("a renamed column the scan does not read does not matter")
  {
    fill(scan, {"a.parquet"}, {0});
    scan.names = {"k", "amount"};
    REQUIRE(pinned.can_serve_with_columns(scan) == std::vector<std::size_t>{0});
  }
}

TEST_CASE("cache_entry_info: parquet superset request misses (a column was not pinned)",
          "[scan][can_serve]")
{
  // Pinned reads only [0,1]; the scan also needs column 2 -> cannot be served.
  auto pinned = parquet_cache({"a.parquet"}, {0, 1});
  parquet_ingestible_table_info scan;
  fill(scan, {"a.parquet"}, {0, 1, 2});

  REQUIRE(pinned.can_serve_with_columns(scan).empty());
}

TEST_CASE("cache_entry_info: parquet different file set misses", "[scan][can_serve]")
{
  auto pinned = parquet_cache({"a.parquet"}, {0});
  parquet_ingestible_table_info other_file;
  fill(other_file, {"b.parquet"}, {0});
  REQUIRE(pinned.can_serve_with_columns(other_file).empty());

  // A different file count also misses.
  parquet_ingestible_table_info two_files;
  fill(two_files, {"a.parquet", "b.parquet"}, {0});
  REQUIRE(pinned.can_serve_with_columns(two_files).empty());
}

TEST_CASE("cache_entry_info: parquet virtual columns always bypass a matching pin",
          "[scan][can_serve][virtual_columns]")
{
  auto const filename = duckdb::MultiFileReader::COLUMN_IDENTIFIER_FILENAME;
  auto pinned         = parquet_cache({"a.parquet"}, {0, filename});
  parquet_ingestible_table_info scan;
  fill(scan, {"a.parquet"}, {0, filename});

  REQUIRE(scan.has_requested_user_virtual_columns());
  REQUIRE(pinned.can_serve_with_columns(scan).empty());
}

TEST_CASE("cache_entry_info: adapter capability veto bypasses an otherwise matching pin",
          "[scan][can_serve]")
{
  auto pinned = parquet_cache({"a.parquet"}, {0});
  vetoing_parquet_info scan;
  fill(scan, {"a.parquet"}, {0});
  REQUIRE(pinned.can_serve_with_columns(scan).empty());
}

TEST_CASE("cache_entry_info: Iceberg field mapping bypasses a raw Parquet pin",
          "[scan][can_serve][iceberg][field_mapping]")
{
  auto pinned = parquet_cache({"a.parquet"}, {0, 1});
  iceberg_ingestible_table_info scan;
  fill(static_cast<parquet_ingestible_table_info&>(scan), {"a.parquet"}, {0, 1});
  scan.field_mapping_requirements =
    std::vector<field_requirement>{{1, duckdb::LogicalType::INTEGER, {}, true}};

  REQUIRE(pinned.can_serve_with_columns(scan).empty());
}

TEST_CASE("cache_entry_info: Iceberg schema semantics bypass a raw pin without a mapper",
          "[scan][can_serve][iceberg][field_mapping]")
{
  auto pinned = parquet_cache({"a.parquet"}, {0});
  iceberg_ingestible_table_info scan;
  fill(static_cast<parquet_ingestible_table_info&>(scan), {"a.parquet"}, {0});
  scan.physical_schema = iceberg_table_schema{{{"id", 1, "INTEGER"}}};

  REQUIRE(pinned.can_serve_with_columns(scan).empty());
}

TEST_CASE("cache_entry_info: duckdb same-table subset request hits with a gather projection",
          "[scan][can_serve]")
{
  // Pinned reads storage columns [0,1,2] of tpch.main.lineitem; a same-table scan
  // requesting a reordered subset is served by qualified-name identity + a storage-id
  // superset.
  auto pinned = duckdb_cache("tpch", "main", "lineitem", {0, 1, 2});
  duckdb_native_ingestible_table_info scan;
  fill(scan, "tpch", "main", "lineitem", {2, 0});

  REQUIRE(pinned.can_serve_with_columns(scan) == std::vector<std::size_t>{2, 0});
}

TEST_CASE("cache_entry_info: duckdb different name component or superset misses",
          "[scan][can_serve]")
{
  auto pinned = duckdb_cache("tpch", "main", "lineitem", {0, 1});

  // Different table name -> miss even with matching columns.
  duckdb_native_ingestible_table_info other_table;
  fill(other_table, "tpch", "main", "orders", {0});
  REQUIRE(pinned.can_serve_with_columns(other_table).empty());

  // Different schema -> miss.
  duckdb_native_ingestible_table_info other_schema;
  fill(other_schema, "tpch", "other", "lineitem", {0});
  REQUIRE(pinned.can_serve_with_columns(other_schema).empty());

  // Different catalog -> miss.
  duckdb_native_ingestible_table_info other_catalog;
  fill(other_catalog, "other_db", "main", "lineitem", {0});
  REQUIRE(pinned.can_serve_with_columns(other_catalog).empty());

  // Same table, but a column that was not pinned -> miss.
  duckdb_native_ingestible_table_info superset;
  fill(superset, "tpch", "main", "lineitem", {0, 1, 2});
  REQUIRE(pinned.can_serve_with_columns(superset).empty());
}

TEST_CASE("cache_entry_info: duckdb identity distinguishes table incarnations", "[scan][can_serve]")
{
  // A recreated table keeps its name but receives a new catalog object id.
  auto pinned = duckdb_cache("tpch", "main", "lineitem", {0, 1}, /*oid=*/7);

  duckdb_native_ingestible_table_info same_incarnation;
  fill(same_incarnation, "tpch", "main", "lineitem", {0, 1}, /*oid=*/7);
  REQUIRE(pinned.can_serve_with_columns(same_incarnation) == std::vector<std::size_t>{0, 1});

  duckdb_native_ingestible_table_info recreated;
  fill(recreated, "tpch", "main", "lineitem", {0, 1}, /*oid=*/8);
  REQUIRE(pinned.can_serve_with_columns(recreated).empty());
}

TEST_CASE("cache_entry_info: a different ingestible format never matches", "[scan][can_serve]")
{
  // Identity is format-specific (parquet file set vs duckdb catalog.schema.table): a
  // parquet pin can never serve a duckdb-native scan, nor a duckdb pin a parquet scan.
  auto parquet_pin = parquet_cache({"a.parquet"}, {0});
  duckdb_native_ingestible_table_info duckdb_scan_info;
  fill(duckdb_scan_info, "tpch", "main", "lineitem", {0});
  REQUIRE(parquet_pin.can_serve_with_columns(duckdb_scan_info).empty());

  auto duckdb_pin = duckdb_cache("tpch", "main", "lineitem", {0});
  parquet_ingestible_table_info parquet_scan_info;
  fill(parquet_scan_info, {"a.parquet"}, {0});
  REQUIRE(duckdb_pin.can_serve_with_columns(parquet_scan_info).empty());
}

TEST_CASE("cache_entry_info: matches_duckdb_table is the shared identity matcher",
          "[scan][can_serve]")
{
  auto cache = duckdb_cache("db", "main", "lineitem", {0, 1}, /*oid=*/7);
  REQUIRE(
    cache.matches_duckdb_table("db", "main", "lineitem", sirius::test::test_table_identity(7)));
  REQUIRE_FALSE(
    cache.matches_duckdb_table("db2", "main", "lineitem", sirius::test::test_table_identity(7)));
  REQUIRE_FALSE(
    cache.matches_duckdb_table("db", "other", "lineitem", sirius::test::test_table_identity(7)));
  REQUIRE_FALSE(
    cache.matches_duckdb_table("db", "main", "orders", sirius::test::test_table_identity(7)));
  // Same qualified name, different incarnation (dropped and recreated).
  REQUIRE_FALSE(
    cache.matches_duckdb_table("db", "main", "lineitem", sirius::test::test_table_identity(8)));

  // Name-only matching identifies superseded pins but never serves them.
  REQUIRE(cache.matches_duckdb_table_name("db", "main", "lineitem"));
  REQUIRE_FALSE(cache.matches_duckdb_table_name("db", "main", "orders"));

  auto parquet = parquet_cache({"a.parquet"}, {0});
  REQUIRE_FALSE(parquet.matches_duckdb_table(
    "", "", "", sirius::test::test_table_identity(0)));  // parquet identity never matches
  REQUIRE_FALSE(parquet.matches_duckdb_table_name("", "", ""));
}

TEST_CASE("cache_entry_info: matches_parquet_files is the shared parquet identity matcher",
          "[scan][can_serve]")
{
  auto cache = parquet_cache({"a.parquet", "b.parquet"}, {0});

  // Same set hits regardless of order.
  std::vector<std::string> const in_order{"a.parquet", "b.parquet"};
  std::vector<std::string> const reordered{"b.parquet", "a.parquet"};
  REQUIRE(cache.matches_parquet_files(in_order));
  REQUIRE(cache.matches_parquet_files(reordered));

  // Size mismatch misses.
  std::vector<std::string> const fewer{"a.parquet"};
  REQUIRE_FALSE(cache.matches_parquet_files(fewer));

  // Different file misses.
  std::vector<std::string> const different{"a.parquet", "c.parquet"};
  REQUIRE_FALSE(cache.matches_parquet_files(different));

  // A duckdb-identity entry (empty resolved_file_paths) never matches.
  auto duckdb_entry = duckdb_cache("db", "main", "t", {0});
  REQUIRE_FALSE(duckdb_entry.matches_parquet_files(fewer));

  // Empty input misses.
  REQUIRE_FALSE(cache.matches_parquet_files(std::vector<std::string>{}));
}

TEST_CASE("cache_entry_info: matches_parquet_files canonicalizes the probe's spellings",
          "[scan][can_serve]")
{
  // Stored identities are canonical (cache_entry_info::from canonicalizes at
  // construction); probes arrive as bound and are canonicalized inside the
  // matcher, so a plan-time gate probe and a serve-time cache-hit probe with
  // non-canonical spellings of the same files both hit. The prefix is chosen to
  // not exist so canonicalization is purely lexical (no symlink resolution).
  std::string const base = "/sirius-canon-test-nonexistent";
  auto cache             = parquet_cache({base + "/a.parquet", base + "/sub/b.parquet"}, {0});

  std::vector<std::string> const dot_segment{base + "/./a.parquet", base + "/sub/b.parquet"};
  REQUIRE(cache.matches_parquet_files(dot_segment));

  std::vector<std::string> const parent_segment{base + "/a.parquet",
                                                base + "/other/../sub/b.parquet"};
  REQUIRE(cache.matches_parquet_files(parent_segment));

  std::vector<std::string> const file_uri{"file://" + base + "/a.parquet", base + "/sub/b.parquet"};
  REQUIRE(cache.matches_parquet_files(file_uri));

  // Canonicalization never conflates genuinely different paths.
  std::vector<std::string> const different{base + "/a.parquet", base + "/sub/../b.parquet"};
  REQUIRE_FALSE(cache.matches_parquet_files(different));
}

TEST_CASE("cache_entry_info: column_projection_for misses on sentinel columns", "[scan][can_serve]")
{
  auto cache = duckdb_cache("db", "main", "t", {0, 1, 2});

  SECTION("plain subset gathers in the requested order")
  {
    auto projection = cache.column_projection_for(make_ids({2, 0}));
    REQUIRE(projection == std::vector<std::size_t>{2, 0});
  }

  SECTION("rowid request misses")
  {
    duckdb::vector<duckdb::ColumnIndex> ids;
    ids.emplace_back(duckdb::ColumnIndex(0));
    ids.emplace_back(duckdb::ColumnIndex(duckdb::COLUMN_IDENTIFIER_ROW_ID));
    REQUIRE(cache.column_projection_for(ids).empty());
  }

  SECTION("field-identifier request misses instead of throwing")
  {
    duckdb::vector<duckdb::ColumnIndex> ids;
    ids.emplace_back(duckdb::ColumnIndex(std::string("nested_field")));
    REQUIRE(cache.column_projection_for(ids).empty());
  }

  SECTION("field-identifier request misses a Parquet pin's name match too")
  {
    auto pinned  = parquet_cache({"a.parquet"}, {0, 1});
    pinned.names = {"k", "payload"};
    duckdb::vector<duckdb::ColumnIndex> ids;
    ids.emplace_back(duckdb::ColumnIndex(std::string("nested_field")));
    REQUIRE(pinned.column_projection_for(ids, {"k", "payload"}).empty());
  }

  SECTION("missing column misses") { REQUIRE(cache.column_projection_for(make_ids({5})).empty()); }
}

TEST_CASE("cache_entry_info: ALTER rewrites storage without changing the oid", "[scan][can_serve]")
{
  sirius::test::duckdb_identity_fixture table;
  auto before          = table.current();
  auto cache           = duckdb_cache("db", "main", "t", {0});
  cache.table_identity = before;

  SECTION("same-type USING rewrites the values")
  {
    table.run("ALTER TABLE identity_t ALTER COLUMN a TYPE INTEGER USING a + 100;");
  }
  SECTION("widening changes the storage too")
  {
    table.run("ALTER TABLE identity_t ALTER COLUMN a TYPE BIGINT;");
  }
  auto after = table.current();
  REQUIRE(after.oid == before.oid);
  REQUIRE_FALSE(before.matches(after));
  REQUIRE_FALSE(cache.matches_duckdb_table("db", "main", "t", after));

  duckdb_native_ingestible_table_info scan;
  fill(scan, "db", "main", "t", {0});
  scan.table_identity = after;
  REQUIRE(cache.can_serve_with_columns(scan).empty());
  auto replacement           = cache;
  replacement.table_identity = after;
  REQUIRE_FALSE(cache.same_source_as(replacement));
}

TEST_CASE("duckdb table identity: ordinary DML preserves storage", "[scan][can_serve]")
{
  sirius::test::duckdb_identity_fixture table;
  auto before = table.current();
  table.run("INSERT INTO identity_t VALUES (1), (2);");
  REQUIRE(before.matches(table.current()));
  table.run("DELETE FROM identity_t WHERE a = 1;");
  REQUIRE(before.matches(table.current()));
}

TEST_CASE("duckdb table identity: expired storage cannot match", "[scan][can_serve]")
{
  sirius::duckdb_table_identity identity;
  {
    sirius::test::duckdb_identity_fixture table;
    identity = table.current();
    REQUIRE(identity.matches(identity));
  }
  REQUIRE_FALSE(identity.matches(identity));
  REQUIRE_FALSE(sirius::duckdb_table_identity{}.matches({}));
}

TEST_CASE("Parquet pins match their byte-range shard and merge only in materialization order",
          "[scan][can_serve]")
{
  parquet_ingestible_table_info info;
  fill(info, {"/test/part-1.parquet", "/test/part-10.parquet"}, {0});
  info.resolved_file_ranges = {{{100, 200}}, {{0, 500}}};
  auto const shard          = cache_entry_info::from(info);
  CHECK(shard.can_serve_with_columns(info) == std::vector<std::size_t>{0});
  CHECK(shard.same_source_as(cache_entry_info::from(info)));
  CHECK_FALSE(shard.matches_parquet_files(info.file_paths()));

  // Both ranks can have the same path list. Their ranges still differ.
  info.resolved_file_ranges[0] = {{0, 100}};
  CHECK(shard.can_serve_with_columns(info).empty());
  CHECK_FALSE(shard.same_source_as(cache_entry_info::from(info)));

  // A pin taken before connecting the ranks must not serve a partial scan.
  auto const other_shard = cache_entry_info::from(info);
  info.resolved_file_ranges.clear();
  auto const whole = cache_entry_info::from(info);
  CHECK(shard.can_serve_with_columns(info).empty());
  info.resolved_file_ranges = other_shard.resolved_file_ranges;
  CHECK(whole.can_serve_with_columns(info).empty());

  // Whole-file scans match regardless of order. Merging separately pinned
  // columns requires the same row order to keep their values paired.
  info.resolved_file_ranges.clear();
  std::swap(info.resolved_file_paths[0], info.resolved_file_paths[1]);
  CHECK(whole.can_serve_with_columns(info) == std::vector<std::size_t>{0});
  CHECK_FALSE(whole.same_source_as(cache_entry_info::from(info)));
}
