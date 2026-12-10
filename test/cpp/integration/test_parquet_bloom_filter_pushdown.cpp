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

// Regression tests for parquet bloom filter probes (rapidsai/cudf#24319).
// DuckDB writes bloom filters by default, and cuDF's reader probes them with
// the equality conjuncts of the pushed-down filter. A probe that hashes the
// literal as the cuDF type instead of the parquet physical type drops row
// groups that hold the value for TINYINT and SMALLINT, and throws "Mismatched
// predicate column and literal types" for DECIMAL.

#include <catch.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/scoped_temp_directory.hpp>

#include <array>
#include <string>
#include <vector>

namespace {

using sirius::test::scoped_sirius_disable;

/// 300000 rows in six row groups, written by DuckDB with default settings
/// (bloom filters included), flat and hive-partitioned.
class ParquetBloomFilterFixture : public sirius::test::GpuExecutionFixture {
 public:
  ParquetBloomFilterFixture()
  {
    auto const pq_path   = dir_.file("bloom.parquet");
    auto const hive_root = dir_.file("hive");

    {
      scoped_sirius_disable disable_guard;
      duckdb::DuckDB gen_db(nullptr);
      duckdb::Connection gen(gen_db);
      for (auto const& sql : std::vector<std::string>{
             "CREATE TABLE bf AS SELECT i::INTEGER AS id, (i % 7)::TINYINT AS t,"
             "  (i % 5)::SMALLINT AS s, (i % 11)::INTEGER AS n,"
             "  ((i % 11) - 5)::DECIMAL(5,2) AS d, ((i % 13) - 5)::DECIMAL(18,2) AS d18,"
             "  (i % 7)::UTINYINT AS ut, (i % 5)::USMALLINT AS us,"
             "  ((i % 9) * 0.5)::FLOAT AS f, ((i % 9) * 0.25)::DOUBLE AS dbl,"
             "  TIMESTAMP '2020-01-01' + to_hours(i % 7) AS ts,"
             "  (TIMESTAMP '2020-01-01' + to_hours(i % 7))::TIMESTAMP_NS AS ts_ns,"
             "  (i % 2)::INTEGER AS part"
             "  FROM range(300000) AS r(i)",
             "COPY (SELECT * EXCLUDE (part) FROM bf) TO '" + pq_path +
               "' (FORMAT PARQUET, ROW_GROUP_SIZE 50000)",
             "COPY bf TO '" + hive_root + "' (FORMAT PARQUET, PARTITION_BY (part))",
           }) {
        auto r = gen.Query(sql);
        REQUIRE(r);
        if (r->HasError()) { UNSCOPED_INFO("fixture setup error: " << r->GetError()); }
        REQUIRE_FALSE(r->HasError());
      }

      // The equality tests only exercise the reader's probes if every row group has a bloom
      // filter for the column.
      for (auto const& column : bloom_columns) {
        INFO(column);
        std::string const sql =
          "SELECT count(*) = 6 AND bool_and(bloom_filter_offset IS NOT NULL AND "
          "coalesce(bloom_filter_length, 0) > 0) FROM parquet_metadata('" +
          pq_path + "') WHERE path_in_schema = '" + column + "'";
        auto metadata = gen.Query(sql);
        REQUIRE_FALSE(metadata->HasError());
        REQUIRE(metadata->Collection().GetValue(0, 0).GetValue<bool>());
      }
    }

    scan_      = "read_parquet('" + pq_path + "')";
    hive_scan_ = "read_parquet('" + hive_root + "/part=*/*.parquet', hive_partitioning=true)";
  }

 protected:
  static constexpr std::array bloom_columns = {
    "t", "s", "d", "d18", "ut", "us", "f", "dbl", "ts", "ts_ns"};

  sirius::test::scratch_dir dir_{"bloom_filter"};
  std::string scan_;
  std::string hive_scan_;
};

class ParquetNotInBloomFilterFixture : public sirius::test::GpuExecutionFixture {
 public:
  ParquetNotInBloomFilterFixture()
  {
    auto const pq_path    = dir_.file("priorities.parquet");
    auto const plain_path = dir_.file("without_bloom.parquet");
    auto const hive_root  = dir_.file("hive");
    auto const hive_glob  = hive_root + "/part=*/*.parquet";
    using sirius::test::query;
    using sirius::test::sql_literal;

    {
      scoped_sirius_disable disable_guard;
      duckdb::DuckDB gen_db(nullptr);
      duckdb::Connection gen(gen_db);
      for (auto const& sql : std::vector<std::string>{
             "CREATE TABLE priorities AS SELECT i::INTEGER AS id,"
             " CASE i % 6 WHEN 0 THEN '1-URGENT' WHEN 1 THEN '2-HIGH'"
             " WHEN 2 THEN '3-MEDIUM' WHEN 3 THEN '4-NOT SPECIFIED'"
             " WHEN 4 THEN '5-LOW' ELSE NULL END AS priority,"
             " ((i // 6) % 2)::INTEGER AS part FROM range(6144) AS r(i)",
             "COPY (SELECT id, priority FROM priorities) TO " + sql_literal(pq_path) +
               " (FORMAT PARQUET, ROW_GROUP_SIZE 2048, WRITE_BLOOM_FILTER true)",
             "COPY (SELECT id, priority FROM priorities) TO " + sql_literal(plain_path) +
               " (FORMAT PARQUET, ROW_GROUP_SIZE 2048, WRITE_BLOOM_FILTER false)",
             "COPY priorities TO " + sql_literal(hive_root) +
               " (FORMAT PARQUET, ROW_GROUP_SIZE 2048, PARTITION_BY (part),"
               " WRITE_BLOOM_FILTER true)",
           }) {
        query(gen, sql);
      }

      // Bloom filters depend on dictionary encoding even when explicitly enabled.
      // Verify every priority row group, including both hive partitions, so a
      // writer change cannot silently remove the condition that exposed #2295.
      for (auto const& path : {pq_path, hive_glob, plain_path}) {
        INFO(path);
        auto metadata =
          query(gen,
                "SELECT bloom_filter_offset IS NOT NULL AND coalesce(bloom_filter_length, 0) > 0 "
                "FROM parquet_metadata(" +
                  sql_literal(path) + ") WHERE path_in_schema = 'priority'");
        REQUIRE(metadata->RowCount() > 1);
        for (duckdb::idx_t row = 0; row < metadata->RowCount(); ++row) {
          REQUIRE(metadata->Collection().GetValue(0, row).GetValue<bool>() == (path != plain_path));
        }
      }
    }

    scan_       = "read_parquet(" + sql_literal(pq_path) + ")";
    plain_scan_ = "read_parquet(" + sql_literal(plain_path) + ")";
    hive_scan_  = "read_parquet(" + sql_literal(hive_glob) + ", hive_partitioning=true)";
    run_ok("SET enable_duckdb_fallback = false");
  }

 protected:
  sirius::test::scratch_dir dir_{"not_in_bloom_filter"};
  std::string scan_;
  std::string plain_scan_;
  std::string hive_scan_;
};

}  // namespace

// Returned 0 rows on the GPU: the probe hashed the literal as 1 or 2 bytes.
TEST_CASE_METHOD(ParquetBloomFilterFixture,
                 "parquet equality on TINYINT and SMALLINT with bloom filters",
                 "[integration][gpu_execution][scan][parquet][pushdown]")
{
  compare_gpu_vs_cpu("SELECT COUNT(*) FROM " + scan_ + " WHERE t = 3");
  compare_gpu_vs_cpu("SELECT COUNT(*) FROM " + scan_ + " WHERE s = 3");
}

// Failed with "Mismatched predicate column and literal types", which made
// TPC-DS Q33, Q43, Q56, Q60, Q61 and Q91 fall back to the CPU.
TEST_CASE_METHOD(ParquetBloomFilterFixture,
                 "parquet equality on DECIMAL with bloom filters",
                 "[integration][gpu_execution][scan][parquet][pushdown]")
{
  compare_gpu_vs_cpu("SELECT COUNT(*) FROM " + scan_ + " WHERE d = -5");
  compare_gpu_vs_cpu("SELECT COUNT(*) FROM " + scan_ + " WHERE d = -5.00");
  compare_gpu_vs_cpu("SELECT COUNT(*) FROM " + scan_ + " WHERE d18 = 7");
}

// The other GPU-readable types Sirius kept out of the reader probes before cuDF 26.12, except
// TIMESTAMP_S, which DuckDB writes as microseconds. Floating equality reaches the reader as a
// NaN-aware OR.
TEST_CASE_METHOD(ParquetBloomFilterFixture,
                 "parquet equality on unsigned, floating and timestamp types with bloom filters",
                 "[integration][gpu_execution][scan][parquet][pushdown]")
{
  run_ok("SET enable_duckdb_fallback = false");
  for (auto const& predicate : {"ut = 3",
                                "us = 3",
                                "f = 1.5",
                                "dbl = 0.75",
                                "ts = TIMESTAMP '2020-01-01 03:00:00'",
                                "ts_ns = TIMESTAMP_NS '2020-01-01 03:00:00'"}) {
    CAPTURE(predicate);
    compare_gpu_vs_cpu("SELECT COUNT(*) FROM " + scan_ + " WHERE " + std::string{predicate});
  }
}

// Equalities pushed into the reader next to range conjuncts.
TEST_CASE_METHOD(ParquetBloomFilterFixture,
                 "parquet equality with bloom filters next to a pushed conjunct",
                 "[integration][gpu_execution][scan][parquet][pushdown]")
{
  compare_gpu_vs_cpu_ordered("SELECT id, d FROM " + scan_ +
                             " WHERE d = -5 AND id > 299000 ORDER BY id");
  compare_gpu_vs_cpu_ordered("SELECT id, t, n FROM " + scan_ +
                             " WHERE t = 3 AND n = 4 AND id < 1000 ORDER BY id");
}

// Hive-partitioned scans apply the residual filter inline in materialize_table,
// with their own check of whether the reader applied the whole predicate.
TEST_CASE_METHOD(ParquetBloomFilterFixture,
                 "parquet hive scan equality with bloom filters",
                 "[integration][gpu_execution][scan][parquet][pushdown]")
{
  compare_gpu_vs_cpu("SELECT COUNT(*) FROM " + hive_scan_ + " WHERE s = 3");
  compare_gpu_vs_cpu_ordered("SELECT id, d, part FROM " + hive_scan_ +
                             " WHERE d = -5 AND id < 1000 ORDER BY id");
}

TEST_CASE_METHOD(ParquetNotInBloomFilterFixture,
                 "parquet NOT IN preserves mixed row groups with bloom filters",
                 "[integration][gpu_execution][scan][parquet][pushdown]")
{
  // Issue #2295: NOT(OR(equalities)) inverted the reader's positive Bloom probes,
  // discarding mixed row groups. Every group here contains both excluded values,
  // allowed values, and NULLs, so rejecting the whole group loses matching rows.
  auto const not_in = "priority NOT IN ('1-URGENT', '2-HIGH')";
  compare_gpu_vs_cpu("SELECT COUNT(*) FROM " + plain_scan_ + " WHERE " + not_in);
  for (auto const& scan : {scan_, hive_scan_}) {
    CAPTURE(scan);
    compare_gpu_vs_cpu("SELECT COUNT(*) FROM " + scan + " WHERE " + not_in);
    compare_gpu_vs_cpu("SELECT COUNT(*) FROM " + scan +
                       " WHERE priority <> '1-URGENT' AND priority <> '2-HIGH'");
    compare_gpu_vs_cpu("SELECT COUNT(*) FROM " + scan +
                       " WHERE priority IN ('1-URGENT', '2-HIGH')");
    compare_gpu_vs_cpu_ordered("SELECT id, priority FROM " + scan + " WHERE " + not_in +
                               " AND id BETWEEN 6080 AND 6100 ORDER BY id");
    compare_gpu_vs_cpu_ordered("SELECT id, priority FROM " + scan + " WHERE (" + not_in +
                               " OR priority = '1-URGENT') AND id < 30 ORDER BY id");
    // NULL probes stay UNKNOWN under NOT IN. A NULL list element also makes
    // nonmatching probes UNKNOWN; the explicit IS NULL branch still returns rows.
    compare_gpu_vs_cpu("SELECT COUNT(*) FROM " + scan +
                       " WHERE priority NOT IN ('1-URGENT', NULL)");
    compare_gpu_vs_cpu_ordered("SELECT id, priority FROM " + scan +
                               " WHERE (priority NOT IN ('1-URGENT', NULL) OR priority IS NULL)"
                               " AND id < 30 ORDER BY id");
  }
}
