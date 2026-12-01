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

// A join's dynamic filter lets the probe-side Parquet scan skip row groups.
//
// The probe file is stored in key order, so its row groups cover disjoint key ranges. A filtered
// build side holds a few neighbouring keys; the scan must leave out every row group whose footer
// statistics lie outside them, and the query must still return what the CPU returns.

#include <catch.hpp>
#include <utils/dynamic_filter_test_utils.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/scoped_sirius_setting.hpp>
#include <utils/transparent_execution_test_utils.hpp>

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>

namespace {

using sirius::test::scoped_sirius_setting;

/// Row groups a query tested against a key range, and those it left out of its reads.
struct skips {
  std::uint64_t tested  = 0;
  std::uint64_t skipped = 0;

  [[nodiscard]] bool operator==(skips const&) const = default;
};

std::ostream& operator<<(std::ostream& out, skips const& value)
{
  return out << "{tested " << value.tested << ", skipped " << value.skipped << "}";
}

class KeyRangeFixture : public sirius::test::GpuExecutionFixture {
 public:
  KeyRangeFixture()
    : gpu_on(*con, "gpu_execution", true),
      filters_on(*con, "enable_dynamic_filter", true),
      zone_maps_off(*con, "enable_dynamic_zone_map_filter", false),
      shape(*con, "statistics_propagation,join_order,build_side_probe_side"),
      gate_off(*con)
  {
    // Eight row groups of 2048 rows in `k` order: row group g holds k = g * 2048 + 1 ..
    // (g + 1) * 2048 and the one `day` 2000-01-01 + g. `scattered` spans the range in each.
    write("probe.parquet", probe_rows(1, 16385));
    // The same keys in two files of four row groups each.
    write("probe_low.parquet", probe_rows(1, 8193));
    write("probe_high.parquet", probe_rows(8193, 16385));
    // The same keys beside a DECIMAL(20, 2) column, which Parquet stores as a fixed-length byte
    // array. A scan that reads such a column gives its reader no pushed-down filter.
    write("probe_wide.parquet",
          "SELECT k::INTEGER AS k, k::DECIMAL(20, 2) AS wide FROM range(1, 16385) t(k) ORDER BY k");
    // Keys 1..20000: the last 3616 are in no probe row group.
    write("build.parquet",
          "SELECT k::INTEGER AS k, ((k * 7919) % 16384)::INTEGER AS scattered, "
          "DATE '2000-01-01' + ((k - 1) // 2048)::INTEGER AS day, k::INTEGER AS marker "
          "FROM range(1, 20001) t(k)");
  }

  [[nodiscard]] static std::string probe_rows(int begin, int end)
  {
    return "SELECT k::INTEGER AS k, ((k * 7919) % 16384)::INTEGER AS scattered, "
           "DATE '2000-01-01' + ((k - 1) // 2048)::INTEGER AS day, k::BIGINT AS payload "
           "FROM range(" +
           std::to_string(begin) + ", " + std::to_string(end) + ") t(k) ORDER BY k";
  }

  void write(std::string const& file, std::string const& select)
  {
    scoped_sirius_setting cpu(*con, "gpu_execution", false);
    run_ok("COPY (" + select + ") TO " + directory.file_literal(file) +
           " (FORMAT PARQUET, ROW_GROUP_SIZE 2048);");
  }

  [[nodiscard]] std::string probe(std::string const& file = "probe.parquet") const
  {
    return "read_parquet(" + directory.file_literal(file) + ")";
  }

  /// The build side: the keys whose marker lies in [first, last].
  [[nodiscard]] std::string build(std::string const& columns, int first, int last) const
  {
    return "(SELECT " + columns + " FROM read_parquet(" + directory.file_literal("build.parquet") +
           ") WHERE marker BETWEEN " + std::to_string(first) + " AND " + std::to_string(last) + ")";
  }

  /// Runs @p sql on the GPU, requires the CPU's rows, and returns what the scans skipped.
  skips run(std::string const& sql, std::size_t rows)
  {
    INFO(sql);
    duckdb::unique_ptr<duckdb::QueryResult> cpu;
    {
      scoped_sirius_setting cpu_only(*con, "gpu_execution", false);
      cpu = con->Query(sql);
    }
    REQUIRE(cpu);
    REQUIRE_FALSE(cpu->HasError());
    REQUIRE(cpu->RowCount() == rows);

    auto const before = sirius::test::get_transparent_execution_stats(*con);
    auto result       = con->Query(sql);
    REQUIRE(result);
    if (result->HasError()) { UNSCOPED_INFO(result->GetError()); }
    REQUIRE_FALSE(result->HasError());
    auto const after = sirius::test::get_transparent_execution_stats(*con);
    sirius::test::require_transparent_execution_delta(before, after, 1, 0, 1);
    REQUIRE(result->GetTypes() == cpu->GetTypes());
    REQUIRE(sirius::test::collect_rows(*result) == sirius::test::collect_rows(*cpu));
    return {after.key_range_row_groups_tested - before.key_range_row_groups_tested,
            after.key_range_row_groups_skipped - before.key_range_row_groups_skipped};
  }

  sirius::test::scratch_dir directory{"key_range_join"};

 private:
  scoped_sirius_setting gpu_on;
  scoped_sirius_setting filters_on;
  scoped_sirius_setting zone_maps_off;
  sirius::test::disabled_optimizers_guard shape;
  sirius::test::coverage_gate_disable_guard gate_off;
};

}  // namespace

TEST_CASE_METHOD(KeyRangeFixture,
                 "a join's key range skips the probe row groups that hold no key",
                 "[integration][gpu_execution][dynamic_filter][key_range]")
{
  SECTION("keys inside one row group")
  {
    // 5000..5100 lies in row group 2 (4097..6144).
    auto const sql =
      "SELECT p.payload FROM " + probe() + " p JOIN " + build("k", 5000, 5100) + " b ON p.k = b.k";
    CHECK(run(sql, 101) == skips{8, 7});
  }
  SECTION("keys across a row group boundary")
  {
    auto const sql =
      "SELECT p.payload FROM " + probe() + " p JOIN " + build("k", 4000, 4200) + " b ON p.k = b.k";
    CHECK(run(sql, 201) == skips{8, 6});
  }
  SECTION("keys in no row group: nothing is read and nothing comes back")
  {
    auto const sql = "SELECT p.payload FROM " + probe() + " p JOIN " + build("k", 17000, 17100) +
                     " b ON p.k = b.k";
    CHECK(run(sql, 0) == skips{8, 8});
  }
  SECTION("a DATE key")
  {
    // The build's rows all fall on row group 2's day.
    auto const sql = "SELECT p.payload FROM " + probe() + " p SEMI JOIN " +
                     build("day", 5000, 5100) + " b ON p.day = b.day";
    CHECK(run(sql, 2048) == skips{8, 7});
  }
  SECTION("a static filter on the probe side still applies to the row groups read")
  {
    auto const sql = "SELECT p.payload FROM " + probe() + " p JOIN " + build("k", 5000, 5100) +
                     " b ON p.k = b.k WHERE p.payload % 2 = 0";
    CHECK(run(sql, 51) == skips{8, 7});
  }
}

TEST_CASE_METHOD(KeyRangeFixture,
                 "a key range skips whole files of a multi-file probe",
                 "[integration][gpu_execution][dynamic_filter][key_range]")
{
  auto const files = "read_parquet([" + directory.file_literal("probe_low.parquet") + ", " +
                     directory.file_literal("probe_high.parquet") + "])";
  SECTION("keys in one file")
  {
    // 9000..9100 lies in the first row group of the second file.
    auto const sql =
      "SELECT p.payload FROM " + files + " p JOIN " + build("k", 9000, 9100) + " b ON p.k = b.k";
    CHECK(run(sql, 101) == skips{8, 7});
  }
  SECTION("keys in neither file: no file is read and nothing comes back")
  {
    auto const sql =
      "SELECT p.payload FROM " + files + " p JOIN " + build("k", 17000, 17100) + " b ON p.k = b.k";
    CHECK(run(sql, 0) == skips{8, 8});
  }
}

TEST_CASE_METHOD(KeyRangeFixture,
                 "a key range skips row groups of a file read without filter pushdown",
                 "[integration][gpu_execution][dynamic_filter][key_range]")
{
  // The premise: `wide` is stored as a byte array, for which the scan turns reader pushdown off.
  {
    scoped_sirius_setting cpu(*con, "gpu_execution", false);
    auto stored = con->Query("SELECT type FROM parquet_metadata(" +
                             directory.file_literal("probe_wide.parquet") +
                             ") WHERE path_in_schema = 'wide' LIMIT 1");
    REQUIRE(stored);
    REQUIRE_FALSE(stored->HasError());
    REQUIRE(stored->RowCount() == 1);
    REQUIRE(stored->Collection().GetValue(0, 0).ToString() == "FIXED_LEN_BYTE_ARRAY");
  }
  // The key range reads the INT32 bounds of `k` itself, so it needs no pushdown.
  auto const sql = "SELECT p.wide FROM " + probe("probe_wide.parquet") + " p JOIN " +
                   build("k", 5000, 5100) + " b ON p.k = b.k";
  CHECK(run(sql, 101) == skips{8, 7});
}

// DuckDB's `schema` option names a file's columns by field id. Here it calls the file's first
// column `k` and its second `payload`, while the file itself calls them `payload` and `k`, and
// the file's own `k` is 0 in every row. The join must skip by the column the scan reads as `k`;
// skipping by the statistics of the file's `k` would drop every row group and lose every row.
TEST_CASE_METHOD(KeyRangeFixture,
                 "a key range follows a column the scan knows by another name than the file",
                 "[integration][gpu_execution][dynamic_filter][key_range]")
{
  {
    scoped_sirius_setting cpu(*con, "gpu_execution", false);
    run_ok(
      "COPY (SELECT k::INTEGER AS payload, 0::INTEGER AS k FROM range(1, 16385) t(k) "
      "ORDER BY 1) TO " +
      directory.file_literal("renamed.parquet") +
      " (FORMAT PARQUET, ROW_GROUP_SIZE 2048, FIELD_IDS {payload: 10, k: 11});");
  }
  auto const renamed = "read_parquet(" + directory.file_literal("renamed.parquet") +
                       ", schema = MAP {10: {name: 'k', type: 'INTEGER', default_value: NULL}, "
                       "11: {name: 'payload', type: 'INTEGER', default_value: NULL}})";
  // The scan reads both columns in file order and so takes them by position, which is the read
  // that returns the renamed column. With these optimizers on, the plan projects the scan and
  // the GPU reads by the scan's names instead: a scan the range is not involved in.
  sirius::test::disabled_optimizers_guard unprojected(*con, "unused_columns,join_filter_pushdown");
  auto const sql = "SELECT p.k, p.payload FROM " + renamed + " p JOIN " + build("k", 5000, 5100) +
                   " b ON p.k = b.k";
  CHECK(run(sql, 101) == skips{8, 7});
}

TEST_CASE_METHOD(KeyRangeFixture,
                 "a key range leaves alone what it cannot rule out",
                 "[integration][gpu_execution][dynamic_filter][key_range]")
{
  SECTION("a probe column in no particular order")
  {
    auto const sql = "SELECT p.payload FROM " + probe() + " p JOIN " +
                     build("scattered", 5000, 5100) + " b ON p.scattered = b.scattered";
    CHECK(run(sql, 101) == skips{8, 0});
  }
  SECTION("a NULL-safe key publishes no range")
  {
    auto const sql = "SELECT p.payload FROM " + probe() + " p JOIN " + build("k", 5000, 5100) +
                     " b ON p.k IS NOT DISTINCT FROM b.k";
    CHECK(run(sql, 101) == skips{0, 0});
  }
  SECTION("the switch turns it off")
  {
    scoped_sirius_setting off(*con, "enable_dynamic_filter_row_group_pruning", false);
    auto const sql =
      "SELECT p.payload FROM " + probe() + " p JOIN " + build("k", 5000, 5100) + " b ON p.k = b.k";
    CHECK(run(sql, 101) == skips{0, 0});
  }
  SECTION("no dynamic filter, no range")
  {
    scoped_sirius_setting off(*con, "enable_dynamic_filter", false);
    auto const sql =
      "SELECT p.payload FROM " + probe() + " p JOIN " + build("k", 5000, 5100) + " b ON p.k = b.k";
    CHECK(run(sql, 101) == skips{0, 0});
  }
}

TEST_CASE_METHOD(KeyRangeFixture,
                 "a key range and a dynamic zone map agree",
                 "[integration][gpu_execution][dynamic_filter][key_range]")
{
  scoped_sirius_setting zone_maps(*con, "enable_dynamic_zone_map_filter", true);
  auto const sql =
    "SELECT p.payload FROM " + probe() + " p JOIN " + build("k", 5000, 5100) + " b ON p.k = b.k";
  CHECK(run(sql, 101) == skips{8, 7});
}
