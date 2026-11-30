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

// Which Parquet row groups a dynamic filter's key range rules out, from the footer alone.
//
// The file is written by DuckDB and its footer read by the scan, so the statistics tested are the
// ones a real scan sees. A row group may be dropped only when the footer proves that no value of
// the probe column lies in the range; every doubtful case has to keep it.

#include <catch.hpp>
#include <duckdb.hpp>  // IWYU pragma: keep
#include <op/dynamic_filter/sirius_dynamic_filter.hpp>
#include <op/scan/key_range_pruning.hpp>
#include <op/scan/parquet_gpu_ingestible.hpp>
#include <op/scan/scan_plan.hpp>
#include <utils/local_ioctx.hpp>
#include <utils/parquet_fixture_utils.hpp>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace scan = sirius::op::scan;

namespace {

using family = sirius::op::membership_key_family;
using sirius::op::dynamic_filter_key_range;

constexpr auto int32 = cudf::type_id::INT32;
constexpr auto int64 = cudf::type_id::INT64;
constexpr auto days  = cudf::type_id::TIMESTAMP_DAYS;

/// Four row groups of 2048 rows, in `k` order: row group g holds k = g * 2048 + 1 .. (g + 1) *
/// 2048.
///
///   k          INTEGER   in order
///   big        BIGINT    k * 1000, in order
///   tiny       SMALLINT  the row group's number, 0..3
///   day        DATE      2000-01-01 plus the row group's number (epoch days 10957..10960)
///   scattered  INTEGER   spans almost the whole range in every row group
///   unsigned_k UINTEGER  k
///   price      DECIMAL   k, stored as an INT32 decimal
///   gappy      INTEGER   NULL throughout row group 0, k elsewhere
///   name       VARCHAR   k as text
///
/// 2048 rows a group is what DuckDB's writer flushes whole (see test_parquet_null_count_pruning).
class KeyRangeFixture {
 public:
  KeyRangeFixture()
  {
    path_ = dir_.file("key_range.parquet");

    sirius::test::scoped_sirius_disable disable_guard;
    duckdb::DuckDB db(nullptr);
    duckdb::Connection con(db);
    auto const copy =
      "COPY (SELECT k::INTEGER AS k, (k * 1000)::BIGINT AS big, ((k - 1) // 2048)::SMALLINT AS "
      "tiny,"
      " DATE '2000-01-01' + ((k - 1) // 2048)::INTEGER AS day,"
      " ((k * 7919) % 8192)::INTEGER AS scattered, k::UINTEGER AS unsigned_k,"
      " k::DECIMAL(9, 2) AS price, CASE WHEN k > 2048 THEN k::INTEGER END AS gappy,"
      " k::VARCHAR AS name FROM range(1, 8193) AS t(k) ORDER BY k) TO " +
      sirius::test::sql_literal(path_) + " (FORMAT PARQUET, ROW_GROUP_SIZE 2048)";
    auto written = con.Query(copy);
    REQUIRE(written);
    if (written->HasError()) { UNSCOPED_INFO("fixture setup error: " << written->GetError()); }
    REQUIRE_FALSE(written->HasError());

    // The layout every case below depends on: four row groups whose `k` bounds do not overlap.
    auto layout = con.Query(
      "SELECT row_group_num_rows, stats_min_value, stats_max_value FROM "
      "parquet_metadata(" +
      sirius::test::sql_literal(path_) + ") WHERE path_in_schema = 'k' ORDER BY row_group_id");
    REQUIRE(layout);
    REQUIRE_FALSE(layout->HasError());
    REQUIRE(layout->RowCount() == 4);
    for (duckdb::idx_t group = 0; group < 4; ++group) {
      REQUIRE(layout->Collection().GetValue(0, group).GetValue<std::int64_t>() == 2048);
      REQUIRE(layout->Collection().GetValue(1, group).ToString() ==
              std::to_string(group * 2048 + 1));
      REQUIRE(layout->Collection().GetValue(2, group).ToString() ==
              std::to_string((group + 1) * 2048));
    }

    auto info                 = std::make_unique<scan::parquet_ingestible_table_info>();
    info->resolved_file_paths = {path_};
    info->names               = {"k"};
    info->returned_types.push_back(sirius::logical_type::make(sirius::type_id::INTEGER));
    info->column_ids.push_back(duckdb::ColumnIndex(0));
    info->projected_output_count = 1;
    info->approximate_batch_size = std::size_t{1} << 30;
    auto ingestible              = scan::make_ingestible(std::move(info));
    auto ioctx                   = sirius::test::make_test_local_ioctx();
    auto task                    = ingestible->next_split_provider(
      [ioctx](std::string_view) -> std::shared_ptr<cucascade::io::ioctx> { return ioctx; });
    REQUIRE(task);
    auto split = task({});
    REQUIRE(split);
    auto* file = dynamic_cast<scan::parquet_file_scan_info*>(split.get());
    REQUIRE(file);
    metadata_ = file->file_metadata;
    REQUIRE(metadata_);
    REQUIRE(metadata_->row_groups.size() == 4);
  }

  /// The row groups of the whole file that @p columns keep.
  [[nodiscard]] std::vector<cudf::size_type> kept(std::vector<scan::key_range_column> columns) const
  {
    std::vector<cudf::size_type> const all{0, 1, 2, 3};
    return scan::row_groups_within_key_ranges(*metadata_, all, columns);
  }

 protected:
  sirius::test::scratch_dir dir_{"key_range"};
  std::string path_;
  std::shared_ptr<cudf::io::parquet::FileMetaData const> metadata_;
};

std::vector<cudf::size_type> const every_row_group{0, 1, 2, 3};

/// A filter with nothing but the host fields a key range rides on.
struct range_only_filter final : sirius::op::sirius_dynamic_filter {
  [[nodiscard]] sirius::op::sirius_dynamic_filter_kind kind() const override
  {
    return sirius::op::sirius_dynamic_filter_kind::IN_LIST;
  }
};

}  // namespace

TEST_CASE_METHOD(KeyRangeFixture,
                 "key range pruning - a range keeps the row groups whose bounds meet it",
                 "[scan][parquet][pruning][key_range]")
{
  using groups = std::vector<cudf::size_type>;

  // 3000..5000 lies in row groups 1 (2049..4096) and 2 (4097..6144).
  CHECK(kept({{"k", int32, {3000, 5000, family::signed_int}}}) == groups{1, 2});
  // Both ends are inclusive on both sides.
  CHECK(kept({{"k", int32, {2048, 2048, family::signed_int}}}) == groups{0});
  CHECK(kept({{"k", int32, {2049, 2049, family::signed_int}}}) == groups{1});
  CHECK(kept({{"k", int32, {2048, 2049, family::signed_int}}}) == groups{0, 1});
  // A range outside the file keeps nothing; one around it keeps everything.
  CHECK(kept({{"k", int32, {-50, 0, family::signed_int}}}).empty());
  CHECK(kept({{"k", int32, {8193, 1 << 30, family::signed_int}}}).empty());
  CHECK(kept({{"k", int32, {-50, 1 << 30, family::signed_int}}}) == every_row_group);
}

TEST_CASE_METHOD(KeyRangeFixture,
                 "key range pruning - INT64, narrow integer and DATE columns are read as stored",
                 "[scan][parquet][pruning][key_range]")
{
  using groups = std::vector<cudf::size_type>;

  CHECK(kept({{"big", int64, {4'097'000, 4'097'000, family::signed_int}}}) == groups{2});
  // A SMALLINT is an annotated INT32 in the file; its bounds are still plain integers.
  CHECK(kept({{"tiny", cudf::type_id::INT16, {3, 3, family::signed_int}}}) == groups{3});
  // 2000-01-02 and 2000-01-03, as days since the epoch.
  CHECK(kept({{"day", days, {10958, 10959, family::date_days}}}) == groups{1, 2});
}

TEST_CASE_METHOD(KeyRangeFixture,
                 "key range pruning - a column in no particular order keeps every row group",
                 "[scan][parquet][pruning][key_range]")
{
  // Every row group spans nearly 0..8191, so a range in the middle rules none out.
  CHECK(kept({{"scattered", int32, {4000, 4100, family::signed_int}}}) == every_row_group);
}

TEST_CASE_METHOD(KeyRangeFixture,
                 "key range pruning - two ranges must both admit a row group",
                 "[scan][parquet][pruning][key_range]")
{
  using groups = std::vector<cudf::size_type>;

  CHECK(kept({{"k", int32, {1, 5000, family::signed_int}},
              {"day", days, {10958, 10960, family::date_days}}}) == groups{1, 2});
  // A range that proves nothing does not weaken one that does.
  CHECK(kept({{"scattered", int32, {4000, 4100, family::signed_int}},
              {"k", int32, {7000, 7000, family::signed_int}}}) == groups{3});
}

TEST_CASE_METHOD(KeyRangeFixture,
                 "key range pruning - the given row groups keep their order and selection",
                 "[scan][parquet][pruning][key_range]")
{
  std::vector<scan::key_range_column> const columns{{"k", int32, {1, 5000, family::signed_int}}};
  std::vector<cudf::size_type> const selection{3, 2, 0};
  CHECK(scan::row_groups_within_key_ranges(*metadata_, selection, columns) ==
        std::vector<cudf::size_type>{2, 0});
  // A row group the footer does not have cannot be ruled out by it.
  std::vector<cudf::size_type> const beyond{1, 7, -1};
  CHECK(scan::row_groups_within_key_ranges(*metadata_, beyond, columns) == beyond);
  CHECK(scan::row_groups_within_key_ranges(*metadata_, {}, columns).empty());
}

TEST_CASE_METHOD(KeyRangeFixture,
                 "key range pruning - whatever the footer cannot prove keeps the row group",
                 "[scan][parquet][pruning][key_range]")
{
  dynamic_filter_key_range const nowhere{-50, 0, family::signed_int};

  SECTION("a row group without bounds")
  {
    // Row group 0 of `gappy` is entirely NULL, so the writer left its bounds out.
    CHECK(kept({{"gappy", int32, {5000, 5000, family::signed_int}}}) ==
          std::vector<cudf::size_type>{0, 2});
  }
  SECTION("an unsigned column, whose bounds order differently")
  {
    CHECK(kept({{"unsigned_k", cudf::type_id::UINT32, nowhere}}) == every_row_group);
    CHECK(kept({{"unsigned_k", int32, nowhere}}) == every_row_group);
  }
  SECTION("a decimal column, whose integers carry a scale")
  {
    CHECK(kept({{"price", int32, nowhere}}) == every_row_group);
    CHECK(kept({{"price", cudf::type_id::DECIMAL32, nowhere}}) == every_row_group);
  }
  SECTION("a string column") { CHECK(kept({{"name", int32, nowhere}}) == every_row_group); }
  SECTION("a column the file does not have")
  {
    CHECK(kept({{"absent", int32, nowhere}}) == every_row_group);
    // Parquet names are case-sensitive.
    CHECK(kept({{"K", int32, nowhere}}) == every_row_group);
  }
  SECTION("a column the scan reads as another type than the file stores")
  {
    CHECK(kept({{"k", int64, nowhere}}) == every_row_group);
    CHECK(kept({{"big", int32, nowhere}}) == every_row_group);
    CHECK(kept({{"day", int32, nowhere}}) == every_row_group);
  }
  SECTION("a range of another family than the column")
  {
    CHECK(kept({{"k", int32, {-50, 0, family::date_days}}}) == every_row_group);
    CHECK(kept({{"day", days, {-50, 0, family::signed_int}}}) == every_row_group);
    CHECK(kept({{"k", int32, {-50, 0, family::unsigned_int}}}) == every_row_group);
  }
  SECTION("an inverted range")
  {
    CHECK(kept({{"k", int32, {10, 5, family::signed_int}}}) == every_row_group);
  }
  SECTION("no range at all") { CHECK(kept({}) == every_row_group); }
}

TEST_CASE("key range pruning - a snapshot's ranges are bound to the reader's columns",
          "[scan][parquet][pruning][key_range]")
{
  // Output: (a INTEGER, year partition, b BIGINT, c DATE). Readers produce a, b, c.
  scan::scan_plan plan;
  plan.data_columns  = {{0, "a"}, {2, "b"}, {3, "c"}};
  plan.output_layout = {{scan::scan_plan::output_entry::DATA, 0},
                        {scan::scan_plan::output_entry::PARTITION, 0},
                        {scan::scan_plan::output_entry::DATA, 1},
                        {scan::scan_plan::output_entry::DATA, 2}};
  std::vector<sirius::logical_type> const types{
    sirius::logical_type::make(sirius::type_id::INTEGER),
    sirius::logical_type::make(sirius::type_id::INTEGER),
    sirius::logical_type::make(sirius::type_id::BIGINT),
    sirius::logical_type::make(sirius::type_id::DATE)};

  auto const make = [](std::optional<dynamic_filter_key_range> range, bool preserve_nulls = false) {
    auto filter = std::make_shared<range_only_filter>();
    if (range) { filter->set_key_range(*range); }
    filter->set_preserve_nulls(preserve_nulls);
    return filter;
  };
  sirius::op::sirius_dynamic_filter_set channel;
  auto const producer = channel.register_producer({0, 0, 0, 1, 2, 3, 3}, 1);
  channel.freeze_registration();
  REQUIRE(producer.push_filter(0, make(dynamic_filter_key_range{5, 9, family::signed_int})));
  REQUIRE(producer.push_filter(0, make(std::nullopt)));  // A filter without a range.
  REQUIRE(producer.push_filter(
    0, make(dynamic_filter_key_range{1, 2, family::signed_int}, /*preserve_nulls=*/true)));
  REQUIRE(producer.push_filter(1, make(dynamic_filter_key_range{2020, 2021, family::signed_int})));
  REQUIRE(producer.push_filter(2, make(dynamic_filter_key_range{-3, 40, family::signed_int})));
  REQUIRE(producer.push_filter(3, make(dynamic_filter_key_range{10957, 10958, family::date_days})));
  // Days against an integer family: the families do not match the column.
  REQUIRE(producer.push_filter(3, make(dynamic_filter_key_range{1, 2, family::signed_int})));

  auto columns = scan::key_range_columns(channel.snapshot(), plan, types);
  REQUIRE(columns.size() == 3);
  // A snapshot promises no order among its filters.
  std::ranges::sort(columns, {}, &scan::key_range_column::name);
  CHECK(columns[0].name == "a");
  CHECK(columns[0].type == int32);
  CHECK(columns[0].range == dynamic_filter_key_range{5, 9, family::signed_int});
  CHECK(columns[1].name == "b");
  CHECK(columns[1].type == int64);
  CHECK(columns[1].range == dynamic_filter_key_range{-3, 40, family::signed_int});
  CHECK(columns[2].name == "c");
  CHECK(columns[2].type == days);
  CHECK(columns[2].range == dynamic_filter_key_range{10957, 10958, family::date_days});
}
