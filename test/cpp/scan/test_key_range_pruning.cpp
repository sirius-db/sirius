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

// Which Parquet row groups a dynamic filter's key range rules out.
//
// First from the footer alone: a row group may be dropped only when the footer proves that no
// value of the probe column lies in the range, and every doubtful case has to keep it. Most
// footers come from a file DuckDB wrote, read as a scan reads it; two come from files edited by
// hand (key_range_footer_fixtures.hpp), for footers no ordinary writer produces. Then through the
// scan: what a scan task reads and asks read-ahead for on each read route, and which scans ask a
// join for a range at all.

#include "cudf/parquet_metadata_compat.hpp"
#include "sirius_context.hpp"

#include <cudf/io/datasource.hpp>
#include <cudf/io/experimental/hybrid_scan.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_io_utils.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>

#include <cuda/stream>

#include <catch.hpp>
#include <duckdb.hpp>  // IWYU pragma: keep
#include <duckdb/common/multi_file/multi_file_reader.hpp>
#include <duckdb/common/types/blob.hpp>
#include <op/dynamic_filter/sirius_dynamic_filter.hpp>
#include <op/scan/key_range_pruning.hpp>
#include <op/scan/parquet_gpu_ingestible.hpp>
#include <op/scan/parquet_scan_types.hpp>
#include <op/scan/scan_plan.hpp>
#include <op/scan/table_scan/scan_contract.hpp>
#include <operator/operator_test_utils.hpp>
#include <scan/key_range_footer_fixtures.hpp>
#include <utils/dynamic_filter_test_utils.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/local_ioctx.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/tracking_local_ioctx.hpp>
#include <utils/transparent_execution_test_utils.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace scan = sirius::op::scan;

namespace {

using family = sirius::op::membership_key_family;
using sirius::op::dynamic_filter_key_range;

constexpr auto int32 = cudf::type_id::INT32;
constexpr auto int64 = cudf::type_id::INT64;
constexpr auto days  = cudf::type_id::TIMESTAMP_DAYS;

using groups = std::vector<cudf::size_type>;
groups const every_row_group{0, 1, 2, 3};

constexpr dynamic_filter_key_range ints(std::int64_t min, std::int64_t max)
{
  return {min, max, family::signed_int};
}
constexpr dynamic_filter_key_range dates(std::int64_t min, std::int64_t max)
{
  return {min, max, family::date_days};
}
/// A range below every value in the test files.
constexpr auto nowhere = ints(-50, -1);

/// A scan of @p paths that returns @p columns, which are the files' first columns in order.
std::unique_ptr<scan::parquet_ingestible_table_info> scan_of(
  std::vector<std::string> paths,
  std::vector<std::pair<std::string, sirius::type_id>> const& columns)
{
  auto info                 = std::make_unique<scan::parquet_ingestible_table_info>();
  info->resolved_file_paths = std::move(paths);
  for (auto const& [name, type] : columns) {
    info->column_ids.emplace_back(info->names.size());
    info->names.push_back(name);
    info->returned_types.push_back(sirius::logical_type::make(type));
  }
  info->projected_output_count = columns.size();
  // Large enough for every file to share one split.
  info->approximate_batch_size = std::size_t{1} << 30;
  return info;
}

/// The footer of the Parquet file at @p path, as a scan of the file parses it.
std::shared_ptr<cudf::io::parquet::FileMetaData const> footer_of(std::string const& path)
{
  auto ingestible = scan::make_ingestible(scan_of({path}, {{"k", sirius::type_id::INTEGER}}));
  auto ioctx      = sirius::test::make_test_local_ioctx();
  auto task       = ingestible->next_split_provider(
    [ioctx](std::string_view) -> std::shared_ptr<cucascade::io::ioctx> { return ioctx; });
  REQUIRE(task);
  auto split = task({});
  REQUIRE(split);
  auto* file = dynamic_cast<scan::parquet_file_scan_info*>(split.get());
  REQUIRE(file);
  REQUIRE(file->file_metadata);
  return file->file_metadata;
}

/// The bytes of a base64 text.
std::vector<std::uint8_t> decoded(std::string_view base64)
{
  duckdb::string_t const encoded(base64.data(), static_cast<std::uint32_t>(base64.size()));
  std::vector<std::uint8_t> bytes(duckdb::Blob::FromBase64Size(encoded));
  duckdb::Blob::FromBase64(encoded, bytes.data(), bytes.size());
  return bytes;
}

/// The footer of a Parquet file held in memory, as cuDF's reader parses and normalizes it.
cudf::io::parquet::FileMetaData footer_of_bytes(std::vector<std::uint8_t> const& file)
{
  auto source = cudf::io::datasource::create(
    cudf::host_span<std::byte const>{reinterpret_cast<std::byte const*>(file.data()), file.size()});
  auto const footer = cudf::io::parquet::fetch_footer_to_host(*source);
  cudf::io::parquet::experimental::hybrid_scan_reader reader(
    cudf::host_span<std::uint8_t const>(footer->data(), footer->size()),
    cudf::io::parquet_reader_options{});
  return sirius::cudf_compat::parquet_metadata_value(reader.parquet_metadata());
}

/// A key range on the column a read names @p name.
struct named_range {
  std::string name;
  cudf::type_id type;
  dynamic_filter_key_range range;
};

/// What a read that names its columns learns about @p row_groups: the reader is told to read
/// exactly the columns of @p ranges, so each range is about the file's column of that name.
scan::key_range_selection select_by_name(cudf::io::parquet::FileMetaData const& metadata,
                                         std::span<cudf::size_type const> row_groups,
                                         std::vector<named_range> const& ranges)
{
  std::vector<std::string> names;
  std::vector<scan::key_range_column> columns;
  for (auto const& [name, type, range] : ranges) {
    columns.push_back({names.size(), type, range});
    names.push_back(name);
  }
  return scan::row_groups_within_key_ranges(metadata, row_groups, columns, names, names.size());
}

/// What a read of every column in file order learns, by a scan that takes @p column_count columns
/// from it: each range is about the file's column at that position, whatever its name.
scan::key_range_selection select_by_position(cudf::io::parquet::FileMetaData const& metadata,
                                             std::span<cudf::size_type const> row_groups,
                                             std::vector<scan::key_range_column> const& columns,
                                             std::size_t column_count)
{
  return scan::row_groups_within_key_ranges(
    metadata, row_groups, columns, std::nullopt, column_count);
}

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

    metadata_ = footer_of(path_);
    REQUIRE(metadata_->row_groups.size() == 4);
  }

  /// What a read that names its columns learns about @p row_groups from @p ranges.
  [[nodiscard]] scan::key_range_selection select(std::span<cudf::size_type const> row_groups,
                                                 std::vector<named_range> const& ranges) const
  {
    return select_by_name(*metadata_, row_groups, ranges);
  }

  /// The row groups of the whole file that @p ranges keep.
  [[nodiscard]] std::vector<cudf::size_type> kept(std::vector<named_range> const& ranges) const
  {
    return select(every_row_group, ranges).row_groups;
  }

  /// How many row groups of the whole file had bounds to compare with a range of @p ranges.
  [[nodiscard]] std::size_t compared(std::vector<named_range> const& ranges) const
  {
    return select(every_row_group, ranges).compared;
  }

 protected:
  sirius::test::scratch_dir dir_{"key_range"};
  std::string path_;
  std::shared_ptr<cudf::io::parquet::FileMetaData const> metadata_;
};

/// A filter with nothing but the host fields a key range rides on.
struct range_only_filter final : sirius::op::sirius_dynamic_filter {
  [[nodiscard]] sirius::op::sirius_dynamic_filter_kind kind() const override
  {
    return sirius::op::sirius_dynamic_filter_kind::IN_LIST;
  }
};

using sirius::test::operator_utils::copy_column_to_host;

}  // namespace

TEST_CASE_METHOD(KeyRangeFixture,
                 "key range pruning - a range keeps the row groups whose bounds meet it",
                 "[scan][parquet][pruning][key_range]")
{
  // 3000..5000 lies in row groups 1 (2049..4096) and 2 (4097..6144).
  CHECK(kept({{"k", int32, ints(3000, 5000)}}) == groups{1, 2});
  // Both ends are inclusive on both sides.
  CHECK(kept({{"k", int32, ints(2048, 2048)}}) == groups{0});
  CHECK(kept({{"k", int32, ints(2049, 2049)}}) == groups{1});
  CHECK(kept({{"k", int32, ints(2048, 2049)}}) == groups{0, 1});
  // A range outside the file keeps nothing; one around it keeps everything.
  CHECK(kept({{"k", int32, ints(-50, 0)}}).empty());
  CHECK(kept({{"k", int32, ints(8193, 1 << 30)}}).empty());
  CHECK(kept({{"k", int32, ints(-50, 1 << 30)}}) == every_row_group);
}

TEST_CASE_METHOD(KeyRangeFixture,
                 "key range pruning - INT64, narrow integer and DATE columns are read as stored",
                 "[scan][parquet][pruning][key_range]")
{
  CHECK(kept({{"big", int64, ints(4'097'000, 4'097'000)}}) == groups{2});
  // A SMALLINT is an annotated INT32 in the file; its bounds are still plain integers.
  CHECK(kept({{"tiny", cudf::type_id::INT16, ints(3, 3)}}) == groups{3});
  // 2000-01-02 and 2000-01-03, as days since the epoch.
  CHECK(kept({{"day", days, dates(10958, 10959)}}) == groups{1, 2});
}

TEST_CASE_METHOD(KeyRangeFixture,
                 "key range pruning - a column in no particular order keeps every row group",
                 "[scan][parquet][pruning][key_range]")
{
  // Every row group spans nearly 0..8191, so a range in the middle rules none out.
  CHECK(kept({{"scattered", int32, ints(4000, 4100)}}) == every_row_group);
}

TEST_CASE_METHOD(KeyRangeFixture,
                 "key range pruning - two ranges must both admit a row group",
                 "[scan][parquet][pruning][key_range]")
{
  CHECK(kept({{"k", int32, ints(1, 5000)}, {"day", days, dates(10958, 10960)}}) == groups{1, 2});
  // A range that proves nothing does not weaken one that does.
  CHECK(kept({{"scattered", int32, ints(4000, 4100)}, {"k", int32, ints(7000, 7000)}}) ==
        groups{3});
}

TEST_CASE_METHOD(KeyRangeFixture,
                 "key range pruning - the given row groups keep their order and selection",
                 "[scan][parquet][pruning][key_range]")
{
  std::vector<named_range> const ranges{{"k", int32, ints(1, 5000)}};
  std::vector<cudf::size_type> const selection{3, 2, 0};
  CHECK(select(selection, ranges).row_groups == std::vector<cudf::size_type>{2, 0});
  // A row group the footer does not have cannot be ruled out by it, nor compared.
  std::vector<cudf::size_type> const beyond{1, 7, -1};
  auto const outside_footer = select(beyond, ranges);
  CHECK(outside_footer.row_groups == beyond);
  CHECK(outside_footer.compared == 1);
  CHECK(select({}, ranges).row_groups.empty());
}

TEST_CASE_METHOD(KeyRangeFixture,
                 "key range pruning - only a row group with usable bounds counts as compared",
                 "[scan][parquet][pruning][key_range]")
{
  // Every row group of `k` has bounds, whether the range rules it out or not.
  CHECK(compared({{"k", int32, ints(3000, 5000)}}) == 4);
  CHECK(compared({{"scattered", int32, ints(4000, 4100)}}) == 4);
  // Row group 0 of `gappy` is entirely NULL and has none.
  CHECK(compared({{"gappy", int32, ints(5000, 5000)}}) == 3);
  // A column whose footer bounds cannot be used compares nothing.
  CHECK(compared({{"absent", int32, ints(1, 2)}}) == 0);
  CHECK(compared({{"price", int32, ints(1, 2)}}) == 0);
  CHECK(compared({{"k", int64, ints(1, 2)}}) == 0);
  CHECK(compared({}) == 0);
  // One usable range among several is enough, and a row group counts once.
  CHECK(compared({{"absent", int32, ints(1, 2)},
                  {"k", int32, ints(1, 2)},
                  {"day", days, dates(10957, 10957)}}) == 4);
}

TEST_CASE_METHOD(KeyRangeFixture,
                 "key range pruning - whatever the footer cannot prove keeps the row group",
                 "[scan][parquet][pruning][key_range]")
{
  SECTION("a row group without bounds")
  {
    // Row group 0 of `gappy` is entirely NULL, so the writer left its bounds out.
    CHECK(kept({{"gappy", int32, ints(5000, 5000)}}) == std::vector<cudf::size_type>{0, 2});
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
    CHECK(kept({{"k", int32, dates(-50, 0)}}) == every_row_group);
    CHECK(kept({{"day", days, ints(-50, 0)}}) == every_row_group);
    CHECK(kept({{"k", int32, {-50, 0, family::unsigned_int}}}) == every_row_group);
  }
  SECTION("an inverted range") { CHECK(kept({{"k", int32, ints(10, 5)}}) == every_row_group); }
  SECTION("no range at all") { CHECK(kept({}) == every_row_group); }
}

// A scan may know a column by another name than the file does (DuckDB's `schema` option renames
// by field id), and the file may then hold a different column under the scan's name. The range
// has to follow the column the reader takes, or it rules row groups out by the wrong statistics.
TEST_CASE_METHOD(KeyRangeFixture,
                 "key range pruning - a range is about the column the read takes",
                 "[scan][parquet][pruning][key_range]")
{
  SECTION("a read of every column in file order binds by position")
  {
    // A scan of all nine columns of the file.
    auto const by_position = [&](std::vector<scan::key_range_column> const& columns) {
      return select_by_position(*metadata_, every_row_group, columns, 9).row_groups;
    };
    // The file's columns in order: k, big, tiny, day, scattered, ...
    CHECK(by_position({{0, int32, ints(3000, 5000)}}) == groups{1, 2});
    CHECK(by_position({{3, days, dates(10958, 10958)}}) == groups{1});
    // Column 4 is `scattered`, whose every row group spans the same wide range.
    CHECK(by_position({{4, int32, ints(4000, 4100)}}) == every_row_group);
    CHECK(by_position({{4, int32, nowhere}}).empty());
    // A position holding another type, or none at all, proves nothing.
    CHECK(by_position({{1, int32, nowhere}}) == every_row_group);
    CHECK(by_position({{40, int32, nowhere}}) == every_row_group);
  }
  SECTION("a read that names its columns binds by those names, in the order named")
  {
    // The reader is told to read `day`, then `k`: column 1 of the read is `k`.
    std::optional<std::vector<std::string>> const names{{"day", "k"}};
    auto const by_name = [&](std::vector<scan::key_range_column> const& columns) {
      return scan::row_groups_within_key_ranges(*metadata_, every_row_group, columns, names, 2)
        .row_groups;
    };
    CHECK(by_name({{1, int32, ints(3000, 5000)}}) == groups{1, 2});
    CHECK(by_name({{0, days, dates(10958, 10958)}}) == groups{1});
    // The scan's type for column 0 does not fit `day`, and there is no column 2.
    CHECK(by_name({{0, int32, nowhere}}) == every_row_group);
    CHECK(by_name({{2, int32, nowhere}}) == every_row_group);
  }
  // A read gives the scan its columns one for one. When it does not (a file with more or fewer
  // columns than the scan takes, read whole; a reader told another number of names), a place in
  // the read is no column of the scan, and nothing is ruled out.
  SECTION("a read of another width than the scan's columns proves nothing")
  {
    std::vector<scan::key_range_column> const first_column{{0, int32, nowhere}};
    CHECK(select_by_position(*metadata_, every_row_group, first_column, 9).row_groups.empty());
    for (auto const column_count : {std::size_t{8}, std::size_t{10}}) {
      CAPTURE(column_count);
      auto const whole =
        select_by_position(*metadata_, every_row_group, first_column, column_count);
      CHECK(whole.row_groups == every_row_group);
      CHECK(whole.compared == 0);
    }

    std::optional<std::vector<std::string>> const names{{"k", "day"}};
    auto const by_name = [&](std::size_t column_count) {
      return scan::row_groups_within_key_ranges(
        *metadata_, every_row_group, first_column, names, column_count);
    };
    CHECK(by_name(2).row_groups.empty());
    for (auto const column_count : {std::size_t{1}, std::size_t{3}}) {
      CAPTURE(column_count);
      CHECK(by_name(column_count).row_groups == every_row_group);
      CHECK(by_name(column_count).compared == 0);
    }
  }
}

// `min_value`/`max_value` are in the order the footer names for the column. Without that they are
// undefined, and a footer that still carries them must be read by its deprecated bounds, which
// were always compared as signed values.
TEST_CASE_METHOD(KeyRangeFixture,
                 "key range pruning - bounds count only in an order the footer defines",
                 "[scan][parquet][pruning][key_range]")
{
  // The premise: DuckDB writes both pairs of bounds for `k`, the first leaf, and names its order.
  REQUIRE(metadata_->column_orders.has_value());
  REQUIRE(metadata_->column_orders->front().type == cudf::io::parquet::ColumnOrder::TYPE_ORDER);
  auto footer      = *metadata_;
  auto& statistics = footer.row_groups.front().columns.front().meta_data.statistics;
  REQUIRE(statistics.min_value.has_value());
  REQUIRE(statistics.max_value.has_value());
  REQUIRE(statistics.min.has_value());
  REQUIRE(statistics.max.has_value());

  // Row group 0 holds k = 1..2048. Make its current bounds claim 1..1 and leave the deprecated
  // ones alone; 1000 is then inside one pair and outside the other.
  statistics.max_value = statistics.min_value;
  std::vector<cudf::size_type> const first{0};
  std::vector<named_range> const inside{{"k", int32, ints(1000, 1000)}};
  std::vector<named_range> const beyond{{"k", int32, ints(5000, 5000)}};

  SECTION("under the order of the type, the current bounds are the footer's word")
  {
    CHECK(select_by_name(footer, first, inside).row_groups.empty());
  }
  SECTION("without a column order the deprecated bounds decide")
  {
    footer.column_orders.reset();
    auto const selection = select_by_name(footer, first, inside);
    CHECK(selection.row_groups == first);
    CHECK(selection.compared == 1);
    CHECK(select_by_name(footer, first, beyond).row_groups.empty());
  }
  SECTION("an order the reader does not know is no order")
  {
    footer.column_orders->front().type = cudf::io::parquet::ColumnOrder::UNDEFINED;
    CHECK(select_by_name(footer, first, inside).row_groups == first);
    CHECK(select_by_name(footer, first, beyond).row_groups.empty());
  }
  SECTION("orders listed for fewer columns than the file has")
  {
    footer.column_orders->clear();
    CHECK(select_by_name(footer, first, inside).row_groups == first);
  }
  SECTION("neither an order nor deprecated bounds: the row group is kept untested")
  {
    footer.column_orders.reset();
    statistics.min.reset();
    statistics.max.reset();
    auto const selection = select_by_name(footer, first, beyond);
    CHECK(selection.row_groups == first);
    CHECK(selection.compared == 0);
  }
}

TEST_CASE("key range pruning - a file without a column order is read by its deprecated bounds",
          "[scan][parquet][pruning][key_range]")
{
  auto const footer =
    footer_of_bytes(decoded(sirius::test::key_range_fixtures::missing_column_order));
  REQUIRE_FALSE(footer.column_orders.has_value());
  std::vector<cudf::size_type> const only{0};

  // 20 is in the file. Its current bounds, 10..10, would rule 20 out; they are not to be read.
  auto const inside = select_by_name(footer, only, {{"k", int32, ints(20, 20)}});
  CHECK(inside.row_groups == only);
  CHECK(inside.compared == 1);
  // The deprecated bounds, 10..30, still prove what they can.
  CHECK(select_by_name(footer, only, {{"k", int32, ints(40, 50)}}).row_groups.empty());

  // The same rule as the distributed planner takes it, chunk by chunk.
  auto const bounds = scan::chunk_bounds(footer, footer.row_groups.front(), 0);
  REQUIRE(bounds.has_value());
  CHECK(bounds->low == 10);
  CHECK(bounds->high == 30);
  CHECK(scan::key_column_chunk(footer, "k", 0, 1, cudf::type_id::INT32) ==
        std::optional<std::size_t>{0});
  // A scan of another width, or that knows the column by another name, reads another field.
  CHECK_FALSE(scan::key_column_chunk(footer, "k", 0, 2, cudf::type_id::INT32).has_value());
  CHECK_FALSE(scan::key_column_chunk(footer, "payload", 0, 1, cudf::type_id::INT32).has_value());
  // A scan that reads the INT32 column as BIGINT gets no bounds of another width.
  CHECK_FALSE(scan::key_column_chunk(footer, "k", 0, 1, cudf::type_id::INT64).has_value());
}

// cuDF's reader rewrites the schema it parsed for a repeated group that carries no LIST
// annotation: it appends a node and re-links the group's children, so the schema array is no
// longer the file's columns in order. The column after such a group must still be found.
TEST_CASE("key range pruning - a column after a repeated group is still found",
          "[scan][parquet][pruning][key_range]")
{
  auto const footer =
    footer_of_bytes(decoded(sirius::test::key_range_fixtures::repeated_group_before_key));
  std::vector<cudf::size_type> const only{0};
  auto const absent  = ints(100, 100);
  auto const present = ints(20, 20);

  SECTION("by name")
  {
    auto const outside = select_by_name(footer, only, {{"k", int32, absent}});
    CHECK(outside.row_groups.empty());
    CHECK(outside.compared == 1);
    CHECK(select_by_name(footer, only, {{"k", int32, present}}).row_groups == only);
  }
  SECTION("by position: the group is column 0 of the file and `k` is column 1")
  {
    CHECK(select_by_position(footer, only, {{1, int32, absent}}, 2).row_groups.empty());
    CHECK(select_by_position(footer, only, {{1, int32, present}}, 2).row_groups == only);
    auto const group = select_by_position(footer, only, {{0, int32, absent}}, 2);
    CHECK(group.row_groups == only);
    CHECK(group.compared == 0);
  }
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
  REQUIRE(producer.push_filter(0, make(ints(5, 9))));
  REQUIRE(producer.push_filter(0, make(std::nullopt)));  // A filter without a range.
  REQUIRE(producer.push_filter(0, make(ints(1, 2), /*preserve_nulls=*/true)));
  REQUIRE(producer.push_filter(1, make(ints(2020, 2021))));
  REQUIRE(producer.push_filter(2, make(ints(-3, 40))));
  REQUIRE(producer.push_filter(3, make(dates(10957, 10958))));
  // Days against an integer family: the families do not match the column.
  REQUIRE(producer.push_filter(3, make(ints(1, 2))));

  auto columns = scan::key_range_columns(channel.snapshot(), plan, types);
  // A snapshot promises no order among its filters.
  std::ranges::sort(columns, {}, &scan::key_range_column::batch_index);
  // The reader produces a, b, c in that order; the partition column between them is not read.
  CHECK(columns == std::vector<scan::key_range_column>{{0, int32, ints(5, 9)},
                                                       {1, int64, ints(-3, 40)},
                                                       {2, days, dates(10957, 10958)}});
}

namespace {

/// What one scan task read under a key range.
struct task_result {
  std::unique_ptr<cudf::table> output;  ///< The scan's output columns
  std::size_t decoded_rows  = 0;        ///< Rows of the row groups the task read
  std::uint64_t tested      = 0;        ///< Row groups compared with the range
  std::uint64_t skipped     = 0;        ///< Row groups left out of the read
  std::size_t hinted_files  = 0;        ///< Files read-ahead was asked to fetch from
  std::size_t hinted_ranges = 0;        ///< Byte ranges it was asked to fetch, over all files
};

/// Runs the scan @p info describes as one task. @p range is published on output column 0 before
/// the scan plans anything; all files of @p info go into one split, which is decoded through an
/// ioctx that takes the bulk route when @p bulk.
task_result decode_under_range(duckdb::Connection& con,
                               std::unique_ptr<scan::parquet_ingestible_table_info> info,
                               dynamic_filter_key_range range,
                               bool bulk,
                               ::cuda::stream_ref stream)
{
  auto const files             = info->resolved_file_paths.size();
  info->sirius_dynamic_filters = std::make_shared<sirius::op::sirius_dynamic_filter_set>();
  auto producer                = info->sirius_dynamic_filters->register_producer({0});
  auto filter                  = std::make_shared<range_only_filter>();
  filter->set_key_range(range);
  REQUIRE(producer.push_filter(0, filter));
  producer.finish(sirius::op::sirius_dynamic_filter_set::completion::PUBLISHED);
  auto counters            = std::make_shared<scan::physical_check_counters>();
  info->profiles->counters = counters;

  auto reader        = scan::make_ingestible(std::move(info));
  auto ioctx         = std::make_shared<sirius::test::tracking_local_ioctx>(bulk);
  auto const resolve = [ioctx](std::string_view) -> std::shared_ptr<cucascade::io::ioctx> {
    return ioctx;
  };
  auto coalescer = reader->create_batch_coalescer();
  std::vector<std::unique_ptr<scan::scan_info>> splits;
  for (std::size_t file = 0; file < files; ++file) {
    auto prepare = reader->next_split_provider(resolve);
    REQUIRE(prepare);
    for (auto& split : coalescer->push(prepare({}))) {
      splits.push_back(std::move(split));
    }
  }
  for (auto& split : coalescer->flush()) {
    splits.push_back(std::move(split));
  }
  REQUIRE(splits.size() == 1);
  auto const& planned = dynamic_cast<scan::parquet_split_info const&>(*splits.front());
  REQUIRE(planned.rg_slices.size() == files);
  // What sends a split down the bulk route: every file's source prefers bulk I/O.
  for (auto const& slice : planned.rg_slices) {
    REQUIRE(slice.datasource);
    REQUIRE(slice.datasource->prefers_bulk_io() == bulk);
  }

  auto context = sirius::test::get_registered_sirius_context(con);
  auto* space  = context->get_memory_manager().get_memory_space(
    cucascade::memory::Tier::GPU, rmm::get_current_cuda_device().value());
  REQUIRE(space);
  auto batch =
    reader->materialize_metadata_to_table(*splits.front(), *space, stream, false, nullptr);
  task_result result;
  for (auto const& hint : planned.fadvise_hints()) {
    ++result.hinted_files;
    result.hinted_ranges += hint.ranges.size();
  }
  result.decoded_rows = static_cast<std::size_t>(batch.table.num_rows());
  result.tested       = counters->key_range_row_groups_tested.load();
  result.skipped      = counters->key_range_row_groups_skipped.load();
  result.output       = reader->post_filter_and_project(std::move(batch), *space, stream);
  return result;
}

}  // namespace

// The scan itself, on each of its two read routes. The local route gives cuDF the row groups to
// read. The bulk route, which object stores take, fetches the column chunks itself from the byte
// ranges the split carries for every row group it was planned with, so it has to work them out
// again for a file that lost some of its row groups. Both must read exactly the row groups the
// range leaves, in whichever of the split's two files they are.
TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "key range pruning - both read routes read only the row groups left",
                 "[scan][parquet][pruning][key_range][integration]")
{
  struct range_case {
    std::int64_t min;
    std::int64_t max;
    std::uint64_t skipped;   // Of the split's eight row groups.
    std::size_t files;       // That still have a row group to read.
    std::int32_t first_key;  // Of the rows read; the row groups left are neighbours.
    std::int32_t last_key;
  };
  bool const bulk     = GENERATE(false, true);
  auto const expected = GENERATE(
    // One row group of the first file; the second file is not read.
    range_case{5000, 5100, 7, 1, 4097, 6144},
    // Part of each file.
    range_case{3000, 9000, 4, 2, 2049, 10240},
    // The whole first file and part of the second.
    range_case{1, 9000, 3, 2, 1, 10240},
    // Every row group.
    range_case{1, 16384, 0, 2, 1, 16384},
    // Nothing: the split still returns an empty table of the right shape.
    range_case{20000, 20100, 8, 0, 0, -1});
  CAPTURE(bulk, expected.min, expected.max);

  // Two files of four 2048-row groups each, in `k` order: 1..8192 and 8193..16384.
  sirius::test::scratch_dir directory("key_range_routes");
  {
    sirius::test::scoped_setting cpu(*con, "gpu_execution", false);
    for (auto const& [file, first] :
         {std::pair{"low.parquet", 1}, std::pair{"high.parquet", 8193}}) {
      auto written = con->Query(
        "COPY (SELECT k::INTEGER AS k, (k * 10)::BIGINT AS payload FROM range(" +
        std::to_string(first) + ", " + std::to_string(first + 8192) + ") t(k) ORDER BY k) TO " +
        directory.file_literal(file) + " (FORMAT PARQUET, ROW_GROUP_SIZE 2048)");
      REQUIRE(written);
      REQUIRE_FALSE(written->HasError());
    }
  }

  auto info = scan_of({directory.file("low.parquet"), directory.file("high.parquet")},
                      {{"k", sirius::type_id::INTEGER}, {"payload", sirius::type_id::BIGINT}});
  // A projection: the reader is told to read `k` and `payload` by name.
  info->projection_ids = {0, 1};
  rmm::cuda_stream stream;
  auto const decoded_split =
    decode_under_range(*con, std::move(info), ints(expected.min, expected.max), bulk, stream);

  auto const rows = static_cast<std::size_t>(expected.last_key - expected.first_key + 1);
  CHECK(decoded_split.decoded_rows == rows);
  CHECK(decoded_split.tested == 8);
  CHECK(decoded_split.skipped == expected.skipped);
  // The range was published before the split was planned, so read-ahead is asked only for the
  // row groups left: two column chunks each, in the files that still have one.
  CHECK(decoded_split.hinted_files == expected.files);
  CHECK(decoded_split.hinted_ranges == 2 * (8 - expected.skipped));
  REQUIRE(decoded_split.output->num_columns() == 2);
  std::vector<std::int32_t> keys(rows);
  std::iota(keys.begin(), keys.end(), expected.first_key);
  std::vector<std::int64_t> payload(rows);
  std::ranges::transform(keys, payload.begin(), [](std::int32_t key) { return key * 10LL; });
  auto const output = decoded_split.output->view();
  CHECK(copy_column_to_host<std::int32_t>(output.column(0), stream) == keys);
  CHECK(copy_column_to_host<std::int64_t>(output.column(1), stream) == payload);
}

// The scan knows the file's first column as `k` and its second as `payload`, while the file calls
// them `payload` and `k` (DuckDB's `schema` option renames by field id like this). The scan reads
// both columns in file order, so its `k` is the file's first column, and the range has to be
// compared with that column's statistics. Compared with those of the file's own `k`, which is 0
// in every row, it would rule out every row group and the join would lose all its rows.
TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "key range pruning - a scan that renames a column skips by the column it reads",
                 "[scan][parquet][pruning][key_range][integration]")
{
  bool const bulk = GENERATE(false, true);
  CAPTURE(bulk);
  sirius::test::scratch_dir directory("key_range_renamed");
  {
    sirius::test::scoped_setting cpu(*con, "gpu_execution", false);
    auto written = con->Query(
      "COPY (SELECT k::INTEGER AS payload, 0::INTEGER AS k FROM range(1, 8193) t(k) ORDER BY 1) "
      "TO " +
      directory.file_literal("renamed.parquet") + " (FORMAT PARQUET, ROW_GROUP_SIZE 2048)");
    REQUIRE(written);
    REQUIRE_FALSE(written->HasError());
  }

  // Both columns in file order and no projection: the reader is given no names.
  auto info = scan_of({directory.file("renamed.parquet")},
                      {{"k", sirius::type_id::INTEGER}, {"payload", sirius::type_id::INTEGER}});
  rmm::cuda_stream stream;
  auto const decoded_split =
    decode_under_range(*con, std::move(info), ints(5000, 5100), bulk, stream);

  // 5000..5100 lies in the row group whose first column holds 4097..6144.
  CHECK(decoded_split.decoded_rows == 2048);
  CHECK(decoded_split.tested == 4);
  CHECK(decoded_split.skipped == 3);
  REQUIRE(decoded_split.output->num_columns() == 2);
  std::vector<std::int32_t> keys(2048);
  std::iota(keys.begin(), keys.end(), 4097);
  auto const output = decoded_split.output->view();
  CHECK(copy_column_to_host<std::int32_t>(output.column(0), stream) == keys);
  CHECK(copy_column_to_host<std::int32_t>(output.column(1), stream) ==
        std::vector<std::int32_t>(2048, 0));
}

// A range costs the join a pass over its build keys, so a scan asks only if its reads skip by
// one: a plain Parquet scan without virtual columns.
TEST_CASE("key range pruning - a Parquet scan asks for key ranges only where it can skip by them",
          "[scan][parquet][pruning][key_range]")
{
  auto const asks = [](bool with_file_row_number) {
    auto info = scan_of({"unread.parquet"}, {{"k", sirius::type_id::INTEGER}});
    if (with_file_row_number) {
      auto const id = duckdb::MultiFileReader::COLUMN_IDENTIFIER_FILE_ROW_NUMBER;
      info->column_ids.emplace_back(id);
      info->projected_output_count = 2;
      info->virtual_columns        = {{id,
                                       "file_row_number",
                                       sirius::logical_type::make(sirius::type_id::BIGINT),
                                       scan::scan_plan::parquet_virtual_column_kind::FILE_ROW_NUMBER}};
    }
    auto channel                 = std::make_shared<sirius::op::sirius_dynamic_filter_set>();
    info->sirius_dynamic_filters = channel;
    auto const reader            = scan::make_ingestible(std::move(info));
    return channel->key_ranges_requested();
  };
  CHECK(asks(/*with_file_row_number=*/false));
  // A scan that returns a virtual column reads through a path that leaves the range alone.
  CHECK_FALSE(asks(/*with_file_row_number=*/true));
  // A channel no scan has claimed, as a DuckDB-native table's is, asks for nothing.
  CHECK_FALSE(sirius::op::sirius_dynamic_filter_set{}.key_ranges_requested());
}
