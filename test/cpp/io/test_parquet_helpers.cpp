/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * See the LICENSE file at the repo root for the full text.
 */

#include "catch.hpp"
#include "cudf/parquet_metadata_compat.hpp"
#include "io/parquet_helpers.hpp"
#include "op/scan/parquet_materialize.hpp"
#include "transparent/replay_admission.hpp"
#include "utils/held_bulk_reads.hpp"
#include "utils/parquet_fixture_utils.hpp"
#include "utils/test_validation_utility.hpp"
#include "utils/utils.hpp"

#include <cudf/ast/expressions.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/experimental/hybrid_scan.hpp>
#include <cudf/io/experimental/hybrid_scan_multifile.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <cucascade/cudf/datasource.hpp>
#include <cucascade/error.hpp>
#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/byte_range.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/types.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

void require_ok(std::unique_ptr<duckdb::QueryResult> result)
{
  REQUIRE(result);
  INFO((result->HasError() ? result->GetError() : ""));
  REQUIRE_FALSE(result->HasError());
}

fs::path fresh_tmp_dir(std::string const& tag)
{
  auto dir = fs::temp_directory_path() / ("sirius_pr6_schema_" + tag);
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir);
  return dir;
}

fs::path parquet_fixture(std::string_view file_name)
{
  return fs::path{SIRIUS_PROJECT_ROOT} / "test" / "cpp" / "integration" / "data" / "parquet" /
         file_name;
}

fs::path write_parquet(duckdb::Connection& con,
                       fs::path const& dir,
                       std::string const& table,
                       std::string const& create_sql)
{
  require_ok(con.Query("DROP TABLE IF EXISTS " + table));
  require_ok(con.Query(create_sql));

  auto path = dir / (table + ".parquet");
  require_ok(con.Query("COPY " + table + " TO '" + path.string() + "' (FORMAT PARQUET)"));
  return path;
}

std::unique_ptr<cudf::io::datasource::buffer> read_parquet_footer(cudf::io::datasource& source)
{
  auto constexpr footer_tail_size = sizeof(cudf::io::parquet::file_ender_s);
  auto const file_size            = source.size();
  REQUIRE(file_size >= footer_tail_size);

  auto tail = source.host_read(file_size - footer_tail_size, footer_tail_size);

  std::uint32_t footer_size = 0;
  std::memcpy(&footer_size, tail->data(), sizeof(footer_size));
  REQUIRE(file_size >= footer_tail_size + footer_size);

  return source.host_read(file_size - footer_tail_size - footer_size, footer_size);
}

cudf::io::parquet::FileMetaData read_metadata(fs::path const& path)
{
  auto source = cudf::io::datasource::create(path.string());
  auto footer = read_parquet_footer(*source);
  auto opts   = cudf::io::parquet_reader_options::builder().build();
  cudf::io::parquet::experimental::hybrid_scan_reader reader{
    cudf::host_span<std::uint8_t const>(footer->data(), footer->size()), opts};
  return sirius::cudf_compat::parquet_metadata_value(reader.parquet_metadata());
}

std::vector<duckdb::LogicalType> expected_flat_types()
{
  return {duckdb::LogicalType::INTEGER,
          duckdb::LogicalType::BIGINT,
          duckdb::LogicalType::DOUBLE,
          duckdb::LogicalType::BOOLEAN,
          duckdb::LogicalType::VARCHAR};
}

void require_struct_child(duckdb::LogicalType const& type,
                          duckdb::idx_t index,
                          std::string const& name,
                          duckdb::LogicalType const& child_type)
{
  REQUIRE(type.id() == duckdb::LogicalTypeId::STRUCT);
  REQUIRE(duckdb::StructType::GetChildCount(type) > index);
  CHECK(duckdb::StructType::GetChildName(type, index) == name);
  CHECK(duckdb::StructType::GetChildType(type, index) == child_type);
}

}  // namespace

TEST_CASE("Parquet metadata adapter preserves shared ownership", "[parquet_helpers][metadata]")
{
  using sirius::cudf_compat::share_parquet_metadata;
  auto from_value = [] {
    cudf::io::parquet::FileMetaData metadata;
    metadata.num_rows = 42;
    return share_parquet_metadata(std::move(metadata));
  }();
  REQUIRE(from_value->num_rows == 42);

  auto from_shared = share_parquet_metadata(from_value);
  REQUIRE(from_shared.get() == from_value.get());
  from_value.reset();
  REQUIRE(from_shared->num_rows == 42);
}

TEST_CASE("Parquet metadata value adapter moves values and copies shared metadata",
          "[parquet_helpers][metadata]")
{
  using sirius::cudf_compat::parquet_metadata_value;
  cudf::io::parquet::FileMetaData metadata;
  metadata.schema.resize(1);
  metadata.schema.front().name = "original";
  metadata.row_groups.resize(1);
  auto const* schema     = metadata.schema.data();
  auto const* row_groups = metadata.row_groups.data();

  auto value = parquet_metadata_value(std::move(metadata));
  REQUIRE(value.schema.data() == schema);
  REQUIRE(value.row_groups.data() == row_groups);

  auto shared = sirius::cudf_compat::share_parquet_metadata(std::move(value));
  auto copied = parquet_metadata_value(shared);
  REQUIRE(copied.schema.data() != shared->schema.data());
  REQUIRE(copied.row_groups.data() != shared->row_groups.data());
  REQUIRE(copied.schema.front().name == "original");
  copied.schema.front().name = "copied";
  REQUIRE(shared->schema.front().name == "original");
}

TEST_CASE("Parquet metadata survives hybrid reader destruction", "[parquet_helpers][metadata]")
{
  auto metadata = [] {
    std::ifstream file(parquet_fixture("region.parquet"), std::ios::binary);
    REQUIRE(file);
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(file)), {});
    auto constexpr tail_size = sizeof(cudf::io::parquet::file_ender_s);
    REQUIRE(bytes.size() >= tail_size);
    std::uint32_t footer_size = 0;
    std::memcpy(&footer_size, bytes.data() + bytes.size() - tail_size, sizeof(footer_size));
    REQUIRE(footer_size <= bytes.size() - tail_size);
    cudf::io::parquet::experimental::hybrid_scan_reader reader{
      cudf::host_span<std::uint8_t const>(bytes.data() + bytes.size() - tail_size - footer_size,
                                          footer_size),
      cudf::io::parquet_reader_options{}};
    return sirius::cudf_compat::share_parquet_metadata(reader.parquet_metadata());
  }();
  REQUIRE(metadata->num_rows == 5);
  REQUIRE_FALSE(metadata->schema.empty());
  REQUIRE_FALSE(metadata->row_groups.empty());
}

TEST_CASE("parquet_helpers extract_schema maps flat parquet leaves", "[parquet_helpers][schema]")
{
  auto const dir       = fresh_tmp_dir("flat");
  auto [db_owner, con] = sirius::make_test_db_and_connection();
  auto const path      = write_parquet(con,
                                  dir,
                                  "flat_types",
                                  "CREATE TABLE flat_types AS SELECT "
                                       "42::INTEGER AS i32_col, "
                                       "9000000000::BIGINT AS i64_col, "
                                       "1.25::DOUBLE AS double_col, "
                                       "true::BOOLEAN AS bool_col, "
                                       "'hello'::VARCHAR AS utf8_col");

  auto meta = read_metadata(path);
  auto info = sirius::io::parquet_helpers::extract_schema(meta);

  CHECK(info.names ==
        std::vector<std::string>{"i32_col", "i64_col", "double_col", "bool_col", "utf8_col"});
  REQUIRE(info.types.size() == expected_flat_types().size());
  auto expected = expected_flat_types();
  for (std::size_t i = 0; i < expected.size(); ++i) {
    CHECK(info.types[i] == expected[i]);
  }
}

TEST_CASE("parquet_helpers is_signed_int64 reads both annotations of an INT64 leaf",
          "[parquet_helpers][schema]")
{
  namespace pq = cudf::io::parquet;
  // physical type, converted type, logical type -> signed 64-bit
  auto const leaf = [](pq::Type type,
                       std::optional<pq::ConvertedType> converted,
                       std::optional<pq::LogicalType> logical) {
    pq::SchemaElement element;
    element.type = type;
    if (converted) element.converted_type = *converted;
    if (logical) element.logical_type = *logical;
    return sirius::io::parquet_helpers::is_signed_int64(element);
  };
  auto const integer = [](int8_t bits, bool is_signed) {
    return pq::LogicalType{pq::IntType{bits, is_signed}};
  };
  CHECK(leaf(pq::Type::INT64, std::nullopt, std::nullopt));
  CHECK(leaf(pq::Type::INT64, pq::ConvertedType::INT_64, integer(64, true)));
  CHECK_FALSE(leaf(pq::Type::INT32, std::nullopt, std::nullopt));
  // An unsigned column is refused by either annotation alone, as a writer may set only one.
  CHECK_FALSE(leaf(pq::Type::INT64, pq::ConvertedType::UINT_64, std::nullopt));
  CHECK_FALSE(leaf(pq::Type::INT64, std::nullopt, integer(64, false)));
  CHECK_FALSE(leaf(pq::Type::INT64, std::nullopt, integer(32, true)));
  CHECK_FALSE(leaf(pq::Type::INT64, std::nullopt, pq::LogicalType{pq::LogicalType::TIMESTAMP}));
}

TEST_CASE("parquet_helpers extract_schema maps decimal date and timestamp annotations",
          "[parquet_helpers][schema]")
{
  auto const dir       = fresh_tmp_dir("annotations");
  auto [db_owner, con] = sirius::make_test_db_and_connection();
  auto const path      = write_parquet(con,
                                  dir,
                                  "annotated_types",
                                  "CREATE TABLE annotated_types AS SELECT "
                                       "12.34::DECIMAL(12,2) AS amount, "
                                       "DATE '2024-01-02' AS day_value, "
                                       "TIMESTAMP '2024-01-02 03:04:05' AS ts_value");

  auto meta = read_metadata(path);
  auto info = sirius::io::parquet_helpers::extract_schema(meta);

  CHECK(info.names == std::vector<std::string>{"amount", "day_value", "ts_value"});
  REQUIRE(info.types.size() == 3);
  CHECK(info.types[0] == duckdb::LogicalType::DECIMAL(12, 2));
  CHECK(info.types[1] == duckdb::LogicalType::DATE);
  CHECK(info.types[2] == duckdb::LogicalType::TIMESTAMP);
}

TEST_CASE("parquet_helpers extract_schema maps top-level struct columns",
          "[parquet_helpers][schema][nested]")
{
  auto meta = read_metadata(parquet_fixture("nested_struct.parquet"));
  auto info = sirius::io::parquet_helpers::extract_schema(meta);

  REQUIRE(info.names == std::vector<std::string>{"id", "payload"});
  REQUIRE(info.types.size() == 2);
  CHECK(info.types[0] == duckdb::LogicalType::INTEGER);
  REQUIRE(info.types[1].id() == duckdb::LogicalTypeId::STRUCT);
  REQUIRE(duckdb::StructType::GetChildCount(info.types[1]) == 2);
  require_struct_child(info.types[1], 0, "a", duckdb::LogicalType::INTEGER);
  require_struct_child(info.types[1], 1, "b", duckdb::LogicalType::VARCHAR);
}

TEST_CASE("parquet_helpers extract_schema maps top-level list columns",
          "[parquet_helpers][schema][nested]")
{
  auto meta = read_metadata(parquet_fixture("nested_list.parquet"));
  auto info = sirius::io::parquet_helpers::extract_schema(meta);

  REQUIRE(info.names == std::vector<std::string>{"id", "items"});
  REQUIRE(info.types.size() == 2);
  CHECK(info.types[0] == duckdb::LogicalType::INTEGER);
  REQUIRE(info.types[1].id() == duckdb::LogicalTypeId::LIST);
  CHECK(duckdb::ListType::GetChildType(info.types[1]) == duckdb::LogicalType::BIGINT);
}

TEST_CASE("parquet_helpers extract_schema maps parquet map columns to DuckDB MAP",
          "[parquet_helpers][schema][nested]")
{
  auto meta = read_metadata(parquet_fixture("nested_map.parquet"));
  auto info = sirius::io::parquet_helpers::extract_schema(meta);

  REQUIRE(info.names == std::vector<std::string>{"id", "attrs"});
  REQUIRE(info.types.size() == 2);
  CHECK(info.types[0] == duckdb::LogicalType::INTEGER);
  REQUIRE(info.types[1].id() == duckdb::LogicalTypeId::MAP);
  CHECK(duckdb::MapType::KeyType(info.types[1]) == duckdb::LogicalType::VARCHAR);
  CHECK(duckdb::MapType::ValueType(info.types[1]) == duckdb::LogicalType::INTEGER);
}

TEST_CASE("parquet_helpers extract_schema maps deep nested columns and resumes at next scalar",
          "[parquet_helpers][schema][nested]")
{
  auto meta = read_metadata(parquet_fixture("nested_deep.parquet"));
  auto info = sirius::io::parquet_helpers::extract_schema(meta);

  REQUIRE(info.names == std::vector<std::string>{"id", "struct_of_list", "list_of_struct", "tail"});
  REQUIRE(info.types.size() == 4);
  CHECK(info.types[0] == duckdb::LogicalType::INTEGER);
  CHECK(info.types[3] == duckdb::LogicalType::INTEGER);

  REQUIRE(info.types[1].id() == duckdb::LogicalTypeId::STRUCT);
  REQUIRE(duckdb::StructType::GetChildCount(info.types[1]) == 1);
  CHECK(duckdb::StructType::GetChildName(info.types[1], 0) == "s");
  auto const& struct_list_child = duckdb::StructType::GetChildType(info.types[1], 0);
  REQUIRE(struct_list_child.id() == duckdb::LogicalTypeId::LIST);
  CHECK(duckdb::ListType::GetChildType(struct_list_child) == duckdb::LogicalType::INTEGER);

  REQUIRE(info.types[2].id() == duckdb::LogicalTypeId::LIST);
  auto const& list_struct_child = duckdb::ListType::GetChildType(info.types[2]);
  REQUIRE(list_struct_child.id() == duckdb::LogicalTypeId::STRUCT);
  REQUIRE(duckdb::StructType::GetChildCount(list_struct_child) == 1);
  require_struct_child(list_struct_child, 0, "x", duckdb::LogicalType::DOUBLE);
}

namespace {

/// One file's column chunks staged on the device, which is the shape the bulk
/// materialize route hands the hybrid scan readers.
struct staged_chunks {
  std::vector<rmm::device_buffer> buffers;
  std::vector<cudf::device_span<std::uint8_t const>> spans;
};

staged_chunks stage_column_chunks(cudf::io::datasource& source,
                                  std::span<cudf::io::text::byte_range_info const> ranges,
                                  ::cuda::stream_ref stream)
{
  staged_chunks staged;
  staged.buffers.reserve(ranges.size());
  for (auto const& range : ranges) {
    auto const host = source.host_read(static_cast<std::size_t>(range.offset()),
                                       static_cast<std::size_t>(range.size()));
    staged.buffers.emplace_back(host->data(), host->size(), stream);
  }
  staged.spans.reserve(staged.buffers.size());
  for (auto const& buffer : staged.buffers) {
    staged.spans.emplace_back(static_cast<std::uint8_t const*>(buffer.data()), buffer.size());
  }
  return staged;
}

/// `l_orderkey < 100000` over lineitem.parquet: 100382 of 600572 rows, spread
/// over all 5 row groups, so an equal count proves row-level filtering.
struct orderkey_filter {
  cudf::numeric_scalar<std::int64_t> limit{100000};
  cudf::ast::literal value{limit};
  cudf::ast::column_name_reference column{"l_orderkey"};
  cudf::ast::operation expression{cudf::ast::ast_operator::LESS, column, value};
};

cudf::io::parquet_reader_options filtered_options(std::vector<std::string> const& paths,
                                                  std::vector<std::string> columns,
                                                  cudf::ast::operation const& filter)
{
  auto options =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{paths}).filter(filter).build();
  options.set_column_names(std::move(columns));
  return options;
}

/// Rows the single-file bulk route produces for @p options.
cudf::size_type bulk_row_count(fs::path const& path,
                               cudf::io::parquet_reader_options const& options,
                               ::cuda::stream_ref stream)
{
  auto source = cudf::io::datasource::create(path.string());
  auto footer = read_parquet_footer(*source);
  cudf::io::parquet::experimental::hybrid_scan_reader reader{
    cudf::host_span<std::uint8_t const>(footer->data(), footer->size()), options};

  auto const row_groups = reader.all_row_groups(options);
  auto const ranges     = reader.all_column_chunks_byte_ranges(row_groups, options);
  auto const staged     = stage_column_chunks(*source, ranges, stream);

  return reader
    .materialize_all_columns(
      row_groups, staged.spans, options, stream, cudf::get_current_device_resource_ref())
    .tbl->num_rows();
}

/// A backend that prefers bulk IO -- the one thing `prefers_bulk_materialize`
/// asks a source's datasource.
class bulk_object final : public cucascade::io::io_object {
 public:
  explicit bulk_object(std::string path = "bulk", std::size_t size = 0)
    : _path(std::move(path)), _size(size)
  {
  }

  [[nodiscard]] std::string const& raw_file_cache_id() const noexcept override { return _path; }
  [[nodiscard]] std::string const& object_path() const noexcept override { return _path; }
  [[nodiscard]] std::size_t size() const noexcept override { return _size; }

 private:
  std::string _path;
  std::size_t _size;
};

/// Minimal ioctx: reports @c prefers_bulk_io() and never serves a read (the
/// tests below only route and validate schemas; none reaches the backend).
class bulk_context final : public cucascade::io::ioctx {
 public:
  ~bulk_context() override { pre_destroy(); }

  [[nodiscard]] cucascade::io::io_context_type type() const noexcept override
  {
    return cucascade::io::io_context_type::restful;
  }
  void shutdown() noexcept override {}
  [[nodiscard]] bool supports(std::string_view) const noexcept override { return true; }
  [[nodiscard]] bool supports_device_read() const noexcept override { return false; }
  [[nodiscard]] bool supports_host_to_device_read() const noexcept override { return false; }
  [[nodiscard]] bool supports_vector_host_read() const noexcept override { return false; }
  [[nodiscard]] bool supports_device_range_read() const noexcept override { return false; }
  [[nodiscard]] bool prefers_bulk_io() const noexcept override { return true; }

  [[nodiscard]] std::vector<cucascade::io::byte_range> align_and_coalesce(
    std::span<cucascade::io::byte_range const> ranges,
    std::optional<std::size_t>) const noexcept override
  {
    return {ranges.begin(), ranges.end()};
  }

  std::size_t host_read_io(cucascade::io::io_object const&,
                           std::size_t,
                           std::size_t size,
                           std::uint8_t*) override
  {
    return size;
  }

  cucascade::exec::semi_future<std::size_t> mixed_readv_async_io(
    cucascade::io::io_object const&,
    std::vector<cucascade::io::prepared_io_slice>&& slices) noexcept override
  {
    std::size_t bytes = 0;
    for (auto const& slice : slices) {
      bytes += slice.size();
    }
    return cucascade::exec::make_semi_future<std::size_t>(bytes);
  }

 protected:
  std::shared_ptr<cucascade::io::io_object> create_io_object(std::string path) override
  {
    return std::make_shared<bulk_object>(std::move(path));
  }
};

sirius::op::scan::parquet_source schema_source(fs::path const& path,
                                               std::shared_ptr<bulk_context> const& ioctx)
{
  return {std::make_shared<cucascade::io::datasource>(
            ioctx, std::make_shared<bulk_object>(path.string(), fs::file_size(path))),
          std::make_shared<cudf::io::parquet::FileMetaData const>(read_metadata(path)),
          {}};
}

}  // namespace

TEST_CASE("filtered options still take the bulk materialize route", "[scan][parquet][bulk_filter]")
{
  auto const path = parquet_fixture("lineitem.parquet");
  orderkey_filter const filter;
  auto const options =
    filtered_options({path.string()}, {"l_orderkey", "l_quantity"}, filter.expression);

  auto source = cudf::io::datasource::create(path.string());
  auto footer = read_parquet_footer(*source);
  cudf::io::parquet::experimental::hybrid_scan_reader reader{
    cudf::host_span<std::uint8_t const>(footer->data(), footer->size()), options};

  auto ioctx = std::make_shared<bulk_context>();
  std::vector<sirius::op::scan::parquet_source> sources;
  sources.push_back(sirius::op::scan::parquet_source{
    std::make_shared<cucascade::io::datasource>(ioctx, std::make_shared<bulk_object>()),
    sirius::cudf_compat::share_parquet_metadata(reader.parquet_metadata()),
    reader.all_row_groups(options)});

  CHECK(sirius::op::scan::prefers_bulk_materialize(sources, options));
}

TEST_CASE("bulk materialize rejects sources whose schemas differ before reading",
          "[scan][parquet][bulk_schema]")
{
  auto const dir       = fresh_tmp_dir("bulk_schema");
  auto [db_owner, con] = sirius::make_test_db_and_connection();
  auto const path_a =
    write_parquet(con, dir, "drift_a", "CREATE TABLE drift_a AS SELECT 1::INTEGER AS x, 'a' AS y");
  auto const path_b =
    write_parquet(con, dir, "drift_b", "CREATE TABLE drift_b AS SELECT 2.5::DOUBLE AS x, 'b' AS y");
  auto const options = cudf::io::parquet_reader_options::builder().build();
  auto ioctx         = std::make_shared<bulk_context>();
  std::vector<sirius::op::scan::parquet_source> sources;
  for (auto const& path : {path_a, path_b}) {
    auto metadata = std::make_shared<cudf::io::parquet::FileMetaData const>(read_metadata(path));
    cudf::io::parquet::experimental::hybrid_scan_reader reader{*metadata, options};
    sources.push_back(sirius::op::scan::parquet_source{
      std::make_shared<cucascade::io::datasource>(
        ioctx, std::make_shared<bulk_object>(path.string(), fs::file_size(path))),
      std::move(metadata),
      reader.all_row_groups(options)});
  }

  REQUIRE(sirius::op::scan::prefers_bulk_materialize(sources, options));
  CHECK_THROWS_WITH(
    sirius::op::scan::materialize_parquet(
      sources, options, {}, cudf::get_default_stream(), cudf::get_current_device_resource_ref()),
    Catch::Matchers::ContainsSubstring("All sources must have the same schema") &&
      Catch::Matchers::ContainsSubstring("drift_a") &&
      Catch::Matchers::ContainsSubstring("drift_b") && Catch::Matchers::ContainsSubstring("'x'"));
}

TEST_CASE("require_same_parquet_schema accepts a shared schema", "[scan][parquet][bulk_schema]")
{
  auto const dir       = fresh_tmp_dir("bulk_schema_shared");
  auto [db_owner, con] = sirius::make_test_db_and_connection();
  auto const path_a =
    write_parquet(con, dir, "shared_a", "CREATE TABLE shared_a AS SELECT 1::INTEGER AS x");
  auto const path_b =
    write_parquet(con, dir, "shared_b", "CREATE TABLE shared_b AS SELECT 2::INTEGER AS x");
  auto ioctx = std::make_shared<bulk_context>();
  std::vector<sirius::op::scan::parquet_source> const sources{schema_source(path_a, ioctx),
                                                              schema_source(path_b, ioctx)};

  REQUIRE(sources[0].metadata != sources[1].metadata);
  CHECK_NOTHROW(sirius::op::scan::require_same_parquet_schema(sources));
  CHECK_NOTHROW(sirius::op::scan::require_same_parquet_schema(
    std::span<sirius::op::scan::parquet_source const>(sources).first(1)));
  CHECK_NOTHROW(sirius::op::scan::require_same_parquet_schema({}));
}

TEST_CASE("require_same_parquet_schema rejects column order and extra-column drift",
          "[scan][parquet][bulk_schema]")
{
  auto const dir       = fresh_tmp_dir("bulk_schema_columns");
  auto [db_owner, con] = sirius::make_test_db_and_connection();
  auto ioctx           = std::make_shared<bulk_context>();

  SECTION("column order")
  {
    auto const path_a = write_parquet(
      con, dir, "order_a", "CREATE TABLE order_a AS SELECT 1::INTEGER AS x, 2::INTEGER AS y");
    auto const path_b = write_parquet(
      con, dir, "order_b", "CREATE TABLE order_b AS SELECT 2::INTEGER AS y, 1::INTEGER AS x");
    std::vector<sirius::op::scan::parquet_source> const sources{schema_source(path_a, ioctx),
                                                                schema_source(path_b, ioctx)};

    CHECK_THROWS_WITH(
      sirius::op::scan::require_same_parquet_schema(sources),
      Catch::Matchers::ContainsSubstring("differ at schema element 1 ('x' INT32 vs 'y' INT32)"));
  }

  SECTION("extra column")
  {
    auto const path_a =
      write_parquet(con, dir, "extra_a", "CREATE TABLE extra_a AS SELECT 1::INTEGER AS x");
    auto const path_b = write_parquet(
      con, dir, "extra_b", "CREATE TABLE extra_b AS SELECT 1::INTEGER AS x, 2::INTEGER AS z");
    std::vector<sirius::op::scan::parquet_source> const sources{schema_source(path_a, ioctx),
                                                                schema_source(path_b, ioctx)};

    CHECK_THROWS_WITH(sirius::op::scan::require_same_parquet_schema(sources),
                      Catch::Matchers::ContainsSubstring("have 2 and 3 schema elements"));
  }
}

TEST_CASE("require_same_parquet_schema rejects a difference only in writer metadata",
          "[scan][parquet][bulk_schema]")
{
  auto const dir       = fresh_tmp_dir("bulk_schema_writer");
  auto [db_owner, con] = sirius::make_test_db_and_connection();
  auto const path =
    write_parquet(con, dir, "writer", "CREATE TABLE writer AS SELECT 1::INTEGER AS x");
  auto ioctx   = std::make_shared<bulk_context>();
  auto source  = schema_source(path, ioctx);
  auto changed = std::make_shared<cudf::io::parquet::FileMetaData>(*source.metadata);
  std::vector<sirius::op::scan::parquet_source> const sources{source,
                                                              {source.datasource, changed, {}}};
  REQUIRE(changed->schema.size() == 2);
  CHECK_NOTHROW(sirius::op::scan::require_same_parquet_schema(sources));

  SECTION("root name")
  {
    REQUIRE(changed->schema[0].name == "duckdb_schema");
    changed->schema[0].name = "schema";
    CHECK_THROWS_WITH(sirius::op::scan::require_same_parquet_schema(sources),
                      Catch::Matchers::ContainsSubstring("differ at schema element 0") &&
                        Catch::Matchers::ContainsSubstring("'schema' group"));
  }

  SECTION("converted type")
  {
    REQUIRE(changed->schema[1].converted_type == cudf::io::parquet::ConvertedType::INT_32);
    changed->schema[1].converted_type = cudf::io::parquet::ConvertedType::UINT_32;
    CHECK_THROWS_WITH(
      sirius::op::scan::require_same_parquet_schema(sources),
      Catch::Matchers::ContainsSubstring("differ at schema element 1 ('x' INT32 vs 'x' INT32") &&
        Catch::Matchers::ContainsSubstring("; they differ in annotation, width or nesting"));
  }
}

TEST_CASE("hybrid scan bulk materialize applies the reader filter like read_parquet",
          "[scan][parquet][bulk_filter]")
{
  auto const path   = parquet_fixture("lineitem.parquet");
  auto const stream = cudf::get_default_stream();
  orderkey_filter const filter;

  SECTION("filter column inside the projection")
  {
    auto const options =
      filtered_options({path.string()}, {"l_orderkey", "l_quantity"}, filter.expression);
    CHECK(cudf::io::read_parquet(options).tbl->num_rows() == 100382);
    CHECK(bulk_row_count(path, options, stream) == 100382);
  }

  SECTION("filter column outside the projection")
  {
    auto const options =
      filtered_options({path.string()}, {"l_quantity", "l_shipdate"}, filter.expression);
    CHECK(cudf::io::read_parquet(options).tbl->num_rows() == 100382);
    CHECK(bulk_row_count(path, options, stream) == 100382);
  }

  SECTION("several sources through hybrid_scan_multifile")
  {
    auto const options = filtered_options(
      {path.string(), path.string()}, {"l_orderkey", "l_quantity"}, filter.expression);

    auto source = cudf::io::datasource::create(path.string());
    auto footer = read_parquet_footer(*source);
    std::vector<cudf::host_span<std::uint8_t const>> footers(
      2, cudf::host_span<std::uint8_t const>(footer->data(), footer->size()));
    cudf::io::parquet::experimental::hybrid_scan_multifile reader{footers, options};

    auto const row_groups     = reader.all_row_groups(options);
    auto const [ranges, srcs] = reader.all_column_chunks_byte_ranges(row_groups, options);
    // Both entries are the same file, so every range reads from the one source.
    auto const staged = stage_column_chunks(*source, ranges, stream);

    CHECK(cudf::io::read_parquet(options).tbl->num_rows() == 200764);
    CHECK(reader
            .materialize_all_columns(
              row_groups, staged.spans, options, stream, cudf::get_current_device_resource_ref())
            .tbl->num_rows() == 200764);
  }
}

TEST_CASE("column_chunk_range_cache matches column_chunk_ranges",
          "[scan][parquet][column_chunk_ranges]")
{
  auto const dir       = fresh_tmp_dir("chunk_range_cache");
  auto [db_owner, con] = sirius::make_test_db_and_connection();
  // Two files with different string lengths, so their column chunk offsets differ.
  std::vector<std::shared_ptr<cudf::io::parquet::FileMetaData const>> metadata;
  for (int const scale : {1, 1000}) {
    auto const table = "ranges_" + std::to_string(scale);
    require_ok(con.Query("CREATE TABLE " + table + " AS SELECT i AS x, i * 2 AS y, (i * " +
                         std::to_string(scale) + ")::VARCHAR AS z FROM range(10240) t(i)"));
    auto const path = dir / (table + ".parquet");
    require_ok(con.Query("COPY " + table + " TO '" + path.string() +
                         "' (FORMAT PARQUET, ROW_GROUP_SIZE 2048)"));
    metadata.push_back(
      std::make_shared<cudf::io::parquet::FileMetaData const>(read_metadata(path)));
    REQUIRE(metadata.back()->row_groups.size() == 5);
  }
  auto const all_columns = std::make_shared<cudf::io::parquet_reader_options const>(
    cudf::io::parquet_reader_options::builder().build());
  auto const two_columns = std::make_shared<cudf::io::parquet_reader_options const>(
    cudf::io::parquet_reader_options::builder().column_names({"z", "x"}).build());
  std::vector<std::vector<cudf::size_type>> const subsets{{0, 1}, {2}, {3, 4}, {}, {0, 2, 4}};

  sirius::op::scan::column_chunk_range_cache cache;
  auto const check = [&](auto const& file, auto const& options, auto const& row_groups) {
    auto const expected = sirius::op::scan::column_chunk_ranges(*file, *options, row_groups);
    auto const actual   = cache.ranges(file, options, row_groups);
    REQUIRE(actual.size() == expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
      CHECK(actual[i].offset() == expected[i].offset());
      CHECK(actual[i].size() == expected[i].size());
    }
  };
  // Options outermost, so the cache also sees a change of file alone.
  for (auto const& options : {all_columns, two_columns}) {
    for (auto const& file : metadata) {
      for (auto const& row_groups : subsets) {
        check(file, options, row_groups);
      }
    }
  }
  cache.clear();
  check(metadata.front(), all_columns, subsets.front());
}

namespace {
using namespace std::chrono_literals;
namespace scan    = sirius::op::scan;
using setup_fault = sirius::test::held_bulk_io::setup_fault;

struct bulk_fixture {
  sirius::test::scratch_dir dir{"bulk_fetch"};
  rmm::cuda_stream stream;
  cudf::io::parquet_reader_options options = cudf::io::parquet_reader_options::builder().build();
  std::shared_ptr<sirius::test::held_bulk_io> io;
  sirius::test::bulk_target_resource resource;
  std::vector<scan::parquet_source> bulk, general;
  std::vector<std::vector<cudf::io::text::byte_range_info>> ranges;

  explicit bulk_fixture(std::size_t n, setup_fault fault = setup_fault::none)
    : io(std::make_shared<sirius::test::held_bulk_io>(fault)),
      resource(cudf::get_current_device_resource_ref(), *io)
  {
    auto [db, con] = sirius::make_test_db_and_connection();
    auto plain     = std::make_shared<sirius::test::tracking_local_ioctx>(false);
    require_ok(con.Query("SET threads=1"));
    for (std::size_t i = 0; i < n; ++i) {
      auto path = dir.file(std::to_string(i) + ".parquet");
      auto id   = std::to_string(i * 10000);
      require_ok(con.Query("COPY (SELECT (" + id + "+i)::INTEGER AS a, (-" + id +
                           "-2*i-1)::INTEGER AS b FROM range(4097) t(i)) TO " +
                           sirius::test::sql_literal(path) +
                           " (FORMAT PARQUET, ROW_GROUP_SIZE 2048)"));
      auto meta = std::make_shared<cudf::io::parquet::FileMetaData const>(read_metadata(path));
      cudf::io::parquet::experimental::hybrid_scan_reader reader(*meta, options);
      auto groups = reader.all_row_groups(options);
      REQUIRE(groups.size() >= 2);
      auto object = io->open_io_object(path);
      bulk.push_back({std::make_shared<cucascade::io::datasource>(io, object), meta, groups});
      general.push_back({std::make_shared<cucascade::io::datasource>(plain, object), meta, groups});
      ranges.push_back(scan::column_chunk_ranges(*meta, options, groups));
    }
    REQUIRE(scan::prefers_bulk_materialize(bulk, options));
    REQUIRE_FALSE(scan::prefers_bulk_materialize(general, options));
  }
};

struct bulk_run {
  bulk_fixture& fixture;
  std::future<std::unique_ptr<cudf::table>> result;
  explicit bulk_run(bulk_fixture& f, bool supplied = true)
    : fixture(f), result(std::async(std::launch::async, [&f, supplied] {
        using ranges_view = std::span<std::vector<cudf::io::text::byte_range_info> const>;
        return scan::materialize_parquet(f.bulk,
                                         f.options,
                                         supplied ? ranges_view{f.ranges} : ranges_view{},
                                         f.stream,
                                         rmm::device_async_resource_ref{f.resource});
      }))
  {
  }
  // Runs before the async future joins, including on REQUIRE/unwind.
  ~bulk_run() { fixture.io->open(); }
};

void check_bulk_answer(bulk_fixture& f, bulk_run& run)
{
  f.io->open();
  REQUIRE(run.result.wait_for(15s) == std::future_status::ready);
  auto actual = run.result.get();
  REQUIRE(actual);
  auto expected = scan::materialize_parquet(
    f.general, f.options, {}, f.stream, cudf::get_current_device_resource_ref());
  REQUIRE(expected);
  REQUIRE(expected->num_rows() == static_cast<cudf::size_type>(4097 * f.general.size()));
  REQUIRE(expected->num_columns() == 2);
  CHECK(sirius::test::expect_tables_equivalent_impl(actual->view(), expected->view(), f.stream));
}

struct short_counts {
  std::size_t got, requested;
  std::string path;

  std::string message() const
  {
    return "Parquet column data: read " + std::to_string(got) + " of " + std::to_string(requested) +
           " requested bytes from " + path;
  }
};

void check_short_error(bulk_run& run, short_counts const& expected)
{
  namespace transparent = sirius::transparent;
  try {
    std::ignore = run.result.get();
    FAIL("an inexact read must throw classified_execution_error");
  } catch (transparent::classified_execution_error const& e) {
    CHECK(e.cause == transparent::late_failure_cause::reader_io);
    CHECK(std::string{e.what()} == expected.message());
  }
}

// Shorten the logical extent, not the Parquet file the test backend reads from.
// Only the last chunk is affected: either its last byte or the entire chunk is missing.
short_counts shorten_last_chunk(bulk_fixture& f, std::size_t file, bool whole_chunk)
{
  auto const& ranges = f.ranges.at(file);
  REQUIRE_FALSE(ranges.empty());
  auto const last =
    std::max_element(ranges.begin(), ranges.end(), [](auto const& a, auto const& b) {
      return a.offset() < b.offset();
    });
  REQUIRE(last->size() > 1);
  std::size_t total = 0;
  for (auto it = ranges.begin(); it != ranges.end(); ++it) {
    if (it != last) { REQUIRE(it->offset() + it->size() <= last->offset()); }
    total += it->size();
  }
  std::size_t const missing = whole_chunk ? last->size() : 1;
  auto const& full          = f.bulk.at(file).datasource->get_io_object();
  REQUIRE(last->offset() + last->size() <= full.size());
  auto shorter =
    std::make_shared<bulk_object>(full.object_path(), last->offset() + last->size() - missing);
  f.io->back_short_object_with(full.shared_from_this());
  f.bulk[file].datasource = std::make_shared<cucascade::io::datasource>(f.io, std::move(shorter));
  return {total - missing, total, full.object_path()};
}

void check_short_file(bool whole_chunk)
{
  bulk_fixture f(1);
  auto const expected = shorten_last_chunk(f, 0, whole_chunk);
  bulk_run run(f);
  REQUIRE(f.io->wait_issued(1, 10s) == 1);
  REQUIRE(f.io->completion_bytes(0) == expected.got);
  f.io->release(0);
  REQUIRE(run.result.wait_for(10s) == std::future_status::ready);
  check_short_error(run, expected);
}
}  // namespace

TEST_CASE("bulk fetch reads one file with one call", "[scan][bulk_fetch]")
{
  bulk_fixture f(1);
  bulk_run run(f);
  REQUIRE(f.io->wait_issued(1, 10s) == 1);
  check_bulk_answer(f, run);
  CHECK(f.io->sample().calls == 1);
}

TEST_CASE("bulk fetch preserves ordered Parquet values with supplied or derived ranges",
          "[scan][bulk_fetch][bulk_exact_length]")
{
  auto supplied = GENERATE(false, true);
  bulk_fixture f(2);
  bulk_run run(f, supplied);
  REQUIRE(f.io->wait_issued(1, 10s) >= 1);
  REQUIRE(f.io->wait_issued(2, 2s) == 2);
  f.io->release(1);
  f.io->release(0);
  check_bulk_answer(f, run);
  CHECK(f.io->sample().calls == 2);
}

TEST_CASE("bulk fetch issues the initial window before the first completion", "[scan][bulk_fetch]")
{
  auto n = GENERATE(2u, 32u);
  bulk_fixture f(n);
  bulk_run run(f);
  REQUIRE(f.io->wait_issued(1, 10s) >= 1);
  auto const issued_while_held = f.io->wait_issued(n, 3s);
  check_bulk_answer(f, run);
  CHECK(issued_while_held == n);
  CHECK(f.io->sample().peak <= 32);
}

TEST_CASE("bulk fetch caps and refills a 33 file split", "[scan][bulk_fetch]")
{
  bulk_fixture f(33);
  bulk_run run(f);
  REQUIRE(f.io->wait_issued(1, 10s) >= 1);
  auto const initial = f.io->wait_issued(32, 3s);
  bool refilled      = false;
  if (initial == 32) {
    // Keep the other 31 held: only a sliding window can admit file 33 now.
    CHECK(f.io->wait_issued(33, 100ms) == 32);
    f.io->release(0);
    refilled = f.io->wait_issued(33, 3s) == 33;
  }
  check_bulk_answer(f, run);
  CHECK(initial == 32);
  CHECK(refilled);
  CHECK(f.io->sample().calls == 33);
  CHECK(f.io->sample().peak <= 32);
}

TEST_CASE("bulk fetch drains the held sibling before propagating a read error",
          "[scan][bulk_fetch]")
{
  bulk_fixture f(2);
  bulk_run run(f);
  REQUIRE(f.io->wait_issued(1, 10s) >= 1);
  auto const issued = f.io->wait_issued(2, 2s);
  f.io->release(0, true);
  if (issued == 2) {
    CHECK(run.result.wait_for(150ms) == std::future_status::timeout);
    auto const held = f.io->sample();
    CHECK(held.sibling_targets > 0);
    CHECK(held.sibling_releases == 0);
    f.io->release(1);
  }
  f.io->open();
  REQUIRE(run.result.wait_for(10s) == std::future_status::ready);
  CHECK_THROWS_MATCHES(run.result.get(),
                       sirius::test::first_file_error,
                       Catch::Matchers::Message("first file read failed"));
  auto const done = f.io->sample();
  CHECK_FALSE(done.early_release);
  CHECK(done.sibling_releases == done.sibling_targets);
  CHECK(issued == 2);
}

TEST_CASE("bulk fetch preserves an earlier read error over a later setup error",
          "[scan][bulk_fetch]")
{
  bulk_fixture f(2, setup_fault::after_failed_read);
  bulk_run run(f);
  REQUIRE(run.result.wait_for(10s) == std::future_status::ready);
  CHECK_THROWS_MATCHES(run.result.get(),
                       sirius::test::first_file_error,
                       Catch::Matchers::Message("first file read failed"));
  CHECK(f.io->sample().calls == 1);
  CHECK(f.io->sample().setup_fault);
}

TEST_CASE("bulk fetch rejects a chunk crossing EOF", "[scan][bulk_fetch][bulk_exact_length]")
{
  check_short_file(false);
}

TEST_CASE("bulk fetch rejects a positive chunk starting at EOF",
          "[scan][bulk_fetch][bulk_exact_length]")
{
  check_short_file(true);
}

TEST_CASE("bulk fetch settles the last sibling before reporting a short middle file",
          "[scan][bulk_fetch][bulk_exact_length]")
{
  bulk_fixture f(3);
  auto const expected = shorten_last_chunk(f, 1, false);
  bulk_run run(f);
  REQUIRE(f.io->wait_issued(3, 10s) == 3);
  REQUIRE(f.io->completion_bytes(1) == expected.got);
  f.io->release(0);
  f.io->release(1);
  CHECK(run.result.wait_for(150ms) == std::future_status::timeout);
  auto const held = f.io->sample(2);
  REQUIRE(held.sibling_targets > 0);
  CHECK(held.sibling_releases == 0);
  f.io->release(2);
  REQUIRE(run.result.wait_for(10s) == std::future_status::ready);
  check_short_error(run, expected);
  auto const done = f.io->sample(2);
  CHECK_FALSE(done.early_release);
  CHECK(done.sibling_releases == held.sibling_targets);
}

TEST_CASE("bulk fetch reports an earlier short completion over a later setup failure",
          "[scan][bulk_fetch][bulk_exact_length]")
{
  bulk_fixture f(2, setup_fault::after_successful_read);
  auto const expected = shorten_last_chunk(f, 0, true);
  bulk_run run(f);
  REQUIRE(run.result.wait_for(10s) == std::future_status::ready);
  REQUIRE(f.io->sample().setup_fault);
  REQUIRE(f.io->sample().calls == 1);
  REQUIRE(f.io->completion_bytes(0) == expected.got);
  check_short_error(run, expected);
}

TEST_CASE("bulk fetch preserves the setup failure after an exact completion",
          "[scan][bulk_fetch][bulk_exact_length]")
{
  bulk_fixture f(2, setup_fault::after_successful_read);
  std::size_t expected = 0;
  for (auto const& r : f.ranges.front()) {
    expected += r.size();
  }
  REQUIRE(expected > 0);
  bulk_run run(f);
  REQUIRE(run.result.wait_for(10s) == std::future_status::ready);
  REQUIRE(f.io->sample().setup_fault);
  REQUIRE(f.io->sample().calls == 1);
  REQUIRE(f.io->completion_bytes(0) == expected);
  CHECK_THROWS_MATCHES(run.result.get(),
                       sirius::test::next_file_error,
                       Catch::Matchers::Message("next file allocation failed"));
}

TEST_CASE("bulk fetch prefers a terminal sibling error over an earlier short completion",
          "[scan][bulk_fetch][bulk_exact_length]")
{
  bulk_fixture f(2);
  auto const expected = shorten_last_chunk(f, 0, false);
  bulk_run run(f);
  REQUIRE(f.io->wait_issued(2, 10s) == 2);
  REQUIRE(f.io->completion_bytes(0) == expected.got);
  f.io->release(0);
  CHECK(run.result.wait_for(150ms) == std::future_status::timeout);
  auto const held = f.io->sample();
  REQUIRE(held.sibling_targets > 0);
  CHECK(held.sibling_releases == 0);
  CHECK_FALSE(held.early_release);

  std::string const message = "later bulk read lost its CUDA context";
  f.io->release(
    1, std::make_exception_ptr(cucascade::cuda_status_error(cudaErrorIllegalAddress, message)));
  REQUIRE(run.result.wait_for(10s) == std::future_status::ready);
  try {
    std::ignore = run.result.get();
    FAIL("the terminal sibling error was not propagated");
  } catch (cucascade::cuda_status_error const& e) {
    CHECK(e.error_code() == cudaErrorIllegalAddress);
    CHECK(std::string{e.what()} == message);
  }
  auto const done = f.io->sample();
  CHECK_FALSE(done.early_release);
  CHECK(done.sibling_releases == held.sibling_targets);
}
