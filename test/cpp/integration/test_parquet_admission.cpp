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

/**
 * @file test_parquet_admission.cpp
 * @brief GPU admission over real Parquet files: footer statistics, the copied plan's bind data,
 *        the scan's admission hint and the admitted GPU count.
 *
 * The files are written by test/cpp/integration/data/generate_parquet_admission_fixtures.py, which
 * describes them. Each has 100 rows in two row groups, with the columns `id INT64`, `note` and
 * `tag STRING`: `note` is a 100-byte string, or a one-byte BYTE_ARRAY DECIMAL in
 * `note_decimal.parquet`, and `tag` is an 8-byte string.
 */

#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_operator_type.hpp"
#include "planner/gpu_admission.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "sirius_config.hpp"
#include "sirius_context.hpp"
#include "transparent/parquet_footer_statistics.hpp"
#include "transparent/sirius_optimizer_extension.hpp"
#include "utils/gpu_execution_fixture.hpp"
#include "utils/log_test_utils.hpp"
#include "utils/parquet_fixture_utils.hpp"
#include "utils/sirius_test_env.hpp"
#include "utils/transparent_execution_test_utils.hpp"

#include <catch.hpp>
#include <duckdb.hpp>  // IWYU pragma: keep
#include <duckdb/common/multi_file/multi_file_states.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/planner.hpp>

// <linux/fs.h>, which sirius_context.hpp reaches through liburing, defines BLOCK_SIZE as a macro,
// and the Parquet reader's headers declare a constant of that name.
#undef BLOCK_SIZE
#include <parquet_reader.hpp>
#include <parquet_types.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {

using sirius::op::sirius_physical_operator;
using sirius::op::SiriusPhysicalOperatorType;
using sirius::op::scan::sirius_gpu_scan_operator;
using sirius::transparent::string_size;

constexpr uint64_t k_file_rows  = 100;
constexpr uint64_t k_group_rows = 50;
constexpr uint64_t k_note_bytes = 100;
constexpr uint64_t k_tag_bytes  = 8;
constexpr uint64_t k_avg_var    = 32;

std::string fixture(std::string const& name)
{
  return (std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test" / "cpp" / "integration" / "data" /
          "parquet_admission" / name)
    .string();
}

/// `read_parquet` over @p names, in that order.
std::string scan_of(std::vector<std::string> const& names)
{
  std::string list;
  for (auto const& name : names) {
    if (!list.empty()) { list += ", "; }
    list += sirius::test::sql_literal(fixture(name));
  }
  return "read_parquet([" + list + "])";
}

/// The `note` value of the rows whose id ends in 7.
std::string note_seven() { return "0007" + std::string(96, 'x'); }

duckdb::LogicalGet const* parquet_get(duckdb::LogicalOperator const& plan)
{
  if (plan.type == duckdb::LogicalOperatorType::LOGICAL_GET) {
    auto const& get = plan.Cast<duckdb::LogicalGet>();
    if (get.function.GetName().GetIdentifierName() == "read_parquet") { return &get; }
  }
  for (auto const& child : plan.children) {
    if (auto const* get = parquet_get(*child)) { return get; }
  }
  return nullptr;
}

sirius_gpu_scan_operator* gpu_scan_of(sirius_physical_operator* node)
{
  if (node == nullptr) { return nullptr; }
  if (node->type == SiriusPhysicalOperatorType::GPU_SCAN) {
    return dynamic_cast<sirius_gpu_scan_operator*>(node);
  }
  for (auto& child : node->children) {
    if (auto* scan = gpu_scan_of(child.get())) { return scan; }
  }
  return nullptr;
}

/// A query planned the way a statement is: from a copy of the optimized plan.
struct planned_scan {
  duckdb::unique_ptr<sirius_physical_operator> plan;
  sirius_gpu_scan_operator* scan = nullptr;
  /// What the copy's bind data answers, by the scan's bound column name.
  std::optional<std::size_t> footer_rows;
  std::map<std::string, string_size> footer_sizes;
};

/// A one-GPU Sirius database with GPU admission sizing queries at @p bytes_per_gpu.
struct parquet_admission_fixture {
  parquet_admission_fixture()
  {
    auto const config = std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test" / "cpp" / "config" /
                        "data" / "minimal.yaml";
    db    = sirius::test::open_sirius_db(nullptr, config);
    con   = std::make_unique<duckdb::Connection>(*db);
    state = sirius::test::get_registered_sirius_context(*con);
    REQUIRE(state != nullptr);
    // On one GPU the scan facts are collected only while DEBUG logging is on.
    debug_log = std::make_unique<sirius::test::scoped_recording_log_sink>("debug");
  }

  [[nodiscard]] sirius::operator_params target(uint64_t bytes_per_gpu)
  {
    state->get_config().get_operator_params().avg_variable_column_bytes = k_avg_var;
    state->get_config().get_operator_params().admission_bytes_per_gpu   = bytes_per_gpu;
    return state->get_config().get_operator_params();
  }

  planned_scan plan(std::string const& query)
  {
    auto& context = *con->context;
    planned_scan result;
    con->BeginTransaction();
    try {
      duckdb::Parser parser(context);
      parser.ParseQuery(query);
      REQUIRE(parser.statements.size() == 1);
      duckdb::Planner planner(context);
      planner.CreatePlan(std::move(parser.statements[0]));
      REQUIRE(planner.plan);
      // The footer statistics pass runs from Sirius's pre-optimizer hook.
      duckdb::Optimizer optimizer(*planner.binder, context);
      auto optimized = optimizer.Optimize(std::move(planner.plan));
      if (auto connection_state = duckdb::get_sirius_connection_state(context)) {
        connection_state->clear_captured_plan();
      }

      auto copy            = sirius::transparent::copy_logical_plan(*optimized, context);
      auto const* original = parquet_get(*optimized);
      auto const* copied   = parquet_get(*copy);
      REQUIRE(original != nullptr);
      REQUIRE(copied != nullptr);
      auto const* bind = dynamic_cast<duckdb::MultiFileBindData const*>(copied->bind_data.get());
      REQUIRE(bind != nullptr);
      REQUIRE(copied->bind_data.get() != original->bind_data.get());
      auto const function = copied->function.GetName().GetIdentifierName();
      result.footer_rows =
        sirius::transparent::parquet_scan_row_count(function, copied->bind_data.get());
      auto const sizes =
        sirius::transparent::parquet_scan_string_sizes(function, copied->bind_data.get());
      for (std::size_t i = 0; i < sizes.size() && i < bind->names.size(); ++i) {
        result.footer_sizes[bind->names[i].GetIdentifierName()] = sizes[i];
      }

      sirius::planner::sirius_physical_plan_generator generator(context);
      result.plan = generator.create_plan(std::move(copy));
      con->Commit();
    } catch (...) {
      con->Rollback();
      throw;
    }
    result.scan = gpu_scan_of(result.plan.get());
    REQUIRE(result.scan != nullptr);
    return result;
  }

  std::unique_ptr<duckdb::DuckDB> db;
  std::unique_ptr<duckdb::Connection> con;
  duckdb::shared_ptr<duckdb::SiriusContext> state;
  std::unique_ptr<sirius::test::scoped_recording_log_sink> debug_log;
};

const std::vector<int> k_four_gpus{0, 1, 2, 3};

/// The hint's width for the one VARCHAR output column of @p scan.
std::optional<uint64_t> string_output_width(sirius_gpu_scan_operator const& scan)
{
  auto const& hint = scan.admission_hint();
  REQUIRE(hint.column_widths.size() == scan.types.size());
  std::optional<uint64_t> width;
  std::size_t strings = 0;
  for (std::size_t i = 0; i < scan.types.size(); ++i) {
    if (scan.types[i].is_varchar()) {
      ++strings;
      width = hint.column_widths[i];
    } else {
      CHECK_FALSE(hint.column_widths[i].has_value());
    }
  }
  REQUIRE(strings == 1);
  return width;
}

}  // namespace

TEST_CASE("Parquet admission fixtures have the encoding and footer metadata the tests rely on",
          "[gpu_admission][parquet_admission][isolated_context]")
{
  using duckdb_parquet::ConvertedType;
  using duckdb_parquet::Encoding;
  using duckdb_parquet::Type;
  parquet_admission_fixture f;
  struct expected {
    char const* file;
    bool decimal;
    bool sized[2];
  };
  f.con->BeginTransaction();
  for (auto const& [file, decimal, sized] :
       {expected{"strings_sized.parquet", false, {true, true}},
        expected{"strings_partial.parquet", false, {true, false}},
        expected{"strings_unsized.parquet", false, {false, false}},
        expected{"note_decimal.parquet", true, {true, true}}}) {
    INFO(file);
    auto& context = *f.con->context;
    duckdb::ParquetReader reader(
      context, duckdb::OpenFileInfo(fixture(file)), duckdb::ParquetOptions(context));
    auto const* metadata = reader.GetFileMetadata();
    REQUIRE(metadata != nullptr);
    REQUIRE(static_cast<uint64_t>(metadata->num_rows) == k_file_rows);
    REQUIRE(metadata->row_groups.size() == 2);

    // Schema: the root, then id, note, tag. `note` is a byte array either way.
    REQUIRE(metadata->schema.size() == 4);
    auto const& note = metadata->schema[2];
    CHECK(note.name == "note");
    CHECK(note.type == Type::BYTE_ARRAY);
    REQUIRE(note.__isset.converted_type);
    CHECK(note.converted_type == (decimal ? ConvertedType::DECIMAL : ConvertedType::UTF8));
    if (decimal) {
      CHECK(note.precision == 38);
      CHECK(note.scale == 0);
    }
    CHECK(metadata->schema[3].converted_type == ConvertedType::UTF8);
    REQUIRE(reader.columns.size() == 3);
    CHECK(reader.columns[1].type == (decimal
                                       ? duckdb::LogicalType::DECIMAL(38, 0)
                                       : duckdb::LogicalType{duckdb::LogicalTypeId::VARCHAR}));

    // The decoded size differs from the plain-encoded one, which adds a 4-byte length per value.
    auto const note_group_bytes = k_group_rows * (decimal ? 1 : k_note_bytes);
    for (std::size_t group = 0; group < 2; ++group) {
      auto const& row_group = metadata->row_groups[group];
      REQUIRE(static_cast<uint64_t>(row_group.num_rows) == k_group_rows);
      REQUIRE(row_group.columns.size() == 3);
      for (std::size_t column : {std::size_t{1}, std::size_t{2}}) {
        auto const& meta = row_group.columns[column].meta_data;
        CHECK(meta.type == Type::BYTE_ARRAY);
        REQUIRE(meta.encodings.size() == 1);
        CHECK(meta.encodings[0] == Encoding::PLAIN);
        CHECK(meta.codec == duckdb_parquet::CompressionCodec::UNCOMPRESSED);
        CHECK(meta.path_in_schema.size() == 1);
        CHECK(static_cast<uint64_t>(meta.num_values) == k_group_rows);
        auto const bytes = column == 1 ? note_group_bytes : k_group_rows * k_tag_bytes;
        CHECK(static_cast<uint64_t>(meta.total_uncompressed_size) > bytes + 4 * k_group_rows);
        REQUIRE(meta.__isset.size_statistics == sized[group]);
        if (sized[group]) {
          REQUIRE(meta.size_statistics.__isset.unencoded_byte_array_data_bytes);
          CHECK(static_cast<uint64_t>(meta.size_statistics.unencoded_byte_array_data_bytes) ==
                bytes);
        }
      }
    }

    // What the footer pass keeps of this file: a size only for a column the file's own reader
    // types as VARCHAR, over the row groups that state one.
    std::vector<duckdb::LogicalType> types;
    for (auto const& column : reader.columns) {
      types.push_back(column.type);
    }
    auto const sizes = sirius::transparent::detail::parquet_string_sizes(*metadata, types);
    REQUIRE(sizes.size() == 3);
    auto const sized_rows = k_group_rows * (uint64_t{sized[0]} + uint64_t{sized[1]});
    CHECK(sizes[0] == string_size{});
    CHECK(sizes[1] ==
          (decimal ? string_size{} : string_size{sized_rows * k_note_bytes, sized_rows}));
    CHECK(sizes[2] == string_size{sized_rows * k_tag_bytes, sized_rows});
  }
  f.con->Rollback();
}

TEST_CASE_METHOD(parquet_admission_fixture,
                 "Parquet admission sizes a reordered projection and a wide filter-only string",
                 "[gpu_admission][parquet_admission][isolated_context]")
{
  auto const params = target(5000);
  // The file's columns are id, note, tag. The output is in another order, and `note` is read
  // only for the filter.
  auto planned = plan("SELECT tag, id FROM " + scan_of({"strings_sized.parquet"}) +
                      " WHERE note = " + sirius::test::sql_literal(note_seven()));
  CHECK(planned.footer_rows == std::optional<std::size_t>{k_file_rows});
  CHECK(planned.footer_sizes["note"] == string_size{k_file_rows * k_note_bytes, k_file_rows});
  CHECK(planned.footer_sizes["tag"] == string_size{k_file_rows * k_tag_bytes, k_file_rows});

  auto const hint = planned.scan->admission_hint();
  CHECK(hint.unfiltered_rows == std::optional<uint64_t>{k_file_rows});
  REQUIRE(planned.scan->types.size() == 2);
  CHECK(string_output_width(*planned.scan) == std::optional<uint64_t>{k_tag_bytes + 4});
  REQUIRE(hint.filter_only_columns.size() == 1);
  CHECK(hint.filter_only_columns[0].type.is_varchar());
  CHECK(hint.filter_only_columns[0].width == std::optional<uint64_t>{k_note_bytes + 4});

  // 100 rows of 12 + 8 + 104 bytes is 12,400 bytes: three GPUs at 5,000 each.
  CHECK(sirius::planner::admitted_gpu_ids(*planned.plan, k_four_gpus, params) ==
        std::vector<int>{0, 1, 2});
  // Without the hint: at most 100 rows of 32 + 8 bytes, which is one GPU.
  planned.scan->set_admission_hint({});
  CHECK(sirius::planner::admitted_gpu_ids(*planned.plan, k_four_gpus, params) ==
        std::vector<int>{0});
}

TEST_CASE_METHOD(parquet_admission_fixture,
                 "Parquet admission keeps measured string bytes under partial size statistics",
                 "[gpu_admission][parquet_admission][isolated_context]")
{
  auto const params = target(10000);
  SECTION("one row group of one file states no size")
  {
    auto planned = plan("SELECT id, note FROM " + scan_of({"strings_partial.parquet"}));
    CHECK(planned.footer_rows == std::optional<std::size_t>{k_file_rows});
    CHECK(planned.footer_sizes["note"] == string_size{k_group_rows * k_note_bytes, k_group_rows});
    // (5,000 measured + 50 offsets of 4 + 50 rows at the 32-byte average) / 100 rows.
    CHECK(string_output_width(*planned.scan) == std::optional<uint64_t>{68});
  }
  SECTION("row groups and files that state no size, in one scan")
  {
    auto planned = plan(
      "SELECT id, note FROM " +
      scan_of({"strings_sized.parquet", "strings_partial.parquet", "strings_unsized.parquet"}));
    CHECK(planned.footer_rows == std::optional<std::size_t>{3 * k_file_rows});
    CHECK(planned.footer_sizes["note"] ==
          string_size{3 * k_group_rows * k_note_bytes, 3 * k_group_rows});
    CHECK(planned.scan->admission_hint().unfiltered_rows ==
          std::optional<uint64_t>{3 * k_file_rows});
    // (15,000 measured + 150 offsets of 4 + 150 rows at the average) / 300 rows.
    auto const width = sirius::planner::blended_string_width(
      3 * k_group_rows * k_note_bytes, 3 * k_group_rows, 3 * k_file_rows, k_avg_var);
    REQUIRE(width == std::optional<uint64_t>{68});
    CHECK(string_output_width(*planned.scan) == width);
    // 300 rows of 8 + 68 bytes is 22,800 bytes: three GPUs at 10,000 each. All at the average
    // would be 12,000 bytes and two GPUs; all at the measured 104 bytes would be four.
    CHECK(sirius::planner::admitted_gpu_ids(*planned.plan, k_four_gpus, params) ==
          std::vector<int>{0, 1, 2});
  }
  SECTION("no file states a size")
  {
    auto planned = plan("SELECT id, note FROM " + scan_of({"strings_unsized.parquet"}));
    CHECK(planned.footer_rows == std::optional<std::size_t>{k_file_rows});
    CHECK(planned.footer_sizes.empty());
    CHECK_FALSE(string_output_width(*planned.scan).has_value());
  }
}

TEST_CASE_METHOD(parquet_admission_fixture,
                 "Parquet admission takes string bytes only from the files that hold a VARCHAR",
                 "[gpu_admission][parquet_admission][isolated_context]")
{
  auto const params = target(13000);
  // The scan binds `note` from the first file, as a VARCHAR. The second file's `note` is a
  // BYTE_ARRAY DECIMAL(38, 0) with the same kind of size statistics.
  auto planned =
    plan("SELECT id, note FROM " + scan_of({"strings_sized.parquet", "note_decimal.parquet"}));

  // Both files' rows are in the scan total ...
  CHECK(planned.footer_rows == std::optional<std::size_t>{2 * k_file_rows});
  CHECK(planned.scan->admission_hint().unfiltered_rows == std::optional<uint64_t>{2 * k_file_rows});
  // ... but only the VARCHAR file's bytes and rows are known for `note`. `tag` is a string in
  // both files.
  CHECK(planned.footer_sizes["note"] == string_size{k_file_rows * k_note_bytes, k_file_rows});
  CHECK(planned.footer_sizes["tag"] == string_size{2 * k_file_rows * k_tag_bytes, 2 * k_file_rows});

  // The decimal file's rows cost the average: (10,000 + 100 * 4 + 100 * 32) / 200 rows. Counting
  // its 100 one-byte values as string bytes would give 55.
  CHECK(string_output_width(*planned.scan) == std::optional<uint64_t>{68});
  // 200 rows of 8 + 68 bytes is 15,200 bytes: two GPUs at 13,000 each. At 55 bytes it would be
  // 12,600 bytes and one GPU.
  CHECK(sirius::planner::admitted_gpu_ids(*planned.plan, k_four_gpus, params) ==
        std::vector<int>{0, 1});

  SECTION("a scan that binds the column as a DECIMAL has no string width")
  {
    auto decimal = plan("SELECT id, note FROM " + scan_of({"note_decimal.parquet"}));
    CHECK(decimal.footer_rows == std::optional<std::size_t>{k_file_rows});
    CHECK(decimal.footer_sizes["note"] == string_size{});
    REQUIRE(decimal.scan->types.size() == 2);
    for (auto const& width : decimal.scan->admission_hint().column_widths) {
      CHECK_FALSE(width.has_value());
    }
  }
}

TEST_CASE("admission picks the GPU count of a Parquet query from its footers and the results match",
          "[gpu_admission][parquet_admission][multi_gpu][isolated_context]")
{
  if (!sirius::test::has_gpus(2)) SKIP("Requires two visible GPUs");
  sirius::test::scratch_dir scratch{"parquet_admission_2gpu"};
  {
    std::ofstream config(scratch.path() / "2gpu.yaml");
    config << R"(sirius:
  topology:
    num_gpus: 2
  memory:
    gpu:
      usage_limit_fraction: 0.2
    host:
      capacity_bytes: 32000000000
      initial_number_pools: 2
      pool_size: 128
      block_size: 1048576
)";
  }
  auto db = sirius::test::open_sirius_db(nullptr, scratch.path() / "2gpu.yaml");
  duckdb::Connection con(*db);
  auto run = [&](std::string const& sql) {
    auto result = con.Query(sql);
    if (result->HasError()) UNSCOPED_INFO(result->GetError());
    REQUIRE_FALSE(result->HasError());
    return result;
  };
  run("SET gpu_execution=true");
  run("SET enable_duckdb_fallback=false");

  // The scan is estimated at 100 rows of 12 + 8 + 104 bytes, 12,400 bytes, and only because its
  // footers state the width of `note`, which it reads for the filter alone. At the 32-byte
  // average it would be at most 4,000 bytes.
  auto const query = "SELECT tag, id FROM " + scan_of({"strings_sized.parquet"}) +
                     " WHERE note = " + sirius::test::sql_literal(note_seven()) + " ORDER BY id";
  std::vector<std::vector<std::string>> expected;
  for (int id = 7; id < 100; id += 10) {
    expected.push_back({"tag000" + std::to_string(id / 10) + "7", std::to_string(id)});
  }

  struct outcome {
    uint64_t bytes_per_gpu;
    /// The GPUs the estimate calls for; nullopt when the setting is off and nothing is estimated.
    std::optional<int> estimated;
    std::string allocated;
  };
  for (auto const& [bytes_per_gpu, estimated, allocated] :
       {outcome{0, std::nullopt, "query allocated 2 GPU(s): [0, 1]"},
        outcome{9000, 2, "query allocated 2 GPU(s): [0, 1]"},
        outcome{13000, 1, "query allocated 1 GPU(s): [0]"}}) {
    INFO("admission_bytes_per_gpu=" << bytes_per_gpu);
    run("SET admission_bytes_per_gpu=" + std::to_string(bytes_per_gpu));
    std::vector<std::string> estimates;
    std::vector<std::string> allocations;
    auto const before = sirius::test::get_transparent_execution_stats(con);
    duckdb::unique_ptr<duckdb::QueryResult> gpu;
    {
      sirius::test::scoped_recording_log_sink logs{"info"};
      gpu = run(query);
      for (auto const& record : logs.records()) {
        if (record.message.find("[gpu_alloc] estimated") != std::string::npos) {
          estimates.push_back(record.message);
        } else if (record.message.find("[gpu_alloc] query allocated") != std::string::npos) {
          allocations.push_back(record.message);
        }
      }
    }
    sirius::test::require_transparent_execution_delta(
      before, sirius::test::get_transparent_execution_stats(con), 1, 0, 1, 0);

    REQUIRE(allocations.size() == 1);
    CHECK(allocations[0].find(allocated) != std::string::npos);
    if (estimated) {
      REQUIRE(estimates.size() == 1);
      INFO(estimates[0]);
      CHECK(estimates[0].find("over 1 scan(s) -> " + std::to_string(*estimated) + " of 2 GPU(s)") !=
            std::string::npos);
    } else {
      CHECK(estimates.empty());
    }
    CHECK(sirius::test::collect_rows(*gpu, /*sort=*/false) == expected);
  }

  run("SET gpu_execution=false");
  CHECK(sirius::test::collect_rows(*run(query), /*sort=*/false) == expected);
}
