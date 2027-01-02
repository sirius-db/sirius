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

#include "../operator/operator_test_utils.hpp"
#include "c_api/prepare_internal.hpp"
#include "cudf/parquet_metadata_compat.hpp"
#include "planner/bound_parquet_scan.hpp"

#include <cudf/io/experimental/hybrid_scan.hpp>
#include <cudf/io/parquet.hpp>

#include <catch.hpp>
#include <io/parquet_helpers.hpp>
#include <op/scan/field_id_mapping.hpp>
#include <op/scan/parquet_metadata.hpp>
#include <op/scan/table_scan/parquet_physical_profile.hpp>
#include <scan_manager/sirius_scan_manager.hpp>
#include <sirius_context.hpp>
#include <utils/bound_projection_fixture.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/host_allocation_fault.hpp>
#include <utils/parquet_fixture_utils.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <numeric>
#include <set>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace {
using namespace sirius::op::scan;
namespace pq = cudf::io::parquet;
std::filesystem::path corpus()
{
  if (auto path = std::getenv("SIRIUS_PARQUET_PROFILE_FIXTURES")) {
    REQUIRE(std::filesystem::exists(std::filesystem::path(path) / "int-SNAPPY-PLAIN.parquet"));
    return path;
  }
  // CI regenerates from the checked-in recipe; local evidence can reuse an
  // explicit fixture directory without making the tests depend on .ssw.
  static sirius::test::scratch_dir generated("parquet_profile_corpus");
  static bool const ready = [] {
    auto quote = [](std::string const& value) {
      std::string result = "'";
      for (char c : value)
        result += c == '\'' ? "'\\''" : std::string(1, c);
      return result + "'";
    };
    auto script = std::filesystem::path(SIRIUS_PROJECT_ROOT) /
                  "test/cpp/scan/data/physical_profile/generate.py";
    auto command =
      "python3 -B " + quote(script.string()) + " --output " + quote(generated.path().string());
    REQUIRE(std::system(command.c_str()) == 0);
    return true;
  }();
  (void)ready;
  return generated.path();
}
struct footer_fixture {
  pq::FileMetaData metadata;
  parquet_encryption_evidence encryption;
  bound_table_scan contract;
  effective_reader_projection projection;
  std::vector<std::size_t> retained;
  explicit footer_fixture(std::string const& file = "int-SNAPPY-PLAIN.parquet")
  {
    auto source  = cudf::io::datasource::create((corpus() / file).string());
    auto bytes   = fetch_plaintext_parquet_footer(*source, 73, file);
    encryption   = inspect_parquet_encryption({bytes->data(), bytes->size()});
    auto options = cudf::io::parquet_reader_options::builder().build();
    pq::experimental::hybrid_scan_reader reader(
      cudf::host_span<uint8_t const>(bytes->data(), bytes->size()), options);
    metadata    = sirius::cudf_compat::parquet_metadata_value(reader.parquet_metadata());
    auto schema = sirius::io::parquet_helpers::extract_schema(metadata);
    projection.names.assign(schema.names.begin(), schema.names.end());
    projection.bound_types.assign(schema.types.begin(), schema.types.end());
    for (std::size_t i = 0; i < projection.names.size(); ++i)
      projection.projected.push_back(i);
    retained.resize(metadata.row_groups.size());
    std::iota(retained.begin(), retained.end(), 0);
    contract.contract_id = 73;
    contract.profiles    = std::make_shared<physical_profile_table>();
  }
  physical_profile_result check(leaf_set semantic = {true})
  {
    return check_parquet_split_profile(
      metadata, encryption, contract, projection, retained, semantic);
  }
};

pq::FileMetaData one_group_footer(std::initializer_list<std::pair<std::string, pq::Type>> leaves,
                                  std::string const& struct_name = {})
{
  pq::FileMetaData meta{};
  meta.num_rows     = 1;
  auto& group       = meta.row_groups.emplace_back();
  group.num_rows    = 1;
  auto& root        = meta.schema.emplace_back();
  root.name         = "schema";
  root.type         = pq::Type::UNDEFINED;
  root.num_children = struct_name.empty() ? leaves.size() : 1;
  if (!struct_name.empty()) {
    auto& node           = meta.schema.emplace_back();
    node.name            = struct_name;
    node.type            = pq::Type::UNDEFINED;
    node.repetition_type = pq::FieldRepetitionType::OPTIONAL;
    node.num_children    = leaves.size();
  }
  for (auto const& [name, type] : leaves) {
    auto& field           = meta.schema.emplace_back();
    field.name            = name;
    field.type            = type;
    field.num_children    = 0;
    field.repetition_type = pq::FieldRepetitionType::OPTIONAL;
    if (type == pq::Type::FIXED_LEN_BYTE_ARRAY) {
      field.type_length       = 17;
      field.converted_type    = pq::ConvertedType::DECIMAL;
      field.decimal_precision = 39;
      field.decimal_scale     = 0;
    }
    auto& chunk               = group.columns.emplace_back();
    chunk.schema_idx          = static_cast<int>(meta.schema.size() - 1);
    chunk.meta_data.type      = type;
    chunk.meta_data.codec     = pq::Compression::UNCOMPRESSED;
    chunk.meta_data.encodings = {pq::Encoding::PLAIN};
    if (!struct_name.empty()) chunk.meta_data.path_in_schema.push_back(struct_name);
    chunk.meta_data.path_in_schema.push_back(name);
  }
  return meta;
}

// These reads all retain one row group. An empty expected set denotes a type refusal,
// never a successful empty read.
void check_root_profile(pq::FileMetaData const& meta,
                        std::string const& name,
                        bool natural_read,
                        std::initializer_list<pq::Type> expected,
                        duckdb::LogicalType const& bound = duckdb::LogicalType::BIGINT)
{
  CAPTURE(name, natural_read);
  bound_table_scan contract;
  contract.contract_id = 73;
  contract.profiles    = std::make_shared<physical_profile_table>();
  effective_reader_projection projection;
  projection.names        = {name};
  projection.bound_types  = {bound};
  projection.projected    = {0};
  projection.natural_read = natural_read;
  std::array<std::size_t, 1> retained{0};
  auto result =
    check_parquet_split_profile(meta, {.complete = true}, contract, projection, retained, {true});
  if (expected.size() == 0) {
    REQUIRE_FALSE(result.approved);
    CHECK(result.reason == verdict_reason::parquet_type_unqualified);
    CHECK(result.type_mismatches == 0);
    CHECK(result.profile == 0);
    CHECK_FALSE(contract.profiles->contains(1));
    return;
  }
  REQUIRE(result.approved);
  REQUIRE(contract.profiles->contains(result.profile));
  CHECK(result.validation.test(static_cast<unsigned>(later_check::profile_per_file)));
  std::multiset<pq::Type> actual;
  for (auto const& column : contract.profiles->get(result.profile).columns) {
    CHECK(column.checked_chunks == 1);
    actual.insert(static_cast<pq::Type>(column.type));
  }
  CHECK(actual == std::multiset<pq::Type>(expected));
}
}  // namespace

TEST_CASE("Parquet column bound as always NULL needs a file that marks it so",
          "[scan][parquet][profile]")
{
  auto meta          = one_group_footer({{"n", pq::Type::INT32}, {"v", pq::Type::INT32}});
  auto& logical_type = meta.schema[1].logical_type;
  CHECK_FALSE(check_always_null_column(meta, "n").approved);
  logical_type = pq::LogicalType{pq::LogicalType::TIME};
  CHECK_FALSE(check_always_null_column(meta, "n").approved);
  logical_type = pq::LogicalType{pq::LogicalType::UNKNOWN};
  CHECK(check_always_null_column(meta, "n").approved);
  CHECK_FALSE(check_always_null_column(meta, "v").approved);
  CHECK_FALSE(check_always_null_column(meta, "missing").approved);
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Parquet prepare checks every bound file and raw field repetition",
                 "[prepare][scan][parquet][profile][integration]")
{
  auto folder = std::filesystem::absolute(corpus()) / "schema_variants" / "prepare-nullability";
  sirius::planner::bound_parquet_scan scan{
    {{(folder / "b.parquet").string(), {}}, {(folder / "a.parquet").string(), {}}},
    {{"id", sirius::logical_type::make(sirius::type_id::BIGINT), false}},
    {0}};
  auto& manager = sirius::test::get_registered_sirius_context(*con)->get_scan_manager();
  using sirius::c_api::verify_parquet_files;
  CHECK_NOTHROW(sirius::planner::validate_bound_parquet_scan(scan));
  CHECK_NOTHROW(verify_parquet_files(scan, manager, SIRIUS_SOURCE_CHECK_AT_OPEN));
  // b.parquet marks id REQUIRED. The check must reach a.parquet to find the mismatch.
  auto first_file = scan;
  first_file.files.resize(1);
  CHECK_NOTHROW(verify_parquet_files(first_file, manager, SIRIUS_SOURCE_CHECK_AT_PREPARE));
  CHECK_THROWS_WITH(verify_parquet_files(scan, manager, SIRIUS_SOURCE_CHECK_AT_PREPARE),
                    Catch::Matchers::ContainsSubstring("footer does not mark it REQUIRED"));
  scan.columns.front().nullable = true;
  CHECK_NOTHROW(verify_parquet_files(scan, manager, SIRIUS_SOURCE_CHECK_AT_PREPARE));
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Parquet declared schema rejects INTEGER for a stored Null logical type",
                 "[scan][parquet][profile][integration]")
{
  sirius::test::scratch_dir scratch("declared_null");
  auto path     = sirius::test::write_bound_projection(scratch, "null");
  auto& manager = sirius::test::get_registered_sirius_context(*con)->get_scan_manager();
  auto source   = manager.create_datasource(path);
  REQUIRE(source);
  auto footer =
    resolve_parquet_metadata(*source, 0, path, cudf::io::parquet_reader_options::builder().build());
  std::array<std::string, 1> names{"n"};
  std::array<duckdb::LogicalType, 1> types{duckdb::LogicalType::INTEGER};
  auto result = check_declared_parquet_schema(
    *footer->file_metadata(), names, types, footer->original_logical_annotations);
  CHECK_FALSE(result.approved);
  CHECK(result.reason == verdict_reason::parquet_type_unqualified);
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Parquet declared roots conflict only with exact nested paths",
                 "[scan][parquet][profile][integration]")
{
  sirius::test::scratch_dir scratch("declared_paths");
  auto& manager = sirius::test::get_registered_sirius_context(*con)->get_scan_manager();
  auto check    = [&](std::string const& kind, std::vector<std::pair<std::string, bool>> cases) {
    auto path   = sirius::test::write_bound_projection(scratch, kind);
    auto source = manager.create_datasource(path);
    REQUIRE(source);
    auto footer = resolve_parquet_metadata(
      *source, 0, path, cudf::io::parquet_reader_options::builder().build());
    std::unordered_set<std::string_view> candidates, expected;
    auto const& meta = *footer->file_metadata();
    for (auto const& [name, ambiguous] : cases) {
      CAPTURE(name);
      std::array<std::string, 1> names{name};
      std::array<duckdb::LogicalType, 1> types{duckdb::LogicalType::BIGINT};
      candidates.insert(name);
      if (ambiguous) expected.insert(name);
      CHECK(sirius::io::parquet_helpers::names_nested_field(meta, name) == ambiguous);
      auto result =
        check_declared_parquet_schema(meta, names, types, footer->original_logical_annotations);
      CHECK(result.approved == !ambiguous);
      CHECK(result.reason ==
            (ambiguous ? verdict_reason::parquet_type_unqualified : verdict_reason::none));
    }
    CHECK(sirius::io::parquet_helpers::nested_field_paths_among(meta, candidates) == expected);
    CHECK(sirius::io::parquet_helpers::nested_field_paths_among(meta, {}).empty());
  };
  check("paths", {{"a.b.c", true}, {"a.d.e", true}, {"xs.list.element", true}, {"A.b.c", false}});
  check("near-paths", {{"ab.c", false}, {"a.b", false}});
}

TEST_CASE("Parquet wide dotted roots are unambiguous unless a nested path matches",
          "[scan][parquet][profile]")
{
  constexpr int width = 4096;
  pq::FileMetaData meta{};
  auto& root        = meta.schema.emplace_back();
  root.name         = "schema";
  root.num_children = width;
  std::vector<std::string> names;
  std::vector<duckdb::LogicalType> types(width, duckdb::LogicalType::BIGINT);
  for (int i = 0; i < width; ++i) {
    meta.schema[0].children_idx.push_back(static_cast<int>(meta.schema.size()));
    auto& field      = meta.schema.emplace_back();
    field.name       = "group." + std::to_string(i);
    field.type       = pq::Type::INT64;
    field.parent_idx = 0;
    names.push_back(field.name);
  }
  auto check    = [&] { return check_declared_parquet_schema(meta, names, types); };
  auto accepted = check();
  REQUIRE(accepted.approved);
  CHECK(accepted.validation.test(static_cast<unsigned>(later_check::schema_per_file)));

  meta.schema[0].children_idx.push_back(width + 1);
  ++meta.schema[0].num_children;
  auto& group        = meta.schema.emplace_back();
  group.name         = "group";
  group.parent_idx   = 0;
  group.num_children = 1;
  group.children_idx.push_back(width + 2);
  auto& child      = meta.schema.emplace_back();
  child.name       = "4095";
  child.type       = pq::Type::INT64;
  child.parent_idx = width + 1;
  auto refused     = check();
  CHECK_FALSE(refused.approved);
  CHECK(refused.reason == verdict_reason::parquet_type_unqualified);
  CHECK_FALSE(refused.validation.test(static_cast<unsigned>(later_check::schema_per_file)));
}

TEST_CASE("Parquet read-name checks distinguish ambiguous paths from near misses",
          "[scan][parquet][profile][parquet_name_guard]")
{
  auto check = [](auto const& meta, std::vector<std::string> names, bool approved) {
    CAPTURE(names);
    auto result = check_parquet_read_names(meta, names);
    CHECK(result.approved == approved);
    CHECK(result.reason ==
          (approved ? verdict_reason::none : verdict_reason::parquet_type_unqualified));
  };
  auto repeated =
    one_group_footer({{"x", pq::Type::INT64}, {"X", pq::Type::INT64}, {"k", pq::Type::INT64}});
  check(repeated, {}, true);
  check(repeated, {"x"}, false);
  check(repeated, {"k"}, false);

  auto nested      = one_group_footer({{"b", pq::Type::INT64}}, "a");
  auto add_literal = [&](std::string name) {
    auto leaf = nested.schema.back();
    leaf.name = std::move(name);
    nested.schema.push_back(std::move(leaf));
    ++nested.schema.front().num_children;
  };
  add_literal("a.b");
  check(nested, {"a.b"}, false);
  std::rotate(nested.schema.begin() + 1, nested.schema.end() - 1, nested.schema.end());
  check(nested, {"a.b"}, false);
  nested.schema[1].name = "A.b";
  add_literal("a.bc");
  check(nested, {"A.b", "a.bc"}, true);
}

TEST_CASE("G1: a known dotted collision survives diagnostic allocation failures",
          "[.][lake_allocation_witness]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());
  REQUIRE(fault::supports_minimum());
  pq::FileMetaData meta{};
  auto field = [&](std::string name, int parent, pq::Type type) {
    auto idx = static_cast<int>(meta.schema.size());
    if (parent >= 0) {
      ++meta.schema[parent].num_children;
      meta.schema[parent].children_idx.push_back(idx);
    }
    auto& f        = meta.schema.emplace_back();
    f.name         = std::move(name);
    f.parent_idx   = parent;
    f.num_children = 0;
    f.type         = type;
    return idx;
  };
  field("root", -1, pq::Type::UNDEFINED);
  field("a.b", 0, pq::Type::INT64);
  auto child                 = field("c", field("a", 0, pq::Type::UNDEFINED), pq::Type::INT64);
  constexpr std::size_t tail = 768;
  field(std::string(tail, 'z'), field("tail", 0, pq::Type::UNDEFINED), pq::Type::INT64);
  std::array<std::string, 1> names{"a.b"};
  std::array<duckdb::LogicalType, 1> types{duckdb::LogicalType::BIGINT};
  auto check = [&] { return check_declared_parquet_schema(meta, names, types); };
  auto bit   = static_cast<unsigned>(later_check::schema_per_file);
  for (bool collide : {false, true}) {
    meta.schema[child].name = collide ? "b" : "c";
    fault control(fault::every_allocation_scope, 1);
    control.at_least(tail);
    bool threw = false;
    physical_profile_result result;
    try {
      result = check();
    } catch (std::bad_alloc const&) {
      threw = true;
    }
    auto matches = control.stop();
    CAPTURE(collide, matches);
    CHECK(control.fired() == !collide);
    CHECK(threw == !collide);
    if (collide) {
      CHECK(matches == 0);
      CHECK_FALSE(result.approved);
      CHECK(result.reason == verdict_reason::parquet_type_unqualified);
      CHECK_FALSE(result.validation.test(bit));
    } else {
      auto approved = check();
      CHECK(approved.approved);
      CHECK(approved.validation.test(bit));
    }
  }
  std::size_t total = 0, preserved = 0;
  for (std::size_t ordinal = 0; ordinal <= total; ++ordinal) {
    physical_profile_result result;
    bool threw = false;
    fault inject(fault::every_allocation_scope, ordinal);
    try {
      result = check();
    } catch (std::bad_alloc const&) {
      threw = true;
    }
    auto count = inject.stop();
    if (!ordinal) total = count;
    CAPTURE(ordinal, total, preserved);
    CHECK(inject.fired() == (ordinal != 0));
    if (threw) {
      CHECK(ordinal != 0);
      CHECK(preserved == 0);
    } else {
      CHECK_FALSE(result.approved);
      CHECK(result.reason == verdict_reason::parquet_type_unqualified);
      CHECK_FALSE(result.validation.test(bit));
      if (ordinal) ++preserved;
    }
  }
  CHECK(preserved > 0);
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "G2: a missing root and a later dotted collision refuse schema qualification",
                 "[scan][parquet][profile][integration]")
{
  sirius::test::scratch_dir scratch("two_refusals");
  auto path   = sirius::test::write_bound_projection(scratch, "dot-first");
  auto& mgr   = sirius::test::get_registered_sirius_context(*con)->get_scan_manager();
  auto source = mgr.create_datasource(path);
  REQUIRE(source);
  auto footer =
    resolve_parquet_metadata(*source, 0, path, cudf::io::parquet_reader_options::builder().build());
  std::array<std::string, 2> names{"absent", "a.b"};
  std::array<duckdb::LogicalType, 2> types{duckdb::LogicalType::BIGINT,
                                           duckdb::LogicalType::BIGINT};
  auto result = check_declared_parquet_schema(
    *footer->file_metadata(), names, types, footer->original_logical_annotations);
  CHECK_FALSE(result.approved);
  CHECK(result.reason == verdict_reason::parquet_type_unqualified);
  CHECK_FALSE(result.validation.test(static_cast<unsigned>(later_check::schema_per_file)));
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Parquet footer cache shares one artifact across pandas index settings",
                 "[scan][parquet][profile][integration]")
{
  sirius::test::scratch_dir scratch("pandas_footer");
  auto path     = sirius::test::write_bound_projection(scratch, "pandas");
  auto& manager = sirius::test::get_registered_sirius_context(*con)->get_scan_manager();
  auto source   = manager.create_datasource(path);
  REQUIRE(source);
  auto options = cudf::io::parquet_reader_options::builder().build();
  REQUIRE(options.is_enabled_use_pandas_metadata());
  bool hit   = true;
  auto first = resolve_parquet_metadata_with_identity(*source, 0, path, options, &hit);
  REQUIRE_FALSE(hit);
  REQUIRE(first.artifact);
  options.enable_use_pandas_metadata(false);
  auto next = resolve_parquet_metadata_with_identity(*source, 0, path, options, &hit);
  CHECK(hit);
  CHECK(next.identity == first.identity);
  CHECK(next.artifact == first.artifact);
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Parquet field ID mapping does not prepend a stored pandas index",
                 "[scan][parquet][profile][integration]")
{
  sirius::test::scratch_dir scratch("mapped_index");
  auto path     = sirius::test::write_bound_projection(scratch, "mapped");
  auto& manager = sirius::test::get_registered_sirius_context(*con)->get_scan_manager();
  auto source   = manager.create_datasource(path);
  REQUIRE(source);
  bound_table_scan contract;
  contract.contract_id = 77;
  contract.profiles    = std::make_shared<physical_profile_table>();
  auto resolved        = resolve_parquet_metadata_with_identity(
    *source, contract.contract_id, path, cudf::io::parquet_reader_options::builder().build());
  auto i64 = cudf::data_type{cudf::type_id::INT64};
  materialization_program program{contract.contract_id, 1, {i64, i64}, 0, false};
  program.input_types = program.output_types;
  auto mapping        = field_id_mapping::compile(
    resolved.artifact,
    resolved.identity,
    program,
    {{9, duckdb::LogicalType::BIGINT, {}}, {4, duckdb::LogicalType::BIGINT, {}}});
  REQUIRE(mapping.read_indices() == std::vector<cudf::size_type>{1, 0});
  auto stream = cudf::get_default_stream();
  std::array<std::size_t, 1> groups{0};
  auto batch = materialize_mapped_parquet({source, resolved.artifact->file_metadata(), {0}},
                                          mapping,
                                          contract,
                                          groups,
                                          stream,
                                          cudf::get_current_device_resource_ref());
  auto table = batch.table.view();
  REQUIRE(table.num_columns() == 2);
  REQUIRE(table.num_rows() == 2);
  using sirius::test::operator_utils::copy_column_to_host;
  for (auto c : {0, 1}) {
    REQUIRE(table.column(c).type() == i64);
    REQUIRE(table.column(c).null_count() == 0);
  }
  CHECK(copy_column_to_host<int64_t>(table.column(0), stream) == std::vector<int64_t>{17, 31});
  CHECK(copy_column_to_host<int64_t>(table.column(1), stream) == std::vector<int64_t>{701, 903});
}

TEST_CASE("Parquet raw footer crypto evidence is complete and bounded", "[scan][parquet][profile]")
{
  footer_fixture plain;
  CHECK(plain.encryption.complete);
  CHECK_FALSE(plain.encryption.columns_encrypted);
  auto source   = cudf::io::datasource::create((corpus() / "encrypted-columns.parquet").string());
  auto bytes    = fetch_plaintext_parquet_footer(*source, 73, "columns");
  auto evidence = inspect_parquet_encryption({bytes->data(), bytes->size()});
  CHECK(evidence.columns_encrypted);
  CHECK(evidence.complete);
  plain.encryption = evidence;
  CHECK(plain.check().reason == verdict_reason::parquet_encrypted);
  auto encrypted = cudf::io::datasource::create((corpus() / "encrypted-footer.parquet").string());
  try {
    fetch_plaintext_parquet_footer(*encrypted, 73, "footer-file");
    FAIL("PARE accepted");
  } catch (unsupported_physical_input const& error) {
    CHECK(error.contract == 73);
    CHECK(error.reason == verdict_reason::parquet_encrypted);
    CHECK(error.input_identity == "footer-file");
  }
  auto plain_source =
    cudf::io::datasource::create((corpus() / "int-SNAPPY-PLAIN.parquet").string());
  bytes = fetch_plaintext_parquet_footer(*plain_source, 73, "plain");
  for (std::size_t size = 0; size < bytes->size(); ++size) {
    CHECK_FALSE(inspect_parquet_encryption({bytes->data(), size}).complete);
  }
  plain.encryption = {};
  auto missing     = plain.check();
  CHECK_FALSE(missing.approved);
  CHECK(missing.reason == verdict_reason::parquet_encryption_evidence_missing);
  CHECK(missing.profile == 0);
}

TEST_CASE("Parquet profiles inspect only retained decoded chunks", "[scan][parquet][profile]")
{
  footer_fixture f;
  auto ok = f.check();
  REQUIRE(ok.approved);
  REQUIRE(ok.profile != 0);
  CHECK(ok.validation.test(static_cast<unsigned>(later_check::profile_per_file)));
  auto retained_profile = f.contract.profiles->get(ok.profile);
  REQUIRE(retained_profile.columns.size() == 1);
  CHECK(retained_profile.columns.front().checked_chunks == 2);
  f.metadata.row_groups[1].columns[0].meta_data.encodings = {pq::Encoding::RLE};
  auto distinct                                           = f.check();
  REQUIRE(distinct.approved);
  CHECK(f.contract.profiles->get(distinct.profile).columns.size() == 2);
  f.metadata.row_groups[1].columns[0].meta_data.encodings =
    f.metadata.row_groups[0].columns[0].meta_data.encodings;
  f.metadata.row_groups[0].columns[0].meta_data.codec = pq::Compression::LZO;
  CHECK(f.check().reason == verdict_reason::parquet_codec_unsupported);
  f.retained = {1};
  CHECK(f.check().approved);
  f.retained = {0};
  f.projection.projected.clear();
  CHECK(f.check().approved);
  f.projection.natural_read = true;
  CHECK(f.check().reason == verdict_reason::parquet_codec_unsupported);
  f.retained.clear();
  CHECK(f.check().approved);
}

TEST_CASE("Parquet profiles type every root of a natural read but not an unselected root",
          "[scan][parquet][profile]")
{
  using P = pq::Type;
  auto wide =
    one_group_footer({{"id", P::INT64}, {"wide", P::FIXED_LEN_BYTE_ARRAY}, {"flag", P::BOOLEAN}});
  check_root_profile(wide, "id", false, {P::INT64});
  check_root_profile(wide, "wide", false, {});
  check_root_profile(wide, "id", true, {});
  check_root_profile(wide, "absent", true, {});

  auto readable = one_group_footer({{"id", P::INT64}, {"wide", P::INT32}, {"flag", P::BOOLEAN}});
  check_root_profile(readable, "id", false, {P::INT64});
  check_root_profile(readable, "id", true, {P::INT64, P::INT32, P::BOOLEAN});
  check_root_profile(readable, "absent", true, {P::INT64, P::INT32, P::BOOLEAN});
}

TEST_CASE("Parquet profiles distinguish duplicate roots from the leaves of one STRUCT",
          "[scan][parquet][profile]")
{
  using P = pq::Type;
  using T = duckdb::LogicalType;
  check_root_profile(
    one_group_footer({{"id", P::INT64}, {"id", P::FIXED_LEN_BYTE_ARRAY}}), "id", false, {});
  check_root_profile(
    one_group_footer({{"id", P::FIXED_LEN_BYTE_ARRAY}, {"id", P::INT64}}), "id", false, {});
  check_root_profile(
    one_group_footer({{"other", P::BOOLEAN}, {"other", P::FIXED_LEN_BYTE_ARRAY}, {"id", P::INT64}}),
    "id",
    false,
    {P::INT64});

  // By-name SQL reads compare the bound type with the first root, as before.
  check_root_profile(
    one_group_footer({{"id", P::INT64}, {"id", P::BOOLEAN}}), "id", false, {P::INT64, P::BOOLEAN});
  check_root_profile(one_group_footer({{"id", P::INT64}, {"flag", P::BOOLEAN}}, "record"),
                     "record",
                     false,
                     {P::INT64, P::BOOLEAN},
                     T::STRUCT({{"id", T::BIGINT}, {"flag", T::BOOLEAN}}));
}

TEST_CASE("Parquet wide schema indexes all leaves and retains one record per signature",
          "[scan][parquet][profile]")
{
  footer_fixture f("schema_variants/wide-many-groups.parquet");
  REQUIRE(f.projection.names.size() == 128);
  REQUIRE(f.retained.size() == 16);
  auto result = f.check(leaf_set(128, true));
  REQUIRE(result.approved);
  auto profile = f.contract.profiles->get(result.profile);
  REQUIRE(profile.columns.size() == 128);
  for (auto const& column : profile.columns)
    CHECK(column.checked_chunks == 16);
  f.metadata.row_groups.back().columns.back().meta_data.codec = pq::Compression::LZO;
  CHECK(f.check(leaf_set(128, true)).reason == verdict_reason::parquet_codec_unsupported);
}

TEST_CASE("Parquet footer encoding union accepts levels and empty lists",
          "[scan][parquet][profile]")
{
  footer_fixture f;
  for (auto encodings : std::vector<std::vector<pq::Encoding>>{
         {}, {pq::Encoding::PLAIN, pq::Encoding::BIT_PACKED}, {pq::Encoding::RLE}}) {
    for (auto& group : f.metadata.row_groups)
      group.columns[0].meta_data.encodings = encodings;
    CHECK(f.check().approved);
  }
  f.metadata.row_groups[0].columns[0].meta_data.encodings = {static_cast<pq::Encoding>(63)};
  CHECK(f.check().reason == verdict_reason::parquet_codec_unsupported);
}

TEST_CASE("Parquet D6 allows host-export casts but refuses streaming consumers",
          "[scan][parquet][profile]")
{
  footer_fixture f;
  f.projection.bound_types[0] = duckdb::LogicalType::BIGINT;
  auto exported               = f.check({false});
  REQUIRE(exported.approved);
  CHECK(exported.type_mismatches == 1);
  CHECK(f.contract.profiles->get(exported.profile).columns[0].type_mismatch);
  // Streaming fragments publish GPU batches directly, so they must take this refusal branch.
  f.contract.host_export_available = false;
  CHECK(f.check({false}).reason == verdict_reason::parquet_type_unqualified);
  f.contract.host_export_available = true;
  CHECK(f.check({true}).reason == verdict_reason::parquet_type_unqualified);
  CHECK(f.check({}).reason ==
        verdict_reason::parquet_type_unqualified);  // direct pin: no exception
  f.projection.projected.clear();
  f.projection.filter = {0};
  CHECK(f.check({true}).reason == verdict_reason::parquet_type_unqualified);
  f.projection.bound_types[0] = duckdb::LogicalType::LIST(duckdb::LogicalType::INTEGER);
  CHECK(f.check({false}).reason == verdict_reason::parquet_type_unqualified);
}

TEST_CASE("Parquet D6 preserves decoded temporal units and rejects duration exports",
          "[scan][parquet][profile]")
{
  footer_fixture f;
  auto& element = f.metadata.schema[1];
  element.type  = pq::Type::INT64;
  element.logical_type.reset();
  element.converted_type      = pq::ConvertedType::TIMESTAMP_MILLIS;
  f.projection.bound_types[0] = duckdb::LogicalType::TIMESTAMP;
  CHECK(f.check({true}).reason == verdict_reason::parquet_type_unqualified);
  CHECK(f.check({false}).approved);
  element.converted_type      = pq::ConvertedType::TIME_MICROS;
  f.projection.bound_types[0] = duckdb::LogicalType::BIGINT;
  CHECK(f.check({false}).reason == verdict_reason::parquet_type_unqualified);
  element.converted_type.reset();
  element.arrow_type = cudf::type_id::DURATION_MICROSECONDS;
  CHECK(f.check({false}).reason == verdict_reason::parquet_type_unqualified);
  element.arrow_type.reset();
  element.logical_type                            = pq::LogicalType(pq::LogicalType::TIMESTAMP);
  element.logical_type->timestamp_type            = pq::TimestampType{};
  element.logical_type->timestamp_type->unit.type = pq::TimeUnit::MICROS;
  f.projection.bound_types[0]                     = duckdb::LogicalType::TIMESTAMP;
  CHECK(sirius::io::parquet_helpers::leaf_schema_type(element) ==
        duckdb::LogicalType::TIMESTAMP_TZ);
  CHECK(f.check({false}).reason == verdict_reason::parquet_type_unqualified);
  element.logical_type = pq::LogicalType(pq::LogicalType::UNDEFINED);
  CHECK(f.check({false}).reason == verdict_reason::parquet_type_unqualified);
  element.logical_type.reset();
  element.type                = pq::Type::INT96;
  f.projection.bound_types[0] = duckdb::LogicalType::TIMESTAMP_NS;
  CHECK(f.check({true}).approved);
  f.projection.bound_types[0] = duckdb::LogicalType::TIMESTAMP;
  CHECK(f.check({true}).reason == verdict_reason::parquet_type_unqualified);
  CHECK(f.check({false}).approved);
}

TEST_CASE("Parquet D6 refuses nested name order count and ARRAY child drift",
          "[scan][parquet][profile]")
{
  footer_fixture f;
  auto leaf          = f.metadata.schema[1];
  auto group         = leaf;
  group.type         = pq::Type::UNDEFINED;
  group.num_children = 2;
  group.logical_type.reset();
  group.converted_type.reset();
  leaf.name         = "a";
  auto second       = leaf;
  second.name       = "b";
  f.metadata.schema = {f.metadata.schema[0], group, leaf, second};
  for (auto& rg : f.metadata.row_groups) {
    auto column                            = rg.columns[0];
    rg.columns[0].meta_data.path_in_schema = {group.name, "a"};
    rg.columns[0].schema_idx               = 2;
    column.meta_data.path_in_schema        = {group.name, "b"};
    column.schema_idx                      = 3;
    rg.columns.push_back(column);
  }
  using T = duckdb::LogicalType;
  for (auto const& type : {T::STRUCT({{"b", T::INTEGER}, {"a", T::INTEGER}}),
                           T::STRUCT({{"a", T::INTEGER}}),
                           T::STRUCT({{"a", T::INTEGER}, {"c", T::INTEGER}}),
                           T::ARRAY(T::BIGINT, 2)}) {
    f.projection.bound_types[0] = type;
    CHECK(f.check({false}).reason == verdict_reason::parquet_type_unqualified);
  }
  f.projection.bound_types[0] = T::STRUCT({{"a", T::BIGINT}, {"b", T::INTEGER}});
  CHECK(f.check({false}).approved);
  CHECK(f.check({true}).reason == verdict_reason::parquet_type_unqualified);
}

TEST_CASE("Parquet schema mapping distinguishes repeated leaves from annotated lists",
          "[scan][parquet][profile]")
{
  footer_fixture scalar;
  CHECK(sirius::io::parquet_helpers::extract_schema(scalar.metadata, true).types[0] ==
        duckdb::LogicalType::INTEGER);
  scalar.metadata.schema[1].repetition_type = pq::FieldRepetitionType::REPEATED;
  CHECK(sirius::io::parquet_helpers::extract_schema(scalar.metadata, true).types[0] ==
        duckdb::LogicalType::LIST(duckdb::LogicalType::INTEGER));

  footer_fixture list("schema_variants/list-three-level.parquet");
  auto mapped = sirius::io::parquet_helpers::extract_schema(list.metadata, true);
  REQUIRE(mapped.types.size() == 2);
  CHECK(mapped.types[0] == duckdb::LogicalType::LIST(duckdb::LogicalType::INTEGER));
  CHECK(mapped.types[1] == duckdb::LogicalType::INTEGER);

  footer_fixture nested("schema_variants/list-nested.parquet");
  mapped = sirius::io::parquet_helpers::extract_schema(nested.metadata, true);
  REQUIRE(mapped.types.size() == 2);
  CHECK(mapped.types[0] ==
        duckdb::LogicalType::LIST(duckdb::LogicalType::LIST(duckdb::LogicalType::INTEGER)));
  CHECK(mapped.types[1] == duckdb::LogicalType::INTEGER);

  // Checked-in 464-byte file: REPEATED INT32 x plus REQUIRED INT32 next.
  // PyArrow always writes an annotated three-level LIST for these values.
  auto one_level = std::filesystem::path(SIRIUS_PROJECT_ROOT) /
                   "test/cpp/scan/data/physical_profile/repeated-leaf.parquet";
  footer_fixture repeated(one_level.string());
  mapped = sirius::io::parquet_helpers::extract_schema(repeated.metadata, true);
  REQUIRE(mapped.types.size() == 2);
  CHECK(mapped.types[0] == duckdb::LogicalType::LIST(duckdb::LogicalType::INTEGER));
  CHECK(mapped.types[1] == duckdb::LogicalType::INTEGER);
}

TEST_CASE("Iceberg per-file schema comparison preserves field ids and reasons",
          "[scan][parquet][profile][iceberg_schema]")
{
  footer_fixture f;
  auto& field    = f.metadata.schema[1];
  field.field_id = 1;
  iceberg_table_schema table{{{"x", 1, "INTEGER"}}};
  auto check = [&] { return check_iceberg_file_schema(f.metadata, table, "fixture.parquet"); };
  REQUIRE(check().approved);
  CHECK(check().validation == check_bit(later_check::schema_per_file));
  field.field_id.reset();
  CHECK(check().reason == verdict_reason::iceberg_schema_no_field_ids);
  field.field_id = 2;
  CHECK(check().reason == verdict_reason::iceberg_schema_missing_field);
  field.field_id       = 1;
  table.fields[0].type = "BIGINT";
  CHECK(check().reason == verdict_reason::iceberg_schema_promoted_type);
  CHECK(check().text.find("fixture.parquet") != std::string::npos);
  table.fields[0].type = "INTEGER";
  auto extra           = field;
  extra.name           = "y";
  extra.field_id       = 2;
  f.metadata.schema.push_back(extra);
  CHECK(check().reason == verdict_reason::iceberg_schema_field_count);
  table.fields.push_back({"y", 2, "INTEGER"});
  CHECK(check().approved);
  std::swap(table.fields[0], table.fields[1]);
  CHECK(check().reason == verdict_reason::iceberg_schema_physical_order);
  table.fields.clear();
  CHECK(check().approved);
  f.metadata.schema.clear();
  table.fields.push_back({"x", 1, "INTEGER"});
  CHECK(check().reason == verdict_reason::iceberg_schema_no_rows);
}

TEST_CASE("Iceberg schema comparison rejects invalid field ids",
          "[scan][parquet][profile][iceberg_schema]")
{
  footer_fixture f;
  f.metadata.schema[1].field_id = 1;
  iceberg_table_schema table{{{"x", 1, "INTEGER"}}};
  auto check = [&] { return check_iceberg_file_schema(f.metadata, table, "fixture.parquet"); };

  table.fields[0].id = 0;
  CHECK(check().reason == verdict_reason::iceberg_schema_invalid_field_id);
  table.fields[0].id = 1;
  table.fields.push_back({"y", 1, "INTEGER"});
  CHECK(check().reason == verdict_reason::iceberg_schema_invalid_field_id);
  table.fields.pop_back();
  f.metadata.schema[1].field_id = -1;
  CHECK(check().reason == verdict_reason::iceberg_schema_invalid_field_id);
  f.metadata.schema[1].field_id = 1;
  f.metadata.schema.push_back(f.metadata.schema[1]);
  f.metadata.schema.back().name = "y";
  CHECK(check().reason == verdict_reason::iceberg_schema_invalid_field_id);
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Parquet annotated lists keep their bound types and adjacent fields on GPU",
                 "[scan][parquet][profile][integration]")
{
  for (auto const* name : {"list-three-level.parquet", "list-nested.parquet"}) {
    auto path   = (corpus() / "schema_variants" / name).string();
    auto query  = "SELECT x, next FROM read_parquet(" + sirius::test::sql_literal(path) + ")";
    auto before = sirius::test::get_transparent_execution_stats(*con);
    compare_gpu_vs_cpu(query);
    auto after = sirius::test::get_transparent_execution_stats(*con);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
    CHECK(after.parquet_reader_calls[path] == before.parquet_reader_calls[path] + 1);
  }
  auto one_level = (std::filesystem::path(SIRIUS_PROJECT_ROOT) /
                    "test/cpp/scan/data/physical_profile/repeated-leaf.parquet")
                     .string();
  auto before = sirius::test::get_transparent_execution_stats(*con);
  compare_gpu_vs_cpu("SELECT x, next FROM read_parquet(" + sirius::test::sql_literal(one_level) +
                     ")");
  auto after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
  CHECK(after.parquet_reader_calls[one_level] == before.parquet_reader_calls[one_level] + 1);
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Legacy converted timestamp keeps raw annotation provenance across cache hits",
                 "[scan][parquet][profile][integration]")
{
  sirius::test::scratch_dir directory("parquet_legacy_timestamp");
  auto state    = sirius::test::get_registered_sirius_context(*con);
  auto& manager = state->get_scan_manager();
  auto counters = state->physical_counters();
  std::atomic<int> hits{0};
  counters->parquet_metadata_for_testing = [&](std::string const&, bool hit) {
    if (hit) hits.fetch_add(1, std::memory_order_relaxed);
  };
  struct hook_guard {
    std::shared_ptr<physical_check_counters> counters;
    ~hook_guard() { counters->parquet_metadata_for_testing = {}; }
  } guard{counters};
  for (bool describe_first : {false, true}) {
    auto path = directory.file(describe_first ? "described.parquet" : "cold.parquet");
    std::filesystem::copy_file(corpus() / "schema_variants/timestamp-legacy.parquet", path);
    if (describe_first) {
      auto described = manager.describe_parquet(path);
      REQUIRE(described.names.size() == 1);
    }
    auto query = "SELECT x FROM read_parquet(" + sirius::test::sql_literal(path) + ")";
    run_ok("SET gpu_execution=false");
    auto cpu = con->Query(query);
    REQUIRE_FALSE(cpu->HasError());
    run_ok("SET gpu_execution=true");
    for (int attempt = 0; attempt < 2; ++attempt) {
      auto before = sirius::test::get_transparent_execution_stats(*con);
      auto result = con->Query(query);
      if (result->HasError()) INFO(result->GetError());
      REQUIRE_FALSE(result->HasError());
      CHECK(collect_rows(*result) == collect_rows(*cpu));
      auto after = sirius::test::get_transparent_execution_stats(*con);
      CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
      CHECK(after.parquet_reader_calls[path] == before.parquet_reader_calls[path] + 1);
    }
    auto datasource = manager.create_datasource(path);
    REQUIRE(datasource);
    auto stored = std::dynamic_pointer_cast<parquet_metadata>(datasource->metadata());
    REQUIRE(stored);
    REQUIRE(stored->original_logical_annotations.size() > 1);
    CHECK(stored->original_logical_annotations[1] == 0);
    REQUIRE(stored->file_metadata()->schema[1].logical_type);
    CHECK(stored->file_metadata()->schema[1].logical_type->timestamp_type->isAdjustedToUTC);
  }
  CHECK(hits.load(std::memory_order_relaxed) >= 2);

  auto utc_path = directory.file("genuine-utc.parquet");
  std::filesystem::copy_file(corpus() / "schema_variants/timestamp-utc.parquet", utc_path);
  auto utc_described = manager.describe_parquet(utc_path);
  REQUIRE(utc_described.names.size() == 1);
  auto utc_query = "SELECT x FROM read_parquet(" + sirius::test::sql_literal(utc_path) + ")";
  run_ok("SET gpu_execution=false");
  auto utc_cpu = con->Query(utc_query);
  REQUIRE_FALSE(utc_cpu->HasError());
  run_ok("SET gpu_execution=true");
  auto before     = sirius::test::get_transparent_execution_stats(*con);
  auto utc_result = con->Query(utc_query);
  REQUIRE_FALSE(utc_result->HasError());
  CHECK(collect_rows(*utc_result) == collect_rows(*utc_cpu));
  auto after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.parquet_reader_calls[utc_path] == before.parquet_reader_calls[utc_path]);
  auto utc_source = manager.create_datasource(utc_path);
  REQUIRE(utc_source);
  auto utc_stored = std::dynamic_pointer_cast<parquet_metadata>(utc_source->metadata());
  REQUIRE(utc_stored);
  REQUIRE(utc_stored->original_logical_annotations.size() > 1);
  CHECK(utc_stored->original_logical_annotations[1] == 1);
  footer_fixture utc_profile("schema_variants/timestamp-utc.parquet");
  utc_profile.projection.bound_types[0] = duckdb::LogicalType::TIMESTAMP_TZ;
  CHECK(utc_profile.check({true}).reason == verdict_reason::parquet_type_unqualified);
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Parquet constructible codec encoding corpus decodes identically",
                 "[scan][parquet][profile][integration]")
{
  std::size_t count = 0;
  for (auto const& entry : std::filesystem::directory_iterator(corpus())) {
    if (entry.path().extension() != ".parquet" ||
        entry.path().filename().string().starts_with("encrypted"))
      continue;
    INFO(entry.path().filename().string());
    compare_gpu_vs_cpu("SELECT x FROM read_parquet(" +
                       sirius::test::sql_literal(entry.path().string()) + ")");
    ++count;
  }
  CHECK(count == 62);
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Parquet metadata-task physical refusals replay unchanged local files",
                 "[scan][parquet][profile][integration]")
{
  auto query = "SELECT x FROM read_parquet(" +
               sirius::test::sql_literal((corpus() / "int-SNAPPY-PLAIN.parquet").string()) + ")";
  for (auto strip : {false, true}) {
    run_ok(std::string("SET sirius_test_strip_encryption_evidence=") + (strip ? "true" : "false"));
    run_ok(std::string("SET sirius_test_synthetic_parquet_codec='") + (strip ? "" : "LZO") + "'");
    run_ok("SET gpu_execution=false");
    auto cpu = con->Query(query);
    REQUIRE_FALSE(cpu->HasError());
    run_ok("SET gpu_execution=true");
    auto before = sirius::test::get_transparent_execution_stats(*con);
    auto gpu    = con->Query(query);
    if (gpu->HasError()) INFO(gpu->GetError());
    REQUIRE_FALSE(gpu->HasError());
    CHECK(collect_rows(*gpu) == collect_rows(*cpu));
    auto after = sirius::test::get_transparent_execution_stats(*con);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks + 1);
    CHECK(after.parquet_reader_calls == before.parquet_reader_calls);
    auto reason =
      static_cast<std::size_t>(strip ? verdict_reason::parquet_encryption_evidence_missing
                                     : verdict_reason::parquet_codec_unsupported);
    CHECK(after.split_physical_rejections[reason] == before.split_physical_rejections[reason] + 1);
  }
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Parquet D6 pruned first file preserves export casts and refuses semantic drift",
                 "[scan][parquet][profile][integration]")
{
  sirius::test::scratch_dir directory("parquet_d6");
  run_ok("SET gpu_execution=false");
  run_ok("COPY (SELECT 0::INTEGER keep, 0::INTEGER x) TO " + directory.file_literal("a.parquet") +
         " (FORMAT PARQUET)");
  run_ok("COPY (SELECT 1::INTEGER keep, x::DOUBLE x FROM (VALUES (1.2),(1.4),(2.0)) t(x)) TO " +
         directory.file_literal("b.parquet") + " (FORMAT PARQUET)");
  auto source = "read_parquet(" + directory.file_literal("*.parquet") + ")";
  auto before = sirius::test::get_transparent_execution_stats(*con);
  compare_gpu_vs_cpu("SELECT x FROM " + source + " WHERE keep=1");
  auto after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.parquet_type_mismatch_observed == before.parquet_type_mismatch_observed + 1);
  CHECK(after.parquet_type_refusals == before.parquet_type_refusals);
  // These operators consume payloads in cuDF before host export, so drift is refused early.
  for (auto const& query :
       std::vector<std::string>{"SELECT x FROM " + source + " ORDER BY keep",
                                "SELECT x FROM " + source + " ORDER BY keep LIMIT 1",
                                "SELECT x FROM " + source + " JOIN (VALUES (1),(2)) v(y) ON x=y"}) {
    INFO(query);
    run_ok("SET gpu_execution=false");
    auto cpu = con->Query(query);
    REQUIRE_FALSE(cpu->HasError());
    run_ok("SET gpu_execution=true");
    before      = sirius::test::get_transparent_execution_stats(*con);
    auto result = con->Query(query);
    REQUIRE_FALSE(result->HasError());
    CHECK(collect_rows(*result) == collect_rows(*cpu));
    after = sirius::test::get_transparent_execution_stats(*con);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks + 1);
    CHECK(after.parquet_type_refusals == before.parquet_type_refusals + 1);
    CHECK(after.split_physical_rejections[static_cast<std::size_t>(
            verdict_reason::parquet_type_unqualified)] ==
          before.split_physical_rejections[static_cast<std::size_t>(
            verdict_reason::parquet_type_unqualified)] +
            1);
    CHECK(after.parquet_reader_calls[directory.file("b.parquet")] ==
          before.parquet_reader_calls[directory.file("b.parquet")]);
  }
  for (auto const& query : std::vector<std::string>{
         "SELECT x FROM " + source + " WHERE keep=1 AND x=1",
         "SELECT x, count(*) FROM " + source + " WHERE keep=1 GROUP BY x",
         "SELECT count(x) FROM " + source + " WHERE keep=1",
         "SELECT x+1 FROM " + source + " WHERE keep=1",
         "SELECT x FROM " + source + " JOIN (VALUES (1),(2)) v(y) ON x=y WHERE keep=1",
         "WITH t AS MATERIALIZED (SELECT * FROM " + source + " WHERE keep=1) SELECT x FROM t"}) {
    INFO(query);
    run_ok("SET gpu_execution=false");
    auto cpu = con->Query(query);
    REQUIRE_FALSE(cpu->HasError());
    run_ok("SET gpu_execution=true");
    before      = sirius::test::get_transparent_execution_stats(*con);
    auto result = con->Query(query);
    if (result->HasError()) INFO(result->GetError());
    REQUIRE_FALSE(result->HasError());
    CHECK(collect_rows(*result) == collect_rows(*cpu));
    after = sirius::test::get_transparent_execution_stats(*con);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks + 1);
    CHECK(after.parquet_type_refusals == before.parquet_type_refusals + 1);
    CHECK(after.parquet_reader_calls[directory.file("b.parquet")] ==
          before.parquet_reader_calls[directory.file("b.parquet")]);
  }
  run_ok("SET sirius_test_lineage_unmodelled=true");
  auto query = "SELECT x FROM " + source + " WHERE keep=1";
  run_ok("SET gpu_execution=false");
  auto cpu = con->Query(query);
  REQUIRE_FALSE(cpu->HasError());
  run_ok("SET gpu_execution=true");
  before            = sirius::test::get_transparent_execution_stats(*con);
  auto conservative = con->Query(query);
  REQUIRE_FALSE(conservative->HasError());
  CHECK(collect_rows(*conservative) == collect_rows(*cpu));
  after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.parquet_type_refusals == before.parquet_type_refusals + 1);
  CHECK(after.runtime_fallbacks == before.runtime_fallbacks + 1);
  CHECK(after.parquet_reader_calls == before.parquet_reader_calls);
  run_ok("SET sirius_test_lineage_unmodelled=false");
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Parquet D7 separates repetition decimal and logical footer variants",
                 "[scan][parquet][profile][integration][d7]")
{
  auto state    = sirius::test::get_registered_sirius_context(*con);
  auto& manager = state->get_scan_manager();
  for (auto const* pair : {"pair-repetition",
                           "pair-decimal-scale",
                           "pair-legacy-decimal-scale",
                           "pair-legacy-decimal-precision",
                           "pair-type-length",
                           "pair-logical-unit"}) {
    auto folder = corpus() / "schema_variants" / pair;
    auto first  = (folder / "a.parquet").string();
    auto second = (folder / "b.parquet").string();
    auto query  = "SELECT x FROM read_parquet(" +
                 sirius::test::sql_literal((folder / "*.parquet").string()) + ")";
    for (int attempt = 0; attempt < 2; ++attempt) {
      CAPTURE(pair, attempt);
      auto before = sirius::test::get_transparent_execution_stats(*con);
      compare_gpu_vs_cpu(query);
      auto after = sirius::test::get_transparent_execution_stats(*con);
      INFO(pair);
      CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
      CHECK(after.split_flushed_for_schema == before.split_flushed_for_schema + 1);
      for (auto const& path : {first, second}) {
        CHECK(after.parquet_reader_calls[path] == before.parquet_reader_calls[path] + 1);
      }
    }
    auto first_source  = manager.create_datasource(first);
    auto second_source = manager.create_datasource(second);
    REQUIRE(first_source);
    REQUIRE(second_source);
    auto first_metadata  = std::dynamic_pointer_cast<parquet_metadata>(first_source->metadata());
    auto second_metadata = std::dynamic_pointer_cast<parquet_metadata>(second_source->metadata());
    REQUIRE(first_metadata);
    REQUIRE(second_metadata);
    CHECK(first_metadata->original_schema != second_metadata->original_schema);
    if (std::string_view(pair).starts_with("pair-legacy-decimal-")) {
      REQUIRE(first_metadata->original_logical_annotations.size() > 1);
      REQUIRE(second_metadata->original_logical_annotations.size() > 1);
      CHECK(first_metadata->original_logical_annotations[1] == 0);
      CHECK(second_metadata->original_logical_annotations[1] == 0);
      if (std::string_view(pair) == "pair-legacy-decimal-precision") {
        auto const& a = first_metadata->file_metadata()->schema[1];
        auto const& b = second_metadata->file_metadata()->schema[1];
        CHECK(a.type_length == b.type_length);
        CHECK(a.decimal_scale == b.decimal_scale);
        CHECK(a.decimal_precision != b.decimal_precision);
        CHECK(first_metadata->arrow_schema.empty());
        CHECK(second_metadata->arrow_schema.empty());
        auto const& first_schema  = first_metadata->original_schema;
        auto const& second_schema = second_metadata->original_schema;
        REQUIRE(first_schema.size() == second_schema.size());
        std::size_t differences = 0;
        for (std::size_t i = 0; i < first_schema.size(); ++i)
          differences += first_schema[i] != second_schema[i];
        CHECK(differences == 1);
      }
    }
  }
  auto utc_folder = corpus() / "schema_variants/pair-logical-utc";
  auto utc_a      = manager.describe_parquet((utc_folder / "a.parquet").string());
  auto utc_b      = manager.describe_parquet((utc_folder / "b.parquet").string());
  REQUIRE(utc_a.return_types.size() == 1);
  REQUIRE(utc_b.return_types.size() == 1);
  auto utc_a_source = manager.create_datasource((utc_folder / "a.parquet").string());
  auto utc_b_source = manager.create_datasource((utc_folder / "b.parquet").string());
  REQUIRE(utc_a_source);
  REQUIRE(utc_b_source);
  auto utc_a_meta = std::dynamic_pointer_cast<parquet_metadata>(utc_a_source->metadata());
  auto utc_b_meta = std::dynamic_pointer_cast<parquet_metadata>(utc_b_source->metadata());
  REQUIRE(utc_a_meta);
  REQUIRE(utc_b_meta);
  CHECK(utc_a_meta->original_schema != utc_b_meta->original_schema);
  REQUIRE(utc_a_meta->original_logical_annotations.size() > 1);
  REQUIRE(utc_b_meta->original_logical_annotations.size() > 1);
  CHECK(utc_a_meta->original_logical_annotations[1] == 1);
  CHECK(utc_b_meta->original_logical_annotations[1] == 1);
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Parquet D7 keeps mixed export-only schemas in separate splits",
                 "[scan][parquet][profile][integration][d7]")
{
  sirius::test::scratch_dir directory("parquet_d7_mixed");
  run_ok("SET gpu_execution=false");
  run_ok("COPY (SELECT 10::INTEGER x) TO " + directory.file_literal("a.parquet") +
         " (FORMAT PARQUET)");
  run_ok("COPY (SELECT 20::DOUBLE x) TO " + directory.file_literal("b.parquet") +
         " (FORMAT PARQUET)");
  auto query = "SELECT x FROM read_parquet(" + directory.file_literal("*.parquet") + ")";
  for (int attempt = 0; attempt != 2; ++attempt) {
    auto before = sirius::test::get_transparent_execution_stats(*con);
    compare_gpu_vs_cpu(query);
    auto after = sirius::test::get_transparent_execution_stats(*con);
    CHECK(after.split_flushed_for_schema == before.split_flushed_for_schema + 1);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
  }
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Parquet nested string drift is refused before unsafe export",
                 "[scan][parquet][profile][integration]")
{
  sirius::test::scratch_dir directory("parquet_nested_d6");
  run_ok("SET gpu_execution=false");
  run_ok("COPY (SELECT 0::INTEGER keep, {'child': 0::INTEGER} x) TO " +
         directory.file_literal("a.parquet") + " (FORMAT PARQUET)");
  run_ok("COPY (SELECT 1::INTEGER keep, {'child': '12'} x) TO " +
         directory.file_literal("b.parquet") + " (FORMAT PARQUET)");
  auto query =
    "SELECT x FROM read_parquet(" + directory.file_literal("*.parquet") + ") WHERE keep=1";
  auto cpu = con->Query(query);
  REQUIRE_FALSE(cpu->HasError());
  run_ok("SET gpu_execution=true");
  auto before = sirius::test::get_transparent_execution_stats(*con);
  auto result = con->Query(query);
  if (result->HasError()) INFO(result->GetError());
  REQUIRE_FALSE(result->HasError());
  CHECK(collect_rows(*result) == collect_rows(*cpu));
  auto after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.runtime_fallbacks == before.runtime_fallbacks + 1);
  CHECK(after.parquet_type_refusals == before.parquet_type_refusals + 1);
  CHECK(after.parquet_reader_calls[directory.file("b.parquet")] == 0);
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Parquet PARE keeps metadata-task bind and pin failure stages",
                 "[scan][parquet][profile][integration]")
{
  std::ifstream key_file(corpus() / "encrypted-footer.key");
  std::string key;
  REQUIRE(static_cast<bool>(std::getline(key_file, key)));
  auto file  = sirius::test::sql_literal((corpus() / "encrypted-footer.parquet").string());
  auto query = "SELECT x FROM read_parquet(" + file +
               ", encryption_config={footer_key_value:from_base64('" + key + "')})";
  run_ok("SET gpu_execution=false");
  auto cpu = con->Query(query);
  if (cpu->HasError()) UNSCOPED_INFO(cpu->GetError());
  REQUIRE_FALSE(cpu->HasError());
  run_ok("SET gpu_execution=true");
  auto before = sirius::test::get_transparent_execution_stats(*con);
  auto result = con->Query(query);
  if (result->HasError()) UNSCOPED_INFO(result->GetError());
  REQUIRE_FALSE(result->HasError());
  CHECK(collect_rows(*result) == collect_rows(*cpu));
  auto after  = sirius::test::get_transparent_execution_stats(*con);
  auto reason = static_cast<std::size_t>(verdict_reason::parquet_encrypted);
  CHECK(after.runtime_fallbacks == before.runtime_fallbacks + 1);
  CHECK(after.split_physical_rejections[reason] == before.split_physical_rejections[reason] + 1);
  CHECK(after.parquet_reader_calls == before.parquet_reader_calls);
  for (auto const& sql :
       {"SELECT * FROM sirius_read_parquet(" + file + ")",
        "CALL pin_table(" + file + ", name='encrypted_native_pin', tier='gpu')"}) {
    before     = sirius::test::get_transparent_execution_stats(*con);
    auto error = con->Query(sql);
    REQUIRE(error->HasError());
    CHECK(error->GetError().find("Encrypted Parquet footer") != std::string::npos);
    after = sirius::test::get_transparent_execution_stats(*con);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
    CHECK(after.split_physical_rejections == before.split_physical_rejections);
  }
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Parquet column crypto survives both store producers and cache reuse",
                 "[scan][parquet][profile][integration]")
{
  sirius::test::scratch_dir directory("parquet_crypto_cache");
  auto context  = sirius::test::get_registered_sirius_context(*con);
  auto& manager = context->get_scan_manager();
  for (bool describe_first : {false, true}) {
    auto path = directory.file(describe_first ? "describe.parquet" : "scan.parquet");
    std::filesystem::copy_file(corpus() / "encrypted-columns.parquet", path);
    if (describe_first) {
      auto description = manager.describe_parquet(path);
      REQUIRE(description.names.size() == 1);
    }
    auto query    = "SELECT x FROM read_parquet(" + sirius::test::sql_literal(path) + ")";
    auto prepared = con->Prepare(query);
    REQUIRE_FALSE(prepared->HasError());  // bind succeeds; encrypted pages cannot be read
    auto before = sirius::test::get_transparent_execution_stats(*con);
    auto result = prepared->Execute();
    REQUIRE(result->HasError());  // CPU replay cannot supply column keys either
    auto after  = sirius::test::get_transparent_execution_stats(*con);
    auto reason = static_cast<std::size_t>(verdict_reason::parquet_encrypted);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks + 1);
    CHECK(after.split_physical_rejections[reason] == before.split_physical_rejections[reason] + 1);
    CHECK(after.parquet_reader_calls == before.parquet_reader_calls);
    auto source = manager.create_datasource(path);
    REQUIRE(source);
    auto stored = std::dynamic_pointer_cast<parquet_metadata>(source->metadata());
    REQUIRE(stored);
    CHECK(stored->encryption_evidence.columns_encrypted);
    before = after;
    result = con->Query(query);
    REQUIRE(result->HasError());
    after = sirius::test::get_transparent_execution_stats(*con);
    CHECK(after.split_physical_rejections[reason] == before.split_physical_rejections[reason] + 1);
    CHECK(after.parquet_reader_calls == before.parquet_reader_calls);
  }
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Parquet first split decodes while a later footer is held",
                 "[scan][parquet][profile][integration]")
{
  sirius::test::scratch_dir directory("parquet_pipeline_profile");
  run_ok("SET gpu_execution=false");
  for (auto const* name : {"a.parquet", "b.parquet"})
    run_ok("COPY (SELECT i::INTEGER x FROM range(4096) t(i)) TO " + directory.file_literal(name) +
           " (FORMAT PARQUET, ROW_GROUP_SIZE 2048)");
  auto batch_setting = con->Query("SELECT current_setting('scan_task_batch_size')");
  REQUIRE_FALSE(batch_setting->HasError());
  auto previous_batch = batch_setting->Collection().GetValue(0, 0).ToString();
  run_ok("SET scan_task_batch_size=1");
  run_ok("SET gpu_execution=true");
  auto state = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(state);
  auto counters = state->physical_counters();
  struct phase_guard {
    std::shared_ptr<physical_check_counters> counters;
    ~phase_guard() { counters->parquet_phase_for_testing = {}; }
  } guard{counters};
  std::mutex mutex;
  std::condition_variable changed;
  bool held = false, decoded = false, observed = false;
  counters->parquet_phase_for_testing = [&](std::string const& file, bool footer) {
    std::unique_lock lock(mutex);
    if (footer && file == directory.file("b.parquet")) {
      held = true;
      changed.notify_all();
      if (!changed.wait_for(lock, std::chrono::seconds(20), [&] { return decoded; }))
        throw std::runtime_error("first Parquet split did not decode before later footer");
    } else if (!footer && file == directory.file("a.parquet")) {
      if (!changed.wait_for(lock, std::chrono::seconds(20), [&] { return held; }))
        throw std::runtime_error("later footer was not held");
      observed = true;
      decoded  = true;
      changed.notify_all();
    }
  };
  auto before = sirius::test::get_transparent_execution_stats(*con);
  auto result =
    con->Query("SELECT sum(x) FROM read_parquet(" + directory.file_literal("*.parquet") + ")");
  REQUIRE_FALSE(result->HasError());
  REQUIRE(result->RowCount() == 1);
  CHECK(result->Collection().GetValue(0, 0).ToString() == "16773120");
  auto after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.executions == before.executions + 1);
  CHECK(after.fallbacks == before.fallbacks);
  CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
  CHECK(observed);
  run_ok("SET scan_task_batch_size=" + previous_batch);
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Parquet metadata producer ignores unsupported codecs in pruned row groups",
                 "[scan][parquet][profile][integration]")
{
  sirius::test::scratch_dir directory("parquet_pruned_codec");
  run_ok("SET gpu_execution=false");
  run_ok("COPY (SELECT i::INTEGER x FROM range(4096) t(i)) TO " +
         directory.file_literal("two_groups.parquet") + " (FORMAT PARQUET, ROW_GROUP_SIZE 2048)");
  run_ok("SET sirius_test_synthetic_parquet_codec='LZO:first_row_group'");
  auto before = sirius::test::get_transparent_execution_stats(*con);
  compare_gpu_vs_cpu("SELECT x FROM read_parquet(" + directory.file_literal("two_groups.parquet") +
                     ") WHERE x>=2048");
  auto after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.split_physical_rejections == before.split_physical_rejections);
  CHECK(after.parquet_reader_calls[directory.file("two_groups.parquet")] ==
        before.parquet_reader_calls[directory.file("two_groups.parquet")] + 1);
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Parquet footer cache is shared across query projections and reader options",
                 "[scan][parquet][integration][metadata_retention]")
{
  sirius::test::scratch_dir directory("parquet_projection_cache");
  run_ok("SET gpu_execution=false");
  auto path = directory.file("columns.parquet");
  run_ok("COPY (SELECT 1::INTEGER x, 2::BIGINT y) TO " + sirius::test::sql_literal(path) +
         " (FORMAT PARQUET)");
  auto& manager = sirius::test::get_registered_sirius_context(*con)->get_scan_manager();
  auto source   = manager.create_datasource(path);
  REQUIRE(source);
  auto options = cudf::io::parquet_reader_options::builder().build();
  bool hit     = true;
  auto all     = resolve_parquet_metadata(*source, 0, path, options, &hit);
  CHECK_FALSE(hit);
  CHECK(all->built_for_identity == source->get_io_object().identity_cache_key());
  options.set_column_names({"y"});
  auto projected = resolve_parquet_metadata(*source, 0, path, options, &hit);
  CHECK(hit);
  CHECK(projected == all);
  CHECK(projected->file_metadata()->schema.size() == 3);
  CHECK(source->metadata() == all);
  options.enable_use_arrow_schema(!options.is_enabled_use_arrow_schema());
  auto different_profile = resolve_parquet_metadata(*source, 0, path, options, &hit);
  CHECK(hit);
  CHECK(different_profile == all);
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Parquet cache rebuilds a foreign artifact before serving",
                 "[scan][parquet][integration][metadata_retention]")
{
  sirius::test::scratch_dir directory("parquet_metadata_identity");
  run_ok("SET gpu_execution=false");
  auto path = directory.file("columns.parquet");
  run_ok("COPY (SELECT 1::INTEGER x) TO " + sirius::test::sql_literal(path) + " (FORMAT PARQUET)");
  auto& manager = sirius::test::get_registered_sirius_context(*con)->get_scan_manager();
  auto source   = manager.create_datasource(path);
  REQUIRE(source);
  // A foreign artifact can be left by another open or caller. The resolver owns
  // the mismatch policy and rebuilds before any caller consumes the footer.
  auto foreign = std::make_shared<parquet_metadata>(nullptr,
                                                    64,
                                                    parquet_encryption_evidence{},
                                                    std::vector<uint8_t>{},
                                                    std::string{},
                                                    std::vector<uint8_t>{},
                                                    "foreign-open");
  REQUIRE(source->store_metadata(foreign));
  auto options = cudf::io::parquet_reader_options::builder().build();
  bool hit     = false;
  auto result  = resolve_parquet_metadata_with_identity(*source, 0, path, options, &hit);
  CHECK_FALSE(hit);
  CHECK(result.artifact != foreign);
  CHECK(result.identity == source->get_io_object().identity_cache_key());
}
