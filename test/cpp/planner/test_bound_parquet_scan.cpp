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
#include "data/data_batch_utils.hpp"
#include "helper/type_conversions.hpp"
#include "op/scan/table_scan/parquet_physical_profile.hpp"
#include "op/sirius_physical_streaming_sink.hpp"
#include "planner/bound_parquet_scan.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius/exception.hpp"
#include "sirius_context.hpp"
#include "sirius_engine.hpp"
#include "transparent/read_view_registry.hpp"
#include "utils/bound_projection_fixture.hpp"
#include "utils/parquet_fixture_utils.hpp"
#include "utils/sirius_test_env.hpp"
#include "utils/transparent_execution_test_utils.hpp"

#include <cudf/utilities/type_dispatcher.hpp>

#include <catch.hpp>
#include <cucascade/data/data_repository.hpp>
#include <duckdb.hpp>
#include <duckdb/common/string_util.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <typeinfo>
#include <utility>
#include <variant>
#include <vector>

namespace {

namespace scan    = sirius::op::scan;
namespace planner = sirius::planner;
namespace utils   = sirius::test::operator_utils;
namespace pq      = cudf::io::parquet;
using sirius::logical_type;
using sirius::type_id;
using sirius::test::sql_literal;
using cells    = std::vector<std::optional<std::string>>;
using rows     = std::vector<cells>;
using leaf_ptr = duckdb::unique_ptr<sirius::op::sirius_physical_operator>;

// Catch's default renderer for optional<string> does not print the cell value.
std::vector<std::vector<std::string>> first_two_rows(rows const& values)
{
  std::vector<std::vector<std::string>> out;
  for (auto const& row : values) {
    if (out.size() == 2) break;
    auto& line = out.emplace_back();
    for (auto const& cell : row)
      line.push_back(cell.value_or("<NULL>"));
  }
  return out;
}

rows cpu_rows(duckdb::QueryResult& result)
{
  rows out;
  auto values = result.Collection().GetRows();
  for (duckdb::idx_t r = 0; r < result.RowCount(); ++r) {
    cells row;
    for (duckdb::idx_t c = 0; c < result.ColumnCount(); ++c) {
      auto value = values.GetValue(c, r);
      if (value.IsNull()) {
        row.emplace_back(std::nullopt);
      } else {
        row.emplace_back(value.ToString());
      }
    }
    out.push_back(std::move(row));
  }
  std::sort(out.begin(), out.end());
  return out;
}

template <typename T, typename Convert>
cells host_column(cudf::column_view const& column, Convert convert)
{
  auto data  = utils::copy_column_to_host<T>(column);
  auto valid = utils::copy_validity_to_host(column);
  cells out;
  for (std::size_t i = 0; i < data.size(); ++i) {
    if (valid[i]) {
      out.emplace_back(convert(static_cast<T>(data[i])).ToString());
    } else {
      out.emplace_back(std::nullopt);
    }
  }
  return out;
}

cells host_column(cudf::column_view const& column, type_id type)
{
#define BOUND_COLUMN(ID, CPP, VALUE) \
  case type_id::ID:                  \
    return host_column<CPP>(column, [](CPP value) { return duckdb::Value::VALUE(value); })
  switch (type) {
    BOUND_COLUMN(BOOLEAN, bool, BOOLEAN);
    BOUND_COLUMN(TINYINT, std::int8_t, TINYINT);
    BOUND_COLUMN(SMALLINT, std::int16_t, SMALLINT);
    BOUND_COLUMN(INTEGER, std::int32_t, INTEGER);
    BOUND_COLUMN(BIGINT, std::int64_t, BIGINT);
    BOUND_COLUMN(UTINYINT, std::uint8_t, UTINYINT);
    BOUND_COLUMN(USMALLINT, std::uint16_t, USMALLINT);
    BOUND_COLUMN(UINTEGER, std::uint32_t, UINTEGER);
    BOUND_COLUMN(UBIGINT, std::uint64_t, UBIGINT);
    BOUND_COLUMN(FLOAT, float, FLOAT);
    BOUND_COLUMN(DOUBLE, double, DOUBLE);
    case type_id::VARCHAR:
      return host_column<std::string>(
        column, [](std::string value) { return duckdb::Value(std::move(value)); });
    default: throw std::logic_error("unexpected bound-scan output type in test");
  }
#undef BOUND_COLUMN
}

struct execution_result {
  duckdb::vector<logical_type> types;
  rows values;
  std::exception_ptr error;
};

struct bound_scan_fixture {
  sirius::test::scratch_dir scratch{"bound_scan"};
  std::unique_ptr<duckdb::Connection> con;
  duckdb::shared_ptr<duckdb::SiriusContext> runtime;
  planner::bound_scan_planning planning;

  bound_scan_fixture()
  {
    REQUIRE(sirius::test::g_integration_env != nullptr);
    if (!sirius::test::g_integration_env->is_active()) {
      sirius::test::g_integration_env->resume();
    }
    REQUIRE(sirius::test::g_integration_env->is_active());
    con = std::make_unique<duckdb::Connection>(sirius::test::g_integration_env->make_connection());
    runtime = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
    REQUIRE(runtime);
    ok("SET gpu_execution = false");
    ok("SET threads = 1");
    ok("SET enable_compressed_materialization = false");
    planning.read_views   = std::make_shared<sirius::transparent::read_view_registry>();
    planning.scan_node_id = 1;
    planning.provenance   = planner::standalone_scan_contract_provenance();
  }

  duckdb::unique_ptr<duckdb::QueryResult> ok(std::string const& sql)
  {
    auto result = con->Query(sql);
    REQUIRE(result);
    INFO(result->GetError());
    REQUIRE_FALSE(result->HasError());
    return result;
  }

  std::string write(std::string const& name, std::string const& query)
  {
    auto path = scratch.file(name + ".parquet");
    ok("COPY (" + query + ") TO " + sql_literal(path) + " (FORMAT PARQUET, ROW_GROUP_SIZE 2048)");
    return path;
  }

  planner::bound_parquet_scan description(std::string path)
  {
    return {
      {{std::move(path), {}}},
      {{"id", logical_type::make(type_id::BIGINT)}, {"flag", logical_type::make(type_id::BOOLEAN)}},
      {0, 1}};
  }

  leaf_ptr build(planner::bound_parquet_scan description)
  {
    return planner::make_bound_parquet_scan(
      std::move(description), planning, runtime->get_config().get_operator_params(), runtime.get());
  }

  scan::read_view_fingerprint identity(std::uint64_t node)
  {
    return planning.read_views->entry_for_scan_node(node).contract.view->identity->fingerprint;
  }

  void absent(std::uint64_t node)
  {
    REQUIRE_THROWS_AS(planning.read_views->entry_for_scan_node(node), std::runtime_error);
  }

  execution_result run(leaf_ptr leaf)
  {
    execution_result result{leaf->types, {}, {}};
    auto repository = std::make_shared<cucascade::shared_data_repository>();
    auto sink       = duckdb::make_uniq<sirius::op::sirius_physical_streaming_sink>(
      leaf->types, leaf->estimated_cardinality, repository);
    sink->children.push_back(std::move(leaf));
    con->BeginTransaction();
    try {
      duckdb::SiriusContext::StandaloneQueryScope window(
        *runtime, *con->context, "bound_scan_test");
      {
        sirius::sirius_engine engine(*con->context, window.query_id());
        try {
          engine.initialize_internal(*sink);
          engine.execute();
        } catch (...) {
          result.error = std::current_exception();
        }
        REQUIRE(engine.plan_users_quiescent());
        // Drain even after failure: a single-file schema refusal must not have published rows.
        while (true) {
          std::optional<std::shared_ptr<cucascade::data_batch>> batch;
          try {
            batch = sink->pull();
          } catch (...) {
            if (!result.error) { result.error = std::current_exception(); }
            break;
          }
          if (!batch) { break; }
          auto locked = (*batch)->to_read_only();
          auto& data  = locked.get_data()->cast<cucascade::gpu_table_representation>();
          auto stream = utils::default_stream();
          data.wait_for_writer(stream);
          stream.sync();
          auto table = sirius::get_cudf_table_view(locked);
          REQUIRE(table.num_columns() == static_cast<cudf::size_type>(result.types.size()));
          std::vector<cells> columns;
          for (cudf::size_type c = 0; c < table.num_columns(); ++c) {
            auto expected = *sirius::get_cudf_type(result.types[c]);
            INFO("published " << table.num_rows() << " rows; column " << c << " has type "
                              << cudf::type_to_name(table.column(c).type()) << ", expected "
                              << cudf::type_to_name(expected));
            REQUIRE(table.column(c).type() == expected);
            columns.push_back(host_column(table.column(c), result.types[c].id()));
          }
          for (cudf::size_type r = 0; r < table.num_rows(); ++r) {
            cells row;
            for (auto const& column : columns) {
              row.push_back(column[r]);
            }
            result.values.push_back(std::move(row));
          }
        }
        if (!result.error) { REQUIRE(sink->drained()); }
      }
      window.finish();
    } catch (...) {
      con->Rollback();
      throw;
    }
    con->Rollback();
    std::sort(result.values.begin(), result.values.end());
    return result;
  }

  execution_result execute(planner::bound_parquet_scan description)
  {
    planning.read_views = std::make_shared<sirius::transparent::read_view_registry>();
    planning.provenance = planner::standalone_scan_contract_provenance();
    planning.scan_node_id++;
    return run(build(std::move(description)));
  }

  void matches(planner::bound_parquet_scan description, rows const& expected)
  {
    duckdb::vector<logical_type> types;
    for (auto i : description.output) {
      types.push_back(description.columns.at(i).type);
    }
    auto result = execute(std::move(description));
    if (result.error) { std::rethrow_exception(result.error); }
    REQUIRE(result.types == types);
    CAPTURE(first_two_rows(result.values));
    REQUIRE(result.values == expected);
  }

  void schema_refused(planner::bound_parquet_scan description)
  {
    auto result = execute(std::move(description));
    require_schema_refusal(result);
  }

  void require_schema_refusal(execution_result const& result)
  {
    CAPTURE(first_two_rows(result.values));
    REQUIRE(result.error);
    REQUIRE(result.values.empty());
    try {
      std::rethrow_exception(result.error);
    } catch (scan::unsupported_physical_input const& error) {
      REQUIRE(error.reason == scan::verdict_reason::parquet_type_unqualified);
      REQUIRE(error.contract ==
              planning.read_views->entry_for_scan_node(planning.scan_node_id).contract.contract_id);
      return;
    }
    FAIL("expected unsupported_physical_input");
  }

  void require_no_row_groups(std::string const& path)
  {
    auto metadata = ok("SELECT count(*) FROM parquet_metadata(" + sql_literal(path) + ")");
    REQUIRE(metadata->Collection().GetRows().GetValue(0, 0).GetValue<std::int64_t>() == 0);
  }

  struct range_file {
    std::string path;
    std::uint64_t size;
    std::vector<std::uint64_t> starts;
    std::vector<std::uint64_t> row_ends;
  };

  range_file ranges()
  {
    auto path   = write("ranges", "SELECT range::BIGINT AS id FROM range(8192) ORDER BY id");
    auto footer = ok(
      "SELECT row_group_id, min(CASE WHEN dictionary_page_offset > 0 THEN "
      "least(dictionary_page_offset, data_page_offset) ELSE data_page_offset END), "
      "max(row_group_num_rows) FROM parquet_metadata(" +
      sql_literal(path) + ") GROUP BY row_group_id ORDER BY row_group_id");
    REQUIRE(footer->RowCount() >= 3);
    range_file out{path, std::filesystem::file_size(path), {}, {}};
    std::uint64_t rows_so_far = 0;
    auto footer_rows          = footer->Collection().GetRows();
    for (duckdb::idx_t i = 0; i < footer->RowCount(); ++i) {
      auto start = footer_rows.GetValue(1, i).GetValue<std::uint64_t>();
      REQUIRE(start > 1);
      REQUIRE(start < out.size);
      if (!out.starts.empty()) { REQUIRE(start > out.starts.back()); }
      out.starts.push_back(start);
      auto count = footer_rows.GetValue(2, i).GetValue<std::uint64_t>();
      REQUIRE(count > 0);
      rows_so_far += count;
      out.row_ends.push_back(rows_so_far);
    }
    REQUIRE(rows_so_far == 8192);
    return out;
  }

  planner::bound_parquet_scan ids(std::string const& path)
  {
    return {{{path, {}}}, {{"id", logical_type::make(type_id::BIGINT)}}, {0}};
  }
};

rows id_rows(std::uint64_t begin, std::uint64_t end)
{
  rows result;
  for (auto i = begin; i < end; ++i) {
    result.push_back({std::to_string(i)});
  }
  std::sort(result.begin(), result.end());
  return result;
}

pq::SchemaElement footer_field(std::string name, pq::Type physical)
{
  pq::SchemaElement field{};
  field.name            = std::move(name);
  field.type            = physical;
  field.repetition_type = pq::FieldRepetitionType::OPTIONAL;
  field.num_children    = 0;
  return field;
}

pq::SchemaElement wide_decimal()
{
  auto field              = footer_field("wide", pq::Type::FIXED_LEN_BYTE_ARRAY);
  field.type_length       = 17;
  field.converted_type    = pq::ConvertedType::DECIMAL;
  field.decimal_precision = 39;
  field.decimal_scale     = 0;
  return field;
}

pq::FileMetaData declared_footer(std::optional<pq::SchemaElement> extra = std::nullopt)
{
  pq::FileMetaData footer;
  auto root         = footer_field("schema", pq::Type::UNDEFINED);
  root.num_children = extra ? 3 : 2;
  footer.schema.push_back(std::move(root));
  footer.schema.push_back(footer_field("id", pq::Type::INT64));
  if (extra) footer.schema.push_back(std::move(*extra));
  footer.schema.push_back(footer_field("flag", pq::Type::BOOLEAN));
  return footer;
}

scan::physical_profile_result check_id_and_flag(pq::FileMetaData const& footer)
{
  std::vector<std::string> names{"id", "flag"};
  std::vector<duckdb::LogicalType> types{duckdb::LogicalType::BIGINT, duckdb::LogicalType::BOOLEAN};
  return scan::check_declared_parquet_schema(footer, names, types);
}

void check_storage(pq::Type physical,
                   duckdb::LogicalType const& declared,
                   bool approved,
                   std::optional<pq::LogicalType> logical     = {},
                   std::optional<pq::ConvertedType> converted = {})
{
  auto field = footer_field("v", physical);
  if (physical == pq::Type::FIXED_LEN_BYTE_ARRAY) field.type_length = 8;
  if (logical) field.logical_type = *logical;
  if (converted) field.converted_type = *converted;
  std::array<std::string, 1> names{"v"};
  std::array<duckdb::LogicalType, 1> types{declared};
  CAPTURE(physical,
          declared.ToString(),
          logical ? static_cast<int>(logical->type) : -1,
          converted ? static_cast<int>(*converted) : -1);
  auto result = scan::check_declared_parquet_schema(declared_footer(field), names, types);
  INFO(result.text);
  CHECK(result.approved == approved);
  CHECK(result.reason ==
        (approved ? scan::verdict_reason::none : scan::verdict_reason::parquet_type_unqualified));
  CHECK(result.validation.test(static_cast<unsigned>(scan::later_check::schema_per_file)) ==
        approved);
}

bool has_number(std::string const& message, std::uint64_t value)
{
  auto number = std::to_string(value);
  auto digit  = [](char c) { return c >= '0' && c <= '9'; };
  for (auto p = message.find(number); p != std::string::npos; p = message.find(number, p + 1)) {
    auto end = p + number.size();
    if ((p == 0 || !digit(message[p - 1])) && (end == message.size() || !digit(message[end])))
      return true;
  }
  return false;
}

}  // namespace

TEST_CASE("bound scan: only declared footer fields need a type", "[bound_scan]")
{
  auto footer = declared_footer();
  SECTION("matching fields without extras") {}
  SECTION("unselected decimal beyond the supported precision")
  {
    footer = declared_footer(wide_decimal());
  }
  SECTION("unselected MAP whose child is not a key-value pair")
  {
    auto map           = footer_field("unused_map", pq::Type::UNDEFINED);
    map.num_children   = 1;
    map.converted_type = pq::ConvertedType::MAP;
    footer             = declared_footer(map);
    footer.schema.insert(footer.schema.begin() + 3, footer_field("not_a_pair", pq::Type::INT32));
  }
  auto result = check_id_and_flag(footer);
  REQUIRE(result.approved);
  CHECK(result.validation.test(static_cast<std::size_t>(scan::later_check::schema_per_file)));
}

TEST_CASE("bound scan: an untypable declared field is a classified refusal", "[bound_scan]")
{
  auto footer = declared_footer(wide_decimal());
  std::vector<std::string> names{"wide"};
  std::vector<duckdb::LogicalType> types{duckdb::LogicalType::BIGINT};
  auto result = scan::check_declared_parquet_schema(footer, names, types);
  CHECK_FALSE(result.approved);
  CHECK(result.reason == scan::verdict_reason::parquet_type_unqualified);
}

TEST_CASE("bound scan: declared names and types must match uniquely", "[bound_scan]")
{
  auto footer = declared_footer();
  SECTION("missing name") { footer.schema[1].name = "other"; }
  SECTION("duplicate name") { footer = declared_footer(footer_field("id", pq::Type::INT64)); }
  SECTION("wrong type") { footer.schema[1].type = pq::Type::INT32; }
  auto result = check_id_and_flag(footer);
  CHECK_FALSE(result.approved);
  CHECK(result.reason == scan::verdict_reason::parquet_type_unqualified);
}

TEST_CASE("bound scan: scalar declarations require matching Parquet storage", "[bound_scan]")
{
  using D = duckdb::LogicalType;
  using P = pq::Type;
  using L = pq::LogicalType;
  using C = pq::ConvertedType;
  SECTION("unannotated native scalars")
  {
    check_storage(P::BOOLEAN, D::BOOLEAN, true);
    check_storage(P::FLOAT, D::FLOAT, true);
    check_storage(P::DOUBLE, D::DOUBLE, true);
    check_storage(P::INT32, D::INTEGER, true);
    check_storage(P::INT64, D::BIGINT, true);
  }
  SECTION("modern and legacy integer and text annotations")
  {
    struct integer_storage {
      P physical;
      D declared;
      int8_t bits;
      bool is_signed;
      C legacy;
    };
    const integer_storage integers[] = {{P::INT32, D::TINYINT, 8, true, C::INT_8},
                                        {P::INT32, D::SMALLINT, 16, true, C::INT_16},
                                        {P::INT32, D::INTEGER, 32, true, C::INT_32},
                                        {P::INT64, D::BIGINT, 64, true, C::INT_64},
                                        {P::INT32, D::UTINYINT, 8, false, C::UINT_8},
                                        {P::INT32, D::USMALLINT, 16, false, C::UINT_16},
                                        {P::INT32, D::UINTEGER, 32, false, C::UINT_32},
                                        {P::INT64, D::UBIGINT, 64, false, C::UINT_64}};
    for (auto const& i : integers) {
      check_storage(i.physical, i.declared, true, L{pq::IntType{i.bits, i.is_signed}});
      check_storage(i.physical, i.declared, true, {}, i.legacy);
    }
    for (auto logical : {L::STRING, L::ENUM, L::JSON})
      check_storage(P::BYTE_ARRAY, D::VARCHAR, true, L{logical});
    for (auto legacy : {C::UTF8, C::ENUM, C::JSON})
      check_storage(P::BYTE_ARRAY, D::VARCHAR, true, {}, legacy);
  }
  SECTION("invalid physical and logical pairings never certify a field")
  {
    check_storage(P::INT64, D::BIGINT, false, L{L::DATE});
    check_storage(P::INT64, D::BIGINT, false, {}, C::DATE);
    for (auto group : {L::LIST, L::MAP})
      check_storage(P::INT32, D::INTEGER, false, L{group});
    auto integer = L{pq::IntType{64, true}};
    check_storage(P::BOOLEAN, D::BOOLEAN, false, integer);
    check_storage(P::FLOAT, D::FLOAT, false, integer);
    check_storage(P::DOUBLE, D::DOUBLE, false, integer);
    check_storage(P::INT32, D::BIGINT, false, integer);
    check_storage(P::FIXED_LEN_BYTE_ARRAY, D::VARCHAR, false, L{L::STRING});
    check_storage(P::BYTE_ARRAY, D::VARCHAR, false);
  }
  SECTION("Null does not certify any physical carrier")
  {
    auto null = L{L::UNKNOWN};
    check_storage(P::BOOLEAN, D::BOOLEAN, false, null);
    check_storage(P::INT32, D::INTEGER, false, null);
    check_storage(P::INT64, D::BIGINT, false, null);
    check_storage(P::INT96, D::BIGINT, false, null);
    check_storage(P::FLOAT, D::FLOAT, false, null);
    check_storage(P::DOUBLE, D::DOUBLE, false, null);
    check_storage(P::BYTE_ARRAY, D::VARCHAR, false, null);
    check_storage(P::FIXED_LEN_BYTE_ARRAY, D::VARCHAR, false, null);
  }
}

TEST_CASE_METHOD(bound_scan_fixture,
                 "bound scan: an undeclared decimal256 does not hide declared rows",
                 "[bound_scan]")
{
  auto path  = scratch.file("wide.parquet");
  auto quote = [](std::string const& s) {
    return "'" + duckdb::StringUtil::Replace(s, "'", "'\\''") + "'";
  };
  auto script =
    std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test/cpp/planner/write_bound_wide_decimal.py";
  auto command = "python3 -B " + quote(script.string()) + " " + quote(path);
  REQUIRE(std::system(command.c_str()) == 0);
  matches(description(path), {{"17", "false"}, {"31", "true"}});
}

TEST_CASE_METHOD(bound_scan_fixture,
                 "bound scan: pandas index metadata does not change projected columns",
                 "[bound_scan]")
{
  std::string kind = GENERATE("pandas", "plain", "range");
  CAPTURE(kind);
  auto path = sirius::test::write_bound_projection(scratch, kind);
  auto desc = ids(path);
  planner::bound_parquet_column idx{kind == "range" ? "name" : "idx",
                                    logical_type::make(type_id::BIGINT)};
  SECTION("declare id then the other column; output both")
  {
    desc.columns.push_back(idx);
    desc.output = {0, 1};
    matches(desc, {{"17", "701"}, {"31", "903"}});
  }
  SECTION("declare and output only id") { matches(desc, {{"17"}, {"31"}}); }
  SECTION("declare the other column then id; output only id")
  {
    desc.columns.insert(desc.columns.begin(), idx);
    desc.output = {1};
    matches(desc, {{"17"}, {"31"}});
  }
}

TEST_CASE_METHOD(bound_scan_fixture,
                 "bound scan: transparent SQL projects columns with stored or range pandas indexes",
                 "[bound_scan][integration]")
{
  std::string kind = GENERATE("pandas", "range");
  auto path        = sirius::test::write_bound_projection(scratch, kind);
  bool both        = GENERATE(false, true);
  CAPTURE(kind, both);
  ok("SET gpu_execution=true");
  ok("SET enable_duckdb_fallback=false");
  auto before            = runtime->get_transparent_execution_stats();
  std::string projection = "id";
  if (both) projection += kind == "range" ? ", name" : ", idx";
  auto result =
    con->Query("SELECT " + projection + " FROM read_parquet(" + sql_literal(path) + ")");
  auto after = runtime->get_transparent_execution_stats();
  if (result->HasError()) { UNSCOPED_INFO(result->GetError()); }
  sirius::test::require_execution_path(before, after, sirius::test::execution_path::gpu);
  REQUIRE_FALSE(result->HasError());
  rows expected = both ? rows{{"17", "701"}, {"31", "903"}} : rows{{"17"}, {"31"}};
  auto actual   = cpu_rows(*result);
  CAPTURE(first_two_rows(actual));
  REQUIRE(actual == expected);
}

TEST_CASE_METHOD(bound_scan_fixture,
                 "bound scan: a dotted root is not a struct child",
                 "[bound_scan]")
{
  std::string kind = GENERATE("struct-first", "dot-first", "dotted");
  CAPTURE(kind);
  auto desc            = ids(sirius::test::write_bound_projection(scratch, kind));
  desc.columns[0].name = "a.b";
  if (kind == "dotted") {
    matches(desc, {{"17"}, {"31"}});
  } else {
    schema_refused(desc);
  }
}

TEST_CASE_METHOD(bound_scan_fixture,
                 "bound scan: a Parquet Null column cannot be declared INTEGER",
                 "[bound_scan]")
{
  std::string mode = GENERATE("undeclared", "declared but not output", "output");
  CAPTURE(mode);
  auto desc = ids(sirius::test::write_bound_projection(scratch, "null"));
  if (mode == "undeclared") {
    matches(desc, {{"17"}, {"31"}});
    return;
  }
  desc.columns.push_back({"n", logical_type::make(type_id::INTEGER)});
  if (mode == "output") desc.output = {1};
  schema_refused(desc);
}

TEST_CASE_METHOD(bound_scan_fixture,
                 "bound scan: a non-output UINT32 declaration checks the stored file type",
                 "[bound_scan]")
{
  std::string kind = GENERATE("uint32-v1", "uint32-v2");
  auto desc        = ids(sirius::test::write_bound_projection(scratch, kind));
  matches(desc, {{"17"}, {"31"}});
  desc.columns.push_back({"u", logical_type::make(type_id::UINTEGER)});
  if (kind == "uint32-v1") {
    schema_refused(desc);
  } else {
    matches(desc, {{"17"}, {"31"}});
  }
}

TEST_CASE_METHOD(bound_scan_fixture,
                 "bound scan: validation identifies each bad entry without leaking paths",
                 "[bound_scan]")
{
  std::vector<std::string> messages;
  for (auto condition : {"empty column",
                         "duplicate column",
                         "output outside schema",
                         "duplicate output",
                         "empty path",
                         "NUL path",
                         "duplicate path",
                         "empty range",
                         "overflowing range",
                         "overlapping range"}) {
    CAPTURE(condition);
    std::string_view kind{condition};
    auto desc = description(scratch.file("private_first.parquet"));
    desc.files.push_back({scratch.file("private_second.parquet"), {}});
    desc.columns[0].name = "declared_id";
    std::size_t entry    = 1;
    std::uint64_t start = 0, length = 0;
    if (kind == "empty column")
      desc.columns[1].name.clear();
    else if (kind == "duplicate column")
      desc.columns[1].name = desc.columns[0].name;
    else if (kind == "output outside schema")
      desc.output = {0, 47};
    else if (kind == "duplicate output")
      desc.output = {0, 0};
    else if (kind == "empty path")
      desc.files[1].path.clear();
    else if (kind == "NUL path")
      desc.files[1].path.append(1, '\0').append("private_suffix");
    else if (kind == "duplicate path")
      desc.files[1].path = desc.files[0].path;
    else {
      entry = 2;  // Distinguish the file position from the second range's position.
      desc.files.push_back({scratch.file("private_ranged.parquet"), {}});
      start  = kind == "overflowing range" ? std::numeric_limits<std::uint64_t>::max() - 3 : 104;
      length = kind == "empty range" ? 0 : 7;
      desc.files[entry].ranges = {{100, kind == "overlapping range" ? 8u : 2u}, {start, length}};
    }
    try {
      build(desc);
      FAIL("expected invalid_input_exception");
    } catch (sirius::invalid_input_exception const& e) {
      std::string message = e.what();
      CAPTURE(message);
      CHECK(has_number(message, entry));
      if (kind == "duplicate column") CHECK(message.find("declared_id") != std::string::npos);
      if (start != 0) {
        CHECK(has_number(message, start));
        CHECK(has_number(message, length));
      }
      CHECK(message.find("private_") == std::string::npos);
      // Remove all entry-specific values before comparing causes: e.g. two bad ranges
      // cannot pass merely because the same generic error prints different offsets.
      auto cause = duckdb::StringUtil::Replace(message, "declared_id", "");
      cause.erase(
        std::remove_if(cause.begin(), cause.end(), [](char c) { return c >= '0' && c <= '9'; }),
        cause.end());
      CHECK(std::find(messages.begin(), messages.end(), cause) == messages.end());
      messages.push_back(std::move(cause));
    }
  }
}

TEST_CASE_METHOD(bound_scan_fixture, "bound scan: contract without SQL binding", "[bound_scan]")
{
  auto desc = description(scratch.file("unopened.parquet"));
  auto leaf = planner::make_bound_parquet_scan(
    desc, planning, runtime->get_config().get_operator_params(), nullptr);
  REQUIRE(leaf->type == sirius::op::SiriusPhysicalOperatorType::GPU_SCAN);
  REQUIRE(leaf->types == duckdb::vector<logical_type>{desc.columns[0].type, desc.columns[1].type});
  auto const& entry = planning.read_views->entry_for_scan_node(1);
  REQUIRE(entry.contract.contract_id != 0);
  REQUIRE(entry.eligibility.verdict == scan::eligibility_verdict::supported);
  scan::later_check_set expected;
  for (auto bit : {scan::later_check::footer_per_file,
                   scan::later_check::profile_per_file,
                   scan::later_check::schema_per_file}) {
    expected.set(static_cast<std::size_t>(bit));
  }
  REQUIRE(entry.eligibility.later_checks == expected);
  REQUIRE(entry.contract.materializer.profile == "sirius.bound_parquet_scan.v1");
  REQUIRE(entry.contract.view->identity->source.function_name == "sirius_bound_parquet_scan");
  REQUIRE(std::get<scan::file_inventory>(entry.contract.view->identity->data_view).count == 1);
}

TEST_CASE_METHOD(bound_scan_fixture,
                 "bound scan: missing file fails only during execution",
                 "[bound_scan]")
{
  auto desc = description(scratch.file("missing.parquet"));
  REQUIRE_FALSE(std::filesystem::exists(desc.files[0].path));
  auto leaf = build(desc);
  REQUIRE(leaf);
  auto result = run(std::move(leaf));
  REQUIRE(result.error);
  REQUIRE(result.values.empty());
}

TEST_CASE_METHOD(bound_scan_fixture,
                 "bound scan: twelve scalar types preserve values and nulls",
                 "[bound_scan]")
{
  struct sample {
    type_id type;
    char const* sql;
    char const* low;
    char const* high;
  };
  const sample samples[] = {
    {type_id::BOOLEAN, "BOOLEAN", "false", "true"},
    {type_id::TINYINT, "TINYINT", "-128", "127"},
    {type_id::SMALLINT, "SMALLINT", "-32768", "32767"},
    {type_id::INTEGER, "INTEGER", "-2147483648", "2147483647"},
    {type_id::BIGINT, "BIGINT", "-9223372036854775808", "9223372036854775807"},
    {type_id::UTINYINT, "UTINYINT", "0", "255"},
    {type_id::USMALLINT, "USMALLINT", "0", "65535"},
    {type_id::UINTEGER, "UINTEGER", "0", "4294967295"},
    {type_id::UBIGINT, "UBIGINT", "0", "18446744073709551615"},
    {type_id::FLOAT, "FLOAT", "-1.25", "2.5"},
    {type_id::DOUBLE, "DOUBLE", "-1.25", "2.5"},
    {type_id::VARCHAR, "VARCHAR", "''", "'hello 世界'"}};
  for (auto const& sample : samples) {
    DYNAMIC_SECTION(sample.sql)
    {
      auto query = "SELECT v::" + std::string(sample.sql) + " AS v FROM (VALUES (" +
                   std::string(sample.low) + "), (" + sample.high + "), (NULL), (" + sample.high +
                   ")) t(v)";
      auto expected = ok(query);
      auto path     = write(sample.sql, query);
      planner::bound_parquet_scan desc{{{path, {}}}, {{"v", logical_type::make(sample.type)}}, {0}};
      matches(desc, cpu_rows(*expected));
    }
  }
}

TEST_CASE_METHOD(bound_scan_fixture,
                 "bound scan: a real file without row groups is typed empty",
                 "[bound_scan]")
{
  auto path = write("empty", "SELECT 1::BIGINT AS id, true AS flag WHERE false");
  require_no_row_groups(path);
  matches(description(path), {});
}

TEST_CASE_METHOD(bound_scan_fixture,
                 "bound scan: projection follows declared names and order",
                 "[bound_scan]")
{
  auto path = write(
    "reordered", "SELECT 'extra' AS unused, 7::BIGINT AS amount, false AS flag, 42::BIGINT AS id");
  auto desc = description(path);
  desc.columns.push_back({"amount", logical_type::make(type_id::BIGINT)});
  desc.output = {2, 0};
  matches(desc, {{"7", "42"}});
}

TEST_CASE_METHOD(bound_scan_fixture,
                 "bound scan: footer based ranges partition row identities",
                 "[bound_scan]")
{
  auto fixture         = ranges();
  auto left            = ids(fixture.path);
  left.files[0].ranges = {{0, fixture.starts[1]}};
  matches(left, id_rows(0, fixture.row_ends[0]));
  auto right            = ids(fixture.path);
  right.files[0].ranges = {{fixture.starts[1], fixture.size - fixture.starts[1]}};
  matches(right, id_rows(fixture.row_ends[0], 8192));
  matches(ids(fixture.path), id_rows(0, 8192));
  auto several = left;
  several.files[0].ranges.push_back({fixture.starts.back(), fixture.size - fixture.starts.back()});
  auto expected = id_rows(0, fixture.row_ends[0]);
  auto tail     = id_rows(fixture.row_ends[fixture.row_ends.size() - 2], 8192);
  expected.insert(expected.end(), tail.begin(), tail.end());
  std::sort(expected.begin(), expected.end());
  matches(several, expected);
  auto empty            = ids(fixture.path);
  empty.files[0].ranges = {{0, 1}};
  matches(empty, {});
}

TEST_CASE_METHOD(bound_scan_fixture,
                 "bound scan: files with different physical orders form a union",
                 "[bound_scan]")
{
  auto first  = write("first", "SELECT 1::BIGINT AS id, true AS flag");
  auto second = write("second", "SELECT false AS flag, 2::BIGINT AS id");
  auto desc   = description(first);
  desc.files.push_back({second, {}});
  matches(desc, {{"1", "true"}, {"2", "false"}});
}

TEST_CASE_METHOD(bound_scan_fixture,
                 "bound scan: declared schema failures retain their reason",
                 "[bound_scan]")
{
  auto recipe = GENERATE(0, 1, 2, 3, 4, 5, 6, 7);
  CAPTURE(recipe);
  std::string query = "SELECT 1::BIGINT AS id, true AS flag";
  if (recipe == 0) query = "SELECT 1::BIGINT AS other, true AS flag";
  if (recipe == 1 || recipe == 6 || recipe == 7) query = "SELECT 1::INTEGER AS id, true AS flag";
  if (recipe == 2) query = "SELECT TIMESTAMP '2020-01-01' AS id, true AS flag";
  if (recipe == 3) query = "SELECT 'abc'::BLOB AS id, true AS flag";
  if (recipe == 4) query = "SELECT 1::BIGINT AS id";
  if (recipe == 5) query = "SELECT 1::BIGINT AS id, 2::INTEGER AS flag";
  if (recipe == 6) query += " WHERE false";
  auto path = write("bad", query);
  if (recipe == 6) require_no_row_groups(path);
  auto desc = description(path);
  if (recipe == 3) desc.columns[0].type = logical_type::make(type_id::VARCHAR);
  if (recipe == 4 || recipe == 5) desc.output = {0};
  if (recipe == 7) desc.files[0].ranges = {{0, 1}};
  schema_refused(desc);
}

TEST_CASE_METHOD(bound_scan_fixture,
                 "bound scan: malformed inputs leave the registry unchanged",
                 "[bound_scan]")
{
  auto anchor            = build(description(scratch.file("anchor.parquet")));
  auto const original    = planning.read_views->entry_for_scan_node(1).contract.contract_id;
  auto original_identity = identity(1);
  auto registry          = planning.read_views;
  auto valid_provenance  = planning.provenance;
  for (int bad = 0; bad < 14; ++bad) {
    CAPTURE(bad);
    planning.scan_node_id = 2;
    planning.read_views   = registry;
    planning.provenance   = valid_provenance;
    auto desc             = description(scratch.file("other.parquet"));
    switch (bad) {
      case 0: desc.columns.clear(); break;
      case 1: desc.columns[0].name.clear(); break;
      case 2: desc.columns[1].name = desc.columns[0].name; break;
      case 3: desc.output.clear(); break;
      case 4: desc.output = {2}; break;
      case 5: desc.output = {0, 0}; break;
      case 6: desc.files[0].path.clear(); break;
      case 7: desc.files.push_back(desc.files[0]); break;
      case 8: desc.files[0].path.push_back('\0'); break;
      case 9: desc.files[0].ranges = {{0, 0}}; break;
      case 10: desc.files[0].ranges = {{std::numeric_limits<std::uint64_t>::max(), 2}}; break;
      case 11: desc.files[0].ranges = {{10, 20}, {15, 1}}; break;
      case 12: planning.read_views.reset(); break;
      case 13: planning.provenance = {}; break;
    }
    REQUIRE_THROWS_AS(build(desc), sirius::invalid_input_exception);
    planning.read_views = registry;
    REQUIRE(registry->entry_for_scan_node(1).contract.contract_id == original);
    REQUIRE(identity(1) == original_identity);
    absent(2);
  }
  planning.provenance           = valid_provenance;
  planning.provenance.window_id = 0;
  REQUIRE_THROWS_AS(build(description(scratch.file("zero_window.parquet"))),
                    sirius::invalid_input_exception);
  absent(2);
  REQUIRE(registry->entry_for_scan_node(1).contract.contract_id == original);
}

TEST_CASE_METHOD(bound_scan_fixture,
                 "bound scan: unsupported paths and types preserve registry",
                 "[bound_scan]")
{
  auto anchor           = build(description(scratch.file("anchor.parquet")));
  auto const original   = planning.read_views->entry_for_scan_node(1).contract.contract_id;
  planning.scan_node_id = 2;
  for (auto path : {"relative.parquet",
                    "s3://bucket/file",
                    "file:///tmp/file",
                    "https://host/file",
                    "custom:/absolute"}) {
    CAPTURE(path);
    REQUIRE_THROWS_AS(build(description(path)), sirius::not_implemented_exception);
    absent(2);
    REQUIRE(planning.read_views->entry_for_scan_node(1).contract.contract_id == original);
  }
  for (auto type : {type_id::INVALID,
                    type_id::SQLNULL,
                    type_id::HUGEINT,
                    type_id::UHUGEINT,
                    type_id::DATE,
                    type_id::TIMESTAMP_SEC,
                    type_id::TIMESTAMP_MS,
                    type_id::TIMESTAMP,
                    type_id::TIMESTAMP_NS,
                    type_id::STRUCT,
                    type_id::LIST,
                    type_id::ARRAY,
                    type_id::DECIMAL}) {
    CAPTURE(static_cast<int>(type));
    auto desc = description(scratch.file("type.parquet"));
    desc.columns[1].type =
      type == type_id::DECIMAL ? logical_type::make_decimal(10, 2) : logical_type::make(type);
    desc.output = {0};
    REQUIRE_THROWS_AS(build(desc), sirius::not_implemented_exception);
    absent(2);
    REQUIRE(planning.read_views->entry_for_scan_node(1).contract.contract_id == original);
  }
}

TEST_CASE_METHOD(bound_scan_fixture,
                 "bound scan: no files creates an executable typed empty leaf",
                 "[bound_scan]")
{
  auto desc = description(scratch.file("unused.parquet"));
  desc.files.clear();
  desc.output = {1, 0};
  auto leaf   = build(desc);
  REQUIRE(leaf->type == sirius::op::SiriusPhysicalOperatorType::GPU_VALUES);
  REQUIRE(leaf->types == duckdb::vector<logical_type>{desc.columns[1].type, desc.columns[0].type});
  absent(1);
  auto result = run(std::move(leaf));
  if (result.error) std::rethrow_exception(result.error);
  REQUIRE(result.values.empty());
  REQUIRE(result.types == duckdb::vector<logical_type>{desc.columns[1].type, desc.columns[0].type});
}

TEST_CASE_METHOD(bound_scan_fixture,
                 "bound scan: populated matching pins cannot bypass ranges or schema",
                 "[bound_scan]")
{
  auto fixture = ranges();
  auto pin_name =
    "bound_scan_pin_" + std::filesystem::path(fixture.path).parent_path().filename().string();
  struct unpin_guard {
    duckdb::Connection& con;
    std::string name;
    ~unpin_guard() { con.Query("CALL unpin_table(" + sql_literal(name) + ")"); }
  } cleanup{*con, pin_name};
  ok("CALL pin_table(" + sql_literal(fixture.path) + ", tier='gpu', name=" + sql_literal(pin_name) +
     ")");
  std::vector<std::string> paths{fixture.path};
  auto pinned = runtime->get_scan_manager().find_pinned_entry_for_parquet_files(paths);
  REQUIRE(pinned);
  REQUIRE(pinned->num_rows == 8192);
  REQUIRE(pinned->cache_info.matches_parquet_files(paths));
  auto projection = pinned->cache_info.column_projection_for(
    duckdb::vector<duckdb::ColumnIndex>{duckdb::ColumnIndex(0)}, duckdb::vector<std::string>{"id"});
  REQUIRE(projection == std::vector<std::size_t>{0});
  REQUIRE_FALSE(pinned->data_batches_by_column.at("id").empty());
  std::size_t stored_rows = 0;
  for (auto const& chunk : pinned->data_batches_by_column.at("id")) {
    stored_rows += chunk->size();
  }
  REQUIRE(stored_rows == 8192);
  auto ranged            = ids(fixture.path);
  ranged.files[0].ranges = {{0, fixture.starts[1]}};
  REQUIRE(fixture.row_ends[0] < pinned->num_rows);
  matches(ranged, id_rows(0, fixture.row_ends[0]));
  auto wrong            = ids(fixture.path);
  wrong.columns[0].type = logical_type::make(type_id::INTEGER);
  schema_refused(wrong);
}

TEST_CASE_METHOD(bound_scan_fixture,
                 "bound scan: scan occurrences have distinct contracts",
                 "[bound_scan]")
{
  auto desc              = description(scratch.file("same.parquet"));
  auto first             = build(desc);
  auto const id          = planning.read_views->entry_for_scan_node(1).contract.contract_id;
  auto const fingerprint = identity(1);
  planning.scan_node_id  = 2;
  auto second            = build(desc);
  auto const second_id   = planning.read_views->entry_for_scan_node(2).contract.contract_id;
  REQUIRE(id != second_id);
  REQUIRE(identity(2) == fingerprint);
  try {
    auto duplicate = build(desc);
    FAIL("duplicate node accepted");
  } catch (std::runtime_error const& error) {
    REQUIRE(typeid(error) == typeid(std::runtime_error));
  }
  REQUIRE(planning.read_views->entry_for_scan_node(1).contract.contract_id == id);
  REQUIRE(planning.read_views->entry_for_scan_node(2).contract.contract_id == second_id);
  planning.scan_node_id = 3;
  desc.files.clear();
  auto empty = build(desc);
  absent(3);
}

TEST_CASE_METHOD(bound_scan_fixture,
                 "bound scan: identity preserves path to range association",
                 "[bound_scan]")
{
  auto desc = description(scratch.file("a.parquet"));
  desc.files.push_back({scratch.file("b.parquet"), {}});
  auto whole            = build(desc);
  auto whole_identity   = identity(1);
  desc.files[0].ranges  = {{10, 10}, {30, 10}};
  planning.scan_node_id = 2;
  auto mixed            = build(desc);
  REQUIRE_FALSE(identity(2) == whole_identity);
  desc.files[1].ranges  = {{50, 10}};
  planning.scan_node_id = 3;
  auto ranged           = build(desc);
  auto ranged_identity  = identity(3);
  std::reverse(desc.files[0].ranges.begin(), desc.files[0].ranges.end());
  std::reverse(desc.files.begin(), desc.files.end());
  planning.scan_node_id = 4;
  auto reordered        = build(desc);
  REQUIRE(identity(4) == ranged_identity);
  std::swap(desc.files[0].ranges, desc.files[1].ranges);
  planning.scan_node_id = 5;
  auto swapped          = build(desc);
  REQUIRE_FALSE(identity(5) == ranged_identity);
  planning.scan_node_id = 6;
  desc.files[0].ranges  = {{10, 10}, {20, 10}};
  REQUIRE_NOTHROW(build(desc));
}
