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

#include "filter_set_test_utils.hpp"
#include "helper/type_conversions.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "operator_test_utils.hpp"
#include "operator_type_traits.hpp"

#include <catch.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <duckdb/function/table_function.hpp>
#include <duckdb/planner/expression/bound_function_expression.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/filter/constant_filter.hpp>
#include <duckdb/planner/filter/expression_filter.hpp>
#include <duckdb/planner/table_filter.hpp>
#include <expression/ast/from_duckdb.hpp>
#include <op/scan/scan_utils.hpp>
#include <op/sirius_physical_table_scan.hpp>
#include <utils/table_filter_test_utils.hpp>

using namespace duckdb;
using namespace sirius::op;
using namespace cucascade;
using namespace cucascade::memory;

namespace {

using namespace sirius::test::operator_utils;

duckdb::unique_ptr<duckdb::Expression> make_untranslatable_filter_expression()
{
  auto expression = duckdb::make_uniq<duckdb::BoundFunctionExpression>(
    duckdb::BoundScalarFunction(duckdb::ScalarFunction("sirius_unmapped_filter",
                                                       {duckdb::LogicalType::BIGINT},
                                                       duckdb::LogicalType::BOOLEAN,
                                                       nullptr)),
    duckdb::vector<duckdb::unique_ptr<duckdb::Expression>>{},
    nullptr);
  expression->GetChildrenMutable().push_back(
    duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::BIGINT, 0));
  return expression;
}

duckdb::unique_ptr<duckdb::TableFilter> make_untranslatable_filter()
{
  return duckdb::make_uniq<duckdb::ExpressionFilter>(make_untranslatable_filter_expression());
}
}  // namespace

TEMPLATE_TEST_CASE(
  "sirius_physical_table_scan applies filters on data_batch for multiple numeric types",
  "[physical_table_scan]",
  int32_t,
  int64_t,
  float,
  double,
  int16_t,
  bool,
  decimal64_tag,
  string_tag,
  timestamp_us_tag,
  date32_tag)
{
  using Traits = gpu_type_traits<TestType>;

  auto memory_manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space         = memory_manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space);

  // Build filter column (int64) and data column (TestType)
  std::vector<int64_t> filter_vals{1, 2, 3, 5, 7};
  auto data_vals = Traits::sample_values();
  // align lengths
  while (data_vals.size() < filter_vals.size()) {
    data_vals.push_back(data_vals.back());
  }
  data_vals.resize(filter_vals.size());

  std::shared_ptr<data_batch> input_batch;
  if constexpr (Traits::is_string) {
    input_batch = make_two_column_batch<int64_t, typename Traits::type>(
      *space, filter_vals, data_vals, Traits::cudf_type, std::nullopt);
  } else if constexpr (Traits::is_decimal) {
    input_batch = make_two_column_batch<int64_t, typename Traits::type>(
      *space, filter_vals, data_vals, Traits::cudf_type, Traits::scale, cudf::type_id::INT64);
  } else if constexpr (Traits::is_ts) {
    input_batch = make_two_column_batch<int64_t, typename Traits::type>(
      *space, filter_vals, data_vals, Traits::cudf_type, std::nullopt);
  } else {
    input_batch = make_two_column_batch<int64_t, typename Traits::type>(
      *space, filter_vals, data_vals, Traits::cudf_type, std::nullopt);
  }

  // Create table filter set with a filter on first column (filter_vals > 3)
  auto table_filters   = duckdb::make_uniq<duckdb::TableFilterSet>();
  auto constant_filter = sirius::test::constant_filter(duckdb::ExpressionType::COMPARE_GREATERTHAN,
                                                       duckdb::Value::BIGINT(3));
  table_filters->PushFilter(duckdb::ProjectionIndex(0), std::move(constant_filter));

  // Setup types for the table scan
  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));  // filter column
  types.push_back(Traits::logical_type());                              // data column

  duckdb::vector<duckdb::LogicalType> returned_types = types;

  duckdb::vector<duckdb::ColumnIndex> column_ids;
  column_ids.push_back(duckdb::ColumnIndex(0));
  column_ids.push_back(duckdb::ColumnIndex(1));

  duckdb::vector<duckdb::idx_t> projection_ids;
  projection_ids.push_back(0);
  projection_ids.push_back(1);

  duckdb::vector<std::string> names{"filter_col", "data_col"};
  duckdb::vector<duckdb::Value> parameters;
  duckdb::virtual_column_map_t virtual_columns;

  // Create a minimal table function (not used in this test but required by constructor)
  duckdb::TableFunction table_function("test_scan", {}, nullptr, nullptr);

  sirius_physical_table_scan table_scan(sirius::from_duckdb_vec(types),
                                        duckdb::BoundTableFunction(table_function),
                                        nullptr,  // bind_data
                                        sirius::from_duckdb_vec(returned_types),
                                        std::move(column_ids),
                                        std::move(projection_ids),
                                        std::move(names),
                                        std::move(table_filters),
                                        filter_vals.size(),
                                        duckdb::ExtraOperatorInfo(),
                                        std::move(parameters),
                                        std::move(virtual_columns),
                                        /*projected_output_count=*/types.size());

  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{input_batch};
  auto outputs = table_scan.execute(pipelineable_operator_data(inputs), cudf::get_default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);
  auto out_view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);
  auto host_vals   = copy_column_to_host<typename Traits::type>(out_view.column(1));
  auto host_filter = copy_column_to_host<int64_t>(out_view.column(0));

  // Expected: filter_vals > 3, so we expect values at indices 3 and 4 (5 and 7)
  std::vector<typename Traits::type> expected_data;
  std::vector<int64_t> expected_filter;
  for (size_t i = 0; i < filter_vals.size(); ++i) {
    if (filter_vals[i] > 3) {
      expected_data.push_back(data_vals[i]);
      expected_filter.push_back(filter_vals[i]);
    }
  }

  REQUIRE(host_filter == expected_filter);
  REQUIRE(host_vals == expected_data);
}

TEST_CASE("sirius_physical_table_scan with no filters passes through data", "[physical_table_scan]")
{
  auto memory_manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space         = memory_manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space);

  // Create a simple two-column batch
  std::vector<int64_t> col0_vals{1, 2, 3, 4, 5};
  std::vector<int32_t> col1_vals{10, 20, 30, 40, 50};

  auto input_batch = make_two_column_batch<int64_t, int32_t>(
    *space, col0_vals, col1_vals, cudf::type_id::INT32, std::nullopt);

  // Empty table filter set (no filters)
  auto table_filters = duckdb::make_uniq<duckdb::TableFilterSet>();

  // Setup types
  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::INTEGER));

  duckdb::vector<duckdb::LogicalType> returned_types = types;

  duckdb::vector<duckdb::ColumnIndex> column_ids;
  column_ids.push_back(duckdb::ColumnIndex(0));
  column_ids.push_back(duckdb::ColumnIndex(1));

  duckdb::vector<duckdb::idx_t> projection_ids{0, 1};
  duckdb::vector<std::string> names{"col0", "col1"};
  duckdb::vector<duckdb::Value> parameters;
  duckdb::virtual_column_map_t virtual_columns;

  duckdb::TableFunction table_function("test_scan", {}, nullptr, nullptr);

  sirius_physical_table_scan table_scan(sirius::from_duckdb_vec(types),
                                        duckdb::BoundTableFunction(table_function),
                                        nullptr,
                                        sirius::from_duckdb_vec(returned_types),
                                        std::move(column_ids),
                                        std::move(projection_ids),
                                        std::move(names),
                                        std::move(table_filters),
                                        col0_vals.size(),
                                        duckdb::ExtraOperatorInfo(),
                                        std::move(parameters),
                                        std::move(virtual_columns),
                                        /*projected_output_count=*/types.size());

  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{input_batch};
  auto outputs = table_scan.execute(pipelineable_operator_data(inputs), cudf::get_default_stream());

  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);
  auto out_view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);

  // Verify all data passes through unchanged
  auto host_col0 = copy_column_to_host<int64_t>(out_view.column(0));
  auto host_col1 = copy_column_to_host<int32_t>(out_view.column(1));

  REQUIRE(host_col0 == col0_vals);
  REQUIRE(host_col1 == col1_vals);
}

TEST_CASE("sirius_physical_table_scan projection keeps its input batch valid",
          "[physical_table_scan][projection]")
{
  auto memory_manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space         = memory_manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space);

  std::vector<int64_t> col0_vals{1, 2, 3, 4, 5};
  std::vector<int32_t> col1_vals{10, 20, 30, 40, 50};
  auto input_batch = make_two_column_batch<int64_t, int32_t>(
    *space, col0_vals, col1_vals, cudf::type_id::INT32, std::nullopt);

  duckdb::vector<duckdb::LogicalType> types{duckdb::LogicalTypeId::INTEGER};
  duckdb::vector<duckdb::LogicalType> returned_types{duckdb::LogicalTypeId::BIGINT,
                                                     duckdb::LogicalTypeId::INTEGER};
  duckdb::vector<duckdb::ColumnIndex> column_ids{duckdb::ColumnIndex(0), duckdb::ColumnIndex(1)};
  // The output column is listed first; the second projection is a filter-only column.
  duckdb::vector<duckdb::idx_t> projection_ids{1, 0};
  duckdb::vector<std::string> names{"col1"};
  auto table_filters = duckdb::make_uniq<duckdb::TableFilterSet>();
  duckdb::vector<duckdb::Value> parameters;
  duckdb::virtual_column_map_t virtual_columns;
  duckdb::TableFunction table_function("test_scan", {}, nullptr, nullptr);

  sirius_physical_table_scan table_scan(sirius::from_duckdb_vec(types),
                                        duckdb::BoundTableFunction(table_function),
                                        nullptr,
                                        sirius::from_duckdb_vec(returned_types),
                                        std::move(column_ids),
                                        std::move(projection_ids),
                                        std::move(names),
                                        std::move(table_filters),
                                        col0_vals.size(),
                                        duckdb::ExtraOperatorInfo(),
                                        std::move(parameters),
                                        std::move(virtual_columns),
                                        /*projected_output_count=*/types.size());

  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{input_batch};
  auto outputs = table_scan.execute(pipelineable_operator_data(inputs), cudf::get_default_stream());
  auto const& output_batches =
    dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches();
  REQUIRE(output_batches.size() == 1);

  auto output_ro   = output_batches[0]->to_read_only();
  auto output_view = sirius::get_cudf_table_view(output_ro);
  REQUIRE(output_view.num_columns() == 1);
  REQUIRE(copy_column_to_host<int32_t>(output_view.column(0)) == col1_vals);

  auto input_ro   = input_batch->to_read_only();
  auto input_view = sirius::get_cudf_table_view(input_ro);
  REQUIRE(input_view.num_columns() == 2);
  REQUIRE(copy_column_to_host<int64_t>(input_view.column(0)) == col0_vals);
  REQUIRE(copy_column_to_host<int32_t>(input_view.column(1)) == col1_vals);
}

TEST_CASE("sirius_physical_table_scan with multiple filters", "[physical_table_scan]")
{
  auto memory_manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space         = memory_manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space);

  // Create a two-column batch
  std::vector<int64_t> col0_vals{1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<int32_t> col1_vals{5, 10, 15, 20, 25, 30, 35, 40};

  auto input_batch = make_two_column_batch<int64_t, int32_t>(
    *space, col0_vals, col1_vals, cudf::type_id::INT32, std::nullopt);

  // Create table filter set with filters on both columns
  // col0 > 2 AND col1 <= 30
  auto table_filters = duckdb::make_uniq<duckdb::TableFilterSet>();

  auto filter0 = sirius::test::constant_filter(duckdb::ExpressionType::COMPARE_GREATERTHAN,
                                               duckdb::Value::BIGINT(2));
  table_filters->PushFilter(duckdb::ProjectionIndex(0), std::move(filter0));

  auto filter1 = sirius::test::constant_filter(duckdb::ExpressionType::COMPARE_LESSTHANOREQUALTO,
                                               duckdb::Value::INTEGER(30));
  table_filters->PushFilter(duckdb::ProjectionIndex(1), std::move(filter1));

  // Setup types
  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::INTEGER));

  duckdb::vector<duckdb::LogicalType> returned_types = types;

  duckdb::vector<duckdb::ColumnIndex> column_ids;
  column_ids.push_back(duckdb::ColumnIndex(0));
  column_ids.push_back(duckdb::ColumnIndex(1));

  duckdb::vector<duckdb::idx_t> projection_ids{0, 1};
  duckdb::vector<std::string> names{"col0", "col1"};
  duckdb::vector<duckdb::Value> parameters;
  duckdb::virtual_column_map_t virtual_columns;

  duckdb::TableFunction table_function("test_scan", {}, nullptr, nullptr);

  sirius_physical_table_scan table_scan(sirius::from_duckdb_vec(types),
                                        duckdb::BoundTableFunction(table_function),
                                        nullptr,
                                        sirius::from_duckdb_vec(returned_types),
                                        std::move(column_ids),
                                        std::move(projection_ids),
                                        std::move(names),
                                        std::move(table_filters),
                                        col0_vals.size(),
                                        duckdb::ExtraOperatorInfo(),
                                        std::move(parameters),
                                        std::move(virtual_columns),
                                        /*projected_output_count=*/types.size());

  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{input_batch};
  auto outputs = table_scan.execute(pipelineable_operator_data(inputs), cudf::get_default_stream());

  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);
  auto out_view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);

  auto host_col0 = copy_column_to_host<int64_t>(out_view.column(0));
  auto host_col1 = copy_column_to_host<int32_t>(out_view.column(1));

  // Expected: col0 > 2 AND col1 <= 30
  // Indices: 2(3,15), 3(4,20), 4(5,25), 5(6,30)
  std::vector<int64_t> expected_col0{3, 4, 5, 6};
  std::vector<int32_t> expected_col1{15, 20, 25, 30};

  REQUIRE(host_col0 == expected_col0);
  REQUIRE(host_col1 == expected_col1);
}

TEST_CASE("sirius_physical_table_scan filters all rows", "[physical_table_scan]")
{
  auto memory_manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space         = memory_manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space);

  // Create a batch
  std::vector<int64_t> col0_vals{1, 2, 3};
  std::vector<int32_t> col1_vals{10, 20, 30};

  auto input_batch = make_two_column_batch<int64_t, int32_t>(
    *space, col0_vals, col1_vals, cudf::type_id::INT32, std::nullopt);

  // Filter that excludes all rows: col0 > 100
  auto table_filters = duckdb::make_uniq<duckdb::TableFilterSet>();
  auto filter        = sirius::test::constant_filter(duckdb::ExpressionType::COMPARE_GREATERTHAN,
                                              duckdb::Value::BIGINT(100));
  table_filters->PushFilter(duckdb::ProjectionIndex(0), std::move(filter));

  // Setup types
  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::INTEGER));

  duckdb::vector<duckdb::LogicalType> returned_types = types;

  duckdb::vector<duckdb::ColumnIndex> column_ids;
  column_ids.push_back(duckdb::ColumnIndex(0));
  column_ids.push_back(duckdb::ColumnIndex(1));

  duckdb::vector<duckdb::idx_t> projection_ids{0, 1};
  duckdb::vector<std::string> names{"col0", "col1"};
  duckdb::vector<duckdb::Value> parameters;
  duckdb::virtual_column_map_t virtual_columns;

  duckdb::TableFunction table_function("test_scan", {}, nullptr, nullptr);

  sirius_physical_table_scan table_scan(sirius::from_duckdb_vec(types),
                                        duckdb::BoundTableFunction(table_function),
                                        nullptr,
                                        sirius::from_duckdb_vec(returned_types),
                                        std::move(column_ids),
                                        std::move(projection_ids),
                                        std::move(names),
                                        std::move(table_filters),
                                        col0_vals.size(),
                                        duckdb::ExtraOperatorInfo(),
                                        std::move(parameters),
                                        std::move(virtual_columns),
                                        /*projected_output_count=*/types.size());

  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{input_batch};
  auto outputs = table_scan.execute(pipelineable_operator_data(inputs), cudf::get_default_stream());

  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);
  auto view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);
  REQUIRE(view.num_columns() == 2);
  REQUIRE(view.num_rows() == 0);
}

TEST_CASE("table-filter conversion distinguishes discharged filters from failed translations",
          "[physical_table_scan][table_filter]")
{
  duckdb::vector<duckdb::ColumnIndex> column_ids{duckdb::ColumnIndex(0), duckdb::ColumnIndex(1)};
  duckdb::vector<duckdb::LogicalType> duckdb_types{duckdb::LogicalType::BIGINT,
                                                   duckdb::LogicalType::BIGINT};
  auto const returned_types = sirius::from_duckdb_vec(duckdb_types);
  auto const batch_map      = sirius::op::build_batch_column_map({}, column_ids.size());

  SECTION("partition-only filter is discharged")
  {
    duckdb::TableFilterSet filters;
    filters.SetFilterByColumnIndex(
      duckdb::ProjectionIndex(0),
      sirius::test::constant_filter(duckdb::ExpressionType::COMPARE_EQUAL,
                                    duckdb::Value::BIGINT(1)));
    CHECK(sirius::op::convert_table_filters_to_expression(
            filters, column_ids, returned_types, batch_map, {0}) == nullptr);
  }

  SECTION("plain data filter produces a translatable expression")
  {
    duckdb::TableFilterSet filters;
    filters.SetFilterByColumnIndex(
      duckdb::ProjectionIndex(0),
      sirius::test::constant_filter(duckdb::ExpressionType::COMPARE_GREATERTHAN,
                                    duckdb::Value::BIGINT(1)));
    auto expression = sirius::op::convert_table_filters_to_expression(
      filters, column_ids, returned_types, batch_map);
    REQUIRE(expression);
    CHECK(sirius::ast::from_duckdb(*expression) != nullptr);
  }

  SECTION("unsupported data filter remains distinguishable from an empty conversion")
  {
    duckdb::TableFilterSet filters;
    filters.SetFilterByColumnIndex(duckdb::ProjectionIndex(0), make_untranslatable_filter());
    auto expression = sirius::op::convert_table_filters_to_expression(
      filters, column_ids, returned_types, batch_map);
    REQUIRE(expression);
    CHECK(sirius::ast::from_duckdb(*expression) == nullptr);
  }

  SECTION("partition and data filters retain the data predicate")
  {
    duckdb::TableFilterSet filters;
    filters.SetFilterByColumnIndex(
      duckdb::ProjectionIndex(0),
      sirius::test::constant_filter(duckdb::ExpressionType::COMPARE_EQUAL,
                                    duckdb::Value::BIGINT(1)));
    filters.SetFilterByColumnIndex(
      duckdb::ProjectionIndex(1),
      sirius::test::constant_filter(duckdb::ExpressionType::COMPARE_GREATERTHAN,
                                    duckdb::Value::BIGINT(2)));
    auto expression = sirius::op::convert_table_filters_to_expression(
      filters, column_ids, returned_types, batch_map, {0});
    REQUIRE(expression);
    CHECK(sirius::ast::from_duckdb(*expression) != nullptr);
  }
}

TEST_CASE("sirius_physical_table_scan fails closed for an untranslatable pushed-down filter",
          "[physical_table_scan][table_filter]")
{
  auto memory_manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space         = memory_manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space);

  std::vector<int64_t> filter_values{1, 2, 3};
  std::vector<int32_t> data_values{10, 20, 30};
  auto input_batch = make_two_column_batch<int64_t, int32_t>(
    *space, filter_values, data_values, cudf::type_id::INT32, std::nullopt);

  auto table_filters = duckdb::make_uniq<duckdb::TableFilterSet>();
  table_filters->SetFilterByColumnIndex(duckdb::ProjectionIndex(0), make_untranslatable_filter());
  duckdb::vector<duckdb::LogicalType> types{duckdb::LogicalType::BIGINT,
                                            duckdb::LogicalType::INTEGER};
  duckdb::vector<duckdb::ColumnIndex> column_ids{duckdb::ColumnIndex(0), duckdb::ColumnIndex(1)};
  duckdb::vector<duckdb::idx_t> projection_ids{0, 1};
  duckdb::vector<std::string> names{"filter_col", "data_col"};
  duckdb::vector<duckdb::Value> parameters;
  duckdb::virtual_column_map_t virtual_columns;
  duckdb::TableFunction table_function("test_scan", {}, nullptr, nullptr);

  sirius_physical_table_scan table_scan(sirius::from_duckdb_vec(types),
                                        duckdb::BoundTableFunction(table_function),
                                        nullptr,
                                        sirius::from_duckdb_vec(types),
                                        std::move(column_ids),
                                        std::move(projection_ids),
                                        std::move(names),
                                        std::move(table_filters),
                                        filter_values.size(),
                                        duckdb::ExtraOperatorInfo(),
                                        std::move(parameters),
                                        std::move(virtual_columns),
                                        /*projected_output_count=*/types.size());
  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{input_batch};

  CHECK_THROWS_WITH(
    table_scan.execute(pipelineable_operator_data(inputs), cudf::get_default_stream()),
    Catch::Matchers::ContainsSubstring("cannot evaluate pushed-down predicate"));
}

TEST_CASE(
  "sirius_physical_table_scan raises for an overflow in a pushed-down filter only on a "
  "row that no other filter excludes",
  "[physical_table_scan][table_filter][nvrtc_jit][sql_errors][filter_set]")
{
  auto memory_manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space         = memory_manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space);

  // The filter of column 0 overflows on row 1, and comes first in the scan's predicate.
  auto const excluded = GENERATE(true, false);
  CAPTURE(excluded);
  std::vector<int64_t> cast_values{100, beyond_integer, 7};
  std::vector<int32_t> small_values{1, excluded ? 5 : 1, 1};
  auto input_batch = make_two_column_batch<int64_t, int32_t>(
    *space, cast_values, small_values, cudf::type_id::INT32, std::nullopt);

  auto table_filters = duckdb::make_uniq<duckdb::TableFilterSet>();
  table_filters->SetFilterByColumnIndex(
    duckdb::ProjectionIndex(0),
    duckdb::make_uniq<duckdb::ExpressionFilter>(narrowing_cast_is_100(0)));
  table_filters->SetFilterByColumnIndex(duckdb::ProjectionIndex(1),
                                        duckdb::make_uniq<duckdb::ExpressionFilter>(is_below_2(0)));
  duckdb::vector<duckdb::LogicalType> types{duckdb::LogicalType::BIGINT,
                                            duckdb::LogicalType::INTEGER};
  duckdb::vector<duckdb::ColumnIndex> column_ids{duckdb::ColumnIndex(0), duckdb::ColumnIndex(1)};
  duckdb::vector<duckdb::idx_t> projection_ids{0, 1};
  duckdb::vector<std::string> names{"cast_col", "small_col"};
  duckdb::vector<duckdb::Value> parameters;
  duckdb::virtual_column_map_t virtual_columns;
  duckdb::TableFunction table_function("test_scan", {}, nullptr, nullptr);

  sirius_physical_table_scan table_scan(sirius::from_duckdb_vec(types),
                                        duckdb::BoundTableFunction(table_function),
                                        nullptr,
                                        sirius::from_duckdb_vec(types),
                                        std::move(column_ids),
                                        std::move(projection_ids),
                                        std::move(names),
                                        std::move(table_filters),
                                        cast_values.size(),
                                        duckdb::ExtraOperatorInfo(),
                                        std::move(parameters),
                                        std::move(virtual_columns),
                                        /*projected_output_count=*/types.size());
  table_scan.set_pipeline(make_nvrtc_jit_pipeline());
  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{input_batch};

  if (excluded) {
    auto outputs =
      table_scan.execute(pipelineable_operator_data(inputs), cudf::get_default_stream());
    auto const& batches =
      dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches();
    REQUIRE(batches.size() == 1);
    auto out_view = sirius::get_cudf_table_view(*batches[0]);
    CHECK(copy_column_to_host<int64_t>(out_view.column(0)) == std::vector<int64_t>{100});
    CHECK(copy_column_to_host<int32_t>(out_view.column(1)) == std::vector<int32_t>{1});
  } else {
    CHECK_THROWS_WITH(
      table_scan.execute(pipelineable_operator_data(inputs), cudf::get_default_stream()),
      Catch::Matchers::ContainsSubstring(narrowing_cast_site));
  }
}
