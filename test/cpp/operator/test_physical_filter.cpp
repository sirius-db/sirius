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
#include <duckdb/planner/expression/bound_comparison_expression.hpp>
#include <duckdb/planner/expression/bound_conjunction_expression.hpp>
#include <duckdb/planner/expression/bound_constant_expression.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <expression/ast/from_duckdb.hpp>
#include <op/sirius_physical_filter.hpp>

using namespace duckdb;
using namespace sirius::op;
using namespace cucascade;
using namespace cucascade::memory;

namespace {

using namespace sirius::test::operator_utils;
}  // namespace

TEMPLATE_TEST_CASE("sirius_physical_filter executes on data_batch for multiple numeric types",
                   "[physical_filter]",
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

  auto filter_duckdb = duckdb::BoundComparisonExpression::Create(
    ExpressionType::COMPARE_GREATERTHAN,
    duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT),
                                                0),
    duckdb::make_uniq<BoundConstantExpression>(duckdb::Value::BIGINT(3)));
  auto filter_expr = sirius::ast::from_duckdb(*filter_duckdb);

  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));  // filter column
  types.push_back(Traits::logical_type());

  sirius_physical_filter filter(
    sirius::from_duckdb_vec(types), std::move(filter_expr), filter_vals.size());

  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{input_batch};
  auto outputs = filter.execute(pipelineable_operator_data(inputs, 7), cudf::get_default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_position() == 7);
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);
  auto out_view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);
  auto host_vals   = copy_column_to_host<typename Traits::type>(out_view.column(1));
  auto host_filter = copy_column_to_host<int64_t>(out_view.column(0));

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

TEST_CASE(
  "sirius_physical_filter evaluates the filters the planner split off a scan as a Filter "
  "Set",
  "[physical_filter][nvrtc_jit][sql_errors][filter_set]")
{
  auto memory_manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space         = memory_manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space);

  // The cast overflows on row 1, which `#1 < 2` excludes.
  std::vector<int64_t> cast_values{100, beyond_integer, 7};
  std::vector<int32_t> small_values{1, 5, 1};
  auto input_batch = make_two_column_batch<int64_t, int32_t>(
    *space, cast_values, small_values, cudf::type_id::INT32, std::nullopt);

  auto predicate =
    duckdb::make_uniq<duckdb::BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND);
  predicate->GetChildrenMutable().push_back(narrowing_cast_is_100(0));
  predicate->GetChildrenMutable().push_back(is_below_2(1));
  duckdb::vector<duckdb::LogicalType> types{duckdb::LogicalType::BIGINT,
                                            duckdb::LogicalType::INTEGER};
  sirius_physical_filter filter(
    sirius::from_duckdb_vec(types), sirius::ast::from_duckdb(*predicate), cast_values.size());
  filter.set_pipeline(make_nvrtc_jit_pipeline());
  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{input_batch};

  SECTION("split off a scan, the row another filter excludes raises nothing")
  {
    filter.is_filter_set = true;
    pipelineable_operator_data data(inputs);
    if (GENERATE(false, true)) data.prepare_for_processing(space, cudf::get_default_stream());
    auto outputs = filter.execute(data, cudf::get_default_stream());
    auto const& batches =
      dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches();
    REQUIRE(batches.size() == 1);
    auto out_view = sirius::get_cudf_table_view(*batches[0]);
    CHECK(copy_column_to_host<int64_t>(out_view.column(0)) == std::vector<int64_t>{100});
    CHECK(copy_column_to_host<int32_t>(out_view.column(1)) == std::vector<int32_t>{1});
  }

  SECTION("of a DuckDB FILTER operator, the cast runs first and raises")
  {
    CHECK_THROWS_WITH(
      filter.execute(pipelineable_operator_data(inputs), cudf::get_default_stream()),
      Catch::Matchers::ContainsSubstring(narrowing_cast_site));
  }
}
