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

#include "helper/type_conversions.hpp"
#include "operator_test_utils.hpp"
#include "operator_type_traits.hpp"
#include "utils/utils.hpp"

#include <rmm/cuda_stream.hpp>

#include <cuda/stream>

#include <catch.hpp>
#include <duckdb/common/types/value.hpp>
#include <duckdb/planner/expression/bound_constant_expression.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <expression/ast/from_duckdb.hpp>
#include <expression/ast/node.hpp>
#include <op/sirius_physical_projection.hpp>

#include <memory>

using namespace duckdb;
using namespace sirius::op;
using namespace cucascade;
using namespace cucascade::memory;

namespace {

using namespace sirius::test::operator_utils;

// Translate a vector of DuckDB expressions into Sirius AST nodes (size/order
// preserved, null slot for an unsupported shape).
duckdb::vector<std::unique_ptr<sirius::ast::node>> translate_expressions(
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> exprs)
{
  duckdb::vector<std::unique_ptr<sirius::ast::node>> out;
  out.reserve(exprs.size());
  for (auto& e : exprs) {
    out.push_back(e ? sirius::ast::from_duckdb(*e) : nullptr);
  }
  return out;
}
}  // namespace

TEMPLATE_TEST_CASE("sirius_physical_projection executes on data_batch for multiple types",
                   "[physical_projection]",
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

  std::vector<int64_t> key_vals{10, 20, 30, 40};
  auto data_vals = Traits::sample_values();
  while (data_vals.size() < key_vals.size()) {
    data_vals.push_back(data_vals.back());
  }
  data_vals.resize(key_vals.size());

  std::shared_ptr<data_batch> input_batch;
  if constexpr (Traits::is_string) {
    input_batch = make_two_column_batch<int64_t, typename Traits::type>(
      *space, key_vals, data_vals, Traits::cudf_type, std::nullopt);
  } else if constexpr (Traits::is_decimal) {
    input_batch = make_two_column_batch<int64_t, typename Traits::type>(
      *space, key_vals, data_vals, Traits::cudf_type, Traits::scale, cudf::type_id::INT64);
  } else if constexpr (Traits::is_ts) {
    input_batch = make_two_column_batch<int64_t, typename Traits::type>(
      *space, key_vals, data_vals, Traits::cudf_type, std::nullopt);
  } else {
    input_batch = make_two_column_batch<int64_t, typename Traits::type>(
      *space, key_vals, data_vals, Traits::cudf_type, std::nullopt);
  }

  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> exprs;
  exprs.push_back(
    duckdb::make_uniq<BoundReferenceExpression>(Traits::logical_type(), 1));  // data column first
  exprs.push_back(duckdb::make_uniq<BoundReferenceExpression>(
    duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT), 0));  // key column second

  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(Traits::logical_type());
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));

  sirius_physical_projection projection(
    sirius::from_duckdb_vec(types), translate_expressions(std::move(exprs)), key_vals.size());

  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{input_batch};
  auto outputs =
    projection.execute(pipelineable_operator_data(inputs, 7), cudf::get_default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_position() == 7);
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);
  auto out_view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);

  auto host_data = copy_column_to_host<typename Traits::type>(out_view.column(0));
  auto host_keys = copy_column_to_host<int64_t>(out_view.column(1));

  auto logical = Traits::logical_type();
  // Projection should pass through values unchanged
  REQUIRE(host_data == data_vals);
  REQUIRE(host_keys == key_vals);
}

TEMPLATE_TEST_CASE("sirius_physical_projection can drop columns",
                   "[physical_projection][subset]",
                   int64_t)
{
  using Traits = gpu_type_traits<TestType>;

  auto memory_manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space         = memory_manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space);

  std::vector<int64_t> key_vals{10, 20, 30};
  auto data_vals = Traits::sample_values();
  while (data_vals.size() < key_vals.size()) {
    data_vals.push_back(data_vals.back());
  }
  data_vals.resize(key_vals.size());

  auto input_batch = make_two_column_batch<int64_t, typename Traits::type>(
    *space, key_vals, data_vals, Traits::cudf_type, std::nullopt);

  // Select only the data column
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> exprs;
  exprs.push_back(duckdb::make_uniq<BoundReferenceExpression>(Traits::logical_type(), 1));

  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(Traits::logical_type());

  sirius_physical_projection projection(
    sirius::from_duckdb_vec(types), translate_expressions(std::move(exprs)), key_vals.size());

  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{input_batch};
  auto outputs = projection.execute(pipelineable_operator_data(inputs), cudf::get_default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);
  auto out_view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);

  auto host_data = copy_column_to_host<typename Traits::type>(out_view.column(0));
  REQUIRE(host_data == data_vals);
}

TEMPLATE_TEST_CASE("sirius_physical_projection can duplicate/reorder columns",
                   "[physical_projection][reorder]",
                   int64_t)
{
  using Traits = gpu_type_traits<TestType>;

  auto memory_manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space         = memory_manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space);

  std::vector<int64_t> key_vals{100, 200, 300};
  auto data_vals = Traits::sample_values();
  while (data_vals.size() < key_vals.size()) {
    data_vals.push_back(data_vals.back());
  }
  data_vals.resize(key_vals.size());

  auto input_batch = make_two_column_batch<int64_t, typename Traits::type>(
    *space, key_vals, data_vals, Traits::cudf_type, std::nullopt);

  // Output order: key, data, key (duplicate)
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> exprs;
  exprs.push_back(duckdb::make_uniq<BoundReferenceExpression>(
    duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT), 0));
  exprs.push_back(duckdb::make_uniq<BoundReferenceExpression>(Traits::logical_type(), 1));
  exprs.push_back(duckdb::make_uniq<BoundReferenceExpression>(
    duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT), 0));

  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));
  types.push_back(Traits::logical_type());
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));

  sirius_physical_projection projection(
    sirius::from_duckdb_vec(types), translate_expressions(std::move(exprs)), key_vals.size());

  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{input_batch};
  auto outputs = projection.execute(pipelineable_operator_data(inputs), cudf::get_default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);
  auto out_view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);

  auto host_key0 = copy_column_to_host<int64_t>(out_view.column(0));
  auto host_data = copy_column_to_host<typename Traits::type>(out_view.column(1));
  auto host_key1 = copy_column_to_host<int64_t>(out_view.column(2));

  REQUIRE(host_key0 == key_vals);
  REQUIRE(host_key1 == key_vals);
  REQUIRE(host_data == data_vals);
}

namespace {
void check_projection_lifetime(bool mixed, bool prepared)
{
  auto memory_manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space         = memory_manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space);
  rmm::cuda_stream stream;
  std::vector<int64_t> keys{7, 8, 9}, data{70, 80, 90};
  auto make_input = [&] {
    return make_two_column_batch<int64_t, int64_t>(
      *space, keys, data, cudf::type_id::INT64, std::nullopt);
  };
  auto a = make_input(), b = make_input(), source = make_input();
  CAPTURE(mixed, prepared);
  // SELECT data, 42, key exercises the composite owner. SELECT key, data
  // exercises the simple owner with the same lifetime checks.
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> exprs;
  auto bigint = duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT);
  exprs.push_back(duckdb::make_uniq<BoundReferenceExpression>(bigint, mixed ? 1 : 0));
  if (mixed) exprs.push_back(duckdb::make_uniq<BoundConstantExpression>(duckdb::Value::BIGINT(42)));
  exprs.push_back(duckdb::make_uniq<BoundReferenceExpression>(bigint, mixed ? 0 : 1));
  duckdb::vector<duckdb::LogicalType> types(exprs.size(), bigint);
  sirius_physical_projection project(
    sirius::from_duckdb_vec(types), translate_expressions(std::move(exprs)), keys.size());
  std::shared_ptr<cucascade::data_batch> output;
  {
    pipelineable_operator_data input{{a, b, source}};
    if (prepared) input.prepare_for_processing(space, stream);
    auto result = project.execute(input, stream);
    auto const& batches =
      dynamic_cast<pipelineable_operator_data const&>(*result).get_data_batches();
    REQUIRE(batches.size() == 3);
    output = batches.back();
    stream.synchronize();
    // A prepared source and its view share one lock, even while both live.
    REQUIRE(source->get_read_only_count() == 1);
    if (prepared) {
      // Diagnostics can still borrow each promoted reader in input order.
      std::size_t visited = 0;
      input.visit_readers([&](std::size_t i, auto const& reader) {
        CHECK(i == visited);
        auto const& batch = input.get_data_batches().at(i);
        CHECK(reader.get_batch_id() == batch->get_batch_id());
        CHECK(batch->get_read_only_count() == 1);
        return ++visited < 2;
      });
      CHECK(visited == 2);
    }
  }
  REQUIRE(source->get_read_only_count() == 1);
  // Only the third view survives. The first two inputs can be converted
  // independently while the last is still protected against conversion.
  for (auto& released : {a, b}) {
    CHECK(released->get_read_only_count() == 0);
    CHECK(sirius::test::another_thread_can_lock_exclusively(released));
  }
  std::weak_ptr<cucascade::data_batch> first = a, second = b;
  a.reset();
  b.reset();
  CHECK(first.expired());
  CHECK(second.expired());
  CHECK_FALSE(sirius::test::another_thread_can_lock_exclusively(source));
  std::weak_ptr<cucascade::data_batch> backing = source;
  source.reset();
  stream.synchronize();
  auto view = sirius::get_cudf_table_view(*output);
  REQUIRE(view.num_columns() == (mixed ? 3 : 2));
  CHECK(copy_column_to_host<int64_t>(view.column(0)) == (mixed ? data : keys));
  if (mixed)
    CHECK(copy_column_to_host<int64_t>(view.column(1)) == std::vector<int64_t>(keys.size(), 42));
  CHECK(copy_column_to_host<int64_t>(view.column(view.num_columns() - 1)) == (mixed ? keys : data));
  output.reset();
  CHECK(backing.expired());
}
}  // namespace

TEST_CASE("sirius_physical_projection mixes evaluated and passthrough columns (path 3)",
          "[physical_projection][mixed]")
{
  check_projection_lifetime(true, GENERATE(false, true));
}

TEST_CASE("sirius_physical_projection passthrough output outlives input batch handle",
          "[physical_projection][lifetime]")
{
  check_projection_lifetime(false, GENERATE(false, true));
}
