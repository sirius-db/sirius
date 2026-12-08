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

#include "helper/type_conversions.hpp"
#include "operator_test_utils.hpp"
#include "utils/test_physical_operator.hpp"

#include <catch.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/operator/logical_comparison_join.hpp>
#include <op/sirius_physical_hash_join.hpp>
#include <sirius_config.hpp>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

using namespace duckdb;
using namespace sirius::op;
using namespace sirius::test::operator_utils;

namespace {

constexpr int32_t num_keys       = 10;
constexpr int32_t num_left_rows  = 200;
constexpr int32_t num_right_rows = 50;
constexpr uint64_t one_slice     = 1ULL << 40;
constexpr uint64_t tiny_batch    = 4096;
constexpr std::size_t inner_rows = num_left_rows * (num_right_rows / num_keys);

struct join_fixture {
  duckdb::unique_ptr<duckdb::LogicalComparisonJoin> logical_join;
  duckdb::unique_ptr<sirius_physical_hash_join> hash_join;
};

//! `left.key = right.key` with left {key INTEGER, payload VARCHAR} and right {key INTEGER, value
//! INTEGER}. INNER outputs every left and right column; SEMI outputs the left columns.
join_fixture make_join(duckdb::JoinType join_type, uint64_t hash_partition_bytes)
{
  join_fixture f;
  f.logical_join        = duckdb::make_uniq<duckdb::LogicalComparisonJoin>(join_type);
  f.logical_join->types = {duckdb::LogicalType::INTEGER, duckdb::LogicalType::VARCHAR};
  if (join_type == duckdb::JoinType::INNER) {
    f.logical_join->types.push_back(duckdb::LogicalType::INTEGER);
    f.logical_join->types.push_back(duckdb::LogicalType::INTEGER);
  }

  auto left_child = duckdb::make_uniq<test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER,
                                                                duckdb::LogicalType::VARCHAR}),
    0);
  auto right_child = duckdb::make_uniq<test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER,
                                                                duckdb::LogicalType::INTEGER}),
    0);

  duckdb::vector<duckdb::JoinCondition> conditions;
  conditions.emplace_back(
    duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
    duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
    duckdb::ExpressionType::COMPARE_EQUAL);

  f.hash_join = duckdb::make_uniq<sirius_physical_hash_join>(
    *f.logical_join,
    std::move(left_child),
    std::move(right_child),
    sirius::wrap_join_conditions(std::move(conditions)),
    join_type,
    duckdb::vector<duckdb::idx_t>{},
    duckdb::vector<duckdb::idx_t>{},
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{}),
    1000,
    sirius::config::DEFAULT_MAX_BUILD_HASH_TABLE_BYTES,
    dynamic_filter_publish_plan{},
    hash_partition_bytes);
  f.hash_join->operator_id              = 0;
  f.hash_join->children[0]->operator_id = 1;
  f.hash_join->children[1]->operator_id = 2;
  return f;
}

std::vector<std::shared_ptr<cucascade::data_batch>> make_inputs(
  cucascade::memory::memory_space& space)
{
  std::vector<int32_t> left_keys;
  std::vector<std::string> payloads;
  for (int32_t i = 0; i < num_left_rows; ++i) {
    left_keys.push_back(i % num_keys);
    payloads.push_back("left row " + std::to_string(i) + " with a longer payload");
  }
  std::vector<int32_t> right_keys, right_values;
  for (int32_t i = 0; i < num_right_rows; ++i) {
    right_keys.push_back(i % num_keys);
    right_values.push_back(1000 + i);
  }
  auto left = concatenate_batches_horizontal(
    {make_numeric_batch<int32_t>(space, left_keys, cudf::type_id::INT32),
     make_string_batch(space, payloads)},
    space);
  auto right = make_two_column_batch<int32_t, int32_t>(
    space, right_keys, right_values, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32);
  return {left, right};
}

//! The number of output batches of @p join over the inputs, and its output rows, sorted because
//! the order of a hash join's matches is unspecified.
struct join_output {
  std::size_t num_batches = 0;
  std::vector<std::string> rows;
};

join_output run(sirius_physical_hash_join& join, cucascade::memory::memory_space& space)
{
  auto outputs = join.execute(pipelineable_operator_data(make_inputs(space)), default_stream());
  auto const& batches =
    dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches();
  join_output result;
  result.num_batches = batches.size();
  for (auto const& batch : batches) {
    auto const view = sirius::get_cudf_table_view(*batch);
    std::vector<std::string> rows(view.num_rows());
    for (cudf::size_type col = 0; col < view.num_columns(); ++col) {
      if (col == 1) {
        auto const values = copy_column_to_host<std::string>(view.column(col));
        for (std::size_t row = 0; row < rows.size(); ++row) {
          rows[row] += values[row] + "|";
        }
      } else {
        auto const values = copy_column_to_host<int32_t>(view.column(col));
        for (std::size_t row = 0; row < rows.size(); ++row) {
          rows[row] += std::to_string(values[row]) + "|";
        }
      }
    }
    result.rows.insert(result.rows.end(), rows.begin(), rows.end());
  }
  std::sort(result.rows.begin(), result.rows.end());
  return result;
}

}  // namespace

TEST_CASE("hash join splits an output above hash_partition_bytes into row slices",
          "[physical_hash_join][hash_join_output_slices]")
{
  auto& space = *get_default_gpu_space();
  auto whole  = make_join(duckdb::JoinType::INNER, one_slice);
  auto sliced = make_join(duckdb::JoinType::INNER, tiny_batch);

  auto const expected = run(*whole.hash_join, space);
  auto const actual   = run(*sliced.hash_join, space);

  REQUIRE(expected.num_batches == 1);
  REQUIRE(expected.rows.size() == inner_rows);
  CHECK(actual.num_batches > 1);
  CHECK(actual.rows == expected.rows);
}

TEST_CASE("SEMI join output slices gather only the left side",
          "[physical_hash_join][hash_join_output_slices]")
{
  auto& space = *get_default_gpu_space();
  auto whole  = make_join(duckdb::JoinType::SEMI, one_slice);
  auto sliced = make_join(duckdb::JoinType::SEMI, 512);

  auto const expected = run(*whole.hash_join, space);
  auto const actual   = run(*sliced.hash_join, space);

  REQUIRE(expected.num_batches == 1);
  REQUIRE(expected.rows.size() == static_cast<std::size_t>(num_left_rows));
  CHECK(actual.num_batches > 1);
  CHECK(actual.rows == expected.rows);
}
