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
 * @file test_physical_hash_join_output_batches.cpp
 * @brief sirius_physical_hash_join cuts a large output into several batches.
 *
 * A task whose output is larger than max_output_batch_bytes, and larger than its probe batch,
 * returns the same rows in several batches near that size, so batches do not grow from join to
 * join. Calling execute() with a probe and a build batch runs the STANDARD arm.
 */

#include "data/data_batch_utils.hpp"
#include "helper/type_conversions.hpp"
#include "operator_test_utils.hpp"
#include "utils/test_physical_operator.hpp"

#include <catch.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/operator/logical_comparison_join.hpp>
#include <op/sirius_physical_hash_join.hpp>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

using namespace duckdb;
using namespace sirius::op;
using namespace cucascade;
using namespace cucascade::memory;

namespace {

using namespace sirius::test::operator_utils;

/// The logical_join must outlive the hash_join because hash_join stores op.types by reference.
struct left_join_fixture {
  duckdb::unique_ptr<duckdb::LogicalComparisonJoin> logical_join;
  duckdb::unique_ptr<sirius_physical_hash_join> hash_join;
};

/// LEFT join on the first column. Output: left key, left payload, right key, right payload.
left_join_fixture create_left_join(uint64_t max_output_batch_bytes, bool unique_build_keys)
{
  left_join_fixture f;

  f.logical_join        = duckdb::make_uniq<duckdb::LogicalComparisonJoin>(duckdb::JoinType::LEFT);
  f.logical_join->types = {duckdb::LogicalType::INTEGER,
                           duckdb::LogicalType::INTEGER,
                           duckdb::LogicalType::INTEGER,
                           duckdb::LogicalType::INTEGER};

  auto two_ints = sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{
    duckdb::LogicalType::INTEGER, duckdb::LogicalType::INTEGER});
  auto left_child =
    duckdb::make_uniq<test_physical_operator>(SiriusPhysicalOperatorType::PROJECTION, two_ints, 0);
  auto right_child =
    duckdb::make_uniq<test_physical_operator>(SiriusPhysicalOperatorType::PROJECTION, two_ints, 0);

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
    duckdb::JoinType::LEFT,
    duckdb::vector<duckdb::idx_t>{},
    duckdb::vector<duckdb::idx_t>{},
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{}),
    1000);
  f.hash_join->max_output_batch_bytes = max_output_batch_bytes;
  f.hash_join->unique_build_keys      = unique_build_keys;

  size_t next_id           = 0;
  f.hash_join->operator_id = next_id++;
  for (auto& child : f.hash_join->children) {
    child->operator_id = next_id++;
  }
  return f;
}

memory_space* get_shared_mem_space()
{
  static auto manager = sirius::test::operator_utils::initialize_memory_manager();
  return manager->get_memory_space(Tier::GPU, 0);
}

std::shared_ptr<cucascade::data_batch> make_key_payload_batch(memory_space& space,
                                                              const std::vector<int32_t>& keys,
                                                              const std::vector<int32_t>& payload)
{
  return make_two_column_batch<int32_t, int32_t>(
    space, keys, payload, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32);
}

/// One output row: left key, left payload, right payload (nullopt when NULL-padded).
using out_row = std::tuple<int32_t, int32_t, std::optional<int32_t>>;

std::vector<out_row> rows_of(cucascade::data_batch& batch)
{
  auto view = sirius::get_cudf_table_view(batch);
  REQUIRE(view.num_columns() == 4);
  auto lk  = copy_column_to_host<int32_t>(view.column(0));
  auto lp  = copy_column_to_host<int32_t>(view.column(1));
  auto rp  = copy_column_to_host<int32_t>(view.column(3));
  auto rpv = copy_validity_to_host(view.column(3));

  std::vector<out_row> rows;
  for (size_t i = 0; i < lk.size(); ++i) {
    rows.emplace_back(lk[i], lp[i], rpv[i] ? std::optional<int32_t>{rp[i]} : std::nullopt);
  }
  return rows;
}

std::vector<std::shared_ptr<cucascade::data_batch>> run(
  left_join_fixture& f,
  std::shared_ptr<cucascade::data_batch> left,
  std::shared_ptr<cucascade::data_batch> right)
{
  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{std::move(left), std::move(right)};
  auto output =
    f.hash_join->execute(pipelineable_operator_data(inputs), cudf::get_default_stream());
  return dynamic_cast<const pipelineable_operator_data&>(*output).get_data_batches();
}

/// 1,000 probe rows over keys 0 to 99, ten rows per key; the payload is the row number.
std::shared_ptr<cucascade::data_batch> make_probe(memory_space& space)
{
  std::vector<int32_t> keys, payload;
  for (int32_t i = 0; i < 1000; ++i) {
    keys.push_back(i % 100);
    payload.push_back(i);
  }
  return make_key_payload_batch(space, keys, payload);
}

}  // namespace

TEST_CASE("sirius_physical_hash_join cuts an output larger than its probe batch into batches",
          "[physical_hash_join_output_batches]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  // Keys 0 to 49 match four build rows each, keys 50 to 99 none: 2,500 output rows of 16 bytes
  // from a probe batch of 8,000 bytes.
  std::vector<int32_t> build_keys, build_payload;
  std::vector<out_row> expected;
  for (int32_t k = 0; k < 50; ++k) {
    for (int32_t j = 0; j < 4; ++j) {
      build_keys.push_back(k);
      build_payload.push_back(1000 * k + j);
    }
  }
  for (int32_t i = 0; i < 1000; ++i) {
    auto const k = i % 100;
    if (k >= 50) {
      expected.emplace_back(k, i, std::nullopt);
      continue;
    }
    for (int32_t j = 0; j < 4; ++j) {
      expected.emplace_back(k, i, 1000 * k + j);
    }
  }
  std::sort(expected.begin(), expected.end());

  auto const all_rows = [](std::vector<std::shared_ptr<cucascade::data_batch>> const& batches) {
    std::vector<out_row> rows;
    for (auto const& batch : batches) {
      auto const part = rows_of(*batch);
      rows.insert(rows.end(), part.begin(), part.end());
    }
    std::sort(rows.begin(), rows.end());
    return rows;
  };

  SECTION("the limit off keeps one batch")
  {
    auto f = create_left_join(0, false);
    auto batches =
      run(f, make_probe(*space), make_key_payload_batch(*space, build_keys, build_payload));
    REQUIRE(batches.size() == 1);
    CHECK(all_rows(batches) == expected);
  }

  SECTION("a limit below the probe batch cuts the output to batches near the probe batch's size")
  {
    auto probe             = make_probe(*space);
    auto const probe_bytes = sirius::get_batch_rows_and_bytes(*probe).bytes;
    auto f                 = create_left_join(1, false);
    auto batches = run(f, probe, make_key_payload_batch(*space, build_keys, build_payload));
    REQUIRE(batches.size() >= 4);
    for (auto const& batch : batches) {
      CHECK(sirius::get_batch_rows_and_bytes(*batch).bytes <= probe_bytes + probe_bytes / 8);
    }
    CHECK(all_rows(batches) == expected);
  }

  SECTION("a limit above the output keeps one batch")
  {
    auto f = create_left_join(uint64_t{1} << 30, false);
    auto batches =
      run(f, make_probe(*space), make_key_payload_batch(*space, build_keys, build_payload));
    REQUIRE(batches.size() == 1);
    CHECK(all_rows(batches) == expected);
  }
}

TEST_CASE("sirius_physical_hash_join cuts the output of a join on unique build keys in probe order",
          "[physical_hash_join_output_batches]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  // One build row for each of keys 0 to 49: 1,000 output rows, twice the bytes of the probe batch.
  std::vector<int32_t> build_keys, build_payload;
  for (int32_t k = 0; k < 50; ++k) {
    build_keys.push_back(k);
    build_payload.push_back(1000 * k);
  }

  auto f = create_left_join(1, true);
  auto batches =
    run(f, make_probe(*space), make_key_payload_batch(*space, build_keys, build_payload));
  REQUIRE(batches.size() == 2);

  std::vector<out_row> rows;
  for (auto const& batch : batches) {
    auto const part = rows_of(*batch);
    rows.insert(rows.end(), part.begin(), part.end());
  }
  REQUIRE(rows.size() == 1000);
  for (int32_t i = 0; i < 1000; ++i) {
    auto const k = i % 100;
    CHECK(rows[i] == out_row{k, i, k < 50 ? std::optional<int32_t>{1000 * k} : std::nullopt});
  }
}
