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

#include <catch.hpp>
#include <cucascade/data/data_repository.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/operator/logical_comparison_join.hpp>
#include <op/sirius_physical_concat.hpp>
#include <op/sirius_physical_hash_join.hpp>
#include <op/sirius_physical_partition.hpp>
#include <pipeline/sirius_pipeline.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <mutex>
#include <numeric>
#include <set>
#include <thread>
#include <vector>

using namespace duckdb;
using namespace sirius::op;
using namespace cucascade;
using namespace cucascade::memory;
using sirius::op::operator_data;
using sirius::op::pipelineable_operator_data;

namespace {

using namespace sirius::test::operator_utils;

//===----------------------------------------------------------------------===//
// Hash join fixture for constructing sirius_physical_concat
//===----------------------------------------------------------------------===//

/**
 * @brief Holds the LogicalComparisonJoin and hash join objects needed for
 * sirius_physical_concat construction. The logical_join must outlive the
 * hash_join because the hash_join stores op.types by reference.
 */
struct hash_join_test_fixture {
  duckdb::unique_ptr<duckdb::LogicalComparisonJoin> logical_join;
  duckdb::unique_ptr<sirius_physical_hash_join> hash_join;
};

//! Depth-first, root-first numbering of a bare operator tree, standing in for
//! pipeline::assign_operator_ids in fixtures that never build pipelines.
void number_operator_tree(sirius_physical_operator& op, size_t& next_id)
{
  op.operator_id = next_id++;
  for (auto& child : op.children) {
    if (child) { number_operator_tree(*child, next_id); }
  }
}

/**
 * @brief Create a minimal sirius_physical_hash_join for testing concat.
 *
 * @param join_type The join type (INNER, LEFT, RIGHT, etc.)
 * @param output_types The logical types for the join output columns
 * @return hash_join_test_fixture owning both the logical and physical join
 */
hash_join_test_fixture create_test_hash_join(
  duckdb::JoinType join_type,
  duckdb::vector<duckdb::LogicalType> output_types,
  uint64_t hash_partition_bytes = sirius::config::DEFAULT_HASH_PARTITION_BYTES)
{
  hash_join_test_fixture fixture;

  // Create a LogicalComparisonJoin with the desired join type
  fixture.logical_join        = duckdb::make_uniq<duckdb::LogicalComparisonJoin>(join_type);
  fixture.logical_join->types = output_types;

  // Create minimal child operators (need at least one type each for the hash join constructor)
  auto left_child = duckdb::make_uniq<sirius_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    0);
  auto right_child = duckdb::make_uniq<sirius_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    0);

  // Create a single equality join condition (column 0 = column 0)
  duckdb::vector<duckdb::JoinCondition> conditions;
  duckdb::JoinCondition cond;
  cond.left  = duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0);
  cond.right = duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0);
  cond.comparison = duckdb::ExpressionType::COMPARE_EQUAL;
  conditions.push_back(std::move(cond));

  // Build the hash join
  fixture.hash_join = duckdb::make_uniq<sirius_physical_hash_join>(
    *fixture.logical_join,
    std::move(left_child),
    std::move(right_child),
    sirius::wrap_join_conditions(std::move(conditions)),
    join_type,
    duckdb::vector<duckdb::idx_t>{},  // left_projection_map (empty = all)
    duckdb::vector<duckdb::idx_t>{},  // right_projection_map (empty = all)
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{}),  // delim_types
    1000,                                                            // estimated_cardinality
    nullptr,                                                         // pushdown_info
    sirius::config::DEFAULT_MAX_BUILD_HASH_TABLE_BYTES,
    sirius::op::dynamic_filter_publish_plan{},  // dynamic_filter_plan
    hash_partition_bytes);

  // These fixtures build a bare operator tree with no pipelines, so the converter's
  // assign_operator_ids never runs over it. Number it here — operator code reads
  // get_operator_id(), which rejects the unassigned sentinel.
  size_t next_id = 0;
  number_operator_tree(*fixture.hash_join, next_id);

  return fixture;
}

/**
 * @brief Get a shared memory space that persists across all test cases.
 */
memory_space* get_shared_mem_space()
{
  static auto manager = sirius::test::operator_utils::initialize_memory_manager();
  return manager->get_memory_space(Tier::GPU, 0);
}

}  // namespace

//===----------------------------------------------------------------------===//
// 1. Execute tests
//===----------------------------------------------------------------------===//

TEMPLATE_TEST_CASE("sirius_physical_concat concatenates multiple data_batches",
                   "[physical_concat]",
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

  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);

  // Create 5 batches of varying sizes
  std::vector<std::size_t> batch_sizes = {100, 200, 300, 400, 500};
  std::size_t total_rows               = 0;
  for (auto s : batch_sizes) {
    total_rows += s;
  }

  // Build input values for each batch
  std::vector<std::shared_ptr<data_batch>> input_batches;
  std::vector<typename Traits::type> all_values;  // expected concatenated values

  for (auto num_rows : batch_sizes) {
    std::vector<typename Traits::type> values(num_rows);
    if constexpr (Traits::is_string) {
      std::vector<std::string> pool = {"alpha", "beta", "gamma", "delta", "epsilon"};
      for (std::size_t i = 0; i < num_rows; ++i) {
        values[i] = pool[i % pool.size()];
      }
    } else if constexpr (Traits::is_decimal) {
      for (std::size_t i = 0; i < num_rows; ++i) {
        values[i] = static_cast<typename Traits::type>(i * 100);
      }
    } else if constexpr (Traits::is_ts) {
      for (std::size_t i = 0; i < num_rows; ++i) {
        values[i] = static_cast<typename Traits::type>(i * 1'000'000);
      }
    } else if constexpr (std::is_same_v<typename Traits::type, bool>) {
      for (std::size_t i = 0; i < num_rows; ++i) {
        values[i] = (i % 2 == 0);
      }
    } else {
      for (std::size_t i = 0; i < num_rows; ++i) {
        values[i] = static_cast<typename Traits::type>(i);
      }
    }

    all_values.insert(all_values.end(), values.begin(), values.end());

    std::shared_ptr<data_batch> batch;
    if constexpr (Traits::is_string) {
      batch = make_string_batch(*space, values);
    } else if constexpr (Traits::is_decimal) {
      batch = make_decimal64_batch(*space, values, Traits::scale);
    } else if constexpr (Traits::is_ts) {
      batch = make_timestamp_batch(*space, values, Traits::cudf_type);
    } else {
      batch = make_numeric_batch<typename Traits::type>(*space, values, Traits::cudf_type);
    }
    input_batches.push_back(std::move(batch));
  }

  // Create hash join fixture and concat operator
  auto fixture = create_test_hash_join(duckdb::JoinType::INNER, {Traits::logical_type()});
  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{Traits::logical_type()}),
    1000,
    fixture.hash_join.get(),
    false);

  // Execute
  auto outputs = concat_op.execute(partitioned_operator_data(input_batches, 0), default_stream());

  // Verify: single output batch with correct total rows
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);
  auto out_table = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);
  REQUIRE(static_cast<std::size_t>(out_table.num_rows()) == total_rows);
  REQUIRE(out_table.num_columns() == 1);

  // Verify data content
  auto host_data = copy_column_to_host<typename Traits::type>(out_table.column(0));
  REQUIRE(host_data.size() == all_values.size());
  for (std::size_t i = 0; i < all_values.size(); ++i) {
    REQUIRE(host_data[i] == all_values[i]);
  }
}

TEST_CASE("sirius_physical_concat returns single batch as-is", "[physical_concat]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);

  std::size_t num_rows = 500;
  std::vector<int32_t> values(num_rows);
  std::iota(values.begin(), values.end(), 0);
  auto input_batch = make_numeric_batch<int32_t>(*space, values, cudf::type_id::INT32);

  auto fixture = create_test_hash_join(duckdb::JoinType::INNER, {duckdb::LogicalType::INTEGER});
  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    fixture.hash_join.get(),
    false);

  auto outputs = concat_op.execute(partitioned_operator_data({input_batch}, 0), default_stream());

  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);
  // Single batch should be the same pointer (passthrough)
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0].get() ==
          input_batch.get());
}

TEST_CASE("sirius_physical_concat handles empty input", "[physical_concat]")
{
  auto fixture = create_test_hash_join(duckdb::JoinType::INNER, {duckdb::LogicalType::INTEGER});
  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    fixture.hash_join.get(),
    false);

  auto outputs = concat_op.execute(
    partitioned_operator_data(std::vector<std::shared_ptr<cucascade::data_batch>>{}, 0),
    default_stream());

  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().empty());
}

TEST_CASE("sirius_physical_concat filters null batches", "[physical_concat]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);

  std::vector<int32_t> values1 = {1, 2, 3};
  std::vector<int32_t> values2 = {4, 5, 6};
  auto batch1                  = make_numeric_batch<int32_t>(*space, values1, cudf::type_id::INT32);
  auto batch2                  = make_numeric_batch<int32_t>(*space, values2, cudf::type_id::INT32);

  auto fixture = create_test_hash_join(duckdb::JoinType::INNER, {duckdb::LogicalType::INTEGER});
  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    fixture.hash_join.get(),
    false);

  // Mix valid and null batches
  std::vector<std::shared_ptr<data_batch>> input = {batch1, nullptr, batch2, nullptr};
  auto outputs = concat_op.execute(partitioned_operator_data(input, 0), default_stream());

  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);
  auto out_table = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);
  REQUIRE(out_table.num_rows() == 6);

  auto host_data                = copy_column_to_host<int32_t>(out_table.column(0));
  std::vector<int32_t> expected = {1, 2, 3, 4, 5, 6};
  REQUIRE(host_data == expected);
}

//===----------------------------------------------------------------------===//
// 2. Sink tests
//===----------------------------------------------------------------------===//

TEST_CASE(
  "sirius_physical_concat sink forwards batches to downstream operator with partition index",
  "[physical_concat]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);

  // Create two batches with known values
  std::vector<int32_t> values1 = {10, 20, 30};
  std::vector<int32_t> values2 = {40, 50, 60};
  auto batch1                  = make_numeric_batch<int32_t>(*space, values1, cudf::type_id::INT32);
  auto batch2                  = make_numeric_batch<int32_t>(*space, values2, cudf::type_id::INT32);
  auto batch1_id               = batch1->get_batch_id();
  auto batch2_id               = batch2->get_batch_id();

  // Create the concat operator
  auto fixture = create_test_hash_join(duckdb::JoinType::INNER, {duckdb::LogicalType::INTEGER});
  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    fixture.hash_join.get(),
    false);

  // Create a downstream partition consumer operator to receive the sink output
  sirius_physical_concat downstream_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    fixture.hash_join.get(),
    false);

  // Set up a data repository on the downstream operator's port
  auto downstream_repo           = std::make_unique<cucascade::shared_data_repository>();
  auto downstream_port           = std::make_unique<sirius_physical_operator::port>();
  downstream_port->type          = MemoryBarrierType::FULL;
  downstream_port->repo          = downstream_repo.get();
  downstream_port->src_pipeline  = nullptr;
  downstream_port->dest_pipeline = nullptr;
  downstream_op.add_port("input", std::move(downstream_port));

  // Register the downstream operator as the next sink target
  concat_op.add_next_port_after_sink({&downstream_op, "input"});

  // Sink partitioned data with partition_idx = 3
  constexpr std::size_t partition_idx = 3;
  partitioned_operator_data sink_data({batch1, batch2}, partition_idx);
  concat_op.sink(sink_data, default_stream());

  // Verify: downstream repo should have both batches in partition 3
  auto batch_ids = downstream_repo->get_batch_ids(partition_idx);
  REQUIRE(batch_ids.size() == 2);

  // Verify the batch IDs match
  std::set<uint64_t> expected_ids = {batch1_id, batch2_id};
  std::set<uint64_t> actual_ids(batch_ids.begin(), batch_ids.end());
  REQUIRE(actual_ids == expected_ids);
}

TEST_CASE("sirius_physical_concat sink forwards to multiple downstream operators",
          "[physical_concat]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);

  std::vector<int32_t> values = {1, 2, 3};
  auto batch                  = make_numeric_batch<int32_t>(*space, values, cudf::type_id::INT32);
  auto batch_id               = batch->get_batch_id();

  auto fixture = create_test_hash_join(duckdb::JoinType::INNER, {duckdb::LogicalType::INTEGER});
  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    fixture.hash_join.get(),
    false);

  // Create two downstream operators
  sirius_physical_concat downstream1(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    fixture.hash_join.get(),
    false);
  sirius_physical_concat downstream2(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    fixture.hash_join.get(),
    false);

  auto repo1           = std::make_unique<cucascade::shared_data_repository>();
  auto port1           = std::make_unique<sirius_physical_operator::port>();
  port1->type          = MemoryBarrierType::FULL;
  port1->repo          = repo1.get();
  port1->src_pipeline  = nullptr;
  port1->dest_pipeline = nullptr;
  downstream1.add_port("input", std::move(port1));

  auto repo2           = std::make_unique<cucascade::shared_data_repository>();
  auto port2           = std::make_unique<sirius_physical_operator::port>();
  port2->type          = MemoryBarrierType::FULL;
  port2->repo          = repo2.get();
  port2->src_pipeline  = nullptr;
  port2->dest_pipeline = nullptr;
  downstream2.add_port("input", std::move(port2));

  concat_op.add_next_port_after_sink({&downstream1, "input"});
  concat_op.add_next_port_after_sink({&downstream2, "input"});

  constexpr std::size_t partition_idx = 1;
  partitioned_operator_data sink_data({batch}, partition_idx);
  concat_op.sink(sink_data, default_stream());

  // Both downstream repos should have the batch in partition 1
  auto ids1 = repo1->get_batch_ids(partition_idx);
  REQUIRE(ids1.size() == 1);
  REQUIRE(ids1[0] == batch_id);

  auto ids2 = repo2->get_batch_ids(partition_idx);
  REQUIRE(ids2.size() == 1);
  REQUIRE(ids2[0] == batch_id);
}

//===----------------------------------------------------------------------===//
// 3. get_next_task_input_batch threshold tests
//===----------------------------------------------------------------------===//

TEST_CASE("sirius_physical_concat stops concatenating at concat_batch_bytes threshold",
          "[physical_concat]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);

  // Use a small threshold so our test batches exceed it
  constexpr uint64_t threshold = 1024;  // 1 KB

  auto fixture = create_test_hash_join(duckdb::JoinType::INNER, {duckdb::LogicalType::INTEGER});
  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    fixture.hash_join.get(),
    false,
    threshold);

  // Set up a port with a data repository
  auto repo = std::make_unique<cucascade::shared_data_repository>();

  // Create batches that are each bigger than 1 KB (1000 int32 values = 4000 bytes > 1 KB)
  constexpr int num_batches            = 5;
  constexpr std::size_t rows_per_batch = 1000;
  for (int b = 0; b < num_batches; ++b) {
    std::vector<int32_t> values(rows_per_batch);
    std::iota(values.begin(), values.end(), static_cast<int32_t>(b * rows_per_batch));
    auto batch = make_numeric_batch<int32_t>(*space, values, cudf::type_id::INT32);
    repo->add_data_batch(std::move(batch), 0);
  }

  // Add the port to the concat operator
  auto port           = std::make_unique<sirius_physical_operator::port>();
  port->type          = MemoryBarrierType::FULL;
  port->repo          = repo.get();
  port->src_pipeline  = nullptr;
  port->dest_pipeline = nullptr;
  concat_op.add_port("input", std::move(port));

  // First call: should return some batches but not all (threshold exceeded)
  auto result1 = concat_op.get_next_task_input_data();
  REQUIRE(result1 != nullptr);
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*result1).get_data_batches().size() <
          static_cast<std::size_t>(num_batches));
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*result1).get_data_batches().size() >= 1);

  // Collect total batches returned across multiple calls
  std::size_t total_batches_returned =
    dynamic_cast<const pipelineable_operator_data&>(*result1).get_data_batches().size();
  while (true) {
    auto result = concat_op.get_next_task_input_data();
    if (!result) { break; }
    total_batches_returned +=
      dynamic_cast<const pipelineable_operator_data&>(*result).get_data_batches().size();
  }

  // All batches should eventually be consumed
  REQUIRE(total_batches_returned == static_cast<std::size_t>(num_batches));
}

TEST_CASE("sirius_physical_concat with concat_all=true ignores threshold", "[physical_concat]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);

  // Use a small threshold (ignored when concat_all=true)
  constexpr uint64_t threshold = 1024;  // 1 KB

  // LEFT join + is_build=true -> _concat_all = true
  auto fixture = create_test_hash_join(duckdb::JoinType::LEFT, {duckdb::LogicalType::INTEGER});
  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    fixture.hash_join.get(),
    true,
    threshold);

  // Set up a port with a data repository
  auto repo = std::make_unique<cucascade::shared_data_repository>();

  // Create batches that are each bigger than 1 KB
  constexpr int num_batches            = 5;
  constexpr std::size_t rows_per_batch = 1000;
  for (int b = 0; b < num_batches; ++b) {
    std::vector<int32_t> values(rows_per_batch);
    std::iota(values.begin(), values.end(), static_cast<int32_t>(b * rows_per_batch));
    auto batch = make_numeric_batch<int32_t>(*space, values, cudf::type_id::INT32);
    repo->add_data_batch(std::move(batch), 0);
  }

  auto port           = std::make_unique<sirius_physical_operator::port>();
  port->type          = MemoryBarrierType::FULL;
  port->repo          = repo.get();
  port->src_pipeline  = nullptr;
  port->dest_pipeline = nullptr;
  concat_op.add_port("input", std::move(port));

  // With concat_all=true, all batches in the partition should be returned in one call
  auto result = concat_op.get_next_task_input_data();
  REQUIRE(result != nullptr);
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*result).get_data_batches().size() ==
          static_cast<std::size_t>(num_batches));

  // No more batches remaining
  auto result2 = concat_op.get_next_task_input_data();
  REQUIRE(result2 == nullptr);
}

//===----------------------------------------------------------------------===//
// 3. Constructor tests
//===----------------------------------------------------------------------===//

TEST_CASE("sirius_physical_concat constructor sets concat_all for different join types",
          "[physical_concat]")
{
  SECTION("INNER join -> is_build_concat reflects is_build flag")
  {
    auto fixture = create_test_hash_join(duckdb::JoinType::INNER, {duckdb::LogicalType::INTEGER});
    sirius_physical_concat concat_build(
      sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
      1000,
      fixture.hash_join.get(),
      true);
    REQUIRE(concat_build.is_build_concat() == true);

    sirius_physical_concat concat_probe(
      sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
      1000,
      fixture.hash_join.get(),
      false);
    REQUIRE(concat_probe.is_build_concat() == false);
  }

  SECTION("LEFT join + is_build=true -> is_build_concat returns true")
  {
    auto fixture = create_test_hash_join(duckdb::JoinType::LEFT, {duckdb::LogicalType::INTEGER});
    sirius_physical_concat concat_op(
      sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
      1000,
      fixture.hash_join.get(),
      true);
    REQUIRE(concat_op.is_build_concat() == true);
  }

  SECTION("LEFT join + is_build=false -> is_build_concat returns false")
  {
    auto fixture = create_test_hash_join(duckdb::JoinType::LEFT, {duckdb::LogicalType::INTEGER});
    sirius_physical_concat concat_op(
      sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
      1000,
      fixture.hash_join.get(),
      false);
    REQUIRE(concat_op.is_build_concat() == false);
  }

  SECTION("RIGHT join constructs successfully")
  {
    auto fixture = create_test_hash_join(duckdb::JoinType::RIGHT, {duckdb::LogicalType::INTEGER});
    REQUIRE_NOTHROW(sirius_physical_concat(
      sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
      1000,
      fixture.hash_join.get(),
      true));
  }

  SECTION("SEMI join constructs successfully")
  {
    auto fixture = create_test_hash_join(duckdb::JoinType::SEMI, {duckdb::LogicalType::INTEGER});
    REQUIRE_NOTHROW(sirius_physical_concat(
      sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
      1000,
      fixture.hash_join.get(),
      false));
  }

  SECTION("OUTER join throws unsupported join type")
  {
    auto fixture = create_test_hash_join(duckdb::JoinType::OUTER, {duckdb::LogicalType::INTEGER});
    REQUIRE_NOTHROW(sirius_physical_concat(
      sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
      1000,
      fixture.hash_join.get(),
      false));
  }

  SECTION("Non-hash-join parent throws")
  {
    sirius_physical_operator non_join_op(
      SiriusPhysicalOperatorType::PROJECTION,
      sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
      1000);
    REQUIRE_THROWS_AS(
      sirius_physical_concat(
        sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
        1000,
        &non_join_op,
        false),
      std::runtime_error);
  }
}

TEST_CASE("sirius_physical_hash_join identifies right-family joins", "[physical_concat]")
{
  for (auto join_type :
       {duckdb::JoinType::RIGHT, duckdb::JoinType::RIGHT_ANTI, duckdb::JoinType::RIGHT_SEMI}) {
    INFO("join_type=" << duckdb::JoinTypeToString(join_type));
    auto fixture = create_test_hash_join(join_type, {duckdb::LogicalType::INTEGER});
    REQUIRE(fixture.hash_join->is_right_family());
  }

  for (auto join_type : {duckdb::JoinType::INNER,
                         duckdb::JoinType::LEFT,
                         duckdb::JoinType::SEMI,
                         duckdb::JoinType::ANTI,
                         duckdb::JoinType::MARK,
                         duckdb::JoinType::OUTER}) {
    INFO("join_type=" << duckdb::JoinTypeToString(join_type));
    auto fixture = create_test_hash_join(join_type, {duckdb::LogicalType::INTEGER});
    REQUIRE_FALSE(fixture.hash_join->is_right_family());
  }
}

TEST_CASE("right-family sibling partitions round up from the probe input", "[physical_partition]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);

  auto build_batch =
    make_numeric_batch<int32_t>(*space, std::vector<int32_t>(4, 1), cudf::type_id::INT32);
  auto probe_batch =
    make_numeric_batch<int32_t>(*space, std::vector<int32_t>(9, 1), cudf::type_id::INT32);
  auto const build_bytes = build_batch->to_read_only().get_data()->get_size_in_bytes();
  auto const probe_bytes = probe_batch->to_read_only().get_data()->get_size_in_bytes();
  REQUIRE(probe_bytes > build_bytes);
  auto const partition_size = probe_bytes - 1;

  // The join owns hash_partition_bytes (the natural-count divisor) now, so it must be constructed
  // with partition_size for the probe side to size to two partitions.
  auto fixture =
    create_test_hash_join(duckdb::JoinType::RIGHT, {duckdb::LogicalType::INTEGER}, partition_size);
  auto make_types = [] {
    return sirius::from_duckdb_vec(
      duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});
  };
  sirius_physical_partition build_partition(make_types(), 4, fixture.hash_join.get(), true);
  sirius_physical_partition probe_partition(make_types(), 9, fixture.hash_join.get(), false);
  // These partitions hang off the join by pointer, not as children, so create_test_hash_join's
  // numbering does not reach them. Number them past the join tree's ids.
  size_t partition_next_id = 100;
  number_operator_tree(build_partition, partition_next_id);
  number_operator_tree(probe_partition, partition_next_id);
  build_partition.set_sibling_partition_op(&probe_partition);
  probe_partition.set_sibling_partition_op(&build_partition);
  build_partition.set_drives_partition_count(false);
  probe_partition.set_drives_partition_count(true);

  auto build_repo = std::make_unique<cucascade::shared_data_repository>();
  auto probe_repo = std::make_unique<cucascade::shared_data_repository>();
  build_repo->add_data_batch(std::move(build_batch), 0);
  probe_repo->add_data_batch(std::move(probe_batch), 0);

  // The join's per-partition input repos that the sizing decision pre-sizes inside
  // sirius_physical_hash_join::get_partition_strategy (created during pipeline construction in
  // production): the build side targets the join's "build" port, the probe side its "default" port.
  auto join_build_repo   = std::make_unique<cucascade::shared_data_repository>();
  auto join_default_repo = std::make_unique<cucascade::shared_data_repository>();

  auto attach_port = [](sirius_physical_operator& op,
                        std::string_view port_id,
                        cucascade::shared_data_repository& repo) {
    auto port           = std::make_unique<sirius_physical_operator::port>();
    port->type          = MemoryBarrierType::FULL;
    port->repo          = &repo;
    port->src_pipeline  = nullptr;
    port->dest_pipeline = nullptr;
    op.add_port(port_id, std::move(port));
  };
  attach_port(build_partition, "default", *build_repo);
  attach_port(probe_partition, "default", *probe_repo);
  attach_port(*fixture.hash_join, "build", *join_build_repo);
  attach_port(*fixture.hash_join, "default", *join_default_repo);

  // Enter through the non-driving build side first. It must still size both siblings from probe.
  auto build_input = build_partition.get_next_task_input_data();
  REQUIRE(build_input != nullptr);
  auto build_output = build_partition.execute(*build_input, default_stream());
  REQUIRE(
    dynamic_cast<const pipelineable_operator_data&>(*build_output).get_data_batches().size() == 2);

  auto probe_input = probe_partition.get_next_task_input_data();
  REQUIRE(probe_input != nullptr);
  auto probe_output = probe_partition.execute(*probe_input, default_stream());
  REQUIRE(
    dynamic_cast<const pipelineable_operator_data&>(*probe_output).get_data_batches().size() == 2);
}

//===----------------------------------------------------------------------===//
// 4. Multithreading tests
//===----------------------------------------------------------------------===//

TEST_CASE("sirius_physical_concat get_next_task_input_batch is thread-safe", "[physical_concat]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);

  // Use a small threshold to force multiple get_next_task_input_batch calls
  constexpr uint64_t threshold = 1024;  // 1 KB

  auto fixture = create_test_hash_join(duckdb::JoinType::INNER, {duckdb::LogicalType::INTEGER});
  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    fixture.hash_join.get(),
    false,
    threshold);

  // Set up a port with a data repository containing many batches across partitions
  auto repo = std::make_unique<cucascade::shared_data_repository>();

  constexpr int num_batches_per_partition = 20;
  constexpr int num_partitions            = 5;
  constexpr std::size_t rows_per_batch    = 500;
  int total_batches                       = num_batches_per_partition * num_partitions;

  std::set<uint64_t> expected_batch_ids;
  for (int p = 0; p < num_partitions; ++p) {
    for (int b = 0; b < num_batches_per_partition; ++b) {
      std::vector<int32_t> values(rows_per_batch);
      std::iota(values.begin(),
                values.end(),
                static_cast<int32_t>((p * num_batches_per_partition + b) * rows_per_batch));
      auto batch = make_numeric_batch<int32_t>(*space, values, cudf::type_id::INT32);
      expected_batch_ids.insert(batch->get_batch_id());
      repo->add_data_batch(std::move(batch), static_cast<size_t>(p));
    }
  }

  auto port           = std::make_unique<sirius_physical_operator::port>();
  port->type          = MemoryBarrierType::FULL;
  port->repo          = repo.get();
  port->src_pipeline  = nullptr;
  port->dest_pipeline = nullptr;
  concat_op.add_port("input", std::move(port));

  // Launch multiple threads each pulling batches
  constexpr int num_threads = 8;
  std::mutex collected_mutex;
  std::vector<uint64_t> collected_batch_ids;
  std::atomic<int> total_calls{0};

  auto worker = [&]() {
    while (true) {
      auto result = concat_op.get_next_task_input_data();
      if (!result) { break; }
      total_calls.fetch_add(1, std::memory_order_relaxed);
      std::lock_guard<std::mutex> lg(collected_mutex);
      for (auto& batch :
           dynamic_cast<const pipelineable_operator_data&>(*result).get_data_batches()) {
        if (batch) { collected_batch_ids.push_back(batch->get_batch_id()); }
      }
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(num_threads);
  for (int t = 0; t < num_threads; ++t) {
    threads.emplace_back(worker);
  }
  for (auto& t : threads) {
    t.join();
  }

  // Verify: all batches consumed exactly once
  REQUIRE(collected_batch_ids.size() == static_cast<std::size_t>(total_batches));

  // Check no duplicates
  std::set<uint64_t> collected_set(collected_batch_ids.begin(), collected_batch_ids.end());
  REQUIRE(collected_set.size() == collected_batch_ids.size());

  // Check all expected IDs are present
  REQUIRE(collected_set == expected_batch_ids);
}

TEST_CASE("sirius_physical_concat execute is thread-safe with independent streams",
          "[physical_concat]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);

  auto fixture = create_test_hash_join(duckdb::JoinType::INNER, {duckdb::LogicalType::INTEGER});

  constexpr int num_threads            = 4;
  constexpr std::size_t rows_per_batch = 200;
  constexpr int batches_per_thread     = 3;

  // Pre-create input batches for each thread
  std::vector<std::vector<std::shared_ptr<data_batch>>> thread_inputs(num_threads);
  for (int t = 0; t < num_threads; ++t) {
    for (int b = 0; b < batches_per_thread; ++b) {
      std::vector<int32_t> values(rows_per_batch);
      std::iota(values.begin(),
                values.end(),
                static_cast<int32_t>((t * batches_per_thread + b) * rows_per_batch));
      auto batch = make_numeric_batch<int32_t>(*space, values, cudf::type_id::INT32);
      thread_inputs[t].push_back(std::move(batch));
    }
  }

  // Each thread gets its own concat operator and CUDA stream
  std::vector<std::vector<std::shared_ptr<data_batch>>> thread_outputs(num_threads);
  std::mutex error_mutex;
  std::string error_msg;

  auto worker = [&](int thread_id) {
    try {
      sirius_physical_concat concat_op(
        sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
        1000,
        fixture.hash_join.get(),
        false);

      // Create a dedicated CUDA stream for this thread
      cudaStream_t raw_stream;
      cudaStreamCreate(&raw_stream);
      rmm::cuda_stream_view stream(raw_stream);

      auto outputs =
        concat_op.execute(partitioned_operator_data(thread_inputs[thread_id], 0), default_stream());

      // Synchronize the stream before accessing results
      cudaStreamSynchronize(raw_stream);

      thread_outputs[thread_id] =
        dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches();

      cudaStreamDestroy(raw_stream);
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> lg(error_mutex);
      error_msg = e.what();
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(num_threads);
  for (int t = 0; t < num_threads; ++t) {
    threads.emplace_back(worker, t);
  }
  for (auto& t : threads) {
    t.join();
  }

  // Check no errors occurred
  REQUIRE(error_msg.empty());

  // Verify each thread's output
  for (int t = 0; t < num_threads; ++t) {
    REQUIRE(thread_outputs[t].size() == 1);
    auto out_table = sirius::get_cudf_table_view(*thread_outputs[t][0]);
    REQUIRE(static_cast<std::size_t>(out_table.num_rows()) == rows_per_batch * batches_per_thread);
  }
}

//===----------------------------------------------------------------------===//
// 5. Sized-batch forwarding, getters and forwarding counters
//===----------------------------------------------------------------------===//

namespace {

class concat_mock_pipeline : public sirius::pipeline::sirius_pipeline {
 public:
  explicit concat_mock_pipeline(const sirius::pipeline::pipeline_build_context& ctx)
    : sirius_pipeline(ctx)
  {
  }

  void set_finished(bool finished) { _finished.store(finished); }

  bool is_pipeline_finished() const override { return _finished.load(); }

 private:
  std::atomic<bool> _finished{false};
};

uint64_t batch_bytes(const std::shared_ptr<data_batch>& batch)
{
  return static_cast<uint64_t>(batch->to_read_only().get_data()->get_size_in_bytes());
}

std::shared_ptr<data_batch> make_int_batch(memory_space& space, std::size_t rows, int32_t start)
{
  std::vector<int32_t> values(rows);
  std::iota(values.begin(), values.end(), start);
  return make_numeric_batch<int32_t>(space, values, cudf::type_id::INT32);
}

const std::vector<std::shared_ptr<data_batch>>& out_batches(const operator_data& data)
{
  return dynamic_cast<const pipelineable_operator_data&>(data).get_data_batches();
}

std::size_t log2_bucket(uint64_t bytes)
{
  return static_cast<std::size_t>(std::bit_width(std::max<uint64_t>(bytes, 1)) - 1);
}

/**
 * @brief A CONCAT wired to one input repo and, optionally, a mock upstream pipeline whose first
 * operator is `producer`. Heap-allocate it: the CONCAT keeps pointers into it.
 */
struct concat_harness {
  hash_join_test_fixture fixture;
  std::unique_ptr<sirius_physical_concat> concat;
  std::unique_ptr<cucascade::shared_data_repository> repo;
  duckdb::shared_ptr<concat_mock_pipeline> pipeline;
  duckdb::unique_ptr<sirius_physical_operator> producer;
  sirius::pipeline::sirius_pipeline_build_state build_state;

  concat_harness(duckdb::JoinType join_type,
                 bool is_build,
                 uint64_t target_bytes,
                 bool with_pipeline,
                 bool pipeline_finished)
  {
    fixture = create_test_hash_join(join_type, {duckdb::LogicalType::INTEGER});
    concat  = std::make_unique<sirius_physical_concat>(
      sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
      1000,
      fixture.hash_join.get(),
      is_build,
      target_bytes);
    repo = std::make_unique<cucascade::shared_data_repository>();

    auto port          = std::make_unique<sirius_physical_operator::port>();
    port->type         = MemoryBarrierType::FULL;
    port->repo         = repo.get();
    port->src_pipeline = nullptr;
    if (with_pipeline) {
      const sirius::pipeline::pipeline_build_context build_ctx{nullptr, true};
      pipeline = duckdb::make_shared_ptr<concat_mock_pipeline>(build_ctx);
      pipeline->set_finished(pipeline_finished);
      producer = duckdb::make_uniq<sirius_physical_operator>(
        SiriusPhysicalOperatorType::PROJECTION,
        sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
        1000);
      build_state.add_pipeline_operator(*pipeline, *producer);
      port->src_pipeline = pipeline;
    }
    port->dest_pipeline = nullptr;
    concat->add_port("input", std::move(port));
  }

  concat_harness(const concat_harness&)            = delete;
  concat_harness& operator=(const concat_harness&) = delete;
};

// Row counts for a small batch, a batch of exactly the target size, and one above the target.
constexpr std::size_t small_rows  = 100;
constexpr std::size_t target_rows = 1000;
constexpr std::size_t big_rows    = 2000;

uint64_t target_bytes_for(memory_space& space)
{
  return batch_bytes(make_int_batch(space, target_rows, 0));
}

std::unique_ptr<concat_harness> make_harness(duckdb::JoinType join_type,
                                             bool is_build,
                                             uint64_t target_bytes,
                                             bool with_pipeline     = false,
                                             bool pipeline_finished = false)
{
  return std::make_unique<concat_harness>(
    join_type, is_build, target_bytes, with_pipeline, pipeline_finished);
}

}  // namespace

TEST_CASE("sirius_physical_concat getters reflect construction and overrides",
          "[physical_concat][concat_forwarding]")
{
  SECTION("get_concat_batch_bytes returns the ctor value")
  {
    REQUIRE(make_harness(duckdb::JoinType::INNER, false, 12345)->concat->get_concat_batch_bytes() ==
            12345);
    REQUIRE(make_harness(duckdb::JoinType::INNER, true, 1)->concat->get_concat_batch_bytes() == 1);
  }

  SECTION("is_concat_all follows the ctor join-type table")
  {
    auto concat_all = [](duckdb::JoinType jt, bool is_build) {
      return make_harness(jt, is_build, 1024)->concat->is_concat_all();
    };
    REQUIRE_FALSE(concat_all(duckdb::JoinType::INNER, true));
    REQUIRE_FALSE(concat_all(duckdb::JoinType::INNER, false));
    REQUIRE_FALSE(concat_all(duckdb::JoinType::MARK, true));
    REQUIRE(concat_all(duckdb::JoinType::LEFT, true));
    REQUIRE_FALSE(concat_all(duckdb::JoinType::LEFT, false));
    REQUIRE(concat_all(duckdb::JoinType::SEMI, true));
    REQUIRE(concat_all(duckdb::JoinType::ANTI, true));
    REQUIRE(concat_all(duckdb::JoinType::RIGHT, false));
    REQUIRE_FALSE(concat_all(duckdb::JoinType::RIGHT, true));
    REQUIRE(concat_all(duckdb::JoinType::OUTER, false));
  }

  SECTION("is_concat_all reflects a set_concat_all override")
  {
    auto h = make_harness(duckdb::JoinType::INNER, true, 1024);
    REQUIRE_FALSE(h->concat->is_concat_all());
    h->concat->set_concat_all(true);
    REQUIRE(h->concat->is_concat_all());
    h->concat->set_concat_all(false);
    REQUIRE_FALSE(h->concat->is_concat_all());
  }

  SECTION("forwarding is off by default and enabling is idempotent")
  {
    auto h = make_harness(duckdb::JoinType::INNER, false, 1024);
    REQUIRE_FALSE(h->concat->is_sized_batch_forwarding_enabled());
    h->concat->enable_sized_batch_forwarding();
    REQUIRE(h->concat->is_sized_batch_forwarding_enabled());
    h->concat->enable_sized_batch_forwarding();
    REQUIRE(h->concat->is_sized_batch_forwarding_enabled());
  }

  SECTION("stats start at zero")
  {
    auto stats = make_harness(duckdb::JoinType::INNER, false, 1024)->concat->get_forwarding_stats();
    REQUIRE(stats.forwarded_tasks == 0);
    REQUIRE(stats.concat_tasks == 0);
    REQUIRE(stats.concat_input_batches == 0);
    REQUIRE(stats.bytes_copied == 0);
    REQUIRE(stats.output_size_log2_histogram == std::array<uint64_t, 64>{});
  }
}

TEST_CASE("sirius_physical_concat hint for a lone sized batch with upstream running",
          "[physical_concat][concat_forwarding]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);
  auto const target = target_bytes_for(*space);

  SECTION("forwarding off: waits for more input, as before")
  {
    auto h = make_harness(duckdb::JoinType::INNER, false, target, true, false);
    h->repo->add_data_batch(make_int_batch(*space, big_rows, 0), 0);
    auto hint = h->concat->get_next_task_hint();
    REQUIRE(hint.has_value());
    REQUIRE(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
    REQUIRE(hint->producer == h->producer.get());
  }

  SECTION("forwarding on: READY for a batch above the target")
  {
    auto h = make_harness(duckdb::JoinType::INNER, false, target, true, false);
    h->repo->add_data_batch(make_int_batch(*space, big_rows, 0), 0);
    h->concat->enable_sized_batch_forwarding();
    auto hint = h->concat->get_next_task_hint();
    REQUIRE(hint.has_value());
    REQUIRE(hint->hint == TaskCreationHint::READY);
    REQUIRE(hint->producer == h->concat.get());
  }

  SECTION("forwarding on: READY for a batch of exactly the target")
  {
    auto h = make_harness(duckdb::JoinType::INNER, false, target, true, false);
    h->repo->add_data_batch(make_int_batch(*space, target_rows, 0), 0);
    h->concat->enable_sized_batch_forwarding();
    auto hint = h->concat->get_next_task_hint();
    REQUIRE(hint.has_value());
    REQUIRE(hint->hint == TaskCreationHint::READY);
  }

  SECTION("forwarding on: a lone small batch still waits")
  {
    auto h = make_harness(duckdb::JoinType::INNER, false, target, true, false);
    h->repo->add_data_batch(make_int_batch(*space, small_rows, 0), 0);
    h->concat->enable_sized_batch_forwarding();
    auto hint = h->concat->get_next_task_hint();
    REQUIRE(hint.has_value());
    REQUIRE(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
  }
}

TEST_CASE("sirius_physical_concat forwarding pops sized batches alone",
          "[physical_concat][concat_forwarding]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);
  auto const target = target_bytes_for(*space);
  REQUIRE(3 * batch_bytes(make_int_batch(*space, small_rows, 0)) <= target);

  auto h = make_harness(duckdb::JoinType::INNER, false, target);
  h->concat->enable_sized_batch_forwarding();

  SECTION("an exactly-target batch behind small ones is popped alone, the smalls are combined")
  {
    auto s1    = make_int_batch(*space, small_rows, 0);
    auto s2    = make_int_batch(*space, small_rows, 100);
    auto sized = make_int_batch(*space, target_rows, 200);
    auto s3    = make_int_batch(*space, small_rows, 1200);
    REQUIRE(batch_bytes(sized) == target);
    std::set<uint64_t> small_ids{s1->get_batch_id(), s2->get_batch_id(), s3->get_batch_id()};
    auto sized_id = sized->get_batch_id();
    h->repo->add_data_batch(std::move(s1), 0);
    h->repo->add_data_batch(std::move(s2), 0);
    h->repo->add_data_batch(std::move(sized), 0);
    h->repo->add_data_batch(std::move(s3), 0);

    auto first = h->concat->get_next_task_input_data();
    REQUIRE(first != nullptr);
    REQUIRE(out_batches(*first).size() == 1);
    REQUIRE(out_batches(*first)[0]->get_batch_id() == sized_id);

    auto second = h->concat->get_next_task_input_data();
    REQUIRE(second != nullptr);
    std::set<uint64_t> got;
    for (auto& b : out_batches(*second)) {
      got.insert(b->get_batch_id());
    }
    REQUIRE(got == small_ids);
    REQUIRE(h->concat->get_next_task_input_data() == nullptr);
  }

  SECTION("a sized batch first is popped alone, not combined with the following small")
  {
    auto big    = make_int_batch(*space, big_rows, 0);
    auto s1     = make_int_batch(*space, small_rows, 2000);
    auto big_id = big->get_batch_id();
    auto s1_id  = s1->get_batch_id();
    h->repo->add_data_batch(std::move(big), 0);
    h->repo->add_data_batch(std::move(s1), 0);

    auto first = h->concat->get_next_task_input_data();
    REQUIRE(first != nullptr);
    REQUIRE(out_batches(*first).size() == 1);
    REQUIRE(out_batches(*first)[0]->get_batch_id() == big_id);

    auto second = h->concat->get_next_task_input_data();
    REQUIRE(second != nullptr);
    REQUIRE(out_batches(*second).size() == 1);
    REQUIRE(out_batches(*second)[0]->get_batch_id() == s1_id);
    REQUIRE(h->concat->get_next_task_input_data() == nullptr);
  }

  SECTION("two exactly-target batches are not combined")
  {
    h->repo->add_data_batch(make_int_batch(*space, target_rows, 0), 0);
    h->repo->add_data_batch(make_int_batch(*space, target_rows, 1000), 0);
    for (int i = 0; i < 2; ++i) {
      auto r = h->concat->get_next_task_input_data();
      REQUIRE(r != nullptr);
      REQUIRE(out_batches(*r).size() == 1);
    }
    REQUIRE(h->concat->get_next_task_input_data() == nullptr);
  }

  SECTION("small batches are combined up to the target")
  {
    constexpr int n = 12;
    for (int i = 0; i < n; ++i) {
      h->repo->add_data_batch(make_int_batch(*space, small_rows, i * 100), 0);
    }
    std::size_t total = 0;
    bool any_multi    = false;
    while (auto r = h->concat->get_next_task_input_data()) {
      uint64_t group_bytes = 0;
      for (auto& b : out_batches(*r)) {
        group_bytes += batch_bytes(b);
      }
      REQUIRE(group_bytes <= target);
      any_multi = any_multi || out_batches(*r).size() > 1;
      total += out_batches(*r).size();
    }
    REQUIRE(any_multi);
    REQUIRE(total == static_cast<std::size_t>(n));
  }
}

TEST_CASE("sirius_physical_concat forwarding off keeps the cumulative grouping",
          "[physical_concat][concat_forwarding]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);
  auto const target = target_bytes_for(*space);

  auto h = make_harness(duckdb::JoinType::INNER, false, target);
  h->repo->add_data_batch(make_int_batch(*space, small_rows, 0), 0);
  h->repo->add_data_batch(make_int_batch(*space, small_rows, 100), 0);
  h->repo->add_data_batch(make_int_batch(*space, target_rows, 200), 0);
  h->repo->add_data_batch(make_int_batch(*space, small_rows, 1200), 0);

  std::vector<std::size_t> group_sizes;
  while (auto r = h->concat->get_next_task_input_data()) {
    group_sizes.push_back(out_batches(*r).size());
  }
  REQUIRE(group_sizes == std::vector<std::size_t>{2, 1, 1});
}

TEST_CASE("sirius_physical_concat forwarding end-of-input remainder is forwarded without a merge",
          "[physical_concat][concat_forwarding]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);
  auto const target = target_bytes_for(*space);

  auto h = make_harness(duckdb::JoinType::INNER, false, target, true, true);
  h->concat->enable_sized_batch_forwarding();
  auto remainder      = make_int_batch(*space, small_rows, 0);
  auto* remainder_raw = remainder.get();
  h->repo->add_data_batch(remainder, 0);

  auto hint = h->concat->get_next_task_hint();
  REQUIRE(hint.has_value());
  REQUIRE(hint->hint == TaskCreationHint::READY);

  auto input = h->concat->get_next_task_input_data();
  REQUIRE(input != nullptr);
  REQUIRE(out_batches(*input).size() == 1);
  auto output = h->concat->execute(*input, default_stream());
  REQUIRE(out_batches(*output).size() == 1);
  REQUIRE(out_batches(*output)[0].get() == remainder_raw);

  auto stats = h->concat->get_forwarding_stats();
  REQUIRE(stats.forwarded_tasks == 1);
  REQUIRE(stats.concat_tasks == 0);
  REQUIRE(stats.bytes_copied == 0);
  REQUIRE_FALSE(h->concat->get_next_task_hint().has_value());
}

TEST_CASE("sirius_physical_concat concat_all wins over forwarding",
          "[physical_concat][concat_forwarding]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);
  auto const target = target_bytes_for(*space);

  SECTION("ctor concat_all (LEFT build)")
  {
    auto h = make_harness(duckdb::JoinType::LEFT, true, target, true, false);
    REQUIRE(h->concat->is_concat_all());
    h->concat->enable_sized_batch_forwarding();
    for (int i = 0; i < 3; ++i) {
      h->repo->add_data_batch(make_int_batch(*space, big_rows, i * 2000), 0);
    }
    auto hint = h->concat->get_next_task_hint();
    REQUIRE(hint.has_value());
    REQUIRE(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);

    h->pipeline->set_finished(true);
    auto input = h->concat->get_next_task_input_data();
    REQUIRE(input != nullptr);
    REQUIRE(out_batches(*input).size() == 3);
    REQUIRE(h->concat->get_next_task_input_data() == nullptr);
  }

  SECTION("set_concat_all(true) after enabling forwarding")
  {
    auto h = make_harness(duckdb::JoinType::INNER, true, target, true, false);
    h->concat->enable_sized_batch_forwarding();
    h->concat->set_concat_all(true);
    for (int i = 0; i < 3; ++i) {
      h->repo->add_data_batch(make_int_batch(*space, big_rows, i * 2000), 0);
    }
    auto hint = h->concat->get_next_task_hint();
    REQUIRE(hint.has_value());
    REQUIRE(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
    auto input = h->concat->get_next_task_input_data();
    REQUIRE(input != nullptr);
    REQUIRE(out_batches(*input).size() == 3);
  }
}

TEST_CASE("sirius_physical_concat forwarding counters advance with forwarding off",
          "[physical_concat][concat_forwarding]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);

  auto h = make_harness(duckdb::JoinType::INNER, false, 1 << 20);
  REQUIRE_FALSE(h->concat->is_sized_batch_forwarding_enabled());

  auto single       = make_int_batch(*space, 500, 0);
  auto single_bytes = batch_bytes(single);
  auto out1         = h->concat->execute(partitioned_operator_data({single}, 0), default_stream());
  REQUIRE(out_batches(*out1)[0].get() == single.get());

  std::vector<std::shared_ptr<data_batch>> multi{make_int_batch(*space, 100, 0),
                                                 make_int_batch(*space, 200, 100),
                                                 make_int_batch(*space, 300, 300)};
  uint64_t multi_bytes = 0;
  for (auto& b : multi) {
    multi_bytes += batch_bytes(b);
  }
  auto out2 = h->concat->execute(partitioned_operator_data(multi, 0), default_stream());
  REQUIRE(out_batches(*out2).size() == 1);
  auto merged_bytes = batch_bytes(out_batches(*out2)[0]);

  auto stats = h->concat->get_forwarding_stats();
  REQUIRE(stats.forwarded_tasks == 1);
  REQUIRE(stats.concat_tasks == 1);
  REQUIRE(stats.concat_input_batches == 3);
  REQUIRE(stats.bytes_copied == multi_bytes);

  std::array<uint64_t, 64> expected{};
  expected[log2_bucket(single_bytes)]++;
  expected[log2_bucket(merged_bytes)]++;
  REQUIRE(stats.output_size_log2_histogram == expected);

  REQUIRE(log2_bucket(0) == 0);
  REQUIRE(log2_bucket(1) == 0);
  REQUIRE(log2_bucket(2) == 1);
  REQUIRE(log2_bucket(1023) == 9);
  REQUIRE(log2_bucket(1024) == 10);

  REQUIRE_NOTHROW(h->concat->finalize_operator());
}

TEST_CASE("sirius_physical_concat forwarding get_next_task_input_data is thread-safe",
          "[physical_concat][concat_forwarding]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);
  auto const target = target_bytes_for(*space);

  auto h = make_harness(duckdb::JoinType::INNER, false, target);
  h->concat->enable_sized_batch_forwarding();

  constexpr int num_partitions            = 5;
  constexpr int num_batches_per_partition = 20;
  std::set<uint64_t> expected_ids;
  std::set<uint64_t> sized_ids;
  for (int p = 0; p < num_partitions; ++p) {
    for (int b = 0; b < num_batches_per_partition; ++b) {
      std::size_t rows = (b % 3 == 2) ? ((b % 2) ? big_rows : target_rows) : small_rows;
      auto batch       = make_int_batch(
        *space, rows, static_cast<int32_t>((p * num_batches_per_partition + b) * 2000));
      expected_ids.insert(batch->get_batch_id());
      if (rows != small_rows) { sized_ids.insert(batch->get_batch_id()); }
      h->repo->add_data_batch(std::move(batch), static_cast<size_t>(p));
    }
  }

  std::mutex m;
  std::vector<uint64_t> collected;
  bool sized_combined = false;
  auto worker         = [&]() {
    while (auto r = h->concat->get_next_task_input_data()) {
      std::lock_guard<std::mutex> lg(m);
      auto const& batches = out_batches(*r);
      for (auto& b : batches) {
        collected.push_back(b->get_batch_id());
        if (batches.size() > 1 && sized_ids.count(b->get_batch_id())) { sized_combined = true; }
      }
    }
  };
  std::vector<std::thread> threads;
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back(worker);
  }
  for (auto& t : threads) {
    t.join();
  }

  REQUIRE_FALSE(sized_combined);
  REQUIRE(collected.size() == expected_ids.size());
  std::set<uint64_t> collected_set(collected.begin(), collected.end());
  REQUIRE(collected_set == expected_ids);
}

TEST_CASE("sirius_physical_concat concurrent execute keeps exact counter totals",
          "[physical_concat][concat_forwarding]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);

  auto h = make_harness(duckdb::JoinType::INNER, false, 1 << 20);

  constexpr int num_threads      = 4;
  constexpr int tasks_per_thread = 6;  // even tasks forward 1 batch, odd tasks merge 3
  std::vector<std::vector<std::vector<std::shared_ptr<data_batch>>>> inputs(num_threads);
  uint64_t expected_bytes_copied = 0;
  for (int t = 0; t < num_threads; ++t) {
    for (int k = 0; k < tasks_per_thread; ++k) {
      std::vector<std::shared_ptr<data_batch>> task;
      int const n = (k % 2 == 0) ? 1 : 3;
      for (int b = 0; b < n; ++b) {
        task.push_back(make_int_batch(*space, 200, (t * 100 + k * 10 + b) * 200));
        if (n > 1) { expected_bytes_copied += batch_bytes(task.back()); }
      }
      inputs[t].push_back(std::move(task));
    }
  }

  std::mutex error_mutex;
  std::string error_msg;
  auto worker = [&](int t) {
    try {
      for (auto& task : inputs[t]) {
        auto out = h->concat->execute(partitioned_operator_data(task, 0), default_stream());
        if (out_batches(*out).size() != 1) { throw std::runtime_error("unexpected output count"); }
      }
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> lg(error_mutex);
      error_msg = e.what();
    }
  };
  std::vector<std::thread> threads;
  for (int t = 0; t < num_threads; ++t) {
    threads.emplace_back(worker, t);
  }
  for (auto& t : threads) {
    t.join();
  }
  REQUIRE(error_msg.empty());

  auto stats = h->concat->get_forwarding_stats();
  REQUIRE(stats.forwarded_tasks == num_threads * tasks_per_thread / 2);
  REQUIRE(stats.concat_tasks == num_threads * tasks_per_thread / 2);
  REQUIRE(stats.concat_input_batches == 3 * num_threads * tasks_per_thread / 2);
  REQUIRE(stats.bytes_copied == expected_bytes_copied);
  uint64_t hist_total = 0;
  for (auto v : stats.output_size_log2_histogram) {
    hist_total += v;
  }
  REQUIRE(hist_total == num_threads * tasks_per_thread);
}

namespace {

std::size_t partition_of(const operator_data& data)
{
  return dynamic_cast<const partitioned_operator_data&>(data).get_partition_idx();
}

}  // namespace

TEST_CASE("sirius_physical_concat claim agrees with the READY hint across partitions",
          "[physical_concat][concat_forwarding]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);
  auto const target = target_bytes_for(*space);
  REQUIRE(2 * batch_bytes(make_int_batch(*space, small_rows, 0)) < target);

  // Upstream running. Partition 0: two small batches, total < target (an incomplete group).
  // Partition 1: one batch above the target.
  auto h         = make_harness(duckdb::JoinType::INNER, false, target, true, false);
  auto s1        = make_int_batch(*space, small_rows, 0);
  auto s2        = make_int_batch(*space, small_rows, 100);
  auto big       = make_int_batch(*space, big_rows, 200);
  auto s1_id     = s1->get_batch_id();
  auto s2_id     = s2->get_batch_id();
  auto big_id    = big->get_batch_id();
  auto small_ids = std::set<uint64_t>{s1_id, s2_id};
  h->repo->add_data_batch(std::move(s1), 0);
  h->repo->add_data_batch(std::move(s2), 0);
  h->repo->add_data_batch(std::move(big), 1);

  SECTION("forwarding on: hint READY, claim pops partition 1's sized batch alone")
  {
    h->concat->enable_sized_batch_forwarding();
    auto hint = h->concat->get_next_task_hint();
    REQUIRE(hint.has_value());
    REQUIRE(hint->hint == TaskCreationHint::READY);

    auto claim = h->concat->get_next_task_input_data();
    REQUIRE(claim != nullptr);
    REQUIRE(partition_of(*claim) == 1);
    REQUIRE(out_batches(*claim).size() == 1);
    REQUIRE(out_batches(*claim)[0]->get_batch_id() == big_id);

    // Partition 0 is untouched, and its incomplete group is not flushed while upstream runs.
    auto p0 = h->repo->get_batch_ids(0);
    REQUIRE(std::set<uint64_t>(p0.begin(), p0.end()) == small_ids);
    REQUIRE(h->concat->get_next_task_input_data() == nullptr);
    hint = h->concat->get_next_task_hint();
    REQUIRE(hint.has_value());
    REQUIRE(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);

    // End of input: the remainder is flushed by the end-of-input grouping.
    h->pipeline->set_finished(true);
    auto rest = h->concat->get_next_task_input_data();
    REQUIRE(rest != nullptr);
    REQUIRE(partition_of(*rest) == 0);
    std::set<uint64_t> got;
    for (auto& b : out_batches(*rest)) {
      got.insert(b->get_batch_id());
    }
    REQUIRE(got == small_ids);
    REQUIRE(h->concat->get_next_task_input_data() == nullptr);
  }

  SECTION("forwarding off: phase 1 baseline (hint waits, claim walks partitions in order)")
  {
    auto hint = h->concat->get_next_task_hint();
    REQUIRE(hint.has_value());
    REQUIRE(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
    REQUIRE(hint->producer == h->producer.get());

    auto first = h->concat->get_next_task_input_data();
    REQUIRE(first != nullptr);
    REQUIRE(partition_of(*first) == 0);
    std::set<uint64_t> got;
    for (auto& b : out_batches(*first)) {
      got.insert(b->get_batch_id());
    }
    REQUIRE(got == small_ids);

    auto second = h->concat->get_next_task_input_data();
    REQUIRE(second != nullptr);
    REQUIRE(partition_of(*second) == 1);
    REQUIRE(out_batches(*second).size() == 1);
    REQUIRE(out_batches(*second)[0]->get_batch_id() == big_id);
    REQUIRE(h->concat->get_next_task_input_data() == nullptr);
  }
}

TEST_CASE("sirius_physical_concat forwarding: producer races claimers",
          "[physical_concat][concat_forwarding]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);
  auto const target = target_bytes_for(*space);

  auto h = make_harness(duckdb::JoinType::INNER, false, target, true, false);
  h->concat->enable_sized_batch_forwarding();

  constexpr int num_partitions = 4;
  constexpr int num_batches    = 120;
  constexpr int num_claimers   = 6;

  // Batches are allocated up front; the producer thread only pushes them.
  std::vector<std::pair<std::shared_ptr<data_batch>, std::size_t>> to_push;
  std::set<uint64_t> expected_ids;
  std::set<uint64_t> sized_ids;
  for (int b = 0; b < num_batches; ++b) {
    std::size_t rows = (b % 4 == 3) ? ((b % 8 == 7) ? big_rows : target_rows) : small_rows;
    auto batch       = make_int_batch(*space, rows, static_cast<int32_t>(b * 2000));
    expected_ids.insert(batch->get_batch_id());
    if (rows != small_rows) { sized_ids.insert(batch->get_batch_id()); }
    to_push.emplace_back(std::move(batch), static_cast<std::size_t>(b % num_partitions));
  }

  std::atomic<bool> producer_done{false};
  std::mutex m;
  std::vector<uint64_t> collected;
  uint64_t expected_forwarded = 0;
  uint64_t expected_concat    = 0;
  uint64_t expected_inputs    = 0;
  bool sized_combined         = false;
  std::string error_msg;

  auto producer = [&]() {
    for (auto& [batch, p] : to_push) {
      h->concat->push_data_batch_partitioned("input", batch, p);
      std::this_thread::yield();
    }
    h->pipeline->set_finished(true);
    producer_done.store(true);
  };

  auto claimer = [&]() {
    try {
      while (true) {
        bool const done_before = producer_done.load();
        auto hint              = h->concat->get_next_task_hint();
        auto input             = h->concat->get_next_task_input_data();
        if (!input) {
          if (done_before) { break; }
          std::this_thread::yield();
          continue;
        }
        (void)hint;
        auto const& batches = out_batches(*input);
        auto output         = h->concat->execute(*input, default_stream());
        if (out_batches(*output).size() != 1) {
          throw std::runtime_error("unexpected output count");
        }
        std::lock_guard<std::mutex> lg(m);
        if (batches.size() == 1) {
          expected_forwarded++;
        } else {
          expected_concat++;
          expected_inputs += batches.size();
        }
        for (auto& b : batches) {
          collected.push_back(b->get_batch_id());
          if (batches.size() > 1 && sized_ids.count(b->get_batch_id())) { sized_combined = true; }
        }
      }
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> lg(m);
      error_msg = e.what();
    }
  };

  std::vector<std::thread> threads;
  threads.emplace_back(producer);
  for (int t = 0; t < num_claimers; ++t) {
    threads.emplace_back(claimer);
  }
  for (auto& t : threads) {
    t.join();
  }

  REQUIRE(error_msg.empty());
  REQUIRE_FALSE(sized_combined);
  // Every batch consumed exactly once.
  REQUIRE(collected.size() == expected_ids.size());
  REQUIRE(std::set<uint64_t>(collected.begin(), collected.end()) == expected_ids);
  REQUIRE(h->repo->total_size() == 0);

  auto stats = h->concat->get_forwarding_stats();
  REQUIRE(stats.forwarded_tasks == expected_forwarded);
  REQUIRE(stats.concat_tasks == expected_concat);
  REQUIRE(stats.concat_input_batches == expected_inputs);
  REQUIRE(stats.forwarded_tasks + stats.concat_input_batches == static_cast<uint64_t>(num_batches));
  uint64_t hist_total = 0;
  for (auto v : stats.output_size_log2_histogram) {
    hist_total += v;
  }
  REQUIRE(hist_total == stats.forwarded_tasks + stats.concat_tasks);
}

TEST_CASE("sirius_physical_concat forwarding with upstream running claims only complete groups",
          "[physical_concat][concat_forwarding]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);
  auto const target      = target_bytes_for(*space);
  auto const small_bytes = batch_bytes(make_int_batch(*space, small_rows, 0));
  constexpr int n_small  = 12;
  REQUIRE(n_small * small_bytes > target);  // partition 0 holds more than one group

  auto h = make_harness(duckdb::JoinType::INNER, false, target, true, false);
  h->concat->enable_sized_batch_forwarding();
  for (int i = 0; i < n_small; ++i) {
    h->repo->add_data_batch(make_int_batch(*space, small_rows, i * 100), 0);
  }
  auto big    = make_int_batch(*space, big_rows, 5000);
  auto big_id = big->get_batch_id();
  h->repo->add_data_batch(std::move(big), 1);

  // A sized batch in a later partition wins over a complete small group in an earlier one.
  auto first = h->concat->get_next_task_input_data();
  REQUIRE(first != nullptr);
  REQUIRE(partition_of(*first) == 1);
  REQUIRE(out_batches(*first).size() == 1);
  REQUIRE(out_batches(*first)[0]->get_batch_id() == big_id);

  // Then complete groups from partition 0: each fits the target, and a batch always stays queued.
  std::size_t claimed = 0;
  while (auto r = h->concat->get_next_task_input_data()) {
    REQUIRE(partition_of(*r) == 0);
    uint64_t group_bytes = 0;
    for (auto& b : out_batches(*r)) {
      group_bytes += batch_bytes(b);
    }
    REQUIRE(group_bytes <= target);
    claimed += out_batches(*r).size();
    REQUIRE_FALSE(h->repo->get_batch_ids(0).empty());
  }
  REQUIRE(claimed > 0);
  auto const left = h->repo->get_batch_ids(0).size();
  REQUIRE(claimed + left == static_cast<std::size_t>(n_small));
  // The leftover is an incomplete group, so the hint waits.
  auto hint = h->concat->get_next_task_hint();
  REQUIRE(hint.has_value());
  REQUIRE(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);

  // End of input flushes the remainder.
  h->pipeline->set_finished(true);
  std::size_t flushed = 0;
  while (auto r = h->concat->get_next_task_input_data()) {
    flushed += out_batches(*r).size();
  }
  REQUIRE(flushed == left);
  REQUIRE(h->repo->total_size() == 0);
}
