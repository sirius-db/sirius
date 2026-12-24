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
#include "op/sirius_physical_grouped_aggregate_merge.hpp"
#include "operator/aggregate/aggregate_test_utils.hpp"
#include "operator_test_utils.hpp"
#include "operator_type_traits.hpp"
#include "sirius_context.hpp"
#include "utils/data_utils.hpp"

#include <rmm/cuda_stream.hpp>
#include <rmm/error.hpp>

#include <catch.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_repository.hpp>
#include <data/sirius_converter_registry.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/operator/logical_comparison_join.hpp>
#include <op/sirius_physical_concat.hpp>
#include <op/sirius_physical_hash_join.hpp>
#include <op/sirius_physical_nested_loop_join.hpp>
#include <op/sirius_physical_partition.hpp>
#include <pipeline/sirius_pipeline.hpp>

#include <algorithm>
#include <atomic>
#include <numeric>
#include <vector>

using namespace duckdb;
using namespace sirius::op;
using sirius::op::operator_data;
using sirius::op::pipelineable_operator_data;
using namespace cucascade;
using namespace cucascade::memory;

namespace {

using namespace sirius::test::operator_utils;
}  // namespace

TEMPLATE_TEST_CASE("sirius_physical_partition partitions data_batch with single partition key",
                   "[physical_partition]",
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
  REQUIRE(space != nullptr);

  std::size_t num_values = 10000;

  std::size_t partition_size = 10000000;

  std::vector<typename Traits::type> values(num_values);
  if constexpr (Traits::is_string) {
    std::vector<std::string> string_values = {"a", "b", "c", "d", "e", "f", "g", "h", "i", "j"};
    for (int i = 0; i < num_values; ++i) {
      values[i] = string_values[i % string_values.size()];
    }
  } else if constexpr (Traits::is_decimal) {
    for (int i = 0; i < num_values; ++i) {
      values[i] = static_cast<typename Traits::type>(i * 100);
    }
  } else if constexpr (Traits::is_ts) {
    for (int i = 0; i < num_values; ++i) {
      values[i] = static_cast<typename Traits::type>(i * 100'000);
    }
  } else if constexpr (std::is_same_v<typename Traits::type, int32_t> ||
                       std::is_same_v<typename Traits::type, int64_t> ||
                       std::is_same_v<typename Traits::type, int16_t>) {
    std::iota(values.begin(), values.end(), static_cast<typename Traits::type>(0));
  } else if constexpr (std::is_same_v<typename Traits::type, float> ||
                       std::is_same_v<typename Traits::type, double>) {
    for (int i = 0; i < num_values; ++i) {
      values[i] = static_cast<typename Traits::type>(i);
    }
  } else if constexpr (std::is_same_v<typename Traits::type, bool>) {
    for (int i = 0; i < num_values; ++i) {
      values[i] = (i % 2 == 0);
    }
  }
  auto stream = default_stream();
  auto mr     = get_resource_ref(*space);

  // Column 0: aggregation key
  auto col0 = sirius::test::vector_to_cudf_column<Traits>(values, stream, mr);
  // Column 1: aggregation value (all ones)
  auto col1 = sirius::test::vector_to_cudf_column<gpu_type_traits<int32_t>>(
    std::vector<int32_t>(num_values, 1), stream, mr);

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(std::move(col0));
  columns.push_back(std::move(col1));
  auto table = std::make_unique<cudf::table>(std::move(columns));

  auto gpu_repr = std::make_unique<gpu_table_representation>(
    std::move(table), *space, cudf::get_default_stream());
  auto input_batch = data_batch::make(::sirius::get_next_batch_id(), std::move(gpu_repr));

  // this cardinality is not real, we are setting here this large in order to force more partitions
  // to be made
  std::size_t estimated_cardinality = 100000000;  // 100 million rows = PARTITION_SIZE x 10

  // Create aggregate expressions: GROUP BY column 0, SUM(column 1)
  auto agg_result = sirius::test::create_aggregate_expressions<gpu_type_traits<int32_t>>(
    {0},      // group_indexes: GROUP BY column 0
    {"sum"},  // aggregations: SUM
    {1}       // agg_indexes: SUM(column 1)
  );

  // Create partitioner types (copy of agg_output_types before moving)
  duckdb::vector<sirius::logical_type> partitioner_types = agg_result.output_types;

  // Create the grouped aggregate merge operator
  sirius_physical_grouped_aggregate_merge grouped_aggregator(std::move(agg_result.output_types),
                                                             std::move(agg_result.aggregates),
                                                             std::move(agg_result.groups),
                                                             estimated_cardinality);

  sirius_physical_partition partitioner(
    partitioner_types, estimated_cardinality, &grouped_aggregator, false);

  // Compute num_partitions from estimated bytes: cardinality * bytes_per_row / partition_size
  // col0 is Traits::type, col1 is int32_t
  std::size_t bytes_per_row               = sizeof(typename Traits::type) + sizeof(int32_t);
  std::size_t estimated_cardinality_bytes = estimated_cardinality * bytes_per_row;
  int num_partitions =
    static_cast<int>(std::max(std::size_t(1), estimated_cardinality_bytes / partition_size));
  partitioner.set_num_partitions(num_partitions);

  auto outputs = partitioner.execute(pipelineable_operator_data({input_batch}), default_stream());

  std::size_t expected_num_partitions = static_cast<std::size_t>(num_partitions);

  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() ==
          expected_num_partitions);

  // count the number of rows in each output and make sure it's the same and the initial inputs
  std::size_t total_num_rows = 0;
  for (auto& output :
       dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()) {
    total_num_rows += sirius::get_cudf_table_view(*output).num_rows();
  }
  REQUIRE(total_num_rows == num_values);
}

TEMPLATE_TEST_CASE("sirius_physical_partition partitions data_batch with two partition keys",
                   "[physical_partition]",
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
  REQUIRE(space != nullptr);

  std::size_t num_values0      = 40;
  std::size_t num_values1      = 10;
  std::size_t prime_repeater   = 17;  // repeating all values this number of times
  std::size_t total_num_values = num_values0 * num_values1 * prime_repeater;

  std::vector<typename Traits::type> values0(total_num_values);
  std::vector<int32_t> values1(total_num_values);
  std::size_t vidx0 = 0, vidx1 = 0;

  for (int i_prime = 0; i_prime < prime_repeater; ++i_prime) {
    if constexpr (Traits::is_string) {
      for (int i = 0; i < num_values0; ++i) {
        for (int32_t j = 0; j < num_values1; ++j) {
          values0[vidx0++] = std::to_string(i);
          values1[vidx1++] = j;
        }
      }
    } else if constexpr (std::is_same_v<typename Traits::type, int32_t> ||
                         std::is_same_v<typename Traits::type, int64_t> ||
                         std::is_same_v<typename Traits::type, int16_t> ||
                         std::is_same_v<typename Traits::type, float> ||
                         std::is_same_v<typename Traits::type, double>) {
      for (int i = 0; i < num_values0; ++i) {
        for (int32_t j = 0; j < num_values1; ++j) {
          values0[vidx0++] = static_cast<typename Traits::type>(i);
          values1[vidx1++] = j;
        }
      }
    } else if constexpr (std::is_same_v<typename Traits::type, bool>) {
      for (int i = 0; i < num_values0; ++i) {
        for (int32_t j = 0; j < num_values1; ++j) {
          values0[vidx0++] = (i % 2 == 0);
          values1[vidx1++] = j;
        }
      }
    }
  }
  auto stream = default_stream();
  auto mr     = get_resource_ref(*space);

  // Column 0: aggregation key0
  auto col0 = sirius::test::vector_to_cudf_column<Traits>(values0, stream, mr);
  // Column 1: aggregation key1
  auto col1 = sirius::test::vector_to_cudf_column<gpu_type_traits<int32_t>>(values1, stream, mr);
  // Column 2: aggregation value (same as column 1; values won't matter)
  auto col2 = sirius::test::vector_to_cudf_column<gpu_type_traits<int32_t>>(values1, stream, mr);

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(std::move(col0));
  columns.push_back(std::move(col1));
  columns.push_back(std::move(col2));
  auto table = std::make_unique<cudf::table>(std::move(columns));

  auto gpu_repr = std::make_unique<gpu_table_representation>(
    std::move(table), *space, cudf::get_default_stream());
  auto input_batch = data_batch::make(::sirius::get_next_batch_id(), std::move(gpu_repr));

  std::size_t partition_size = 10000000;
  // this cardinality is not real, we are setting here this large in order to force more partitions
  // to be made
  std::size_t estimated_cardinality = 100000000;  // 100 million rows = PARTITION_SIZE x 10

  // Create aggregate expressions: GROUP BY column 0, SUM(column 1)
  auto agg_result = sirius::test::create_aggregate_expressions<gpu_type_traits<int32_t>>(
    {0, 1},   // group_indexes: GROUP BY column 0 and 1
    {"min"},  // aggregations: MIN
    {2}       // agg_indexes: MIN(column 2)
  );

  // Create partitioner types (copy of agg_output_types before moving)
  duckdb::vector<sirius::logical_type> partitioner_types = agg_result.output_types;

  // Create the grouped aggregate merge operator
  sirius_physical_grouped_aggregate_merge grouped_aggregator(std::move(agg_result.output_types),
                                                             std::move(agg_result.aggregates),
                                                             std::move(agg_result.groups),
                                                             estimated_cardinality);

  sirius_physical_partition partitioner(
    partitioner_types, estimated_cardinality, &grouped_aggregator, false);

  // Compute num_partitions from estimated bytes: cardinality * bytes_per_row / partition_size
  // col0 is Traits::type, col1 and col2 are int32_t
  std::size_t bytes_per_row               = sizeof(typename Traits::type) + sizeof(int32_t) * 2;
  std::size_t estimated_cardinality_bytes = estimated_cardinality * bytes_per_row;
  int num_partitions =
    static_cast<int>(std::max(std::size_t(1), estimated_cardinality_bytes / partition_size));
  partitioner.set_num_partitions(num_partitions);

  auto outputs = partitioner.execute(pipelineable_operator_data({input_batch}), default_stream());

  std::size_t expected_num_partitions = static_cast<std::size_t>(num_partitions);

  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() ==
          expected_num_partitions);

  // count the number of rows in each output and make sure it's the same and the initial inputs
  std::size_t total_num_rows = 0;
  for (auto& output :
       dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()) {
    std::size_t num_rows_out = sirius::get_cudf_table_view(*output).num_rows();
    REQUIRE(num_rows_out % prime_repeater ==
            0);  // each group was created to have prime_repeater rows, so each partition should
                 // have a multiple of that
    total_num_rows += num_rows_out;
  }
  REQUIRE(total_num_rows == total_num_values);
}

TEST_CASE(
  "sirius_physical_partition partitions data_batch with single partition key and 1 partition",
  "[physical_partition]")
{
  auto memory_manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space         = memory_manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space != nullptr);

  std::size_t num_values = 10000;

  std::vector<int32_t> values(num_values);
  std::iota(values.begin(), values.end(), 0);

  auto stream = default_stream();
  auto mr     = get_resource_ref(*space);

  // Column 0: partition key
  auto col0 = sirius::test::vector_to_cudf_column<gpu_type_traits<int32_t>>(values, stream, mr);
  // Column 1: aggregation value (all ones)
  auto col1 = sirius::test::vector_to_cudf_column<gpu_type_traits<int32_t>>(
    std::vector<int32_t>(num_values, 1), stream, mr);

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(std::move(col0));
  columns.push_back(std::move(col1));
  auto table = std::make_unique<cudf::table>(std::move(columns));

  auto gpu_repr = std::make_unique<gpu_table_representation>(
    std::move(table), *space, cudf::get_default_stream());
  auto input_batch = data_batch::make(::sirius::get_next_batch_id(), std::move(gpu_repr));

  std::size_t estimated_cardinality = num_values;

  // Create aggregate expressions: GROUP BY column 0, SUM(column 1)
  auto agg_result = sirius::test::create_aggregate_expressions<gpu_type_traits<int32_t>>(
    {0},      // group_indexes: GROUP BY column 0
    {"sum"},  // aggregations: SUM
    {1}       // agg_indexes: SUM(column 1)
  );

  // Create partitioner types (copy of agg_output_types before moving)
  duckdb::vector<sirius::logical_type> partitioner_types = agg_result.output_types;

  // Create the grouped aggregate merge operator
  sirius_physical_grouped_aggregate_merge grouped_aggregator(std::move(agg_result.output_types),
                                                             std::move(agg_result.aggregates),
                                                             std::move(agg_result.groups),
                                                             estimated_cardinality);

  sirius_physical_partition partitioner(
    partitioner_types, estimated_cardinality, &grouped_aggregator, false);

  // Compute num_partitions from estimated bytes: cardinality * bytes_per_row / partition_size
  // col0 and col1 are both int32_t; uses default partition size (512 MB)
  std::size_t bytes_per_row               = sizeof(int32_t) * 2;
  std::size_t estimated_cardinality_bytes = estimated_cardinality * bytes_per_row;
  int num_partitions                      = static_cast<int>(std::max(
    std::size_t(1), estimated_cardinality_bytes / sirius::config::DEFAULT_HASH_PARTITION_BYTES));
  partitioner.set_num_partitions(num_partitions);

  auto outputs = partitioner.execute(pipelineable_operator_data({input_batch}), default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);
  REQUIRE(sirius::get_cudf_table_view(
            *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0])
            .num_rows() == num_values);
}

//===----------------------------------------------------------------------===//
// PARTITION_COALESCE: frozen execution mode, grouped claims, probe hint, coalesced execute
//===----------------------------------------------------------------------===//

namespace {

using namespace sirius::test::operator_utils;

struct pc_nlj_fixture {
  duckdb::unique_ptr<duckdb::LogicalComparisonJoin> logical_join;
  duckdb::unique_ptr<sirius_physical_nested_loop_join> nlj;
};

/// INNER nested loop join with one INTEGER `<` condition (partitions keyed off it are type NONE).
pc_nlj_fixture pc_create_nlj()
{
  pc_nlj_fixture fixture;
  fixture.logical_join = duckdb::make_uniq<duckdb::LogicalComparisonJoin>(duckdb::JoinType::INNER);

  fixture.logical_join->types = {duckdb::LogicalType::INTEGER, duckdb::LogicalType::INTEGER};

  duckdb::vector<duckdb::JoinCondition> conditions;
  duckdb::JoinCondition cond;
  cond.left  = duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0);
  cond.right = duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0);
  cond.comparison = duckdb::ExpressionType::COMPARE_LESSTHAN;
  conditions.push_back(std::move(cond));

  fixture.nlj = duckdb::make_uniq<sirius_physical_nested_loop_join>(
    *fixture.logical_join,
    make_int32_projection(),
    make_int32_projection(),
    sirius::wrap_join_conditions(std::move(conditions)),
    duckdb::JoinType::INNER,
    1000);

  size_t next_id = 0;
  number_operator_tree(*fixture.nlj, next_id);
  return fixture;
}

/// A target far above every batch used here, so nothing is "sized" and only the bound under test
/// limits a group.
constexpr uint64_t pc_large_target = uint64_t{1} << 30;

/// Push into partition 0 of `repo` and return the batch id.
uint64_t pc_push(cucascade::shared_data_repository& repo, std::shared_ptr<data_batch> batch)
{
  auto const id = batch->get_batch_id();
  repo.add_data_batch(std::move(batch), 0);
  return id;
}

/// Batch ids of the next claimed task input (empty when nothing was claimable).
std::vector<uint64_t> pc_claim_ids(sirius_physical_partition& partition)
{
  std::vector<uint64_t> ids;
  auto data = partition.get_next_task_input_data();
  if (!data) { return ids; }
  for (auto const& batch : out_batches(*data)) {
    ids.push_back(batch->get_batch_id());
  }
  return ids;
}

std::vector<int32_t> pc_host_keys(const std::shared_ptr<data_batch>& batch)
{
  auto view = sirius::get_cudf_table_view(*batch);
  return copy_column_to_host<int32_t>(view.column(0));
}

std::vector<int32_t> pc_sorted_keys(const std::shared_ptr<data_batch>& batch)
{
  auto keys = pc_host_keys(batch);
  std::sort(keys.begin(), keys.end());
  return keys;
}

/// Every key across an operator output's batches, sorted.
std::vector<int32_t> pc_output_keys(const operator_data& data)
{
  std::vector<int32_t> keys;
  for (auto const& batch : out_batches(data)) {
    auto part = pc_host_keys(batch);
    keys.insert(keys.end(), part.begin(), part.end());
  }
  std::sort(keys.begin(), keys.end());
  return keys;
}

/// An INT32 batch built on `gpu_space`, then converted to a host representation in `host_space`.
std::shared_ptr<data_batch> pc_make_host_batch(memory_space& gpu_space,
                                               memory_space& host_space,
                                               std::size_t rows,
                                               int32_t start)
{
  auto batch = make_int32_batch(gpu_space, rows, start);
  // cudaMemcpyBatchAsync (used by the GPU→host converter) needs a real, non-default stream.
  rmm::cuda_stream conv_stream;
  default_stream().synchronize();
  {
    auto mut = batch->to_mutable();
    mut.convert_to<cucascade::host_data_representation>(
      sirius::converter_registry::get(), &host_space, conv_stream);
  }
  conv_stream.synchronize();
  return batch;
}

using pc_pipeline_ptr = duckdb::shared_ptr<sirius::pipeline::sirius_pipeline>;
// Qualified: the legacy duckdb::MemoryBarrierType would be ambiguous under `using namespace
// duckdb`.
using pc_barrier = sirius::op::MemoryBarrierType;

void pc_attach_port(sirius_physical_operator& op,
                    std::string_view port_id,
                    cucascade::shared_data_repository& repo,
                    pc_barrier type     = pc_barrier::FULL,
                    pc_pipeline_ptr src = nullptr)
{
  auto port           = std::make_unique<sirius_physical_operator::port>();
  port->type          = type;
  port->repo          = &repo;
  port->src_pipeline  = std::move(src);
  port->dest_pipeline = nullptr;
  op.add_port(port_id, std::move(port));
}

struct pc_pair_options {
  duckdb::JoinType join_type    = duckdb::JoinType::INNER;
  bool enable_coalesce          = true;
  uint64_t concat_target_bytes  = pc_large_target;
  uint64_t hash_partition_bytes = sirius::config::DEFAULT_HASH_PARTITION_BYTES;
  pc_barrier probe_port_type    = pc_barrier::FULL;
  bool probe_pipeline           = false;
  bool probe_pipeline_finished  = false;
};

/**
 * @brief Sibling-linked build/probe PARTITIONs of one hash join, each followed by its own CONCAT,
 * with "default" input repos on both partitions and the join's "build"/"default" repos. The probe
 * side drives the partition count: a probe-side sizing input takes the plain natural count (no
 * broadcast / BUILD_PROBE), so a small hash_partition_bytes reliably yields n >= 2 on one GPU.
 * Heap-allocate it: the operators keep pointers into it.
 */
struct pc_partition_pair {
  int_hash_join_fixture fixture;
  std::unique_ptr<sirius_physical_concat> build_concat;
  std::unique_ptr<sirius_physical_concat> probe_concat;
  std::unique_ptr<sirius_physical_partition> build;
  std::unique_ptr<sirius_physical_partition> probe;
  std::unique_ptr<cucascade::shared_data_repository> build_repo;
  std::unique_ptr<cucascade::shared_data_repository> probe_repo;
  std::unique_ptr<cucascade::shared_data_repository> join_build_repo;
  std::unique_ptr<cucascade::shared_data_repository> join_default_repo;
  duckdb::shared_ptr<finishable_mock_pipeline> pipeline;
  duckdb::unique_ptr<sirius_physical_operator> producer;
  sirius::pipeline::sirius_pipeline_build_state build_state;

  explicit pc_partition_pair(const pc_pair_options& opts)
  {
    fixture = make_int_equi_hash_join(
      opts.join_type, {duckdb::LogicalType::INTEGER}, opts.hash_partition_bytes);
    build_concat = std::make_unique<sirius_physical_concat>(
      int32_types(), 1000, fixture.hash_join.get(), true, opts.concat_target_bytes);
    probe_concat = std::make_unique<sirius_physical_concat>(
      int32_types(), 1000, fixture.hash_join.get(), false, opts.concat_target_bytes);
    build = std::make_unique<sirius_physical_partition>(
      int32_types(), 1000, fixture.hash_join.get(), true, nullptr, opts.enable_coalesce);
    probe = std::make_unique<sirius_physical_partition>(
      int32_types(), 1000, fixture.hash_join.get(), false, nullptr, opts.enable_coalesce);
    // These hang off the join by pointer, not as children: number them past the join tree's ids.
    size_t next_id = 100;
    number_operator_tree(*build_concat, next_id);
    number_operator_tree(*probe_concat, next_id);
    number_operator_tree(*build, next_id);
    number_operator_tree(*probe, next_id);

    build->set_sibling_partition_op(probe.get());
    probe->set_sibling_partition_op(build.get());
    build->set_drives_partition_count(false);
    probe->set_drives_partition_count(true);
    build->add_next_port_after_sink({build_concat.get(), "input"});
    probe->add_next_port_after_sink({probe_concat.get(), "input"});

    build_repo        = std::make_unique<cucascade::shared_data_repository>();
    probe_repo        = std::make_unique<cucascade::shared_data_repository>();
    join_build_repo   = std::make_unique<cucascade::shared_data_repository>();
    join_default_repo = std::make_unique<cucascade::shared_data_repository>();

    pc_pipeline_ptr src;
    if (opts.probe_pipeline) {
      const sirius::pipeline::pipeline_build_context build_ctx{nullptr, true};
      pipeline = duckdb::make_shared_ptr<finishable_mock_pipeline>(build_ctx);
      pipeline->set_finished(opts.probe_pipeline_finished);
      producer = make_int32_projection();
      build_state.add_pipeline_operator(*pipeline, *producer);
      src = pipeline;
    }
    pc_attach_port(*build, "default", *build_repo);
    pc_attach_port(*probe, "default", *probe_repo, opts.probe_port_type, src);
    pc_attach_port(*fixture.hash_join, "build", *join_build_repo);
    pc_attach_port(*fixture.hash_join, "default", *join_default_repo);
  }

  pc_partition_pair(const pc_partition_pair&)            = delete;
  pc_partition_pair& operator=(const pc_partition_pair&) = delete;
};

/**
 * @brief A probe-side PARTITION of an INNER hash join (no sibling) followed by one CONCAT, with a
 * "default" input repo. Layout is set with resolve_layout_for_testing.
 */
struct pc_standalone_partition {
  int_hash_join_fixture fixture;
  std::unique_ptr<sirius_physical_concat> concat;
  std::unique_ptr<sirius_physical_partition> partition;
  std::unique_ptr<cucascade::shared_data_repository> repo;

  pc_standalone_partition(bool enable_coalesce,
                          uint64_t concat_target_bytes,
                          duckdb::SiriusContext* observer = nullptr)
  {
    fixture = make_int_equi_hash_join(duckdb::JoinType::INNER);
    concat  = std::make_unique<sirius_physical_concat>(
      int32_types(), 1000, fixture.hash_join.get(), false, concat_target_bytes);
    partition = std::make_unique<sirius_physical_partition>(
      int32_types(), 1000, fixture.hash_join.get(), false, observer, enable_coalesce);
    size_t next_id = 100;
    number_operator_tree(*concat, next_id);
    number_operator_tree(*partition, next_id);
    partition->add_next_port_after_sink({concat.get(), "input"});
    repo = std::make_unique<cucascade::shared_data_repository>();
    pc_attach_port(*partition, "default", *repo);
  }

  pc_standalone_partition(const pc_standalone_partition&)            = delete;
  pc_standalone_partition& operator=(const pc_standalone_partition&) = delete;
};

/// Expected size of a grouped claim over `available` equal small batches of `small_bytes` under a
/// `limit_bytes` byte bound: the first batch always, then while the sum stays <= the limit.
std::size_t pc_expected_group(uint64_t limit_bytes, uint64_t small_bytes, std::size_t available)
{
  auto const fit = std::max<uint64_t>(1, limit_bytes / small_bytes);
  return static_cast<std::size_t>(std::min<uint64_t>(fit, available));
}

}  // namespace

TEST_CASE("sirius_physical_partition freezes the execution mode per side at layout resolution",
          "[physical_partition][partition_coalesce]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const small_bytes = batch_bytes(make_int32_batch(*space, small_batch_rows, 0));
  auto const target      = target_batch_bytes(*space);

  constexpr std::size_t probe_batches = 4;

  // Probe drives sizing: 4 small batches with hash_partition_bytes == one small batch → n = 4.
  auto make_pair = [&](duckdb::JoinType join_type, bool enable) {
    pc_pair_options opts;
    opts.join_type            = join_type;
    opts.enable_coalesce      = enable;
    opts.concat_target_bytes  = target;
    opts.hash_partition_bytes = small_bytes;
    auto pair                 = std::make_unique<pc_partition_pair>(opts);
    for (std::size_t i = 0; i < probe_batches; ++i) {
      pc_push(
        *pair->probe_repo,
        make_int32_batch(*space, small_batch_rows, static_cast<int32_t>(i * small_batch_rows)));
    }
    pc_push(*pair->build_repo, make_int32_batch(*space, small_batch_rows, 0));
    return pair;
  };

  SECTION("setting ON: both sides COALESCE, limit = concat target, forwarding enabled")
  {
    auto pair = make_pair(duckdb::JoinType::INNER, true);
    REQUIRE(pair->probe->get_execution_mode() == partition_execution_mode::REGULAR);
    REQUIRE(pair->build->get_execution_mode() == partition_execution_mode::REGULAR);
    REQUIRE(pair->probe->get_coalesce_group_limit_bytes() == 0);
    REQUIRE(pair->build->get_coalesce_group_limit_bytes() == 0);
    REQUIRE_FALSE(pair->probe_concat->is_sized_batch_forwarding_enabled());
    REQUIRE_FALSE(pair->build_concat->is_sized_batch_forwarding_enabled());

    auto probe_input = pair->probe->get_next_task_input_data();
    REQUIRE(probe_input != nullptr);

    REQUIRE(pair->probe->get_execution_mode() == partition_execution_mode::COALESCE);
    REQUIRE(pair->build->get_execution_mode() == partition_execution_mode::COALESCE);
    REQUIRE(pair->probe->get_coalesce_group_limit_bytes() == target);
    REQUIRE(pair->build->get_coalesce_group_limit_bytes() == target);
    REQUIRE(pair->probe_concat->is_sized_batch_forwarding_enabled());
    REQUIRE(pair->build_concat->is_sized_batch_forwarding_enabled());

    // The probe claim is a group of small batches bounded by the target.
    REQUIRE(out_batches(*probe_input).size() ==
            pc_expected_group(target, small_bytes, probe_batches));
    auto probe_output = pair->probe->execute(*probe_input, default_stream());
    REQUIRE(out_batches(*probe_output).size() == probe_batches);

    auto build_input = pair->build->get_next_task_input_data();
    REQUIRE(build_input != nullptr);
    REQUIRE(out_batches(*build_input).size() == 1);
    auto build_output = pair->build->execute(*build_input, default_stream());
    REQUIRE(out_batches(*build_output).size() == probe_batches);
  }

  SECTION("setting OFF: both sides REGULAR, limit 0, forwarding stays off")
  {
    auto pair        = make_pair(duckdb::JoinType::INNER, false);
    auto probe_input = pair->probe->get_next_task_input_data();
    REQUIRE(probe_input != nullptr);

    REQUIRE(pair->probe->get_execution_mode() == partition_execution_mode::REGULAR);
    REQUIRE(pair->build->get_execution_mode() == partition_execution_mode::REGULAR);
    REQUIRE(pair->probe->get_coalesce_group_limit_bytes() == 0);
    REQUIRE(pair->build->get_coalesce_group_limit_bytes() == 0);
    REQUIRE_FALSE(pair->probe_concat->is_sized_batch_forwarding_enabled());
    REQUIRE_FALSE(pair->build_concat->is_sized_batch_forwarding_enabled());

    // REGULAR claims one batch per task.
    REQUIRE(out_batches(*probe_input).size() == 1);
    auto probe_output = pair->probe->execute(*probe_input, default_stream());
    REQUIRE(out_batches(*probe_output).size() == probe_batches);
  }

  SECTION("LEFT join, setting ON: concat_all build side stays REGULAR, probe is COALESCE")
  {
    auto pair = make_pair(duckdb::JoinType::LEFT, true);
    REQUIRE(pair->build_concat->is_concat_all());
    REQUIRE_FALSE(pair->probe_concat->is_concat_all());

    auto probe_input = pair->probe->get_next_task_input_data();
    REQUIRE(probe_input != nullptr);

    REQUIRE(pair->probe->get_execution_mode() == partition_execution_mode::COALESCE);
    REQUIRE(pair->build->get_execution_mode() == partition_execution_mode::REGULAR);
    REQUIRE(pair->probe->get_coalesce_group_limit_bytes() == target);
    REQUIRE(pair->build->get_coalesce_group_limit_bytes() == 0);
    REQUIRE(pair->probe_concat->is_sized_batch_forwarding_enabled());
    REQUIRE_FALSE(pair->build_concat->is_sized_batch_forwarding_enabled());
  }

  SECTION("NLJ partition (type NONE) stays REGULAR with the setting ON")
  {
    auto nlj_fixture = pc_create_nlj();
    sirius_physical_concat concat(int32_types(), 1000, nlj_fixture.nlj.get(), false, target);
    sirius_physical_partition partition(
      int32_types(), 1000, nlj_fixture.nlj.get(), false, nullptr, true);
    size_t next_id = 100;
    number_operator_tree(concat, next_id);
    number_operator_tree(partition, next_id);
    partition.add_next_port_after_sink({&concat, "input"});

    partition.resolve_layout_for_testing(2, /*broadcast=*/false);
    REQUIRE(partition.get_execution_mode() == partition_execution_mode::REGULAR);
    REQUIRE(partition.get_coalesce_group_limit_bytes() == 0);
    REQUIRE_FALSE(concat.is_sized_batch_forwarding_enabled());
  }
}

TEST_CASE("sirius_physical_partition resolve_layout_for_testing honours broadcast and claim order",
          "[physical_partition][partition_coalesce]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const target = target_batch_bytes(*space);

  SECTION("broadcast resolution is REGULAR and leaves CONCAT forwarding off")
  {
    pc_standalone_partition s(true, target);
    s.partition->resolve_layout_for_testing(2, /*broadcast=*/true);
    REQUIRE(s.partition->get_execution_mode() == partition_execution_mode::REGULAR);
    REQUIRE(s.partition->get_coalesce_group_limit_bytes() == 0);
    REQUIRE_FALSE(s.concat->is_sized_batch_forwarding_enabled());
  }

  SECTION("a single partition is REGULAR")
  {
    pc_standalone_partition s(true, target);
    s.partition->resolve_layout_for_testing(1, /*broadcast=*/false);
    REQUIRE(s.partition->get_execution_mode() == partition_execution_mode::REGULAR);
    REQUIRE_FALSE(s.concat->is_sized_batch_forwarding_enabled());
  }

  SECTION("non-broadcast n >= 2 resolves COALESCE")
  {
    pc_standalone_partition s(true, target);
    s.partition->resolve_layout_for_testing(2, /*broadcast=*/false);
    REQUIRE(s.partition->get_execution_mode() == partition_execution_mode::COALESCE);
    REQUIRE(s.partition->get_coalesce_group_limit_bytes() == target);
    REQUIRE(s.concat->is_sized_batch_forwarding_enabled());
  }

  SECTION("re-resolution is allowed before the first claim and throws after it")
  {
    pc_standalone_partition s(true, target);
    s.partition->resolve_layout_for_testing(2, /*broadcast=*/false);
    REQUIRE_NOTHROW(s.partition->resolve_layout_for_testing(3, /*broadcast=*/false));
    pc_push(*s.repo, make_int32_batch(*space, small_batch_rows, 0));
    auto input = s.partition->get_next_task_input_data();
    REQUIRE(input != nullptr);
    REQUIRE_THROWS_AS(s.partition->resolve_layout_for_testing(2, /*broadcast=*/false),
                      duckdb::InternalException);
  }
}

TEST_CASE("sirius_physical_partition coalesce claims respect group bounds",
          "[physical_partition][partition_coalesce]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const small_bytes = batch_bytes(make_int32_batch(*space, small_batch_rows, 0));
  auto const target      = target_batch_bytes(*space);
  REQUIRE(small_bytes < target);

  // Sibling pair resolved directly; claims go through the probe's get_next_task_input_data.
  auto make_resolved_pair = [&](uint64_t concat_target) {
    pc_pair_options opts;
    opts.concat_target_bytes = concat_target;
    auto pair                = std::make_unique<pc_partition_pair>(opts);
    pair->build->resolve_layout_for_testing(2, /*broadcast=*/false);
    pair->probe->resolve_layout_for_testing(2, /*broadcast=*/false);
    REQUIRE(pair->probe->get_execution_mode() == partition_execution_mode::COALESCE);
    return pair;
  };

  SECTION("byte limit: groups stop before the sum would exceed the limit")
  {
    constexpr std::size_t num_smalls = 12;
    auto pair                        = make_resolved_pair(target);
    std::vector<uint64_t> pushed;
    for (std::size_t i = 0; i < num_smalls; ++i) {
      pushed.push_back(pc_push(
        *pair->probe_repo,
        make_int32_batch(*space, small_batch_rows, static_cast<int32_t>(i * small_batch_rows))));
    }
    std::vector<uint64_t> claimed;
    std::size_t remaining = num_smalls;
    while (remaining > 0) {
      auto ids = pc_claim_ids(*pair->probe);
      REQUIRE(ids.size() == pc_expected_group(target, small_bytes, remaining));
      REQUIRE(ids.size() * small_bytes <= std::max(target, small_bytes));
      remaining -= ids.size();
      claimed.insert(claimed.end(), ids.begin(), ids.end());
    }
    // Claims follow repo order and drain everything exactly once.
    REQUIRE(claimed == pushed);
    REQUIRE(pc_claim_ids(*pair->probe).empty());
  }

  SECTION("row limit: 250 rows → two 100-row batches per group")
  {
    auto pair = make_resolved_pair(pc_large_target);
    pair->probe->set_coalesce_row_limit_for_testing(250);
    std::vector<uint64_t> pushed;
    for (std::size_t i = 0; i < 5; ++i) {
      pushed.push_back(pc_push(
        *pair->probe_repo,
        make_int32_batch(*space, small_batch_rows, static_cast<int32_t>(i * small_batch_rows))));
    }
    REQUIRE(pc_claim_ids(*pair->probe) == std::vector<uint64_t>{pushed[0], pushed[1]});
    REQUIRE(pc_claim_ids(*pair->probe) == std::vector<uint64_t>{pushed[2], pushed[3]});
    REQUIRE(pc_claim_ids(*pair->probe) == std::vector<uint64_t>{pushed[4]});
    REQUIRE(pc_claim_ids(*pair->probe).empty());
  }

  SECTION("a sized batch at the head of the repo is claimed alone")
  {
    auto pair      = make_resolved_pair(target);
    auto const big = pc_push(*pair->probe_repo, make_int32_batch(*space, big_batch_rows, 0));
    auto const s1  = pc_push(*pair->probe_repo, make_int32_batch(*space, small_batch_rows, 5000));
    auto const s2  = pc_push(*pair->probe_repo, make_int32_batch(*space, small_batch_rows, 6000));
    REQUIRE(pc_claim_ids(*pair->probe) == std::vector<uint64_t>{big});
    REQUIRE(pc_claim_ids(*pair->probe) == std::vector<uint64_t>{s1, s2});
    REQUIRE(pc_claim_ids(*pair->probe).empty());
  }

  SECTION("a batch of exactly the target is sized and claimed alone")
  {
    auto pair     = make_resolved_pair(target);
    auto const t  = pc_push(*pair->probe_repo, make_int32_batch(*space, target_batch_rows, 0));
    auto const s1 = pc_push(*pair->probe_repo, make_int32_batch(*space, small_batch_rows, 5000));
    REQUIRE(pc_claim_ids(*pair->probe) == std::vector<uint64_t>{t});
    REQUIRE(pc_claim_ids(*pair->probe) == std::vector<uint64_t>{s1});
  }

  SECTION("a sized batch in the middle is skipped by a group, then claimed alone")
  {
    auto pair      = make_resolved_pair(target);
    auto const s1  = pc_push(*pair->probe_repo, make_int32_batch(*space, small_batch_rows, 0));
    auto const big = pc_push(*pair->probe_repo, make_int32_batch(*space, big_batch_rows, 1000));
    auto const s2  = pc_push(*pair->probe_repo, make_int32_batch(*space, small_batch_rows, 5000));
    auto const s3  = pc_push(*pair->probe_repo, make_int32_batch(*space, small_batch_rows, 6000));
    REQUIRE(3 * small_bytes <= target);
    REQUIRE(pc_claim_ids(*pair->probe) == std::vector<uint64_t>{s1, s2, s3});
    REQUIRE(pc_claim_ids(*pair->probe) == std::vector<uint64_t>{big});
    REQUIRE(pc_claim_ids(*pair->probe).empty());
  }

  SECTION("a group holds a single memory space; other-space batches wait for a later group")
  {
    auto* host_space = get_default_host_space();
    REQUIRE(host_space != nullptr);
    auto pair = make_resolved_pair(pc_large_target);

    auto host_batch = pc_make_host_batch(*space, *host_space, small_batch_rows, 500);
    REQUIRE(host_batch->to_read_only().get_memory_space()->get_tier() == Tier::HOST);

    auto const g1 = pc_push(*pair->probe_repo, make_int32_batch(*space, small_batch_rows, 0));
    auto const h  = pc_push(*pair->probe_repo, std::move(host_batch));
    auto const g2 = pc_push(*pair->probe_repo, make_int32_batch(*space, small_batch_rows, 1000));
    auto const g3 = pc_push(*pair->probe_repo, make_int32_batch(*space, small_batch_rows, 2000));

    REQUIRE(pc_claim_ids(*pair->probe) == std::vector<uint64_t>{g1, g2, g3});
    REQUIRE(pc_claim_ids(*pair->probe) == std::vector<uint64_t>{h});
    REQUIRE(pc_claim_ids(*pair->probe).empty());
  }
}

TEST_CASE("sirius_physical_partition coalesce probe hint waits for a full group",
          "[physical_partition][partition_coalesce]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const small_bytes = batch_bytes(make_int32_batch(*space, small_batch_rows, 0));
  auto const target      = target_batch_bytes(*space);
  REQUIRE(small_bytes < target);

  // PARTIAL probe port fed by a mock upstream pipeline; layout resolved before any hint.
  auto make_pair = [&](bool enable, bool finished) {
    pc_pair_options opts;
    opts.enable_coalesce         = enable;
    opts.concat_target_bytes     = target;
    opts.probe_port_type         = pc_barrier::PARTIAL;
    opts.probe_pipeline          = true;
    opts.probe_pipeline_finished = finished;
    auto pair                    = std::make_unique<pc_partition_pair>(opts);
    pair->build->resolve_layout_for_testing(2, /*broadcast=*/false);
    pair->probe->resolve_layout_for_testing(2, /*broadcast=*/false);
    return pair;
  };

  SECTION("COALESCE: a lone small batch waits on the producer; a sized batch makes it READY")
  {
    auto pair = make_pair(true, false);
    REQUIRE(pair->probe->get_execution_mode() == partition_execution_mode::COALESCE);
    pc_push(*pair->probe_repo, make_int32_batch(*space, small_batch_rows, 0));

    auto hint = pair->probe->get_next_task_hint();
    REQUIRE(hint.has_value());
    REQUIRE(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
    REQUIRE(hint->producer == pair->producer.get());

    pc_push(*pair->probe_repo, make_int32_batch(*space, big_batch_rows, 1000));
    hint = pair->probe->get_next_task_hint();
    REQUIRE(hint.has_value());
    REQUIRE(hint->hint == TaskCreationHint::READY);
    REQUIRE(hint->producer == pair->probe.get());
  }

  SECTION("COALESCE: small batches summing to the limit make it READY")
  {
    auto pair = make_pair(true, false);
    auto const needed =
      static_cast<std::size_t>((target + small_bytes - 1) / small_bytes);  // ceil(limit / small)
    REQUIRE(needed >= 2);
    for (std::size_t i = 0; i + 1 < needed; ++i) {
      pc_push(
        *pair->probe_repo,
        make_int32_batch(*space, small_batch_rows, static_cast<int32_t>(i * small_batch_rows)));
    }
    auto hint = pair->probe->get_next_task_hint();
    REQUIRE(hint.has_value());
    REQUIRE(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
    REQUIRE(hint->producer == pair->producer.get());

    pc_push(*pair->probe_repo, make_int32_batch(*space, small_batch_rows, 100000));
    hint = pair->probe->get_next_task_hint();
    REQUIRE(hint.has_value());
    REQUIRE(hint->hint == TaskCreationHint::READY);
    REQUIRE(hint->producer == pair->probe.get());
  }

  SECTION("COALESCE: once upstream finishes a lone small batch is READY")
  {
    auto pair = make_pair(true, false);
    pc_push(*pair->probe_repo, make_int32_batch(*space, small_batch_rows, 0));
    auto hint = pair->probe->get_next_task_hint();
    REQUIRE(hint.has_value());
    REQUIRE(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);

    pair->pipeline->set_finished(true);
    hint = pair->probe->get_next_task_hint();
    REQUIRE(hint.has_value());
    REQUIRE(hint->hint == TaskCreationHint::READY);
    REQUIRE(hint->producer == pair->probe.get());
  }

  SECTION("REGULAR (setting OFF): a lone small batch is READY while upstream runs")
  {
    auto pair = make_pair(false, false);
    REQUIRE(pair->probe->get_execution_mode() == partition_execution_mode::REGULAR);
    pc_push(*pair->probe_repo, make_int32_batch(*space, small_batch_rows, 0));
    auto hint = pair->probe->get_next_task_hint();
    REQUIRE(hint.has_value());
    REQUIRE(hint->hint == TaskCreationHint::READY);
    REQUIRE(hint->producer == pair->probe.get());
  }
}

TEST_CASE("sirius_physical_partition coalesce probe claim agrees with the hint while upstream runs",
          "[physical_partition][partition_coalesce]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const small_bytes = batch_bytes(make_int32_batch(*space, small_batch_rows, 0));
  auto const target      = target_batch_bytes(*space);
  REQUIRE(small_bytes < target);
  // Smalls whose cumulative size stays within the limit: the size of one full group.
  auto const full_group = static_cast<std::size_t>(target / small_bytes);
  REQUIRE(full_group >= 2);

  pc_pair_options opts;
  opts.concat_target_bytes = target;
  opts.probe_port_type     = pc_barrier::PARTIAL;
  opts.probe_pipeline      = true;
  auto pair                = std::make_unique<pc_partition_pair>(opts);
  pair->build->resolve_layout_for_testing(2, /*broadcast=*/false);
  pair->probe->resolve_layout_for_testing(2, /*broadcast=*/false);
  REQUIRE(pair->probe->get_execution_mode() == partition_execution_mode::COALESCE);

  auto hint_is = [&](TaskCreationHint expected) {
    auto hint = pair->probe->get_next_task_hint();
    return hint.has_value() && hint->hint == expected;
  };
  int32_t next_key = 0;
  auto push_small  = [&] {
    auto id = pc_push(*pair->probe_repo, make_int32_batch(*space, small_batch_rows, next_key));
    next_key += static_cast<int32_t>(small_batch_rows);
    return id;
  };

  SECTION("an undersized group is not claimed; the drain loop stops after one full group")
  {
    std::vector<uint64_t> pushed;
    for (std::size_t i = 0; i + 1 < full_group; ++i) {
      pushed.push_back(push_small());
    }
    // One short of a full group: undersized, so the hint waits and the claim takes nothing.
    REQUIRE(hint_is(TaskCreationHint::WAITING_FOR_INPUT_DATA));
    REQUIRE(pc_claim_ids(*pair->probe).empty());
    REQUIRE(pair->probe_repo->total_size() == full_group - 1);
    pushed.push_back(push_small());
    // One more small pushes the space over the limit; the group stops on that overflow.
    auto const extra = push_small();
    REQUIRE(hint_is(TaskCreationHint::READY));

    // Emulate task_creator's drain loop: claim until nullptr. Exactly one full group comes out.
    auto first = pc_claim_ids(*pair->probe);
    REQUIRE(first == std::vector<uint64_t>(pushed.begin(), pushed.begin() + full_group));
    REQUIRE(pc_claim_ids(*pair->probe).empty());
    REQUIRE(pair->probe_repo->total_size() == 1);
    REQUIRE(hint_is(TaskCreationHint::WAITING_FOR_INPUT_DATA));

    // Pipeline end flushes the undersized tail.
    pair->pipeline->set_finished(true);
    REQUIRE(hint_is(TaskCreationHint::READY));
    REQUIRE(pc_claim_ids(*pair->probe) == std::vector<uint64_t>{extra});
    REQUIRE(pc_claim_ids(*pair->probe).empty());
  }

  SECTION("mixed memory spaces: hint and claim both count bytes per space")
  {
    auto* host_space = get_default_host_space();
    REQUIRE(host_space != nullptr);
    // A host small at the head whose bytes, added to one-short-of-a-group GPU smalls, would reach
    // the limit if bytes were summed across spaces, but which is not sized by itself.
    auto host_batch = pc_make_host_batch(*space, *host_space, 5 * small_batch_rows, -1);
    REQUIRE(host_batch->to_read_only().get_memory_space()->get_tier() == Tier::HOST);
    auto const host_bytes = batch_bytes(host_batch);
    auto const host_id    = pc_push(*pair->probe_repo, std::move(host_batch));
    REQUIRE(host_bytes < target);
    REQUIRE(host_bytes + (full_group - 1) * small_bytes >= target);

    std::vector<uint64_t> gpu_ids;
    for (std::size_t i = 0; i + 1 < full_group; ++i) {
      gpu_ids.push_back(push_small());
    }
    // No single space holds a full group: the hint waits and the claim takes nothing.
    REQUIRE(hint_is(TaskCreationHint::WAITING_FOR_INPUT_DATA));
    REQUIRE(pc_claim_ids(*pair->probe).empty());
    REQUIRE(pair->probe_repo->total_size() == full_group);

    // Fill the GPU group (plus one overflow small): READY, and the claim holds only GPU batches.
    gpu_ids.push_back(push_small());
    auto const extra = push_small();
    REQUIRE(hint_is(TaskCreationHint::READY));
    REQUIRE(pc_claim_ids(*pair->probe) ==
            std::vector<uint64_t>(gpu_ids.begin(), gpu_ids.begin() + full_group));
    REQUIRE(pc_claim_ids(*pair->probe).empty());
    REQUIRE(hint_is(TaskCreationHint::WAITING_FOR_INPUT_DATA));

    // Pipeline end flushes each space's undersized remainder as its own group.
    pair->pipeline->set_finished(true);
    REQUIRE(pc_claim_ids(*pair->probe) == std::vector<uint64_t>{host_id});
    REQUIRE(pc_claim_ids(*pair->probe) == std::vector<uint64_t>{extra});
    REQUIRE(pc_claim_ids(*pair->probe).empty());
  }

  SECTION("a sized batch behind small ones is claimed alone; the smalls keep waiting")
  {
    auto const s1  = push_small();
    auto const s2  = push_small();
    auto const big = pc_push(*pair->probe_repo, make_int32_batch(*space, big_batch_rows, 100000));
    REQUIRE(hint_is(TaskCreationHint::READY));
    REQUIRE(pc_claim_ids(*pair->probe) == std::vector<uint64_t>{big});
    REQUIRE(pc_claim_ids(*pair->probe).empty());
    REQUIRE(hint_is(TaskCreationHint::WAITING_FOR_INPUT_DATA));

    pair->pipeline->set_finished(true);
    REQUIRE(pc_claim_ids(*pair->probe) == std::vector<uint64_t>{s1, s2});
  }
}

TEST_CASE("sirius_physical_partition coalesce execute matches per-input hash partitioning",
          "[physical_partition][partition_coalesce]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const target            = target_batch_bytes(*space);
  constexpr int num_partitions = 3;

  pc_standalone_partition coalesce(true, target);
  coalesce.partition->resolve_layout_for_testing(num_partitions, /*broadcast=*/false);
  REQUIRE(coalesce.partition->get_execution_mode() == partition_execution_mode::COALESCE);

  pc_standalone_partition regular(false, target);
  regular.partition->resolve_layout_for_testing(num_partitions, /*broadcast=*/false);
  REQUIRE(regular.partition->get_execution_mode() == partition_execution_mode::REGULAR);

  // Varied sizes, with the last input repeating the first one's keys across inputs.
  std::vector<std::shared_ptr<data_batch>> inputs{make_int32_batch(*space, 100, 0),
                                                  make_int32_batch(*space, 150, 1000),
                                                  make_int32_batch(*space, 50, 5000),
                                                  make_int32_batch(*space, 100, 0)};
  std::size_t total_rows = 0;
  std::vector<std::vector<int32_t>> before;
  for (auto const& in : inputs) {
    before.push_back(pc_host_keys(in));
    total_rows += before.back().size();
  }

  auto output = coalesce.partition->execute(pipelineable_operator_data(inputs), default_stream());
  default_stream().synchronize();
  auto const& outs = out_batches(*output);
  REQUIRE(outs.size() == static_cast<std::size_t>(num_partitions));

  std::vector<std::vector<int32_t>> expected(num_partitions);
  for (auto const& in : inputs) {
    auto reg_output =
      regular.partition->execute(pipelineable_operator_data({in}), default_stream());
    default_stream().synchronize();
    auto const& reg_outs = out_batches(*reg_output);
    REQUIRE(reg_outs.size() == static_cast<std::size_t>(num_partitions));
    for (int p = 0; p < num_partitions; ++p) {
      auto keys = pc_host_keys(reg_outs[p]);
      expected[p].insert(expected[p].end(), keys.begin(), keys.end());
    }
  }

  std::size_t output_rows = 0;
  for (int p = 0; p < num_partitions; ++p) {
    std::sort(expected[p].begin(), expected[p].end());
    auto actual = pc_sorted_keys(outs[p]);
    INFO("partition " << p);
    REQUIRE(actual == expected[p]);
    output_rows += actual.size();
  }
  REQUIRE(output_rows == total_rows);

  // Inputs are not consumed or modified.
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    INFO("input " << i);
    REQUIRE(pc_host_keys(inputs[i]) == before[i]);
  }

  auto const stats = coalesce.partition->get_coalesce_stats();
  REQUIRE(stats.tasks == 1);
  REQUIRE(stats.input_batches == inputs.size());
  REQUIRE(stats.output_batches == static_cast<uint64_t>(num_partitions));
  REQUIRE(stats.oom_shrinks == 0);

  auto const reg_stats = regular.partition->get_coalesce_stats();
  REQUIRE(reg_stats.tasks == inputs.size());
  REQUIRE(reg_stats.input_batches == inputs.size());
  REQUIRE(reg_stats.output_batches == inputs.size() * static_cast<std::size_t>(num_partitions));
  REQUIRE(reg_stats.oom_shrinks == 0);
}

TEST_CASE("sirius_physical_partition coalesce OOM halves the group limit",
          "[physical_partition][partition_coalesce]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  constexpr int num_partitions = 2;
  std::vector<std::shared_ptr<data_batch>> inputs{make_int32_batch(*space, 100, 0),
                                                  make_int32_batch(*space, 100, 1000)};
  // Every input row, sorted: the retried execute must emit exactly these across its outputs.
  std::vector<int32_t> input_keys;
  for (auto const& in : inputs) {
    auto keys = pc_host_keys(in);
    input_keys.insert(input_keys.end(), keys.begin(), keys.end());
  }
  std::sort(input_keys.begin(), input_keys.end());
  REQUIRE(input_keys.size() == 2 * 100);

  SECTION("one injected OOM: throws, halves the limit once, next execute succeeds")
  {
    auto const target = target_batch_bytes(*space);
    pc_standalone_partition s(true, target);
    s.partition->resolve_layout_for_testing(num_partitions, /*broadcast=*/false);
    REQUIRE(s.partition->get_coalesce_group_limit_bytes() == target);

    s.partition->inject_coalesce_oom_for_testing(1);
    REQUIRE_THROWS_AS(s.partition->execute(pipelineable_operator_data(inputs), default_stream()),
                      rmm::out_of_memory);
    REQUIRE(s.partition->get_coalesce_group_limit_bytes() == std::max<uint64_t>(target / 2, 1));
    REQUIRE(s.partition->get_coalesce_stats().oom_shrinks == 1);
    REQUIRE(s.partition->get_execution_mode() == partition_execution_mode::COALESCE);

    auto output = s.partition->execute(pipelineable_operator_data(inputs), default_stream());
    REQUIRE(out_batches(*output).size() == static_cast<std::size_t>(num_partitions));
    REQUIRE(pc_output_keys(*output) == input_keys);
    REQUIRE(s.partition->get_coalesce_stats().oom_shrinks == 1);
    REQUIRE(s.partition->get_coalesce_stats().output_batches ==
            static_cast<uint64_t>(num_partitions));
  }

  SECTION("claims after an OOM are bounded by the shrunk limit, not the target")
  {
    auto const target      = target_batch_bytes(*space);
    auto const small_bytes = batch_bytes(make_int32_batch(*space, small_batch_rows, 0));
    pc_pair_options opts;
    opts.concat_target_bytes = target;
    auto pair                = std::make_unique<pc_partition_pair>(opts);
    pair->build->resolve_layout_for_testing(num_partitions, /*broadcast=*/false);
    pair->probe->resolve_layout_for_testing(num_partitions, /*broadcast=*/false);
    REQUIRE(pair->probe->get_execution_mode() == partition_execution_mode::COALESCE);
    REQUIRE(pair->probe->get_coalesce_group_limit_bytes() == target);

    pair->probe->inject_coalesce_oom_for_testing(1);
    REQUIRE_THROWS_AS(pair->probe->execute(pipelineable_operator_data(inputs), default_stream()),
                      rmm::out_of_memory);
    auto const shrunk = pair->probe->get_coalesce_group_limit_bytes();
    REQUIRE(shrunk == std::max<uint64_t>(target / 2, 1));
    // The shrunk limit must split what a target-bounded group would have taken in one claim.
    constexpr std::size_t num_smalls = 12;
    REQUIRE(pc_expected_group(shrunk, small_bytes, num_smalls) <
            pc_expected_group(target, small_bytes, num_smalls));

    std::vector<uint64_t> pushed;
    for (std::size_t i = 0; i < num_smalls; ++i) {
      pushed.push_back(pc_push(
        *pair->probe_repo,
        make_int32_batch(*space, small_batch_rows, static_cast<int32_t>(i * small_batch_rows))));
    }
    std::vector<uint64_t> claimed;
    std::size_t remaining = num_smalls;
    while (remaining > 0) {
      auto ids = pc_claim_ids(*pair->probe);
      INFO("remaining " << remaining);
      REQUIRE(ids.size() == pc_expected_group(shrunk, small_bytes, remaining));
      remaining -= ids.size();
      claimed.insert(claimed.end(), ids.begin(), ids.end());
    }
    REQUIRE(claimed == pushed);
    REQUIRE(pc_claim_ids(*pair->probe).empty());
  }

  SECTION("repeated OOMs never shrink the limit below one byte")
  {
    pc_standalone_partition s(true, /*concat_target_bytes=*/4);
    s.partition->resolve_layout_for_testing(num_partitions, /*broadcast=*/false);
    REQUIRE(s.partition->get_coalesce_group_limit_bytes() == 4);

    s.partition->inject_coalesce_oom_for_testing(5);
    std::vector<uint64_t> const expected_limits{2, 1, 1, 1, 1};
    for (std::size_t i = 0; i < expected_limits.size(); ++i) {
      INFO("injected OOM " << i);
      REQUIRE_THROWS_AS(s.partition->execute(pipelineable_operator_data(inputs), default_stream()),
                        rmm::out_of_memory);
      REQUIRE(s.partition->get_coalesce_group_limit_bytes() == expected_limits[i]);
    }
    REQUIRE(s.partition->get_coalesce_stats().oom_shrinks == expected_limits.size());
    REQUIRE(s.partition->get_execution_mode() == partition_execution_mode::COALESCE);

    auto output = s.partition->execute(pipelineable_operator_data(inputs), default_stream());
    REQUIRE(out_batches(*output).size() == static_cast<std::size_t>(num_partitions));
    REQUIRE(pc_output_keys(*output) == input_keys);
    REQUIRE(s.partition->get_coalesce_group_limit_bytes() == 1);
  }
}

TEST_CASE("sirius_physical_partition coalesce counts narrow-carrier columns once per input",
          "[physical_partition][partition_coalesce]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto observer = duckdb::make_shared_ptr<duckdb::SiriusContext>();

  pc_standalone_partition s(true, target_batch_bytes(*space), observer.get());
  // Logical INTEGER carried as INT16: every input batch has one narrow column.
  s.partition->set_physical_types({cudf::data_type{cudf::type_id::INT16}});
  s.partition->resolve_layout_for_testing(2, /*broadcast=*/false);
  REQUIRE(s.partition->get_execution_mode() == partition_execution_mode::COALESCE);

  auto make_int16_batch = [&](int16_t start) {
    std::vector<int16_t> values(small_batch_rows);
    std::iota(values.begin(), values.end(), start);
    return make_numeric_batch<int16_t>(*space, values, cudf::type_id::INT16);
  };
  std::vector<std::shared_ptr<data_batch>> inputs{
    make_int16_batch(0), make_int16_batch(1000), make_int16_batch(2000)};

  auto const before = observer->get_compressed_materialization_stats().partition_narrow_columns;
  auto output       = s.partition->execute(pipelineable_operator_data(inputs), default_stream());
  REQUIRE(out_batches(*output).size() == 2);
  auto const after = observer->get_compressed_materialization_stats().partition_narrow_columns;
  REQUIRE(after - before == inputs.size());
}

TEST_CASE("sirius_physical_partition coalesce peak-memory estimate is 2x bytes",
          "[physical_partition][partition_coalesce]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const target = target_batch_bytes(*space);

  pc_standalone_partition coalesce(true, target);
  coalesce.partition->resolve_layout_for_testing(3, /*broadcast=*/false);
  REQUIRE(coalesce.partition->get_execution_mode() == partition_execution_mode::COALESCE);
  REQUIRE(coalesce.partition->no_history_peak_memory_estimate({4, 1000}) == 2000);

  // REGULAR: n == 1 estimates 0, n >= 2 estimates 2x bytes.
  pc_standalone_partition single(true, target);
  single.partition->resolve_layout_for_testing(1, /*broadcast=*/false);
  REQUIRE(single.partition->get_execution_mode() == partition_execution_mode::REGULAR);
  REQUIRE(single.partition->no_history_peak_memory_estimate({4, 1000}) == 0);

  pc_standalone_partition regular(false, target);
  regular.partition->resolve_layout_for_testing(3, /*broadcast=*/false);
  REQUIRE(regular.partition->get_execution_mode() == partition_execution_mode::REGULAR);
  REQUIRE(regular.partition->no_history_peak_memory_estimate({4, 1000}) == 2000);
}

TEST_CASE("sirius_physical_partition coalesce execute with a single input matches REGULAR",
          "[physical_partition][partition_coalesce]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const target            = target_batch_bytes(*space);
  constexpr int num_partitions = 4;

  pc_standalone_partition coalesce(true, target);
  coalesce.partition->resolve_layout_for_testing(num_partitions, /*broadcast=*/false);
  REQUIRE(coalesce.partition->get_execution_mode() == partition_execution_mode::COALESCE);
  pc_standalone_partition regular(false, target);
  regular.partition->resolve_layout_for_testing(num_partitions, /*broadcast=*/false);

  auto input      = make_int32_batch(*space, 300, 7);
  auto const keys = pc_host_keys(input);
  auto out_c = coalesce.partition->execute(pipelineable_operator_data({input}), default_stream());
  auto out_r = regular.partition->execute(pipelineable_operator_data({input}), default_stream());
  default_stream().synchronize();
  auto const& outs_c = out_batches(*out_c);
  auto const& outs_r = out_batches(*out_r);
  REQUIRE(outs_c.size() == static_cast<std::size_t>(num_partitions));
  REQUIRE(outs_r.size() == static_cast<std::size_t>(num_partitions));
  for (int p = 0; p < num_partitions; ++p) {
    INFO("partition " << p);
    REQUIRE(pc_sorted_keys(outs_c[p]) == pc_sorted_keys(outs_r[p]));
  }
  REQUIRE(pc_host_keys(input) == keys);

  auto const stats = coalesce.partition->get_coalesce_stats();
  REQUIRE(stats.tasks == 1);
  REQUIRE(stats.input_batches == 1);
  REQUIRE(stats.output_batches == static_cast<uint64_t>(num_partitions));
}

TEST_CASE("sirius_physical_partition coalesce claim on an empty repo returns nothing",
          "[physical_partition][partition_coalesce]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  // A resolved sibling pair, so the probe's claim takes the COALESCE group-claim path.
  pc_pair_options opts;
  opts.concat_target_bytes = target_batch_bytes(*space);
  auto pair                = std::make_unique<pc_partition_pair>(opts);
  pair->build->resolve_layout_for_testing(2, /*broadcast=*/false);
  pair->probe->resolve_layout_for_testing(2, /*broadcast=*/false);
  REQUIRE(pair->probe->get_execution_mode() == partition_execution_mode::COALESCE);
  REQUIRE(pair->probe_repo->total_size() == 0);
  REQUIRE(pair->probe->get_next_task_input_data() == nullptr);
  // The claim attempt itself pins the layout, even though it returned nothing.
  REQUIRE_THROWS_AS(pair->probe->resolve_layout_for_testing(2, /*broadcast=*/false),
                    duckdb::InternalException);
  // A later push is still claimable, as a one-batch group.
  auto const id = pc_push(*pair->probe_repo, make_int32_batch(*space, small_batch_rows, 0));
  REQUIRE(pc_claim_ids(*pair->probe) == std::vector<uint64_t>{id});
  REQUIRE(pc_claim_ids(*pair->probe).empty());
}
