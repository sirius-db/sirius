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

#include "compression/compressed_representation.hpp"
#include "compression/simpatico_compressed_representation.hpp"
#include "data/sirius_converter_registry.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "late_mat/column_origin.hpp"
#include "late_mat/defer_directive.hpp"
#include "op/sirius_physical_grouped_aggregate_merge.hpp"
#include "op/sirius_physical_projection.hpp"
#include "operator/aggregate/aggregate_test_utils.hpp"
#include "operator/partition_test_utils.hpp"
#include "operator_test_utils.hpp"
#include "operator_type_traits.hpp"
#include "partitioned_join_test_utils.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "planner/late_mat_plan_pass.hpp"
#include "utils/data_utils.hpp"
#include "utils/log_test_utils.hpp"
#include "utils/test_physical_operator.hpp"
#include "utils/thread_race_test_utils.hpp"

#include <rmm/error.hpp>

#include <catch.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <op/dynamic_filter/dynamic_filter_replica_reservation.hpp>
#include <op/dynamic_filter/dynamic_filter_stats.hpp>
#include <op/dynamic_filter/sirius_dynamic_filter.hpp>
#include <op/sirius_physical_hash_join.hpp>
#include <op/sirius_physical_partition.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

using namespace duckdb;
using namespace sirius::op;
using sirius::op::operator_data;
using sirius::op::pipelineable_operator_data;
using namespace cucascade;
using namespace cucascade::memory;

namespace {

using namespace sirius::test::operator_utils;

constexpr std::size_t mib = std::size_t{1} << 20;

}  // namespace

TEST_CASE("sirius_physical_partition barrier hook preserves producer precedence",
          "[physical_partition][partition_barrier]")
{
  auto fixture = make_partitioned_join();
  REQUIRE(fixture.probe_partition->get_parent_op()->type == SiriusPhysicalOperatorType::CONCAT);
  REQUIRE(fixture.probe_partition->get_parent_op()->get_parent_op() == fixture.join.get());

  sirius::op::test_physical_operator order_by{
    SiriusPhysicalOperatorType::ORDER_BY, duckdb::vector<sirius::logical_type>{}, 0};
  CHECK(fixture.probe_partition->input_barrier_for(order_by) == MemoryBarrierType::PIPELINE);

  for (auto producer_type : std::array{SiriusPhysicalOperatorType::PARTITION,
                                       SiriusPhysicalOperatorType::UNGROUPED_AGGREGATE,
                                       SiriusPhysicalOperatorType::TOP_N,
                                       SiriusPhysicalOperatorType::SORT_PARTITION}) {
    CAPTURE(producer_type);
    sirius::op::test_physical_operator producer{
      producer_type, duckdb::vector<sirius::logical_type>{}, 0};
    CHECK(fixture.probe_partition->input_barrier_for(producer) == MemoryBarrierType::FULL);
  }

  sirius::op::test_physical_operator projection{
    SiriusPhysicalOperatorType::PROJECTION, duckdb::vector<sirius::logical_type>{}, 0};
  CHECK(fixture.probe_partition->input_barrier_for(projection) == MemoryBarrierType::PARTIAL);
}

TEST_CASE("sirius_physical_partition barrier hook preserves build and right-family barriers",
          "[physical_partition][partition_barrier]")
{
  sirius::op::test_physical_operator projection{
    SiriusPhysicalOperatorType::PROJECTION, duckdb::vector<sirius::logical_type>{}, 0};

  auto inner = make_partitioned_join();
  CHECK(inner.build_partition->input_barrier_for(projection) == MemoryBarrierType::FULL);

  auto right = make_partitioned_join({.join_type = duckdb::JoinType::RIGHT});
  CHECK(right.probe_partition->input_barrier_for(projection) == MemoryBarrierType::FULL);
}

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
    for (std::size_t i = 0; i < num_values; ++i) {
      values[i] = string_values[i % string_values.size()];
    }
  } else if constexpr (Traits::is_decimal) {
    for (std::size_t i = 0; i < num_values; ++i) {
      values[i] = static_cast<typename Traits::type>(i * 100);
    }
  } else if constexpr (Traits::is_ts) {
    for (std::size_t i = 0; i < num_values; ++i) {
      values[i] = static_cast<typename Traits::type>(i * 100'000);
    }
  } else if constexpr (std::is_same_v<typename Traits::type, int32_t> ||
                       std::is_same_v<typename Traits::type, int64_t> ||
                       std::is_same_v<typename Traits::type, int16_t>) {
    std::iota(values.begin(), values.end(), static_cast<typename Traits::type>(0));
  } else if constexpr (std::is_same_v<typename Traits::type, float> ||
                       std::is_same_v<typename Traits::type, double>) {
    for (std::size_t i = 0; i < num_values; ++i) {
      values[i] = static_cast<typename Traits::type>(i);
    }
  } else if constexpr (std::is_same_v<typename Traits::type, bool>) {
    for (std::size_t i = 0; i < num_values; ++i) {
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
    partitioner_types,
    estimated_cardinality,
    partition_spec{grouped_aggregator.get_output_grouping_indices()});

  // Compute num_partitions from estimated bytes: cardinality * bytes_per_row / partition_size
  // col0 is Traits::type, col1 is int32_t
  std::size_t bytes_per_row               = sizeof(typename Traits::type) + sizeof(int32_t);
  std::size_t estimated_cardinality_bytes = estimated_cardinality * bytes_per_row;
  int num_partitions =
    static_cast<int>(std::max(std::size_t(1), estimated_cardinality_bytes / partition_size));
  partitioner.set_fixed_layout(sirius::test::operator_utils::fixed_hash_layout(num_partitions));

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

  for (std::size_t i_prime = 0; i_prime < prime_repeater; ++i_prime) {
    if constexpr (Traits::is_string) {
      for (std::size_t i = 0; i < num_values0; ++i) {
        for (std::size_t j = 0; j < num_values1; ++j) {
          values0[vidx0++] = std::to_string(i);
          values1[vidx1++] = static_cast<int32_t>(j);
        }
      }
    } else if constexpr (std::is_same_v<typename Traits::type, int32_t> ||
                         std::is_same_v<typename Traits::type, int64_t> ||
                         std::is_same_v<typename Traits::type, int16_t> ||
                         std::is_same_v<typename Traits::type, float> ||
                         std::is_same_v<typename Traits::type, double>) {
      for (std::size_t i = 0; i < num_values0; ++i) {
        for (std::size_t j = 0; j < num_values1; ++j) {
          values0[vidx0++] = static_cast<typename Traits::type>(i);
          values1[vidx1++] = static_cast<int32_t>(j);
        }
      }
    } else if constexpr (std::is_same_v<typename Traits::type, bool>) {
      for (std::size_t i = 0; i < num_values0; ++i) {
        for (std::size_t j = 0; j < num_values1; ++j) {
          values0[vidx0++] = (i % 2 == 0);
          values1[vidx1++] = static_cast<int32_t>(j);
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
    partitioner_types,
    estimated_cardinality,
    partition_spec{grouped_aggregator.get_output_grouping_indices()});

  // Compute num_partitions from estimated bytes: cardinality * bytes_per_row / partition_size
  // col0 is Traits::type, col1 and col2 are int32_t
  std::size_t bytes_per_row               = sizeof(typename Traits::type) + sizeof(int32_t) * 2;
  std::size_t estimated_cardinality_bytes = estimated_cardinality * bytes_per_row;
  int num_partitions =
    static_cast<int>(std::max(std::size_t(1), estimated_cardinality_bytes / partition_size));
  partitioner.set_fixed_layout(sirius::test::operator_utils::fixed_hash_layout(num_partitions));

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
    partitioner_types,
    estimated_cardinality,
    partition_spec{grouped_aggregator.get_output_grouping_indices()});

  // Compute num_partitions from estimated bytes: cardinality * bytes_per_row / partition_size
  // col0 and col1 are both int32_t; uses default partition size (512 MB)
  std::size_t bytes_per_row               = sizeof(int32_t) * 2;
  std::size_t estimated_cardinality_bytes = estimated_cardinality * bytes_per_row;
  int num_partitions                      = static_cast<int>(std::max(
    std::size_t(1), estimated_cardinality_bytes / sirius::config::DEFAULT_HASH_PARTITION_BYTES));
  partitioner.set_fixed_layout(sirius::test::operator_utils::fixed_hash_layout(num_partitions));

  auto outputs = partitioner.execute(pipelineable_operator_data({input_batch}), default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);
  REQUIRE(sirius::get_cudf_table_view(
            *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0])
            .num_rows() == static_cast<cudf::size_type>(num_values));
}

namespace {

/// Counts batch lookups and records whether any batch left before accumulation was decided.
class observed_build_repository final : public cucascade::shared_data_repository {
 public:
  explicit observed_build_repository(dynamic_filter_stats const& counters) : stats{counters} {}

  cucascade::positioned_data_batch get_data_batch_by_id_unlocked(
    std::uint64_t id, std::size_t partition = 0) const override
  {
    ++lookups;
    return data_repository::get_data_batch_by_id_unlocked(id, partition);
  }

  cucascade::positioned_data_batch pop_next_data_batch_unlocked(std::size_t partition = 0) override
  {
    auto const counters = stats.snapshot();
    if (counters.accumulations_started == 0 && counters.accumulations_skipped_inventory == 0) {
      popped_before_decision.store(true);
    }
    return data_repository::pop_next_data_batch_unlocked(partition);
  }

  dynamic_filter_stats const& stats;
  mutable std::atomic<std::size_t> lookups{0};
  std::atomic<bool> popped_before_decision{false};
};

/// Inputs to `partition_accumulation_fixture`.
struct partition_accumulation_options {
  MemoryBarrierType barrier   = MemoryBarrierType::FULL;  ///< The build input port's barrier
  std::uint64_t cap           = 64 * mib;  ///< `max_dynamic_filter_bloom_bytes_per_gpu`
  bool per_thread_tracking    = false;     ///< Track reservations per thread, as the engine does
  bool preset_partition_count = true;      ///< Give both PARTITIONs two partitions up front
  double inlist_max_l2_fraction =
    dynamic_filter_publication_policy::k_default_inlist_max_l2_fraction;  ///< 0 plans only Bloom
};

/// A build PARTITION with two partitions, fed through a `default` port, whose join accumulates an
/// INT32 key.
struct partition_accumulation_fixture {
  rmm::cuda_set_device_raii device{rmm::cuda_device_id{0}};
  std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> manager;
  memory_space* gpu;
  memory_space const* host;
  dynamic_filter_stats stats;
  observed_build_repository repository{stats};
  std::shared_ptr<sirius_dynamic_filter_set> channel =
    std::make_shared<sirius_dynamic_filter_set>();
  std::shared_ptr<controllable_pipeline> producer = std::make_shared<controllable_pipeline>();
  partitioned_join tree;

  explicit partition_accumulation_fixture(partition_accumulation_options options = {})
    : manager{initialize_memory_manager(1, {.per_stream_tracking = !options.per_thread_tracking})},
      gpu{manager->get_memory_space(Tier::GPU, 0)},
      host{manager->get_memory_spaces_for_tier(Tier::HOST).front()}
  {
    auto const type = cudf::data_type{cudf::type_id::INT32};
    tree            = make_partitioned_join(
      {.filter_plan = {{{.build_key_ordinal = 0, .storage_type = type}},
                                  {{channel, dynamic_filter_route_class::scan, false, {{0, 0, type}}}},
                                  {{*gpu, *host}},
                                  {.inlist_max_l2_fraction  = options.inlist_max_l2_fraction,
                                   .max_bloom_bytes_per_gpu = options.cap}},
                  .stats       = &stats});
    tree.join->operator_id            = 1;
    tree.build_partition->operator_id = 2;
    tree.probe_partition->operator_id = 3;
    if (options.preset_partition_count) {
      tree.build_partition->set_fixed_layout(sirius::test::operator_utils::fixed_hash_layout(2));
      tree.probe_partition->set_fixed_layout(sirius::test::operator_utils::fixed_hash_layout(2));
    }
    auto port          = std::make_unique<sirius_physical_operator::port>();
    port->type         = options.barrier;
    port->repo         = &repository;
    port->src_pipeline = producer;
    tree.build_partition->add_port("default", std::move(port));
  }

  std::shared_ptr<data_batch> push(std::vector<std::int32_t> const& values)
  {
    auto batch = make_numeric_batch<std::int32_t>(*gpu, values, cudf::type_id::INT32);
    // The batch is allocated on the default stream but read on task streams; wait for it here.
    default_stream().sync();
    tree.build_partition->push_data_batch("default", batch);
    return batch;
  }

  /// Runs @p partition on @p input as a task would: the build side contributes its batch and, as
  /// the final contributor, publishes before returning.
  void execute(sirius_physical_partition& partition, operator_data const& input)
  {
    auto const stream = gpu->acquire_stream();
    (void)partition.execute(input, stream);
    stream.sync();
  }

  void contribute(operator_data const& input) { execute(*tree.build_partition, input); }
};

struct sizing_source : sirius_physical_operator {
 public:
  sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }
  sizing_source() : sirius_physical_operator(SiriusPhysicalOperatorType::PROJECTION, {}, 0) {}

  std::optional<std::size_t> total_source_output_bytes() const override { return projected_bytes; }
  std::optional<std::size_t> projected_bytes;
};

// Observe the sizing input at the consumer boundary, without context-level test counters.
// NESTED_LOOP_JOIN supplies a key-free partition; these tests exercise scheduling, not hashing.
struct sizing_consumer : sirius_physical_partition_consumer_operator {
  sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }
  sizing_consumer()
    : sirius_physical_partition_consumer_operator(
        SiriusPhysicalOperatorType::NESTED_LOOP_JOIN, {}, 0)
  {
  }

  partition_strategy get_partition_strategy(const partition_sizing_input& in)
  {
    inputs.push_back(in.total_bytes);
    rows.push_back(in.total_rows);
    measured_rows.push_back(in.measured_rows);
    resident_bytes.push_back(in.resident_bytes);
    count = natural_num_partitions(in.total_bytes, target_bytes, 1);
    return partition_strategy{
      count, false, false, partition_placement::unpinned(static_cast<std::size_t>(count))};
  }

  uint64_t target_bytes = 1;
  int count             = 0;
  std::vector<uint64_t> inputs;
  std::vector<uint64_t> rows;
  std::vector<std::optional<uint64_t>> measured_rows;
  std::vector<std::optional<uint64_t>> resident_bytes;
};

/// A one-column INT32 GPU batch of `num_rows` rows on `space`.
std::shared_ptr<data_batch> make_int_batch(memory_space& space, std::size_t num_rows)
{
  auto stream = default_stream();
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(sirius::test::vector_to_cudf_column<gpu_type_traits<int32_t>>(
    std::vector<int32_t>(num_rows, 1), stream, get_resource_ref(space)));
  auto representation = std::make_unique<gpu_table_representation>(
    std::make_unique<cudf::table>(std::move(columns)), space, stream);
  return data_batch::make(sirius::get_next_batch_id(), std::move(representation));
}

/// A stored batch whose stored size differs from its decoded size, like a spilled
/// compressed batch.
class compressed_size_representation : public idata_representation {
 public:
  compressed_size_representation(memory_space& space, std::size_t stored, std::size_t decoded)
    : idata_representation(space), _stored(stored), _decoded(decoded)
  {
  }
  [[nodiscard]] std::size_t get_size_in_bytes() const override { return _stored; }
  [[nodiscard]] std::size_t get_uncompressed_data_size_in_bytes() const override
  {
    return _decoded;
  }
  [[nodiscard]] std::unique_ptr<idata_representation> clone(::cuda::stream_ref) const override
  {
    return nullptr;
  }

 private:
  std::size_t _stored;
  std::size_t _decoded;
};

struct partition_sizing_fixture {
  explicit partition_sizing_fixture(bool enabled = true)
    : partition({},
                0,
                sirius::test::operator_utils::single_partition_spec(),
                MemoryBarrierType::FULL,
                nullptr,
                enabled)
  {
    // This fixture bypasses plan conversion, which normally assigns IDs before port wiring.
    bind_sizing({&partition}, 0);
    source.operator_id    = 0;
    partition.operator_id = 1;
    consumer.operator_id  = 2;

    auto* space = memory_manager->get_memory_space(Tier::GPU, 0);
    REQUIRE(space != nullptr);
    auto stream = default_stream();
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(sirius::test::vector_to_cudf_column<gpu_type_traits<int32_t>>(
      std::vector<int32_t>(100, 1), stream, get_resource_ref(*space)));
    auto representation = std::make_unique<gpu_table_representation>(
      std::make_unique<cudf::table>(std::move(columns)), *space, stream);
    received_bytes = representation->get_size_in_bytes();
    REQUIRE(received_bytes > 0);
    consumer.target_bytes = received_bytes;
    repo.add_data_batch(data_batch::make(sirius::get_next_batch_id(), std::move(representation)));

    source.set_pipeline(producer);
    sirius::pipeline::sirius_pipeline_build_state build_state;
    build_state.set_pipeline_source(*producer, source);
    build_state.set_pipeline_operators(*producer, {source});
    build_state.set_pipeline_sink(
      *producer, sirius::optional_ptr<sirius_physical_operator>(&source), 0);
    auto port          = std::make_unique<sirius_physical_operator::port>();
    port->type         = enabled ? MemoryBarrierType::PARTIAL : MemoryBarrierType::FULL;
    port->repo         = &repo;
    port->src_pipeline = producer;
    partition.add_port("default", std::move(port));
  }

  void bind_sizing(std::vector<sirius_physical_partition*> inputs, std::size_t driver)
  {
    auto const count = inputs.size();
    partition_exchange::bind(
      std::move(inputs), driver, false, [this, driver, count](auto const& stats, bool) {
        auto strategy = consumer.get_partition_strategy({stats[driver].bytes,
                                                         false,
                                                         false,
                                                         stats[driver].bytes,
                                                         stats[driver].rows,
                                                         stats[driver].measured_rows,
                                                         stats[driver].resident_bytes});
        consumer.set_placement(std::make_shared<partition_placement const>(strategy.placement));
        return std::vector<partition_layout>(count, {partition_mode::single, consumer.placement()});
      });
  }

  void finish(std::size_t bytes)
  {
    producer->get_memory_history().record(
      sirius::pipeline::task_memory_record{bytes, bytes, bytes});
    producer->finished = true;
  }

  decltype(sirius::test::operator_utils::initialize_memory_manager()) memory_manager =
    sirius::test::operator_utils::initialize_memory_manager();
  std::shared_ptr<controllable_pipeline> producer = std::make_shared<controllable_pipeline>(false);
  sizing_source source;
  shared_data_repository repo;
  sizing_consumer consumer;
  sirius_physical_partition partition;
  std::size_t received_bytes = 0;
};

}  // namespace

TEST_CASE("build PARTITION certifies its pushed input once before any batch leaves",
          "[physical_partition][dynamic_filter][construction]")
{
  partition_accumulation_fixture fixture;
  auto const first  = fixture.push({1, 3});
  auto const second = fixture.push({7001, 9001, 11003});
  // Two creator threads race for the first pull.
  auto pull_a = std::async(
    std::launch::async, [&] { return fixture.tree.build_partition->get_next_task_input_data(); });
  auto pull_b = std::async(
    std::launch::async, [&] { return fixture.tree.build_partition->get_next_task_input_data(); });
  auto input_a = pull_a.get();
  auto input_b = pull_b.get();
  REQUIRE(input_a);
  REQUIRE(input_b);
  REQUIRE_FALSE(fixture.repository.popped_before_decision.load());
  REQUIRE(fixture.repository.lookups.load() == 0);
  auto counters = fixture.stats.snapshot();
  REQUIRE(counters.accumulations_started == 1);
  REQUIRE(counters.accumulation_expected_contributions == 2);

  // The probe side never accumulates.
  fixture.execute(*fixture.tree.probe_partition, *input_a);
  REQUIRE(fixture.stats.snapshot().accumulation_completed_contributions == 0);

  fixture.contribute(*input_a);
  fixture.contribute(*input_b);
  fixture.tree.build_partition->finalize_operator();
  counters = fixture.stats.snapshot();
  REQUIRE(counters.accumulation_completed_contributions == 2);
  REQUIRE(counters.accumulation_publications_finished == 1);
  REQUIRE(counters.accumulations_skipped_error == 0);
  REQUIRE(fixture.channel->filter_count() == 1);
}

TEST_CASE("a push after certification fails, and is harmless once the ledger is abandoned",
          "[physical_partition][dynamic_filter][construction]")
{
  SECTION("certified: the late batch is rejected before it becomes poppable")
  {
    partition_accumulation_fixture fixture;
    fixture.push({1, 3});
    REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
    REQUIRE(fixture.stats.snapshot().accumulations_started == 1);
    auto late = make_numeric_batch<std::int32_t>(*fixture.gpu, {5}, cudf::type_id::INT32);
    REQUIRE_THROWS_AS(fixture.tree.build_partition->push_data_batch("default", late),
                      std::logic_error);
    REQUIRE(fixture.repository.total_size() == 0);
    fixture.tree.join->cancel_dynamic_filter_publication();
  }
  SECTION("declined (an ORDER BY input): the late batch is queued normally, and finalize ends")
  {
    partition_accumulation_fixture fixture{{.barrier = MemoryBarrierType::PIPELINE}};
    fixture.push({1, 3});
    auto input = fixture.tree.build_partition->get_next_task_input_data();
    REQUIRE(input);
    REQUIRE(fixture.channel->snapshot().terminal());
    fixture.contribute(*input);
    auto const counters = fixture.stats.snapshot();
    REQUIRE(counters.accumulations_declined_pipeline_barrier == 1);
    REQUIRE(counters.accumulations_started == 0);
    REQUIRE(counters.publication_attempts == 0);
    REQUIRE(counters.keys_considered == 0);
    auto late = make_numeric_batch<std::int32_t>(*fixture.gpu, {5}, cudf::type_id::INT32);
    REQUIRE_NOTHROW(fixture.tree.build_partition->push_data_batch("default", late));
    REQUIRE(fixture.repository.total_size() == 1);
    fixture.tree.build_partition->finalize_operator();
    REQUIRE(fixture.tree.join->dynamic_filter_session().terminal());
    REQUIRE(fixture.channel->filter_count() == 0);
  }
}

TEST_CASE("build PARTITION declines inputs it cannot account for",
          "[physical_partition][dynamic_filter][construction]")
{
  partition_accumulation_fixture fixture;
  auto const first  = fixture.push({1, 3});
  auto const second = fixture.push({7, 9});
  SECTION("a multi-batch task input fails the task before it can contribute")
  {
    REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
    REQUIRE_THROWS(fixture.contribute(pipelineable_operator_data({first, second})));
    REQUIRE(fixture.stats.snapshot().accumulation_completed_contributions == 0);
    fixture.tree.join->cancel_dynamic_filter_publication();
  }
  SECTION("a null-bearing task input")
  {
    REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
    fixture.contribute(pipelineable_operator_data({first, nullptr}));
    REQUIRE(fixture.stats.snapshot().accumulations_skipped_inventory == 1);
  }
  SECTION("a task input whose deferred columns are not yet materialized")
  {
    // A late-materialization directive on the PARTITION's port: the task input still carries
    // placeholders for deferred columns, so its keys cannot be accounted for.
    sirius::op::test_physical_operator scan{
      SiriusPhysicalOperatorType::ORDER_BY, duckdb::vector<sirius::logical_type>{}, 0};
    auto const pin    = std::make_shared<sirius::late_mat::pin_entry_handle>("accumulation_pin", 1);
    auto const origin = [&pin](std::uint32_t position) {
      return sirius::late_mat::column_origin{
        .handle = pin, .column_pos = position, .generation = pin->generation()};
    };
    std::vector<cudf::data_type> const schema{cudf::data_type{cudf::type_id::INT32},
                                              cudf::data_type{cudf::type_id::INT32}};
    auto pair =
      sirius::late_mat::make_defer_pair(schema, {0, 1}, schema, {0, 1}, {origin(0), origin(1)});
    REQUIRE(pair.valid());
    REQUIRE(
      sirius::planner::install_deferral(scan, *fixture.tree.build_partition, std::move(pair)));
    REQUIRE_FALSE(fixture.tree.build_partition->port_directive().empty());
    // Certification declines the directive before any partial array is allocated.
    REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
    REQUIRE(fixture.stats.snapshot().accumulations_started == 0);
    REQUIRE(fixture.stats.snapshot().accumulations_declined_port_directive == 1);
    REQUIRE(fixture.tree.join->dynamic_filter_session().terminal());
    fixture.contribute(pipelineable_operator_data({first}));
    REQUIRE(fixture.stats.snapshot().accumulations_skipped_inventory == 0);
    REQUIRE(fixture.stats.snapshot().accumulation_completed_contributions == 0);
  }
  SECTION("an extra repository partition")
  {
    fixture.repository.set_num_partitions(2);
    REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
    REQUIRE(fixture.stats.snapshot().accumulations_skipped_inventory == 1);
    REQUIRE(fixture.stats.snapshot().accumulations_started == 0);
  }
  SECTION("a second data-bearing port")
  {
    cucascade::shared_data_repository other_repository;
    other_repository.add_data_batch(
      make_numeric_batch<std::int32_t>(*fixture.gpu, {11}, cudf::type_id::INT32));
    auto other          = std::make_unique<sirius_physical_operator::port>();
    other->type         = MemoryBarrierType::FULL;
    other->repo         = &other_repository;
    other->src_pipeline = fixture.producer;
    fixture.tree.build_partition->add_port("other", std::move(other));
    REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
    REQUIRE(fixture.stats.snapshot().accumulations_skipped_inventory == 1);
    REQUIRE(fixture.stats.snapshot().accumulations_started == 0);
  }
  SECTION("a dependency-only port does not enlarge the input")
  {
    auto dependency          = std::make_unique<sirius_physical_operator::port>();
    dependency->type         = MemoryBarrierType::FULL;
    dependency->src_pipeline = fixture.producer;
    fixture.tree.build_partition->add_port("dependency", std::move(dependency));
    REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
    REQUIRE(fixture.stats.snapshot().accumulations_started == 1);
    REQUIRE(fixture.stats.snapshot().accumulation_expected_contributions == 2);
    fixture.tree.join->cancel_dynamic_filter_publication();
  }
  REQUIRE(fixture.channel->snapshot().empty());
}

TEST_CASE("a build input that cannot be read fails the task and leaves the accumulation to cancel",
          "[physical_partition][dynamic_filter][construction]")
{
  partition_accumulation_fixture fixture;
  auto const first  = fixture.push({1, 3});
  auto const second = fixture.push({7, 9});
  REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
  REQUIRE(fixture.stats.snapshot().accumulations_started == 1);
  {
    // A thread holding a batch's exclusive lock cannot also read it: the read lock throws, from the
    // PARTITION's own read of its input, before any contribution.
    auto const held = first->try_to_mutable();
    REQUIRE(held);
    REQUIRE_THROWS(fixture.contribute(pipelineable_operator_data({first})));
  }
  auto counters = fixture.stats.snapshot();
  REQUIRE(counters.accumulations_skipped_error == 0);
  REQUIRE(counters.accumulations_skipped_inventory == 0);
  REQUIRE(counters.accumulation_completed_contributions == 0);
  REQUIRE_FALSE(fixture.channel->snapshot().terminal());
  // The failed query cancels the join's publication, which ends the attempt.
  fixture.tree.join->cancel_dynamic_filter_publication();
  counters = fixture.stats.snapshot();
  REQUIRE(counters.publications_failed == 1);
  REQUIRE(fixture.channel->snapshot().terminal());
  REQUIRE(fixture.channel->snapshot().empty());
}

TEST_CASE("a final contributor rescheduled before its scatter publishes once on its retry",
          "[physical_partition][dynamic_filter][construction]")
{
  partition_accumulation_fixture fixture;
  std::vector<std::int32_t> many(300'000);
  std::iota(many.begin(), many.end(), 100);
  auto const first  = fixture.push({1, 3});
  auto const second = fixture.push(many);
  REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
  REQUIRE(fixture.stats.snapshot().accumulations_started == 1);
  fixture.contribute(pipelineable_operator_data({first}));

  // The final task's reservation cannot hold its scatter: its contribution commits, then the
  // scatter throws the out-of-memory that reschedules the task.
  pipelineable_operator_data const input({second});
  auto const stream = fixture.gpu->acquire_stream();
  {
    auto task_lease =
      sirius::op::detail::scoped_replica_reservation::try_acquire(*fixture.gpu, mib, stream);
    REQUIRE(task_lease);
    REQUIRE_THROWS_AS(fixture.tree.build_partition->execute(input, stream), rmm::out_of_memory);
    // The task path retires its stream before it releases the input.
    stream.sync();
  }
  // The attempt is still open: its counters reach the stats only when it settles.
  REQUIRE(fixture.stats.snapshot().accumulation_publications_finished == 0);
  REQUIRE_FALSE(fixture.channel->snapshot().terminal());

  // The retry re-enters with the same input: it scatters, then publishes.
  auto const output = fixture.tree.build_partition->execute(input, stream);
  stream.sync();
  REQUIRE(output);
  REQUIRE(dynamic_cast<pipelineable_operator_data const&>(*output).get_data_batches().size() == 2);
  auto const counters = fixture.stats.snapshot();
  REQUIRE(counters.accumulation_completed_contributions == 2);
  REQUIRE(counters.accumulation_duplicate_contributions == 1);
  REQUIRE(counters.accumulation_publications_finished == 1);
  REQUIRE(counters.accumulations_skipped_error == 0);
  REQUIRE(fixture.channel->filter_count() == 1);
  REQUIRE(fixture.channel->snapshot().terminal());
}

TEST_CASE("the build PARTITION's finalize releases storage a task thread retired",
          "[physical_partition][dynamic_filter][construction]")
{
  partition_accumulation_fixture fixture{{.per_thread_tracking = true}};
  auto const* allocator = fixture.gpu->get_memory_resource_of<Tier::GPU>();
  REQUIRE(allocator != nullptr);
  auto const first    = fixture.push({1, 3});
  auto const second   = fixture.push({7, 9});
  auto const baseline = allocator->get_total_allocated_bytes();
  REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
  REQUIRE(fixture.stats.snapshot().accumulations_started == 1);
  auto const partials = allocator->get_total_allocated_bytes();
  REQUIRE(partials > baseline);

  // A task thread declines the attempt (its input carries a null batch) and may not free the
  // partial arrays itself.
  auto const stream = fixture.gpu->acquire_stream();
  {
    auto task_lease =
      sirius::op::detail::scoped_replica_reservation::try_acquire(*fixture.gpu, mib, stream);
    REQUIRE(task_lease);
    (void)fixture.tree.build_partition->execute(pipelineable_operator_data({first, nullptr}),
                                                stream);
    stream.sync();
  }
  REQUIRE(fixture.stats.snapshot().accumulations_skipped_inventory == 1);
  REQUIRE(fixture.channel->snapshot().terminal());
  REQUIRE(allocator->get_total_allocated_bytes() == partials);
  // The build pipeline's end, before the join's.
  fixture.tree.build_partition->finalize_operator();
  REQUIRE(allocator->get_total_allocated_bytes() == baseline);
}

TEST_CASE("drained finalization closes and releases unfinished accumulated input",
          "[physical_partition][dynamic_filter][construction]")
{
  auto const per_thread = GENERATE(false, true);
  auto const pending    = GENERATE(false, true);
  auto const join_end   = GENERATE(false, true);
  CAPTURE(per_thread, pending, join_end);
  partition_accumulation_fixture fixture{{.per_thread_tracking = per_thread}};
  auto const first      = fixture.push({1, 3});
  auto const second     = fixture.push({7, 9});
  auto const* allocator = fixture.gpu->get_memory_resource_of<Tier::GPU>();
  auto const baseline   = allocator->get_total_allocated_bytes();
  REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
  REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
  REQUIRE(fixture.repository.total_size() == 0);
  auto const stream = fixture.gpu->acquire_stream();
  fixture.tree.join->dynamic_filter_session().contribute(
    first->get_batch_id(), first->to_read_only(), stream);
  if (pending) {
    fixture.tree.join->dynamic_filter_session().contribute(
      second->get_batch_id(), second->to_read_only(), stream);
  }
  stream.sync();
  REQUIRE_FALSE(fixture.channel->snapshot().terminal());
  REQUIRE(allocator->get_total_allocated_bytes() > baseline);

  auto* finalizer = join_end ? static_cast<sirius_physical_operator*>(fixture.tree.join.get())
                             : fixture.tree.build_partition;
  finalizer->finalize_operator();
  REQUIRE(fixture.channel->snapshot().terminal());
  REQUIRE(fixture.channel->snapshot().empty());
  REQUIRE(allocator->get_total_allocated_bytes() == baseline);
  auto const counters = fixture.stats.snapshot();
  REQUIRE(counters.accumulations_incomplete == (pending ? 0 : 1));
  REQUIRE(counters.accumulations_abandoned == (pending ? 1 : 0));
  REQUIRE(counters.publications_finished == 1);
  finalizer->finalize_operator();
  REQUIRE(fixture.stats.snapshot().publications_finished == 1);
  REQUIRE(allocator->get_total_allocated_bytes() == baseline);
}

TEST_CASE("single-partition and broadcast builds construct at the PARTITION and end Terminal",
          "[physical_partition][dynamic_filter][construction]")
{
  auto const broadcast = GENERATE(false, true);
  CAPTURE(broadcast);
  partition_accumulation_fixture fixture{{.preset_partition_count = false}};
  cucascade::shared_data_repository probe_input;
  std::array<cucascade::shared_data_repository, 2> join_input;
  if (broadcast) {
    fixture.tree.join->set_active_gpu_ids({0, 1});
    fixture.tree.build_partition->add_next_port_after_sink(
      {fixture.tree.join->children[1].get(), "default", {}});
    auto probe_port          = std::make_unique<sirius_physical_operator::port>();
    probe_port->type         = MemoryBarrierType::FULL;
    probe_port->repo         = &probe_input;
    probe_port->src_pipeline = fixture.producer;
    fixture.tree.probe_partition->add_port("default", std::move(probe_port));
  } else {
    fixture.tree.build_partition->set_fixed_layout(
      sirius::test::operator_utils::fixed_hash_layout(1));
  }
  std::size_t index = 0;
  for (auto const name : {"build", "default"}) {
    auto port  = std::make_unique<sirius_physical_operator::port>();
    port->type = MemoryBarrierType::FULL;
    port->repo = &join_input[index++];
    fixture.tree.join->add_port(name, std::move(port));
  }
  fixture.push({1, 3, 7, 9});
  auto input = fixture.tree.build_partition->get_next_task_input_data();
  REQUIRE(input);
  if (broadcast) { REQUIRE(fixture.tree.join->is_build_probe_mode()); }
  REQUIRE(fixture.stats.snapshot().accumulations_started == 1);
  // The forward path contributes and, as the Publishing Task, publishes before returning; a retry
  // of the same task counts a duplicate and publishes nothing more.
  fixture.contribute(*input);
  REQUIRE(fixture.channel->snapshot().terminal());
  auto const published = fixture.channel->filter_count();
  fixture.contribute(*input);
  REQUIRE(fixture.channel->filter_count() == published);
  REQUIRE(fixture.stats.snapshot().accumulation_duplicate_contributions == 1);
  REQUIRE_FALSE(fixture.channel->snapshot().empty());
  fixture.tree.build_partition->finalize_operator();
  REQUIRE(fixture.tree.join->dynamic_filter_session().terminal());
  auto const counters = fixture.stats.snapshot();
  REQUIRE(counters.accumulation_completed_contributions == 1);
  REQUIRE(counters.publication_attempts == 1);
  REQUIRE(counters.publications_finished == 1);
}

TEST_CASE("a single-partition build over the Bloom cap gets no Bloom and ends Terminal",
          "[physical_partition][dynamic_filter][construction]")
{
  partition_accumulation_fixture fixture{
    {.cap = 1, .preset_partition_count = false, .inlist_max_l2_fraction = 0.0}};
  sirius::test::scoped_recording_log_sink sink{"debug"};
  fixture.tree.build_partition->set_fixed_layout(
    sirius::test::operator_utils::fixed_hash_layout(1));
  std::vector<std::int32_t> values(100);
  std::iota(values.begin(), values.end(), 0);
  fixture.push(values);
  REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
  auto const counters = fixture.stats.snapshot();
  REQUIRE(counters.keys_skipped_bloom_size_gate == 1);
  REQUIRE(counters.accumulations_started == 0);
  REQUIRE(fixture.tree.join->dynamic_filter_session().terminal());
  std::vector<std::string> lines;
  for (auto const& record : sink.records()) {
    if (record.message.starts_with("[dynamic_filter_key] ")) { lines.push_back(record.message); }
  }
  REQUIRE(lines.size() == 1);
  CHECK(lines.front().find(" kind=none ") != std::string::npos);
  CHECK(lines.front().ends_with(" reason=bloom_cap"));
  fixture.tree.build_partition->finalize_operator();
  REQUIRE(fixture.channel->snapshot().terminal());
  REQUIRE(fixture.channel->filter_count() == 0);
}

namespace {

/**
 * @brief A compressed spill that exposes only its row count, as `enable_spill_compression` leaves
 * one.
 */
class compressed_spill final : public sirius::simpatico_compressed_representation {
 public:
  explicit compressed_spill(memory_space& space) : simpatico_compressed_representation(space) {}
  [[nodiscard]] std::int64_t num_rows() const noexcept override { return 2; }
  [[nodiscard]] std::size_t get_size_in_bytes() const override { return 0; }
  [[nodiscard]] std::size_t get_uncompressed_data_size_in_bytes() const override { return 0; }
  [[nodiscard]] std::unique_ptr<idata_representation> clone(::cuda::stream_ref) const override
  {
    return std::make_unique<compressed_spill>(get_memory_space());
  }
};

/**
 * @brief Converts `batch` to `Representation` in `space` on `stream` (not the default stream, which
 * batched copies reject), as the downgrade executor would.
 */
template <class Representation>
void move_batch(data_batch& batch, memory_space const& space, ::cuda::stream_ref stream)
{
  {
    auto writable = batch.to_mutable();
    writable.convert_to<Representation>(
      sirius::converter_registry::get(), const_cast<memory_space*>(&space), stream);
  }
  stream.sync();
}

}  // namespace

TEST_CASE("a compressed spilled build arrival declines construction at the PARTITION",
          "[physical_partition][dynamic_filter][construction]")
{
  partition_accumulation_fixture fixture;
  fixture.push({1, 3});
  auto compressed =
    data_batch::make(sirius::get_next_batch_id(),
                     std::make_unique<compressed_spill>(const_cast<memory_space&>(*fixture.host)));
  fixture.tree.build_partition->push_data_batch("default", compressed);
  REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
  auto const counters = fixture.stats.snapshot();
  REQUIRE(counters.accumulations_declined_compressed_arrival == 1);
  REQUIRE(counters.accumulations_started == 0);
  REQUIRE(fixture.tree.join->dynamic_filter_session().terminal());
  REQUIRE(fixture.channel->snapshot().terminal());
  REQUIRE(fixture.channel->filter_count() == 0);
}

TEST_CASE("a build batch that arrives spilled to host publishes once it is back on the GPU",
          "[physical_partition][dynamic_filter][construction]")
{
  partition_accumulation_fixture fixture;
  fixture.push({1, 3});
  auto spilled = make_numeric_batch<std::int32_t>(*fixture.gpu, {7, 9, 11}, cudf::type_id::INT32);
  default_stream().sync();
  auto const stream = fixture.gpu->acquire_stream();
  move_batch<host_data_representation>(*spilled, *fixture.host, stream);
  fixture.tree.build_partition->push_data_batch("default", spilled);
  auto first = fixture.tree.build_partition->get_next_task_input_data();
  REQUIRE(first);
  REQUIRE(fixture.stats.snapshot().accumulations_started == 1);
  auto second = fixture.tree.build_partition->get_next_task_input_data();
  REQUIRE(second);
  // A task runs on the GPU: the executor brings a spilled input back before the operator runs.
  move_batch<gpu_table_representation>(*spilled, *fixture.gpu, stream);
  fixture.contribute(*first);
  fixture.contribute(*second);
  auto const counters = fixture.stats.snapshot();
  REQUIRE(counters.accumulation_completed_contributions == 2);
  REQUIRE(counters.accumulations_skipped_inventory == 0);
  REQUIRE(counters.accumulation_publications_finished == 1);
  REQUIRE(fixture.channel->snapshot().terminal());
  REQUIRE(fixture.channel->filter_count() == 1);
}

TEST_CASE("an empty build ends Terminal without a filter",
          "[physical_partition][dynamic_filter][construction]")
{
  partition_accumulation_fixture fixture{{.preset_partition_count = false}};
  fixture.tree.build_partition->set_fixed_layout(
    sirius::test::operator_utils::fixed_hash_layout(1));
  sirius::test::scoped_recording_log_sink sink{"debug"};
  // The task creator claims input only while a port holds a batch, so no task certifies an empty
  // build and its session is still OPEN when the PARTITION finalizes.
  REQUIRE(fixture.tree.build_partition->all_ports_empty());
  REQUIRE_FALSE(fixture.tree.join->dynamic_filter_session().terminal());
  fixture.tree.build_partition->finalize_operator();
  REQUIRE(fixture.tree.join->dynamic_filter_session().terminal());
  REQUIRE(fixture.channel->snapshot().terminal());
  REQUIRE(fixture.channel->filter_count() == 0);
  // Skipped without an attempt: nothing was certified, declined, or left incomplete.
  auto const counters = fixture.stats.snapshot();
  REQUIRE(counters.publication_attempts == 0);
  REQUIRE(counters.accumulations_started == 0);
  REQUIRE(counters.accumulations_skipped_inventory == 0);
  REQUIRE(counters.accumulations_incomplete == 0);
  REQUIRE(counters.publications_finished == 0);
  REQUIRE(counters.publications_failed == 0);
  std::vector<std::string> lines;
  for (auto const& record : sink.records()) {
    if (record.message.starts_with("[dynamic_filter_key] ")) { lines.push_back(record.message); }
  }
  REQUIRE(lines.size() == 1);
  CHECK(lines.front().find(" kind=none ") != std::string::npos);
  CHECK(lines.front().ends_with(" reason=not_constructed"));
}

TEST_CASE("a constructing forward-layout PARTITION budgets its task scratch",
          "[physical_partition][dynamic_filter][construction][memory_estimate]")
{
  partition_accumulation_fixture fixture{{.preset_partition_count = false}};
  fixture.tree.build_partition->set_fixed_layout(
    sirius::test::operator_utils::fixed_hash_layout(1));
  std::size_t const bytes = 4096;
  // Not constructing yet: a forward layout keeps the task's own fallback.
  REQUIRE(fixture.tree.build_partition->no_history_peak_memory_estimate({1, bytes}) == 0);
  fixture.push({1, 3, 7, 9});
  REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
  auto const scratch = fixture.tree.join->dynamic_filter_session().task_scratch_bound();
  REQUIRE(scratch > 0);
  REQUIRE(fixture.tree.build_partition->no_history_peak_memory_estimate({1, bytes}) ==
          2 * bytes + scratch);
  // Once the attempt ends early no later task constructs, so the forward layout's own fallback
  // returns before the site finalizes and releases construction.
  fixture.tree.join->dynamic_filter_session().decline_task_input();
  REQUIRE(fixture.stats.snapshot().accumulations_skipped_inventory == 1);
  REQUIRE(fixture.tree.join->dynamic_filter_session().task_scratch_bound() == 0);
  REQUIRE(fixture.tree.build_partition->no_history_peak_memory_estimate({1, bytes}) == 0);
  fixture.tree.build_partition->finalize_operator();
}

TEST_CASE("a constructing forward layout adds no wait and no wake to its FULL input",
          "[physical_partition][dynamic_filter][construction][scheduling]")
{
  partition_accumulation_fixture fixture{{.preset_partition_count = false}};
  fixture.tree.build_partition->set_fixed_layout(
    sirius::test::operator_utils::fixed_hash_layout(1));
  sirius::op::test_physical_operator upstream{
    SiriusPhysicalOperatorType::PROJECTION, duckdb::vector<sirius::logical_type>{}, 0};
  sirius::pipeline::sirius_pipeline_build_state state;
  state.add_pipeline_operator(*fixture.producer, upstream);
  fixture.producer->finished.store(false);
  fixture.push({1, 3});
  fixture.push({7, 9});
  // While the source produces, the base FULL-barrier hint already waits on it: certification adds
  // no wait of its own.
  auto hint = fixture.tree.build_partition->get_next_task_hint();
  REQUIRE(hint);
  REQUIRE(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
  REQUIRE(hint->producer == &upstream);
  fixture.producer->finished.store(true);
  // Once it finished, every READY hint yields a task: certification never leaves a wake that
  // claims nothing.
  std::vector<std::unique_ptr<operator_data>> inputs;
  while (!fixture.tree.build_partition->all_ports_empty()) {
    hint = fixture.tree.build_partition->get_next_task_hint();
    REQUIRE(hint);
    REQUIRE(hint->hint == TaskCreationHint::READY);
    auto input = fixture.tree.build_partition->get_next_task_input_data();
    REQUIRE(input);
    inputs.push_back(std::move(input));
  }
  REQUIRE(inputs.size() == 2);
  REQUIRE(fixture.stats.snapshot().accumulations_started == 1);
  for (auto const& input : inputs) {
    fixture.contribute(*input);
  }
  REQUIRE(fixture.channel->snapshot().terminal());
  REQUIRE(fixture.channel->filter_count() > 0);
  // Publication asks for no further task.
  hint = fixture.tree.build_partition->get_next_task_hint();
  REQUIRE((!hint || hint->hint != TaskCreationHint::READY));
  fixture.tree.build_partition->finalize_operator();
}

TEST_CASE("a non-FULL build input never accumulates and never blocks",
          "[physical_partition][dynamic_filter][construction]")
{
  sirius::op::test_physical_operator order_by{
    SiriusPhysicalOperatorType::ORDER_BY, duckdb::vector<sirius::logical_type>{}, 0};
  partition_accumulation_fixture fixture{{.barrier = MemoryBarrierType::PIPELINE}};
  REQUIRE(fixture.tree.build_partition->input_barrier_for(order_by) == MemoryBarrierType::PIPELINE);
  fixture.producer->finished.store(false);
  fixture.push({1, 3});
  auto input = fixture.tree.build_partition->get_next_task_input_data();
  REQUIRE(input);
  REQUIRE(fixture.stats.snapshot().accumulations_declined_pipeline_barrier == 1);
  REQUIRE(fixture.stats.snapshot().accumulations_skipped_inventory == 0);
  REQUIRE(fixture.stats.snapshot().accumulations_started == 0);
  fixture.contribute(*input);
  REQUIRE(fixture.stats.snapshot().accumulation_completed_contributions == 0);
  // Later batches are queued and pulled as usual.
  REQUIRE_NOTHROW(fixture.push({5, 7}));
  REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
  fixture.tree.join->cancel_dynamic_filter_publication();
}

TEST_CASE("a FULL build input is certified only after its source pipeline finished",
          "[physical_partition][dynamic_filter][construction]")
{
  SECTION("an unfinished source keeps every batch queued")
  {
    partition_accumulation_fixture fixture;
    fixture.push({1, 3});
    fixture.producer->finished.store(false);
    REQUIRE_FALSE(fixture.tree.build_partition->get_next_task_input_data());
    REQUIRE(fixture.repository.total_size() == 1);
    REQUIRE(fixture.stats.snapshot().publication_attempts == 0);
    fixture.producer->finished.store(true);
    REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
    REQUIRE(fixture.stats.snapshot().accumulations_started == 1);
    fixture.tree.join->cancel_dynamic_filter_publication();
  }
  SECTION("one partition constructs too")
  {
    partition_accumulation_fixture fixture{{.preset_partition_count = false}};
    fixture.tree.build_partition->set_fixed_layout(
      sirius::test::operator_utils::fixed_hash_layout(1));
    fixture.push({1, 3});
    REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
    auto const counters = fixture.stats.snapshot();
    REQUIRE(counters.publication_attempts == 1);
    REQUIRE(counters.accumulations_started == 1);
    REQUIRE(counters.accumulations_skipped_inventory == 0);
    fixture.tree.join->cancel_dynamic_filter_publication();
  }
}

TEST_CASE("partition sizing uses a projection and keeps its first decision",
          "[physical_partition][size_estimation]")
{
  partition_sizing_fixture f;
  f.source.projected_bytes = 4 * f.received_bytes;
  auto hint                = f.partition.get_next_task_hint();
  REQUIRE(hint.has_value());
  REQUIRE(hint->hint == TaskCreationHint::READY);
  // Scheduling and sizing must agree even if the source projection changes between them.
  f.source.projected_bytes = 6 * f.received_bytes;
  REQUIRE(f.partition.get_next_task_input_data());
  REQUIRE(f.consumer.inputs == std::vector<uint64_t>{4 * f.received_bytes});
  CHECK(f.consumer.count == 4);
  // The consumer's placement is latched with the count.
  REQUIRE(f.consumer.placement() != nullptr);
  CHECK(f.consumer.placement()->num_partitions() == 4);

  // A later sizing attempt must keep the count, even when the final total differs.
  f.finish(8 * f.received_bytes);
  CHECK_FALSE(f.partition.get_next_task_input_data());
  CHECK(f.consumer.inputs.size() == 1);
}

TEST_CASE("partition sizing waits for an estimate even with a queued batch",
          "[physical_partition][size_estimation]")
{
  partition_sizing_fixture f;
  auto hint = f.partition.get_next_task_hint();
  REQUIRE(hint.has_value());
  CHECK(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
  CHECK(hint->producer == &f.source);
  CHECK(f.consumer.inputs.empty());

  // Completion supplies an exact total even when no projection was available.
  f.finish(f.received_bytes);
  hint = f.partition.get_next_task_hint();
  REQUIRE(hint.has_value());
  REQUIRE(hint->hint == TaskCreationHint::READY);
  REQUIRE(f.partition.get_next_task_input_data());
  REQUIRE(f.consumer.inputs == std::vector<uint64_t>{f.received_bytes});
  CHECK(f.consumer.count == 1);
  CHECK(f.partition.no_history_peak_memory_estimate({1, f.received_bytes}) == 0);
}

TEST_CASE("partition sizing uses completed output instead of a stale source projection",
          "[physical_partition][size_estimation]")
{
  partition_sizing_fixture f;
  f.source.projected_bytes = 8 * f.received_bytes;
  f.finish(f.received_bytes);
  REQUIRE(f.partition.get_next_task_input_data());
  REQUIRE(f.consumer.inputs == std::vector<uint64_t>{f.received_bytes});
  CHECK(f.consumer.count == 1);
}

TEST_CASE("partition sizing floors a projection at the bytes already received",
          "[physical_partition][size_estimation]")
{
  partition_sizing_fixture f;
  f.source.projected_bytes = f.received_bytes / 2;
  REQUIRE(f.partition.get_next_task_input_data());
  REQUIRE(f.consumer.inputs == std::vector<uint64_t>{f.received_bytes});
  CHECK(f.consumer.count == 1);
}

TEST_CASE("disabled partition estimation waits for completion and uses measured input",
          "[physical_partition][size_estimation]")
{
  partition_sizing_fixture f(false);
  f.source.projected_bytes = 4 * f.received_bytes;
  auto hint                = f.partition.get_next_task_hint();
  REQUIRE(hint.has_value());
  CHECK(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);

  f.finish(f.received_bytes);
  hint = f.partition.get_next_task_hint();
  REQUIRE(hint.has_value());
  REQUIRE(hint->hint == TaskCreationHint::READY);
  REQUIRE(f.partition.get_next_task_input_data());
  REQUIRE(f.consumer.inputs == std::vector<uint64_t>{f.received_bytes});
  CHECK(f.consumer.count == 1);
}

TEST_CASE("partition sizing counts a compressed batch at its decoded size",
          "[physical_partition][size_estimation]")
{
  partition_sizing_fixture f(false);
  // Tasks decode their input, so a batch stored at a quarter of its size must still
  // count in full; counting it as stored would give each partition four times the
  // intended bytes.
  auto* host = f.memory_manager->get_memory_space(Tier::HOST, 0);
  REQUIRE(host != nullptr);
  f.repo.add_data_batch(data_batch::make(sirius::get_next_batch_id(),
                                         std::make_unique<compressed_size_representation>(
                                           *host, f.received_bytes, 4 * f.received_bytes)));
  f.finish(5 * f.received_bytes);

  REQUIRE(f.partition.get_next_task_input_data());
  REQUIRE(f.consumer.inputs == std::vector<uint64_t>{5 * f.received_bytes});
  CHECK(f.consumer.count == 5);
}

TEST_CASE("partition sizing preserves integer bytes above double precision",
          "[physical_partition][size_estimation]")
{
  partition_sizing_fixture f;
  constexpr uint64_t bytes = (uint64_t{1} << 53) + 1;
  f.consumer.target_bytes  = bytes;
  SECTION("projected") { f.source.projected_bytes = bytes; }
  SECTION("upstream complete") { f.finish(bytes); }

  REQUIRE(f.partition.get_next_task_input_data());
  REQUIRE(f.consumer.inputs == std::vector<uint64_t>{bytes});
  CHECK(f.consumer.count == 1);
}

TEST_CASE("native join preparation aligns evaluated and compressed keys across four partitions",
          "[physical_partition][native_join_keys]")
{
  using namespace sirius::ast;
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space  = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space);
  auto const shape        = GENERATE(0, 1, 2);
  auto const null_safe    = GENERATE(false, true);
  auto const key_type     = sirius::logical_type::make(sirius::type_id::BIGINT);
  auto const payload_type = sirius::logical_type::make(sirius::type_id::INTEGER);
  auto operand            = [&]() {
    auto ref = std::make_unique<node>(sirius::ast::reference{0, key_type});
    if (shape == 0) { return ref; }
    if (shape == 1) {
      return std::make_unique<node>(cast{std::move(ref),
                                         sirius::logical_type::make(sirius::type_id::DOUBLE),
                                         false,
                                         cast_kind::semantic});
    }
    std::vector<std::unique_ptr<node>> args;
    args.push_back(std::move(ref));
    args.push_back(std::make_unique<node>(constant{sirius::value{int64_t{1}}, key_type}));
    return std::make_unique<node>(
      function_call{sirius::function_id::add, std::move(args), key_type});
  };
  auto child = [&]() {
    return make_uniq<sirius::op::test_physical_operator>(
      SiriusPhysicalOperatorType::TABLE_SCAN,
      vector<sirius::logical_type>{key_type, payload_type},
      6);
  };
  LogicalComparisonJoin logical(JoinType::INNER);
  logical.types = {LogicalType::INTEGER, LogicalType::INTEGER};
  vector<sirius::join_condition> conditions;
  conditions.push_back(
    {operand(),
     operand(),
     null_safe ? sirius::comparison_type::not_distinct_from : sirius::comparison_type::equal});
  sirius_physical_hash_join join(
    logical, child(), child(), std::move(conditions), JoinType::INNER, {1}, {1}, {}, 6);
  join.operator_id = 0;
  for (std::size_t i = 0; i < join.children.size(); ++i) {
    join.children[i]->operator_id = i + 1;
  }
  REQUIRE(join.conditions[0].left->holds<sirius::ast::reference>());
  REQUIRE(join.conditions[0].right->holds<sirius::ast::reference>());
  REQUIRE(join.lhs_output_columns.col_idxs == std::vector<cudf::size_type>{1});
  REQUIRE(join.rhs_output_columns.col_idxs == std::vector<cudf::size_type>{1});

  auto left = concatenate_batches_horizontal(
    {make_numeric_batch_with_nulls<int16_t>(
       *space, {0, 1, 2, 3, 4, 5}, {true, true, true, true, true, false}, cudf::type_id::INT16),
     make_numeric_batch<int32_t>(*space, {0, 1, 2, 3, 4, 5}, cudf::type_id::INT32)},
    *space);
  auto right = concatenate_batches_horizontal(
    {make_numeric_batch_with_nulls<int64_t>(
       *space, {0, 1, 2, 3, 4, 5}, {true, true, true, true, true, false}, cudf::type_id::INT64),
     make_numeric_batch<int32_t>(*space, {0, 1, 2, 3, 4, 5}, cudf::type_id::INT32)},
    *space);
  auto materialize = [&](std::size_t side, auto batch) {
    auto* projection = dynamic_cast<sirius_physical_projection*>(join.children[side].get());
    if (!projection) { return batch; }
    auto result = projection->execute(pipelineable_operator_data({batch}), default_stream());
    return dynamic_cast<pipelineable_operator_data&>(*result).get_data_batches()[0];
  };
  left  = materialize(0, left);
  right = materialize(1, right);
  sirius_physical_partition probe(
    join.children[0]->types, 6, sirius::test::operator_utils::hash_partition_spec(join, false));
  sirius_physical_partition build(
    join.children[1]->types, 6, sirius::test::operator_utils::hash_partition_spec(join, true));
  probe.operator_id = 10;
  build.operator_id = 11;
  probe.set_fixed_layout(sirius::test::operator_utils::fixed_hash_layout(4));
  build.set_fixed_layout(sirius::test::operator_utils::fixed_hash_layout(4));
  auto left_result  = probe.execute(pipelineable_operator_data({left}), default_stream());
  auto right_result = build.execute(pipelineable_operator_data({right}), default_stream());
  auto const& left_parts =
    dynamic_cast<pipelineable_operator_data&>(*left_result).get_data_batches();
  auto const& right_parts =
    dynamic_cast<pipelineable_operator_data&>(*right_result).get_data_batches();
  REQUIRE(left_parts.size() == 4);
  REQUIRE(right_parts.size() == 4);
  std::vector<int32_t> joined;
  for (std::size_t p = 0; p < 4; ++p) {
    auto lhs = copy_column_to_host<int32_t>(sirius::get_cudf_table_view(*left_parts[p]).column(1));
    auto rhs = copy_column_to_host<int32_t>(sirius::get_cudf_table_view(*right_parts[p]).column(1));
    std::sort(lhs.begin(), lhs.end());
    std::sort(rhs.begin(), rhs.end());
    CHECK(lhs == rhs);
    auto output =
      join.execute(pipelineable_operator_data({left_parts[p], right_parts[p]}), default_stream());
    auto const& batches = dynamic_cast<pipelineable_operator_data&>(*output).get_data_batches();
    for (auto const& batch : batches) {
      auto const view = sirius::get_cudf_table_view(*batch);
      REQUIRE(view.num_columns() == 2);
      auto ids = copy_column_to_host<int32_t>(view.column(0));
      CHECK(ids == copy_column_to_host<int32_t>(view.column(1)));
      joined.insert(joined.end(), ids.begin(), ids.end());
    }
  }
  std::sort(joined.begin(), joined.end());
  CHECK(joined ==
        (null_safe ? std::vector<int32_t>{0, 1, 2, 3, 4, 5} : std::vector<int32_t>{0, 1, 2, 3, 4}));
}

TEST_CASE("partition sizing reports the measured input rows",
          "[physical_partition][size_estimation]")
{
  partition_sizing_fixture f(false);
  f.finish(f.received_bytes);
  REQUIRE(f.partition.get_next_task_input_data());
  REQUIRE(f.consumer.rows == std::vector<uint64_t>{100});
}

TEST_CASE("partition sizing projects rows with a projected byte total",
          "[physical_partition][size_estimation]")
{
  partition_sizing_fixture f;
  f.source.projected_bytes = 4 * f.received_bytes;
  REQUIRE(f.partition.get_next_task_input_data());
  REQUIRE(f.consumer.inputs == std::vector<uint64_t>{4 * f.received_bytes});
  REQUIRE(f.consumer.rows == std::vector<uint64_t>{400});
  REQUIRE(f.consumer.measured_rows == std::vector<std::optional<uint64_t>>{std::nullopt});
  REQUIRE(f.consumer.resident_bytes == std::vector<std::optional<uint64_t>>{std::nullopt});
}

TEST_CASE("sibling partition sizing reports the sizing side's rows", "[physical_partition]")
{
  bool const drives = GENERATE(true, false);
  partition_sizing_fixture f(false);
  f.finish(f.received_bytes);

  // A sibling holding 30 rows; the pair sizes from whichever side drives the count.
  shared_data_repository sibling_repo;
  auto* space = f.memory_manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space != nullptr);
  sibling_repo.add_data_batch(make_int_batch(*space, 30));
  sirius_physical_partition sibling({}, 0, sirius::test::operator_utils::single_partition_spec());
  sibling.operator_id = 3;
  auto port           = std::make_unique<sirius_physical_operator::port>();
  port->type          = MemoryBarrierType::FULL;
  port->repo          = &sibling_repo;
  port->src_pipeline  = f.producer;
  sibling.add_port("default", std::move(port));
  f.bind_sizing({&f.partition, &sibling}, drives ? 0 : 1);

  REQUIRE(f.partition.get_next_task_input_data());
  REQUIRE(f.consumer.rows == std::vector<uint64_t>{drives ? 100u : 30u});
  REQUIRE(f.consumer.measured_rows == std::vector<std::optional<uint64_t>>{drives ? 100u : 30u});
}

TEST_CASE("partition sizing measures exact rows and decoded bytes across build batches",
          "[physical_partition][build_probe]")
{
  partition_sizing_fixture f(false);
  auto* space = f.memory_manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space != nullptr);
  auto batch              = make_int_batch(*space, 50);
  auto const second_bytes = batch->to_read_only().get_data()->get_uncompressed_data_size_in_bytes();
  f.repo.add_data_batch(batch);
  f.finish(f.received_bytes + second_bytes);

  REQUIRE(f.partition.get_next_task_input_data());
  REQUIRE(f.consumer.measured_rows == std::vector<std::optional<uint64_t>>{150});
  REQUIRE(f.consumer.resident_bytes ==
          std::vector<std::optional<uint64_t>>{f.received_bytes + second_bytes});
}

TEST_CASE("partition sizing counts decoded compressed payload and exact host rows",
          "[physical_partition][build_probe]")
{
  partition_sizing_fixture f(false);
  auto* host = f.memory_manager->get_memory_space(Tier::HOST, 0);
  REQUIRE(host != nullptr);
  // Only metadata is read; the empty blob is never decoded.
  auto representation = std::make_unique<sirius::compressed_host_representation>(
    *host,
    std::make_shared<sirius::pinned_compressed_blob>(),
    std::vector<std::string>{"k"},
    10,
    4000,
    1000);
  f.repo.add_data_batch(data_batch::make(sirius::get_next_batch_id(), std::move(representation)));
  f.finish(f.received_bytes + 4000);

  REQUIRE(f.partition.get_next_task_input_data());
  REQUIRE(f.consumer.inputs == std::vector<uint64_t>{f.received_bytes + 4000});
  REQUIRE(f.consumer.measured_rows == std::vector<std::optional<uint64_t>>{1100});
  REQUIRE(f.consumer.resident_bytes ==
          std::vector<std::optional<uint64_t>>{f.received_bytes + 4000});
}

TEST_CASE("fixed hash routing and concat-all assemble fragmented input for an opaque consumer",
          "[physical_partition][physical_concat]")
{
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space  = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space);
  auto types =
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});
  sirius_physical_partition router(types, 6, partition_spec{{0}});
  sirius_physical_concat concat(types, 6, true);
  sirius::op::test_physical_operator consumer(SiriusPhysicalOperatorType::WINDOW, types, 6);
  cucascade::shared_data_repository concat_repo;
  cucascade::shared_data_repository consumer_repo;
  auto producer             = std::make_shared<controllable_pipeline>(false);
  auto concat_port          = std::make_unique<sirius_physical_operator::port>();
  concat_port->type         = MemoryBarrierType::PARTIAL;
  concat_port->repo         = &concat_repo;
  concat_port->src_pipeline = producer;
  concat.add_port("default", std::move(concat_port));
  auto consumer_port  = std::make_unique<sirius_physical_operator::port>();
  consumer_port->type = MemoryBarrierType::FULL;
  consumer_port->repo = &consumer_repo;
  consumer.add_port("default", std::move(consumer_port));
  router.add_next_port_after_sink({&concat, "default"});
  concat.add_next_port_after_sink({&consumer, "default"});
  router.set_fixed_layout({partition_mode::hash, partition_placement::unpinned(4)});
  for (auto const& values : std::vector<std::vector<int32_t>>{{1, 2, 1}, {2, 3, 1}}) {
    auto batch = make_numeric_batch<int32_t>(*space, values, cudf::type_id::INT32);
    // Only the key column is used in this fixture; payload/schema preservation is covered above.
    auto output = router.execute(pipelineable_operator_data({batch}), default_stream());
    router.sink(*output, default_stream());
    CHECK_FALSE(concat.get_next_task_input_data());
  }
  producer->finished = true;
  std::vector<int32_t> rows;
  std::unordered_map<int32_t, std::size_t> destinations;
  std::size_t tasks = 0;
  while (auto input = concat.get_next_task_input_data()) {
    auto output         = concat.execute(*input, default_stream());
    auto const& indexed = dynamic_cast<partitioned_operator_data const&>(*output);
    REQUIRE(indexed.get_partition_idx());
    auto const values = copy_column_to_host<int32_t>(
      sirius::get_cudf_table_view(*indexed.get_data_batches().front()).column(0));
    for (auto key : values) {
      auto entry = destinations.emplace(key, *indexed.get_partition_idx()).first;
      CHECK(entry->second == *indexed.get_partition_idx());
      rows.push_back(key);
    }
    concat.sink(*output, default_stream());
    ++tasks;
  }
  std::sort(rows.begin(), rows.end());
  CHECK(rows == std::vector<int32_t>{1, 1, 1, 2, 2, 3});
  CHECK(tasks == 4);
  CHECK(consumer_repo.num_partitions() == 4);
  CHECK(consumer_repo.total_size() == 4);
}

//===----------------------------------------------------------------------===//
// Routing record
//===----------------------------------------------------------------------===//

namespace {

/// A CONCAT that calls `before_deposit` when a batch is pushed to it, before the batch is added to
/// its input repository.
struct observed_concat final : sirius_physical_concat {
  using sirius_physical_concat::sirius_physical_concat;
  std::function<void()> before_deposit;

 protected:
  void on_input_batch_pushed(std::string_view port_id, data_batch& batch) override
  {
    if (before_deposit) { before_deposit(); }
    sirius_physical_concat::on_input_batch_pushed(port_id, batch);
  }
};

/// A plain router with an input port of its own that deposits into a `concat_all` CONCAT.
struct routing_fixture {
  using routed_total = sirius_physical_partition::routing_record::routed_total;

  std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> manager =
    sirius::test::operator_utils::initialize_memory_manager();
  memory_space* gpu        = manager->get_memory_space(Tier::GPU, 0);
  memory_space const* host = manager->get_memory_spaces_for_tier(Tier::HOST).front();
  duckdb::vector<sirius::logical_type> types =
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});
  sirius_physical_partition router{types, 6, partition_spec{{0}}};
  observed_concat concat{types, 6, true};
  cucascade::shared_data_repository router_input;
  cucascade::shared_data_repository concat_input;
  std::shared_ptr<controllable_pipeline> producer = std::make_shared<controllable_pipeline>(false);

  explicit routing_fixture(partition_layout layout)
  {
    auto router_port  = std::make_unique<sirius_physical_operator::port>();
    router_port->type = MemoryBarrierType::PARTIAL;
    router_port->repo = &router_input;
    router.add_port("default", std::move(router_port));
    auto concat_port          = std::make_unique<sirius_physical_operator::port>();
    concat_port->type         = MemoryBarrierType::PARTIAL;
    concat_port->repo         = &concat_input;
    concat_port->src_pipeline = producer;
    concat.add_port("default", std::move(concat_port));
    router.add_next_port_after_sink({&concat, "default"});
    router.set_fixed_layout(std::move(layout));
  }

  /// A router task is created for `batch`.
  [[nodiscard]] std::unique_ptr<operator_data> claim(std::shared_ptr<data_batch> batch)
  {
    router.push_data_batch("default", std::move(batch));
    auto input = router.get_next_task_input_data();
    REQUIRE(input);
    return input;
  }

  /// A router task is created for a new batch of `values`.
  [[nodiscard]] std::unique_ptr<operator_data> claim(std::vector<std::int32_t> const& values)
  {
    return claim(make_numeric_batch<std::int32_t>(*gpu, values, cudf::type_id::INT32));
  }
};

[[nodiscard]] std::size_t decoded_bytes(data_batch const& batch)
{
  return batch.to_read_only().get_data()->get_uncompressed_data_size_in_bytes();
}

/// What the record holds for a GPU batch without a STRING column.
[[nodiscard]] routing_fixture::routed_total fixed_width_total(data_batch const& batch)
{
  auto const reader = batch.to_read_only();
  return {.bytes = reader.get_data()->get_uncompressed_data_size_in_bytes(),
          .rows  = static_cast<std::size_t>(sirius::get_cudf_table_view(reader).num_rows())};
}

void add(routing_fixture::routed_total& total, routing_fixture::routed_total const& batch)
{
  total.bytes += batch.bytes;
  total.rows += batch.rows;
}

}  // namespace

TEST_CASE("the routing record holds the bytes and rows routed to each destination",
          "[physical_partition][routing_record]")
{
  routing_fixture fixture{{partition_mode::hash, partition_placement::unpinned(4)}};
  auto const empty = fixture.router.routing();
  CHECK(empty.destinations.empty());
  CHECK(empty.claimed_inputs == 0);
  CHECK(empty.routed_inputs == 0);
  CHECK(empty.input_routed());

  std::vector<routing_fixture::routed_total> expected(4);
  std::vector<std::shared_ptr<data_batch>> deposited;
  for (auto const& values :
       std::vector<std::vector<std::int32_t>>{{1, 2, 3, 4, 5, 6, 7, 8}, {2, 9, 10, 11, 12, 1}}) {
    auto const input   = fixture.claim(values);
    auto const output  = fixture.router.execute(*input, default_stream());
    auto const& routed = dynamic_cast<routed_operator_data const&>(*output);
    for (std::size_t i = 0; i < routed.destinations().size(); ++i) {
      add(expected[routed.destinations()[i]], fixed_width_total(*routed.get_data_batches()[i]));
      deposited.push_back(routed.get_data_batches()[i]);
    }
    fixture.router.sink(*output, default_stream());
  }
  REQUIRE(std::ranges::count_if(expected, [](auto const& total) { return total.bytes != 0; }) > 1);
  REQUIRE(std::transform_reduce(
            expected.begin(), expected.end(), std::size_t{0}, std::plus{}, [](auto const& total) {
              return total.rows;
            }) == 14);

  auto const record = fixture.router.routing();
  CHECK(record.destinations == expected);
  CHECK(record.claimed_inputs == 2);
  CHECK(record.routed_inputs == 2);
  CHECK(record.input_routed());

  SECTION("the consumer claiming the batches leaves the record as it is")
  {
    fixture.producer->finished = true;
    std::vector<std::unique_ptr<operator_data>> claimed;
    while (auto input = fixture.concat.get_next_task_input_data()) {
      claimed.push_back(std::move(input));
    }
    REQUIRE(fixture.concat_input.total_size() == 0);
    CHECK(fixture.router.routing().destinations == expected);
  }

  SECTION("a routed batch moving to host memory leaves the record as it is")
  {
    auto const stream = fixture.gpu->acquire_stream();
    move_batch<host_data_representation>(*deposited.front(), *fixture.host, stream);
    CHECK(fixture.router.routing().destinations == expected);
  }
}

TEST_CASE("a batch routed to several destinations is recorded under each of them",
          "[physical_partition][routing_record]")
{
  SECTION("a broadcast layout replicates the batch")
  {
    routing_fixture fixture{{partition_mode::broadcast, partition_placement::unpinned(3)}};
    auto const input  = fixture.claim({1, 2, 3});
    auto const output = fixture.router.execute(*input, default_stream());
    auto const total  = fixed_width_total(
      *dynamic_cast<routed_operator_data const&>(*output).get_data_batches().front());
    fixture.router.sink(*output, default_stream());
    CHECK(total.rows == 3);
    CHECK(fixture.router.routing().destinations == std::vector{total, total, total});
    CHECK(fixture.router.routing().routed_inputs == 1);
  }

  SECTION("a hash layout of one partition forwards the batch")
  {
    routing_fixture fixture{{partition_mode::hash, partition_placement::unpinned(1)}};
    auto const input  = fixture.claim({1, 2, 3});
    auto const output = fixture.router.execute(*input, default_stream());
    auto const total  = fixed_width_total(
      *dynamic_cast<routed_operator_data const&>(*output).get_data_batches().front());
    fixture.router.sink(*output, default_stream());
    CHECK(fixture.router.routing().destinations == std::vector{total});
  }
}

TEST_CASE("the routing record counts a STRING column as it is after a move to host memory and back",
          "[physical_partition][routing_record]")
{
  routing_fixture fixture{{partition_mode::hash, partition_placement::unpinned(1)}};
  auto const batch   = make_string_batch(*fixture.gpu, {"early", "probe", "", "activation"});
  auto const decoded = decoded_bytes(*batch);
  // Five 32-bit offsets, each four bytes wider once the batch has come back from host memory.
  auto const landed = decoded + 5 * 4;
  REQUIRE(sirius::landed_size_in_bytes(*batch->to_read_only().get_data()) == landed);

  auto const input = fixture.claim(batch);
  fixture.router.sink(routed_operator_data{{batch}, {0}}, default_stream());
  CHECK(fixture.router.routing().destinations ==
        std::vector{routing_fixture::routed_total{.bytes = landed, .rows = 4}});

  // The size the record anticipates is the size the batch really has after the move.
  auto const stream = fixture.gpu->acquire_stream();
  move_batch<host_data_representation>(*batch, *fixture.host, stream);
  CHECK(sirius::landed_size_in_bytes(*batch->to_read_only().get_data()) >= landed);
  move_batch<gpu_table_representation>(*batch, *fixture.gpu, stream);
  CHECK(decoded_bytes(*batch) == landed);
  CHECK(sirius::landed_size_in_bytes(*batch->to_read_only().get_data()) == landed);
}

TEST_CASE("a claimed input counts as routed only once its whole output is deposited",
          "[physical_partition][routing_record]")
{
  routing_fixture fixture{{partition_mode::hash, partition_placement::unpinned(2)}};
  // No input, no claim.
  CHECK_FALSE(fixture.router.get_next_task_input_data());
  CHECK(fixture.router.routing().claimed_inputs == 0);

  auto const first  = fixture.claim({1, 2, 3});
  auto const second = fixture.claim({4, 5, 6});
  auto record       = fixture.router.routing();
  CHECK(record.claimed_inputs == 2);
  CHECK(record.routed_inputs == 0);
  CHECK_FALSE(record.input_routed());
  CHECK(record.destinations.empty());

  fixture.router.sink(*fixture.router.execute(*first, default_stream()), default_stream());
  record = fixture.router.routing();
  CHECK(record.routed_inputs == 1);
  CHECK_FALSE(record.input_routed());

  SECTION("an output that cannot be deposited is not recorded")
  {
    auto const before    = record.destinations;
    auto const deposited = fixture.concat_input.total_size();
    auto const batch = make_numeric_batch<std::int32_t>(*fixture.gpu, {7}, cudf::type_id::INT32);
    CHECK_THROWS_AS(
      fixture.router.sink(routed_operator_data{{batch, batch}, {0, 2}}, default_stream()),
      std::out_of_range);
    record = fixture.router.routing();
    CHECK(record.destinations == before);
    CHECK(record.routed_inputs == 1);
    CHECK_FALSE(record.input_routed());
    CHECK(fixture.concat_input.total_size() == deposited);
  }

  SECTION("the last deposit completes the record")
  {
    fixture.router.sink(*fixture.router.execute(*second, default_stream()), default_stream());
    record = fixture.router.routing();
    CHECK(record.routed_inputs == 2);
    CHECK(record.input_routed());
  }
}

TEST_CASE("a batch's size is in the routing record before the batch is deposited, its input after",
          "[physical_partition][routing_record]")
{
  routing_fixture fixture{{partition_mode::hash, partition_placement::unpinned(1)}};
  auto const input  = fixture.claim({1, 2, 3});
  auto const output = fixture.router.execute(*input, default_stream());
  auto const total  = fixed_width_total(
    *dynamic_cast<routed_operator_data const&>(*output).get_data_batches().front());

  std::vector<sirius_physical_partition::routing_record> seen;
  fixture.concat.before_deposit = [&] { seen.push_back(fixture.router.routing()); };
  fixture.router.sink(*output, default_stream());

  REQUIRE(seen.size() == 1);
  CHECK(seen.front().destinations == std::vector{total});
  CHECK(seen.front().routed_inputs == 0);
  CHECK_FALSE(seen.front().input_routed());
  CHECK(fixture.router.routing().input_routed());
}

TEST_CASE(
  "a batch that cannot be sized is recorded as the largest size and its input stays unrouted",
  "[physical_partition][routing_record]")
{
  routing_fixture fixture{{partition_mode::hash, partition_placement::unpinned(2)}};
  auto const input = fixture.claim({1, 2});
  auto const sized = make_numeric_batch<std::int32_t>(*fixture.gpu, {1, 2}, cudf::type_id::INT32);
  // The repository refuses the batch that is not there; the record already counts it.
  CHECK_THROWS_AS(
    fixture.router.sink(routed_operator_data{{sized, nullptr}, {0, 1}}, default_stream()),
    std::invalid_argument);
  constexpr auto largest = std::numeric_limits<std::size_t>::max();
  auto const record      = fixture.router.routing();
  CHECK(record.destinations ==
        std::vector{fixed_width_total(*sized),
                    routing_fixture::routed_total{.bytes = largest, .rows = largest}});
  CHECK_FALSE(record.input_routed());
}

TEST_CASE("concurrent deposits keep the routing record exact and never behind the repository",
          "[physical_partition][routing_record][concurrent]")
{
  constexpr std::size_t partitions = 4;
  constexpr std::size_t threads    = 8;
  constexpr std::size_t rounds     = 40;
  routing_fixture fixture{{partition_mode::hash, partition_placement::unpinned(partitions)}};

  // Claims and `execute` are serialized, as the pipeline's task-creation lock serializes claims in
  // the engine; the deposits race each other and a reader.
  std::mutex creation;
  std::vector<std::vector<routing_fixture::routed_total>> expected(
    threads, std::vector<routing_fixture::routed_total>(partitions));
  std::atomic<std::size_t> claim_failures{0};
  std::atomic<std::size_t> done{0};
  std::atomic<std::size_t> behind{0};
  std::atomic<std::size_t> over_routed{0};
  std::atomic<std::size_t> shrank{0};
  std::atomic<std::size_t> reads{0};

  sirius::test::racing_threads race;
  for (std::size_t t = 0; t < threads; ++t) {
    race.add([&, t] {
      for (std::size_t r = 0; r < rounds; ++r) {
        std::unique_ptr<operator_data> output;
        {
          std::scoped_lock guard(creation);
          std::vector<std::int32_t> values(64 + 8 * t + r);
          std::iota(values.begin(), values.end(), static_cast<std::int32_t>(1000 * t + r));
          fixture.router.push_data_batch(
            "default",
            make_numeric_batch<std::int32_t>(*fixture.gpu, values, cudf::type_id::INT32));
          auto const input = fixture.router.get_next_task_input_data();
          if (!input) {
            claim_failures.fetch_add(1);
            continue;
          }
          output             = fixture.router.execute(*input, default_stream());
          auto const& routed = dynamic_cast<routed_operator_data const&>(*output);
          for (std::size_t i = 0; i < routed.destinations().size(); ++i) {
            add(expected[t][routed.destinations()[i]],
                fixed_width_total(*routed.get_data_batches()[i]));
          }
        }
        fixture.router.sink(*output, default_stream());
      }
      done.fetch_add(1, std::memory_order_release);
    });
  }
  race.add([&] {
    std::vector<routing_fixture::routed_total> last(partitions);
    while (done.load(std::memory_order_acquire) != threads) {
      // Repository first, record second: the record must already cover what the repository shows.
      std::vector<std::size_t> shown(partitions, 0);
      for (std::size_t p = 0; p < fixture.concat_input.num_partitions() && p < partitions; ++p) {
        for (auto const id : fixture.concat_input.get_batch_ids(p)) {
          if (auto const batch = fixture.concat_input.get_data_batch_by_id(id, p)) {
            shown[p] += decoded_bytes(*batch);
          }
        }
      }
      auto const record = fixture.router.routing();
      if (record.routed_inputs > record.claimed_inputs) { over_routed.fetch_add(1); }
      for (std::size_t p = 0; p < partitions; ++p) {
        auto const recorded =
          p < record.destinations.size() ? record.destinations[p] : routing_fixture::routed_total{};
        if (recorded.bytes < shown[p]) { behind.fetch_add(1); }
        if (recorded.bytes < last[p].bytes || recorded.rows < last[p].rows) { shrank.fetch_add(1); }
        last[p] = recorded;
      }
      reads.fetch_add(1);
    }
  });
  race.run();

  std::vector<routing_fixture::routed_total> total(partitions);
  for (auto const& per_thread : expected) {
    for (std::size_t p = 0; p < partitions; ++p) {
      add(total[p], per_thread[p]);
    }
  }
  auto const record = fixture.router.routing();
  CHECK(claim_failures.load() == 0);
  CHECK(record.destinations == total);
  CHECK(record.claimed_inputs == threads * rounds);
  CHECK(record.routed_inputs == threads * rounds);
  CHECK(behind.load() == 0);
  CHECK(over_routed.load() == 0);
  CHECK(shrank.load() == 0);
  CHECK(reads.load() > 0);
}
