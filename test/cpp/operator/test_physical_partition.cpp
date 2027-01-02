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
#include "data/sirius_converter_registry.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "late_mat/column_origin.hpp"
#include "late_mat/defer_directive.hpp"
#include "op/sirius_physical_grouped_aggregate_merge.hpp"
#include "op/sirius_physical_projection.hpp"
#include "operator/aggregate/aggregate_test_utils.hpp"
#include "operator/dynamic_filter_accumulation_test_utils.hpp"
#include "operator/partition_test_utils.hpp"
#include "operator_test_utils.hpp"
#include "operator_type_traits.hpp"
#include "partitioned_join_test_utils.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "planner/late_mat_plan_pass.hpp"
#include "sirius_context.hpp"
#include "utils/compressed_materialization_recorder.hpp"
#include "utils/data_utils.hpp"
#include "utils/sirius_test_env.hpp"
#include "utils/test_physical_operator.hpp"

#include <rmm/error.hpp>

#include <catch.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <op/dynamic_filter/dynamic_filter_stats.hpp>
#include <op/dynamic_filter/sirius_dynamic_filter.hpp>
#include <op/sirius_physical_hash_join.hpp>
#include <op/sirius_physical_partition.hpp>

#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <future>
#include <numeric>
#include <stdexcept>
#include <thread>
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

TEST_CASE("Partition cold reservation follows column widths and excludes resident input",
          "[physical_partition][partition_memory]")
{
  auto const bigint           = sirius::logical_type::make(sirius::type_id::BIGINT);
  auto const tinyint          = sirius::logical_type::make(sirius::type_id::TINYINT);
  constexpr std::size_t bytes = 16 * mib;
  sirius_physical_partition equal({bigint, bigint, bigint, bigint}, 0, partition_spec{{0}});
  equal.set_fixed_layout(fixed_hash_layout(8));
  auto const equal_estimate = equal.no_history_peak_memory_estimate({1, bytes});
  CHECK(equal_estimate >= bytes + bytes / 4);
  CHECK(equal_estimate < bytes + bytes / 2);

  sirius_physical_partition skewed({bigint, tinyint, tinyint, tinyint}, 0, partition_spec{{0}});
  skewed.set_fixed_layout(fixed_hash_layout(8));
  auto const skewed_estimate = skewed.no_history_peak_memory_estimate({1, bytes});
  CHECK(skewed_estimate >= bytes + bytes * 8 / 11);
  CHECK(skewed_estimate < 3 * bytes);
  CHECK(skewed_estimate > equal_estimate);

  // Physical carriers, not logical types, determine the column proportions.
  skewed.set_physical_types(std::vector<cudf::data_type>(4, cudf::data_type{cudf::type_id::INT64}));
  CHECK(skewed.no_history_peak_memory_estimate({1, bytes}) == equal_estimate);
  sirius_physical_partition normalized(
    {bigint, bigint, bigint, bigint},
    0,
    partition_spec{{0}, {cudf::data_type{cudf::type_id::INT64}}});
  normalized.set_fixed_layout(fixed_hash_layout(8));
  CHECK(normalized.no_history_peak_memory_estimate({1, bytes}) == equal_estimate);

  CHECK(equal.no_history_peak_memory_estimate({1, 0}) == 0);
  CHECK(equal.no_history_peak_memory_estimate({1, 32}) >= 64);
  CHECK(equal.no_history_peak_memory_estimate({1, std::numeric_limits<std::size_t>::max()}) ==
        std::numeric_limits<std::size_t>::max());
}

TEST_CASE("Partition cold reservation keeps fallback for unknown temporary representations",
          "[physical_partition][partition_memory]")
{
  auto const bigint           = sirius::logical_type::make(sirius::type_id::BIGINT);
  constexpr std::size_t bytes = 16 * mib;
  duckdb::vector<sirius::logical_type> types{bigint, bigint, bigint, bigint};
  partition_spec spec{{0}};
  bool resolved  = true;
  bool alternate = false;
  SECTION("unresolved layout") { resolved = false; }
  SECTION("one column") { types = {bigint}; }
  SECTION("strings") { types[1] = sirius::logical_type::make(sirius::type_id::VARCHAR); }
  SECTION("actual key cast") { spec.key_cast_types = {cudf::data_type{cudf::type_id::FLOAT64}}; }
  SECTION("stable partition") { spec.preserve_input_order = true; }
  SECTION("alternate carrier") { alternate = true; }
  sirius_physical_partition partitioner(types, 0, spec);
  if (resolved) { partitioner.set_fixed_layout(fixed_hash_layout(8)); }
  if (alternate) {
    std::vector<std::optional<cudf::data_type>> carriers(types.size());
    carriers[0] = cudf::data_type{cudf::type_id::DECIMAL128};
    partitioner.set_alternate_physical_types(std::move(carriers));
  }
  CHECK(partitioner.no_history_peak_memory_estimate({1, bytes}) == 2 * bytes);
}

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

/// Counts the batch lookups made, and records whether any batch left, before accumulation was
/// decided.
class observed_build_repository final : public cucascade::shared_data_repository {
 public:
  explicit observed_build_repository(dynamic_filter_stats const& counters) : stats{counters} {}

  cucascade::positioned_data_batch get_data_batch_by_id_unlocked(
    std::uint64_t id, std::size_t partition = 0) const override
  {
    if (undecided()) { ++lookups; }
    return data_repository::get_data_batch_by_id_unlocked(id, partition);
  }

  cucascade::positioned_data_batch pop_next_data_batch_unlocked(std::size_t partition = 0) override
  {
    if (undecided()) { popped_before_decision.store(true); }
    return data_repository::pop_next_data_batch_unlocked(partition);
  }

  // A group of batches leaves by ID.
  cucascade::positioned_data_batch pop_data_batch_by_id_unlocked(std::uint64_t id,
                                                                 std::size_t partition = 0) override
  {
    if (undecided()) { popped_before_decision.store(true); }
    return data_repository::pop_data_batch_by_id_unlocked(id, partition);
  }

  [[nodiscard]] bool undecided() const
  {
    auto const counters = stats.snapshot();
    return counters.accumulations_started == 0 && counters.accumulations_skipped_inventory == 0 &&
           counters.accumulations_declined_pipeline_barrier == 0 &&
           counters.accumulations_declined_port_directive == 0 &&
           counters.accumulations_declined_unreadable_arrival == 0 &&
           counters.accumulations_declined_compressed_arrival == 0;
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
  bool multi_partition        = true;      ///< `enable_dynamic_filter_multi_partition`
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
                                  {.enable_multi_partition  = options.multi_partition,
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

void install_partition_deferral(sirius_physical_partition& partition, std::string pin_name)
{
  sirius::op::test_physical_operator scan{
    SiriusPhysicalOperatorType::ORDER_BY, duckdb::vector<sirius::logical_type>{}, 0};
  auto const pin    = std::make_shared<sirius::late_mat::pin_entry_handle>(std::move(pin_name), 1);
  auto const origin = [&pin](std::uint32_t position) {
    return sirius::late_mat::column_origin{
      .handle = pin, .column_pos = position, .generation = pin->generation()};
  };
  std::vector<cudf::data_type> const schema{cudf::data_type{cudf::type_id::INT32},
                                            cudf::data_type{cudf::type_id::INT32}};
  auto pair =
    sirius::late_mat::make_defer_pair(schema, {0, 1}, schema, {0, 1}, {origin(0), origin(1)});
  REQUIRE(pair.valid());
  REQUIRE(sirius::planner::install_deferral(scan, partition, std::move(pair)));
}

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
          "[physical_partition][dynamic_filter][multi_partition]")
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
  // One of them takes both batches as the input of one task.
  REQUIRE((input_a == nullptr) != (input_b == nullptr));
  auto const& input = input_a ? input_a : input_b;
  REQUIRE(dynamic_cast<pipelineable_operator_data const&>(*input).get_data_batches().size() == 2);
  REQUIRE_FALSE(fixture.repository.popped_before_decision.load());
  REQUIRE(fixture.repository.lookups.load() == 0);
  auto counters = fixture.stats.snapshot();
  REQUIRE(counters.accumulations_started == 1);
  REQUIRE(counters.accumulation_expected_contributions == 2);

  // The probe side never accumulates.
  fixture.execute(*fixture.tree.probe_partition, *input);
  REQUIRE(fixture.stats.snapshot().accumulation_completed_contributions == 0);

  // Each batch of the task input contributes; the task publishes once.
  fixture.contribute(*input);
  fixture.tree.build_partition->finalize_operator();
  counters = fixture.stats.snapshot();
  REQUIRE(counters.accumulation_completed_contributions == 2);
  REQUIRE(counters.accumulation_publications_finished == 1);
  REQUIRE(counters.accumulations_skipped_error == 0);
  REQUIRE(fixture.channel->filter_count() == 1);
}

TEST_CASE("a push after certification fails, and is harmless once the ledger is abandoned",
          "[physical_partition][dynamic_filter][multi_partition]")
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
  SECTION("disabled by the multi-partition switch: the late batch is queued normally")
  {
    partition_accumulation_fixture fixture{{.multi_partition = false}};
    fixture.push({1, 3});
    auto input = fixture.tree.build_partition->get_next_task_input_data();
    REQUIRE(input);
    REQUIRE_FALSE(fixture.tree.join->dynamic_filter_plan().multi_partition_enabled());
    fixture.contribute(*input);
    auto const counters = fixture.stats.snapshot();
    REQUIRE(counters.accumulations_started == 0);
    REQUIRE(counters.publication_attempts == 0);
    REQUIRE(counters.accumulations_skipped_inventory == 0);
    REQUIRE(counters.accumulations_declined_pipeline_barrier == 0);
    REQUIRE(counters.accumulations_declined_port_directive == 0);
    REQUIRE(counters.accumulations_declined_unreadable_arrival == 0);
    REQUIRE(counters.accumulations_declined_compressed_arrival == 0);
    REQUIRE(counters.accumulations_skipped_admission == 0);
    REQUIRE(counters.keys_considered == 0);
    REQUIRE(counters.keys_skipped_bloom_unsupported == 0);
    REQUIRE(counters.keys_skipped_bloom_size_gate == 0);
    auto late = make_numeric_batch<std::int32_t>(*fixture.gpu, {5}, cudf::type_id::INT32);
    REQUIRE_NOTHROW(fixture.tree.build_partition->push_data_batch("default", late));
    REQUIRE(fixture.repository.total_size() == 1);
  }
}

TEST_CASE("build PARTITION declines inputs it cannot account for",
          "[physical_partition][dynamic_filter][multi_partition]")
{
  partition_accumulation_fixture fixture;
  auto const first  = fixture.push({1, 3});
  auto const second = fixture.push({7, 9});
  SECTION("a null-bearing task input")
  {
    REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
    fixture.contribute(pipelineable_operator_data({first, nullptr}));
    REQUIRE(fixture.stats.snapshot().accumulations_skipped_inventory == 1);
  }
  SECTION("a task input whose deferred columns are not yet materialized declines before claim")
  {
    // A late-materialization directive on the PARTITION's port declines before the first input
    // claim and without waiting for an unfinished source.
    fixture.producer->finished.store(false);
    install_partition_deferral(*fixture.tree.build_partition, "accumulation_pin");
    REQUIRE_FALSE(fixture.tree.build_partition->port_directive().empty());
    REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
    sirius::test::accumulation::require_single_decline_counter(
      fixture.stats.snapshot(), build_input_decline_reason::PORT_DIRECTIVE);
    fixture.contribute(pipelineable_operator_data({first}));
    REQUIRE(fixture.stats.snapshot().accumulation_completed_contributions == 0);
  }
  SECTION("a port directive installed after claim still declines at execution time")
  {
    REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
    REQUIRE(fixture.stats.snapshot().accumulations_started == 1);
    install_partition_deferral(*fixture.tree.build_partition, "late_pin");
    fixture.contribute(pipelineable_operator_data({first}));
    REQUIRE(fixture.stats.snapshot().accumulations_skipped_inventory == 1);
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
          "[physical_partition][dynamic_filter][multi_partition]")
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
          "[physical_partition][dynamic_filter][multi_partition]")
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
    using sirius::test::accumulation::task_reservation;
    task_reservation const task{*fixture.gpu, mib, stream, task_reservation::beyond::REFUSED};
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
          "[physical_partition][dynamic_filter][multi_partition]")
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
    using sirius::test::accumulation::task_reservation;
    task_reservation const task{*fixture.gpu, mib, stream, task_reservation::beyond::REFUSED};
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
          "[physical_partition][dynamic_filter][multi_partition]")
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
  // One pull takes both batches.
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

TEST_CASE("whole-build publication survives single-partition and broadcast build finalization",
          "[physical_partition][dynamic_filter][multi_partition]")
{
  auto const multi_partition = GENERATE(false, true);
  auto const broadcast       = GENERATE(false, true);
  CAPTURE(multi_partition, broadcast);
  partition_accumulation_fixture fixture{
    {.preset_partition_count = false, .multi_partition = multi_partition}};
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
    fixture.tree.join->set_build_arrives_whole(true);
  }
  std::size_t index = 0;
  for (auto const name : {"build", "default"}) {
    auto port  = std::make_unique<sirius_physical_operator::port>();
    port->type = MemoryBarrierType::FULL;
    port->repo = &join_input[index++];
    fixture.tree.join->add_port(name, std::move(port));
  }
  auto const batch = fixture.push({1, 3, 7, 9});
  REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
  if (broadcast) { REQUIRE(fixture.tree.join->is_build_probe_mode()); }
  fixture.tree.build_partition->finalize_operator();
  REQUIRE_FALSE(fixture.channel->snapshot().terminal());
  fixture.tree.join->push_data_batch_partitioned("build", batch, 0);
  REQUIRE(fixture.channel->snapshot().terminal());
  REQUIRE_FALSE(fixture.channel->snapshot().empty());
  REQUIRE(fixture.stats.snapshot().accumulations_started == 0);
  REQUIRE(fixture.stats.snapshot().publications_finished == 1);
}

TEST_CASE("a non-FULL build input never accumulates and never blocks",
          "[physical_partition][dynamic_filter][multi_partition]")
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
          "[physical_partition][dynamic_filter][multi_partition]")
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
  SECTION("one partition attempts nothing")
  {
    partition_accumulation_fixture fixture{{.preset_partition_count = false}};
    fixture.tree.build_partition->set_fixed_layout(
      sirius::test::operator_utils::fixed_hash_layout(1));
    fixture.push({1, 3});
    REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
    auto const counters = fixture.stats.snapshot();
    REQUIRE(counters.publication_attempts == 0);
    REQUIRE(counters.accumulations_skipped_inventory == 0);
    REQUIRE(counters.accumulations_declined_pipeline_barrier == 0);
    REQUIRE(counters.accumulations_declined_port_directive == 0);
    REQUIRE(counters.accumulations_declined_unreadable_arrival == 0);
    REQUIRE(counters.accumulations_declined_compressed_arrival == 0);
  }
}

TEST_CASE(
  "build PARTITION certification matches shared port matrix, arrival faults, and concurrency",
  "[physical_partition][dynamic_filter][multi_partition]")
{
  using sirius::test::accumulation::require_single_decline_counter;

  SECTION(
    "missing source pipeline, repository mismatch, and empty repository decline for inventory")
  {
    SECTION("missing source pipeline declines for input_shape")
    {
      partition_accumulation_fixture fixture;
      fixture.push({1, 3});
      fixture.tree.build_partition->get_port("default")->src_pipeline.reset();
      REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
      require_single_decline_counter(fixture.stats.snapshot(),
                                     build_input_decline_reason::INPUT_SHAPE);
      fixture.tree.join->cancel_dynamic_filter_publication();
    }
    SECTION("repository batch unseen by arrival ledger declines for incomplete_inventory")
    {
      partition_accumulation_fixture fixture;
      fixture.push({1, 3});
      auto extra = make_numeric_batch<std::int32_t>(*fixture.gpu, {7, 9}, cudf::type_id::INT32);
      default_stream().sync();
      fixture.repository.add_data_batch(extra);
      REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
      require_single_decline_counter(fixture.stats.snapshot(),
                                     build_input_decline_reason::INCOMPLETE_INVENTORY);
      fixture.tree.join->cancel_dynamic_filter_publication();
    }
    SECTION("finished empty repository declines for incomplete_inventory")
    {
      partition_accumulation_fixture fixture;
      REQUIRE_FALSE(fixture.tree.build_partition->get_next_task_input_data());
      require_single_decline_counter(fixture.stats.snapshot(),
                                     build_input_decline_reason::INCOMPLETE_INVENTORY);
      fixture.tree.join->cancel_dynamic_filter_publication();
    }
  }

  SECTION("repeated pending polls include intervening arrivals once source completes")
  {
    partition_accumulation_fixture fixture;
    fixture.producer->finished.store(false);
    fixture.push({1, 3});
    REQUIRE_FALSE(fixture.tree.build_partition->get_next_task_input_data());
    REQUIRE_FALSE(fixture.tree.build_partition->get_next_task_input_data());
    REQUIRE(fixture.repository.undecided());
    REQUIRE(fixture.repository.total_size() == 1);

    fixture.push({7, 9});
    fixture.producer->finished.store(true);
    auto input = fixture.tree.build_partition->get_next_task_input_data();
    REQUIRE(input);
    auto const snap = fixture.stats.snapshot();
    REQUIRE(snap.accumulations_started == 1);
    REQUIRE(snap.accumulation_expected_contributions == 2);
    fixture.tree.join->cancel_dynamic_filter_publication();
  }

  SECTION("conflicting reasons resolve in priority order")
  {
    SECTION("PIPELINE + missing source + directive -> pipeline_barrier")
    {
      partition_accumulation_fixture fixture{{.barrier = MemoryBarrierType::PIPELINE}};
      fixture.producer->finished.store(false);
      fixture.tree.build_partition->get_port("default")->src_pipeline.reset();
      install_partition_deferral(*fixture.tree.build_partition, "conflict_pin");
      fixture.push({1, 3});
      REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
      require_single_decline_counter(fixture.stats.snapshot(),
                                     build_input_decline_reason::PIPELINE_BARRIER);
      fixture.tree.join->cancel_dynamic_filter_publication();
    }

    SECTION("PARTIAL + directive -> input_shape")
    {
      partition_accumulation_fixture fixture{{.barrier = MemoryBarrierType::PARTIAL}};
      fixture.producer->finished.store(false);
      install_partition_deferral(*fixture.tree.build_partition, "partial_pin");
      fixture.push({1, 3});
      REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
      require_single_decline_counter(fixture.stats.snapshot(),
                                     build_input_decline_reason::INPUT_SHAPE);
      fixture.tree.join->cancel_dynamic_filter_publication();
    }
  }

  SECTION("contended, HOST, and compressed arrivals decline with dedicated counters")
  {
    SECTION("contended arrival declines with unreadable_arrival without blocking")
    {
      partition_accumulation_fixture fixture;
      auto const locked =
        make_numeric_batch<std::int32_t>(*fixture.gpu, {1, 3}, cudf::type_id::INT32);
      default_stream().sync();
      sirius::test::accumulation::require_nonblocking_arrival(
        *locked, [&] { fixture.tree.build_partition->push_data_batch("default", locked); });
      auto input = fixture.tree.build_partition->get_next_task_input_data();
      REQUIRE(input);
      require_single_decline_counter(fixture.stats.snapshot(),
                                     build_input_decline_reason::UNREADABLE_ARRIVAL);
      fixture.contribute(*input);
      fixture.tree.join->cancel_dynamic_filter_publication();
    }

    SECTION("ordinary HOST arrival declines with unreadable_arrival")
    {
      partition_accumulation_fixture fixture;
      auto const spilled =
        make_numeric_batch<std::int32_t>(*fixture.gpu, {1, 3}, cudf::type_id::INT32);
      default_stream().sync();
      auto const stream = fixture.gpu->acquire_stream();
      {
        auto writable = spilled->to_mutable();
        writable.convert_to<cucascade::host_data_representation>(
          sirius::converter_registry::get(), fixture.host, stream);
      }
      stream.sync();
      fixture.tree.build_partition->push_data_batch("default", spilled);
      REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
      require_single_decline_counter(fixture.stats.snapshot(),
                                     build_input_decline_reason::UNREADABLE_ARRIVAL);
      fixture.tree.join->cancel_dynamic_filter_publication();
    }

    SECTION("compressed HOST arrival declines with compressed_arrival")
    {
      partition_accumulation_fixture fixture;
      std::vector<std::int32_t> vals(4096);
      std::iota(vals.begin(), vals.end(), 1);
      auto const compressed =
        make_numeric_batch<std::int32_t>(*fixture.gpu, vals, cudf::type_id::INT32);
      default_stream().sync();
      auto const stream = fixture.gpu->acquire_stream();
      {
        auto writable = compressed->to_mutable();
        writable.convert_to<sirius::compressed_host_representation>(
          sirius::converter_registry::get(), fixture.host, stream);
      }
      stream.sync();
      fixture.tree.build_partition->push_data_batch("default", compressed);
      REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
      require_single_decline_counter(fixture.stats.snapshot(),
                                     build_input_decline_reason::COMPRESSED_ARRIVAL);
      fixture.tree.join->cancel_dynamic_filter_publication();
    }

    SECTION("downgrade AFTER recording still certifies")
    {
      partition_accumulation_fixture fixture;
      auto const batch  = fixture.push({1, 3, 5, 7});
      auto const stream = fixture.gpu->acquire_stream();
      {
        auto writable = batch->to_mutable();
        writable.convert_to<cucascade::host_data_representation>(
          sirius::converter_registry::get(), fixture.host, stream);
      }
      stream.sync();
      REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
      REQUIRE(fixture.stats.snapshot().accumulations_started == 1);
      REQUIRE(fixture.stats.snapshot().accumulations_declined_unreadable_arrival == 0);
      fixture.tree.join->cancel_dynamic_filter_publication();
    }
  }

  SECTION("concurrent get_next_task_input_data polls start accumulation at most once")
  {
    partition_accumulation_fixture fixture;
    fixture.push({1, 3});
    fixture.push({5, 7});
    fixture.push({9, 11});
    constexpr int num_threads = 6;
    std::barrier start_gate(num_threads);
    std::vector<std::thread> threads;
    for (int t = 0; t < num_threads; ++t) {
      threads.emplace_back([&] {
        start_gate.arrive_and_wait();
        (void)fixture.tree.build_partition->get_next_task_input_data();
      });
    }
    for (auto& t : threads) {
      t.join();
    }
    auto const snap = fixture.stats.snapshot();
    REQUIRE(snap.accumulations_started == 1);
    REQUIRE(snap.publication_attempts == 1);
    REQUIRE(snap.accumulations_skipped_inventory == 0);
    fixture.tree.join->cancel_dynamic_filter_publication();
  }

  SECTION("a declined accumulation still preserves whole-build fallback")
  {
    partition_accumulation_fixture fixture{{.barrier = MemoryBarrierType::PIPELINE}};
    fixture.producer->finished.store(false);
    auto const batch = fixture.push({1, 3, 7, 9});
    REQUIRE(fixture.tree.build_partition->get_next_task_input_data());
    require_single_decline_counter(fixture.stats.snapshot(),
                                   build_input_decline_reason::PIPELINE_BARRIER);
    REQUIRE_FALSE(fixture.channel->snapshot().terminal());

    // Whole-build delivery on the join can still publish because the decline left the session OPEN.
    std::array<cucascade::shared_data_repository, 2> join_input;
    std::size_t idx = 0;
    for (auto const name : {"build", "default"}) {
      auto port  = std::make_unique<sirius_physical_operator::port>();
      port->type = MemoryBarrierType::FULL;
      port->repo = &join_input[idx++];
      fixture.tree.join->add_port(name, std::move(port));
    }
    fixture.tree.join->set_build_arrives_whole(true);
    fixture.tree.join->push_data_batch_partitioned("build", batch, 0);
    REQUIRE(fixture.channel->snapshot().terminal());
    REQUIRE_FALSE(fixture.channel->snapshot().empty());
    REQUIRE(fixture.stats.snapshot().publications_finished == 1);
  }

  SECTION("a declined accumulation still preserves MARK build observations")
  {
    rmm::cuda_set_device_raii dev{rmm::cuda_device_id{0}};
    auto manager = initialize_memory_manager(1, {});
    auto* gpu    = manager->get_memory_space(Tier::GPU, 0);
    auto* host   = manager->get_memory_spaces_for_tier(Tier::HOST).front();
    dynamic_filter_stats stats;
    auto channel   = std::make_shared<sirius_dynamic_filter_set>();
    auto producer  = std::make_shared<controllable_pipeline>(false);
    auto const i32 = cudf::data_type{cudf::type_id::INT32};
    auto tree      = make_partitioned_join(
      {.join_type   = duckdb::JoinType::MARK,
            .filter_plan = {{{.build_key_ordinal = 0, .storage_type = i32}},
                            {{channel, dynamic_filter_route_class::scan, false, {{0, 0, i32}}}},
                            {{*gpu, *host}},
                            {.enable_multi_partition = true, .max_bloom_bytes_per_gpu = 64 * mib}},
            .stats       = &stats});
    tree.join->operator_id            = 1;
    tree.build_partition->operator_id = 2;
    tree.probe_partition->operator_id = 3;
    auto finished                     = std::make_shared<controllable_pipeline>(true);
    cucascade::shared_data_repository join_build_repo;
    cucascade::shared_data_repository join_probe_repo;
    auto build_port          = std::make_unique<sirius_physical_operator::port>();
    build_port->type         = MemoryBarrierType::PARTIAL;
    build_port->repo         = &join_build_repo;
    build_port->src_pipeline = finished;
    tree.join->add_port("build", std::move(build_port));
    auto probe_port          = std::make_unique<sirius_physical_operator::port>();
    probe_port->type         = MemoryBarrierType::PARTIAL;
    probe_port->repo         = &join_probe_repo;
    probe_port->src_pipeline = finished;
    tree.join->add_port("default", std::move(probe_port));

    constexpr std::uint64_t build_bytes = 8 * sirius::config::DEFAULT_MAX_BUILD_HASH_TABLE_BYTES;
    auto const strategy                 = tree.join->get_partition_strategy(
      {build_bytes, true, true, build_bytes, 1000, 1000, build_bytes});
    REQUIRE(strategy.num_partitions >= 2);
    tree.join->set_placement(std::make_shared<const partition_placement>(strategy.placement));
    tree.build_partition->set_fixed_layout(
      sirius::test::operator_utils::fixed_hash_layout(strategy.num_partitions));
    tree.join->note_build_observer_attached();

    cucascade::shared_data_repository part_repo;
    auto part_port          = std::make_unique<sirius_physical_operator::port>();
    part_port->type         = MemoryBarrierType::PIPELINE;
    part_port->repo         = &part_repo;
    part_port->src_pipeline = producer;
    tree.build_partition->add_port("default", std::move(part_port));

    // Push a build batch containing a NULL key; PIPELINE barrier declines certification.
    auto build_batch = make_numeric_batch_with_nulls<std::int32_t>(
      *gpu, {2, 5}, {true, false}, cudf::type_id::INT32);
    default_stream().sync();
    tree.build_partition->push_data_batch("default", build_batch);
    auto part_input = tree.build_partition->get_next_task_input_data();
    REQUIRE(part_input);
    require_single_decline_counter(stats.snapshot(), build_input_decline_reason::PIPELINE_BARRIER);

    // Executing PARTITION after decline must still observe the build batch for MARK semantics.
    auto const stream = gpu->acquire_stream();
    (void)tree.build_partition->execute(*part_input, stream);
    stream.sync();

    // Execute MARK join on an empty build partition against probe key {4}: because the observer
    // recorded that the join-wide build is nonempty and contains a NULL key, the mark must be NULL
    // (not FALSE).
    auto probe_batch = make_numeric_batch<std::int32_t>(*gpu, {4}, cudf::type_id::INT32);
    default_stream().sync();
    join_probe_repo.add_data_batch(probe_batch, 0);
    auto join_input = tree.join->get_next_task_input_data();
    REQUIRE(join_input);
    auto out = tree.join->execute(*join_input, stream);
    stream.sync();
    auto const* out_data = dynamic_cast<pipelineable_operator_data const*>(out.get());
    REQUIRE(out_data != nullptr);
    REQUIRE(out_data->get_data_batches().size() == 1);
    auto const ro = out_data->get_data_batches().front()->to_read_only();
    auto const tv = sirius::get_cudf_table_view(ro);
    REQUIRE(tv.num_rows() == 1);
    // Mark column is the last column; row 0 must be NULL (null_count == 1).
    REQUIRE(tv.column(tv.num_columns() - 1).null_count() == 1);
    tree.join->cancel_dynamic_filter_publication();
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

namespace {

/// A repository that counts the batch IDs get_batch_ids() hands out.
struct id_counting_repository : cucascade::shared_data_repository {
  mutable std::size_t ids_copied = 0;

 protected:
  std::vector<uint64_t> get_batch_ids_unlocked(size_t partition_idx) const override
  {
    auto ids = cucascade::shared_data_repository::get_batch_ids_unlocked(partition_idx);
    ids_copied += ids.size();
    return ids;
  }
};

/// A hash PARTITION over one INTEGER key with @p partitions destinations, its input port on
/// @p input and its output on @p consumer.
struct grouped_partition_fixture {
  duckdb::vector<sirius::logical_type> types =
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});
  sirius_physical_partition router;
  sirius::op::test_physical_operator consumer{SiriusPhysicalOperatorType::WINDOW, types, 6};
  id_counting_repository input;
  cucascade::shared_data_repository consumer_repo;

  explicit grouped_partition_fixture(partition_spec spec,
                                     std::size_t partitions          = 4,
                                     duckdb::SiriusContext* observer = nullptr)
    : router(types, 6, std::move(spec), MemoryBarrierType::FULL, observer)
  {
    auto in  = std::make_unique<sirius_physical_operator::port>();
    in->type = MemoryBarrierType::PARTIAL;
    in->repo = &input;
    router.add_port("default", std::move(in));
    auto out  = std::make_unique<sirius_physical_operator::port>();
    out->type = MemoryBarrierType::FULL;
    out->repo = &consumer_repo;
    consumer.add_port("default", std::move(out));
    router.add_next_port_after_sink({&consumer, "default"});
    router.set_fixed_layout({partition_mode::hash, partition_placement::unpinned(partitions)});
  }
};

}  // namespace

TEST_CASE("a hash PARTITION takes its waiting input batches in one task",
          "[physical_partition][partition_input_group]")
{
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space  = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space);
  grouped_partition_fixture f(partition_spec{{0}});
  // Five small batches, as five pieces of one batch that an exchange cut by worker.
  std::vector<int32_t> sent;
  for (auto const& values :
       std::vector<std::vector<int32_t>>{{1, 2, 1}, {2, 3, 1}, {7}, {4, 4, 5, 6}, {3, 9}}) {
    f.input.add_data_batch(make_numeric_batch<int32_t>(*space, values, cudf::type_id::INT32));
    sent.insert(sent.end(), values.begin(), values.end());
  }

  auto input = f.router.get_next_task_input_data();
  REQUIRE(input);
  auto& claimed = dynamic_cast<pipelineable_operator_data&>(*input);
  CHECK(claimed.get_data_batches().size() == 5);
  CHECK(f.input.total_size() == 0);
  CHECK_FALSE(f.router.get_next_task_input_data());

  auto output = f.router.execute(*input, default_stream());
  f.router.sink(*output, default_stream());
  // One batch per partition, not one per input batch and partition.
  REQUIRE(f.consumer_repo.num_partitions() == 4);
  CHECK(f.consumer_repo.total_size() == 4);
  std::vector<int32_t> received;
  std::unordered_map<int32_t, std::size_t> destinations;
  for (std::size_t partition = 0; partition < 4; ++partition) {
    while (auto batch = f.consumer_repo.pop_next_data_batch(partition)) {
      for (auto key : copy_column_to_host<int32_t>(sirius::get_cudf_table_view(*batch).column(0))) {
        // A key keeps to one partition.
        CHECK(destinations.emplace(key, partition).first->second == partition);
        received.push_back(key);
      }
    }
  }
  std::sort(sent.begin(), sent.end());
  std::sort(received.begin(), received.end());
  CHECK(received == sent);
}

TEST_CASE("a hash PARTITION's input group stops at concat_batch_bytes",
          "[physical_partition][partition_input_group]")
{
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space  = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space);
  auto const batch_of_100 = [&] {
    return make_numeric_batch<int32_t>(*space, std::vector<int32_t>(100, 1), cudf::type_id::INT32);
  };
  uint64_t batch_bytes;
  {
    auto const probe = batch_of_100();
    batch_bytes      = probe->to_read_only().get_data()->get_uncompressed_data_size_in_bytes();
  }
  REQUIRE(batch_bytes > 0);
  // Two batches fit the budget, the third does not; a budget of 0 groups nothing.
  auto const budget = GENERATE_COPY(2 * batch_bytes, uint64_t{0});
  auto const expected =
    budget == 0 ? std::vector<std::size_t>{1, 1, 1} : std::vector<std::size_t>{2, 1};

  grouped_partition_fixture f(partition_spec{{0}});
  auto params                = std::make_shared<sirius::operator_params>();
  params->concat_batch_bytes = budget;
  f.router.set_pipeline(std::make_shared<sirius::pipeline::sirius_pipeline>(
    sirius::pipeline::pipeline_build_context{nullptr, 1, std::move(params)}));
  for (int i = 0; i < 3; ++i) {
    f.input.add_data_batch(batch_of_100());
  }
  std::vector<std::size_t> claimed;
  while (auto input = f.router.get_next_task_input_data()) {
    claimed.push_back(dynamic_cast<pipelineable_operator_data&>(*input).get_data_batches().size());
  }
  CHECK(claimed == expected);
}

TEST_CASE("a hash PARTITION's input group leaves its GPU room for the task's working set",
          "[physical_partition][partition_input_group]")
{
  // A GPU of 220 MiB and batches of 40 MB. A task holds its inputs, a reordered copy of each and
  // its outputs at once: this GPU has room for that with one batch per task (200 MB with the other
  // batch waiting), not with both batches in one task (240 MB).
  auto manager = sirius::test::operator_utils::initialize_memory_manager(
    1, {.gpu_bytes = std::size_t{220} << 20, .gpu_reservation_fraction = 0.9});
  auto* space = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space);
  auto const fixture_with_budget = [](grouped_partition_fixture& f) {
    // The byte budget alone would take every batch below in one task.
    auto params                = std::make_shared<sirius::operator_params>();
    params->concat_batch_bytes = uint64_t{1} << 30;
    f.router.set_pipeline(std::make_shared<sirius::pipeline::sirius_pipeline>(
      sirius::pipeline::pipeline_build_context{nullptr, 1, std::move(params)}));
  };
  auto const batch_of = [&](int rows) {
    std::vector<int32_t> values(rows);
    std::iota(values.begin(), values.end(), 0);
    return make_numeric_batch<int32_t>(*space, values, cudf::type_id::INT32);
  };

  {
    grouped_partition_fixture f(partition_spec{{0}});
    fixture_with_budget(f);
    constexpr int rows = 10'000'000;
    f.input.add_data_batch(batch_of(rows));
    f.input.add_data_batch(batch_of(rows));
    std::size_t tasks    = 0;
    std::size_t received = 0;
    while (auto input = f.router.get_next_task_input_data()) {
      CHECK(dynamic_cast<pipelineable_operator_data&>(*input).get_data_batches().size() == 1);
      std::unique_ptr<operator_data> output;
      REQUIRE_NOTHROW(output = f.router.execute(*input, default_stream()));
      f.router.sink(*output, default_stream());
      output.reset();
      // The consumer takes the task's output before the next task runs.
      for (std::size_t partition = 0; partition < f.consumer_repo.num_partitions(); ++partition) {
        while (auto batch = f.consumer_repo.pop_next_data_batch(partition)) {
          received += static_cast<std::size_t>(sirius::get_cudf_table_view(*batch).num_rows());
        }
      }
      ++tasks;
    }
    CHECK(tasks == 2);
    CHECK(received == 2 * std::size_t{rows});
  }

  // Batches that are a small part of the GPU are still taken together, up to an eighth of what it
  // may use (25.9 MB here): two of 10 MB, not three.
  grouped_partition_fixture f(partition_spec{{0}});
  fixture_with_budget(f);
  for (int i = 0; i < 3; ++i) {
    f.input.add_data_batch(batch_of(2'500'000));
  }
  std::vector<std::size_t> claimed;
  while (auto input = f.router.get_next_task_input_data()) {
    claimed.push_back(dynamic_cast<pipelineable_operator_data&>(*input).get_data_batches().size());
  }
  CHECK(claimed == std::vector<std::size_t>{2, 1});
}

TEST_CASE("a hash PARTITION's next input group starts at the first batch still waiting",
          "[physical_partition][partition_input_group]")
{
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space  = manager->get_memory_space(Tier::GPU, 0);
  auto* host   = manager->get_memory_space(Tier::HOST, 0);
  REQUIRE(space);
  REQUIRE(host);
  auto const batch_of_100 = [&] {
    return make_numeric_batch<int32_t>(*space, std::vector<int32_t>(100, 1), cudf::type_id::INT32);
  };
  uint64_t batch_bytes;
  {
    auto const probe = batch_of_100();
    batch_bytes      = probe->to_read_only().get_data()->get_uncompressed_data_size_in_bytes();
  }
  // Two batches fit the budget, the third does not.
  grouped_partition_fixture f(partition_spec{{0}});
  auto params                = std::make_shared<sirius::operator_params>();
  params->concat_batch_bytes = 2 * batch_bytes;
  f.router.set_pipeline(std::make_shared<sirius::pipeline::sirius_pipeline>(
    sirius::pipeline::pipeline_build_context{nullptr, 1, std::move(params)}));
  auto const claim = [&] {
    std::vector<Tier> tiers;
    if (auto input = f.router.get_next_task_input_data()) {
      for (auto const& batch :
           dynamic_cast<pipelineable_operator_data&>(*input).get_data_batches()) {
        tiers.push_back(batch->to_read_only().get_current_tier());
      }
    }
    return tiers;
  };
  using tiers = std::vector<Tier>;

  SECTION("batches that arrive between two tasks join the later one")
  {
    for (int i = 0; i < 3; ++i) {
      f.input.add_data_batch(batch_of_100());
    }
    CHECK(claim() == tiers{Tier::GPU, Tier::GPU});
    for (int i = 0; i < 2; ++i) {
      f.input.add_data_batch(batch_of_100());
    }
    CHECK(claim() == tiers{Tier::GPU, Tier::GPU});
    CHECK(claim() == tiers{Tier::GPU});
    CHECK(claim().empty());
    f.input.add_data_batch(batch_of_100());
    CHECK(claim() == tiers{Tier::GPU});
  }
  SECTION("a batch of another memory space, passed over by one group, starts the next")
  {
    f.input.add_data_batch(batch_of_100());
    auto spilled      = batch_of_100();
    auto const stream = space->acquire_stream();
    default_stream().sync();
    {
      auto writable = spilled->to_mutable();
      writable.convert_to<cucascade::host_data_representation>(
        sirius::converter_registry::get(), host, stream);
    }
    f.input.add_data_batch(spilled);
    for (int i = 0; i < 3; ++i) {
      f.input.add_data_batch(batch_of_100());
    }
    CHECK(claim() == tiers{Tier::GPU, Tier::GPU});
    CHECK(claim() == tiers{Tier::HOST});
    CHECK(claim() == tiers{Tier::GPU, Tier::GPU});
    CHECK(claim().empty());
  }
}

TEST_CASE("a hash PARTITION walks a queue of alternating memory spaces without copying it again",
          "[physical_partition][partition_input_group]")
{
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space  = manager->get_memory_space(Tier::GPU, 0);
  auto* host   = manager->get_memory_space(Tier::HOST, 0);
  REQUIRE(space);
  REQUIRE(host);
  // No second batch fits the budget, so a task takes the first batch still waiting, passes over
  // the next one (of the other memory space) and stops at the one after.
  grouped_partition_fixture f(partition_spec{{0}});
  auto params                = std::make_shared<sirius::operator_params>();
  params->concat_batch_bytes = 1;
  f.router.set_pipeline(std::make_shared<sirius::pipeline::sirius_pipeline>(
    sirius::pipeline::pipeline_build_context{nullptr, 1, std::move(params)}));
  constexpr std::size_t batches = 200;
  auto const stream             = space->acquire_stream();
  std::vector<Tier> queued;
  for (std::size_t i = 0; i < batches; ++i) {
    auto batch =
      make_numeric_batch<int32_t>(*space, std::vector<int32_t>(100, 1), cudf::type_id::INT32);
    if (i % 2 == 1) {
      default_stream().sync();
      auto writable = batch->to_mutable();
      writable.convert_to<cucascade::host_data_representation>(
        sirius::converter_registry::get(), host, stream);
    }
    queued.push_back(i % 2 == 1 ? Tier::HOST : Tier::GPU);
    f.input.add_data_batch(std::move(batch));
  }

  std::vector<Tier> claimed;
  while (auto input = f.router.get_next_task_input_data()) {
    auto const& group = dynamic_cast<pipelineable_operator_data&>(*input).get_data_batches();
    REQUIRE(group.size() == 1);
    claimed.push_back(group.front()->to_read_only().get_current_tier());
  }
  CHECK(claimed == queued);
  // The walk goes back to the batch it passed over. Copying the IDs again for every task would
  // hand out batches * (batches + 1) / 2 of them.
  CHECK(f.input.ids_copied <= 2 * batches);
}

TEST_CASE("a PARTITION that keeps a single key's order takes one batch per task",
          "[physical_partition][partition_input_group]")
{
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space  = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space);
  partition_spec spec{{0}};
  spec.preserve_input_order = true;
  grouped_partition_fixture f(std::move(spec));
  for (auto const& values : std::vector<std::vector<int32_t>>{{1, 2}, {3, 4}, {5}}) {
    f.input.add_data_batch(make_numeric_batch<int32_t>(*space, values, cudf::type_id::INT32));
  }
  std::size_t tasks = 0;
  while (auto input = f.router.get_next_task_input_data()) {
    CHECK(dynamic_cast<pipelineable_operator_data&>(*input).get_data_batches().size() == 1);
    auto output = f.router.execute(*input, default_stream());
    f.router.sink(*output, default_stream());
    ++tasks;
  }
  CHECK(tasks == 3);
  CHECK(f.consumer_repo.total_size() == 12);
}

TEST_CASE("a hash PARTITION counts the narrow columns of every batch of its input group",
          "[physical_partition][partition_input_group]")
{
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  auto con = sirius::test::g_integration_env->make_connection();
  auto ctx = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(ctx);
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space  = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space);
  // The INTEGER key may arrive as INT16: a narrow carrier.
  auto const native = [&] {
    return make_numeric_batch<int32_t>(*space, {1, 2, 3}, cudf::type_id::INT32);
  };
  auto const narrow = [&] {
    return make_numeric_batch<int16_t>(*space, {4, 5}, cudf::type_id::INT16);
  };
  struct group_case {
    std::vector<bool> narrow_batches;
    uint64_t expected;
  };
  auto const group = GENERATE(group_case{{true}, 1},
                              group_case{{false, true}, 1},
                              group_case{{true, false, true}, 2},
                              group_case{{false, false}, 0});

  grouped_partition_fixture f(partition_spec{{0}}, 4, ctx.get());
  f.router.set_physical_types({cudf::data_type{cudf::type_id::INT16}});
  for (bool const is_narrow : group.narrow_batches) {
    f.input.add_data_batch(is_narrow ? narrow() : native());
  }
  sirius::test::compressed_materialization_recorder recorder(ctx->get_event_publisher());
  auto input = f.router.get_next_task_input_data();
  REQUIRE(input);
  REQUIRE(dynamic_cast<pipelineable_operator_data&>(*input).get_data_batches().size() ==
          group.narrow_batches.size());
  auto output = f.router.execute(*input, default_stream());
  CHECK(recorder.snapshot().partition_narrow_columns == group.expected);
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
