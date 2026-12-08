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
#include "compression/spill_compression.hpp"
#include "creator/task_creator.hpp"
#include "data/convertible_gpu_pipeline_task.hpp"
#include "data/sirius_converter_registry.hpp"
#include "helper/type_conversions.hpp"
#include "op/dynamic_filter/sirius_dynamic_filter.hpp"
#include "operator/partition_test_utils.hpp"
#include "operator_test_utils.hpp"
#include "operator_type_traits.hpp"
#include "pipeline/completion_handler.hpp"
#include "pipeline/gpu_pipeline_task.hpp"
#include "pipeline/repository_wiring.hpp"
#include "pipeline/task_scheduler.hpp"
#include "utils/convertible_task_test_utils.hpp"
#include "utils/cudf_column_builders.hpp"
#include "utils/isolated_checkpoint_test.hpp"
#include "utils/sirius_test_env.hpp"
#include "utils/telemetry_utils.hpp"
#include "utils/test_physical_operator.hpp"

#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/utilities.hpp>

#include <rmm/aligned.hpp>
#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>
#include <cucascade/cudf/host_table_packed.hpp>
#include <cucascade/data/data_repository.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/operator/logical_comparison_join.hpp>
#include <op/sirius_physical_concat.hpp>
#include <op/sirius_physical_hash_join.hpp>
#include <op/sirius_physical_partition.hpp>
#include <pipeline/sirius_pipeline.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <string>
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

/// Partition `partition_idx` of an unpinned exchange, as an operator built without an engine sees
/// it (no GPU list, so no placement pins a device).
partitioned_operator_data unpinned_partition(
  std::vector<std::shared_ptr<cucascade::data_batch>> batches, std::size_t partition_idx)
{
  return partitioned_operator_data(
    std::move(batches), partition_idx, partition_placement::unpinned(partition_idx + 1));
}

//===----------------------------------------------------------------------===//
// Hash join fixture for partition negotiation tests
//===----------------------------------------------------------------------===//

/**
 * @brief Holds the LogicalComparisonJoin and hash join objects needed for
 * partition negotiation. The logical_join must outlive the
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

auto& get_shared_memory_manager()
{
  static auto manager = sirius::test::operator_utils::initialize_memory_manager();
  return *manager;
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
  uint64_t hash_partition_bytes = sirius::config::DEFAULT_HASH_PARTITION_BYTES,
  bool mixed_filter             = false)
{
  hash_join_test_fixture fixture;

  // Create a LogicalComparisonJoin with the desired join type
  fixture.logical_join        = duckdb::make_uniq<duckdb::LogicalComparisonJoin>(join_type);
  fixture.logical_join->types = output_types;

  // Create minimal child operators (need at least one type each for the hash join constructor)
  auto left_child = duckdb::make_uniq<sirius::op::test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    0);
  auto right_child = duckdb::make_uniq<sirius::op::test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    0);

  // Create a single equality join condition (column 0 = column 0)
  duckdb::vector<duckdb::JoinCondition> conditions;
  duckdb::JoinCondition cond(
    duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
    duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
    duckdb::ExpressionType::COMPARE_EQUAL);
  conditions.push_back(std::move(cond));

  dynamic_filter_publish_plan filter_plan;
  if (mixed_filter) {
    // A mixed INNER join cannot use BUILD_PROBE; its small single-partition build is
    // nevertheless eligible for whole-build dynamic-filter publication.
    conditions.emplace_back(
      duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
      duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
      duckdb::ExpressionType::COMPARE_LESSTHAN);
    auto& manager    = get_shared_memory_manager();
    auto const hosts = manager.get_memory_spaces_for_tier(Tier::HOST);
    REQUIRE_FALSE(hosts.empty());
    auto* gpu = manager.get_memory_space(Tier::GPU, 0);
    filter_plan =
      dynamic_filter_publish_plan({},
                                  {{.filter_set = std::make_shared<sirius_dynamic_filter_set>()}},
                                  {{*gpu, *hosts.front()}});
  }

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
    sirius::config::DEFAULT_MAX_BUILD_HASH_TABLE_BYTES,
    std::move(filter_plan),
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
  return get_shared_memory_manager().get_memory_space(Tier::GPU, 0);
}

//===----------------------------------------------------------------------===//
// Source-pipeline fixture for get_next_task_hint / get_next_task_input_data
//===----------------------------------------------------------------------===//

/**
 * @brief A sirius_pipeline whose finished state the test controls, standing in for the source
 * pipeline feeding the concat operator's input port.
 */
class mock_gpu_pipeline : public sirius::pipeline::sirius_pipeline {
 public:
  explicit mock_gpu_pipeline(const sirius::pipeline::pipeline_build_context& ctx)
    : sirius_pipeline(ctx)
  {
  }

  void set_finished(bool finished) { _finished = finished; }

  bool is_pipeline_finished() const override { return _finished; }

 private:
  bool _finished = false;
};

/**
 * @brief Bundles a controllable source pipeline with the upstream producer operator that
 * get_next_task_hint reports in WAITING_FOR_INPUT_DATA hints. The producer must outlive the
 * pipeline, which stores it by reference.
 */
struct source_pipeline_fixture {
  duckdb::unique_ptr<sirius_physical_operator> upstream_producer;
  std::shared_ptr<mock_gpu_pipeline> pipeline;
};

source_pipeline_fixture create_unfinished_source_pipeline()
{
  source_pipeline_fixture fixture;
  const sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  fixture.pipeline          = std::make_shared<mock_gpu_pipeline>(build_ctx);
  fixture.upstream_producer = duckdb::make_uniq<sirius::op::test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000);
  sirius::pipeline::sirius_pipeline_build_state build_state;
  build_state.add_pipeline_operator(*fixture.pipeline, *fixture.upstream_producer);
  return fixture;
}

/**
 * @brief Attach a single input port backed by @p repo to @p concat_op, optionally wired to a
 * source pipeline.
 */
void attach_concat_port(sirius_physical_concat& concat_op,
                        cucascade::shared_data_repository& repo,
                        std::shared_ptr<mock_gpu_pipeline> src_pipeline = nullptr)
{
  auto port           = std::make_unique<sirius_physical_operator::port>();
  port->type          = MemoryBarrierType::FULL;
  port->repo          = &repo;
  port->src_pipeline  = std::move(src_pipeline);
  port->dest_pipeline = nullptr;
  concat_op.add_port("input", std::move(port));
}

std::unique_ptr<operator_data> claim_concat_input(sirius_physical_concat& concat,
                                                  cucascade::shared_data_repository& repo,
                                                  std::vector<std::shared_ptr<data_batch>> batches,
                                                  std::size_t partition)
{
  attach_concat_port(concat, repo);
  for (auto const& batch : batches) {
    repo.add_data_batch(batch, partition);
  }
  batches.clear();
  auto input = concat.get_next_task_input_data();
  REQUIRE(input != nullptr);
  return input;
}

/**
 * @brief Create an int32 batch of @p num_rows rows (4 bytes per row).
 */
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

std::shared_ptr<data_batch> make_int32_batch(memory_space& space, std::size_t num_rows)
{
  std::vector<int32_t> values(num_rows);
  std::iota(values.begin(), values.end(), 0);
  return make_numeric_batch<int32_t>(space, values, cudf::type_id::INT32);
}

constexpr std::size_t concat_first_rows   = 65;
constexpr std::size_t concat_second_rows  = 68;
constexpr std::size_t concat_column_count = 4;

template <typename T>
std::vector<T> concat_test_values(std::size_t first, std::size_t count, std::size_t column)
{
  std::vector<T> values(count);
  auto const initial = -120 + static_cast<int>(first + column * 7);
  std::iota(values.begin(), values.end(), initial);
  return values;
}

std::shared_ptr<data_batch> make_wide_concat_batch(
  memory_space& space,
  std::size_t first,
  std::size_t count,
  bool skewed,
  std::optional<rmm::device_async_resource_ref> foreign = std::nullopt)
{
  std::vector<std::shared_ptr<data_batch>> columns;
  for (std::size_t i = 0; i < concat_column_count; ++i) {
    if (skewed && i >= 2) {
      columns.push_back(make_numeric_batch<std::int64_t>(
        space, concat_test_values<std::int64_t>(first, count, i), cudf::type_id::INT64));
    } else if (skewed && i == 1) {
      columns.push_back(make_numeric_batch<std::int32_t>(
        space, concat_test_values<std::int32_t>(first, count, i), cudf::type_id::INT32));
    } else {
      columns.push_back(make_numeric_batch<std::int8_t>(
        space, concat_test_values<std::int8_t>(first, count, i), cudf::type_id::INT8));
    }
  }

  std::vector<cudf::column_view> views;
  views.reserve(columns.size());
  for (auto const& batch : columns) {
    views.push_back(sirius::get_cudf_table_view(*batch).column(0));
  }
  auto const stream = default_stream();
  cudf::table_view const view(views);
  if (foreign) {
    return sirius::make_data_batch(
      std::make_unique<cudf::table>(view, stream, *foreign), space, stream, {});
  }
  return sirius::copy_partition_data_batch(view, space, stream, {});
}

void check_concat_values(cudf::table_view const& view, bool skewed)
{
  constexpr auto rows = concat_first_rows + concat_second_rows;
  REQUIRE(view.num_columns() == concat_column_count);
  REQUIRE(view.num_rows() == rows);
  for (std::size_t c = 0; c < concat_column_count; ++c) {
    auto const column = view.column(c);
    if (skewed && c >= 2) {
      CHECK(column.type().id() == cudf::type_id::INT64);
      CHECK(copy_column_to_host<std::int64_t>(column) ==
            concat_test_values<std::int64_t>(0, rows, c));
    } else if (skewed && c == 1) {
      CHECK(column.type().id() == cudf::type_id::INT32);
      CHECK(copy_column_to_host<std::int32_t>(column) ==
            concat_test_values<std::int32_t>(0, rows, c));
    } else {
      CHECK(column.type().id() == cudf::type_id::INT8);
      CHECK(copy_column_to_host<std::int8_t>(column) ==
            concat_test_values<std::int8_t>(0, rows, c));
    }
  }
}

// Metadata-only host input for planning tests. It must never be uploaded or executed.
std::shared_ptr<data_batch> make_host_metadata_batch(cudf::size_type rows)
{
  auto const hosts = get_shared_memory_manager().get_memory_spaces_for_tier(Tier::HOST);
  REQUIRE_FALSE(hosts.empty());
  auto* host = const_cast<memory_space*>(hosts.front());
  cucascade::memory::column_metadata column{};
  column.type_id  = static_cast<int32_t>(cudf::type_id::INT32);
  column.num_rows = rows;
  auto table      = cucascade::memory::host_table_allocation::create({}, {column}, sizeof(int32_t));
  auto repr       = std::make_unique<cucascade::host_data_representation>(std::move(table), host);
  return data_batch::make(sirius::get_next_batch_id(), std::move(repr));
}

class capture_concat_retry_task final : public sirius::pipeline::gpu_pipeline_task {
 public:
  using retry_observer =
    std::function<void(sirius::pipeline::gpu_pipeline_task_local_state const&)>;

  capture_concat_retry_task(
    uint64_t id,
    std::unique_ptr<sirius::pipeline::gpu_pipeline_task_local_state> local,
    std::shared_ptr<sirius::pipeline::gpu_pipeline_task_global_state> global,
    rmm::device_buffer pressure,
    retry_observer on_retry)
    : gpu_pipeline_task(id, {}, std::move(local), std::move(global)),
      pressure_(std::move(pressure)),
      on_retry_(std::move(on_retry))
  {
  }

  std::unique_ptr<gpu_pipeline_task> create_rescheduled_task(
    uint64_t task_id,
    std::unique_ptr<sirius::pipeline::sirius_pipeline_task_local_state> local) override
  {
    on_retry_(local->cast<sirius::pipeline::gpu_pipeline_task_local_state>());
    pressure_.reset();
    return gpu_pipeline_task::create_rescheduled_task(task_id, std::move(local));
  }

 private:
  std::optional<rmm::device_buffer> pressure_;
  retry_observer on_retry_;
};

}  // namespace

TEST_CASE("Owned fixed-width CONCAT credits aligned source frees across retries",
          "[physical_concat][concat_memory]")
{
  auto const skewed = GENERATE(false, true);
  auto manager      = initialize_memory_manager(1, {.per_stream_tracking = false});
  auto& space       = *manager->get_memory_space(Tier::GPU, 0);
  auto* allocator   = space.get_memory_resource_of<Tier::GPU>();
  rmm::cuda_set_device_raii const device{rmm::cuda_device_id{space.get_device_id()}};
  rmm::cuda_stream const first_stream;
  rmm::cuda_stream const second_stream;
  rmm::cuda_stream const final_stream;

  duckdb::vector<duckdb::LogicalType> logical_types(concat_column_count, LogicalType::TINYINT);
  if (skewed) {
    logical_types[1] = LogicalType::INTEGER;
    logical_types[2] = LogicalType::BIGINT;
    logical_types[3] = LogicalType::BIGINT;
  }
  auto const types = sirius::from_duckdb_vec(logical_types);
  sirius_physical_concat concat(types, 0, true);
  constexpr std::size_t output_partition = 1;
  concat.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(2)));
  shared_data_repository repo;
  shared_data_repository downstream_repo;
  sirius_physical_concat downstream(types, 0, true);
  auto port  = std::make_unique<sirius_physical_operator::port>();
  port->type = MemoryBarrierType::FULL;
  port->repo = &downstream_repo;
  downstream.add_port("input", std::move(port));
  concat.add_next_port_after_sink({&downstream, "input"});
  std::vector<std::shared_ptr<data_batch>> sources;
  sources.push_back(make_wide_concat_batch(space, 0, concat_first_rows, skewed));
  sources.push_back(make_wide_concat_batch(space, concat_first_rows, concat_second_rows, skewed));
  auto input = claim_concat_input(concat, repo, std::move(sources), output_partition);
  REQUIRE(input->get_preferred_device_id() == space.get_device_id());

  // 133 output rows: INT8 -> 256, INT32 -> 768, INT64 -> 1280 GPU bytes.
  constexpr auto narrow_bytes = 256;
  constexpr auto middle_bytes = 768;
  constexpr auto wide_bytes   = 1280;
  // Earlier aligned source frees can make the peak smaller than the largest destination.
  auto const processing_bytes = skewed ? middle_bytes : narrow_bytes;
  auto global                 = std::make_shared<sirius::pipeline::gpu_pipeline_task_global_state>(
    nullptr, sirius::test::make_test_telemetry_context());
  auto local = std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(std::move(input));
  auto& task_input = *local->_input_data;
  auto concat_task = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
    1, std::vector<shared_data_repository*>{}, std::move(local), std::move(global));
  auto* task = concat_task.get();
  std::unique_ptr<sirius::parallel::itask> task_owner(std::move(concat_task));
  auto const check_estimate = [&](std::size_t materialization_bytes, std::size_t processing) {
    auto const size = task->get_estimated_reservation_size_info(&space);
    CHECK(size.exact_processing_estimate);
    CHECK(size.bytes_to_materialize_input == materialization_bytes);
    CHECK(size.peak_memory_estimate == processing);
    CHECK(size.reservation_size == materialization_bytes + processing);
  };
  check_estimate(0, processing_bytes);

  auto run = [&](::cuda::stream_ref stream, std::size_t bytes) {
    auto reservation = space.make_reservation_or_null(bytes);
    REQUIRE(reservation);
    REQUIRE(allocator->attach_reservation_to_tracker(
      stream, std::move(reservation), std::make_unique<fail_reservation_limit_policy>()));
    auto const reset = absl::Cleanup([&] { allocator->reset_stream_reservation(stream); });
    task_input.prepare_for_processing(&space, stream);
    auto output = concat.execute(task_input, stream);
    CHECK(allocator->get_peak_allocated_bytes(stream) <= bytes);
    return output;
  };

  if (skewed) {
    REQUIRE_THROWS_AS(run(first_stream, narrow_bytes), rmm::out_of_memory);
    auto const& batches = dynamic_cast<pipelineable_operator_data&>(task_input).get_data_batches();
    auto const check_checkpoint = [&](std::size_t prefix_columns) {
      REQUIRE(batches.size() == 3);
      CHECK(downstream_repo.total_size() == 0);
      CHECK(sirius::get_cudf_table_view(*batches[0]).num_columns() ==
            concat_column_count - prefix_columns);
      CHECK(sirius::get_cudf_table_view(*batches[1]).num_columns() ==
            concat_column_count - prefix_columns);
      CHECK(sirius::get_cudf_table_view(*batches[2]).num_columns() == prefix_columns);
    };
    check_checkpoint(1);

    auto const* host = manager->get_memory_spaces_for_tier(Tier::HOST).front();
    sirius::exec::query_lifecycle_registry lifecycle;
    lifecycle.open_query(sirius::make_query_id(0));
    sirius::exec::multi_index_priority_queue<sirius::parallel::itask> queue(
      sirius::test::flat_key_extractor());
    REQUIRE(queue.push(std::move(task_owner)));
    {
      sirius::convertible_gpu_pipeline_task_provider provider(queue, lifecycle);
      auto spill = provider.get_next_convertible(&space, false);
      REQUIRE(spill);
      REQUIRE(spill->convert({host}, first_stream, *manager, false));
      REQUIRE(queue.empty());
    }
    auto queued_task = queue.try_pop();
    REQUIRE(queued_task);
    REQUIRE(queued_task->get() == task);
    task_owner = std::move(*queued_task);
    for (auto const& batch : batches) {
      CHECK(batch->to_read_only().get_current_tier() == Tier::HOST);
    }
    // The prefix and both source suffixes are restored into the same reservation, including
    // per-buffer rounding. These bytes differ from their packed host layout.
    constexpr auto materialization_bytes = narrow_bytes + 2 * (512 + 2 * 768);
    check_estimate(materialization_bytes, 1024);
    REQUIRE_THROWS_AS(run(second_stream, materialization_bytes + middle_bytes), rmm::out_of_memory);
    check_checkpoint(2);
    check_estimate(0, wide_bytes);
  }

  auto output = run(final_stream, skewed ? wide_bytes : narrow_bytes);
  CHECK(dynamic_cast<partitioned_operator_data const&>(*output).get_partition_idx() ==
        output_partition);
  auto const tables = dynamic_cast<pipelineable_operator_data&>(*output).get_read_only_batches();
  REQUIRE(tables.size() == 1);
  check_concat_values(sirius::get_cudf_table_view(tables.front()), skewed);
  concat.sink(*output, final_stream);
  CHECK(downstream_repo.total_size() == 1);
  CHECK(downstream_repo.size(output_partition) == 1);
}

TEST_CASE("Standalone CONCAT resumes through the GPU pipeline executor",
          "[physical_concat][concat_memory][gpu_pipeline_executor]")
{
  if (sirius::test::run_isolated()) { return; }

  using namespace std::chrono_literals;
  using sirius::pipeline::gpu_pipeline_task_global_state;
  using sirius::pipeline::gpu_pipeline_task_local_state;

  auto const save_prefix = GENERATE(false, true);
  CAPTURE(save_prefix);
  // The first output needs 256 bytes. After its two source frees, only 512 bytes are
  // available for a 768-byte second output in the checkpoint case.
  std::size_t const grant = save_prefix ? 256 : 128;
  // The allocator charges whole 256-byte blocks, so use a 128-byte cap remainder for that case.
  auto const gpu_capacity = (std::size_t{2} << 20) + (save_prefix ? 0 : grant);
  auto manager            = initialize_memory_manager(
    1, {.gpu_bytes = gpu_capacity, .gpu_reservation_fraction = 1.0, .per_stream_tracking = false});
  auto& space = *manager->get_memory_space(Tier::GPU, 0);
  rmm::cuda_set_device_raii const device{rmm::cuda_device_id{space.get_device_id()}};
  rmm::cuda_stream const pressure_stream;
  shared_data_repository repo;
  shared_data_repository downstream_repo;
  auto const types = sirius::from_duckdb_vec(
    {LogicalType::TINYINT, LogicalType::INTEGER, LogicalType::BIGINT, LogicalType::BIGINT});
  sirius_physical_concat concat(types, 0, true);
  concat.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));
  sirius_physical_concat downstream(types, 0, true);
  attach_concat_port(downstream, downstream_repo);
  concat.add_next_port_after_sink({&downstream, "input"});

  auto const query_id                 = sirius::make_query_id(0);
  constexpr uint64_t original_task_id = 42;
  auto telemetry                      = sirius::test::make_test_telemetry_context();
  auto pipeline                       = std::make_shared<sirius::pipeline::sirius_pipeline>(
    sirius::pipeline::pipeline_build_context{telemetry});
  sirius::pipeline::sirius_pipeline_build_state state;
  state.set_pipeline_source(*pipeline, concat);
  state.add_pipeline_operator(*pipeline, concat);
  state.set_pipeline_sink(*pipeline, &concat, 0);
  pipeline->set_pipeline_id(0);
  pipeline->set_query_id(query_id);
  concat.set_pipeline(pipeline);
  sirius::pipeline::assign_operator_ids({pipeline});

  // End the initializer-list lifetime before claiming ownership of the batches.
  std::vector<std::shared_ptr<data_batch>> sources{
    make_wide_concat_batch(space, 0, concat_first_rows, true),
    make_wide_concat_batch(space, concat_first_rows, concat_second_rows, true)};
  auto input = claim_concat_input(concat, repo, std::move(sources), 0);
  REQUIRE(input->get_preferred_device_id() == space.get_device_id());
  REQUIRE(input->processing_peak_memory_estimate(&space) == 768);
  auto local = std::make_unique<gpu_pipeline_task_local_state>(std::move(input));
  local->set_preferred_device_id(space.get_device_id());
  if (save_prefix) {
    // Model a floor inherited from an earlier no-progress attempt.
    local->update_retry_reservation_floor_after_oom(128, 0, std::nullopt);
  }
  auto completion = std::make_shared<sirius::pipeline::completion_handler>();
  auto global     = std::make_shared<gpu_pipeline_task_global_state>(pipeline, telemetry);
  global->set_completion_handler(completion);

  // The untracked allocation consumes device capacity and leaves the reservation channel
  // idle, so the manager can grant the partial reservation immediately.
  auto const available = space.get_available_memory();
  REQUIRE(available > grant);
  rmm::device_buffer pressure(available - grant, pressure_stream, space.get_default_allocator());
  REQUIRE(space.get_available_memory() == grant);

  struct retry_snapshot {
    std::optional<uint64_t> original_id;
    std::optional<int> device_id;
    uint32_t count                = 0;
    std::size_t resume_index      = 0;
    std::size_t reservation_floor = 0;
    std::optional<std::size_t> remaining_peak;
    std::vector<cudf::size_type> columns;
    std::size_t published_batches = 0;
    bool partition_complete       = false;
  };
  std::optional<retry_snapshot> observed;
  auto observe = [&](gpu_pipeline_task_local_state const& retry) {
    auto& snapshot             = observed.emplace();
    snapshot.original_id       = retry.original_task_id;
    snapshot.device_id         = retry.get_preferred_device_id();
    snapshot.count             = retry.retry_count;
    snapshot.resume_index      = retry._start_operator_index;
    snapshot.reservation_floor = retry.get_retry_reservation_floor();
    if (auto const* data =
          dynamic_cast<pipelineable_operator_data const*>(retry._input_data.get())) {
      snapshot.remaining_peak = data->processing_peak_memory_estimate(&space);
      for (auto const& batch : data->get_data_batches()) {
        snapshot.columns.push_back(sirius::get_cudf_table_view(*batch).num_columns());
      }
    }
    snapshot.published_batches  = downstream_repo.total_size();
    snapshot.partition_complete = concat.partition_output_complete(0);
  };

  sirius::exec::query_lifecycle_registry lifecycle;
  lifecycle.open_query(query_id);
  sirius::creator::task_creator creator(lifecycle, {}, *manager);
  sirius::pipeline::task_scheduler scheduler(lifecycle, {1, "concat-retry"}, *manager, telemetry);
  creator.set_task_scheduler(scheduler);
  scheduler.set_task_creator(creator);
  bool finished = false;
  {
    absl::Cleanup stop = [&] {
      space.shutdown();
      scheduler.stop();
    };
    scheduler.start();
    scheduler.schedule(std::make_unique<capture_concat_retry_task>(
      original_task_id, std::move(local), std::move(global), std::move(pressure), observe));
    auto const deadline = std::chrono::steady_clock::now() + 10s;
    while (!pipeline->is_pipeline_finished() && !completion->has_error() &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(1ms);
    }
    finished = pipeline->is_pipeline_finished();
  }
  lifecycle.quiesce_and_wait_for_submissions(query_id);
  lifecycle.wait_for_work(query_id);
  lifecycle.close(query_id);
  REQUIRE_FALSE(completion->has_error());
  REQUIRE(finished);
  REQUIRE(observed);
  CHECK(observed->original_id == original_task_id);
  CHECK(observed->device_id == space.get_device_id());
  CHECK(observed->count == 1);
  CHECK(observed->resume_index == 0);
  CHECK(observed->published_batches == 0);
  CHECK_FALSE(observed->partition_complete);
  if (save_prefix) {
    CHECK(observed->columns == std::vector<cudf::size_type>{3, 3, 1});
    CHECK(observed->reservation_floor == 0);
    CHECK(observed->remaining_peak == 1024);
  } else {
    CHECK(observed->columns == std::vector<cudf::size_type>{4, 4});
    CHECK(observed->reservation_floor > grant);
    CHECK(observed->remaining_peak == 768);
  }
  CHECK(concat.partition_output_complete(0));
  REQUIRE(downstream_repo.total_size() == 1);
  auto output = downstream_repo.pop_next_data_batch();
  REQUIRE(output);
  check_concat_values(sirius::get_cudf_table_view(*output), true);
}

TEST_CASE("Nullable and string CONCAT budget exact buffers and resume after a raw HOST spill",
          "[physical_concat][concat_memory]")
{
  auto manager    = initialize_memory_manager(1, {.per_stream_tracking = false});
  auto& space     = *manager->get_memory_space(Tier::GPU, 0);
  auto* allocator = space.get_memory_resource_of<Tier::GPU>();
  rmm::cuda_set_device_raii const device{rmm::cuda_device_id{space.get_device_id()}};
  rmm::cuda_stream const first_stream;
  rmm::cuda_stream const retry_stream;
  auto const mr = space.get_default_allocator();

  std::string const first_chars(300, 'a');
  std::string const second_chars(500, 'b');
  auto make_source = [&](std::vector<std::int32_t> const& numbers,
                         std::vector<bool> const& number_validity,
                         std::vector<std::string> const& strings,
                         std::vector<bool> const& string_validity) {
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(sirius::test::make_bulk_column(
      cudf::data_type{cudf::type_id::INT32}, numbers, number_validity, first_stream, mr));
    cols.push_back(sirius::test::make_bulk_strings(strings, string_validity, first_stream, mr));
    cudf::table table(std::move(cols));
    auto result = sirius::copy_partition_data_batch(table.view(), space, first_stream, {});
    first_stream.synchronize();
    return result;
  };

  sirius_physical_concat concat(
    sirius::from_duckdb_vec({LogicalType::INTEGER, LogicalType::VARCHAR}), 0, true);
  concat.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));
  shared_data_repository repo;
  std::vector<std::shared_ptr<data_batch>> inputs;
  inputs.push_back(make_source(
    {1, 2, 3}, {true, false, true}, {first_chars, "", "discarded"}, {true, true, false}));
  inputs.push_back(make_source({4, 5}, {}, {second_chars, ""}, {}));
  auto input = claim_concat_input(concat, repo, std::move(inputs), 0);

  constexpr std::size_t number_output = 512;   // one aligned allocation each for values and mask
  constexpr std::size_t string_output = 1536;  // 800 character bytes, six offsets and one mask
  // The first column frees two value allocations and one mask (768 bytes), leaving 256 credit.
  REQUIRE(input->processing_peak_memory_estimate(&space) == 1280);
  auto run = [&](::cuda::stream_ref stream, std::size_t bytes) {
    auto reservation = space.make_reservation_or_null(bytes);
    REQUIRE(reservation);
    REQUIRE(allocator->attach_reservation_to_tracker(
      stream, std::move(reservation), std::make_unique<fail_reservation_limit_policy>()));
    auto const reset = absl::Cleanup([&] { allocator->reset_stream_reservation(stream); });
    input->prepare_for_processing(&space, stream);
    return concat.execute(*input, stream);
  };
  REQUIRE_THROWS_AS(run(first_stream, number_output), rmm::out_of_memory);
  auto const& batches = dynamic_cast<pipelineable_operator_data&>(*input).get_data_batches();
  REQUIRE(batches.size() == 3);
  auto const* host = manager->get_memory_spaces_for_tier(Tier::HOST).front();
  for (auto const& batch : batches) {
    auto writer = batch->to_mutable();
    writer.convert_to<cucascade::host_data_representation>(
      sirius::converter_registry::get(), host, first_stream);
  }

  // The HOST converter widens both source offset columns. Both still fit in 256 bytes each.
  constexpr std::size_t host_reload = 1024 + 768 + number_output;
  auto const materialization        = input->materialization_memory_estimate(&space);
  REQUIRE(materialization);
  CHECK(materialization->retained_bytes == host_reload);
  CHECK(materialization->peak_bytes == host_reload);
  REQUIRE(input->processing_peak_memory_estimate(&space) == string_output);
  auto output       = run(retry_stream, host_reload + string_output);
  auto const tables = dynamic_cast<pipelineable_operator_data&>(*output).get_read_only_batches();
  REQUIRE(tables.size() == 1);
  auto const view = sirius::get_cudf_table_view(tables.front());
  REQUIRE(view.num_rows() == 5);
  REQUIRE(view.num_columns() == 2);
  CHECK(copy_validity_to_host(view.column(0)) == std::vector<bool>{true, false, true, true, true});
  CHECK(copy_validity_to_host(view.column(1)) == std::vector<bool>{true, true, false, true, true});
  auto const numbers = copy_column_to_host<std::int32_t>(view.column(0));
  CHECK(numbers[0] == 1);
  CHECK(numbers[2] == 3);
  CHECK(numbers[3] == 4);
  CHECK(numbers[4] == 5);
  cudf::strings_column_view strings(view.column(1));
  REQUIRE(strings.offsets().type().id() == cudf::type_id::INT32);
  CHECK(copy_column_to_host<std::int32_t>(strings.offsets()) ==
        std::vector<std::int32_t>{0, 300, 300, 300, 800, 800});
  std::string chars(800, '\0');
  REQUIRE(cudaMemcpy(chars.data(), view.column(1).head(), chars.size(), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
  CHECK(chars == first_chars + second_chars);
}

TEST_CASE("CONCAT reserves the temporary peak of a HOST string offset cast",
          "[physical_concat][concat_memory]")
{
  auto manager    = initialize_memory_manager(1, {.per_stream_tracking = false});
  auto& space     = *manager->get_memory_space(Tier::GPU, 0);
  auto* allocator = space.get_memory_resource_of<Tier::GPU>();
  rmm::cuda_set_device_raii const device{rmm::cuda_device_id{space.get_device_id()}};
  rmm::cuda_stream const stream;
  auto const mr    = space.get_default_allocator();
  auto make_source = [&](std::size_t rows, std::int8_t value) {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(sirius::test::make_bulk_column(
      cudf::data_type{cudf::type_id::INT8}, std::vector<std::int8_t>(rows, value), {}, stream, mr));
    columns.push_back(
      sirius::test::make_bulk_strings(std::vector<std::string>(rows), {}, stream, mr));
    cudf::table table(std::move(columns));
    auto batch = sirius::copy_partition_data_batch(table.view(), space, stream, {});
    stream.synchronize();
    return batch;
  };
  sirius_physical_concat concat(
    sirius::from_duckdb_vec({LogicalType::TINYINT, LogicalType::VARCHAR}), 0, true);
  concat.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));
  shared_data_repository repo;
  std::vector<std::shared_ptr<data_batch>> sources{
    make_source(256, 1), make_source(1, 2), make_source(1, 3)};
  auto input  = claim_concat_input(concat, repo, std::move(sources), 0);
  auto& local = dynamic_cast<pipelineable_operator_data&>(*input);
  {
    auto source     = local.get_data_batches().front()->to_mutable();
    auto const view = source.get_data()->cast<gpu_table_representation>().get_table_view();
    REQUIRE(cudf::strings_column_view(view.column(1)).offsets().type().id() ==
            cudf::type_id::INT32);
    source.convert_to<host_data_representation>(
      sirius::converter_registry::get(),
      manager->get_memory_spaces_for_tier(Tier::HOST).front(),
      stream);
  }
  auto const materialization = input->materialization_memory_estimate(&space);
  REQUIRE(materialization);
  CHECK(materialization->retained_bytes == 2560);
  CHECK(materialization->peak_bytes == 3840);
  auto global = std::make_shared<sirius::pipeline::gpu_pipeline_task_global_state>(
    nullptr, sirius::test::make_test_telemetry_context());
  auto state = std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(std::move(input));
  auto& task_input = *state->_input_data;
  sirius::pipeline::gpu_pipeline_task task(1, {}, std::move(state), std::move(global));
  auto const estimate = task.get_estimated_reservation_size_info(&space);
  CHECK(estimate.bytes_to_materialize_input == 3840);
  CHECK(estimate.peak_memory_estimate == 1024);
  REQUIRE(estimate.reservation_size == 3840);

  auto reservation = space.make_reservation_or_null(estimate.reservation_size);
  REQUIRE(reservation);
  REQUIRE(allocator->attach_reservation_to_tracker(
    stream, std::move(reservation), std::make_unique<fail_reservation_limit_policy>()));
  auto const reset = absl::Cleanup([&] { allocator->reset_stream_reservation(stream); });
  task_input.prepare_for_processing(&space, stream);
  auto output = concat.execute(task_input, stream);
  CHECK(allocator->get_peak_allocated_bytes(stream) == 3840);
  auto const views = dynamic_cast<pipelineable_operator_data&>(*output).get_read_only_batches();
  REQUIRE(views.size() == 1);
  auto const view = sirius::get_cudf_table_view(views.front());
  auto expected   = std::vector<std::int8_t>(258, 1);
  expected[256]   = 2;
  expected[257]   = 3;
  CHECK(copy_column_to_host<std::int8_t>(view.column(0)) == expected);
  auto const offsets = cudf::strings_column_view(view.column(1)).offsets();
  REQUIRE(offsets.type().id() == cudf::type_id::INT32);
  CHECK(copy_column_to_host<std::int32_t>(offsets) == std::vector<std::int32_t>(259, 0));
}

TEST_CASE("Queued CONCAT checkpoints spill raw while ordinary batches compress",
          "[physical_concat][concat_memory]")
{
  auto manager    = initialize_memory_manager(1, {.per_stream_tracking = false});
  auto& space     = *manager->get_memory_space(Tier::GPU, 0);
  auto* allocator = space.get_memory_resource_of<Tier::GPU>();
  rmm::cuda_set_device_raii const device{rmm::cuda_device_id{space.get_device_id()}};
  rmm::cuda_stream const stream;
  auto const mr    = space.get_default_allocator();
  auto const saved = sirius::compression::get_spill_compression_settings();
  auto const restore =
    absl::Cleanup([&] { sirius::compression::set_spill_compression_settings(saved); });
  sirius::compression::set_spill_compression_settings(
    {.enabled = true, .min_batch_bytes = 0, .encode_reserve_fraction = 0});
  constexpr std::size_t rows = 8192;
  auto make_values           = [&] {
    return sirius::test::make_bulk_column(
      cudf::data_type{cudf::type_id::INT32}, std::vector<std::int32_t>(rows, 17), {}, stream, mr);
  };
  auto make_source = [&] {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(sirius::test::make_bulk_column(
      cudf::data_type{cudf::type_id::INT8}, std::vector<std::int8_t>(rows, 9), {}, stream, mr));
    columns.push_back(make_values());
    cudf::table table(std::move(columns));
    auto batch = sirius::copy_partition_data_batch(table.view(), space, stream, {});
    stream.synchronize();
    return batch;
  };
  sirius_physical_concat concat(
    sirius::from_duckdb_vec({LogicalType::TINYINT, LogicalType::INTEGER}), 0, true);
  concat.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));
  shared_data_repository repo;
  std::vector<std::shared_ptr<data_batch>> sources{make_source(), make_source()};
  auto input = claim_concat_input(concat, repo, std::move(sources), 0);
  REQUIRE(input->processing_peak_memory_estimate(&space).has_value());
  auto global = std::make_shared<sirius::pipeline::gpu_pipeline_task_global_state>(
    nullptr, sirius::test::make_test_telemetry_context());
  auto make_task = [&](uint64_t id, std::unique_ptr<operator_data> data) {
    return std::make_unique<sirius::pipeline::gpu_pipeline_task>(
      id,
      std::vector<shared_data_repository*>{},
      std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(std::move(data)),
      global);
  };
  auto task = make_task(1, std::move(input));
  auto& task_input =
    *task->local_state()->cast<sirius::pipeline::gpu_pipeline_task_local_state>()._input_data;
  auto run = [&](std::size_t bytes) {
    auto reservation = space.make_reservation_or_null(bytes);
    REQUIRE(reservation);
    REQUIRE(allocator->attach_reservation_to_tracker(
      stream, std::move(reservation), std::make_unique<fail_reservation_limit_policy>()));
    auto const reset = absl::Cleanup([&] { allocator->reset_stream_reservation(stream); });
    task_input.prepare_for_processing(&space, stream);
    return concat.execute(task_input, stream);
  };
  REQUIRE_THROWS_AS(run(2 * rows), rmm::out_of_memory);
  REQUIRE(task_input.get_retry_checkpoint_progress() == 1);
  auto const& batches = dynamic_cast<pipelineable_operator_data&>(task_input).get_data_batches();
  REQUIRE(batches.size() == 3);
  auto const* host = manager->get_memory_spaces_for_tier(Tier::HOST).front();
  sirius::exec::query_lifecycle_registry lifecycle;
  lifecycle.open_query(sirius::make_query_id(0));
  sirius::exec::multi_index_priority_queue<sirius::parallel::itask> queue(
    sirius::test::flat_key_extractor());
  auto spill_task = [&](std::unique_ptr<sirius::parallel::itask> queued) {
    REQUIRE(queue.push(std::move(queued)));
    {
      sirius::convertible_gpu_pipeline_task_provider provider(queue, lifecycle);
      auto spill = provider.get_next_convertible(&space, false);
      REQUIRE(spill);
      REQUIRE(spill->convert({host}, stream, *manager, false));
    }
    auto result = queue.try_pop();
    REQUIRE(result);
    return std::move(*result);
  };
  std::vector<std::unique_ptr<cudf::column>> control_columns;
  control_columns.push_back(make_values());
  auto control = sirius::make_data_batch(
    std::make_unique<cudf::table>(std::move(control_columns)), space, stream, {});
  auto ordinary = spill_task(make_task(2,
                                       std::make_unique<pipelineable_operator_data>(
                                         std::vector<std::shared_ptr<data_batch>>{control})));
  REQUIRE(ordinary);
  REQUIRE(dynamic_cast<sirius::compressed_host_representation const*>(
    control->to_read_only().get_data()));

  auto saved_task = spill_task(std::move(task));
  for (auto const& batch : batches) {
    REQUIRE(dynamic_cast<host_data_representation const*>(batch->to_read_only().get_data()));
  }
  auto const estimate = dynamic_cast<sirius::pipeline::gpu_pipeline_task&>(*saved_task)
                          .get_estimated_reservation_size_info(&space);
  REQUIRE(estimate.exact_processing_estimate);
  auto output      = run(estimate.reservation_size);
  auto const views = dynamic_cast<pipelineable_operator_data&>(*output).get_read_only_batches();
  REQUIRE(views.size() == 1);
  auto const view = sirius::get_cudf_table_view(views.front());
  CHECK(copy_column_to_host<std::int8_t>(view.column(0)) == std::vector<std::int8_t>(2 * rows, 9));
  CHECK(copy_column_to_host<std::int32_t>(view.column(1)) ==
        std::vector<std::int32_t>(2 * rows, 17));
}

TEST_CASE("Owned string CONCAT honors the cuDF large string threshold",
          "[physical_concat][concat_memory]")
{
  auto run_with_large_strings = [](std::string setting) {
    return sirius::test::run_isolated({},
                                      {{"LIBCUDF_LARGE_STRINGS_THRESHOLD", "1024"},
                                       {"LIBCUDF_LARGE_STRINGS_ENABLED", std::move(setting)}});
  };
  if (run_with_large_strings("1")) {
    REQUIRE(run_with_large_strings("0"));
    return;
  }
  auto const* enable_setting = std::getenv("LIBCUDF_LARGE_STRINGS_ENABLED");
  REQUIRE(enable_setting);
  bool const enabled = std::string(enable_setting) == "1";
  REQUIRE(cudf::strings::is_large_strings_enabled() == enabled);
  REQUIRE(cudf::strings::get_offset64_threshold() == 1024);

  auto const extra_batches = GENERATE(0, 15);
  auto manager             = initialize_memory_manager(1, {.per_stream_tracking = false});
  auto& space              = *manager->get_memory_space(Tier::GPU, 0);
  rmm::cuda_set_device_raii const device{rmm::cuda_device_id{space.get_device_id()}};
  rmm::cuda_stream const stream;
  auto make_source = [&](char value) {
    std::vector<std::string> strings(value == '\0' ? 1 : 20);
    if (value != '\0') { strings.front() = std::string(512, value); }
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(
      sirius::test::make_bulk_strings(strings, {}, stream, space.get_default_allocator()));
    cudf::table table(std::move(columns));
    auto batch = sirius::copy_partition_data_batch(table.view(), space, stream, {});
    stream.synchronize();
    return batch;
  };

  sirius_physical_concat concat(sirius::from_duckdb_vec({LogicalType::VARCHAR}), 0, true);
  concat.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));
  shared_data_repository repo;
  std::vector<std::shared_ptr<data_batch>> inputs{make_source('a'), make_source('b')};
  for (int i = 0; i < extra_batches; ++i) {
    inputs.push_back(make_source('\0'));
  }
  auto input          = claim_concat_input(concat, repo, std::move(inputs), 0);
  auto const estimate = input->processing_peak_memory_estimate(&space);
  input->prepare_for_processing(&space, stream);
  if (!enabled) {
    CHECK_FALSE(estimate.has_value());
    REQUIRE_THROWS_AS(concat.execute(*input, stream), std::overflow_error);
    return;
  }

  // Exactly 1,024 character bytes plus INT64 offsets aligned to 512 bytes.
  REQUIRE(estimate == 1536);
  auto output         = concat.execute(*input, stream);
  auto const& batches = dynamic_cast<pipelineable_operator_data&>(*output).get_data_batches();
  REQUIRE(batches.size() == 1);
  auto const view = sirius::get_cudf_table_view(*batches.front()).column(0);
  cudf::strings_column_view strings(view);
  REQUIRE(strings.offsets().type().id() == cudf::type_id::INT64);
  std::vector<std::int64_t> expected_offsets(41 + static_cast<std::size_t>(extra_batches), 1024);
  expected_offsets.front() = 0;
  std::fill_n(expected_offsets.begin() + 1, 20, 512);
  CHECK(copy_column_to_host<std::int64_t>(strings.offsets()) == expected_offsets);
  std::string chars(1024, '\0');
  REQUIRE(cudaMemcpy(chars.data(), view.head(), chars.size(), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
  CHECK(chars == std::string(512, 'a') + std::string(512, 'b'));
}

TEST_CASE("CONCAT carries output expansion into the next column's reservation",
          "[physical_concat][concat_memory]")
{
  auto manager    = initialize_memory_manager(1, {.per_stream_tracking = false});
  auto& space     = *manager->get_memory_space(Tier::GPU, 0);
  auto* allocator = space.get_memory_resource_of<Tier::GPU>();
  rmm::cuda_set_device_raii const device{rmm::cuda_device_id{space.get_device_id()}};
  rmm::cuda_stream const stream;
  auto const mr = space.get_default_allocator();

  auto make_source = [&](std::size_t rows, std::vector<bool> const& valids) {
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(sirius::test::make_bulk_column(
      cudf::data_type{cudf::type_id::INT8}, std::vector<std::int8_t>(rows, 7), valids, stream, mr));
    cols.push_back(sirius::test::make_bulk_column(
      cudf::data_type{cudf::type_id::INT32}, std::vector<std::int32_t>(rows, 9), {}, stream, mr));
    cudf::table source(std::move(cols));
    auto batch = sirius::copy_partition_data_batch(source.view(), space, stream, {});
    stream.synchronize();
    return batch;
  };
  sirius_physical_concat concat(
    sirius::from_duckdb_vec({LogicalType::TINYINT, LogicalType::INTEGER}), 0, true);
  concat.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));
  shared_data_repository repo;
  std::vector<std::shared_ptr<data_batch>> inputs;
  std::vector<bool> valids(256, true);
  valids.back() = false;
  inputs.push_back(make_source(256, valids));
  inputs.push_back(make_source(2304, {}));
  auto input = claim_concat_input(concat, repo, std::move(inputs), 0);

  // The first output keeps an extra 256 bytes. Its 320-byte mask rounds to 512 bytes,
  // while the only source mask occupies 256 bytes and the value allocations are unchanged.
  constexpr std::size_t expected_peak = 2560 * sizeof(std::int32_t) + 256;
  REQUIRE(input->processing_peak_memory_estimate(&space) == expected_peak);
  auto reservation = space.make_reservation_or_null(expected_peak);
  REQUIRE(reservation);
  REQUIRE(allocator->attach_reservation_to_tracker(
    stream, std::move(reservation), std::make_unique<fail_reservation_limit_policy>()));
  auto const reset = absl::Cleanup([&] { allocator->reset_stream_reservation(stream); });
  input->prepare_for_processing(&space, stream);
  auto output = concat.execute(*input, stream);
  CHECK(allocator->get_peak_allocated_bytes(stream) == expected_peak);
  auto const tables = dynamic_cast<pipelineable_operator_data&>(*output).get_read_only_batches();
  REQUIRE(tables.size() == 1);
  auto const view     = sirius::get_cudf_table_view(tables.front());
  auto const validity = copy_validity_to_host(view.column(0));
  REQUIRE(validity.size() == 2560);
  CHECK_FALSE(validity[255]);
  CHECK(std::count(validity.begin(), validity.end(), false) == 1);
}

TEST_CASE("CONCAT uses whole-table concatenation outside the supported allocation scope",
          "[physical_concat][concat_memory]")
{
  auto const per_stream = GENERATE(false, true);
  auto manager          = initialize_memory_manager(1, {.per_stream_tracking = per_stream});
  auto& space           = *manager->get_memory_space(Tier::GPU, 0);
  auto* allocator       = space.get_memory_resource_of<Tier::GPU>();
  rmm::cuda_set_device_raii const device{rmm::cuda_device_id{space.get_device_id()}};
  reservation_aware_resource_adaptor foreign(
    space.get_id(), allocator->get_upstream_resource(), 1 << 20);
  std::optional<rmm::device_async_resource_ref> foreign_resource;
  if (!per_stream) { foreign_resource.emplace(foreign); }

  duckdb::vector<duckdb::LogicalType> logical_types(concat_column_count, LogicalType::TINYINT);
  sirius_physical_concat concat(sirius::from_duckdb_vec(logical_types), 0, true);
  concat.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));
  cucascade::shared_data_repository repo;
  std::vector<std::shared_ptr<data_batch>> sources;
  sources.push_back(make_wide_concat_batch(space, 0, concat_first_rows, false));
  sources.push_back(
    make_wide_concat_batch(space, concat_first_rows, concat_second_rows, false, foreign_resource));
  auto input = claim_concat_input(concat, repo, std::move(sources), 0);
  CHECK_FALSE(input->processing_peak_memory_estimate());
  auto const stream = space.acquire_stream();
  input->prepare_for_processing(&space, stream);
  auto output = concat.execute(*input, stream);
  stream.sync();
  auto const tables = dynamic_cast<pipelineable_operator_data&>(*output).get_read_only_batches();
  REQUIRE(tables.size() == 1);
  check_concat_values(sirius::get_cudf_table_view(tables.front()), false);
}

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

  // Create a generic CONCAT operator
  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{Traits::logical_type()}),
    1000,
    false);
  concat_op.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));

  // Execute
  cucascade::shared_data_repository repo;
  auto input = claim_concat_input(concat_op, repo, input_batches, 0);
  input->prepare_for_processing(space, default_stream());
  auto outputs = concat_op.execute(*input, default_stream());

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

  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    false);
  concat_op.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));

  cucascade::shared_data_repository repo;
  auto input = claim_concat_input(concat_op, repo, {input_batch}, 0);
  input->prepare_for_processing(space, default_stream());
  auto outputs = concat_op.execute(*input, default_stream());

  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);
  // Single batch should be the same pointer (passthrough)
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0].get() ==
          input_batch.get());
}

TEST_CASE("sirius_physical_concat handles empty input", "[physical_concat]")
{
  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    false);
  concat_op.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));

  cucascade::shared_data_repository repo;
  attach_concat_port(concat_op, repo);
  CHECK(concat_op.get_next_task_input_data() == nullptr);
  CHECK_FALSE(concat_op.get_next_task_hint().has_value());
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
  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    false);

  // Create a downstream partition consumer operator to receive the sink output
  sirius_physical_concat downstream_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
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
  auto const sink_data                = unpinned_partition({batch1, batch2}, partition_idx);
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

  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    false);

  // Create two downstream operators
  sirius_physical_concat downstream1(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    false);
  sirius_physical_concat downstream2(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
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
  auto const sink_data                = unpinned_partition({batch}, partition_idx);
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

  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    false,
    threshold);
  concat_op.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));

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

  // Complete-partition mode ignores the byte threshold.
  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    true,
    threshold);
  concat_op.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));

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
// Unfinished-source-pipeline gating tests
//===----------------------------------------------------------------------===//

TEST_CASE("sirius_physical_concat defers under-threshold groups while the source pipeline runs",
          "[physical_concat]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);

  constexpr uint64_t threshold = 1024;  // 1 KB

  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    false,
    threshold);
  concat_op.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));

  auto repo   = std::make_unique<cucascade::shared_data_repository>();
  auto source = create_unfinished_source_pipeline();
  attach_concat_port(concat_op, *repo, source.pipeline);

  // Two 400-byte batches accumulate below the threshold: no group forms yet.
  auto batch_a    = make_int32_batch(*space, 100);
  auto batch_b    = make_int32_batch(*space, 100);
  const auto id_a = batch_a->get_batch_id();
  const auto id_b = batch_b->get_batch_id();
  repo->add_data_batch(std::move(batch_a), 0);
  repo->add_data_batch(std::move(batch_b), 0);

  REQUIRE(concat_op.get_next_task_input_data() == nullptr);
  REQUIRE(repo->get_batch_ids(0).size() == 2);

  auto waiting_hint = concat_op.get_next_task_hint();
  REQUIRE(waiting_hint.has_value());
  REQUIRE(waiting_hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
  REQUIRE(waiting_hint->producer == source.upstream_producer.get());

  // A third 400-byte batch crosses the threshold: the first two form a complete group and the
  // overflowing batch stays behind to seed the next group.
  auto batch_c    = make_int32_batch(*space, 100);
  const auto id_c = batch_c->get_batch_id();
  repo->add_data_batch(std::move(batch_c), 0);

  auto ready_hint = concat_op.get_next_task_hint();
  REQUIRE(ready_hint.has_value());
  REQUIRE(ready_hint->hint == TaskCreationHint::READY);
  REQUIRE(ready_hint->producer == &concat_op);

  auto group = concat_op.get_next_task_input_data();
  REQUIRE(group != nullptr);
  const auto& group_batches =
    dynamic_cast<const pipelineable_operator_data&>(*group).get_data_batches();
  REQUIRE(group_batches.size() == 2);
  REQUIRE(group_batches[0]->get_batch_id() == id_a);
  REQUIRE(group_batches[1]->get_batch_id() == id_b);

  // The leftover batch is under the threshold, so it keeps accumulating.
  REQUIRE(concat_op.get_next_task_input_data() == nullptr);
  REQUIRE(repo->get_batch_ids(0) == std::vector<uint64_t>{id_c});

  // Pipeline finish flushes the under-threshold tail.
  source.pipeline->set_finished(true);
  auto flush_hint = concat_op.get_next_task_hint();
  REQUIRE(flush_hint.has_value());
  REQUIRE(flush_hint->hint == TaskCreationHint::READY);

  auto tail = concat_op.get_next_task_input_data();
  REQUIRE(tail != nullptr);
  const auto& tail_batches =
    dynamic_cast<const pipelineable_operator_data&>(*tail).get_data_batches();
  REQUIRE(tail_batches.size() == 1);
  REQUIRE(tail_batches[0]->get_batch_id() == id_c);

  REQUIRE(concat_op.get_next_task_input_data() == nullptr);
  REQUIRE_FALSE(concat_op.get_next_task_hint().has_value());
}

TEST_CASE("sirius_physical_concat holds a lone oversized batch until more data or pipeline finish",
          "[physical_concat]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);

  constexpr uint64_t threshold = 1024;  // 1 KB

  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    false,
    threshold);
  concat_op.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));

  auto repo   = std::make_unique<cucascade::shared_data_repository>();
  auto source = create_unfinished_source_pipeline();
  attach_concat_port(concat_op, *repo, source.pipeline);

  // A single 1200-byte batch exceeds the threshold on its own, but more data may still arrive
  // behind it, so nothing is released yet.
  auto oversized          = make_int32_batch(*space, 300);
  const auto oversized_id = oversized->get_batch_id();
  repo->add_data_batch(std::move(oversized), 0);

  REQUIRE(concat_op.get_next_task_input_data() == nullptr);
  REQUIRE(repo->get_batch_ids(0) == std::vector<uint64_t>{oversized_id});

  auto waiting_hint = concat_op.get_next_task_hint();
  REQUIRE(waiting_hint.has_value());
  REQUIRE(waiting_hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
  REQUIRE(waiting_hint->producer == source.upstream_producer.get());

  // A second batch behind it releases the oversized batch as a single-batch group.
  auto small          = make_int32_batch(*space, 100);
  const auto small_id = small->get_batch_id();
  repo->add_data_batch(std::move(small), 0);

  auto ready_hint = concat_op.get_next_task_hint();
  REQUIRE(ready_hint.has_value());
  REQUIRE(ready_hint->hint == TaskCreationHint::READY);

  auto group = concat_op.get_next_task_input_data();
  REQUIRE(group != nullptr);
  const auto& group_batches =
    dynamic_cast<const pipelineable_operator_data&>(*group).get_data_batches();
  REQUIRE(group_batches.size() == 1);
  REQUIRE(group_batches[0]->get_batch_id() == oversized_id);

  // The remaining under-threshold batch keeps accumulating until the source is done.
  REQUIRE(concat_op.get_next_task_input_data() == nullptr);
  REQUIRE(repo->get_batch_ids(0) == std::vector<uint64_t>{small_id});

  source.pipeline->set_finished(true);
  auto tail = concat_op.get_next_task_input_data();
  REQUIRE(tail != nullptr);
  const auto& tail_batches =
    dynamic_cast<const pipelineable_operator_data&>(*tail).get_data_batches();
  REQUIRE(tail_batches.size() == 1);
  REQUIRE(tail_batches[0]->get_batch_id() == small_id);

  REQUIRE(concat_op.get_next_task_input_data() == nullptr);
}

TEST_CASE("sirius_physical_concat with concat_all defers all batches until pipeline finish",
          "[physical_concat]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);

  constexpr uint64_t threshold = 1024;  // 1 KB

  // Complete-partition mode ignores the byte threshold.
  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    true,
    threshold);
  concat_op.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));

  auto repo   = std::make_unique<cucascade::shared_data_repository>();
  auto source = create_unfinished_source_pipeline();
  attach_concat_port(concat_op, *repo, source.pipeline);

  // Mix under- and over-threshold batches: the threshold plays no role with concat_all.
  std::vector<uint64_t> expected_ids;
  for (std::size_t num_rows : {100UL, 300UL, 100UL}) {
    auto batch = make_int32_batch(*space, num_rows);
    expected_ids.push_back(batch->get_batch_id());
    repo->add_data_batch(std::move(batch), 0);
  }

  REQUIRE(concat_op.get_next_task_input_data() == nullptr);
  REQUIRE(repo->get_batch_ids(0) == expected_ids);

  auto waiting_hint = concat_op.get_next_task_hint();
  REQUIRE(waiting_hint.has_value());
  REQUIRE(waiting_hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
  REQUIRE(waiting_hint->producer == source.upstream_producer.get());

  // Pipeline finish releases the whole partition as one group.
  source.pipeline->set_finished(true);
  auto ready_hint = concat_op.get_next_task_hint();
  REQUIRE(ready_hint.has_value());
  REQUIRE(ready_hint->hint == TaskCreationHint::READY);

  auto all = concat_op.get_next_task_input_data();
  REQUIRE(all != nullptr);
  const auto& all_batches =
    dynamic_cast<const pipelineable_operator_data&>(*all).get_data_batches();
  REQUIRE(all_batches.size() == expected_ids.size());
  for (std::size_t i = 0; i < expected_ids.size(); ++i) {
    REQUIRE(all_batches[i]->get_batch_id() == expected_ids[i]);
  }

  REQUIRE(concat_op.get_next_task_input_data() == nullptr);
}

TEST_CASE("sirius_physical_concat pulls from a later partition when earlier ones are not ready",
          "[physical_concat]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);

  constexpr uint64_t threshold = 1024;  // 1 KB

  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    false,
    threshold);
  concat_op.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(2)));

  auto repo   = std::make_unique<cucascade::shared_data_repository>();
  auto source = create_unfinished_source_pipeline();
  attach_concat_port(concat_op, *repo, source.pipeline);

  // Partition 0 holds a lone under-threshold batch: no group is ready there.
  auto p0_batch    = make_int32_batch(*space, 100);
  const auto p0_id = p0_batch->get_batch_id();
  repo->add_data_batch(std::move(p0_batch), 0);

  // Partition 1 holds three 400-byte batches: the third crosses the threshold, so the first two
  // form a ready group.
  std::vector<uint64_t> p1_ids;
  for (int i = 0; i < 3; ++i) {
    auto batch = make_int32_batch(*space, 100);
    p1_ids.push_back(batch->get_batch_id());
    repo->add_data_batch(std::move(batch), 1);
  }

  auto ready_hint = concat_op.get_next_task_hint();
  REQUIRE(ready_hint.has_value());
  REQUIRE(ready_hint->hint == TaskCreationHint::READY);
  REQUIRE(ready_hint->producer == &concat_op);

  // The pull must skip the not-ready partition 0 and release partition 1's group.
  auto group = concat_op.get_next_task_input_data();
  REQUIRE(group != nullptr);
  const auto& group_data = dynamic_cast<const partitioned_operator_data&>(*group);
  REQUIRE(group_data.get_partition_idx() == std::optional<std::size_t>{1});
  const auto& group_batches = group_data.get_data_batches();
  REQUIRE(group_batches.size() == 2);
  REQUIRE(group_batches[0]->get_batch_id() == p1_ids[0]);
  REQUIRE(group_batches[1]->get_batch_id() == p1_ids[1]);

  // Both partitions now hold under-threshold tails: nothing further until the source finishes.
  REQUIRE(concat_op.get_next_task_input_data() == nullptr);
  REQUIRE(repo->get_batch_ids(0) == std::vector<uint64_t>{p0_id});
  REQUIRE(repo->get_batch_ids(1) == std::vector<uint64_t>{p1_ids[2]});

  // Pipeline finish flushes the tails in partition order.
  source.pipeline->set_finished(true);
  auto tail0 = concat_op.get_next_task_input_data();
  REQUIRE(tail0 != nullptr);
  REQUIRE(dynamic_cast<const partitioned_operator_data&>(*tail0).get_partition_idx() ==
          std::optional<std::size_t>{0});
  auto tail1 = concat_op.get_next_task_input_data();
  REQUIRE(tail1 != nullptr);
  REQUIRE(dynamic_cast<const partitioned_operator_data&>(*tail1).get_partition_idx() ==
          std::optional<std::size_t>{1});
  REQUIRE(concat_op.get_next_task_input_data() == nullptr);
}

TEST_CASE("sirius_physical_concat keeps a batch exactly at the threshold in its group",
          "[physical_concat]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);

  // Size the threshold to exactly match one batch: the strict '>' comparison keeps that batch in
  // the accumulating group instead of overflowing on its own.
  auto exact_batch         = make_int32_batch(*space, 256);
  const auto exact_id      = exact_batch->get_batch_id();
  const uint64_t threshold = exact_batch->to_read_only().get_data()->get_size_in_bytes();

  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    false,
    threshold);
  concat_op.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));

  auto repo   = std::make_unique<cucascade::shared_data_repository>();
  auto source = create_unfinished_source_pipeline();
  attach_concat_port(concat_op, *repo, source.pipeline);
  repo->add_data_batch(std::move(exact_batch), 0);

  // Exactly at the threshold is not over it: the batch keeps accumulating.
  REQUIRE(concat_op.get_next_task_input_data() == nullptr);
  auto waiting_hint = concat_op.get_next_task_hint();
  REQUIRE(waiting_hint.has_value());
  REQUIRE(waiting_hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);

  // The next batch overflows the group, releasing the exact-threshold batch alone.
  auto follower          = make_int32_batch(*space, 100);
  const auto follower_id = follower->get_batch_id();
  repo->add_data_batch(std::move(follower), 0);

  auto ready_hint = concat_op.get_next_task_hint();
  REQUIRE(ready_hint.has_value());
  REQUIRE(ready_hint->hint == TaskCreationHint::READY);

  auto group = concat_op.get_next_task_input_data();
  REQUIRE(group != nullptr);
  const auto& group_batches =
    dynamic_cast<const pipelineable_operator_data&>(*group).get_data_batches();
  REQUIRE(group_batches.size() == 1);
  REQUIRE(group_batches[0]->get_batch_id() == exact_id);
  REQUIRE(repo->get_batch_ids(0) == std::vector<uint64_t>{follower_id});
}

//===----------------------------------------------------------------------===//
// 3. Constructor tests
//===----------------------------------------------------------------------===//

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
  sirius_physical_partition build_partition(
    make_types(), 4, sirius::test::operator_utils::hash_partition_spec(*fixture.hash_join, true));
  sirius_physical_partition probe_partition(
    make_types(), 9, sirius::test::operator_utils::hash_partition_spec(*fixture.hash_join, false));
  // These partitions hang off the join by pointer, not as children, so create_test_hash_join's
  // numbering does not reach them. Number them past the join tree's ids.
  size_t partition_next_id = 100;
  number_operator_tree(build_partition, partition_next_id);
  number_operator_tree(probe_partition, partition_next_id);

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
  bind_partition_inputs(*fixture.hash_join, build_partition, probe_partition, nullptr, true);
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

TEST_CASE("sibling partitions install one placement on the join and both CONCATs",
          "[physical_partition]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);

  auto build_batch =
    make_numeric_batch<int32_t>(*space, std::vector<int32_t>(4, 1), cudf::type_id::INT32);
  auto probe_batch =
    make_numeric_batch<int32_t>(*space, std::vector<int32_t>(9, 1), cudf::type_id::INT32);
  auto const probe_bytes = probe_batch->to_read_only().get_data()->get_size_in_bytes();

  // A right join sized by its probe side into two partitions (as in the test above).
  auto fixture = create_test_hash_join(
    duckdb::JoinType::RIGHT, {duckdb::LogicalType::INTEGER}, /*partition_size=*/probe_bytes - 1);
  fixture.hash_join->set_active_gpu_ids({space->get_device_id()});
  auto make_types = [] {
    return sirius::from_duckdb_vec(
      duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});
  };
  sirius_physical_partition build_partition(
    make_types(), 4, sirius::test::operator_utils::hash_partition_spec(*fixture.hash_join, true));
  sirius_physical_partition probe_partition(
    make_types(), 9, sirius::test::operator_utils::hash_partition_spec(*fixture.hash_join, false));
  sirius_physical_concat build_concat(make_types(), 4, false);
  sirius_physical_concat probe_concat(make_types(), 9, true);
  size_t next_id = 100;
  number_operator_tree(build_partition, next_id);
  number_operator_tree(probe_partition, next_id);
  number_operator_tree(build_concat, next_id);
  number_operator_tree(probe_concat, next_id);
  build_partition.add_next_port_after_sink({&build_concat, "input"});
  probe_partition.add_next_port_after_sink({&probe_concat, "input"});

  cucascade::shared_data_repository build_repo;
  cucascade::shared_data_repository probe_repo;
  cucascade::shared_data_repository join_build_repo;
  cucascade::shared_data_repository join_default_repo;
  build_repo.add_data_batch(std::move(build_batch), 0);
  probe_repo.add_data_batch(std::move(probe_batch), 0);
  auto attach_port = [](sirius_physical_operator& op,
                        std::string_view port_id,
                        cucascade::shared_data_repository& repo) {
    auto port          = std::make_unique<sirius_physical_operator::port>();
    port->type         = MemoryBarrierType::FULL;
    port->repo         = &repo;
    port->src_pipeline = nullptr;
    op.add_port(port_id, std::move(port));
  };
  attach_port(build_partition, "default", build_repo);
  attach_port(probe_partition, "default", probe_repo);
  attach_port(*fixture.hash_join, "build", join_build_repo);
  attach_port(*fixture.hash_join, "default", join_default_repo);

  REQUIRE_THROWS_AS(fixture.hash_join->placement(), sirius::internal_exception);
  bind_partition_inputs(*fixture.hash_join, build_partition, probe_partition, &build_concat, true);
  REQUIRE(build_partition.get_next_task_input_data() != nullptr);

  auto const placement = fixture.hash_join->placement();
  REQUIRE(placement != nullptr);
  CHECK(*placement == partition_placement::round_robin(2, {space->get_device_id()}));
  // Every emitter of this exchange shares the one object the join chose.
  CHECK(build_concat.placement() == placement);
  CHECK(probe_concat.placement() == placement);

  // The CONCAT stamps the partition's device on what it emits.
  cucascade::shared_data_repository concat_repo;
  concat_repo.set_num_partitions(2);
  concat_repo.add_data_batch(make_int32_batch(*space, 4), 1);
  build_concat.set_concat_all(true);
  attach_concat_port(build_concat, concat_repo);
  auto concat_input = build_concat.get_next_task_input_data();
  REQUIRE(concat_input != nullptr);
  auto const& partitioned = dynamic_cast<const partitioned_operator_data&>(*concat_input);
  CHECK(partitioned.get_partition_idx() == std::optional<std::size_t>{1});
  CHECK(partitioned.get_preferred_device_id() == std::optional<int>{space->get_device_id()});
}

TEST_CASE("an empty sizing side installs a single-partition placement", "[physical_partition]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);

  auto fixture = create_test_hash_join(duckdb::JoinType::INNER, {duckdb::LogicalType::INTEGER});
  fixture.hash_join->set_active_gpu_ids({space->get_device_id()});
  auto make_types = [] {
    return sirius::from_duckdb_vec(
      duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});
  };
  // The build side drives sizing; its producer finishes without delivering anything.
  sirius_physical_partition build_partition(
    make_types(), 4, sirius::test::operator_utils::hash_partition_spec(*fixture.hash_join, true));
  sirius_physical_partition probe_partition(
    make_types(), 9, sirius::test::operator_utils::hash_partition_spec(*fixture.hash_join, false));
  sirius_physical_concat probe_concat(make_types(), 9, false);
  size_t next_id = 100;
  number_operator_tree(build_partition, next_id);
  number_operator_tree(probe_partition, next_id);
  number_operator_tree(probe_concat, next_id);
  probe_partition.add_next_port_after_sink({&probe_concat, "input"});

  auto finished_build_source = create_unfinished_source_pipeline();
  finished_build_source.pipeline->set_finished(true);
  cucascade::shared_data_repository build_repo;
  cucascade::shared_data_repository probe_repo;
  auto build_port          = std::make_unique<sirius_physical_operator::port>();
  build_port->type         = MemoryBarrierType::FULL;
  build_port->repo         = &build_repo;
  build_port->src_pipeline = finished_build_source.pipeline;
  build_partition.add_port("default", std::move(build_port));
  auto probe_port          = std::make_unique<sirius_physical_operator::port>();
  probe_port->type         = MemoryBarrierType::FULL;
  probe_port->repo         = &probe_repo;
  probe_port->src_pipeline = nullptr;
  probe_partition.add_port("default", std::move(probe_port));

  // The waiting probe side elects one partition without asking the join (a zero-byte build would
  // otherwise pick BUILD_PROBE, which cannot run without a build batch).
  bind_partition_inputs(*fixture.hash_join, build_partition, probe_partition, nullptr);
  CHECK_FALSE(probe_partition.get_next_task_hint().has_value());
  auto const placement = fixture.hash_join->placement();
  REQUIRE(placement != nullptr);
  CHECK(*placement == partition_placement::unpinned(1));
  CHECK(probe_concat.placement() == placement);
  CHECK_FALSE(fixture.hash_join->is_build_probe_mode());

  // The surviving side's CONCAT retains its partition index without forcing a GPU.
  cucascade::shared_data_repository concat_repo;
  concat_repo.add_data_batch(make_int32_batch(*space, 4), 0);
  probe_concat.set_concat_all(true);
  attach_concat_port(probe_concat, concat_repo);
  auto concat_input = probe_concat.get_next_task_input_data();
  REQUIRE(concat_input != nullptr);
  auto const& partitioned = dynamic_cast<const partitioned_operator_data&>(*concat_input);
  CHECK(partitioned.get_partition_idx() == std::optional<std::size_t>{0});
  CHECK_FALSE(partitioned.get_preferred_device_id().has_value());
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
    false,
    threshold);

  // Set up a port with a data repository containing many batches across partitions
  auto repo = std::make_unique<cucascade::shared_data_repository>();

  constexpr int num_batches_per_partition = 20;
  constexpr int num_partitions            = 5;
  concat_op.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(num_partitions)));
  constexpr std::size_t rows_per_batch = 500;
  int total_batches                    = num_batches_per_partition * num_partitions;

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

  // Streams must outlive both input and output buffers, which retain their deallocation stream.
  std::vector<std::unique_ptr<rmm::cuda_stream>> streams;
  for (int t = 0; t < num_threads; ++t) {
    streams.push_back(std::make_unique<rmm::cuda_stream>());
  }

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
        false);
      concat_op.set_placement(
        std::make_shared<const partition_placement>(partition_placement::unpinned(1)));

      ::cuda::stream_ref stream(streams[thread_id]->value());

      cucascade::shared_data_repository repo;
      auto input = claim_concat_input(concat_op, repo, thread_inputs[thread_id], 0);
      input->prepare_for_processing(space, stream);
      auto outputs = concat_op.execute(*input, stream);

      // Synchronize the stream before accessing results
      streams[thread_id]->synchronize();

      thread_outputs[thread_id] =
        dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches();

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

TEST_CASE(
  "complete CONCAT publishes one ordered batch per nonempty partition under concurrent claims",
  "[physical_concat]")
{
  auto* space = get_shared_mem_space();
  auto const types =
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});
  sirius_physical_concat concat(types, 0, true, 1);
  sirius_physical_concat receiver(types, 0, true);
  concat.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(6)));
  cucascade::shared_data_repository input_repo;
  cucascade::shared_data_repository output_repo;
  input_repo.set_num_partitions(6);
  output_repo.set_num_partitions(6);
  sirius::op::test_physical_operator producer(SiriusPhysicalOperatorType::PROJECTION, types, 0);
  auto source = std::make_shared<sirius::pipeline::sirius_pipeline>(
    sirius::pipeline::pipeline_build_context{nullptr});
  sirius::pipeline::sirius_pipeline_build_state build_state;
  build_state.set_pipeline_source(*source, producer);
  build_state.set_pipeline_sink(*source, &producer, 0);
  build_state.add_pipeline_operator(*source, producer);
  source->mark_task_created();
  source->mark_task_created();
  auto port          = std::make_unique<sirius_physical_operator::port>();
  port->type         = MemoryBarrierType::FULL;
  port->repo         = &input_repo;
  port->src_pipeline = source;
  concat.add_port("input", std::move(port));
  attach_concat_port(receiver, output_repo);
  concat.add_next_port_after_sink({&receiver, "input"});
  auto singleton = make_numeric_batch<int32_t>(*space, {91, 92}, cudf::type_id::INT32);
  input_repo.add_data_batch(singleton, 4);
  input_repo.add_data_batch(make_numeric_batch<int32_t>(*space, {3, 1}, cudf::type_id::INT32), 1);
  source->mark_task_completed();
  source->update_pipeline_status(false);
  CHECK_FALSE(source->is_pipeline_finished());
  // Even an oversized ready-looking group cannot escape while publication is outstanding.
  CHECK(concat.get_next_task_input_data() == nullptr);
  input_repo.add_data_batch(make_numeric_batch<int32_t>(*space, {7, 7, 2}, cudf::type_id::INT32),
                            1);
  CHECK(concat.get_next_task_input_data() == nullptr);
  source->mark_task_completed();
  source->update_pipeline_status(false);
  REQUIRE(source->is_pipeline_finished());
  REQUIRE(concat.get_next_task_hint()->hint == TaskCreationHint::READY);

  std::mutex results_mutex;
  std::vector<std::unique_ptr<operator_data>> claims;
  std::vector<std::thread> claimers;
  for (int i = 0; i < 4; ++i) {
    claimers.emplace_back([&] {
      while (auto data = concat.get_next_task_input_data()) {
        std::lock_guard guard(results_mutex);
        claims.push_back(std::move(data));
      }
    });
  }
  for (auto& thread : claimers) {
    thread.join();
  }
  REQUIRE(claims.size() == 2);
  CHECK(input_repo.total_size() == 0);
  for (auto const& claim : claims) {
    claim->prepare_for_processing(space, default_stream());
    auto output = concat.execute(*claim, default_stream());
    concat.sink(*output, default_stream());
  }
  CHECK(output_repo.total_size() == 2);
  for (std::size_t idx : {0UL, 2UL, 3UL, 5UL}) {
    CHECK(output_repo.size(idx) == 0);
  }
  REQUIRE(output_repo.size(1) == 1);
  REQUIRE(output_repo.size(4) == 1);
  auto const merged = output_repo.get_data_batch_by_id(output_repo.get_batch_ids(1).front(), 1);
  auto const ro     = merged->to_read_only();
  CHECK(copy_column_to_host<int32_t>(sirius::get_cudf_table_view(ro).column(0)) ==
        std::vector<int32_t>{3, 1, 7, 7, 2});
  CHECK(output_repo.get_data_batch_by_id(output_repo.get_batch_ids(4).front(), 4) == singleton);
  CHECK_FALSE(concat.get_next_task_hint().has_value());
}

TEST_CASE("CONCAT rejects changing grouping after any input claim", "[physical_concat]")
{
  auto* space = get_shared_mem_space();
  auto const types =
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});
  sirius_physical_concat concat(types, 0, false, 1);
  concat.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));
  cucascade::shared_data_repository repo;
  attach_concat_port(concat, repo);
  // An unsuccessful claim leaves configuration open.
  CHECK(concat.get_next_task_input_data() == nullptr);
  REQUIRE_NOTHROW(concat.set_concat_all(true));
  REQUIRE_NOTHROW(concat.set_concat_all(false));
  repo.add_data_batch(make_int32_batch(*space, 4), 0);
  repo.add_data_batch(make_int32_batch(*space, 4), 0);
  REQUIRE(concat.get_next_task_input_data() != nullptr);
  CHECK(repo.size(0) == 1);
  CHECK_THROWS_AS(concat.set_concat_all(true), std::logic_error);
  CHECK_NOTHROW(concat.set_concat_all(false));
}

TEST_CASE("either partition sibling fixes runtime CONCAT requirements before publishing",
          "[physical_partition][physical_concat]")
{
  bool const probe_initiates = GENERATE(false, true);
  bool const mixed_filter    = GENERATE(false, true);
  auto* space                = get_shared_mem_space();
  auto fixture               = create_test_hash_join(duckdb::JoinType::INNER,
                                                     {duckdb::LogicalType::INTEGER},
                                       sirius::config::DEFAULT_HASH_PARTITION_BYTES,
                                       mixed_filter);
  fixture.hash_join->set_active_gpu_ids({space->get_device_id()});
  auto const types =
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});
  sirius_physical_partition build(
    types, 4, sirius::test::operator_utils::hash_partition_spec(*fixture.hash_join, true));
  sirius_physical_partition probe(
    types, 9, sirius::test::operator_utils::hash_partition_spec(*fixture.hash_join, false));
  sirius_physical_concat build_concat(types, 4, false, 1);
  sirius_physical_concat probe_concat(types, 9, false, 1);
  build.add_next_port_after_sink({&build_concat, "input"});
  probe.add_next_port_after_sink({&probe_concat, "input"});
  cucascade::shared_data_repository build_repo;
  cucascade::shared_data_repository probe_repo;
  auto attach = [](sirius_physical_operator& op, cucascade::shared_data_repository& repo) {
    auto port  = std::make_unique<sirius_physical_operator::port>();
    port->type = MemoryBarrierType::FULL;
    port->repo = &repo;
    op.add_port("default", std::move(port));
  };
  attach(build, build_repo);
  attach(probe, probe_repo);
  build_repo.add_data_batch(make_int32_batch(*space, 4), 0);
  probe_repo.add_data_batch(make_int32_batch(*space, 9), 0);
  size_t id = 100;
  number_operator_tree(build, id);
  number_operator_tree(probe, id);
  bind_partition_inputs(*fixture.hash_join, build, probe, &build_concat);
  auto& first = probe_initiates ? probe : build;
  REQUIRE(first.get_next_task_input_data() != nullptr);
  CHECK(fixture.hash_join->is_build_probe_mode() == !mixed_filter);

  // Model fragmented partition publication after negotiation, before producer completion.
  cucascade::shared_data_repository concat_repo;
  auto producer = create_unfinished_source_pipeline();
  attach_concat_port(build_concat, concat_repo, producer.pipeline);
  concat_repo.add_data_batch(make_int32_batch(*space, 2), 0);
  concat_repo.add_data_batch(make_int32_batch(*space, 2), 0);
  CHECK(build_concat.get_next_task_input_data() == nullptr);
  producer.pipeline->set_finished(true);
  auto claim = build_concat.get_next_task_input_data();
  REQUIRE(claim != nullptr);
  CHECK(dynamic_cast<pipelineable_operator_data&>(*claim).get_data_batches().size() == 2);
  CHECK(concat_repo.total_size() == 0);
}

TEST_CASE("complete CONCAT uses normal cross-device input preparation",
          "[physical_concat][multi_gpu]")
{
  if (!sirius::test::has_gpus(2)) {
    SUCCEED("requires two GPUs");
    return;
  }
  auto manager = sirius::test::operator_utils::initialize_memory_manager(2);
  auto* source = manager->get_memory_space(Tier::GPU, 0);
  auto* target = manager->get_memory_space(Tier::GPU, 1);
  std::vector<std::shared_ptr<data_batch>> batches;
  {
    rmm::cuda_set_device_raii device(rmm::cuda_device_id{0});
    batches.push_back(make_numeric_batch<int32_t>(*source, {4, 2}, cudf::type_id::INT32));
  }
  rmm::cuda_set_device_raii device(rmm::cuda_device_id{1});
  batches.push_back(make_numeric_batch<int32_t>(*target, {8, 1}, cudf::type_id::INT32));
  auto const types =
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});
  sirius_physical_concat concat(types, 0, true);
  concat.set_placement(
    std::make_shared<const partition_placement>(partition_placement::round_robin(3, {1})));
  cucascade::shared_data_repository repo;
  auto input = claim_concat_input(concat, repo, std::move(batches), 2);
  input->prepare_for_processing(target, default_stream());
  auto output         = concat.execute(*input, default_stream());
  auto const& indexed = dynamic_cast<partitioned_operator_data const&>(*output);
  CHECK(indexed.get_partition_idx() == 2);
  REQUIRE(indexed.get_data_batches().size() == 1);
  auto const ro = indexed.get_data_batches()[0]->to_read_only();
  CHECK(ro.get_memory_space() == target);
  CHECK(copy_column_to_host<int32_t>(sirius::get_cudf_table_view(ro).column(0)) ==
        std::vector<int32_t>{4, 2, 8, 1});
}

TEST_CASE("complete CONCAT checks known row counts before claiming or transferring input",
          "[physical_concat]")
{
  bool const overflow = GENERATE(false, true);
  auto const types =
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});
  sirius_physical_concat concat(types, 0, true);
  concat.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(3)));
  cucascade::shared_data_repository repo;
  std::vector<std::shared_ptr<data_batch>> batches;
  // Neither case may execute against these metadata-only payloads.
  auto const first_rows = std::numeric_limits<cudf::size_type>::max() - (overflow ? 0 : 1);
  for (auto const rows : {first_rows, cudf::size_type{1}}) {
    batches.push_back(make_host_metadata_batch(rows));
  }
  attach_concat_port(concat, repo);
  for (auto const& batch : batches) {
    repo.add_data_batch(batch, 2);
  }
  if (overflow) {
    CHECK_THROWS_AS(concat.get_next_task_input_data(), std::overflow_error);
    CHECK(repo.total_size() == batches.size());
    CHECK_NOTHROW(concat.set_concat_all(false));
  } else {
    auto input = concat.get_next_task_input_data();
    REQUIRE(input != nullptr);
    CHECK(repo.total_size() == 0);
    CHECK(dynamic_cast<pipelineable_operator_data&>(*input).get_data_batches() == batches);
    CHECK_THROWS_AS(concat.set_concat_all(false), std::logic_error);
  }
  for (auto const& batch : batches) {
    CHECK(batch->to_read_only().get_memory_space()->get_tier() == Tier::HOST);
  }
}

TEST_CASE("bounded CONCAT hints and claims split groups at the row-count limit",
          "[physical_concat]")
{
  auto const types =
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});
  sirius_physical_concat concat(types, 0, false, std::numeric_limits<uint64_t>::max());
  concat.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));
  cucascade::shared_data_repository repo;
  auto producer = create_unfinished_source_pipeline();
  attach_concat_port(concat, repo, producer.pipeline);
  auto first  = make_host_metadata_batch(std::numeric_limits<cudf::size_type>::max() - 1);
  auto second = make_host_metadata_batch(1);
  auto tail   = make_host_metadata_batch(1);
  repo.add_data_batch(first, 0);
  repo.add_data_batch(second, 0);
  CHECK(concat.get_next_task_input_data() == nullptr);
  repo.add_data_batch(tail, 0);
  auto hint = concat.get_next_task_hint();
  REQUIRE(hint.has_value());
  CHECK(hint->hint == TaskCreationHint::READY);
  auto input = concat.get_next_task_input_data();
  REQUIRE(input != nullptr);
  CHECK(dynamic_cast<pipelineable_operator_data&>(*input).get_data_batches() ==
        std::vector<std::shared_ptr<data_batch>>{first, second});
  CHECK(repo.total_size() == 1);
  CHECK(concat.get_next_task_input_data() == nullptr);
  producer.pipeline->set_finished(true);
  auto final_input = concat.get_next_task_input_data();
  REQUIRE(final_input != nullptr);
  CHECK(dynamic_cast<pipelineable_operator_data&>(*final_input).get_data_batches() ==
        std::vector<std::shared_ptr<data_batch>>{tail});
}

TEST_CASE("CONCAT execute validates row counts on plain partitioned input", "[physical_concat]")
{
  bool const overflow = GENERATE(false, true);
  auto* space         = get_shared_mem_space();
  auto const types =
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});
  sirius_physical_concat concat(types, 0, true);
  concat.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));
  auto owner         = make_int32_batch(*space, 1);
  auto const ro      = owner->to_read_only();
  auto const pointer = sirius::get_cudf_table_view(ro).column(0).data<int32_t>();
  cudf::column_view column(cudf::data_type{cudf::type_id::INT32},
                           std::numeric_limits<cudf::size_type>::max(),
                           pointer,
                           nullptr,
                           0);
  auto repr = std::make_unique<cucascade::gpu_table_representation>(
    cudf::table_view{{column}}, owner, sizeof(int32_t), *space, default_stream());
  auto large = data_batch::make(sirius::get_next_batch_id(), std::move(repr));
  std::vector<std::shared_ptr<data_batch>> batches{large};
  if (overflow) { batches.push_back(make_int32_batch(*space, 1)); }
  auto input = unpinned_partition(std::move(batches), 0);
  // Synthetic large views must never be read: only singleton forwarding or early rejection
  // may run. These calls intentionally bypass the CONCAT claim and preparation hooks.
  if (overflow) {
    CHECK_THROWS_AS(concat.execute(input, default_stream()), std::overflow_error);
  } else {
    auto output = concat.execute(input, default_stream());
    CHECK(dynamic_cast<partitioned_operator_data&>(*output).get_data_batches() ==
          std::vector<std::shared_ptr<data_batch>>{large});
  }
}

TEST_CASE("CONCAT execute rejects inputs from different memory spaces", "[physical_concat]")
{
  auto const types =
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});
  sirius_physical_concat concat(types, 0, true);
  concat.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));
  auto input = unpinned_partition(
    {make_int32_batch(*get_shared_mem_space(), 1), make_host_metadata_batch(1)}, 0);
  CHECK_THROWS_WITH(concat.execute(input, default_stream()),
                    "CONCAT input was not prepared on one memory space");
}

TEST_CASE("CONCAT can claim input without row-count metadata", "[physical_concat]")
{
  bool const concat_all = GENERATE(false, true);
  auto known            = make_host_metadata_batch(std::numeric_limits<cudf::size_type>::max());
  auto* host            = known->to_read_only().get_memory_space();
  // Packed representations expose bytes but no row count. Metadata-only input must not be
  // uploaded: selection may claim it, leaving exact validation to execute after decoding.
  auto table = std::make_unique<cucascade::memory::host_table_packed_allocation>(
    nullptr, std::make_unique<std::vector<uint8_t>>(), sizeof(int32_t));
  auto repr = std::make_unique<cucascade::host_data_packed_representation>(std::move(table), host);
  auto unknown = data_batch::make(sirius::get_next_batch_id(), std::move(repr));
  auto const types =
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});
  sirius_physical_concat concat(types, 0, concat_all);
  concat.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));
  cucascade::shared_data_repository repo;
  auto input = claim_concat_input(concat, repo, {known, unknown}, 0);
  CHECK(dynamic_cast<partitioned_operator_data&>(*input).get_data_batches() ==
        std::vector<std::shared_ptr<data_batch>>{known, unknown});
  CHECK(unknown->to_read_only().get_memory_space() == host);
}

TEST_CASE("partitioned input replacement preserves partition and device metadata",
          "[physical_concat][operator_data]")
{
  bool const indexed = GENERATE(false, true);
  bool const pinned  = GENERATE(false, true);
  auto original      = make_host_metadata_batch(3);
  auto replacement   = make_host_metadata_batch(3);
  std::unique_ptr<partitioned_operator_data> input;
  if (indexed) {
    auto layout =
      pinned ? partition_placement::round_robin(4, {2, 5}) : partition_placement::unpinned(4);
    input = std::make_unique<partitioned_operator_data>(
      std::vector<std::shared_ptr<data_batch>>{original}, 3, layout);
  } else {
    input = std::make_unique<partitioned_operator_data>(
      std::vector<std::shared_ptr<data_batch>>{original});
    if (pinned) { input->set_preferred_device_id(5); }
  }
  auto rebuilt      = input->with_batches_preserving_rows({replacement});
  auto* partitioned = dynamic_cast<partitioned_operator_data*>(rebuilt.get());
  REQUIRE(partitioned != nullptr);
  CHECK(partitioned->get_partition_idx() == input->get_partition_idx());
  CHECK(partitioned->get_preferred_device_id() == input->get_preferred_device_id());
  CHECK(partitioned->get_data_batches() == std::vector<std::shared_ptr<data_batch>>{replacement});
  CHECK(input->get_data_batches() == std::vector<std::shared_ptr<data_batch>>{original});
}

TEST_CASE("sirius_physical_concat counts compressed batches at their decoded size",
          "[physical_concat]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space != nullptr);

  constexpr uint64_t threshold = 1024;

  sirius_physical_concat concat_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000,
    false,
    threshold);
  concat_op.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));

  auto repo   = std::make_unique<cucascade::shared_data_repository>();
  auto source = create_unfinished_source_pipeline();
  attach_concat_port(concat_op, *repo, source.pipeline);

  // Two batches stored at 100 bytes that decode to 800 each: together they exceed the
  // threshold once decoded, so the first forms a group even though the source still runs.
  for (int i = 0; i < 2; ++i) {
    repo->add_data_batch(
      data_batch::make(sirius::get_next_batch_id(),
                       std::make_unique<compressed_size_representation>(*space, 100, 800)),
      0);
  }

  auto hint = concat_op.get_next_task_hint();
  REQUIRE(hint.has_value());
  CHECK(hint->hint == TaskCreationHint::READY);
}

namespace {

std::shared_ptr<data_batch> make_tracked_int32_concat_batch(memory_space& space,
                                                            ::cuda::stream_ref stream,
                                                            std::vector<std::int32_t> const& values,
                                                            std::vector<bool> const& validity = {})
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(sirius::test::make_bulk_column(cudf::data_type{cudf::type_id::INT32},
                                                   values,
                                                   validity,
                                                   stream,
                                                   space.get_default_allocator()));
  cudf::table table(std::move(columns));
  auto batch = sirius::copy_partition_data_batch(table.view(), space, stream, {});
  stream.sync();
  REQUIRE(batch->to_read_only()
            .get_data()
            ->cast<gpu_table_representation>()
            .owns_default_allocator_copy());
  return batch;
}

}  // namespace

TEST_CASE("CONCAT merges validity across input mask words", "[physical_concat][concat_memory]")
{
  auto const extra_batches = GENERATE(0, 15);
  auto manager             = initialize_memory_manager(1, {.per_stream_tracking = false});
  auto& space              = *manager->get_memory_space(Tier::GPU, 0);
  rmm::cuda_set_device_raii const device{rmm::cuda_device_id{space.get_device_id()}};
  rmm::cuda_stream const stream;
  sirius_physical_concat concat(sirius::from_duckdb_vec({LogicalType::INTEGER}), 0, true);
  concat.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));
  shared_data_repository repo;

  // After the 3-row batch, the second output word spans rows 29 through 60 of the masked input.
  std::vector<bool> second_validity(65, true);
  second_validity[31] = false;
  second_validity[63] = false;
  std::vector<std::shared_ptr<data_batch>> inputs{
    make_tracked_int32_concat_batch(space, stream, {1, 2, 3}),
    make_tracked_int32_concat_batch(
      space, stream, std::vector<std::int32_t>(65, 4), second_validity)};
  for (int i = 0; i < extra_batches; ++i) {
    inputs.push_back(make_tracked_int32_concat_batch(space, stream, {i + 5}));
  }
  auto input = claim_concat_input(concat, repo, std::move(inputs), 0);

  // The values use 512 aligned bytes and the mask uses another 256 in both cases.
  REQUIRE(input->processing_peak_memory_estimate(&space) == 768);
  input->prepare_for_processing(&space, stream);
  auto output = concat.execute(*input, stream);
  stream.synchronize();
  auto const batches = dynamic_cast<pipelineable_operator_data&>(*output).get_read_only_batches();
  REQUIRE(batches.size() == 1);
  auto const view = sirius::get_cudf_table_view(batches.front());
  REQUIRE(view.num_columns() == 1);
  auto const column = view.column(0);
  CHECK(column.null_count() == 2);
  std::vector<bool> expected_validity(3, true);
  expected_validity.insert(expected_validity.end(), second_validity.begin(), second_validity.end());
  expected_validity.insert(expected_validity.end(), static_cast<std::size_t>(extra_batches), true);
  REQUIRE(copy_validity_to_host(column) == expected_validity);
  auto expected_values = std::vector<std::int32_t>{1, 2, 3};
  expected_values.insert(expected_values.end(), 65, 4);
  for (int i = 0; i < extra_batches; ++i) {
    expected_values.push_back(i + 5);
  }
  auto const values = copy_column_to_host<std::int32_t>(column);
  REQUIRE(values.size() == expected_values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (expected_validity[i]) { CHECK(values[i] == expected_values[i]); }
  }
}

TEST_CASE("CONCAT preserves shared tracked partition input", "[physical_concat][concat_memory]")
{
  auto const subscribed = GENERATE(false, true);
  CAPTURE(subscribed);
  auto manager = initialize_memory_manager(1, {.per_stream_tracking = false});
  auto& space  = *manager->get_memory_space(Tier::GPU, 0);
  rmm::cuda_set_device_raii const device{rmm::cuda_device_id{space.get_device_id()}};
  rmm::cuda_stream const stream;
  sirius_physical_concat concat(sirius::from_duckdb_vec({LogicalType::INTEGER}), 0, true);
  concat.set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));
  shared_data_repository repo;

  auto first            = make_tracked_int32_concat_batch(space, stream, {1, 2});
  auto const weak_first = std::weak_ptr{first};
  std::vector<std::shared_ptr<data_batch>> sources{
    first, make_tracked_int32_concat_batch(space, stream, {3, 4})};
  if (subscribed) {
    first->subscribe();
    first.reset();  // Leave the subscription as the only reason to avoid destructive CONCAT.
  }
  auto input             = claim_concat_input(concat, repo, std::move(sources), 0);
  auto const unsubscribe = absl::Cleanup([&] {
    if (subscribed) {
      if (auto batch = weak_first.lock()) { batch->unsubscribe(); }
    }
  });
  REQUIRE_FALSE(input->processing_peak_memory_estimate(&space));
  input->prepare_for_processing(&space, stream);
  auto output = concat.execute(*input, stream);
  stream.synchronize();

  auto const batches = dynamic_cast<pipelineable_operator_data&>(*output).get_read_only_batches();
  REQUIRE(batches.size() == 1);
  auto const merged = sirius::get_cudf_table_view(batches.front());
  REQUIRE(merged.num_columns() == 1);
  CHECK(copy_column_to_host<std::int32_t>(merged.column(0)) ==
        std::vector<std::int32_t>{1, 2, 3, 4});

  // Reacquire the original batch after releasing CONCAT's prepared read access.
  first = weak_first.lock();
  REQUIRE(first);
  input.reset();
  auto const reader   = first->to_read_only();
  auto const original = sirius::get_cudf_table_view(reader);
  REQUIRE(original.num_columns() == 1);
  REQUIRE(original.num_rows() == 2);
  CHECK(copy_column_to_host<std::int32_t>(original.column(0)) == std::vector<std::int32_t>{1, 2});
}
