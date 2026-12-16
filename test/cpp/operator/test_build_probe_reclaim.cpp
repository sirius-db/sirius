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

// A closed zero-batch probe reclaims unused builds without scheduling GPU work.

#include "data/sirius_converter_registry.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "operator_test_utils.hpp"
#include "utils/ambient_device_resource.hpp"
#include "utils/scoped_temp_directory.hpp"
#include "utils/test_physical_operator.hpp"

#include <rmm/device_buffer.hpp>

#include <catch.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_repository_manager.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/operator/logical_comparison_join.hpp>
#include <helper/type_conversions.hpp>
#include <op/sirius_physical_hash_join.hpp>
#include <pipeline/repository_wiring.hpp>
#include <pipeline/sirius_pipeline.hpp>

#include <algorithm>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string_view>
#include <vector>

using namespace sirius::op;
using namespace cucascade::memory;
using sirius::pipeline::materialize_repository_wiring;
using sirius::pipeline::repository_wiring;
using sirius::pipeline::sirius_pipeline;
using sirius::pipeline::sirius_pipeline_build_state;
using sirius::test::operator_utils::make_numeric_batch;

namespace {

// Model measured INTEGER build metadata; the execution fixtures keep their actual batches tiny.
partition_sizing_input measured_build_sizing(uint64_t bytes)
{
  auto const rows = bytes / sizeof(int32_t);
  return {.total_bytes          = bytes,
          .is_build_side        = true,
          .build_foldable       = true,
          .combined_total_bytes = bytes,
          .total_rows           = rows,
          .measured_rows        = rows,
          .resident_bytes       = bytes};
}

memory_space* get_shared_mem_space()
{
  static auto manager = sirius::test::operator_utils::initialize_memory_manager();
  return manager->get_memory_space(Tier::GPU, 0);
}

/// Pipeline stub whose finished-ness the test flips explicitly, standing in for a real upstream
/// pipeline that has (or has not) delivered its last batch.
class finished_stub_pipeline : public sirius_pipeline {
 public:
  using sirius_pipeline::sirius_pipeline;
  bool is_pipeline_finished() const override { return finished; }

  bool finished = false;
};

/**
 * @brief A hash join with fully wired build/probe ports on stub source pipelines.
 *
 * Left/probe child has types {INTEGER, INTEGER} (key + payload), right/build child has {INTEGER}
 * (key only); the single condition is left col[0] = right col[0]. `probe_op` is the probe source
 * pipeline's first operator — the producer a waiting hint must name.
 */
struct reclaim_join_harness {
  duckdb::unique_ptr<duckdb::LogicalComparisonJoin> logical_join;
  duckdb::unique_ptr<sirius_physical_hash_join> hash_join;

  sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  cucascade::shared_data_repository_manager repo_manager;
  std::vector<std::shared_ptr<sirius_pipeline>> pipelines;
  std::shared_ptr<finished_stub_pipeline> probe_src_pipeline;
  std::shared_ptr<finished_stub_pipeline> build_src_pipeline;
  std::shared_ptr<sirius_pipeline> dest_pipeline;
  test_physical_operator probe_sink, probe_op, build_sink, build_op, dest_sink;
};

std::unique_ptr<reclaim_join_harness> make_reclaim_join_harness(duckdb::JoinType join_type)
{
  auto h = std::make_unique<reclaim_join_harness>();

  h->logical_join = duckdb::make_uniq<duckdb::LogicalComparisonJoin>(join_type);
  if (join_type == duckdb::JoinType::MARK) {
    h->logical_join->types = {
      duckdb::LogicalType::INTEGER, duckdb::LogicalType::INTEGER, duckdb::LogicalType::BOOLEAN};
  } else if (join_type == duckdb::JoinType::SEMI || join_type == duckdb::JoinType::ANTI) {
    h->logical_join->types = {duckdb::LogicalType::INTEGER, duckdb::LogicalType::INTEGER};
  } else if (join_type == duckdb::JoinType::RIGHT_SEMI ||
             join_type == duckdb::JoinType::RIGHT_ANTI) {
    h->logical_join->types = {duckdb::LogicalType::INTEGER};
  } else {
    h->logical_join->types = {
      duckdb::LogicalType::INTEGER, duckdb::LogicalType::INTEGER, duckdb::LogicalType::INTEGER};
  }

  auto left_child = duckdb::make_uniq<test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER,
                                                                duckdb::LogicalType::INTEGER}),
    0);
  auto right_child = duckdb::make_uniq<test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    0);

  duckdb::vector<duckdb::JoinCondition> conditions;
  conditions.emplace_back(
    duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
    duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
    duckdb::ExpressionType::COMPARE_EQUAL);

  h->hash_join = duckdb::make_uniq<sirius_physical_hash_join>(
    *h->logical_join,
    std::move(left_child),
    std::move(right_child),
    sirius::wrap_join_conditions(std::move(conditions)),
    join_type,
    duckdb::vector<duckdb::idx_t>{},  // left_projection_map (empty = all)
    duckdb::vector<duckdb::idx_t>{},  // right_projection_map
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{}),  // delim_types
    1000);
  h->hash_join->set_active_gpu_ids({0});

  // Source pipelines with one operator each (the producer a waiting hint names), and a
  // destination pipeline whose first operator is the join, so materialize_repository_wiring
  // attaches the "default"/"build" ports (repository + src_pipeline) onto it.
  auto build_stub = [&](sirius_physical_operator* sink,
                        const std::vector<sirius_physical_operator*>& operators,
                        std::size_t pipeline_id) {
    auto pipeline = std::make_shared<finished_stub_pipeline>(h->build_ctx);
    sirius_pipeline_build_state build_state;
    build_state.set_pipeline_sink(*pipeline, sink, /*pipeline_idx=*/0);
    for (auto* op : operators) {
      build_state.add_pipeline_operator(*pipeline, *op);
    }
    pipeline->set_pipeline_id(pipeline_id);
    h->pipelines.push_back(pipeline);
    return pipeline;
  };
  h->probe_src_pipeline = build_stub(&h->probe_sink, {&h->probe_op}, 0);
  h->build_src_pipeline = build_stub(&h->build_sink, {&h->build_op}, 1);
  {
    auto pipeline = std::make_shared<sirius_pipeline>(h->build_ctx);
    sirius_pipeline_build_state build_state;
    build_state.set_pipeline_sink(*pipeline, &h->dest_sink, /*pipeline_idx=*/0);
    build_state.add_pipeline_operator(*pipeline, *h->hash_join);
    pipeline->set_pipeline_id(2);
    h->pipelines.push_back(pipeline);
    h->dest_pipeline = pipeline;
  }

  std::vector<repository_wiring> wirings = {
    {std::string_view{"default"},
     MemoryBarrierType::PARTIAL,
     &h->probe_sink,
     h->probe_src_pipeline,
     h->dest_pipeline},
    {std::string_view{"build"},
     MemoryBarrierType::FULL,
     &h->build_sink,
     h->build_src_pipeline,
     h->dest_pipeline},
  };
  sirius::pipeline::assign_operator_ids(h->pipelines);
  materialize_repository_wiring(wirings, h->repo_manager);

  return h;
}

void expect_reclaim_flow(
  reclaim_join_harness& h,
  std::optional<std::weak_ptr<cucascade::data_batch>> released_build = std::nullopt)
{
  CHECK_FALSE(h.hash_join->get_next_task_hint().has_value());
  CHECK(h.hash_join->get_next_task_input_data() == nullptr);
  CHECK(h.hash_join->all_ports_empty());
  if (released_build) { CHECK(released_build->expired()); }
  h.dest_pipeline->update_pipeline_status(false);
  CHECK(h.dest_pipeline->is_pipeline_finished());
  CHECK_FALSE(h.hash_join->get_next_task_hint().has_value());
}

// A build batch of @p rows distinct keys, up to 65,536 of them: INT32, the harness join's key
// type, or INT16, a narrower type the join restores to it.
std::shared_ptr<cucascade::data_batch> make_build_keys_batch(cucascade::memory::memory_space& space,
                                                             std::size_t rows,
                                                             bool narrow)
{
  if (!narrow) {
    std::vector<int32_t> keys(rows);
    std::iota(keys.begin(), keys.end(), 0);
    return make_numeric_batch<int32_t>(space, keys, cudf::type_id::INT32);
  }
  std::vector<int16_t> keys(rows);
  for (std::size_t i = 0; i < rows; ++i) {
    keys[i] = static_cast<int16_t>(static_cast<int32_t>(i) + std::numeric_limits<int16_t>::min());
  }
  return make_numeric_batch<int16_t>(space, keys, cudf::type_id::INT16);
}

}  // namespace

TEST_CASE("hash_join BUILD_PROBE reclaim - broadcast join with a zero-batch probe side",
          "[hash_join][build_probe_reclaim]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);
  auto h = make_reclaim_join_harness(duckdb::JoinType::INNER);

  // A small build on one GPU sizes as a single-partition broadcast BUILD_PROBE join.
  auto const strategy = h->hash_join->get_partition_strategy(measured_build_sizing(1024));
  REQUIRE(strategy.build_probe);
  h->hash_join->set_placement(std::make_shared<const partition_placement>(strategy.placement));
  REQUIRE(strategy.broadcast);
  REQUIRE(strategy.num_partitions == 1);

  h->hash_join->push_data_batch_partitioned(
    "build", make_numeric_batch<int32_t>(*space, {1, 2, 3}, cudf::type_id::INT32), 0);
  h->probe_src_pipeline->finished = true;
  h->build_src_pipeline->finished = true;

  expect_reclaim_flow(*h);
}

TEST_CASE("hash_join BUILD_PROBE reclaim - non-broadcast join with a zero-batch probe side",
          "[hash_join][build_probe_reclaim]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);
  auto h = make_reclaim_join_harness(duckdb::JoinType::INNER);

  // A build over the small-table threshold (16 MB/GPU) but under the hash-table budget sizes as
  // a single-partition non-broadcast BUILD_PROBE join.
  auto const strategy =
    h->hash_join->get_partition_strategy(measured_build_sizing(32ull * 1024 * 1024));
  REQUIRE(strategy.build_probe);
  h->hash_join->set_placement(std::make_shared<const partition_placement>(strategy.placement));
  REQUIRE_FALSE(strategy.broadcast);
  REQUIRE(strategy.num_partitions == 1);

  h->hash_join->push_data_batch_partitioned(
    "build", make_numeric_batch<int32_t>(*space, {1, 2, 3}, cudf::type_id::INT32), 0);
  h->probe_src_pipeline->finished = true;
  h->build_src_pipeline->finished = true;

  expect_reclaim_flow(*h);
}

TEST_CASE("hash_join BUILD_PROBE reclaim - all never-probed slots are discarded",
          "[hash_join][build_probe_reclaim]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);
  auto h = make_reclaim_join_harness(duckdb::JoinType::INNER);

  // Two GPUs and a small build: broadcast BUILD_PROBE with one replicated slot per GPU. With the
  // probe side finished and empty, both replicated build slots are discarded.
  h->hash_join->set_active_gpu_ids({0, 7});
  auto const strategy = h->hash_join->get_partition_strategy(measured_build_sizing(1024));
  REQUIRE(strategy.build_probe);
  h->hash_join->set_placement(std::make_shared<const partition_placement>(strategy.placement));
  REQUIRE(strategy.broadcast);
  REQUIRE(strategy.num_partitions == 2);

  for (std::size_t p = 0; p < 2; ++p) {
    h->hash_join->push_data_batch_partitioned(
      "build", make_numeric_batch<int32_t>(*space, {1, 2, 3}, cudf::type_id::INT32), p);
  }
  h->probe_src_pipeline->finished = true;
  h->build_src_pipeline->finished = true;

  expect_reclaim_flow(*h);
  // Both replicated build batches were freed by the reclaim sweep.
  CHECK(h->hash_join->get_port("build")->repo->size(1) == 0);
}

TEST_CASE("hash_join BUILD_PROBE reclaim - MARK join with a zero-batch probe side",
          "[hash_join][build_probe_reclaim]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);
  auto h = make_reclaim_join_harness(duckdb::JoinType::MARK);

  // A small foldable MARK build uses one BUILD_PROBE partition on a single GPU.
  auto const strategy = h->hash_join->get_partition_strategy(measured_build_sizing(1024));
  REQUIRE(strategy.build_probe);
  h->hash_join->set_placement(std::make_shared<const partition_placement>(strategy.placement));
  REQUIRE(strategy.num_partitions == 1);

  h->hash_join->push_data_batch_partitioned(
    "build", make_numeric_batch<int32_t>(*space, {1, 2, 3}, cudf::type_id::INT32), 0);
  h->probe_src_pipeline->finished = true;
  h->build_src_pipeline->finished = true;

  expect_reclaim_flow(*h);
}

TEST_CASE("hash_join BUILD_PROBE reclaim safely reclaims HOST and DISK builds without upgrading",
          "[hash_join][build_probe_reclaim]")
{
  auto const tier = GENERATE(Tier::HOST, Tier::DISK);
  sirius::test::scoped_temp_directory temporary;
  cucascade::memory::reservation_manager_configurator builder;
  builder.set_number_of_gpus(1)
    .set_gpu_usage_limit(std::size_t{256} << 20)
    .set_per_numa_region_capacity(std::size_t{64} << 20)
    .use_gpu_id_as_host_id()
    .set_disk_mounting_point(0, std::size_t{64} << 20, temporary.directory);
  sirius::memory::sirius_memory_reservation_manager manager(builder.build());
  sirius::test::operator_utils::ensure_converter_registry();
  auto* gpu  = manager.get_memory_space(Tier::GPU, 0);
  auto* host = manager.get_memory_space(Tier::HOST, 0);
  REQUIRE(gpu != nullptr);
  REQUIRE(host != nullptr);
  auto batch        = make_numeric_batch<int32_t>(*gpu, {1, 2, 3}, cudf::type_id::INT32);
  auto& registry    = sirius::converter_registry::get();
  auto const stream = gpu->acquire_stream();
  sirius::test::operator_utils::default_stream().sync();
  {
    auto mutable_batch = batch->to_mutable();
    mutable_batch.convert_to<cucascade::host_data_representation>(registry, host, stream);
    if (tier == Tier::DISK) {
      auto* disk = manager.get_memory_space(Tier::DISK, 0);
      REQUIRE(disk != nullptr);
      mutable_batch.convert_to<cucascade::disk_data_representation>(registry, disk, stream);
    }
  }
  REQUIRE(batch->to_read_only().get_current_tier() == tier);
  std::weak_ptr<cucascade::data_batch> lifetime = batch;
  auto h              = make_reclaim_join_harness(duckdb::JoinType::INNER);
  auto const strategy = h->hash_join->get_partition_strategy(measured_build_sizing(32ULL << 20));
  h->hash_join->set_placement(std::make_shared<const partition_placement>(strategy.placement));
  h->hash_join->push_data_batch_partitioned("build", std::move(batch), 0);
  h->probe_src_pipeline->finished = true;
  h->build_src_pipeline->finished = true;
  expect_reclaim_flow(*h, lifetime);
  CHECK(lifetime.expired());
}

// The table a BUILD_PROBE slot keeps outlives the task that builds it. Under per-thread tracking,
// as the engine runs, the join leases it: the building task is not charged for it, and the task
// that finalizes the join is not credited for freeing it. When the space has nothing left to
// lease, the building task is charged as before. The table comes from the allocator of the build's
// space, where the lease is, whatever device resource is current. A build key stored in a narrower
// type than the join's is copied in the join's type and kept with the table, in the same way.
TEST_CASE("hash_join BUILD_PROBE keeps its table out of the tasks that build and free it",
          "[hash_join][build_probe][held_gpu_state]")
{
  constexpr std::size_t mib         = std::size_t{1} << 20;
  constexpr std::size_t rows        = std::size_t{1} << 16;
  constexpr std::size_t table_bytes = rows * sirius::config::BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW;

  bool const leased                 = GENERATE(true, false);
  bool const other_current_resource = GENERATE(false, true);
  bool const narrow_key             = GENERATE(false, true);
  // The INT32 copy of an INT16 build key.
  std::size_t const key_copy_bytes = narrow_key ? rows * sizeof(int32_t) : 0;
  CAPTURE(leased, other_current_resource, narrow_key);
  auto manager =
    sirius::test::operator_utils::initialize_memory_manager(1, {.per_stream_tracking = false});
  auto* space = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space != nullptr);
  auto* allocator = space->get_memory_resource_as<reservation_aware_resource_adaptor>();
  REQUIRE(allocator != nullptr);
  auto const stream = sirius::test::operator_utils::default_stream();
  sirius::test::ambient_device_resource ambient;

  auto h              = make_reclaim_join_harness(duckdb::JoinType::INNER);
  auto const strategy = h->hash_join->get_partition_strategy(measured_build_sizing(1024));
  REQUIRE(strategy.build_probe);
  REQUIRE(strategy.num_partitions == 1);
  h->hash_join->set_placement(std::make_shared<const partition_placement>(strategy.placement));

  h->hash_join->push_data_batch_partitioned(
    "build", make_build_keys_batch(*space, rows, narrow_key), 0);
  h->hash_join->push_data_batch_partitioned(
    "default",
    sirius::test::operator_utils::make_two_column_batch<int32_t, int32_t>(
      *space, {1, 2, 3}, {10, 20, 30}, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32),
    0);
  h->probe_src_pipeline->finished = true;
  h->build_src_pipeline->finished = true;
  if (other_current_resource) { ambient.install(); }

  // The build-and-probe task runs as a pipeline task does: under a reservation attached to its
  // thread. To have the leases refused, that reservation takes all the space can still reserve,
  // to within an eighth of the table's lease, which is less than the key copy's lease too.
  auto task_reservation = space->make_reservation_or_null(16 * mib);
  if (!leased) {
    task_reservation.reset();
    for (auto bytes = 512 * mib; bytes > 0 && !task_reservation; bytes -= table_bytes / 8) {
      task_reservation = space->make_reservation_or_null(bytes);
    }
  }
  REQUIRE(task_reservation != nullptr);
  REQUIRE(allocator->attach_reservation_to_tracker(stream, std::move(task_reservation)));

  // Inputs stay alive past the measurement, so freeing them is not credited to the task.
  std::vector<std::unique_ptr<operator_data>> inputs;
  for (auto hint = h->hash_join->get_next_task_hint();
       hint.has_value() && hint->hint == TaskCreationHint::READY;
       hint = h->hash_join->get_next_task_hint()) {
    inputs.push_back(h->hash_join->get_next_task_input_data());
    REQUIRE(inputs.back() != nullptr);
    REQUIRE(h->hash_join->execute(*inputs.back(), stream) != nullptr);
  }
  REQUIRE(h->hash_join->is_build_probe_mode());
  REQUIRE_FALSE(inputs.empty());

  // What the task still holds once its output is gone.
  auto const held_by_task = allocator->get_allocated_bytes(stream);
  if (leased) {
    CHECK(held_by_task == 0);
  } else {
    CHECK(held_by_task >= table_bytes / 2 + key_copy_bytes);
  }
  // cuDF keeps a join's column descriptors, tens of bytes, with the current resource.
  CHECK(ambient.allocated_bytes() < 1024);
  allocator->reset_stream_reservation(stream);

  // Another task finalizes the join. The bytes of the table and the key copy leave the total
  // while that task still holds its reservation, so they were not credited to it.
  REQUIRE(allocator->attach_reservation_to_tracker(stream, space->make_reservation_or_null(mib)));
  auto const before = allocator->get_total_allocated_bytes();
  h->hash_join->on_finalize_operator();
  CHECK(before - allocator->get_total_allocated_bytes() >= table_bytes + key_copy_bytes);
  allocator->reset_stream_reservation(stream);
  CHECK(allocator->get_total_reserved_bytes() == 0);
}

// The key copy asks for its lease before the table is built. A space with room for the table's
// lease or the copy's, not both, still leases the table: the building task is charged for the
// copy, as it was before copies were leased, and not for the table.
TEST_CASE("hash_join BUILD_PROBE leases its table before its key copy when only one fits",
          "[hash_join][build_probe][held_gpu_state]")
{
  constexpr std::size_t mib         = std::size_t{1} << 20;
  constexpr std::size_t rows        = std::size_t{1} << 16;
  constexpr std::size_t table_bytes = rows * sirius::config::BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW;
  // The INT32 copy of an INT16 build key.
  constexpr std::size_t key_copy_bytes = rows * sizeof(int32_t);

  auto manager =
    sirius::test::operator_utils::initialize_memory_manager(1, {.per_stream_tracking = false});
  auto* space = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space != nullptr);
  auto* allocator = space->get_memory_resource_as<reservation_aware_resource_adaptor>();
  REQUIRE(allocator != nullptr);
  auto const stream = sirius::test::operator_utils::default_stream();

  auto h              = make_reclaim_join_harness(duckdb::JoinType::INNER);
  auto const strategy = h->hash_join->get_partition_strategy(measured_build_sizing(1024));
  REQUIRE(strategy.build_probe);
  REQUIRE(strategy.num_partitions == 1);
  h->hash_join->set_placement(std::make_shared<const partition_placement>(strategy.placement));
  h->hash_join->push_data_batch_partitioned("build", make_build_keys_batch(*space, rows, true), 0);
  h->hash_join->push_data_batch_partitioned(
    "default",
    sirius::test::operator_utils::make_two_column_batch<int32_t, int32_t>(
      *space, {1, 2, 3}, {10, 20, 30}, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32),
    0);
  h->probe_src_pipeline->finished = true;
  h->build_src_pipeline->finished = true;

  // The task's reservation, then a blocker that leaves the space room for the table's lease and
  // half of the copy's.
  REQUIRE(
    allocator->attach_reservation_to_tracker(stream, space->make_reservation_or_null(16 * mib)));
  auto const reservable = space->get_max_memory() - allocator->get_total_allocated_bytes();
  REQUIRE(reservable > 2 * table_bytes);
  auto blocker =
    space->make_reservation_or_null(reservable - table_bytes - 1024 - key_copy_bytes / 2);
  REQUIRE(blocker != nullptr);

  std::vector<std::unique_ptr<operator_data>> inputs;
  for (auto hint = h->hash_join->get_next_task_hint();
       hint.has_value() && hint->hint == TaskCreationHint::READY;
       hint = h->hash_join->get_next_task_hint()) {
    inputs.push_back(h->hash_join->get_next_task_input_data());
    REQUIRE(inputs.back() != nullptr);
    REQUIRE(h->hash_join->execute(*inputs.back(), stream) != nullptr);
  }
  REQUIRE_FALSE(inputs.empty());

  // The task holds the copy and never held the table.
  auto const held_by_task = allocator->get_allocated_bytes(stream);
  CHECK(held_by_task >= key_copy_bytes);
  CHECK(held_by_task < table_bytes / 2);
  CHECK(allocator->get_peak_allocated_bytes(stream) < table_bytes);

  allocator->reset_stream_reservation(stream);
  blocker.reset();
  h->hash_join->on_finalize_operator();
  CHECK(allocator->get_total_reserved_bytes() == 0);
}

// A build that fails after its keys were copied keeps none of the copies. They are freed at
// once, and a leased copy is credited to no reservation: the failing task is credited with
// nothing it did not hold, and neither is the task that builds again.
TEST_CASE("hash_join BUILD_PROBE frees a leased key copy when its build fails",
          "[hash_join][build_probe][held_gpu_state]")
{
  constexpr std::size_t kib         = std::size_t{1} << 10;
  constexpr std::size_t mib         = std::size_t{1} << 20;
  constexpr std::size_t rows        = std::size_t{1} << 16;
  constexpr std::size_t table_bytes = rows * sirius::config::BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW;
  // The INT32 copy of an INT16 build key.
  constexpr std::size_t key_copy_bytes = rows * sizeof(int32_t);

  auto manager =
    sirius::test::operator_utils::initialize_memory_manager(1, {.per_stream_tracking = false});
  auto* space = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space != nullptr);
  auto* allocator = space->get_memory_resource_as<reservation_aware_resource_adaptor>();
  REQUIRE(allocator != nullptr);
  auto const stream = sirius::test::operator_utils::default_stream();

  auto h              = make_reclaim_join_harness(duckdb::JoinType::INNER);
  auto const strategy = h->hash_join->get_partition_strategy(measured_build_sizing(1024));
  REQUIRE(strategy.build_probe);
  REQUIRE(strategy.num_partitions == 1);
  h->hash_join->set_placement(std::make_shared<const partition_placement>(strategy.placement));
  h->hash_join->push_data_batch_partitioned("build", make_build_keys_batch(*space, rows, true), 0);
  h->hash_join->push_data_batch_partitioned(
    "default",
    sirius::test::operator_utils::make_two_column_batch<int32_t, int32_t>(
      *space, {1, 2, 3}, {10, 20, 30}, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32),
    0);
  h->probe_src_pipeline->finished = true;
  h->build_src_pipeline->finished = true;
  REQUIRE(h->hash_join->get_next_task_hint().has_value());
  auto const input = h->hash_join->get_next_task_input_data();
  REQUIRE(input != nullptr);

  // The first task cannot go past its small reservation, and holds an allocation of its own so
  // that a free credited to it shows. A blocker leaves the space room to lease the copy and not
  // the table, so the table is charged to the task, which cannot pay for it.
  REQUIRE(allocator->attach_reservation_to_tracker(
    stream,
    space->make_reservation_or_null(64 * kib),
    std::make_unique<cucascade::memory::fail_reservation_limit_policy>()));
  std::optional<rmm::device_buffer> own{
    std::in_place, 16 * kib, stream, space->get_default_allocator()};
  auto const held_by_first = allocator->get_allocated_bytes(stream);
  REQUIRE(held_by_first >= 16 * kib);
  auto const reservable = space->get_max_memory() - allocator->get_total_allocated_bytes();
  REQUIRE(reservable > 2 * table_bytes);
  auto blocker = space->make_reservation_or_null(reservable - key_copy_bytes - 64 * kib);
  REQUIRE(blocker != nullptr);
  auto const before = allocator->get_total_allocated_bytes();

  REQUIRE_THROWS(h->hash_join->execute(*input, stream));
  CHECK(allocator->get_total_allocated_bytes() == before);
  CHECK(allocator->get_allocated_bytes(stream) == held_by_first);
  own.reset();
  allocator->reset_stream_reservation(stream);
  blocker.reset();

  // The task that builds again has room for both leases, and holds an allocation of its own.
  REQUIRE(
    allocator->attach_reservation_to_tracker(stream, space->make_reservation_or_null(16 * mib)));
  own.emplace(16 * kib, stream, space->get_default_allocator());
  auto const held_by_second = allocator->get_allocated_bytes(stream);
  REQUIRE(h->hash_join->execute(*input, stream) != nullptr);
  CHECK(allocator->get_allocated_bytes(stream) == held_by_second);
  own.reset();
  allocator->reset_stream_reservation(stream);

  h->hash_join->on_finalize_operator();
  CHECK(allocator->get_total_reserved_bytes() == 0);
}

// A kept build's match flags outlive the task that allocates them, as a BUILD_PROBE slot's table
// does. They come from the allocator of the build's space, where their lease is, whatever device
// resource is current. So does the copy of a build key stored in a narrower type than the join's,
// and the task that builds is charged for neither.
TEST_CASE("hash_join kept build allocates its match flags from the build's space",
          "[hash_join][build_probe][kept_build][held_gpu_state]")
{
  constexpr std::size_t mib  = std::size_t{1} << 20;
  constexpr std::size_t rows = std::size_t{1} << 16;

  bool const narrow_key = GENERATE(false, true);
  // The INT32 copy of an INT16 build key.
  std::size_t const key_copy_bytes = narrow_key ? rows * sizeof(int32_t) : 0;
  CAPTURE(narrow_key);
  auto manager =
    sirius::test::operator_utils::initialize_memory_manager(1, {.per_stream_tracking = false});
  auto* space = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space != nullptr);
  auto* allocator = space->get_memory_resource_as<reservation_aware_resource_adaptor>();
  REQUIRE(allocator != nullptr);
  auto const stream = sirius::test::operator_utils::default_stream();
  sirius::test::ambient_device_resource ambient;

  auto h = make_reclaim_join_harness(duckdb::JoinType::RIGHT_SEMI);
  h->hash_join->set_kept_build_streaming(true);
  auto const strategy = h->hash_join->get_partition_strategy(measured_build_sizing(1024));
  REQUIRE(strategy.build_probe);
  REQUIRE(strategy.num_partitions == 1);
  h->hash_join->set_placement(std::make_shared<const partition_placement>(strategy.placement));

  h->hash_join->push_data_batch_partitioned(
    "build", make_build_keys_batch(*space, rows, narrow_key), 0);
  h->hash_join->push_data_batch_partitioned(
    "default",
    sirius::test::operator_utils::make_two_column_batch<int32_t, int32_t>(
      *space, {1, 2, 3}, {10, 20, 30}, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32),
    0);
  h->probe_src_pipeline->finished = true;
  h->build_src_pipeline->finished = true;
  ambient.install();

  // The build-and-probe task, under a reservation attached to its thread as a pipeline task's is.
  auto const before = allocator->get_total_allocated_bytes();
  REQUIRE(
    allocator->attach_reservation_to_tracker(stream, space->make_reservation_or_null(16 * mib)));
  auto const hint = h->hash_join->get_next_task_hint();
  REQUIRE(hint.has_value());
  REQUIRE(hint->hint == TaskCreationHint::READY);
  auto const input = h->hash_join->get_next_task_input_data();
  REQUIRE(input != nullptr);
  REQUIRE(h->hash_join->execute(*input, stream) != nullptr);
  // Once its output is gone the task holds nothing: the flags and the key copy are leased.
  CHECK(allocator->get_allocated_bytes(stream) == 0);
  allocator->reset_stream_reservation(stream);

  // The flags, a byte a row, and the key copy are counted in the space and are not with the
  // current resource.
  CHECK(allocator->get_total_allocated_bytes() - before >= rows + key_copy_bytes);
  CHECK(ambient.allocated_bytes() < 1024);
}

namespace {

// A streamed RIGHT join over @p rows build keys and one probe batch, sized BUILD_PROBE with one
// partition, both inputs delivered. It counts its build rows' matches when @p counting.
std::unique_ptr<reclaim_join_harness> make_streamed_right_join(
  cucascade::memory::memory_space& space, std::size_t rows, bool counting)
{
  auto h = make_reclaim_join_harness(duckdb::JoinType::RIGHT);
  h->hash_join->set_right_may_stream(true);
  if (counting) {
    h->hash_join->enable_build_counts(
      {.build_key = 0, .probe_value = std::nullopt, .unmatched_fill = 1},
      sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER,
                                                                  duckdb::LogicalType::BIGINT}));
  }
  auto const strategy = h->hash_join->get_partition_strategy(measured_build_sizing(1024));
  REQUIRE(strategy.build_probe);
  REQUIRE(strategy.num_partitions == 1);
  h->hash_join->set_placement(std::make_shared<const partition_placement>(strategy.placement));
  h->hash_join->push_data_batch_partitioned("build", make_build_keys_batch(space, rows, false), 0);
  h->hash_join->push_data_batch_partitioned(
    "default",
    sirius::test::operator_utils::make_two_column_batch<int32_t, int32_t>(
      space, {1, 2, 3}, {10, 20, 30}, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32),
    0);
  h->probe_src_pipeline->finished = true;
  h->build_src_pipeline->finished = true;
  return h;
}

}  // namespace

// A streamed RIGHT join keeps a flag for each build row, or a count when it counts its matches,
// as long as its table. They are leased with the table: the task that builds is not charged for
// them, and the emit task that frees them and the table is not credited.
TEST_CASE("hash_join streamed RIGHT leases its flags and counts with its table",
          "[hash_join][build_probe][held_gpu_state]")
{
  constexpr std::size_t mib         = std::size_t{1} << 20;
  constexpr std::size_t rows        = std::size_t{1} << 16;
  constexpr std::size_t table_bytes = rows * sirius::config::BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW;

  bool const counting             = GENERATE(false, true);
  std::size_t const per_row_bytes = rows * (counting ? sizeof(std::int64_t) : sizeof(std::uint8_t));
  CAPTURE(counting);
  auto manager =
    sirius::test::operator_utils::initialize_memory_manager(1, {.per_stream_tracking = false});
  auto* space = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space != nullptr);
  auto* allocator = space->get_memory_resource_as<reservation_aware_resource_adaptor>();
  REQUIRE(allocator != nullptr);
  auto const stream = sirius::test::operator_utils::default_stream();
  auto h            = make_streamed_right_join(*space, rows, counting);

  // The build-and-probe task, under a reservation attached to its thread as a pipeline task's is.
  // Inputs stay alive past the measurements, so freeing them is not credited to a task.
  REQUIRE(
    allocator->attach_reservation_to_tracker(stream, space->make_reservation_or_null(16 * mib)));
  REQUIRE(h->hash_join->get_next_task_hint().has_value());
  auto const probe_input = h->hash_join->get_next_task_input_data();
  REQUIRE(probe_input != nullptr);
  REQUIRE(h->hash_join->execute(*probe_input, stream) != nullptr);
  // Once its output is gone the task holds nothing: the flags or counts are leased.
  CHECK(allocator->get_allocated_bytes(stream) == 0);
  allocator->reset_stream_reservation(stream);

  // The emit task. The bytes of the table and of the flags or counts leave the total while the
  // task still holds its reservation, so they were not credited to it.
  REQUIRE(
    allocator->attach_reservation_to_tracker(stream, space->make_reservation_or_null(16 * mib)));
  REQUIRE(h->hash_join->get_next_task_hint().has_value());
  auto const emit_input = h->hash_join->get_next_task_input_data();
  REQUIRE(emit_input != nullptr);
  auto const before = allocator->get_total_allocated_bytes();
  REQUIRE(h->hash_join->execute(*emit_input, stream) != nullptr);
  CHECK(before - allocator->get_total_allocated_bytes() >= table_bytes + per_row_bytes);
  allocator->reset_stream_reservation(stream);
  CHECK(allocator->get_total_reserved_bytes() == 0);
}

// A streamed RIGHT build that fails at its table, after its flags or counts were allocated, keeps
// none of them: the failing task is left with what it held before, and the task that builds again
// holds nothing of the build once its output is gone.
TEST_CASE("hash_join streamed RIGHT keeps nothing of a build that fails",
          "[hash_join][build_probe][held_gpu_state]")
{
  constexpr std::size_t kib  = std::size_t{1} << 10;
  constexpr std::size_t mib  = std::size_t{1} << 20;
  constexpr std::size_t rows = std::size_t{1} << 16;

  bool const counting             = GENERATE(false, true);
  std::size_t const per_row_bytes = rows * (counting ? sizeof(std::int64_t) : sizeof(std::uint8_t));
  CAPTURE(counting);
  auto manager =
    sirius::test::operator_utils::initialize_memory_manager(1, {.per_stream_tracking = false});
  auto* space = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space != nullptr);
  auto* allocator = space->get_memory_resource_as<reservation_aware_resource_adaptor>();
  REQUIRE(allocator != nullptr);
  auto const stream = sirius::test::operator_utils::default_stream();
  auto h            = make_streamed_right_join(*space, rows, counting);
  REQUIRE(h->hash_join->get_next_task_hint().has_value());
  auto const input = h->hash_join->get_next_task_input_data();
  REQUIRE(input != nullptr);

  // The first task cannot go past its reservation, which has room for the flags or counts and
  // not for the table, and holds an allocation of its own so that a free credited to it shows. A
  // blocker leaves the space no room for the lease, so the build is charged to the task.
  REQUIRE(allocator->attach_reservation_to_tracker(
    stream,
    space->make_reservation_or_null(per_row_bytes + 64 * kib),
    std::make_unique<cucascade::memory::fail_reservation_limit_policy>()));
  std::optional<rmm::device_buffer> own{
    std::in_place, 16 * kib, stream, space->get_default_allocator()};
  auto const held_by_first = allocator->get_allocated_bytes(stream);
  auto const reservable    = space->get_max_memory() - allocator->get_total_allocated_bytes();
  auto blocker             = space->make_reservation_or_null(reservable - 64 * kib);
  REQUIRE(blocker != nullptr);
  auto const before = allocator->get_total_allocated_bytes();

  REQUIRE_THROWS(h->hash_join->execute(*input, stream));
  CHECK(allocator->get_total_allocated_bytes() == before);
  CHECK(allocator->get_allocated_bytes(stream) == held_by_first);
  own.reset();
  allocator->reset_stream_reservation(stream);
  blocker.reset();

  // The task that builds again has room for the lease, and holds an allocation of its own.
  REQUIRE(
    allocator->attach_reservation_to_tracker(stream, space->make_reservation_or_null(16 * mib)));
  own.emplace(16 * kib, stream, space->get_default_allocator());
  auto const held_by_second = allocator->get_allocated_bytes(stream);
  REQUIRE(h->hash_join->execute(*input, stream) != nullptr);
  CHECK(allocator->get_allocated_bytes(stream) == held_by_second);
  own.reset();
  allocator->reset_stream_reservation(stream);

  h->hash_join->on_finalize_operator();
  CHECK(allocator->get_total_reserved_bytes() == 0);
}

namespace {

// A kept-build join over one partition, sized BUILD_PROBE, whose build CONCAT has split the
// partition (see sirius_physical_concat::allow_build_split).
std::unique_ptr<reclaim_join_harness> make_split_kept_build(duckdb::JoinType join_type)
{
  auto h = make_reclaim_join_harness(join_type);
  h->hash_join->set_kept_build_streaming(true);
  auto const strategy = h->hash_join->get_partition_strategy(measured_build_sizing(1024));
  REQUIRE(strategy.build_probe);
  REQUIRE(strategy.num_partitions == 1);
  h->hash_join->set_placement(std::make_shared<const partition_placement>(strategy.placement));
  h->hash_join->note_build_split();
  return h;
}

std::shared_ptr<cucascade::data_batch> make_probe_batch(cucascade::memory::memory_space& space,
                                                        std::vector<int32_t> const& keys)
{
  std::vector<int32_t> payload(keys.size(), 0);
  return sirius::test::operator_utils::make_two_column_batch<int32_t, int32_t>(
    space, keys, payload, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32);
}

// Every batch of every output, as one column.
std::vector<int32_t> output_rows(operator_data const& output)
{
  std::vector<int32_t> rows;
  for (auto const& batch :
       dynamic_cast<pipelineable_operator_data const&>(output).get_data_batches()) {
    auto const ro   = batch->to_read_only();
    auto const view = sirius::get_cudf_table_view(ro);
    if (view.num_rows() == 0) { continue; }
    auto const part = sirius::test::operator_utils::copy_column_to_host<int32_t>(view.column(0));
    rows.insert(rows.end(), part.begin(), part.end());
  }
  return rows;
}

}  // namespace

// A kept-build partition above the cuDF row limit arrives as several batches. The join builds it
// once the build producer has finished, so no batch is missing, marks each chunk's rows against
// every probe batch, and emits one batch per chunk.
TEST_CASE("hash_join kept build of a split partition builds and emits each chunk",
          "[hash_join][build_probe][kept_build]")
{
  auto const join_type = GENERATE(duckdb::JoinType::RIGHT_SEMI, duckdb::JoinType::RIGHT_ANTI);
  bool const probed    = GENERATE(true, false);
  CAPTURE(duckdb::JoinTypeToString(join_type), probed);
  auto* space       = get_shared_mem_space();
  auto const stream = sirius::test::operator_utils::default_stream();
  auto h            = make_split_kept_build(join_type);

  // Keys repeat across chunks: a probe row matches rows of several chunks.
  for (auto const& keys : std::vector<std::vector<int32_t>>{{1, 2, 3}, {3, 4, 5}, {5, 6, 7}}) {
    h->hash_join->push_data_batch_partitioned(
      "build", make_numeric_batch<int32_t>(*space, keys, cudf::type_id::INT32), 0);
  }
  if (probed) {
    h->hash_join->push_data_batch_partitioned("default", make_probe_batch(*space, {3, 6}), 0);
    h->hash_join->push_data_batch_partitioned("default", make_probe_batch(*space, {1, 9}), 0);
  }
  // Until the build producer finishes, the split partition may still miss a batch: it is neither
  // built nor emitted, even once the probe is done and a task creator asks for input regardless.
  auto const early = h->hash_join->get_next_task_hint();
  REQUIRE(early.has_value());
  CHECK(early->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
  h->probe_src_pipeline->finished = true;
  CHECK(h->hash_join->get_next_task_input_data() == nullptr);
  h->build_src_pipeline->finished = true;

  std::vector<int32_t> emitted;
  std::size_t emit_batches = 0;
  for (int task = 0; task < 8; ++task) {
    auto const hint = h->hash_join->get_next_task_hint();
    if (!hint || hint->hint != TaskCreationHint::READY) { break; }
    auto const input = h->hash_join->get_next_task_input_data();
    REQUIRE(input != nullptr);
    auto const output = h->hash_join->execute(*input, stream);
    REQUIRE(output != nullptr);
    auto const rows = output_rows(*output);
    emitted.insert(emitted.end(), rows.begin(), rows.end());
    auto const batches =
      dynamic_cast<pipelineable_operator_data const&>(*output).get_data_batches().size();
    if (batches > 1) { emit_batches = batches; }
  }
  std::sort(emitted.begin(), emitted.end());

  std::vector<int32_t> expected;
  if (join_type == duckdb::JoinType::RIGHT_SEMI) {
    if (probed) { expected = {1, 3, 3, 6}; }
  } else {
    expected = probed ? std::vector<int32_t>{2, 4, 5, 5, 7}
                      : std::vector<int32_t>{1, 2, 3, 3, 4, 5, 5, 6, 7};
  }
  CHECK(emitted == expected);
  // A never-probed RIGHT_SEMI partition is dropped without an emit task.
  CHECK(emit_batches == (join_type == duckdb::JoinType::RIGHT_SEMI && !probed ? 0 : 3));
  CHECK(h->hash_join->all_ports_empty());
}

// A kept build that fails on a later chunk keeps the chunks it built, as leased state of the slot.
// The task runs again and builds only the rest.
TEST_CASE("hash_join kept build of a split partition resumes after a chunk fails",
          "[hash_join][build_probe][kept_build][held_gpu_state]")
{
  constexpr std::size_t kib         = std::size_t{1} << 10;
  constexpr std::size_t mib         = std::size_t{1} << 20;
  constexpr std::size_t first_rows  = std::size_t{1} << 16;
  constexpr std::size_t second_rows = std::size_t{1} << 20;

  auto manager =
    sirius::test::operator_utils::initialize_memory_manager(1, {.per_stream_tracking = false});
  auto* space = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space != nullptr);
  auto* allocator = space->get_memory_resource_as<reservation_aware_resource_adaptor>();
  REQUIRE(allocator != nullptr);
  auto const stream = sirius::test::operator_utils::default_stream();

  auto h = make_split_kept_build(duckdb::JoinType::RIGHT_ANTI);
  h->hash_join->push_data_batch_partitioned(
    "build", make_build_keys_batch(*space, first_rows, false), 0);
  h->hash_join->push_data_batch_partitioned(
    "build", make_build_keys_batch(*space, second_rows, false), 0);
  h->hash_join->push_data_batch_partitioned("default", make_probe_batch(*space, {1, 2, 3}), 0);
  h->build_src_pipeline->finished = true;
  h->probe_src_pipeline->finished = true;
  REQUIRE(h->hash_join->get_next_task_hint().has_value());
  auto const input = h->hash_join->get_next_task_input_data();
  REQUIRE(input != nullptr);

  // The first attempt cannot go past its small reservation. A blocker leaves the space room to
  // lease the flags of the first chunk, a byte a row, and not those of the second, which are then
  // charged to the task, which cannot pay for them.
  REQUIRE(allocator->attach_reservation_to_tracker(
    stream,
    space->make_reservation_or_null(64 * kib),
    std::make_unique<cucascade::memory::fail_reservation_limit_policy>()));
  auto const reservable = space->get_max_memory() - allocator->get_total_allocated_bytes();
  auto blocker          = space->make_reservation_or_null(reservable - 64 * kib - 256 * kib);
  REQUIRE(blocker != nullptr);
  auto const before_first = allocator->get_total_allocated_bytes();
  REQUIRE_THROWS(h->hash_join->execute(*input, stream));
  // The first chunk's flags stay with the slot, and nothing of the second.
  auto const kept_first = allocator->get_total_allocated_bytes() - before_first;
  CHECK(kept_first >= first_rows);
  CHECK(kept_first < second_rows);
  CHECK(allocator->get_allocated_bytes(stream) == 0);
  allocator->reset_stream_reservation(stream);
  blocker.reset();

  // The task runs again and allocates the second chunk's flags only.
  REQUIRE(
    allocator->attach_reservation_to_tracker(stream, space->make_reservation_or_null(16 * mib)));
  auto const before_second = allocator->get_total_allocated_bytes();
  REQUIRE(h->hash_join->execute(*input, stream) != nullptr);
  auto const kept_second = allocator->get_total_allocated_bytes() - before_second;
  CHECK(kept_second >= second_rows);
  CHECK(kept_second < second_rows + first_rows);
  allocator->reset_stream_reservation(stream);

  // RIGHT_ANTI emits every build row but the probe's keys, in each chunk.
  REQUIRE(
    allocator->attach_reservation_to_tracker(stream, space->make_reservation_or_null(64 * mib)));
  REQUIRE(h->hash_join->get_next_task_hint().has_value());
  auto const emit_input = h->hash_join->get_next_task_input_data();
  REQUIRE(emit_input != nullptr);
  auto const output = h->hash_join->execute(*emit_input, stream);
  REQUIRE(output != nullptr);
  CHECK(output_rows(*output).size() == first_rows + second_rows - 6);
  allocator->reset_stream_reservation(stream);

  h->hash_join->on_finalize_operator();
  CHECK(allocator->get_total_reserved_bytes() == 0);
}
