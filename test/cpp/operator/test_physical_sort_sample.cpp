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

#include "helper/cuda_launch_error.hpp"
#include "helper/type_conversions.hpp"
#include "op/input_free_operator_data.hpp"
#include "operator_test_utils.hpp"
#include "sort_range_test_utils.hpp"
#include "utils/scan_resource_test_utils.hpp"
#include "utils/test_physical_operator.hpp"

#include <cudf/null_mask.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda_runtime.h>
#include <thrust/system/cuda/error.h>
#include <thrust/system_error.h>

#include <catch.hpp>
#include <cucascade/data/data_repository.hpp>
#include <duckdb/planner/expression/bound_constant_expression.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <op/sirius_physical_order.hpp>
#include <op/sirius_physical_sort_partition.hpp>
#include <op/sirius_physical_sort_sample.hpp>
#include <op/sort_range_count.hpp>
#include <pipeline/sirius_pipeline.hpp>
#include <sirius/exception.hpp>
#include <sirius_config.hpp>

#include <algorithm>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using namespace duckdb;
using namespace sirius::op;
using namespace cucascade;
using namespace cucascade::memory;
using namespace sirius::test::operator_utils;
using sirius::op::pipelineable_operator_data;

namespace {

duckdb::BoundOrderByNode make_order(
  duckdb::idx_t col_idx,
  duckdb::LogicalType type,
  duckdb::OrderType dir         = duckdb::OrderType::ASCENDING,
  duckdb::OrderByNullType nulls = duckdb::OrderByNullType::NULLS_LAST)
{
  return duckdb::BoundOrderByNode(
    dir, nulls, duckdb::make_uniq<duckdb::BoundReferenceExpression>(std::move(type), col_idx));
}

class mock_gpu_pipeline : public sirius::pipeline::sirius_pipeline {
 public:
  explicit mock_gpu_pipeline(const sirius::pipeline::pipeline_build_context& ctx)
    : sirius_pipeline(ctx), _finished(false)
  {
  }

  void set_finished(bool finished) { _finished = finished; }

  bool is_pipeline_finished() const override { return _finished; }

 private:
  bool _finished;
};

sirius_physical_sort_sample make_sort_sample(
  uint64_t sort_sample_bytes,
  uint64_t max_partition_bytes       = 0,
  sirius::op::split_equal_keys split = sirius::op::split_equal_keys::no)
{
  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(0, duckdb::LogicalType::INTEGER));

  return sirius_physical_sort_sample(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    std::move(orders),
    1000,
    split,
    sort_sample_bytes,
    max_partition_bytes);
}

/// As pipeline 1 does: the sorted batch gives its key rows, then goes to the input port.
void feed(sirius_physical_sort_sample& sample_op,
          cucascade::shared_data_repository& repo,
          std::shared_ptr<cucascade::data_batch> batch)
{
  sirius::test::sort_range::keep_key_rows(sample_op, {batch});
  repo.add_data_batch(std::move(batch), 0);
}

void add_int_batches(sirius_physical_sort_sample& sample_op,
                     cucascade::shared_data_repository& repo,
                     memory_space& space,
                     int num_batches,
                     std::size_t rows_per_batch)
{
  for (int b = 0; b < num_batches; ++b) {
    std::vector<int32_t> values(rows_per_batch);
    std::iota(values.begin(), values.end(), static_cast<int32_t>(b * rows_per_batch));
    feed(sample_op, repo, make_numeric_batch<int32_t>(space, values, cudf::type_id::INT32));
  }
}

void attach_port(sirius_physical_sort_sample& sample_op,
                 cucascade::shared_data_repository& repo,
                 std::shared_ptr<mock_gpu_pipeline> src_pipeline = nullptr)
{
  auto port           = std::make_unique<sirius_physical_operator::port>();
  port->type          = MemoryBarrierType::PIPELINE;
  port->repo          = &repo;
  port->src_pipeline  = std::move(src_pipeline);
  port->dest_pipeline = nullptr;
  sample_op.add_port("input", std::move(port));
}

/// Records each shared sample and returns one partition.
class recording_boundaries final : public cross_worker_sort_boundaries {
 public:
  void share(request const& request, ::cuda::stream_ref) override
  {
    key_columns.push_back(request.sample_keys.num_columns());
    num_parts.push_back(request.num_parts);
    input              = request.input;
    plan_rows          = request.plan_rows;
    target_range_bytes = request.target_range_bytes;
  }
  [[nodiscard]] bool ready() const override { return !key_columns.empty() && others_shared; }
  void on_ready(std::function<void()> wake_up) override { wake = std::move(wake_up); }
  void throw_if_failed() const override
  {
    if (failure) { std::rethrow_exception(failure); }
  }
  [[nodiscard]] std::size_t make_peak_bytes() const override { return peak_bytes; }
  sort_boundaries make(::cuda::stream_ref) override
  {
    ++made;
    return {};
  }

  std::vector<cudf::size_type> key_columns;
  std::vector<std::size_t> num_parts;
  sirius::exchange::input_estimate input{};
  std::uint64_t plan_rows        = 0;
  std::size_t target_range_bytes = 0;
  //! Whether the other processes' samples are in.
  bool others_shared = true;
  //! What the sharing failed with, if it did.
  std::exception_ptr failure;
  //! What make() is said to hold.
  std::size_t peak_bytes = 0;
  std::size_t made       = 0;
  std::function<void()> wake;
};

/// As a task does before it runs: a boundary task that takes no batch learns its GPU space.
void prepare(operator_data& input, memory_space& space)
{
  input.prepare_for_processing(&space, cudf::get_default_stream());
}

std::size_t batch_count(const operator_data& data)
{
  return dynamic_cast<const pipelineable_operator_data&>(data).get_data_batches().size();
}

int32_t read_int32_column(const cudf::column_view& col, cudf::size_type row)
{
  std::vector<int32_t> host(col.size());
  REQUIRE(cudaMemcpy(host.data(),
                     col.data<int32_t>(),
                     host.size() * sizeof(int32_t),
                     cudaMemcpyDeviceToHost) == cudaSuccess);
  return host[row];
}

}  // namespace

TEST_CASE("sirius_physical_sort_sample starts the boundary task once sort_sample_bytes arrived",
          "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  constexpr uint64_t threshold         = 6144;
  constexpr int num_batches            = 5;
  constexpr std::size_t rows_per_batch = 1000;

  auto sample_op = make_sort_sample(threshold);
  auto repo      = std::make_unique<cucascade::shared_data_repository>();
  attach_port(sample_op, *repo);

  // One batch is below the setting.
  add_int_batches(sample_op, *repo, *space, 1, rows_per_batch);
  REQUIRE(sample_op.get_next_task_input_data() == nullptr);

  // The boundary task carries one batch; its sample is every batch handed over.
  add_int_batches(sample_op, *repo, *space, 1, rows_per_batch);
  auto result = sample_op.get_next_task_input_data();
  REQUIRE(result != nullptr);
  REQUIRE(batch_count(*result) == 1);
  REQUIRE(sample_op.get_next_task_input_data() == nullptr);

  (void)sample_op.execute(*result, cudf::get_default_stream());
  REQUIRE(sample_op.boundaries_computed());
  CHECK(sample_op.get_range_sample_stats().sample_batches == 2);
  CHECK(sample_op.get_range_sample_stats().sample_rows == 2 * rows_per_batch);
  CHECK_FALSE(sample_op.get_range_sample_stats().complete_input);

  // Later batches are not sampled and pass through one per task.
  add_int_batches(sample_op, *repo, *space, num_batches - 2, rows_per_batch);
  CHECK(sample_op.sampled_input().batches == 2);
  std::size_t total_batches_returned = batch_count(*result);
  while (true) {
    auto next = sample_op.get_next_task_input_data();
    if (!next) { break; }
    CHECK(batch_count(*next) == 1);
    total_batches_returned += batch_count(*next);
  }

  REQUIRE(total_batches_returned == static_cast<std::size_t>(num_batches));
}

TEST_CASE("sirius_physical_sort_sample holds its producer back once the boundaries exist",
          "[physical_sort_sample][sort_input_backlog]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  constexpr uint64_t threshold         = 6144;
  constexpr std::size_t rows_per_batch = 1000;
  std::size_t batch_bytes              = 0;
  {
    auto const probe = make_numeric_batch<int32_t>(
      *space, std::vector<int32_t>(rows_per_batch), cudf::type_id::INT32);
    batch_bytes = probe->to_read_only().get_data()->get_uncompressed_data_size_in_bytes();
  }
  REQUIRE(batch_bytes > 0);

  auto sample_op = make_sort_sample(threshold);
  CHECK_FALSE(sample_op.runs_ahead_of_producer());
  sample_op.set_input_backlog_bytes(2 * batch_bytes);
  CHECK(sample_op.input_backlog_bytes() == 2 * batch_bytes);
  CHECK(sample_op.runs_ahead_of_producer());

  const sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  auto src_pipeline = std::make_shared<mock_gpu_pipeline>(build_ctx);
  auto repo         = std::make_unique<cucascade::shared_data_repository>();
  attach_port(sample_op, *repo, src_pipeline);

  // Before the boundaries exist the runs wait for the sample, not for a task.
  add_int_batches(sample_op, *repo, *space, 3, rows_per_batch);
  CHECK_FALSE(sample_op.input_backlogged("input"));

  auto boundary_input = sample_op.get_next_task_input_data();
  REQUIRE(boundary_input != nullptr);
  (void)sample_op.execute(*boundary_input, cudf::get_default_stream());
  REQUIRE(sample_op.boundaries_computed());

  // Two runs are left in the port: at the limit.
  CHECK(sample_op.input_backlogged("input"));
  // Below the limit.
  sample_op.set_input_backlog_bytes(2 * batch_bytes + 1);
  CHECK_FALSE(sample_op.input_backlogged("input"));
  // Without a limit the producer is never held back.
  sample_op.set_input_backlog_bytes(0);
  CHECK_FALSE(sample_op.runs_ahead_of_producer());
  CHECK_FALSE(sample_op.input_backlogged("input"));
  // A producer that has finished is not held back.
  sample_op.set_input_backlog_bytes(batch_bytes);
  CHECK(sample_op.input_backlogged("input"));
  src_pipeline->set_finished(true);
  CHECK_FALSE(sample_op.input_backlogged("input"));
}

TEST_CASE("sirius_physical_sort_sample with a cross-worker hook does not hold its producer back",
          "[physical_sort_sample][sort_input_backlog]")
{
  auto sample_op = make_sort_sample(/*sort_sample_bytes=*/0);
  sample_op.set_input_backlog_bytes(1);
  REQUIRE(sample_op.runs_ahead_of_producer());
  sample_op.set_cross_worker_boundaries(std::make_shared<recording_boundaries>());
  CHECK_FALSE(sample_op.runs_ahead_of_producer());
  CHECK_FALSE(sample_op.input_backlogged("input"));
}

TEST_CASE("sirius_physical_sort_sample counts a batch handed over twice once",
          "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const stream = cudf::get_default_stream();

  constexpr std::size_t rows = 1000;
  std::vector<int32_t> values(rows);
  std::iota(values.begin(), values.end(), 0);
  auto batch = make_numeric_batch<int32_t>(*space, values, cudf::type_id::INT32);
  std::size_t batch_bytes;
  {
    auto read_only = batch->to_read_only();
    batch_bytes    = read_only.get_data()->get_size_in_bytes();
  }

  auto sample_op = make_sort_sample(/*sort_sample_bytes=*/2 * batch_bytes);
  auto repo      = std::make_unique<cucascade::shared_data_repository>();
  attach_port(sample_op, *repo);

  // A retried task hands its batch over again.
  sirius::test::sort_range::keep_key_rows(sample_op, {batch}, stream);
  sirius::test::sort_range::keep_key_rows(sample_op, {batch}, stream);
  CHECK(sample_op.sampled_input().batches == 1);
  CHECK(sample_op.sampled_input().rows == rows);
  CHECK(sample_op.sampled_input().bytes == batch_bytes);

  // Key rows alone do not start the boundary task: a batch has to wait in the port.
  auto second = make_numeric_batch<int32_t>(*space, values, cudf::type_id::INT32);
  sirius::test::sort_range::keep_key_rows(sample_op, {second}, stream);
  CHECK(sample_op.sampled_input().batches == 2);
  CHECK(sample_op.get_next_task_input_data() == nullptr);

  repo->add_data_batch(batch, 0);
  auto input = sample_op.get_next_task_input_data();
  REQUIRE(input != nullptr);
  (void)sample_op.execute(*input, stream);
  CHECK(sample_op.get_range_sample_stats().sample_batches == 2);
  CHECK(sample_op.get_range_sample_stats().sample_rows == 2 * rows);
}

TEST_CASE("sirius_physical_sort_sample get_next_task_hint waits for sample bytes",
          "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  constexpr uint64_t threshold         = 6144;
  constexpr std::size_t rows_per_batch = 1000;

  auto sample_op = make_sort_sample(threshold);
  auto repo      = std::make_unique<cucascade::shared_data_repository>();

  const sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  auto src_pipeline = std::make_shared<mock_gpu_pipeline>(build_ctx);
  src_pipeline->set_finished(false);

  // get_next_task_hint() reports the upstream pipeline's first operator as the producer.
  auto upstream_producer = duckdb::make_uniq<sirius::op::test_physical_operator>(
    SiriusPhysicalOperatorType::ORDER_BY,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000);
  sirius::pipeline::sirius_pipeline_build_state build_state;
  build_state.add_pipeline_operator(*src_pipeline, *upstream_producer);

  attach_port(sample_op, *repo, src_pipeline);

  add_int_batches(sample_op, *repo, *space, 1, rows_per_batch);
  auto waiting_hint = sample_op.get_next_task_hint();
  REQUIRE(waiting_hint.has_value());
  REQUIRE(waiting_hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
  REQUIRE(waiting_hint->producer == upstream_producer.get());

  add_int_batches(sample_op, *repo, *space, 1, rows_per_batch);
  auto ready_hint = sample_op.get_next_task_hint();
  REQUIRE(ready_hint.has_value());
  REQUIRE(ready_hint->hint == TaskCreationHint::READY);
  REQUIRE(ready_hint->producer == &sample_op);
}

TEST_CASE("sirius_physical_sort_sample is ready when upstream finished with empty repo",
          "[physical_sort_sample]")
{
  auto sample_op = make_sort_sample(100000);
  auto repo      = std::make_unique<cucascade::shared_data_repository>();

  const sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  auto src_pipeline = std::make_shared<mock_gpu_pipeline>(build_ctx);
  src_pipeline->set_finished(false);
  attach_port(sample_op, *repo, src_pipeline);

  SECTION("not distributed")
  {
    src_pipeline->set_finished(true);
    // Upstream finished but produced no batches — must not block waiting for sample bytes.
    auto hint = sample_op.get_next_task_hint();
    REQUIRE(hint.has_value());
    REQUIRE(hint->hint == TaskCreationHint::READY);
    REQUIRE(hint->producer == &sample_op);

    // No batches to pull; execute() should still be able to mark boundaries done.
    REQUIRE(sample_op.get_next_task_input_data() == nullptr);
  }

  SECTION("with a cross-worker hook: two tasks with no input, the second once every process shared")
  {
    auto* space = get_default_gpu_space();
    REQUIRE(space != nullptr);
    auto hook           = std::make_shared<recording_boundaries>();
    hook->others_shared = false;
    sample_op.set_cross_worker_boundaries(hook);
    CHECK(sample_op.cross_worker_boundaries() == hook.get());
    CHECK(static_cast<bool>(hook->wake));

    // The boundary tasks are owed before upstream finishes, but the first cannot run yet.
    CHECK_FALSE(sample_op.all_ports_empty());
    CHECK(sample_op.get_next_task_input_data() == nullptr);

    input_free_operator_data unclaimed{0};
    CHECK_THROWS_WITH(sample_op.execute(unclaimed, cudf::get_default_stream()),
                      Catch::Matchers::ContainsSubstring("NOT_DONE without a task claim"));
    src_pipeline->set_finished(true);
    auto hint = sample_op.get_next_task_hint();
    REQUIRE(hint.has_value());
    CHECK(hint->hint == TaskCreationHint::READY);

    // The first task takes no batch, and no other task is created beside it.
    auto share = sample_op.get_next_task_input_data();
    REQUIRE(share != nullptr);
    CHECK(share->get_type() == operator_data_type::INPUT_FREE);
    CHECK(sample_op.get_next_task_input_data() == nullptr);
    CHECK_FALSE(sample_op.get_next_task_hint().has_value());

    // The boundary task is claimed: the hook can no longer change.
    CHECK_THROWS_AS(sample_op.set_cross_worker_boundaries(std::make_shared<recording_boundaries>()),
                    std::logic_error);
    CHECK_THROWS_AS(sample_op.set_cross_worker_boundaries(nullptr), std::logic_error);
    CHECK(sample_op.cross_worker_boundaries() == hook.get());

    prepare(*share, *space);
    auto shared = sample_op.execute(*share, cudf::get_default_stream());
    CHECK(batch_count(*shared) == 0);
    REQUIRE(hook->key_columns.size() == 1);
    CHECK(hook->key_columns[0] == 0);
    CHECK(hook->num_parts[0] == 1);

    // This process has shared its sample. The task has ended, and nothing waits for the other
    // processes but the pipeline, which stays open.
    CHECK_FALSE(sample_op.boundaries_computed());
    CHECK_FALSE(sample_op.all_ports_empty());
    CHECK_FALSE(sample_op.get_next_task_hint().has_value());
    CHECK(sample_op.get_next_task_input_data() == nullptr);
    CHECK(hook->made == 0);

    // Every process has shared: the task that makes the boundaries.
    hook->others_shared = true;
    hint                = sample_op.get_next_task_hint();
    REQUIRE(hint.has_value());
    CHECK(hint->hint == TaskCreationHint::READY);
    CHECK(hint->producer == &sample_op);
    CHECK_THROWS_WITH(sample_op.execute(*share, cudf::get_default_stream()),
                      Catch::Matchers::ContainsSubstring("SHARED without a task claim"));
    CHECK(hook->made == 0);
    auto boundaries = sample_op.get_next_task_input_data();
    REQUIRE(boundaries != nullptr);
    CHECK(boundaries->get_type() == operator_data_type::INPUT_FREE);
    CHECK(sample_op.get_next_task_input_data() == nullptr);
    CHECK_FALSE(sample_op.get_next_task_hint().has_value());

    prepare(*boundaries, *space);
    auto made = sample_op.execute(*boundaries, cudf::get_default_stream());
    CHECK(batch_count(*made) == 0);
    CHECK(hook->made == 1);
    CHECK(hook->key_columns.size() == 1);
    CHECK(sample_op.boundaries_computed());
    CHECK(sample_op.get_num_partitions() == 1);
    // The layout holds what the first task learned of the sample.
    CHECK(sample_op.get_range_sample_stats().complete_input);
    CHECK(sample_op.get_range_sample_stats().est_source == "measured");
    CHECK(sample_op.all_ports_empty());
    CHECK_THROWS_AS(sample_op.set_cross_worker_boundaries(nullptr), std::logic_error);
    CHECK(sample_op.cross_worker_boundaries() == hook.get());
  }
}

TEST_CASE("sirius_physical_sort_sample keeps its input statistics when no key row was kept",
          "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  constexpr uint64_t max_partition_bytes = 1 << 20;
  auto sample_op                         = make_sort_sample(0, max_partition_bytes);
  auto repo                              = std::make_unique<cucascade::shared_data_repository>();
  feed(sample_op, *repo, make_numeric_batch<int32_t>(*space, {}, cudf::type_id::INT32));

  const sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  auto src_pipeline = std::make_shared<mock_gpu_pipeline>(build_ctx);
  src_pipeline->set_finished(true);
  attach_port(sample_op, *repo, src_pipeline);

  auto input = sample_op.get_next_task_input_data();
  REQUIRE(input != nullptr);
  REQUIRE(batch_count(*input) == 1);
  (void)sample_op.execute(*input, cudf::get_default_stream());
  REQUIRE(sample_op.boundaries_computed());
  CHECK(sample_op.get_num_partitions() == 1);

  auto const& stats = sample_op.get_range_sample_stats();
  CHECK(stats.complete_input);
  CHECK(stats.est_source == "measured");
  CHECK(stats.sample_batches == 1);
  CHECK(stats.sample_rows == 0);
  CHECK(stats.sample_key_rows == 0);
  CHECK(stats.target_range_bytes == max_partition_bytes);
  CHECK(stats.num_ranges == 1);
}

TEST_CASE(
  "sirius_physical_sort_sample with a cross-worker hook keeps its batches until the "
  "boundaries are made",
  "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto sample_op = make_sort_sample(0);
  auto repo      = std::make_unique<cucascade::shared_data_repository>();
  auto hook      = std::make_shared<recording_boundaries>();
  sample_op.set_cross_worker_boundaries(hook);

  const sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  auto src_pipeline = std::make_shared<mock_gpu_pipeline>(build_ctx);
  attach_port(sample_op, *repo, src_pipeline);
  add_int_batches(sample_op, *repo, *space, 2, 1000);
  src_pipeline->set_finished(true);

  // Neither boundary task takes a batch: both stay in the port, where they can be spilled.
  auto share = sample_op.get_next_task_input_data();
  REQUIRE(share != nullptr);
  CHECK(share->get_type() == operator_data_type::INPUT_FREE);
  prepare(*share, *space);
  CHECK(batch_count(*sample_op.execute(*share, cudf::get_default_stream())) == 0);
  REQUIRE(hook->key_columns.size() == 1);
  CHECK(hook->key_columns[0] == 1);
  CHECK(repo->total_size() == 2);

  auto boundaries = sample_op.get_next_task_input_data();
  REQUIRE(boundaries != nullptr);
  CHECK(boundaries->get_type() == operator_data_type::INPUT_FREE);
  prepare(*boundaries, *space);
  CHECK(batch_count(*sample_op.execute(*boundaries, cudf::get_default_stream())) == 0);
  REQUIRE(sample_op.boundaries_computed());
  CHECK(repo->total_size() == 2);
  CHECK(sample_op.get_input_batch_count() == 0);

  // Then one batch at a time, passed through.
  for (int i = 0; i < 2; ++i) {
    auto input = sample_op.get_next_task_input_data();
    REQUIRE(input != nullptr);
    CHECK(batch_count(*input) == 1);
    CHECK(batch_count(*sample_op.execute(*input, cudf::get_default_stream())) == 1);
  }
  CHECK(sample_op.get_input_batch_count() == 2);
  CHECK(sample_op.get_next_task_input_data() == nullptr);
  CHECK(sample_op.all_ports_empty());
  CHECK(hook->made == 1);

  // A batch never reaches the operator before the boundaries are made.
  auto early = make_sort_sample(0);
  early.set_cross_worker_boundaries(std::make_shared<recording_boundaries>());
  std::vector<std::shared_ptr<cucascade::data_batch>> const one{
    make_numeric_batch<int32_t>(*space, {1, 2, 3}, cudf::type_id::INT32)};
  pipelineable_operator_data const batch{one};
  CHECK_THROWS_AS(early.execute(batch, cudf::get_default_stream()), sirius::internal_exception);
}

TEST_CASE(
  "sirius_physical_sort_partition fails on a batch that arrives before a cross-worker sample has "
  "its boundaries",
  "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto sample_op = make_sort_sample(100000);
  auto repo      = std::make_unique<cucascade::shared_data_repository>();
  const sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  auto src_pipeline = std::make_shared<mock_gpu_pipeline>(build_ctx);
  src_pipeline->set_finished(true);
  attach_port(sample_op, *repo, src_pipeline);

  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(0, duckdb::LogicalType::INTEGER));
  sirius_physical_sort_partition partition_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    std::move(orders),
    {},
    1000);
  partition_op.set_range_layout(sample_op.range_layout());
  std::vector<std::shared_ptr<cucascade::data_batch>> const one{
    make_numeric_batch<int32_t>(*space, {1, 2, 3}, cudf::type_id::INT32)};
  pipelineable_operator_data const batch{one};
  pipelineable_operator_data const none{std::vector<std::shared_ptr<cucascade::data_batch>>{}};

  // A sample that stands alone: the batch passes through as one range.
  CHECK(batch_count(*partition_op.execute(batch, cudf::get_default_stream())) == 1);

  sample_op.set_cross_worker_boundaries(std::make_shared<recording_boundaries>());
  CHECK_THROWS_AS(partition_op.execute(batch, cudf::get_default_stream()),
                  sirius::internal_exception);
  CHECK(batch_count(*partition_op.execute(none, cudf::get_default_stream())) == 0);

  // The two boundary tasks: this worker shares its sample, then makes the boundaries.
  for (int task = 0; task < 2; ++task) {
    auto boundary = sample_op.get_next_task_input_data();
    REQUIRE(boundary != nullptr);
    prepare(*boundary, *space);
    (void)sample_op.execute(*boundary, cudf::get_default_stream());
  }
  REQUIRE(sample_op.boundaries_computed());
  CHECK(batch_count(*partition_op.execute(batch, cudf::get_default_stream())) == 1);
}

TEST_CASE("sirius_physical_sort_sample with no input ends with one partition, whatever its keys",
          "[physical_sort_sample]")
{
  // A key that is not a column reference fails only once there is a sample to cut.
  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.emplace_back(
    duckdb::OrderType::ASCENDING,
    duckdb::OrderByNullType::NULLS_LAST,
    duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::INTEGER(1)));
  sirius_physical_sort_sample sample_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    std::move(orders),
    1000,
    sirius::op::split_equal_keys::no);
  pipelineable_operator_data empty{std::vector<std::shared_ptr<cucascade::data_batch>>{}};
  REQUIRE_NOTHROW(sample_op.execute(empty, cudf::get_default_stream()));
  CHECK(sample_op.boundaries_computed());
  CHECK(sample_op.get_num_partitions() == 1);
}

TEST_CASE("sirius_physical_sort_sample get_next_task_hint returns nullopt while scheduled",
          "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  constexpr uint64_t threshold         = 6144;
  constexpr std::size_t rows_per_batch = 1000;

  auto sample_op = make_sort_sample(threshold);
  auto repo      = std::make_unique<cucascade::shared_data_repository>();
  add_int_batches(sample_op, *repo, *space, 2, rows_per_batch);
  attach_port(sample_op, *repo);

  REQUIRE(sample_op.get_next_task_hint()->hint == TaskCreationHint::READY);
  REQUIRE(sample_op.get_next_task_input_data() != nullptr);
  REQUIRE_FALSE(sample_op.get_next_task_hint().has_value());
}

TEST_CASE("sirius_physical_sort_sample samples all input when upstream finished below threshold",
          "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  constexpr uint64_t threshold         = 100000;
  constexpr int num_batches            = 3;
  constexpr std::size_t rows_per_batch = 1000;

  auto sample_op = make_sort_sample(threshold);
  auto repo      = std::make_unique<cucascade::shared_data_repository>();
  add_int_batches(sample_op, *repo, *space, num_batches, rows_per_batch);

  const sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  auto src_pipeline = std::make_shared<mock_gpu_pipeline>(build_ctx);
  attach_port(sample_op, *repo, src_pipeline);
  REQUIRE(sample_op.get_next_task_input_data() == nullptr);

  src_pipeline->set_finished(true);
  auto ready_hint = sample_op.get_next_task_hint();
  REQUIRE(ready_hint.has_value());
  REQUIRE(ready_hint->hint == TaskCreationHint::READY);

  auto result = sample_op.get_next_task_input_data();
  REQUIRE(result != nullptr);
  REQUIRE(batch_count(*result) == 1);
  REQUIRE(sample_op.get_next_task_input_data() == nullptr);

  (void)sample_op.execute(*result, cudf::get_default_stream());
  REQUIRE(sample_op.boundaries_computed());
  auto const& stats = sample_op.get_range_sample_stats();
  CHECK(stats.complete_input);
  CHECK(stats.est_source == "measured");
  CHECK(stats.sample_batches == static_cast<std::size_t>(num_batches));
  CHECK(stats.sample_rows == num_batches * rows_per_batch);

  // The batches the boundary task left behind pass through.
  for (int b = 1; b < num_batches; ++b) {
    auto next = sample_op.get_next_task_input_data();
    REQUIRE(next != nullptr);
    CHECK(batch_count(*next) == 1);
  }
  REQUIRE(sample_op.get_next_task_input_data() == nullptr);
}

TEST_CASE("sirius_physical_sort_sample sizes the boundary task for the kept key rows",
          "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  auto sample_op = make_sort_sample(0);
  auto repo      = std::make_unique<cucascade::shared_data_repository>();
  add_int_batches(sample_op, *repo, *space, 3, 1000);

  const sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  auto src_pipeline = std::make_shared<mock_gpu_pipeline>(build_ctx);
  src_pipeline->set_finished(true);
  attach_port(sample_op, *repo, src_pipeline);

  // Before the boundary task is claimed the operator is sized as any other.
  input_stats const one_batch{.num_batches = 1, .bytes = 4096};
  CHECK(sample_op.no_history_peak_memory_estimate(one_batch) == 2 * one_batch.bytes);

  auto boundary = sample_op.get_next_task_input_data();
  REQUIRE(boundary != nullptr);
  REQUIRE(batch_count(*boundary) == 1);
  // Its peak is not that of a task on one batch, so it stays out of the pipeline's memory history.
  CHECK(boundary->exclude_from_memory_history());
  CHECK(boundary->get_estimated_size_in_bytes() > 0);
  auto const key_bytes = sample_op.key_sample()->host_key_bytes();
  REQUIRE(key_bytes > 0);
  // The batch as any task takes it, and the kept key rows on the GPU twice.
  CHECK(sample_op.no_history_peak_memory_estimate(one_batch) ==
        2 * one_batch.bytes + 2 * key_bytes);

  (void)sample_op.execute(*boundary, cudf::get_default_stream());
  REQUIRE(sample_op.boundaries_computed());

  // The later tasks are ordinary again.
  auto next = sample_op.get_next_task_input_data();
  REQUIRE(next != nullptr);
  CHECK_FALSE(next->exclude_from_memory_history());
  CHECK(sample_op.no_history_peak_memory_estimate(one_batch) == 2 * one_batch.bytes);
}

TEST_CASE("sirius_physical_sort_sample sizes the task that makes shared boundaries from the hook",
          "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  auto sample_op = make_sort_sample(0);
  auto repo      = std::make_unique<cucascade::shared_data_repository>();
  add_int_batches(sample_op, *repo, *space, 3, 1000);

  const sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  auto src_pipeline = std::make_shared<mock_gpu_pipeline>(build_ctx);
  src_pipeline->set_finished(true);
  attach_port(sample_op, *repo, src_pipeline);
  auto hook = std::make_shared<recording_boundaries>();
  sample_op.set_cross_worker_boundaries(hook);

  input_stats const no_batch{.type = operator_data_type::INPUT_FREE};

  // The first task: the kept key rows on the GPU twice.
  auto share = sample_op.get_next_task_input_data();
  REQUIRE(share != nullptr);
  auto const key_bytes = sample_op.key_sample()->host_key_bytes();
  REQUIRE(key_bytes > 0);
  auto const first = sample_op.no_history_peak_memory_estimate(no_batch);
  prepare(*share, *space);
  (void)sample_op.execute(*share, cudf::get_default_stream());

  // The second: the key rows are gone, and it holds what the hook makes of every sample.
  auto boundaries = sample_op.get_next_task_input_data();
  REQUIRE(boundaries != nullptr);
  auto const without_samples = sample_op.no_history_peak_memory_estimate(no_batch);
  CHECK(first == without_samples + 2 * key_bytes);
  hook->peak_bytes = std::size_t{48} << 20;
  CHECK(sample_op.no_history_peak_memory_estimate(no_batch) == without_samples + hook->peak_bytes);
}

TEST_CASE("sirius_physical_sort_sample fails in place of the boundary task when the sharing failed",
          "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  auto sample_op = make_sort_sample(0);
  auto repo      = std::make_unique<cucascade::shared_data_repository>();
  add_int_batches(sample_op, *repo, *space, 1, 1000);

  const sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  auto src_pipeline = std::make_shared<mock_gpu_pipeline>(build_ctx);
  src_pipeline->set_finished(true);
  attach_port(sample_op, *repo, src_pipeline);
  auto hook = std::make_shared<recording_boundaries>();
  sample_op.set_cross_worker_boundaries(hook);

  auto share = sample_op.get_next_task_input_data();
  REQUIRE(share != nullptr);
  prepare(*share, *space);
  (void)sample_op.execute(*share, cudf::get_default_stream());

  // The sharing failed, as when a worker misses the time limit: no task is made to say so, so the
  // error waits for no GPU memory.
  hook->failure = std::make_exception_ptr(std::runtime_error("injected sharing failure"));
  CHECK_THROWS_WITH(sample_op.get_next_task_input_data(),
                    Catch::Matchers::ContainsSubstring("injected sharing failure"));
  CHECK(hook->made == 0);
  CHECK_FALSE(sample_op.boundaries_computed());
  CHECK_FALSE(sample_op.all_ports_empty());
}

TEST_CASE("sirius_physical_sort_sample waits for all its input when sort_sample_bytes is 0",
          "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  auto sample_op = make_sort_sample(/*sort_sample_bytes=*/0);
  auto repo      = std::make_unique<cucascade::shared_data_repository>();

  const sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  auto src_pipeline      = std::make_shared<mock_gpu_pipeline>(build_ctx);
  auto upstream_producer = duckdb::make_uniq<sirius::op::test_physical_operator>(
    SiriusPhysicalOperatorType::ORDER_BY,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    1000);
  sirius::pipeline::sirius_pipeline_build_state build_state;
  build_state.add_pipeline_operator(*src_pipeline, *upstream_producer);
  attach_port(sample_op, *repo, src_pipeline);

  // However much input was handed over, the boundary task waits for the last of it.
  constexpr int num_batches = 3;
  add_int_batches(sample_op, *repo, *space, num_batches, 1000);
  auto waiting_hint = sample_op.get_next_task_hint();
  REQUIRE(waiting_hint.has_value());
  CHECK(waiting_hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
  CHECK(sample_op.get_next_task_input_data() == nullptr);

  src_pipeline->set_finished(true);
  auto ready_hint = sample_op.get_next_task_hint();
  REQUIRE(ready_hint.has_value());
  CHECK(ready_hint->hint == TaskCreationHint::READY);
  auto input = sample_op.get_next_task_input_data();
  REQUIRE(input != nullptr);
  (void)sample_op.execute(*input, cudf::get_default_stream());
  CHECK(sample_op.get_range_sample_stats().complete_input);
  CHECK(sample_op.get_range_sample_stats().sample_batches == static_cast<std::size_t>(num_batches));
}

TEST_CASE(
  "sirius_physical_sort_sample left at all input samples early once other processes share "
  "its boundaries",
  "[physical_sort_sample]")
{
  constexpr uint64_t early_bytes = 4096;

  SECTION("left at all input")
  {
    auto sample_op = make_sort_sample(/*sort_sample_bytes=*/0);
    sample_op.set_cross_worker_boundaries(std::make_shared<recording_boundaries>(), early_bytes);
    CHECK(sample_op.sort_sample_bytes() == early_bytes);
  }

  SECTION("set to a number of bytes")
  {
    auto sample_op = make_sort_sample(/*sort_sample_bytes=*/512);
    sample_op.set_cross_worker_boundaries(std::make_shared<recording_boundaries>(), early_bytes);
    CHECK(sample_op.sort_sample_bytes() == 512);
  }

  SECTION("no bytes given")
  {
    auto sample_op = make_sort_sample(/*sort_sample_bytes=*/0);
    sample_op.set_cross_worker_boundaries(std::make_shared<recording_boundaries>());
    CHECK(sample_op.sort_sample_bytes() == 0);
  }
}

TEST_CASE("sirius_physical_sort_sample merges pre-sorted batches for partition boundaries",
          "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  constexpr std::size_t rows_per_batch = 50;
  std::vector<int32_t> high_keys(rows_per_batch);
  std::iota(high_keys.begin(), high_keys.end(), 50);
  std::vector<int32_t> low_keys(rows_per_batch);
  std::iota(low_keys.begin(), low_keys.end(), 0);

  auto batch_high = make_numeric_batch<int32_t>(*space, high_keys, cudf::type_id::INT32);
  auto batch_low  = make_numeric_batch<int32_t>(*space, low_keys, cudf::type_id::INT32);

  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(0, duckdb::LogicalType::INTEGER));

  // Force two partitions from estimated total size vs max_partition_bytes.
  sirius_physical_sort_sample sample_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    std::move(orders),
    1000,
    sirius::op::split_equal_keys::no,
    1'000'000,
    2500,
    sirius::config::DEFAULT_MAX_SORT_PARTITION_MEMORY_FRACTION);

  auto const stream = cudf::get_default_stream();
  sirius::test::sort_range::keep_key_rows(sample_op, {batch_high, batch_low}, stream);
  auto output = sample_op.execute(pipelineable_operator_data({batch_high, batch_low}), stream);
  REQUIRE(output != nullptr);
  REQUIRE(sample_op.boundaries_computed());
  REQUIRE(sample_op.get_num_partitions() == 2);
  REQUIRE(sample_op.get_partition_boundaries().num_rows() == 1);

  const auto boundary_key =
    read_int32_column(sample_op.get_partition_boundaries().view().column(0), 0);
  REQUIRE(boundary_key == 50);
}

TEST_CASE("sirius_physical_sort_sample sizes a complete input from its actual bytes",
          "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  constexpr std::size_t rows_per_batch = 30;
  std::vector<int32_t> values(rows_per_batch);
  std::iota(values.begin(), values.end(), 0);
  auto batch = make_numeric_batch<int32_t>(*space, values, cudf::type_id::INT32);
  std::size_t batch_bytes;
  {
    auto read_only = batch->to_read_only();
    batch_bytes    = read_only.get_data()->get_size_in_bytes();
  }

  auto sample_op = make_sort_sample(/*sort_sample_bytes=*/batch_bytes,
                                    /*max_partition_bytes=*/batch_bytes - 1);
  auto repo      = std::make_unique<cucascade::shared_data_repository>();
  feed(sample_op, *repo, std::move(batch));

  const sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  auto src_pipeline = std::make_shared<mock_gpu_pipeline>(build_ctx);
  src_pipeline->set_finished(true);
  attach_port(sample_op, *repo, src_pipeline);

  REQUIRE(sample_op.get_next_task_hint()->hint == TaskCreationHint::READY);
  auto input = sample_op.get_next_task_input_data();
  REQUIRE(input != nullptr);
  REQUIRE(repo->all_empty());

  (void)sample_op.execute(*input, cudf::get_default_stream());
  CHECK(sample_op.get_num_partitions() == 2);
  CHECK(sample_op.get_partition_boundaries().num_rows() == 1);
}

TEST_CASE("sirius_physical_sort_sample sizes partial input without duplicate boundaries",
          "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  constexpr std::size_t rows_per_batch = 30;
  bool upstream_finished               = false;
  int num_batches                      = 1;
  bool expect_repo_empty               = true;
  SECTION("upstream is unfinished")
  {
    upstream_finished = false;
    num_batches       = 1;
    expect_repo_empty = true;
  }
  SECTION("upstream is finished with a batch still waiting")
  {
    upstream_finished = true;
    num_batches       = 2;
    expect_repo_empty = false;
  }

  std::vector<int32_t> values(rows_per_batch);
  std::iota(values.begin(), values.end(), 0);
  auto first_batch = make_numeric_batch<int32_t>(*space, values, cudf::type_id::INT32);
  std::size_t batch_bytes;
  {
    auto read_only = first_batch->to_read_only();
    batch_bytes    = read_only.get_data()->get_size_in_bytes();
  }

  auto sample_op = make_sort_sample(/*sort_sample_bytes=*/batch_bytes,
                                    /*max_partition_bytes=*/batch_bytes - 1);
  auto repo      = std::make_unique<cucascade::shared_data_repository>();
  feed(sample_op, *repo, std::move(first_batch));
  if (num_batches > 1) {
    add_int_batches(sample_op, *repo, *space, num_batches - 1, rows_per_batch);
  }

  const sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  auto src_pipeline = std::make_shared<mock_gpu_pipeline>(build_ctx);
  src_pipeline->set_finished(upstream_finished);
  attach_port(sample_op, *repo, src_pipeline);

  REQUIRE(sample_op.get_next_task_hint()->hint == TaskCreationHint::READY);
  auto input = sample_op.get_next_task_input_data();
  REQUIRE(input != nullptr);
  REQUIRE(repo->all_empty() == expect_repo_empty);

  (void)sample_op.execute(*input, cudf::get_default_stream());
  auto const expected_ranges = upstream_finished ? 3 : rows_per_batch;
  CHECK(sample_op.get_num_partitions() == expected_ranges);
  CHECK(sample_op.get_partition_boundaries().num_rows() == expected_ranges - 1);
}

TEST_CASE("sirius_physical_sort_sample scales planner bytes by sampled rows",
          "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  constexpr std::size_t rows_per_batch = 30;
  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(0, duckdb::LogicalType::INTEGER));
  auto sample_op = sirius_physical_sort_sample(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    std::move(orders),
    /*estimated_cardinality=*/75,
    sirius::op::split_equal_keys::no,
    /*sort_sample_bytes=*/rows_per_batch * sizeof(int32_t),
    /*max_partition_bytes=*/100);
  auto repo = std::make_unique<cucascade::shared_data_repository>();
  add_int_batches(sample_op, *repo, *space, 1, rows_per_batch);

  const sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  auto src_pipeline = std::make_shared<mock_gpu_pipeline>(build_ctx);
  src_pipeline->set_finished(false);
  attach_port(sample_op, *repo, src_pipeline);

  REQUIRE(sample_op.get_next_task_hint()->hint == TaskCreationHint::READY);
  auto input = sample_op.get_next_task_input_data();
  REQUIRE(input != nullptr);
  (void)sample_op.execute(*input, cudf::get_default_stream());
  CHECK(sample_op.get_num_partitions() == 3);
  CHECK(sample_op.get_range_sample_stats().est_source == "planner");
}

TEST_CASE("a distributed sort shares observed rows separately from a projected total",
          "[physical_sort_sample]")
{
  struct projected_scan : test_physical_operator {
    explicit projected_scan(bool local)
      : test_physical_operator(SiriusPhysicalOperatorType::GPU_SCAN, {}, 0), local(local)
    {
    }
    bool local;
    std::optional<std::size_t> total_source_input_bytes() const override
    {
      if (local) { return 16'384; }
      return std::nullopt;
    }
    std::optional<std::size_t> total_source_output_bytes() const override { return 16'384; }
  } scan{GENERATE(false, true)};
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  const sirius::pipeline::pipeline_build_context ctx{nullptr};
  auto source = std::make_shared<mock_gpu_pipeline>(ctx);
  sirius::pipeline::sirius_pipeline_build_state build;
  for (int i = 0; i < 4; ++i) {
    source->get_memory_history().record({256, 512, 256});
  }
  build.set_pipeline_source(*source, scan);
  build.set_pipeline_sink(*source, sirius::optional_ptr<sirius_physical_operator>(&scan), 0);

  cucascade::shared_data_repository repo;
  auto sample = make_sort_sample(1, 1024, split_equal_keys::yes);
  auto hook   = std::make_shared<recording_boundaries>();
  sample.set_cross_worker_boundaries(hook);
  attach_port(sample, repo, source);
  add_int_batches(sample, repo, *space, 1, 256);
  auto task = sample.get_next_task_input_data();
  REQUIRE(task != nullptr);
  prepare(*task, *space);
  (void)sample.execute(*task, cudf::get_default_stream());

  if (scan.local) {
    CHECK(hook->input.local == sirius::exchange::input_size{16'384, 4'096});
    CHECK(hook->input.observed_rows == 256);
    CHECK(hook->input.planner == sirius::exchange::input_size{});
  } else {
    CHECK(hook->input.local == sirius::exchange::input_size{1'024, 256});
    CHECK(hook->input.planner == sirius::exchange::input_size{16'384, 4'096});
    CHECK_FALSE(hook->input.observed_rows.has_value());
  }
  // The plan's own rows go with it, as the planner gave them.
  CHECK(hook->plan_rows == 1'000);

  // The task that makes the boundaries puts what the first learned of the sample in the layout.
  auto boundaries = sample.get_next_task_input_data();
  REQUIRE(boundaries != nullptr);
  prepare(*boundaries, *space);
  (void)sample.execute(*boundaries, cudf::get_default_stream());
  CHECK(sample.get_range_sample_stats().est_source == "projected");
}

TEST_CASE("sirius_physical_sort_sample records key-row stride", "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  bool const capped = GENERATE(false, true);
  auto sample_op    = make_sort_sample(1000, 30000);
  if (capped) { sample_op.set_max_sample_key_rows(4096); }
  auto repo = std::make_unique<cucascade::shared_data_repository>();
  attach_port(sample_op, *repo);
  add_int_batches(sample_op, *repo, *space, 3, 20000);
  // The cap is fixed once a batch was handed over.
  CHECK_THROWS_AS(sample_op.set_max_sample_key_rows(8192), std::logic_error);
  auto input = sample_op.get_next_task_input_data();
  REQUIRE(input != nullptr);
  (void)sample_op.execute(*input, cudf::get_default_stream());
  auto const& stats = sample_op.get_range_sample_stats();
  CHECK(stats.sample_rows == 60000);
  // Every row fits the default cap; 4096 rows leave room for every 16th row of each batch.
  CHECK(stats.sample_stride == (capped ? std::size_t{16} : std::size_t{1}));
  CHECK(stats.sample_key_rows == (capped ? std::size_t{3750} : std::size_t{60000}));
}

TEST_CASE("sirius_physical_sort_sample picks the same boundaries from all input in any order",
          "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const stream = cudf::get_default_stream();

  struct run {
    int32_t first;
    std::size_t rows;
  };
  std::vector<run> const runs{{0, 1000}, {10000, 300}, {20000, 2500}, {30000, 3}};
  std::vector<std::shared_ptr<cucascade::data_batch>> batches;
  std::size_t bytes = 0;
  for (auto const& r : runs) {
    std::vector<int32_t> values(r.rows);
    std::iota(values.begin(), values.end(), r.first);
    batches.push_back(make_numeric_batch<int32_t>(*space, values, cudf::type_id::INT32));
    bytes += batches.back()->to_read_only().get_data()->get_size_in_bytes();
  }
  bool const reversed = GENERATE(false, true);
  if (reversed) { std::reverse(batches.begin(), batches.end()); }

  // A quarter of the input per range, from all the input.
  auto sample_op = make_sort_sample(/*sort_sample_bytes=*/0,
                                    /*max_partition_bytes=*/(bytes + 3) / 4);
  cucascade::shared_data_repository repo;
  auto source =
    std::make_shared<mock_gpu_pipeline>(sirius::pipeline::pipeline_build_context{nullptr});
  attach_port(sample_op, repo, source);
  for (auto const& batch : batches) {
    feed(sample_op, repo, batch);
  }
  REQUIRE(sample_op.get_next_task_input_data() == nullptr);

  source->set_finished(true);
  auto input = sample_op.get_next_task_input_data();
  REQUIRE(input != nullptr);
  (void)sample_op.execute(*input, stream);

  auto const& stats = sample_op.get_range_sample_stats();
  CHECK(stats.complete_input);
  CHECK(stats.sample_batches == 4);
  CHECK(stats.sample_rows == 3803);
  CHECK(stats.sample_key_rows == 3803);
  CHECK(stats.sample_stride == 1);
  REQUIRE(sample_op.get_num_partitions() == 4);
  CHECK(copy_column_to_host<int32_t>(sample_op.get_partition_boundaries().view().column(0)) ==
        std::vector<int32_t>{950, 20601, 21552});
}

TEST_CASE("Sort range count respects bytes, rows, and sample size", "[physical_sort_sample]")
{
  CHECK(choose_sort_range_count(800, 100, 100, 100) == 8);
  CHECK(choose_sort_range_count(10, 6000000000ULL, 100, 6000000000ULL) == 6);
  CHECK(choose_sort_range_count(10, 6000000000ULL, 0, 6000000000ULL) == 6);
  CHECK(choose_sort_range_count(1000, 100, 100, 3) == 3);
}

namespace {

constexpr std::size_t kGiB = std::size_t{1} << 30;

/// Inputs of an auto-sized sort of 1 KiB rows whose ranges all take the windowed merge.
sort_range_inputs range_inputs(std::size_t data_gib,
                               std::size_t limit_gib,
                               std::size_t concurrency,
                               std::size_t gpus = 1)
{
  sort_range_inputs in;
  in.total_bytes              = data_gib * kGiB;
  in.total_rows               = in.total_bytes / 1024;
  in.sample_rows              = in.total_rows;
  in.avg_batch_bytes          = 128 * (std::size_t{1} << 20);
  in.gpu_limit_bytes          = limit_gib * kGiB;
  in.gpu_available_bytes      = limit_gib * kGiB;
  in.memory_fraction          = 0.33;
  in.policy.auto_sizing       = true;
  in.policy.merge_concurrency = concurrency;
  in.policy.num_gpus          = gpus;
  in.policy.windowed_only     = true;
  return in;
}

}  // namespace

TEST_CASE("sort range choice: an explicit range size decides alone",
          "[physical_sort_sample][sort_range_choice]")
{
  auto in            = range_inputs(32, 80, 4);
  in.max_range_bytes = 4 * kGiB;
  auto choice        = choose_sort_ranges(in);
  CHECK(choice.num_ranges == 8);
  CHECK(choice.target_range_bytes == 4 * kGiB);
  CHECK(std::string(choice.rule) == "max_sort_partition_bytes");

  // Also when it asks for fewer ranges than the automatic rule would give.
  in.max_range_bytes = 64 * kGiB;
  CHECK(choose_sort_ranges(in).num_ranges == 1);
  // And with auto sizing off.
  in.policy.auto_sizing = false;
  in.max_range_bytes    = 10 * kGiB;
  CHECK(choose_sort_ranges(in).num_ranges == 4);
}

TEST_CASE("sort range choice: without auto sizing the target is a share of the free memory",
          "[physical_sort_sample][sort_range_choice]")
{
  auto in               = range_inputs(32, 80, 4);
  in.policy.auto_sizing = false;
  // 0.33 x 80 GiB = 26.4 GiB per range.
  CHECK(choose_sort_ranges(in).num_ranges == 2);
  CHECK(std::string(choose_sort_ranges(in).rule) == "fraction_of_free");
  // Half of the GPU is in use: the same data gets more ranges.
  in.gpu_available_bytes = 40 * kGiB;
  CHECK(choose_sort_ranges(in).num_ranges == 3);
  // Nothing free: no bound, one range.
  in.gpu_available_bytes = 0;
  CHECK(choose_sort_ranges(in).num_ranges == 1);
  // The GPU limit, the merge route and the concurrency play no part.
  in                    = range_inputs(160, 160, 16, 2);
  in.policy.auto_sizing = false;
  CHECK(choose_sort_ranges(in).num_ranges == 4);
  in.gpu_limit_bytes = 16 * kGiB;
  CHECK(choose_sort_ranges(in).num_ranges == 4);
}

TEST_CASE("sort range choice: without auto sizing the count is choose_sort_range_count's",
          "[physical_sort_sample][sort_range_choice]")
{
  struct sizes {
    std::size_t bytes;
    std::size_t rows;
    std::size_t sample_rows;
    std::size_t available;
    std::size_t override_bytes;
    double fraction;
  };
  auto const s = GENERATE(sizes{800, 100, 100, 300, 0, 0.33},
                          sizes{32 * kGiB, 1 << 20, 4096, 24 * kGiB, 0, 0.33},
                          sizes{32 * kGiB, 1 << 20, 3, 24 * kGiB, 0, 0.1},
                          sizes{10, 6000000000ULL, 6000000000ULL, 80 * kGiB, 0, 0.33},
                          sizes{64 * kGiB, 1 << 24, 1 << 20, 0, 0, 0.33},
                          sizes{64 * kGiB, 1 << 24, 1 << 20, 40 * kGiB, 3 * kGiB, 0.33},
                          sizes{0, 0, 0, 40 * kGiB, 0, 0.33});
  CAPTURE(s.bytes, s.rows, s.sample_rows, s.available, s.override_bytes, s.fraction);

  sort_range_inputs in;
  in.total_bytes         = s.bytes;
  in.total_rows          = s.rows;
  in.sample_rows         = s.sample_rows;
  in.avg_batch_bytes     = 64 << 20;
  in.gpu_limit_bytes     = 80 * kGiB;
  in.gpu_available_bytes = s.available;
  in.max_range_bytes     = s.override_bytes;
  in.memory_fraction     = s.fraction;
  // Everything the automatic rule reads is set, and none of it may count.
  in.policy.merge_concurrency         = 4;
  in.policy.num_gpus                  = 2;
  in.policy.windowed_only             = GENERATE(false, true);
  in.policy.auto_one_shot_range_bytes = 8 * kGiB;

  auto const target = s.override_bytes > 0
                        ? s.override_bytes
                        : static_cast<std::size_t>(static_cast<double>(s.available) * s.fraction);
  auto const choice = choose_sort_ranges(in);
  CHECK(choice.target_range_bytes == target);
  CHECK(choice.num_ranges == choose_sort_range_count(s.bytes, s.rows, target, s.sample_rows));
}

TEST_CASE("sort range choice: the memory term uses the GPU limit, not the free memory",
          "[physical_sort_sample][sort_range_choice]")
{
  // 0.33 x 160 GiB = 52.8 GiB per range.
  auto in = range_inputs(64, 160, 0);
  CHECK(choose_sort_ranges(in).num_ranges == 2);
  CHECK(std::string(choose_sort_ranges(in).rule) == "fraction_of_limit");
  // The count does not move with the memory in use when the boundaries are chosen.
  in.gpu_available_bytes = 30 * kGiB;
  CHECK(choose_sort_ranges(in).num_ranges == 2);
  // The fraction setting still scales it.
  in.memory_fraction = 0.125;
  CHECK(choose_sort_ranges(in).num_ranges == 4);
  // Unknown limit: fall back to the free memory.
  in                 = range_inputs(64, 160, 0);
  in.gpu_limit_bytes = 0;
  CHECK(choose_sort_ranges(in).num_ranges == 2);
}

TEST_CASE("sort range choice: smaller ranges when the sort does not fit the GPUs",
          "[physical_sort_sample][sort_range_choice]")
{
  // The data and its sorted copy fit an 80 GiB GPU up to 40 GiB.
  CHECK(choose_sort_ranges(range_inputs(40, 80, 0)).num_ranges == 2);
  auto choice = choose_sort_ranges(range_inputs(41, 80, 0));
  CHECK(choice.num_ranges == 6);  // ceil(41 / (0.10 x 80))
  CHECK(std::string(choice.rule) == "larger_than_gpu");
  CHECK(choose_sort_ranges(range_inputs(160, 80, 0)).num_ranges == 20);
  // The free memory of the moment plays no part.
  auto in                = range_inputs(160, 80, 0);
  in.gpu_available_bytes = 20 * kGiB;
  CHECK(choose_sort_ranges(in).num_ranges == 20);
  // Two GPUs hold twice as much before ranges shrink.
  CHECK(choose_sort_ranges(range_inputs(80, 80, 0, 2)).num_ranges == 4);
  CHECK(choose_sort_ranges(range_inputs(81, 80, 0, 2)).num_ranges == 11);
  // A fraction setting below sort_range_spill_fraction is kept.
  in                 = range_inputs(160, 80, 0);
  in.memory_fraction = 0.05;
  CHECK(choose_sort_ranges(in).num_ranges == 40);
  CHECK(std::string(choose_sort_ranges(in).rule) == "fraction_of_limit");
  // An estimate that covers four workers: each sorts a quarter of it, which fits up to 160 GiB.
  in                  = range_inputs(160, 80, 0);
  in.estimate_workers = 4;
  choice              = choose_sort_ranges(in);
  CHECK(std::string(choice.rule) == "fraction_of_limit");
  CHECK(choice.target_range_bytes ==
        static_cast<std::size_t>(static_cast<double>(in.gpu_limit_bytes) * in.memory_fraction));
  in.total_bytes = 161 * kGiB;
  choice         = choose_sort_ranges(in);
  CHECK(std::string(choice.rule) == "larger_than_gpu");
  CHECK(
    choice.target_range_bytes ==
    static_cast<std::size_t>(static_cast<double>(in.gpu_limit_bytes) * sort_range_spill_fraction));
}

TEST_CASE("a distributed sort sizes a planner estimate for one worker's share of it",
          "[physical_sort_sample][sort_range_choice]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const limit = space->get_max_memory();
  REQUIRE(limit > 0);

  // The plan expects, over every worker, four times the GPU's limit in 4-byte rows.
  constexpr std::size_t rows_per_batch = 256;
  auto const target_with               = [&](std::size_t workers) {
    cucascade::shared_data_repository repo;
    duckdb::vector<duckdb::BoundOrderByNode> orders;
    orders.push_back(make_order(0, duckdb::LogicalType::INTEGER));
    sirius_physical_sort_sample sample(
      sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
      std::move(orders),
      /*estimated_cardinality=*/limit,
      split_equal_keys::yes,
      /*sort_sample_bytes=*/rows_per_batch * sizeof(int32_t));
    sort_range_policy policy;
    policy.auto_sizing = true;
    policy.num_workers = workers;
    sample.set_range_policy(policy);
    auto hook = std::make_shared<recording_boundaries>();
    sample.set_cross_worker_boundaries(hook);
    auto source =
      std::make_shared<mock_gpu_pipeline>(sirius::pipeline::pipeline_build_context{nullptr});
    source->set_finished(false);
    attach_port(sample, repo, source);
    add_int_batches(sample, repo, *space, 1, rows_per_batch);
    auto task = sample.get_next_task_input_data();
    REQUIRE(task != nullptr);
    prepare(*task, *space);
    (void)sample.execute(*task, cudf::get_default_stream());
    REQUIRE(hook->input.planner.rows > 0);
    return hook->target_range_bytes;
  };
  auto const of_limit = [limit](double fraction) {
    return static_cast<std::size_t>(static_cast<double>(limit) * fraction);
  };
  // In one process the sort does not fit the GPU.
  CHECK(target_with(1) == of_limit(sort_range_spill_fraction));
  // A sixteenth of it does.
  CHECK(target_with(16) == of_limit(sirius::config::DEFAULT_MAX_SORT_PARTITION_MEMORY_FRACTION));
}

TEST_CASE("sort range choice: one range per merge thread on several GPUs",
          "[physical_sort_sample][sort_range_choice]")
{
  // 32 GiB fits one range of a 160 GiB GPU; four executor threads get four ranges.
  auto choice = choose_sort_ranges(range_inputs(32, 160, 4, 2));
  CHECK(choice.num_ranges == 4);
  CHECK(std::string(choice.rule) == "merge_concurrency");
  CHECK(choose_sort_ranges(range_inputs(32, 160, 4, 4)).num_ranges == 4);
  // Not on one GPU.
  CHECK(choose_sort_ranges(range_inputs(32, 160, 4)).num_ranges == 1);
  CHECK(choose_sort_ranges(range_inputs(32, 80, 4)).num_ranges == 2);
  // More threads than sort_range_max_concurrency do not raise it further; fewer lower it.
  CHECK(choose_sort_ranges(range_inputs(64, 160, 16, 2)).num_ranges == sort_range_max_concurrency);
  CHECK(choose_sort_ranges(range_inputs(32, 160, 2, 2)).num_ranges == 2);
  // Small sorts are not split: no range below sort_range_min_concurrency_bytes.
  CHECK(choose_sort_ranges(range_inputs(1, 80, 4, 2)).num_ranges == 1);
  CHECK(choose_sort_ranges(range_inputs(3, 80, 4, 2)).num_ranges == 1);
  CHECK(choose_sort_ranges(range_inputs(4, 80, 4, 2)).num_ranges == 2);
  CHECK(choose_sort_ranges(range_inputs(8, 80, 4, 2)).num_ranges == 4);
  // Small input batches are not cut into pieces below sort_range_min_piece_bytes.
  auto in            = range_inputs(32, 80, 4, 2);
  in.avg_batch_bytes = 3 * sort_range_min_piece_bytes;
  CHECK(choose_sort_ranges(in).num_ranges == 3);
  in.avg_batch_bytes = sort_range_min_piece_bytes / 2;
  CHECK(choose_sort_ranges(in).num_ranges == 2);  // the memory term
  // Only when every range takes the windowed merge.
  in                      = range_inputs(32, 160, 4, 2);
  in.policy.windowed_only = false;
  CHECK(choose_sort_ranges(in).num_ranges == 1);
  // A single thread, or an unknown width, adds nothing to the memory term.
  CHECK(choose_sort_ranges(range_inputs(16, 80, 1, 2)).num_ranges == 1);
  CHECK(choose_sort_ranges(range_inputs(16, 80, 0, 2)).num_ranges == 1);
  // The memory term still wins when it asks for more.
  CHECK(choose_sort_ranges(range_inputs(160, 160, 4, 2)).num_ranges == 4);
  in                 = range_inputs(160, 160, 4, 2);
  in.memory_fraction = 0.1;
  CHECK(choose_sort_ranges(in).num_ranges == 10);
}

TEST_CASE(
  "sort range choice: auto mode keeps ranges that cannot be merged whole together above the "
  "one-shot threshold",
  "[physical_sort_sample][sort_range_choice]")
{
  // An 80 GiB GPU whose 'auto' route merges ranges of up to 13.2 GiB whole.
  auto const auto_inputs = [](std::size_t data_gib) {
    auto in                             = range_inputs(data_gib, 80, 4);
    in.policy.windowed_only             = false;
    in.policy.auto_one_shot_range_bytes = static_cast<std::size_t>(13.2 * kGiB);
    return in;
  };

  // The memory term alone leaves ranges above the threshold.
  auto in     = auto_inputs(32);
  auto choice = choose_sort_ranges(in);
  CHECK(choice.num_ranges == 2);
  CHECK(std::string(choice.rule) == "fraction_of_limit");

  // Four 8 GiB ranges would be merged whole, four at a time: 4 x 3 x 8 GiB does not fit.
  in.memory_fraction = 0.125;
  choice             = choose_sort_ranges(in);
  CHECK(choice.num_ranges == 2);
  CHECK(std::string(choice.rule) == "windowed_route");
  CHECK(static_cast<double>(in.total_bytes / choice.num_ranges) >=
        sort_range_windowed_route_margin *
          static_cast<double>(in.policy.auto_one_shot_range_bytes));
  // The target is the size of those ranges, so the count a worker of a distributed sort takes
  // from it is the same.
  CHECK(choice.target_range_bytes == 16 * kGiB);
  CHECK(choose_sort_range_count(
          in.total_bytes, in.total_rows, choice.target_range_bytes, in.sample_rows) == 2);

  // Ranges whose one-shot merges fit together are kept.
  in                 = auto_inputs(16);
  in.memory_fraction = 0.05;
  CHECK(choose_sort_ranges(in).num_ranges == 4);

  // A sort that does not fit the GPU: as many ranges as stay clear of the threshold.
  CHECK(choose_sort_ranges(auto_inputs(64)).num_ranges == 4);
  choice = choose_sort_ranges(auto_inputs(160));
  CHECK(choice.num_ranges == 10);
  CHECK(std::string(choice.rule) == "windowed_route");
  CHECK(choice.target_range_bytes == 16 * kGiB);
  // Less data than one such range: one range, and a target that stays clear of the threshold.
  in                                  = auto_inputs(32);
  in.memory_fraction                  = 0.125;
  in.policy.auto_one_shot_range_bytes = 40 * kGiB;
  choice                              = choose_sort_ranges(in);
  CHECK(choice.num_ranges == 1);
  CHECK(std::string(choice.rule) == "windowed_route");
  CHECK(choice.target_range_bytes ==
        static_cast<std::size_t>(static_cast<double>(in.policy.auto_one_shot_range_bytes) *
                                 sort_range_windowed_route_margin));

  // Other modes, and an unknown threshold, are not affected.
  in                      = auto_inputs(160);
  in.policy.windowed_only = true;
  CHECK(choose_sort_ranges(in).num_ranges == 20);
  in                                  = auto_inputs(160);
  in.policy.auto_one_shot_range_bytes = 0;
  CHECK(choose_sort_ranges(in).num_ranges == 20);
}

TEST_CASE("sort range choice: one-shot ranges fit the GPU with their merge temporaries",
          "[physical_sort_sample][sort_range_choice]")
{
  // 36 GiB of 16-byte rows under 80 GiB: the fraction alone gives 2 ranges of 18 GiB, and two
  // one-shot merges of 3.5 x 18 GiB do not fit. One-shot sizing: 80 / (3.5 x 2) = 11.4 GiB.
  auto in                 = range_inputs(36, 80, 4);
  in.total_rows           = in.total_bytes / 16;
  in.sample_rows          = in.total_rows;
  in.policy.windowed_only = false;
  in.policy.one_shot_only = true;
  auto choice             = choose_sort_ranges(in);
  CHECK(choice.num_ranges == 4);
  CHECK(std::string(choice.rule) == "one_shot_memory");
  auto const range_bytes = in.total_bytes / choice.num_ranges;
  auto const range_rows  = in.total_rows / choice.num_ranges;
  CHECK(2 * (3 * range_bytes + 8 * range_rows) <= in.gpu_limit_bytes);
  // Wider rows need less per byte: 3 + 8/64 instead of 3.5.
  in.total_rows  = in.total_bytes / 64;
  in.sample_rows = in.total_rows;
  CHECK(choose_sort_ranges(in).num_ranges == 3);
  // Not applied to the windowed and automatic routes.
  in.policy.one_shot_only = false;
  CHECK(choose_sort_ranges(in).num_ranges == 2);
  // A sort that does not fit the GPU takes the larger of the two counts.
  in                      = range_inputs(160, 80, 4);
  in.policy.windowed_only = false;
  in.policy.one_shot_only = true;
  CHECK(choose_sort_ranges(in).num_ranges == 20);
}

TEST_CASE("sort range choice: every rule is bounded by the rows of a range and of the sample",
          "[physical_sort_sample][sort_range_choice]")
{
  // 5 billion 4-byte rows are 18.6 GiB: one range by memory under a 160 GiB limit, and five by
  // the rows a range may hold.
  auto in        = range_inputs(1, 160, 4);
  in.total_rows  = 5'000'000'000;
  in.total_bytes = in.total_rows * 4;
  in.sample_rows = in.total_rows;

  SECTION("windowed mode")
  {
    CHECK(choose_sort_ranges(in).num_ranges == 5);
    CHECK(in.total_rows / 5 <= max_sort_rows_per_range);
    // At the bound, and with an unknown row count: no effect.
    in.total_rows  = max_sort_rows_per_range;
    in.total_bytes = in.total_rows * 4;
    CHECK(choose_sort_ranges(in).num_ranges == 1);
    in.total_rows = 0;
    CHECK(choose_sort_ranges(in).num_ranges == 1);
  }
  SECTION("auto mode")
  {
    in.policy.windowed_only             = false;
    in.policy.auto_one_shot_range_bytes = GENERATE(std::size_t{0}, 10 * kGiB, 26 * kGiB);
    CHECK(choose_sort_ranges(in).num_ranges == 5);
  }
  SECTION("one_shot mode")
  {
    in.policy.windowed_only = false;
    in.policy.one_shot_only = true;
    CHECK(choose_sort_ranges(in).num_ranges == 5);
  }
  SECTION("no more ranges than sampled rows")
  {
    in             = range_inputs(160, 80, 0);
    in.sample_rows = 7;
    CHECK(choose_sort_ranges(in).num_ranges == 7);
    in.sample_rows = 0;
    CHECK(choose_sort_ranges(in).num_ranges == 1);
  }
}

TEST_CASE("Sort boundary diagnostic failure preserves completed distributed boundaries",
          "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const stream      = cudf::get_default_stream();
  bool const empty_input = GENERATE(false, true);
  // What the diagnostic's allocation throws: cudaSuccess stands for rmm::out_of_memory, any
  // other status for a thrust::system_error with that code.
  auto const status = GENERATE(
    cudaSuccess, cudaErrorLaunchOutOfResources, cudaErrorInvalidValue, cudaErrorIllegalAddress);
  // A task retries on out-of-memory and on retryable launch errors.
  bool const task_would_retry = status == cudaSuccess || sirius::is_retryable_launch_error(status);

  // Arm the allocator only after the hook succeeds, so the failure is in the diagnostic,
  // not in sampling or boundary construction. Like the real collective, the hook is one-shot.
  // The upstream is the space's allocator: a reference to the current resource would point
  // into the slot that the guard below replaces.
  sirius::test::tracked_scan_resource resource(space->get_default_allocator(), stream);
  if (status != cudaSuccess) {
    resource.state->failure = std::make_exception_ptr(
      thrust::system_error(status, thrust::cuda_category(), "injected diagnostic failure"));
  }
  class one_shot_boundaries final : public cross_worker_sort_boundaries {
   public:
    one_shot_boundaries(std::unique_ptr<cudf::table> boundaries,
                        std::shared_ptr<sirius::test::tracked_scan_resource::counters> counters)
      : boundaries_(std::move(boundaries)), counters_(std::move(counters))
    {
    }
    void share(request const&, ::cuda::stream_ref) override { ++shares; }
    [[nodiscard]] bool ready() const override { return shares != 0; }
    void on_ready(std::function<void()>) override {}
    void throw_if_failed() const override {}
    [[nodiscard]] std::size_t make_peak_bytes() const override { return 0; }
    sort_boundaries make(::cuda::stream_ref) override
    {
      if (++calls != 1) { throw std::logic_error("boundary collective repeated"); }
      counters_->fail_at = counters_->attempts;
      return {3, std::move(boundaries_)};
    }
    std::size_t shares = 0;
    std::size_t calls  = 0;

   private:
    std::unique_ptr<cudf::table> boundaries_;
    std::shared_ptr<sirius::test::tracked_scan_resource::counters> counters_;
  };

  auto boundary_batch = make_numeric_batch<int32_t>(*space, {10, 20}, cudf::type_id::INT32);
  auto hook           = std::make_shared<one_shot_boundaries>(
    std::make_unique<cudf::table>(
      sirius::get_cudf_table_view(*boundary_batch), stream, space->get_default_allocator()),
    resource.state);
  auto sample = make_sort_sample(1024, 40);
  sample.set_cross_worker_boundaries(hook);
  cucascade::shared_data_repository repo;
  if (!empty_input) { add_int_batches(sample, repo, *space, 1, 30); }
  auto source =
    std::make_shared<mock_gpu_pipeline>(sirius::pipeline::pipeline_build_context{nullptr});
  source->set_finished(true);
  attach_port(sample, repo, source);
  // The task that shares this process's sample, then the one that makes the boundaries.
  auto share = sample.get_next_task_input_data();
  REQUIRE(share != nullptr);
  prepare(*share, *space);
  REQUIRE_NOTHROW(sample.execute(*share, stream));
  REQUIRE(hook->shares == 1);
  auto input = sample.get_next_task_input_data();
  REQUIRE(input != nullptr);
  prepare(*input, *space);

  // Restore the process-wide resource even if a REQUIRE fails.
  struct resource_guard {
    ::cuda::mr::any_resource<::cuda::mr::device_accessible> previous;
    ~resource_guard() { (void)cudf::set_current_device_resource(std::move(previous)); }
  } guard{cudf::set_current_device_resource(
    ::cuda::mr::any_resource<::cuda::mr::device_accessible>{resource})};

  if (!task_would_retry) {
    // Any other error still propagates.
    REQUIRE_THROWS_AS(sample.execute(*input, stream), thrust::system_error);
    CHECK(resource.state->attempts > resource.state->fail_at);
    CHECK_FALSE(sample.boundaries_computed());
    return;
  }

  std::unique_ptr<operator_data> output;
  REQUIRE_NOTHROW(output = sample.execute(*input, stream));
  CHECK(resource.state->attempts > resource.state->fail_at);
  REQUIRE(sample.boundaries_computed());
  CHECK(sample.get_num_partitions() == 3);
  CHECK_FALSE(sample.get_range_sample_stats().repeated_boundaries.has_value());
  REQUIRE(sample.get_partition_boundaries().num_rows() == 2);
  CHECK(read_int32_column(sample.get_partition_boundaries().view().column(0), 0) == 10);
  CHECK(read_int32_column(sample.get_partition_boundaries().view().column(0), 1) == 20);
  // The boundary tasks take no batch: the input waits in the port.
  CHECK(batch_count(*output) == 0);
  CHECK(repo.total_size() == (empty_input ? 0 : 1));

  // Completed operators pass through on subsequent execution without invoking the hook again.
  REQUIRE_NOTHROW(sample.execute(*input, stream));
  CHECK(hook->calls == 1);
  CHECK(hook->shares == 1);
}

// ---------------------------------------------------------------------------
// Boundary key prefix (boundary_key_count)
// ---------------------------------------------------------------------------

namespace {

/// Two INT32 columns; @p key_valid[i] == false makes column 0 NULL at row i.
std::shared_ptr<cucascade::data_batch> make_prefix_batch(
  memory_space& space,
  std::vector<int32_t> const& key,
  std::vector<bool> const& key_valid,
  std::vector<int32_t> const& value,
  cudf::type_id key_type = cudf::type_id::INT32)
{
  auto mr     = get_resource_ref(space);
  auto stream = default_stream();
  auto size   = static_cast<cudf::size_type>(key.size());

  auto null_mask = cudf::create_null_mask(size, cudf::mask_state::ALL_VALID, stream, mr);
  cudf::size_type null_count = 0;
  for (cudf::size_type i = 0; i < size; ++i) {
    if (!key_valid[i]) {
      cudf::set_null_mask(
        static_cast<cudf::bitmask_type*>(null_mask.data()), i, i + 1, false, stream);
      ++null_count;
    }
  }
  auto key_col = cudf::make_numeric_column(
    cudf::data_type{key_type}, size, std::move(null_mask), null_count, stream, mr);
  if (key_type == cudf::type_id::INT64) {
    std::vector<int64_t> wide(key.begin(), key.end());
    REQUIRE(cudaMemcpy(key_col->mutable_view().data<int64_t>(),
                       wide.data(),
                       sizeof(int64_t) * wide.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
  } else {
    REQUIRE(cudaMemcpy(key_col->mutable_view().data<int32_t>(),
                       key.data(),
                       sizeof(int32_t) * key.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
  }
  auto value_col = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, size, cudf::mask_state::UNALLOCATED, stream, mr);
  REQUIRE(cudaMemcpy(value_col->mutable_view().data<int32_t>(),
                     value.data(),
                     sizeof(int32_t) * value.size(),
                     cudaMemcpyHostToDevice) == cudaSuccess);

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(key_col));
  cols.push_back(std::move(value_col));
  return ::sirius::make_data_batch(std::make_unique<cudf::table>(std::move(cols)),
                                   space,
                                   stream,
                                   ::sirius::telemetry::batch_telemetry_info{});
}

duckdb::vector<duckdb::BoundOrderByNode> two_key_orders(duckdb::OrderType prefix_dir,
                                                        duckdb::OrderByNullType prefix_nulls)
{
  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(0, duckdb::LogicalType::INTEGER, prefix_dir, prefix_nulls));
  orders.push_back(make_order(1, duckdb::LogicalType::INTEGER));
  return orders;
}

auto two_int_types()
{
  return sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER,
                                                                     duckdb::LogicalType::INTEGER});
}

/// Sort @p batch on @p orders with the ORDER_BY operator, as the sort chain does before sampling.
std::shared_ptr<cucascade::data_batch> locally_sorted(
  std::shared_ptr<cucascade::data_batch> batch,
  duckdb::vector<duckdb::BoundOrderByNode> const& orders)
{
  sirius_physical_order order_op(two_int_types(), copy_orders(orders), {0, 1}, 0);
  auto result =
    order_op.execute(pipelineable_operator_data({std::move(batch)}), cudf::get_default_stream());
  auto const& batches = dynamic_cast<const pipelineable_operator_data&>(*result).get_data_batches();
  REQUIRE(batches.size() == 1);
  return batches[0];
}

/// As the boundary task does: the batches give their key rows, then one task computes the
/// boundaries from them.
void compute_boundaries(sirius_physical_sort_sample& sample_op,
                        std::vector<std::shared_ptr<cucascade::data_batch>> const& batches)
{
  sirius::test::sort_range::keep_key_rows(sample_op, batches);
  (void)sample_op.execute(pipelineable_operator_data(batches), cudf::get_default_stream());
}

/// A sample operator over two INT32 keys that cuts the input into as many ranges as it can.
/// Without @p split it keeps equal keys together, as the sort under a framed window does.
sirius_physical_sort_sample make_fine_two_key_sample(
  duckdb::vector<duckdb::BoundOrderByNode> orders,
  std::size_t estimated_cardinality,
  sirius::op::split_equal_keys split = sirius::op::split_equal_keys::no)
{
  return sirius_physical_sort_sample(two_int_types(),
                                     std::move(orders),
                                     estimated_cardinality,
                                     split,
                                     /*sort_sample_bytes=*/1'000'000,
                                     /*max_partition_bytes=*/1);
}

// The split policy has no default: the constructors that predate it no longer exist.
static_assert(!std::is_constructible_v<sirius_physical_sort_sample,
                                       duckdb::vector<sirius::logical_type>,
                                       duckdb::vector<duckdb::BoundOrderByNode>,
                                       std::size_t>);
static_assert(!std::is_constructible_v<sirius_physical_sort_sample,
                                       duckdb::vector<sirius::logical_type>,
                                       duckdb::vector<duckdb::BoundOrderByNode>,
                                       std::size_t,
                                       uint64_t,
                                       uint64_t>);
static_assert(!std::is_constructible_v<sirius_physical_sort_sample,
                                       duckdb::vector<sirius::logical_type>,
                                       duckdb::vector<duckdb::BoundOrderByNode>,
                                       std::size_t,
                                       bool>);
static_assert(std::is_constructible_v<sirius_physical_sort_sample,
                                      duckdb::vector<sirius::logical_type>,
                                      duckdb::vector<duckdb::BoundOrderByNode>,
                                      std::size_t,
                                      sirius::op::split_equal_keys>);
static_assert(
  !std::is_constructible_v<sirius_physical_sort_sample, sirius::op::sirius_physical_order*>);
static_assert(!std::is_constructible_v<sirius_physical_sort_sample,
                                       sirius::op::sirius_physical_order*,
                                       uint64_t,
                                       uint64_t>);
static_assert(std::is_constructible_v<sirius_physical_sort_sample,
                                      sirius::op::sirius_physical_order*,
                                      sirius::op::split_equal_keys>);

}  // namespace

TEST_CASE("sirius_physical_sort_sample splits equal keys only on the full sort key",
          "[physical_sort_sample]")
{
  auto orders = two_key_orders(duckdb::OrderType::ASCENDING, duckdb::OrderByNullType::NULLS_LAST);
  auto split = make_fine_two_key_sample(copy_orders(orders), 10, sirius::op::split_equal_keys::yes);
  CHECK(split.split_equal_keys() == sirius::op::split_equal_keys::yes);
  CHECK_THROWS_AS(split.set_boundary_key_count(1), std::invalid_argument);
  CHECK(split.boundary_key_count() == 2);
  split.set_boundary_key_count(2);
  CHECK(split.boundary_key_count() == 2);

  // A boundary on every sort key does not imply splitting: the policy is independent.
  auto whole = make_fine_two_key_sample(copy_orders(orders), 10, sirius::op::split_equal_keys::no);
  CHECK(whole.split_equal_keys() == sirius::op::split_equal_keys::no);
  whole.set_boundary_key_count(2);
  whole.set_boundary_key_count(1);
  CHECK(whole.boundary_key_count() == 1);
}

TEST_CASE("sirius_physical_sort_sample rejects invalid boundary key counts",
          "[physical_sort_sample]")
{
  auto sample_op = make_fine_two_key_sample(
    two_key_orders(duckdb::OrderType::ASCENDING, duckdb::OrderByNullType::NULLS_LAST), 10);
  CHECK(sample_op.boundary_key_count() == 2);
  CHECK_THROWS_AS(sample_op.set_boundary_key_count(0), std::invalid_argument);
  CHECK_THROWS_AS(sample_op.set_boundary_key_count(3), std::invalid_argument);
  sample_op.set_boundary_key_count(1);
  CHECK(sample_op.boundary_key_count() == 1);
  sample_op.set_boundary_key_count(2);
  CHECK(sample_op.boundary_key_count() == 2);
}

TEST_CASE("sirius_physical_sort_sample computes distinct boundaries on its boundary keys",
          "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  // 100 rows, prefix key i / 10 (10 distinct values), second key i.
  constexpr int rows = 100;
  std::vector<int32_t> key(rows), value(rows);
  for (int i = 0; i < rows; ++i) {
    key[i]   = i / 10;
    value[i] = i;
  }
  auto orders = two_key_orders(duckdb::OrderType::ASCENDING, duckdb::OrderByNullType::NULLS_LAST);
  auto batch  = make_prefix_batch(*space, key, std::vector<bool>(rows, true), value);

  SECTION("default count uses every key and keeps distinct boundaries")
  {
    auto sample_op = make_fine_two_key_sample(copy_orders(orders), rows);
    compute_boundaries(sample_op, {batch});
    REQUIRE(sample_op.get_num_partitions() == rows);
    auto const& boundaries = sample_op.get_partition_boundaries();
    CHECK(boundaries.num_columns() == 2);
    CHECK(boundaries.num_rows() == rows - 1);
  }

  SECTION("a prefix of one key holds one column and drops repeated values")
  {
    auto sample_op = make_fine_two_key_sample(copy_orders(orders), rows);
    sample_op.set_boundary_key_count(1);
    compute_boundaries(sample_op, {batch});
    auto const& boundaries = sample_op.get_partition_boundaries();
    REQUIRE(boundaries.num_columns() == 1);
    auto host = copy_column_to_host<int32_t>(boundaries.view().column(0));
    // Boundary indices are 1..99, so every prefix value 0..9 appears exactly once.
    CHECK(host == std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
    CHECK(sample_op.get_num_partitions() == host.size() + 1);
  }

  SECTION("one prefix value covering most of the sample leaves few boundaries")
  {
    std::vector<int32_t> skewed(rows, 5);
    skewed[rows - 1]  = 9;
    auto skewed_batch = make_prefix_batch(*space, skewed, std::vector<bool>(rows, true), value);
    auto sample_op    = make_fine_two_key_sample(copy_orders(orders), rows);
    sample_op.set_boundary_key_count(1);
    compute_boundaries(sample_op, {skewed_batch});
    auto host = copy_column_to_host<int32_t>(sample_op.get_partition_boundaries().view().column(0));
    CHECK(host == std::vector<int32_t>{5, 9});
    CHECK(sample_op.get_num_partitions() == 3);
  }

  SECTION("repeated boundaries are dropped on the full key too")
  {
    // Every row repeats its full key ten times, so the 99 quantiles hold 10 distinct rows.
    std::vector<int32_t> repeated(rows, 0);
    auto repeated_batch = make_prefix_batch(*space, key, std::vector<bool>(rows, true), repeated);
    auto sample_op      = make_fine_two_key_sample(copy_orders(orders), rows);
    compute_boundaries(sample_op, {repeated_batch});
    auto const& boundaries = sample_op.get_partition_boundaries();
    REQUIRE(boundaries.num_columns() == 2);
    CHECK(copy_column_to_host<int32_t>(boundaries.view().column(0)) ==
          std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
    CHECK(sample_op.get_num_partitions() == 11);
    CHECK(sample_op.get_equal_key_fractions().empty());
    CHECK(sample_op.get_range_sample_stats().repeated_boundaries == 89);
  }

  SECTION("repeated boundaries that carry fractions all stay")
  {
    // The same input with splitting on: the repeats are different cuts inside a run of equal
    // keys, so every boundary stays, aligned with its fraction.
    std::vector<int32_t> repeated(rows, 0);
    auto repeated_batch = make_prefix_batch(*space, key, std::vector<bool>(rows, true), repeated);
    auto sample_op =
      make_fine_two_key_sample(copy_orders(orders), rows, sirius::op::split_equal_keys::yes);
    compute_boundaries(sample_op, {repeated_batch});
    auto const& boundaries = sample_op.get_partition_boundaries();
    REQUIRE(boundaries.num_columns() == 2);
    CHECK(boundaries.num_rows() == rows - 1);
    CHECK(sample_op.get_equal_key_fractions().size() == rows - 1);
    CHECK(sample_op.get_num_partitions() == rows);
    auto const& stats = sample_op.get_range_sample_stats();
    CHECK(stats.split_equal_keys);
    CHECK(stats.repeated_boundaries == 89);
    CHECK(stats.split_boundaries > 0);
  }
}

TEST_CASE("sirius_physical_sort_partition never splits tied rows on the full key",
          "[physical_sort_sample][physical_sort_partition]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  // One INT32 key with five distinct values over three sorted batches, cut on the full key.
  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(0, duckdb::LogicalType::INTEGER));
  auto types =
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});
  std::vector<std::shared_ptr<cucascade::data_batch>> batches;
  for (int b = 0; b < 3; ++b) {
    std::vector<int32_t> values(100);
    for (int i = 0; i < 100; ++i) {
      values[i] = (b * 100 + i) % 5;
    }
    std::sort(values.begin(), values.end());
    batches.push_back(make_numeric_batch<int32_t>(*space, values, cudf::type_id::INT32));
  }
  sirius_physical_sort_sample sample_op(
    types, copy_orders(orders), 300, sirius::op::split_equal_keys::no, 1'000'000, 1);
  compute_boundaries(sample_op, batches);
  CHECK(sample_op.boundary_key_count() == 1);
  // Boundaries 0..4: range 0 is empty, since the first boundary is the smallest value.
  CHECK(sample_op.get_num_partitions() == 6);

  sirius_physical_sort_partition partition_op(types, copy_orders(orders), {0}, 0);
  partition_op.set_range_layout(sample_op.range_layout());
  std::map<int32_t, std::set<std::size_t>> ranges_of_value;
  for (auto const& batch : batches) {
    auto output =
      partition_op.execute(pipelineable_operator_data({batch}), cudf::get_default_stream());
    auto const& slices = dynamic_cast<const sort_partition_output&>(*output);
    for (std::size_t i = 0; i < slices.get_data_batches().size(); ++i) {
      auto table = sirius::get_cudf_table_view(*slices.get_data_batches()[i]);
      for (auto value : copy_column_to_host<int32_t>(table.column(0))) {
        ranges_of_value[value].insert(slices.partitions[i]);
      }
    }
  }
  REQUIRE(ranges_of_value.size() == 5);
  for (auto const& [value, ranges] : ranges_of_value) {
    INFO("value " << value);
    CHECK(ranges.size() == 1);
  }
}

TEST_CASE("sirius_physical_sort_partition never splits rows tied on a key prefix",
          "[physical_sort_sample][physical_sort_partition]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  auto prefix_dir   = duckdb::OrderType::ASCENDING;
  auto prefix_nulls = duckdb::OrderByNullType::NULLS_FIRST;
  SECTION("ascending, nulls first") {}
  SECTION("ascending, nulls last") { prefix_nulls = duckdb::OrderByNullType::NULLS_LAST; }
  SECTION("descending, nulls first") { prefix_dir = duckdb::OrderType::DESCENDING; }
  SECTION("descending, nulls last")
  {
    prefix_dir   = duckdb::OrderType::DESCENDING;
    prefix_nulls = duckdb::OrderByNullType::NULLS_LAST;
  }
  auto orders = two_key_orders(prefix_dir, prefix_nulls);

  // Three batches, prefix key i % 7 with NULLs at i % 11 == 0, second key unique.
  constexpr int num_batches = 3;
  constexpr int rows        = 200;
  std::vector<std::shared_ptr<cucascade::data_batch>> sorted;
  for (int b = 0; b < num_batches; ++b) {
    std::vector<int32_t> key(rows), value(rows);
    std::vector<bool> valid(rows);
    for (int i = 0; i < rows; ++i) {
      int const global = b * rows + i;
      key[i]           = global % 7;
      valid[i]         = global % 11 != 0;
      value[i]         = global;
    }
    sorted.push_back(locally_sorted(make_prefix_batch(*space, key, valid, value), orders));
  }

  auto sample_op = make_fine_two_key_sample(copy_orders(orders), num_batches * rows);
  sample_op.set_boundary_key_count(1);
  compute_boundaries(sample_op, sorted);
  REQUIRE(sample_op.get_num_partitions() > 1);
  // Eight distinct prefix values including NULL.
  CHECK(sample_op.get_num_partitions() <= 9);

  sirius_physical_sort_partition partition_op(two_int_types(), copy_orders(orders), {0, 1}, 0);
  partition_op.set_range_layout(sample_op.range_layout());

  std::map<std::optional<int32_t>, std::set<std::size_t>> ranges_of_prefix;
  std::size_t total_rows = 0;
  for (auto const& batch : sorted) {
    auto output =
      partition_op.execute(pipelineable_operator_data({batch}), cudf::get_default_stream());
    auto const& slices      = dynamic_cast<const sort_partition_output&>(*output);
    auto const& out_batches = slices.get_data_batches();
    REQUIRE(out_batches.size() == slices.partitions.size());
    for (std::size_t i = 0; i < out_batches.size(); ++i) {
      REQUIRE(slices.partitions[i] < sample_op.get_num_partitions());
      auto table = sirius::get_cudf_table_view(*out_batches[i]);
      auto keys  = copy_column_to_host<int32_t>(table.column(0));
      auto valid = table.column(0).nullable() ? copy_validity_to_host(table.column(0))
                                              : std::vector<bool>(keys.size(), true);
      total_rows += keys.size();
      for (std::size_t r = 0; r < keys.size(); ++r) {
        std::optional<int32_t> prefix = valid[r] ? std::optional<int32_t>{keys[r]} : std::nullopt;
        ranges_of_prefix[prefix].insert(slices.partitions[i]);
      }
    }
  }
  CHECK(total_rows == num_batches * rows);
  CHECK(ranges_of_prefix.size() == 8);
  CHECK(ranges_of_prefix.count(std::nullopt) == 1);
  for (auto const& [prefix, ranges] : ranges_of_prefix) {
    INFO("prefix " << (prefix ? std::to_string(*prefix) : std::string{"NULL"}));
    CHECK(ranges.size() == 1);
  }
}

TEST_CASE("sirius_physical_sort_partition rejects a key type that differs from the boundaries",
          "[physical_sort_sample][physical_sort_partition]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  constexpr int rows = 20;
  std::vector<int32_t> key(rows), value(rows);
  std::iota(key.begin(), key.end(), 0);
  std::iota(value.begin(), value.end(), 0);
  std::vector<bool> valid(rows, true);
  auto orders = two_key_orders(duckdb::OrderType::ASCENDING, duckdb::OrderByNullType::NULLS_LAST);

  auto sample_op = make_fine_two_key_sample(copy_orders(orders), rows);
  sample_op.set_boundary_key_count(1);
  compute_boundaries(sample_op, {make_prefix_batch(*space, key, valid, value)});
  REQUIRE(sample_op.get_num_partitions() > 1);

  sirius_physical_sort_partition partition_op(two_int_types(), copy_orders(orders), {0, 1}, 0);
  partition_op.set_range_layout(sample_op.range_layout());
  auto wide = make_prefix_batch(*space, key, valid, value, cudf::type_id::INT64);
  CHECK_THROWS_AS(
    partition_op.execute(pipelineable_operator_data({wide}), cudf::get_default_stream()),
    sirius::internal_exception);
}

TEST_CASE(
  "sirius_physical_sort_sample asks a cross-worker hook to split equal keys and keeps "
  "its fractions",
  "[physical_sort_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const stream = cudf::get_default_stream();
  bool const split  = GENERATE(false, true);
  CAPTURE(split);

  // Two boundaries on one key, with fractions only when the operator asks for the split.
  class splitting_boundaries final : public cross_worker_sort_boundaries {
   public:
    explicit splitting_boundaries(std::unique_ptr<cudf::table> boundaries)
      : boundaries_(std::move(boundaries))
    {
    }
    void share(request const& request, ::cuda::stream_ref) override
    {
      asked = request.split_equal_keys;
      ++shares;
    }
    [[nodiscard]] bool ready() const override { return shares != 0; }
    void on_ready(std::function<void()>) override {}
    void throw_if_failed() const override {}
    [[nodiscard]] std::size_t make_peak_bytes() const override { return 0; }
    sort_boundaries make(::cuda::stream_ref) override
    {
      return {
        3, std::move(boundaries_), asked ? std::vector<double>{0.25, 0.75} : std::vector<double>{}};
    }
    bool asked         = false;
    std::size_t shares = 0;

   private:
    std::unique_ptr<cudf::table> boundaries_;
  };

  auto boundary_batch = make_numeric_batch<int32_t>(*space, {20, 20}, cudf::type_id::INT32);
  auto hook           = std::make_shared<splitting_boundaries>(std::make_unique<cudf::table>(
    sirius::get_cudf_table_view(*boundary_batch), stream, space->get_default_allocator()));
  auto sample         = make_sort_sample(
    1024, 40, split ? sirius::op::split_equal_keys::yes : sirius::op::split_equal_keys::no);
  sample.set_cross_worker_boundaries(hook);
  cucascade::shared_data_repository repo;
  add_int_batches(sample, repo, *space, 1, 30);
  auto source =
    std::make_shared<mock_gpu_pipeline>(sirius::pipeline::pipeline_build_context{nullptr});
  source->set_finished(true);
  attach_port(sample, repo, source);

  // The task that shares this process's sample, then the one that makes the boundaries.
  auto share = sample.get_next_task_input_data();
  REQUIRE(share != nullptr);
  prepare(*share, *space);
  REQUIRE_NOTHROW(sample.execute(*share, stream));
  REQUIRE(hook->shares == 1);
  CHECK(hook->asked == split);
  auto second = sample.get_next_task_input_data();
  REQUIRE(second != nullptr);
  prepare(*second, *space);
  REQUIRE_NOTHROW(sample.execute(*second, stream));

  REQUIRE(sample.boundaries_computed());
  auto const stats = sample.get_range_sample_stats();
  CHECK(stats.split_equal_keys == split);
  if (split) {
    // Each fraction is its own cut inside the key, so the repeated boundary stays.
    CHECK(sample.get_num_partitions() == 3);
    CHECK(sample.get_equal_key_fractions() == std::vector<double>{0.25, 0.75});
    CHECK(stats.split_boundaries == 2);
  } else {
    CHECK(sample.get_num_partitions() == 2);
    CHECK(sample.get_equal_key_fractions().empty());
    CHECK(stats.split_boundaries == 0);
  }
}

TEST_CASE("sirius_physical_sort_partition cuts on a boundary key held once as on its copies",
          "[physical_sort_sample][physical_sort_partition]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const stream = cudf::get_default_stream();
  // Three boundaries cut the rows equal to one key at a quarter, a half and three quarters. The
  // hook hands that key once, with the row that is each boundary's key, or once for each
  // boundary.
  bool const shared = GENERATE(false, true);
  CAPTURE(shared);

  class quartering_boundaries final : public cross_worker_sort_boundaries {
   public:
    quartering_boundaries(std::unique_ptr<cudf::table> boundaries, bool shared)
      : boundaries_(std::move(boundaries)), shared_(shared)
    {
    }
    void share(request const&, ::cuda::stream_ref) override { ++shares; }
    [[nodiscard]] bool ready() const override { return shares != 0; }
    void on_ready(std::function<void()>) override {}
    void throw_if_failed() const override {}
    [[nodiscard]] std::size_t make_peak_bytes() const override { return 0; }
    sort_boundaries make(::cuda::stream_ref) override
    {
      return {4,
              std::move(boundaries_),
              {0.25, 0.5, 0.75},
              shared_ ? std::vector<cudf::size_type>{0, 0, 0} : std::vector<cudf::size_type>{}};
    }
    std::size_t shares = 0;

   private:
    std::unique_ptr<cudf::table> boundaries_;
    bool shared_;
  };

  auto boundary_batch = make_numeric_batch<int32_t>(
    *space,
    shared ? std::vector<int32_t>{20} : std::vector<int32_t>{20, 20, 20},
    cudf::type_id::INT32);
  auto hook = std::make_shared<quartering_boundaries>(
    std::make_unique<cudf::table>(
      sirius::get_cudf_table_view(*boundary_batch), stream, space->get_default_allocator()),
    shared);
  auto sample = make_sort_sample(1024, 40, sirius::op::split_equal_keys::yes);
  sample.set_cross_worker_boundaries(hook);
  cucascade::shared_data_repository repo;
  add_int_batches(sample, repo, *space, 1, 30);
  auto source =
    std::make_shared<mock_gpu_pipeline>(sirius::pipeline::pipeline_build_context{nullptr});
  source->set_finished(true);
  attach_port(sample, repo, source);

  // The task that shares this process's sample, then the one that makes the boundaries.
  auto share = sample.get_next_task_input_data();
  REQUIRE(share != nullptr);
  prepare(*share, *space);
  REQUIRE_NOTHROW(sample.execute(*share, stream));
  auto second = sample.get_next_task_input_data();
  REQUIRE(second != nullptr);
  prepare(*second, *space);
  REQUIRE_NOTHROW(sample.execute(*second, stream));

  REQUIRE(sample.boundaries_computed());
  CHECK(sample.get_num_partitions() == 4);
  CHECK(sample.get_partition_boundaries().num_rows() == (shared ? 1 : 3));
  CHECK(sample.get_boundary_rows() ==
        (shared ? std::vector<cudf::size_type>{0, 0, 0} : std::vector<cudf::size_type>{}));
  CHECK(sample.get_equal_key_fractions() == std::vector<double>{0.25, 0.5, 0.75});
  // Either way two boundaries repeat the first one's key.
  CHECK(sample.get_range_sample_stats().repeated_boundaries == 2);

  // A sorted batch: 100 rows of the key, between ten rows below it and ten above.
  std::vector<int32_t> values(10, 10);
  values.insert(values.end(), 100, 20);
  values.insert(values.end(), 10, 30);
  auto batch = make_numeric_batch<int32_t>(*space, values, cudf::type_id::INT32);
  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(0, duckdb::LogicalType::INTEGER));
  sirius_physical_sort_partition partition_op(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    copy_orders(orders),
    {0},
    0);
  partition_op.set_range_layout(sample.range_layout());
  auto output        = partition_op.execute(pipelineable_operator_data({batch}), stream);
  auto const& slices = dynamic_cast<const sort_partition_output&>(*output);
  std::map<std::size_t, std::size_t> rows_of_range;
  for (std::size_t i = 0; i < slices.get_data_batches().size(); ++i) {
    rows_of_range[slices.partitions[i]] += static_cast<std::size_t>(
      sirius::get_cudf_table_view(*slices.get_data_batches()[i]).num_rows());
  }
  // The rows below the key with its first quarter, two more quarters, and the last quarter with
  // the rows above the key.
  CHECK(rows_of_range == std::map<std::size_t, std::size_t>{{0, 35}, {1, 25}, {2, 25}, {3, 35}});
}

// Behind a range exchange a task takes a group of pieces. Each range then leaves one sorted run,
// not one slice per piece.
TEST_CASE("sirius_physical_sort_partition sorts the slices of several batches into one run a range",
          "[physical_sort_sample][physical_sort_partition]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  constexpr int32_t sample_rows = 24'000;
  constexpr int32_t batch_rows  = 10'000;
  constexpr int32_t num_batches = 5;
  auto const wanted_ranges      = GENERATE(std::size_t{2}, std::size_t{8});
  CAPTURE(wanted_ranges);

  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(0, duckdb::LogicalType::INTEGER));
  auto types =
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});

  // The boundaries come from one batch holding every key once.
  std::vector<int32_t> sample_keys(sample_rows);
  std::iota(sample_keys.begin(), sample_keys.end(), 0);
  auto const sample_batch = make_numeric_batch<int32_t>(*space, sample_keys, cudf::type_id::INT32);
  auto const sample_bytes = sample_batch->to_read_only().get_data()->get_size_in_bytes();
  sirius_physical_sort_sample sample_op(types,
                                        copy_orders(orders),
                                        sample_rows,
                                        sirius::op::split_equal_keys::no,
                                        sample_bytes,
                                        (sample_bytes + wanted_ranges - 1) / wanted_ranges);
  compute_boundaries(sample_op, {sample_batch});
  auto const ranges = sample_op.get_num_partitions();
  REQUIRE(ranges > 1);

  // Sorted batches that interleave: batch b holds the keys congruent to b.
  std::vector<std::shared_ptr<cucascade::data_batch>> batches;
  std::vector<int32_t> all_keys;
  for (int32_t b = 0; b < num_batches; ++b) {
    std::vector<int32_t> keys(batch_rows);
    for (int32_t i = 0; i < batch_rows; ++i) {
      keys[i] = (i * (sample_rows / 1000) / (batch_rows / 1000)) / num_batches * num_batches + b;
    }
    all_keys.insert(all_keys.end(), keys.begin(), keys.end());
    batches.push_back(make_numeric_batch<int32_t>(*space, keys, cudf::type_id::INT32));
  }
  std::sort(all_keys.begin(), all_keys.end());

  sirius_physical_sort_partition partition_op(types, copy_orders(orders), {0}, sample_rows);
  partition_op.set_range_layout(sample_op.range_layout());
  auto output =
    partition_op.execute(pipelineable_operator_data(batches), cudf::get_default_stream());
  auto const& runs = dynamic_cast<const sort_partition_output&>(*output);
  REQUIRE(runs.get_data_batches().size() == runs.partitions.size());
  // One run per range, in range order: their concatenation is every input row, sorted.
  REQUIRE(runs.partitions.size() == ranges);
  std::vector<int32_t> seen;
  for (std::size_t i = 0; i < runs.partitions.size(); ++i) {
    REQUIRE(runs.partitions[i] == i);
    auto const table = sirius::get_cudf_table_view(*runs.get_data_batches()[i]);
    auto const keys  = copy_column_to_host<int32_t>(table.column(0));
    seen.insert(seen.end(), keys.begin(), keys.end());
  }
  REQUIRE(seen == all_keys);

  // A task with one batch still leaves one slice of it per range.
  auto single =
    partition_op.execute(pipelineable_operator_data({batches[0]}), cudf::get_default_stream());
  CHECK(dynamic_cast<const sort_partition_output&>(*single).partitions.size() == ranges);

  // So does a retried task for each of its batches: nothing is concatenated and sorted again.
  pipelineable_operator_data retried(batches);
  retried.set_delivery({.original_task_id = 1, .retry_count = 1});
  auto again           = partition_op.execute(retried, cudf::get_default_stream());
  auto const& separate = dynamic_cast<const sort_partition_output&>(*again);
  REQUIRE(separate.get_data_batches().size() == separate.partitions.size());
  CHECK(separate.partitions.size() == ranges * static_cast<std::size_t>(num_batches));
  std::vector<int32_t> retried_keys;
  for (std::size_t i = 0; i < separate.partitions.size(); ++i) {
    auto const table = sirius::get_cudf_table_view(*separate.get_data_batches()[i]);
    auto const keys  = copy_column_to_host<int32_t>(table.column(0));
    CHECK(std::is_sorted(keys.begin(), keys.end()));
    retried_keys.insert(retried_keys.end(), keys.begin(), keys.end());
  }
  std::sort(retried_keys.begin(), retried_keys.end());
  CHECK(retried_keys == all_keys);

  partition_op.on_finalize_operator();
}

TEST_CASE("sirius_physical_sort_partition groups the pieces of a range into runs",
          "[physical_sort_sample][physical_sort_partition]")
{
  using piece = sirius_physical_sort_partition::run_piece;
  using runs  = std::vector<std::size_t>;
  // 100 bytes a run, 50 characters a string column.
  auto const plan = [](std::vector<piece> const& pieces, bool separate = false) {
    return sirius_physical_sort_partition::plan_runs(pieces, separate, 100, 50);
  };
  // Pieces are packed in order up to the byte limit.
  CHECK(plan({{40, 4, {}}, {40, 4, {}}, {40, 4, {}}}) == runs{2, 1});
  // A piece larger than the limit is a run of its own.
  CHECK(plan({{500, 4, {}}, {10, 1, {}}}) == runs{1, 1});
  CHECK(plan({{10, 1, {}}, {500, 4, {}}}) == runs{1, 1});
  // The measured characters of each string column count apart from the bytes.
  CHECK(plan({{10, 1, {30, 0}}, {10, 1, {20, 40}}, {10, 1, {1, 20}}}) == runs{2, 1});
  CHECK(plan({{10, 1, {30}}, {10, 1, {30}}}) == runs{1, 1});
  CHECK(plan({{10, 1, {25}}, {10, 1, {25}}}) == runs{2});
  CHECK(plan({{10, 1, {80}}, {10, 1, {1}}}) == runs{1, 1});
  // cuDF's row limit.
  auto const most = static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max());
  CHECK(plan({{1, most - 1, {}}, {1, 1, {}}, {1, 1, {}}}) == runs{2, 1});
  // A retried task: every piece is a run.
  CHECK(plan({{10, 1, {}}, {10, 1, {}}, {10, 1, {}}}, true) == runs{1, 1, 1});
  CHECK(plan({}).empty());
}

TEST_CASE("sirius_physical_sort_partition measures the characters of each slice",
          "[physical_sort_sample][physical_sort_partition]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const stream = default_stream();
  auto const mr     = get_resource_ref(*space);

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(make_string_column({"a", "bb", "ccc", "dddd", "", "ffffff"}, stream, mr));
  // Not a string column: its values are never read.
  columns.push_back(cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, 6, cudf::mask_state::UNALLOCATED, stream, mr));
  columns.push_back(make_string_column({"", "", "xy", "", "z", ""}, stream, mr));
  cudf::table const table(std::move(columns));
  using bytes = std::vector<std::vector<std::size_t>>;

  // One entry per slice, holding the string columns in column order.
  CHECK(sirius_physical_sort_partition::string_bytes_by_slice(
          table.view(), {0, 2, 2, 5, 6}, stream, mr) == bytes{{3, 0}, {0, 0}, {7, 3}, {6, 0}});
  // A view that starts inside the columns.
  auto const tail = cudf::slice(table.view(), {1, 6}, stream).front();
  CHECK(sirius_physical_sort_partition::string_bytes_by_slice(tail, {0, 1, 5}, stream, mr) ==
        bytes{{2, 0}, {13, 3}});
  // No string column: nothing to measure.
  auto const numbers = table.view().select({1});
  CHECK(sirius_physical_sort_partition::string_bytes_by_slice(numbers, {0, 6}, stream, mr) ==
        bytes(1));
}

TEST_CASE("sirius_physical_sort_partition sorts a run of several batches on every sort key",
          "[physical_sort_sample][physical_sort_partition]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  // Two batches sorted on (key, value) whose values interleave: the first holds the even values
  // of every key and the second the odd ones. The boundaries are on the key alone.
  constexpr int rows = 100;
  auto orders = two_key_orders(duckdb::OrderType::ASCENDING, duckdb::OrderByNullType::NULLS_LAST);
  std::vector<std::shared_ptr<cucascade::data_batch>> batches;
  for (int b = 0; b < 2; ++b) {
    std::vector<int32_t> key(rows), value(rows);
    for (int i = 0; i < rows; ++i) {
      key[i]   = i / 10;
      value[i] = 2 * (i % 10) + b;
    }
    batches.push_back(make_prefix_batch(*space, key, std::vector<bool>(rows, true), value));
  }

  auto sample_op = make_fine_two_key_sample(copy_orders(orders), 2 * rows);
  sample_op.set_boundary_key_count(1);
  compute_boundaries(sample_op, batches);
  REQUIRE(sample_op.get_num_partitions() > 1);

  sirius_physical_sort_partition partition_op(two_int_types(), copy_orders(orders), {0, 1}, 0);
  partition_op.set_range_layout(sample_op.range_layout());
  auto output =
    partition_op.execute(pipelineable_operator_data(batches), cudf::get_default_stream());
  auto const& runs = dynamic_cast<const sort_partition_output&>(*output);
  REQUIRE(runs.get_data_batches().size() == runs.partitions.size());

  std::size_t total_rows = 0;
  std::set<std::size_t> ranges_seen;
  for (std::size_t i = 0; i < runs.partitions.size(); ++i) {
    // One run per range.
    CHECK(ranges_seen.insert(runs.partitions[i]).second);
    auto const table  = sirius::get_cudf_table_view(*runs.get_data_batches()[i]);
    auto const keys   = copy_column_to_host<int32_t>(table.column(0));
    auto const values = copy_column_to_host<int32_t>(table.column(1));
    total_rows += keys.size();
    for (std::size_t r = 1; r < keys.size(); ++r) {
      INFO("range " << runs.partitions[i] << " row " << r);
      CHECK(std::pair{keys[r - 1], values[r - 1]} <= std::pair{keys[r], values[r]});
    }
  }
  CHECK(total_rows == 2 * rows);
}
