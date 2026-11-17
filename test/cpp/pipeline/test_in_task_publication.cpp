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

#include "catch.hpp"
#include "creator/task_creator.hpp"
#include "memory/defragmenter_oom_policy.hpp"
#include "op/dynamic_filter/hash_join_partition_observer.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_partition.hpp"
#include "operator/dynamic_filter_accumulation_test_utils.hpp"
#include "operator/partition_test_utils.hpp"
#include "operator/partitioned_join_test_utils.hpp"
#include "pipeline/completion_handler.hpp"
#include "pipeline/gpu_pipeline_task.hpp"
#include "pipeline/query_retirement_test_utils.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "pipeline/task_scheduler.hpp"
#include "telemetry-bridge/gen/quent.hpp"
#include "utils/telemetry_utils.hpp"

#include <rmm/aligned.hpp>
#include <rmm/error.hpp>

#include <absl/cleanup/cleanup.h>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace acc      = sirius::test::accumulation;
namespace op       = sirius::op;
namespace op_utils = sirius::test::operator_utils;
namespace pl       = sirius::pipeline;
using acc::wait_until;
using operator_ptr                      = std::unique_ptr<op::operator_data>;
constexpr std::size_t small_reservation = 64 * 1024;
constexpr std::uint64_t bloom_cap       = 64 * acc::mib;

class observed_repository final : public cucascade::shared_data_repository {
 public:
  void add_data_batch_unlocked(const acc::batch_ptr& batch, std::size_t partition = 0) override
  {
    if (before_deposit) { before_deposit(); }
    cucascade::shared_data_repository::add_data_batch_unlocked(batch, partition);
    deposits.fetch_add(1);
  }

  void discard_batches()
  {
    for (std::size_t partition = 0; partition < num_partitions(); ++partition) {
      while (pop_next_data_batch(partition)) {}
    }
  }

  std::function<void()> before_deposit;
  std::atomic<std::size_t> deposits{0};
};

class observed_partition final : public op::sirius_physical_partition {
 public:
  using sirius_physical_partition::sirius_physical_partition;

  operator_ptr execute(op::operator_data const& input, ::cuda::stream_ref stream) override
  {
    if (before_execute) { before_execute(input, stream); }
    auto result = sirius_physical_partition::execute(input, stream);
    if (after_execute) { after_execute(input, stream); }
    return result;
  }

  std::function<void(op::operator_data const&, ::cuda::stream_ref)> before_execute;
  std::function<void(op::operator_data const&, ::cuda::stream_ref)> after_execute;
};

/**
 * @brief The join's own build observer with a test-only fault: an armed observer refuses, once, the
 * memory a task needs after it contributed and before it publishes, as a mandatory allocation there
 * would.
 *
 * The forward path allocates nothing between those points, so this stands in for one.
 */
class oom_before_publication final : public op::partition_input_observer {
 public:
  oom_before_publication(op::sirius_physical_hash_join& join, op::sirius_physical_partition& input)
    : _inner{join, input}
  {
  }
  void on_arrival(std::string_view port, cucascade::data_batch& batch) override
  {
    _inner.on_arrival(port, batch);
  }
  bool before_claim() override { return _inner.before_claim(); }
  void on_hash_input(cucascade::read_only_data_batch const& batch) override
  {
    _inner.on_hash_input(batch);
  }
  std::optional<uint64_t> before_transform(op::pipelineable_operator_data const& input,
                                           cucascade::read_only_data_batch const& batch,
                                           ::cuda::stream_ref stream) override
  {
    return _inner.before_transform(input, batch, stream);
  }
  void after_transform(uint64_t id,
                       cucascade::memory::memory_space& space,
                       ::cuda::stream_ref stream) override
  {
    if (armed.exchange(false)) {
      ++failures;
      throw rmm::out_of_memory{"refused mandatory allocation after contribution"};
    }
    _inner.after_transform(id, space, stream);
  }
  void finalize_input() override { _inner.finalize_input(); }
  [[nodiscard]] std::size_t task_scratch_bytes() const noexcept override
  {
    return _inner.task_scratch_bytes();
  }

  std::atomic<bool> armed{false};
  std::atomic<std::size_t> failures{0};

 private:
  op::hash_join_partition_observer _inner;
};

struct allocation_observer {
  std::function<void(int, ::cuda::stream_ref, std::size_t)> before_allocate;
};

// Interpose below reservation tracking so the task retains its ordinary allocator and policy.
class observed_resource {
 public:
  observed_resource(int device, std::size_t capacity, std::shared_ptr<allocation_observer> observer)
    : upstream_{cucascade::memory::make_default_gpu_memory_resource(device, capacity)},
      observer_{std::move(observer)},
      device_{device}
  {
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment)
  {
    return upstream_.allocate_sync(bytes, alignment);
  }
  void deallocate_sync(void* pointer, std::size_t bytes, std::size_t alignment) noexcept
  {
    upstream_.deallocate_sync(pointer, bytes, alignment);
  }
  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment)
  {
    if (observer_->before_allocate) { observer_->before_allocate(device_, stream, bytes); }
    return upstream_.allocate(stream, bytes, alignment);
  }
  void deallocate(::cuda::stream_ref stream,
                  void* pointer,
                  std::size_t bytes,
                  std::size_t alignment) noexcept
  {
    upstream_.deallocate(stream, pointer, bytes, alignment);
  }
  friend void get_property(observed_resource const&, ::cuda::mr::device_accessible) noexcept {}
  bool operator==(observed_resource const& other) const noexcept
  {
    return observer_ == other.observer_ && device_ == other.device_;
  }

 private:
  ::cuda::mr::any_resource<::cuda::mr::device_accessible> upstream_;
  std::shared_ptr<allocation_observer> observer_;
  int device_;
};

// Reports allocations above the attached reservation; with an empty reservation, every allocation.
class observed_limit_policy final : public cucascade::memory::reservation_limit_policy {
 public:
  explicit observed_limit_policy(std::function<void(std::size_t)> observe)
    : observe_{std::move(observe)}
  {
  }

  void handle_over_reservation(::cuda::stream_ref,
                               std::size_t requested_bytes,
                               std::size_t,
                               cucascade::memory::reserved_arena*) override
  {
    observe_(requested_bytes);
  }
  [[nodiscard]] std::string get_policy_name() const override { return "observed"; }

 private:
  std::function<void(std::size_t)> observe_;
};

struct retry_record {
  bool constrain_first_attempt = false;
  std::atomic<std::size_t> retries{0};
  std::size_t floor         = 0;
  std::size_t resume_index  = 0;
  std::uint64_t original_id = 0;
};

class observed_task final : public pl::gpu_pipeline_task {
 public:
  observed_task(std::uint64_t id,
                std::unique_ptr<pl::sirius_pipeline_task_local_state> local,
                std::shared_ptr<pl::sirius_pipeline_task_global_state> global,
                std::shared_ptr<retry_record> record)
    : gpu_pipeline_task{id, {}, std::move(local), std::move(global)}, record_{std::move(record)}
  {
  }

  pl::reservation_size_info get_estimated_reservation_size_info(
    cucascade::memory::memory_space const* space) const override
  {
    auto info = gpu_pipeline_task::get_estimated_reservation_size_info(space);
    if (record_->constrain_first_attempt &&
        _local_state->cast<pl::gpu_pipeline_task_local_state>().retry_count == 0) {
      info.reservation_size = small_reservation;
    }
    return info;
  }

  std::unique_ptr<pl::gpu_pipeline_task> create_rescheduled_task(
    std::uint64_t id, std::unique_ptr<pl::sirius_pipeline_task_local_state> local) override
  {
    auto const& state     = local->cast<pl::gpu_pipeline_task_local_state>();
    auto const& input     = dynamic_cast<op::pipelineable_operator_data const&>(*state._input_data);
    record_->floor        = state.get_retry_reservation_floor();
    record_->resume_index = state._start_operator_index;
    record_->original_id  = input.original_batch_ids().front();
    record_->retries.fetch_add(1);
    return std::make_unique<observed_task>(
      id, std::move(local), get_shared_global_state(), record_);
  }

 private:
  std::shared_ptr<retry_record> record_;
};

struct harness {
  std::shared_ptr<allocation_observer> allocations = std::make_shared<allocation_observer>();
  acc::fixture memory;
  cucascade::shared_data_repository input;
  observed_repository output;
  std::shared_ptr<op_utils::controllable_pipeline> producer =
    std::make_shared<op_utils::controllable_pipeline>();
  op_utils::partitioned_join tree;
  observed_partition* partition;
  std::shared_ptr<pl::sirius_pipeline> pipeline;
  std::shared_ptr<pl::completion_handler> completion = std::make_shared<pl::completion_handler>();
  std::shared_ptr<pl::sirius_pipeline_task_global_state> global;
  sirius::exec::query_lifecycle_registry lifecycle;
  std::unique_ptr<pl::task_scheduler> scheduler;
  std::unique_ptr<sirius::creator::task_creator> creator;
  std::uint64_t next_task_id = 1;

  /**
   * @brief Builds the join and the build PARTITION's pipeline over `devices` GPUs; `start()`
   * builds the task creator
   *
   * @param devices GPUs the harness's memory manages
   * @param per_stream Whether the memory tracks reservations per stream
   * @param partitions The build PARTITION's partitions; 1 runs the forward path, which never
   * scatters
   */
  explicit harness(std::size_t devices = 1, bool per_stream = false, std::size_t partitions = 2)
    : memory{{.devices             = devices,
              .per_stream_tracking = per_stream,
              .gpu_resource_factory =
                [observer = allocations, devices](int device, std::size_t capacity) {
                  // Direct accumulation copies require ordinary RMM async pools; multi-GPU tests
                  // use `observe_task_allocations` instead.
                  if (devices > 1) {
                    return cucascade::memory::make_default_gpu_memory_resource(device, capacity);
                  }
                  return ::cuda::mr::any_resource<::cuda::mr::device_accessible>{
                    observed_resource{device, capacity, observer}};
                }}},
      tree{op_utils::make_partitioned_join(
        {.side_types           = {duckdb::LogicalType::INTEGER, duckdb::LogicalType::BIGINT},
         .filter_plan          = memory.make_plan(bloom_cap),
         .stats                = &memory.stats,
         .make_build_partition = [](duckdb::vector<sirius::logical_type> types,
                                    op::sirius_physical_hash_join& join)
           -> duckdb::unique_ptr<op::sirius_physical_partition> {
           return duckdb::make_uniq<observed_partition>(
             std::move(types), 1, sirius::test::operator_utils::hash_partition_spec(join, true));
         }})},
      partition{static_cast<observed_partition*>(tree.build_partition)}
  {
    auto* const receiver   = tree.join->children[1].get();
    tree.join->operator_id = 1;
    partition->operator_id = 2;
    receiver->operator_id  = 3;
    partition->set_fixed_layout(sirius::test::operator_utils::fixed_hash_layout(partitions));

    pipeline = std::make_shared<pl::sirius_pipeline>(pl::pipeline_build_context{nullptr});
    pipeline->set_pipeline_id(7);
    pl::sirius_pipeline_build_state state;
    state.set_pipeline_source(*pipeline, *partition);
    state.set_pipeline_operators(*pipeline, {*partition});
    state.set_pipeline_sink(*pipeline, partition, 1);
    partition->set_pipeline(pipeline);
    auto upstream          = std::make_unique<op::sirius_physical_operator::port>();
    upstream->type         = op::MemoryBarrierType::FULL;
    upstream->repo         = &input;
    upstream->src_pipeline = producer;
    partition->add_port("default", std::move(upstream));
    auto downstream          = std::make_unique<op::sirius_physical_operator::port>();
    downstream->type         = op::MemoryBarrierType::FULL;
    downstream->repo         = &output;
    downstream->src_pipeline = pipeline;
    receiver->add_port("default", std::move(downstream));
    partition->add_next_port_after_sink({receiver, "default", {}});
    global = std::make_shared<pl::sirius_pipeline_task_global_state>(
      pipeline, sirius::test::make_test_telemetry_context());
    global->set_completion_handler(completion);
  }

  ~harness()
  {
    if (scheduler) { scheduler->stop(); }
    allocations->before_allocate = {};
    tree.join->cancel_dynamic_filter_publication();
    // Task output buffers retain executor streams, so free them before the scheduler's stream pool.
    output.discard_batches();
    for (std::size_t partition = 0; partition < input.num_partitions(); ++partition) {
      while (input.pop_next_data_batch(partition)) {}
    }
  }

  auto tasks(std::vector<acc::batch_ptr> const& batches,
             std::shared_ptr<retry_record> record = std::make_shared<retry_record>())
  {
    for (auto const& batch : batches) {
      partition->push_data_batch("default", batch);
    }
    std::vector<std::unique_ptr<observed_task>> result;
    for (std::size_t i = 0; i < batches.size(); ++i) {
      auto data = partition->get_next_task_input_data();
      REQUIRE(data);
      result.push_back(std::make_unique<observed_task>(
        next_task_id++,
        std::make_unique<pl::gpu_pipeline_task_local_state>(std::move(data)),
        global,
        record));
    }
    REQUIRE(memory.stats.snapshot().accumulations_started == 1);
    return result;
  }

  void start()
  {
    sirius::exec::thread_pool_config config;
    config.num_threads        = 1;
    config.thread_name_prefix = "publication-test";
    lifecycle.open_query(pipeline->get_query_id());
    scheduler = std::make_unique<pl::task_scheduler>(
      lifecycle, config, *memory.manager, sirius::test::make_test_telemetry_context());
    creator = std::make_unique<sirius::creator::task_creator>(
      lifecycle, sirius::creator::task_creator_config{}, *memory.manager);
    creator->set_task_scheduler(*scheduler);
    scheduler->set_task_creator(*creator);
    scheduler->start();
  }

  void schedule(std::unique_ptr<observed_task> task, int device = 0)
  {
    task->local_state()->cast<pl::gpu_pipeline_task_local_state>().set_preferred_device_id(device);
    scheduler->schedule(std::move(task));
  }

  /**
   * @brief Replaces the running task's reservation on @p stream with an empty one whose limit
   * policy passes each allocation's padded size to @p observe, which may throw to refuse it.
   *
   * Call from `observed_partition::before_execute`, before the task has live allocations on
   * @p stream. Multi-GPU harnesses observe allocations here because their upstreams must stay
   * ordinary RMM async pools.
   *
   * @throw std::logic_error if @p stream has live allocations or the reservation cannot be replaced
   */
  void observe_task_allocations(int device,
                                ::cuda::stream_ref stream,
                                std::function<void(std::size_t)> observe)
  {
    auto& adaptor = memory.allocator(device);
    if (adaptor.get_allocated_bytes(stream) != 0) {
      throw std::logic_error{"observe_task_allocations: the task already allocated"};
    }
    adaptor.reset_stream_reservation(stream);
    auto empty = memory.manager->request_reservation(
      cucascade::memory::specific_memory_space{cucascade::memory::Tier::GPU, device}, 0);
    if (!empty || !adaptor.attach_reservation_to_tracker(
                    stream,
                    std::move(empty),
                    std::make_unique<observed_limit_policy>(std::move(observe)),
                    std::make_unique<sirius::memory::defragmenter_oom_policy>())) {
      throw std::logic_error{"observe_task_allocations: could not replace the reservation"};
    }
  }

  void run_inline(std::unique_ptr<observed_task> task, int device)
  {
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{device}};
    task->telemetry_fsm().queued({.queue = {
                                    .target = quent::task_queue::TaskQueueId{quent::nil_uuid()},
                                    .data   = {.entries = 1},
                                  }});
    task->telemetry_fsm().reserving({
      .requested_bytes      = 0,
      .input_basis          = 0,
      .peak_estimate        = 0,
      .bytes_to_materialize = 0,
      .manager_thread =
        {
          .target = quent::task_manager_loop_thread::TaskManagerLoopThreadId{quent::nil_uuid()},
          .data   = {},
        },
    });

    auto info        = task->get_estimated_reservation_size_info(&memory.gpu(device));
    auto reservation = memory.gpu(device).make_reservation_or_null(small_reservation +
                                                                   info.bytes_to_materialize_input);
    REQUIRE(reservation);
    task->local_state()->cast<pl::gpu_pipeline_task_local_state>().set_reservation(
      std::move(reservation), info);
    task->execute(memory.task_stream(device));
  }

  void wait_completed(std::size_t count)
  {
    wait_until([&] { return pipeline->get_tasks_completed() >= count || completion->has_error(); });
    REQUIRE_FALSE(completion->has_error());
  }
};

class reuse_operator final : public op::sirius_physical_operator {
 public:
  sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::INSERTION_ORDER;
  }
  reuse_operator() : sirius_physical_operator{op::SiriusPhysicalOperatorType::FILTER, {}, 0} {}
  operator_ptr execute(op::operator_data const& input, ::cuda::stream_ref) override
  {
    return std::make_unique<op::pipelineable_operator_data>(
      dynamic_cast<op::pipelineable_operator_data const&>(input).get_data_batches());
  }
  void sink(op::operator_data const&, ::cuda::stream_ref) override { ++deposits; }
  std::atomic<std::size_t> deposits{0};
};

/**
 * @brief Whether the channel holds the terminal pair of Bloom filters and every row of @p batches
 * passes both on GPU 0. Asserts nothing, so the repository callback may call it.
 */
bool contains_every_build_row(acc::fixture const& memory,
                              std::vector<acc::batch_ptr> const& batches)
{
  auto snapshot = memory.channel->snapshot();
  if (!snapshot.terminal() || snapshot.entries().size() != 2) { return false; }
  auto& space       = memory.gpu(0);
  auto const stream = space.acquire_stream();
  for (auto const& entry : snapshot.entries()) {
    auto const* bloom = dynamic_cast<op::sirius_dynamic_bloom_filter const*>(entry.filter.get());
    if (bloom == nullptr || !bloom->is_available_on_device(0)) { return false; }
    for (auto const& batch : batches) {
      auto source = batch->to_read_only();
      auto column = sirius::get_cudf_table_view(source).column(
        static_cast<cudf::size_type>(entry.column_index));
      auto const mask =
        acc::probe_membership(*bloom, column, 0, stream, space.get_default_allocator());
      if (!mask || std::count(mask->begin(), mask->end(), true) != column.size()) { return false; }
    }
  }
  return true;
}

void require_worker_reuse(harness& test)
{
  reuse_operator next;
  next.operator_id = 10;
  auto pipeline    = std::make_shared<pl::sirius_pipeline>(pl::pipeline_build_context{nullptr});
  pipeline->set_pipeline_id(8);
  pipeline->set_query_id(sirius::make_query_id(1));
  test.lifecycle.open_query(pipeline->get_query_id());
  pl::sirius_pipeline_build_state state;
  state.set_pipeline_source(*pipeline, next);
  state.set_pipeline_operators(*pipeline, {next});
  state.set_pipeline_sink(*pipeline, &next, 1);
  auto global = std::make_shared<pl::sirius_pipeline_task_global_state>(
    pipeline, sirius::test::make_test_telemetry_context());
  auto completion = std::make_shared<pl::completion_handler>();
  global->set_completion_handler(completion);
  absl::Cleanup quiesce = [&] {
    sirius::test::retire_scheduler_query(
      test.lifecycle, *test.scheduler, pipeline->get_query_id(), false, test.creator.get());
  };
  auto local = std::make_unique<pl::gpu_pipeline_task_local_state>(
    std::make_unique<op::pipelineable_operator_data>(
      std::vector<acc::batch_ptr>{test.memory.make_batch(0, 0, 100)}));
  local->set_preferred_device_id(0);
  test.scheduler->schedule(std::make_unique<pl::gpu_pipeline_task>(
    100, std::vector<cucascade::shared_data_repository*>{}, std::move(local), global));
  wait_until([&] { return next.deposits.load() == 1 || completion->has_error(); });
  sirius::test::retire_scheduler_query(
    test.lifecycle, *test.scheduler, pipeline->get_query_id(), true, test.creator.get());
  REQUIRE_FALSE(completion->has_error());
  REQUIRE(next.deposits.load() == 1);
  REQUIRE(pipeline->get_tasks_completed() == 1);
}

}  // namespace

TEST_CASE("the elected PARTITION task publishes before its first repository deposit",
          "[pipeline][dynamic_filter][in_task_publication]")
{
  bool const per_stream = GENERATE(false, true);
  harness test{1, per_stream};
  auto const first  = test.memory.make_batch(0, 0, 2000);
  auto const second = test.memory.make_batch(0, 5000, 2000);
  auto tasks        = test.tasks({first, second});
  std::vector<std::pair<bool, std::size_t>> snapshots;
  bool full_union_at_deposit = false;
  test.output.before_deposit = [&] {
    auto snapshot = test.memory.channel->snapshot();
    snapshots.emplace_back(snapshot.terminal(), snapshot.entries().size());
    if (snapshots.size() == 3) {
      full_union_at_deposit = contains_every_build_row(test.memory, {first, second});
    }
  };
  test.start();
  absl::Cleanup stop = [&] { test.scheduler->stop(); };
  // Reverse the certified input order: the final contributor is not the final inventory entry.
  test.schedule(std::move(tasks[1]));
  test.wait_completed(1);
  test.schedule(std::move(tasks[0]));
  test.wait_completed(2);
  sirius::test::retire_scheduler_query(
    test.lifecycle, *test.scheduler, test.pipeline->get_query_id(), true, test.creator.get());
  REQUIRE(snapshots.size() == 4);
  REQUIRE((snapshots[0] == std::pair<bool, std::size_t>{false, 0}));
  REQUIRE((snapshots[1] == std::pair<bool, std::size_t>{false, 0}));
  REQUIRE((snapshots[2] == std::pair<bool, std::size_t>{true, 2}));
  REQUIRE((snapshots[3] == std::pair<bool, std::size_t>{true, 2}));
  REQUIRE(full_union_at_deposit);
  REQUIRE(test.memory.stats.snapshot().accumulation_completed_contributions == 2);
  REQUIRE(test.memory.stats.snapshot().accumulation_publications_finished == 1);
  test.memory.require_members({first, second});
}

TEST_CASE("the elected forward-layout PARTITION task publishes before its deposit",
          "[pipeline][dynamic_filter][in_task_publication]")
{
  harness test{1, false, 1};
  auto const first  = test.memory.make_batch(0, 0, 2000);
  auto const second = test.memory.make_batch(0, 5000, 2000);
  auto tasks        = test.tasks({first, second});
  std::vector<std::pair<bool, std::size_t>> snapshots;
  bool full_union_at_deposit = false;
  test.output.before_deposit = [&] {
    auto snapshot = test.memory.channel->snapshot();
    snapshots.emplace_back(snapshot.terminal(), snapshot.entries().size());
    if (snapshots.size() == 2) {
      full_union_at_deposit = contains_every_build_row(test.memory, {first, second});
    }
  };
  test.start();
  absl::Cleanup stop = [&] { test.scheduler->stop(); };
  test.schedule(std::move(tasks[1]));
  test.wait_completed(1);
  test.schedule(std::move(tasks[0]));
  test.wait_completed(2);
  sirius::test::retire_scheduler_query(
    test.lifecycle, *test.scheduler, test.pipeline->get_query_id(), true, test.creator.get());
  // One deposit per task: the forward path routes its input whole.
  REQUIRE(snapshots.size() == 2);
  REQUIRE((snapshots[0] == std::pair<bool, std::size_t>{false, 0}));
  REQUIRE((snapshots[1] == std::pair<bool, std::size_t>{true, 2}));
  REQUIRE(full_union_at_deposit);
  REQUIRE(test.memory.stats.snapshot().accumulation_completed_contributions == 2);
  REQUIRE(test.memory.stats.snapshot().accumulation_publications_finished == 1);
  test.memory.require_members({first, second});
}

TEST_CASE("mandatory scatter OOM retries the elected identity through the executor",
          "[pipeline][dynamic_filter][in_task_publication][memory]")
{
  harness test;
  auto const first                = test.memory.make_batch(0, 0, 100);
  auto const final                = test.memory.make_batch(0, 1000, 200'000);
  auto record                     = std::make_shared<retry_record>();
  record->constrain_first_attempt = true;
  auto tasks                      = test.tasks({first, final}, record);
  auto const first_delivery       = tasks[0]->get_task_id();
  auto const final_delivery       = tasks[1]->get_task_id();
  std::vector<op::delivery_metadata> deliveries;
  std::mutex deliveries_mutex;
  std::atomic<bool> fail_next{false};
  std::atomic<std::size_t> failures{0};
  test.allocations->before_allocate = [&](int, ::cuda::stream_ref, std::size_t) {
    if (fail_next.exchange(false)) {
      ++failures;
      throw rmm::out_of_memory{"refused mandatory scatter allocation"};
    }
  };
  std::atomic<bool> retry_deposit_ready{false};
  std::atomic<bool> retry_kept_build_open{false};
  test.partition->before_execute = [&](op::operator_data const& input, ::cuda::stream_ref) {
    if (auto const* metadata = input.delivery()) {
      std::lock_guard lock(deliveries_mutex);
      deliveries.push_back(*metadata);
    }
    if (record->retries.load() != 0) {
      retry_kept_build_open.store(!test.partition->finalized.load() &&
                                  !test.memory.channel->snapshot().terminal());
    }
  };
  test.output.before_deposit = [&] {
    if (record->retries.load() != 0) {
      auto snapshot = test.memory.channel->snapshot();
      retry_deposit_ready.store(snapshot.terminal() && snapshot.entries().size() == 2);
    }
  };
  test.start();
  absl::Cleanup stop = [&] { test.scheduler->stop(); };
  test.schedule(std::move(tasks[0]));
  test.wait_completed(1);
  fail_next.store(true);
  test.schedule(std::move(tasks[1]));
  test.wait_completed(3);
  sirius::test::retire_scheduler_query(
    test.lifecycle, *test.scheduler, test.pipeline->get_query_id(), true, test.creator.get());
  REQUIRE(failures.load() == 1);
  REQUIRE(record->retries.load() == 1);
  REQUIRE(record->resume_index == 0);
  REQUIRE(record->original_id == final->get_batch_id());
  REQUIRE(record->floor >= pl::gpu_pipeline_task_local_state::kDefaultRetryRequestBytes);
  {
    std::lock_guard lock(deliveries_mutex);
    REQUIRE(deliveries.size() == 3);
    REQUIRE(deliveries[0].original_task_id == first_delivery);
    REQUIRE(deliveries[0].retry_count == 0);
    REQUIRE(deliveries[1].original_task_id == final_delivery);
    REQUIRE(deliveries[1].retry_count == 0);
    REQUIRE(deliveries[2].original_task_id == final_delivery);
    REQUIRE(deliveries[2].retry_count == 1);
  }
  REQUIRE(retry_deposit_ready.load());
  REQUIRE(retry_kept_build_open.load());
  REQUIRE(test.partition->finalized.load());
  REQUIRE(test.output.deposits.load() == 4);
  auto const counters = test.memory.stats.snapshot();
  REQUIRE(counters.accumulation_duplicate_contributions == 1);
  REQUIRE(counters.accumulation_completed_contributions == 2);
  REQUIRE(counters.accumulation_publications_finished == 1);
  REQUIRE(counters.filters_pushed == 2);
  REQUIRE(test.global->get_memory_history().totals().output_records == 2);
  test.memory.require_members({first, final});
}

TEST_CASE("a forward-layout OOM after contribution retries and publishes once",
          "[pipeline][dynamic_filter][in_task_publication][memory]")
{
  harness test{1, false, 1};
  auto observer = std::make_unique<oom_before_publication>(*test.tree.join, *test.partition);
  auto& fault   = *observer;
  test.partition->set_input_observer(std::move(observer));
  auto const first                = test.memory.make_batch(0, 0, 100);
  auto const final                = test.memory.make_batch(0, 1000, 2000);
  auto record                     = std::make_shared<retry_record>();
  record->constrain_first_attempt = true;
  auto tasks                      = test.tasks({first, final}, record);
  std::atomic<bool> retry_deposit_ready{false};
  test.output.before_deposit = [&] {
    if (record->retries.load() != 0) {
      auto snapshot = test.memory.channel->snapshot();
      retry_deposit_ready.store(snapshot.terminal() && snapshot.entries().size() == 2);
    }
  };
  test.start();
  absl::Cleanup stop = [&] { test.scheduler->stop(); };
  test.schedule(std::move(tasks[0]));
  test.wait_completed(1);
  fault.armed.store(true);
  test.schedule(std::move(tasks[1]));
  test.wait_completed(3);
  sirius::test::retire_scheduler_query(
    test.lifecycle, *test.scheduler, test.pipeline->get_query_id(), true, test.creator.get());
  REQUIRE(fault.failures.load() == 1);
  REQUIRE(record->retries.load() == 1);
  REQUIRE(record->original_id == final->get_batch_id());
  REQUIRE(retry_deposit_ready.load());
  REQUIRE(test.output.deposits.load() == 2);
  auto const counters = test.memory.stats.snapshot();
  REQUIRE(counters.accumulation_duplicate_contributions == 1);
  REQUIRE(counters.accumulation_completed_contributions == 2);
  REQUIRE(counters.accumulation_publications_finished == 1);
  REQUIRE(counters.filters_pushed == 2);
  test.memory.require_members({first, final});
}

TEST_CASE("scheduler error drain joins a collecting forward-layout PARTITION task before reuse",
          "[pipeline][dynamic_filter][in_task_publication]")
{
  acc::load_accumulation_kernels(1);
  harness test{1, false, 1};
  auto const first    = test.memory.make_batch(0, 0, 2000);
  auto const final    = test.memory.make_batch(0, 5000, 2000);
  auto const baseline = test.memory.allocated_bytes();
  auto tasks          = test.tasks({first, final});
  std::unique_ptr<acc::stream_gate> gate;
  std::atomic<bool> gated{false};
  test.partition->after_execute = [&](op::operator_data const&, ::cuda::stream_ref stream) {
    gate = std::make_unique<acc::stream_gate>(stream);
    gated.store(true);
  };
  test.start();
  absl::Cleanup stop = [&] { test.scheduler->stop(); };
  test.schedule(std::move(tasks[0]));
  wait_until([&] { return gated.load() || test.completion->has_error(); });
  REQUIRE(gated.load());
  test.completion->report_error("another query task failed");
  test.tree.join->cancel_dynamic_filter_publication();
  auto drained       = std::async(std::launch::async, [&] {
    sirius::test::retire_scheduler_query(
      test.lifecycle, *test.scheduler, test.pipeline->get_query_id(), false, test.creator.get());
  });
  auto const blocked = drained.wait_for(std::chrono::milliseconds{100});
  gate->open();
  REQUIRE(blocked == std::future_status::timeout);
  drained.get();
  REQUIRE_FALSE(gate->timed_out());
  tasks.clear();
  test.output.discard_batches();
  test.tree.join->dynamic_filter_session().finalize_input();
  REQUIRE(test.memory.channel->snapshot().terminal());
  REQUIRE(test.memory.channel->snapshot().empty());
  REQUIRE(test.memory.stats.snapshot().filters_pushed == 0);
  REQUIRE(test.memory.allocated_bytes() == baseline);
  require_worker_reuse(test);
}

TEST_CASE("a migrated final PARTITION accounts merge scratch in task history",
          "[pipeline][dynamic_filter][in_task_publication][memory][mgpu][multi_gpu]")
{
  if (!sirius::test::has_gpus(2)) { return; }
  bool const per_stream = GENERATE(false, true);
  harness test{2, per_stream};
  if (!acc::has_pool_access(test.memory.spaces)) { return; }
  auto const first = test.memory.make_batch(1, 0, 2000);
  auto const final = test.memory.make_batch(1, 5000, 2000);
  auto tasks       = test.tasks({first, final});
  test.run_inline(std::move(tasks[0]), 1);
  auto const scratch_bytes      = acc::merge_scratch_bytes(acc::bloom_geometry(4000, 2, bloom_cap));
  std::size_t live_after        = 0;
  std::size_t final_peak        = 0;
  bool cloned                   = false;
  test.partition->after_execute = [&](op::operator_data const& input, ::cuda::stream_ref stream) {
    auto const& data = dynamic_cast<op::pipelineable_operator_data const&>(input);
    cloned           = data.original_batch_ids().front() == final->get_batch_id() &&
             data.get_data_batches().front()->get_batch_id() != final->get_batch_id();
    live_after = test.memory.allocator(0).get_allocated_bytes(stream);
    final_peak = test.memory.allocator(0).get_peak_allocated_bytes(stream);
  };
  test.run_inline(std::move(tasks[1]), 0);
  REQUIRE(cloned);
  REQUIRE(final_peak >= live_after + scratch_bytes);
  auto const basis    = sirius::get_cudf_table_view(*final).num_rows() * 12;
  auto const estimate = test.global->get_memory_history().estimate_peak_memory(basis);
  REQUIRE(estimate);
  REQUIRE(*estimate >= scratch_bytes / 2);
  REQUIRE(test.global->get_memory_history().totals().output_records == 2);
  REQUIRE(test.memory.gpu(0).get_total_reserved_memory() == 0);
  REQUIRE_FALSE(test.memory.allocator(0).is_stream_tracked(test.memory.task_stream(0)));
  REQUIRE(test.memory.stats.snapshot().accumulation_completed_contributions == 2);
  test.memory.require_members({first, final});
}

TEST_CASE("scheduler error drain joins collecting and publishing PARTITION tasks before reuse",
          "[pipeline][dynamic_filter][in_task_publication][mgpu][multi_gpu]")
{
  if (!sirius::test::has_gpus(2)) { return; }
  bool const during_publication = GENERATE(false, true);
  acc::load_accumulation_kernels(2);
  harness test{2};
  if (!acc::has_pool_access(test.memory.spaces)) { return; }
  auto const first                = test.memory.make_batch(1, 0, 2000);
  auto const final                = test.memory.make_batch(0, 5000, 2000);
  auto const baseline             = test.memory.allocated_bytes();
  auto record                     = std::make_shared<retry_record>();
  record->constrain_first_attempt = true;
  auto tasks                      = test.tasks({first, final}, record);
  auto const scratch_bytes =
    rmm::align_up(acc::merge_scratch_bytes(acc::bloom_geometry(4000, 2, bloom_cap)),
                  rmm::CUDA_ALLOCATION_ALIGNMENT);
  std::atomic<std::size_t> scratch_requests{0};
  std::unique_ptr<acc::stream_gate> gate;
  std::atomic<bool> gated{false};
  if (during_publication) {
    test.run_inline(std::move(tasks[0]), 1);
    test.partition->before_execute = [&](op::operator_data const&, ::cuda::stream_ref stream) {
      test.observe_task_allocations(0, stream, [&, stream](std::size_t requested) {
        if (requested == scratch_bytes && test.output.deposits.load() == 2 &&
            scratch_requests.fetch_add(1) == 0) {
          gate = std::make_unique<acc::stream_gate>(stream);
          gated.store(true);
        }
      });
    };
  } else {
    test.partition->after_execute = [&](op::operator_data const&, ::cuda::stream_ref stream) {
      gate = std::make_unique<acc::stream_gate>(stream);
      gated.store(true);
    };
  }
  test.start();
  absl::Cleanup stop = [&] { test.scheduler->stop(); };
  test.schedule(std::move(tasks[during_publication ? 1 : 0]), during_publication ? 0 : 1);
  wait_until([&] { return gated.load() || test.completion->has_error(); });
  REQUIRE(gated.load());
  test.completion->report_error("another query task failed");
  test.tree.join->cancel_dynamic_filter_publication();
  auto drained       = std::async(std::launch::async, [&] {
    sirius::test::retire_scheduler_query(
      test.lifecycle, *test.scheduler, test.pipeline->get_query_id(), false, test.creator.get());
  });
  auto const blocked = drained.wait_for(std::chrono::milliseconds{100});
  gate->open();
  REQUIRE(blocked == std::future_status::timeout);
  drained.get();
  REQUIRE_FALSE(gate->timed_out());
  REQUIRE(scratch_requests.load() == (during_publication ? 1 : 0));
  tasks.clear();
  test.output.discard_batches();
  test.tree.join->dynamic_filter_session().finalize_input();
  REQUIRE(test.memory.channel->snapshot().terminal());
  REQUIRE(test.memory.channel->snapshot().empty());
  REQUIRE(test.memory.stats.snapshot().filters_pushed == 0);
  REQUIRE(test.memory.allocated_bytes() == baseline);
  require_worker_reuse(test);
}

TEST_CASE(
  "refused publication scratch deposits without rescheduling the PARTITION task and "
  "publishes through the host",
  "[pipeline][dynamic_filter][in_task_publication][mgpu][multi_gpu]")
{
  if (!sirius::test::has_gpus(2)) { return; }
  harness test{2};
  if (!acc::has_pool_access(test.memory.spaces)) { return; }
  auto const first                = test.memory.make_batch(1, 0, 2000);
  auto const final                = test.memory.make_batch(0, 5000, 2000);
  auto record                     = std::make_shared<retry_record>();
  record->constrain_first_attempt = true;
  auto tasks                      = test.tasks({first, final}, record);
  test.run_inline(std::move(tasks[0]), 1);
  auto const geometry = acc::bloom_geometry(4000, 2, bloom_cap);
  auto const scratch_bytes =
    rmm::align_up(acc::merge_scratch_bytes(geometry), rmm::CUDA_ALLOCATION_ALIGNMENT);
  std::atomic<std::size_t> scratch_requests{0};
  test.partition->before_execute = [&](op::operator_data const&, ::cuda::stream_ref stream) {
    test.observe_task_allocations(0, stream, [&](std::size_t requested) {
      if (requested == scratch_bytes && test.output.deposits.load() == 2) {
        ++scratch_requests;
        throw rmm::out_of_memory{"refused optional merge scratch"};
      }
    });
  };
  test.start();
  absl::Cleanup stop = [&] { test.scheduler->stop(); };
  test.schedule(std::move(tasks[1]));
  test.wait_completed(2);
  sirius::test::retire_scheduler_query(
    test.lifecycle, *test.scheduler, test.pipeline->get_query_id(), true, test.creator.get());
  // The two GPUs then exchange through the host, which needs no device scratch at all.
  REQUIRE(scratch_requests.load() == 1);
  REQUIRE(record->retries.load() == 0);
  REQUIRE(test.output.deposits.load() == 4);
  REQUIRE(test.memory.channel->snapshot().terminal());
  auto const counters = test.memory.stats.snapshot();
  REQUIRE(test.memory.channel->snapshot().entries().size() == 2);
  REQUIRE(counters.filters_pushed == 2);
  REQUIRE(counters.accumulations_skipped_admission == 0);
  REQUIRE(counters.accumulation_publications_finished == 1);
  REQUIRE(counters.accumulation_publications_host_staged == 1);
  REQUIRE(counters.accumulation_publications_degraded == 1);
  test.memory.require_members({first, final});
  REQUIRE(test.memory.gpu(0).get_total_reserved_memory() == 0);
  REQUIRE(test.memory.gpu(1).get_total_reserved_memory() == 0);
  require_worker_reuse(test);
}

TEST_CASE(
  "refused publication scratch publishes through the host; a refused HOST window retires "
  "ordinary-pool partials",
  "[pipeline][dynamic_filter][in_task_publication][mgpu][multi_gpu]")
{
  if (!sirius::test::has_gpus(2)) { return; }
  bool const host_exhausted = GENERATE(false, true);
  CAPTURE(host_exhausted);
  acc::fixture memory{{.devices = 2}};
  if (!acc::has_pool_access(memory.spaces)) { return; }
  auto const input         = memory.make_batch(1, 0, 4000);
  auto const baseline      = memory.allocated_bytes();
  auto const geometry      = acc::bloom_geometry(4000, 2, bloom_cap);
  auto const scratch_bytes = acc::merge_scratch_bytes(geometry);
  auto observer            = std::make_shared<allocation_observer>();
  std::vector<std::pair<int, std::size_t>> requests;
  observer->before_allocate = [&](int device, ::cuda::stream_ref, std::size_t requested) {
    requests.emplace_back(device, requested);
    throw rmm::out_of_memory{"refused optional merge scratch"};
  };
  auto* host = memory.spaces[0]
                 .get_host_staging_space()
                 .get_memory_resource_of<cucascade::memory::Tier::HOST>();
  REQUIRE(host);
  auto const host_before = host->get_total_allocated_bytes();
  {
    using builder_type = op::detail::accumulated_bloom_builder;
    auto builder =
      builder_type::try_create({{0, cudf::data_type{cudf::type_id::INT32}, geometry.blocks},
                                {1, cudf::data_type{cudf::type_id::INT64}, geometry.blocks}},
                               memory.spaces);
    REQUIRE(builder);
    {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{1}};
      auto const source = input->to_read_only();
      REQUIRE(builder->enqueue_add(
        sirius::get_cudf_table_view(source), rmm::cuda_device_id{1}, memory.task_stream(1)));
      memory.task_stream(1).sync();
    }
    auto const expected = acc::partial_union(*builder, 2, 2);
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{0}};
    observed_resource scratch{0, 8 * acc::mib, observer};
    decltype(host->reserve_upto(0)) blocker;
    cucascade::memory::fixed_multiple_blocks_allocation remaining;
    if (host_exhausted) {
      blocker = host->reserve_upto(host->get_available_memory());
      REQUIRE(blocker);
      remaining = host->allocate_multiple_blocks(host->get_available_memory());
    }
    auto const published = builder->finish(rmm::cuda_device_id{0}, memory.task_stream(0), scratch);
    // The refused merge scratch is the only device request: the host route takes none.
    REQUIRE((requests == std::vector<std::pair<int, std::size_t>>{{0, scratch_bytes}}));
    if (host_exhausted) {
      REQUIRE_FALSE(published);
    } else {
      REQUIRE(published);
      REQUIRE(published->degraded);
      REQUIRE(published->crossed_host);
      acc::require_exact_union(published->filters, expected, 2);
    }
  }
  REQUIRE(host->get_total_allocated_bytes() == host_before);
  REQUIRE(memory.allocated_bytes() == baseline);
  REQUIRE(memory.gpu(0).get_total_reserved_memory() == 0);
  REQUIRE(memory.gpu(1).get_total_reserved_memory() == 0);
}

TEST_CASE("a fatal PARTITION task drains its collecting publication and leaves the worker reusable",
          "[pipeline][dynamic_filter][in_task_publication]")
{
  harness test;
  auto const first    = test.memory.make_batch(0, 0, 2000);
  auto const final    = test.memory.make_batch(0, 5000, 2000);
  auto const baseline = test.memory.allocated_bytes();
  auto record         = std::make_shared<retry_record>();
  auto tasks          = test.tasks({first, final}, record);
  test.run_inline(std::move(tasks[0]), 0);
  test.partition->before_execute = [](op::operator_data const&, ::cuda::stream_ref) {
    throw std::runtime_error{"mandatory PARTITION failure"};
  };
  test.start();
  absl::Cleanup stop = [&] { test.scheduler->stop(); };
  test.schedule(std::move(tasks[1]));
  wait_until([&] { return test.completion->has_error(); });
  test.tree.join->cancel_dynamic_filter_publication();
  sirius::test::retire_scheduler_query(
    test.lifecycle, *test.scheduler, test.pipeline->get_query_id(), false, test.creator.get());
  test.output.discard_batches();
  test.tree.join->dynamic_filter_session().finalize_input();
  REQUIRE(record->retries.load() == 0);
  REQUIRE(test.output.deposits.load() == 2);
  REQUIRE(test.memory.channel->snapshot().terminal());
  REQUIRE(test.memory.channel->snapshot().empty());
  REQUIRE(test.memory.allocated_bytes() == baseline);
  require_worker_reuse(test);
}
