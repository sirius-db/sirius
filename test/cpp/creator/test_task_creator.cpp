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

#include "catch.hpp"
#include "creator/task_creator.hpp"
#include "exec/config.hpp"
#include "helper/type_conversions.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_sort_sample.hpp"
#include "pipeline/gpu_pipeline_task.hpp"
#include "pipeline/repository_wiring.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "pipeline/task_scheduler.hpp"
#include "planner/query.hpp"
#include "telemetry-bridge/gen/quent.hpp"
#include "utils/telemetry_utils.hpp"

#include <cudf/utilities/default_stream.hpp>

#include <cucascade/data/data_repository.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <string_view>
#include <thread>
#include <vector>

using namespace sirius::creator;
using namespace sirius::exec;
using namespace sirius::parallel;
using namespace sirius::pipeline;
using namespace sirius::op::scan;
using namespace std::chrono_literals;
using namespace sirius::op;
using namespace sirius;

//===----------------------------------------------------------------------===//
// Mock GPU Physical Operator
//===----------------------------------------------------------------------===//

/**
 * @brief A mock GPU physical operator for testing get_operator_for_next_task.
 *
 * This mock allows configuring the hint that get_next_task_hint() returns,
 * enabling controlled testing of different scheduling scenarios.
 */
class mock_sirius_physical_operator : public sirius_physical_operator {
 public:
 public:
  sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }
  mock_sirius_physical_operator(
    SiriusPhysicalOperatorType op_type = SiriusPhysicalOperatorType::PROJECTION)
    : sirius_physical_operator(op_type, {}, 0), _use_custom_hint(false), _custom_hint(std::nullopt)
  {
  }

  /**
   * @brief Enable custom hint mode and set the hint to return.
   *
   * When custom hint mode is enabled, get_next_task_hint() returns the
   * configured hint instead of computing one from ports.
   */
  void set_custom_hint(std::optional<sirius::op::task_creation_hint> hint)
  {
    _use_custom_hint = true;
    _custom_hint     = std::move(hint);
  }

  /**
   * @brief Disable custom hint mode (use default port-based behavior).
   */
  void clear_custom_hint() { _use_custom_hint = false; }

  /**
   * @brief Override to return configured hint when in custom mode.
   */
  std::optional<task_creation_hint> get_next_task_hint() override
  {
    if (_use_custom_hint) { return _custom_hint; }
    // Fall back to parent implementation
    return sirius_physical_operator::get_next_task_hint();
  }

 private:
  bool _use_custom_hint;
  std::optional<sirius::op::task_creation_hint> _custom_hint;
};

/**
 * @brief A mock GPU pipeline for testing FULL barrier scenarios.
 *
 * This class allows controlling the return value of is_pipeline_finished()
 * for testing purposes.
 */
class mock_gpu_pipeline : public sirius_pipeline {
 public:
  explicit mock_gpu_pipeline(const pipeline::pipeline_build_context& ctx)
    : sirius_pipeline(ctx), _finished(false)
  {
  }

  void set_finished(bool finished) { _finished = finished; }

  bool is_pipeline_finished() const override { return _finished; }

 private:
  bool _finished;
};

/**
 * @brief A mock GPU pipeline for testing.
 *
 * This sets up ports directly on operators to control get_next_task_hint()
 * behavior.
 */
class mock_pipeline_builder {
 public:
  /**
   * @brief Create a mock pipeline with specified source and operators.
   *
   * The tests only need operator ports, not fully converted pipelines.
   */
  static void setup_operator_with_pipeline_port(mock_sirius_physical_operator& op,
                                                const std::string& port_id,
                                                MemoryBarrierType barrier_type,
                                                cucascade::shared_data_repository* repo,
                                                std::shared_ptr<sirius_pipeline> src_pipeline,
                                                std::shared_ptr<sirius_pipeline> dest_pipeline)
  {
    auto port           = std::make_unique<sirius_physical_operator::port>();
    port->type          = barrier_type;
    port->repo          = repo;
    port->src_pipeline  = src_pipeline;
    port->dest_pipeline = dest_pipeline;
    op.add_port(port_id, std::move(port));
  }
};

//===----------------------------------------------------------------------===//
// Testable Task Creator
//===----------------------------------------------------------------------===//

/**
 * @brief A testable subclass of task_creator that tracks scheduled tasks.
 *
 * This class overrides schedule() to record what operators objects
 * were scheduled, allowing tests to verify correct scheduling behavior.
 */
class testable_task_creator : public task_creator {
 public:
  testable_task_creator(sirius::exec::query_lifecycle_registry& lifecycle,
                        int num_threads,
                        task_scheduler& task_sched,
                        sirius::memory::sirius_memory_reservation_manager& mem_res_mgr,
                        sirius::query_id_t query_id = sirius::make_query_id(1))
    : task_creator(
        lifecycle,
        creator::task_creator_config{
          .thread_pool = {.num_threads = num_threads, .thread_name_prefix = "task_creator"}},
        mem_res_mgr),
      _query_id(query_id)
  {
    lifecycle.open_query(query_id);
    this->register_query(query_id, sirius::test::make_test_telemetry_context());
    this->set_task_scheduler(task_sched);
  }

  [[nodiscard]] sirius::query_id_t query_id() const noexcept { return _query_id; }

  void schedule(op::sirius_physical_operator* request) override
  {
    std::lock_guard<std::mutex> lock(_scheduled_mutex);
    if (request) {
      _scheduled_nodes.push_back(request);
      _scheduled_pipelines.push_back(request->get_pipeline());
    }
    _schedule_count++;
  }

  size_t get_schedule_count() const { return _schedule_count.load(); }

  std::vector<sirius_physical_operator*> get_scheduled_nodes()
  {
    std::lock_guard<std::mutex> lock(_scheduled_mutex);
    return _scheduled_nodes;
  }

  std::vector<std::shared_ptr<sirius_pipeline>> get_scheduled_pipelines()
  {
    std::lock_guard<std::mutex> lock(_scheduled_mutex);
    return _scheduled_pipelines;
  }

  void clear_scheduled()
  {
    std::lock_guard<std::mutex> lock(_scheduled_mutex);
    _scheduled_nodes.clear();
    _scheduled_pipelines.clear();
    _schedule_count.store(0);
  }

  [[nodiscard]] bool is_running() const { return _running.load(); }

  /// Stands in for prepare_for_query, which needs a whole planned query.
  void register_global_state(std::size_t operator_id,
                             std::shared_ptr<sirius_pipeline_task_global_state> state)
  {
    get_query_task_global_state(_query_id)->global_states.emplace(operator_id, std::move(state));
  }

  // Expose protected method for testing
  using task_creator::get_operator_for_next_task;

 private:
  std::atomic<size_t> _schedule_count{0};
  std::vector<sirius_physical_operator*> _scheduled_nodes;
  std::vector<std::shared_ptr<sirius_pipeline>> _scheduled_pipelines;
  sirius::query_id_t _query_id;
  std::mutex _scheduled_mutex;
};

//===----------------------------------------------------------------------===//
// Test Fixture Helper
//===----------------------------------------------------------------------===//

/**
 * @brief Helper class to set up minimal test infrastructure.
 */
class test_fixture {
 public:
  test_fixture()
    : memory_manager([] {
        cucascade::memory::reservation_manager_configurator builder;
        const size_t gpu_capacity  = 2ull << 27;
        const double limit_ratio   = 0.75;
        const size_t host_capacity = 4ull << 27;

        builder.set_number_of_gpus(1)
          .set_gpu_usage_limit(gpu_capacity)
          .set_reservation_fraction_per_gpu(limit_ratio)
          .set_per_numa_region_capacity(host_capacity)
          .use_gpu_id_as_host_id()
          .set_reservation_fraction_per_numa_region(limit_ratio);

        // Build configuration with topology detection
        auto space_configs = builder.build();
        return std::make_unique<sirius::memory::sirius_memory_reservation_manager>(
          std::move(space_configs));
      }()),
      pipeline_exec(lifecycle,
                    exec::thread_pool_config{.num_threads = 1},
                    *memory_manager,
                    sirius::test::make_test_telemetry_context()),
      empty_pipelines()
  {
  }

  /**
   * @brief Create a mock GPU pipeline with controllable finished state.
   */
  std::shared_ptr<mock_gpu_pipeline> create_mock_pipeline()
  {
    return std::make_shared<mock_gpu_pipeline>(build_ctx);
  }

  std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> memory_manager;
  pipeline::pipeline_build_context build_ctx{nullptr};
  sirius::exec::query_lifecycle_registry lifecycle;
  task_scheduler pipeline_exec;
  std::vector<std::shared_ptr<sirius_pipeline>> empty_pipelines;
};

//===----------------------------------------------------------------------===//
// task_creator Thread Pool Tests
//===----------------------------------------------------------------------===//

TEST_CASE("task_creator thread pool starts and stops", "[task_creator]")
{
  test_fixture fixture;

  testable_task_creator creator(
    fixture.lifecycle, 2, fixture.pipeline_exec, *fixture.memory_manager);

  SECTION("Creator starts not running") { REQUIRE_FALSE(creator.is_running()); }

  SECTION("start_thread_pool creates threads")
  {
    creator.start_thread_pool();
    REQUIRE(creator.is_running());

    // Give threads time to start
    std::this_thread::sleep_for(10ms);

    creator.stop_thread_pool();
    REQUIRE_FALSE(creator.is_running());
  }

  SECTION("stop_thread_pool joins threads gracefully")
  {
    creator.start_thread_pool();

    // Stop should complete without hanging
    auto start_time = std::chrono::steady_clock::now();
    creator.stop_thread_pool();
    auto duration = std::chrono::steady_clock::now() - start_time;

    REQUIRE(duration < std::chrono::seconds(5));
    REQUIRE_FALSE(creator.is_running());
  }
}

TEST_CASE("task_creator thread pool is idempotent", "[task_creator]")
{
  test_fixture fixture;

  testable_task_creator creator(
    fixture.lifecycle, 2, fixture.pipeline_exec, *fixture.memory_manager);

  SECTION("Multiple start_thread_pool calls don't create extra threads")
  {
    creator.start_thread_pool();
    creator.start_thread_pool();
    creator.start_thread_pool();

    REQUIRE(creator.is_running());

    creator.stop_thread_pool();
  }

  SECTION("Multiple stop_thread_pool calls don't crash")
  {
    creator.start_thread_pool();

    REQUIRE_NOTHROW(creator.stop_thread_pool());
    REQUIRE_NOTHROW(creator.stop_thread_pool());
    REQUIRE_NOTHROW(creator.stop_thread_pool());
  }

  SECTION("Can restart after stop")
  {
    creator.start_thread_pool();
    creator.stop_thread_pool();
    REQUIRE_FALSE(creator.is_running());

    creator.start_thread_pool();
    REQUIRE(creator.is_running());

    creator.stop_thread_pool();
  }
}

TEST_CASE("task_creator destructor stops thread pool", "[task_creator]")
{
  test_fixture fixture;

  {
    testable_task_creator creator(
      fixture.lifecycle, 2, fixture.pipeline_exec, *fixture.memory_manager);
    creator.start_thread_pool();
    // Destructor should stop threads
  }

  // If we get here without hanging, the destructor worked
  SUCCEED("Destructor completed without hanging");
}

//===----------------------------------------------------------------------===//
// get_operator_for_next_task Tests
//===----------------------------------------------------------------------===//

TEST_CASE("get_operator_for_next_task records every pipeline the hint walk visits",
          "[task_creator]")
{
  test_fixture fixture;

  testable_task_creator creator(
    fixture.lifecycle, 2, fixture.pipeline_exec, *fixture.memory_manager);

  auto pipeline_a = std::make_shared<mock_gpu_pipeline>(fixture.build_ctx);
  auto pipeline_b = std::make_shared<mock_gpu_pipeline>(fixture.build_ctx);

  // Upstream operator whose hint sweep finds nothing to do — the case where
  // get_next_task_hint() may have just drained its ports.
  auto op_b = std::make_unique<mock_sirius_physical_operator>();
  op_b->set_pipeline(pipeline_b);
  op_b->set_custom_hint(std::nullopt);

  auto op_a = std::make_unique<mock_sirius_physical_operator>();
  op_a->set_pipeline(pipeline_a);
  op_a->set_custom_hint(
    task_creation_hint{.hint = TaskCreationHint::WAITING_FOR_INPUT_DATA, .producer = op_b.get()});

  std::vector<std::shared_ptr<sirius_pipeline>> visited;
  auto const next = creator.get_operator_for_next_task(op_a.get(), visited);

  REQUIRE_FALSE(next.is_ready);
  // The last operator actually asked, not the one the request named -- that is
  // what makes a depleted walk attributable.
  REQUIRE(next.op == op_b.get());
  // The caller re-evaluates every visited pipeline on the nullptr path. If the
  // walk reported only the requesting pipeline, an upstream pipeline whose
  // tasks all completed earlier would never be marked finished — no later
  // mark_task_completed() exists to re-evaluate it — and its consumers would
  // wait forever.
  REQUIRE(std::find(visited.begin(), visited.end(), pipeline_a) != visited.end());
  REQUIRE(std::find(visited.begin(), visited.end(), pipeline_b) != visited.end());
}

TEST_CASE("get_operator_for_next_task with monostate hint and empty priority_scans",
          "[task_creator]")
{
  test_fixture fixture;

  testable_task_creator creator(
    fixture.lifecycle, 2, fixture.pipeline_exec, *fixture.memory_manager);

  // Create a mock operator with no ports (will return monostate)
  auto mock_op = std::make_unique<mock_sirius_physical_operator>();

  // process_next_task should just return nullptr because there its not really connected to anything
  // and has no data
  std::vector<std::shared_ptr<sirius_pipeline>> visited;
  auto const next_op = creator.get_operator_for_next_task(mock_op.get(), visited);

  // Nothing should be scheduled
  REQUIRE_FALSE(next_op.is_ready);
}

TEST_CASE("get_operator_for_next_task for operator with data returns the operator",
          "[task_creator]")
{
  test_fixture fixture;

  testable_task_creator creator(
    fixture.lifecycle, 2, fixture.pipeline_exec, *fixture.memory_manager);

  // Create the source operator that we will call process_next_task on
  auto source_op = std::make_unique<mock_sirius_physical_operator>();

  // Create the hint operator that should be scheduled
  auto hint_op = std::make_unique<mock_sirius_physical_operator>();

  // Create a data repository for the port
  auto data_repo = std::make_unique<cucascade::shared_data_repository>();

  // Set up the hint operator with a "default" port that has a dest_pipeline
  // For this test, we'll set the dest_pipeline to nullptr since we're testing
  // through the testable_task_creator which captures what gets scheduled
  mock_pipeline_builder::setup_operator_with_pipeline_port(
    *hint_op,
    "default",
    MemoryBarrierType::PIPELINE,
    data_repo.get(),
    nullptr,  // src_pipeline
    nullptr   // dest_pipeline - will be captured by schedule()
  );

  // Configure source_op to return hint_op as the hint
  source_op->set_custom_hint(
    task_creation_hint{.hint = TaskCreationHint::READY, .producer = hint_op.get()});

  // Following source_op's READY hint must land on hint_op.
  std::vector<std::shared_ptr<sirius_pipeline>> visited;
  auto const next_op = creator.get_operator_for_next_task(source_op.get(), visited);

  REQUIRE(next_op.is_ready);
  REQUIRE(next_op.op == hint_op.get());

  // // Verify that schedule was called with the hint_op
  // auto scheduled_nodes = creator.get_scheduled_nodes();
  // REQUIRE(creator.get_schedule_count() == 1);
  // REQUIRE(scheduled_nodes.size() == 1);
  // REQUIRE(scheduled_nodes[0] == hint_op.get());
}

TEST_CASE("task_creator creates the first boundary task of a distributed SORT_SAMPLE with no input",
          "[task_creator]")
{
  test_fixture fixture;

  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.emplace_back(duckdb::OrderType::ASCENDING,
                      duckdb::OrderByNullType::NULLS_FIRST,
                      duckdb::make_uniq<duckdb::BoundReferenceExpression>(
                        duckdb::LogicalType::INTEGER, duckdb::idx_t{0}));
  // A SORT_SAMPLE that takes its boundaries from other processes owes its boundary tasks.
  struct one_partition final : sirius::op::cross_worker_sort_boundaries {
    void share(request const&, ::cuda::stream_ref) override {}
    [[nodiscard]] bool ready() const override { return false; }
    void on_ready(std::function<void()>) override {}
    void throw_if_failed() const override {}
    [[nodiscard]] std::size_t make_peak_bytes() const override { return 0; }
    sirius::op::sort_boundaries make(::cuda::stream_ref) override { return {}; }
  };
  sirius_physical_sort_sample sample(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    std::move(orders),
    /*estimated_cardinality=*/1000,
    sirius::op::split_equal_keys::no,
    /*sort_sample_bytes=*/1 << 20,
    /*max_partition_bytes=*/0);
  sample.set_cross_worker_boundaries(std::make_shared<one_partition>());
  sample.operator_id = 0;

  // This worker's upstream finished without producing a batch.
  cucascade::shared_data_repository repo;
  auto upstream = fixture.create_mock_pipeline();
  upstream->set_finished(true);
  auto port          = std::make_unique<sirius_physical_operator::port>();
  port->type         = MemoryBarrierType::PIPELINE;
  port->repo         = &repo;
  port->src_pipeline = upstream;
  sample.add_port("input", std::move(port));

  auto pipeline = fixture.create_mock_pipeline();
  sirius_pipeline_build_state build_state;
  build_state.add_pipeline_operator(*pipeline, sample);
  sample.set_pipeline(pipeline);

  testable_task_creator creator(
    fixture.lifecycle, 1, fixture.pipeline_exec, *fixture.memory_manager);
  pipeline->set_query_id(creator.query_id());
  creator.register_global_state(sample.operator_id,
                                std::make_shared<gpu_pipeline_task_global_state>(
                                  pipeline, sirius::test::make_test_telemetry_context()));
  creator.start_thread_pool();
  creator.task_creator::schedule(&sample);

  auto* queue         = fixture.pipeline_exec.get_pipeline_task_queue();
  auto const deadline = std::chrono::steady_clock::now() + 10s;
  while (queue->empty() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(10ms);
  }
  creator.stop_thread_pool();

  REQUIRE(queue->size() == 1);
  auto task = queue->try_pop();
  REQUIRE(task.has_value());
  auto* local = dynamic_cast<gpu_pipeline_task_local_state*>((*task)->local_state());
  REQUIRE(local != nullptr);
  // The task that shares this process's sample takes no batch.
  REQUIRE(local->_input_data != nullptr);
  CHECK(local->_input_data->get_type() == sirius::op::operator_data_type::INPUT_FREE);
}

TEST_CASE(
  "task_creator creates the second boundary task of a distributed SORT_SAMPLE once its "
  "hook wakes the pipeline",
  "[task_creator]")
{
  test_fixture fixture;

  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.emplace_back(duckdb::OrderType::ASCENDING,
                      duckdb::OrderByNullType::NULLS_FIRST,
                      duckdb::make_uniq<duckdb::BoundReferenceExpression>(
                        duckdb::LogicalType::INTEGER, duckdb::idx_t{0}));
  // The other processes' samples are in when the test says so.
  struct gathered_later final : sirius::op::cross_worker_sort_boundaries {
    void share(request const&, ::cuda::stream_ref) override { shared = true; }
    [[nodiscard]] bool ready() const override { return shared && others_shared; }
    void on_ready(std::function<void()> wake_up) override { wake = std::move(wake_up); }
    void throw_if_failed() const override {}
    [[nodiscard]] std::size_t make_peak_bytes() const override { return 0; }
    sirius::op::sort_boundaries make(::cuda::stream_ref) override { return {}; }
    std::atomic<bool> shared{false};
    std::atomic<bool> others_shared{false};
    std::function<void()> wake;
  };
  auto hook = std::make_shared<gathered_later>();
  sirius_physical_sort_sample sample(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    std::move(orders),
    /*estimated_cardinality=*/1000,
    sirius::op::split_equal_keys::no,
    /*sort_sample_bytes=*/1 << 20,
    /*max_partition_bytes=*/0);
  sample.set_cross_worker_boundaries(hook);
  sample.operator_id = 0;

  // This worker's upstream finished without producing a batch.
  cucascade::shared_data_repository repo;
  auto upstream = fixture.create_mock_pipeline();
  upstream->set_finished(true);
  auto port          = std::make_unique<sirius_physical_operator::port>();
  port->type         = MemoryBarrierType::PIPELINE;
  port->repo         = &repo;
  port->src_pipeline = upstream;
  sample.add_port("input", std::move(port));

  // Records a nomination and queues it as well, so what the hook's wake-up nominates is what the
  // manager loop makes a task of.
  struct queueing_task_creator final : testable_task_creator {
    using testable_task_creator::testable_task_creator;
    void schedule(sirius_physical_operator* request) override
    {
      testable_task_creator::schedule(request);
      task_creator::schedule(request);
    }
  };
  queueing_task_creator creator(
    fixture.lifecycle, 1, fixture.pipeline_exec, *fixture.memory_manager);
  auto pipeline = fixture.create_mock_pipeline();
  sirius_pipeline_build_state build_state;
  build_state.add_pipeline_operator(*pipeline, sample);
  build_state.set_pipeline_source(*pipeline, sample);
  // As planner::query does: the query id first, since the operator reads it with its pipeline.
  pipeline->set_query_id(creator.query_id());
  pipeline->set_task_creator(&creator);
  sample.set_pipeline(pipeline);
  sample.set_query_lifecycle(fixture.lifecycle);
  creator.register_global_state(sample.operator_id,
                                std::make_shared<gpu_pipeline_task_global_state>(
                                  pipeline, sirius::test::make_test_telemetry_context()));
  creator.start_thread_pool();

  auto* queue              = fixture.pipeline_exec.get_pipeline_task_queue();
  auto const wait_for_task = [&] {
    auto const deadline = std::chrono::steady_clock::now() + 10s;
    while (queue->empty() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(10ms);
    }
  };
  auto const gpus =
    fixture.memory_manager->get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  REQUIRE(!gpus.empty());
  auto const stream = cudf::get_default_stream();

  // The first task gives this process's sample and ends, as an executor would run it.
  creator.schedule(&sample);
  wait_for_task();
  auto first = queue->try_pop();
  REQUIRE(first.has_value());
  auto* sharing = dynamic_cast<gpu_pipeline_task_local_state*>((*first)->local_state());
  REQUIRE(sharing != nullptr);
  REQUIRE(sharing->_input_data != nullptr);
  sharing->_input_data->prepare_for_processing(gpus.front(), stream);
  static_cast<void>(sample.execute(*sharing->_input_data, stream));
  CHECK(hook->shared.load());

  // No task is made while the other processes' samples are awaited, and nothing asked for one.
  std::vector<std::shared_ptr<sirius_pipeline>> visited;
  CHECK_FALSE(creator.get_operator_for_next_task(&sample, visited).is_ready);
  auto const nominations = creator.get_schedule_count();

  // The last sample is in: the hook's wake-up nominates the pipeline's head.
  hook->others_shared = true;
  REQUIRE(static_cast<bool>(hook->wake));
  hook->wake();
  REQUIRE(creator.get_schedule_count() == nominations + 1);
  CHECK(creator.get_scheduled_nodes().back() == &sample);

  // That nomination is the only one made: from it the task creator makes the task that makes the
  // boundaries, which takes no batch either.
  wait_for_task();
  creator.stop_thread_pool();
  REQUIRE(queue->size() == 1);
  auto second = queue->try_pop();
  REQUIRE(second.has_value());
  auto* making = dynamic_cast<gpu_pipeline_task_local_state*>((*second)->local_state());
  REQUIRE(making != nullptr);
  REQUIRE(making->_input_data != nullptr);
  CHECK(making->_input_data->get_type() == sirius::op::operator_data_type::INPUT_FREE);
  // It is claimed: no third task.
  CHECK(sample.get_next_task_input_data() == nullptr);
}

TEST_CASE("compute_pipeline_priorities ranks source-first and downstream-first", "[task_creator]")
{
  test_fixture fixture;
  // build --FULL--> join <--PIPELINE-- probe;  join, other --PIPELINE--> merge --> result.
  // One operator per pipeline is its source and its sink, as the planner wires ports.
  std::vector<std::unique_ptr<mock_sirius_physical_operator>> ops;
  std::vector<std::shared_ptr<sirius_pipeline>> pipelines;
  sirius_pipeline_build_state build_state;
  auto const add = [&] {
    auto pipeline = fixture.create_mock_pipeline();
    auto& op      = *ops.emplace_back(std::make_unique<mock_sirius_physical_operator>());
    op.set_pipeline(pipeline);
    build_state.set_pipeline_source(*pipeline, op);
    build_state.set_pipeline_sink(
      *pipeline, sirius::optional_ptr<sirius_physical_operator>(&op), 0);
    pipelines.push_back(pipeline);
    return pipelines.back();
  };
  auto const connect = [](std::shared_ptr<sirius_pipeline> const& from,
                          std::shared_ptr<sirius_pipeline> const& to,
                          MemoryBarrierType barrier,
                          std::string_view port_name) {
    auto port           = std::make_unique<sirius_physical_operator::port>();
    port->type          = barrier;
    port->src_pipeline  = from;
    port->dest_pipeline = to;
    to->get_source()->add_port(port_name, std::move(port));
    from->get_sink()->add_next_port_after_sink(
      {to->get_source().get(), port_name, quent::now_v7()});
  };
  auto build  = add();
  auto probe  = add();
  auto join   = add();
  auto other  = add();
  auto merge  = add();
  auto result = add();
  connect(build, join, MemoryBarrierType::FULL, "build");
  connect(probe, join, MemoryBarrierType::PIPELINE, "default");
  connect(join, merge, MemoryBarrierType::PIPELINE, "left");
  connect(other, merge, MemoryBarrierType::PIPELINE, "right");
  connect(merge, result, MemoryBarrierType::PIPELINE, "default");
  sirius::pipeline::assign_operator_ids(pipelines);

  auto tctx           = sirius::test::make_test_telemetry_context();
  auto const query_id = make_query_id(1);
  sirius::planner::query query(
    pipelines, tctx->context(), query_id, {quent::now_v7(), tctx->worker_id().raw(), query_id});

  // Ranks within the query, in the order build, probe, join, other, merge, result.
  auto const ranks = [&](bool downstream_first) {
    task_creator creator(fixture.lifecycle,
                         task_creator_config{.downstream_first = downstream_first},
                         *fixture.memory_manager);
    auto const priorities = creator.compute_pipeline_priorities(query);
    std::vector<queue_priority> out;
    for (auto const& pipeline : pipelines) {
      out.push_back(priorities.at(pipeline.get()) & 0xFFFF'FFFF);
    }
    return out;
  };
  // Source-first: a shared endpoint (merge) runs as soon as its first branch wants it.
  CHECK(ranks(false) == std::vector<queue_priority>{0, 1, 2, 5, 3, 4});
  // Downstream-first: merge ranks ahead of both branches that feed it, and the probe-side scan
  // ranks ahead of the build-side scan.
  CHECK(ranks(true) == std::vector<queue_priority>{5, 4, 3, 2, 1, 0});
}

//===----------------------------------------------------------------------===//
// Consumers that run ahead of their producer and hold it back
//===----------------------------------------------------------------------===//

namespace {

/// An operator that says whether its pipeline is scheduled ahead of the one producing its input.
class chained_operator final : public mock_sirius_physical_operator {
 public:
  [[nodiscard]] bool runs_ahead_of_producer() const noexcept override { return ahead; }
  bool ahead = false;
};

/// A source that owes a number of tasks, each on an input that holds no batch.
class owing_source final : public mock_sirius_physical_operator {
 public:
  [[nodiscard]] bool all_ports_empty() override { return owed.load() == 0; }
  std::unique_ptr<sirius::op::operator_data> get_next_task_input_data() override
  {
    if (owed.load() == 0) { return nullptr; }
    owed.fetch_sub(1);
    return std::make_unique<sirius::op::operator_data>();
  }
  std::atomic<int> owed{0};
};

/// A consumer that says whether its input is backlogged, and counts how often it is asked.
class backlogged_consumer final : public mock_sirius_physical_operator {
 public:
  [[nodiscard]] bool input_backlogged(std::string_view port_id) override
  {
    if (port_id == "default") { asked.fetch_add(1); }
    return backlogged.load();
  }
  std::atomic<bool> backlogged{true};
  std::atomic<int> asked{0};
};

}  // namespace

TEST_CASE("task_creator serves a pipeline that runs ahead of its producer before that producer",
          "[task_creator]")
{
  test_fixture fixture;
  testable_task_creator creator(
    fixture.lifecycle, 1, fixture.pipeline_exec, *fixture.memory_manager);

  // Three pipelines of one operator each, every one feeding the next: a scan, a sort, a merge.
  std::array<chained_operator, 3> nodes;
  std::array<cucascade::shared_data_repository, 2> repos;
  std::vector<std::shared_ptr<sirius_pipeline>> pipelines;
  sirius_pipeline_build_state build_state;
  for (auto& node : nodes) {
    auto pipeline = std::make_shared<sirius_pipeline>(fixture.build_ctx);
    build_state.set_pipeline_source(*pipeline, node);
    build_state.set_pipeline_sink(*pipeline, &node, 0);
    node.set_pipeline(pipeline);
    pipelines.push_back(std::move(pipeline));
  }
  for (std::size_t producer = 0; producer + 1 < nodes.size(); ++producer) {
    auto port           = std::make_unique<sirius_physical_operator::port>();
    port->type          = MemoryBarrierType::PARTIAL;
    port->repo          = &repos[producer];
    port->src_pipeline  = pipelines[producer];
    port->dest_pipeline = pipelines[producer + 1];
    nodes[producer + 1].add_port("default", std::move(port));
    nodes[producer].add_next_port_after_sink({&nodes[producer + 1], "default"});
  }
  sirius::pipeline::assign_operator_ids(pipelines);
  auto tctx = sirius::test::make_test_telemetry_context();
  sirius::telemetry::query_telemetry_info tinfo{
    quent::now_v7(), tctx->worker_id().raw(), creator.query_id()};
  sirius::planner::query planned(pipelines, tctx->context(), creator.query_id(), tinfo);

  // The pipelines in the order their priorities serve them: lowest value first.
  auto const served = [&] {
    auto const priorities = creator.compute_pipeline_priorities(planned);
    REQUIRE(priorities.size() == pipelines.size());
    std::vector<std::size_t> order{0, 1, 2};
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return priorities.at(pipelines[a].get()) < priorities.at(pipelines[b].get());
    });
    return order;
  };

  // Plan order.
  CHECK(served() == std::vector<std::size_t>{0, 1, 2});
  // The sort trades places with the scan that feeds it; the merge keeps its place.
  nodes[1].ahead = true;
  CHECK(served() == std::vector<std::size_t>{1, 0, 2});
  // A chain of such pipelines is reversed as a whole.
  nodes[2].ahead = true;
  CHECK(served() == std::vector<std::size_t>{2, 1, 0});
  // A pipeline trades places with its own producer only.
  nodes[1].ahead = false;
  CHECK(served() == std::vector<std::size_t>{0, 2, 1});
}

TEST_CASE("task_creator creates no task for a producer while its consumer reports a backlog",
          "[task_creator]")
{
  test_fixture fixture;

  owing_source producer;
  backlogged_consumer consumer;
  producer.operator_id = 0;
  consumer.operator_id = 1;
  producer.owed        = 2;
  producer.set_custom_hint(
    task_creation_hint{.hint = TaskCreationHint::READY, .producer = &producer});

  // The producer ends its pipeline and feeds the consumer's input port.
  cucascade::shared_data_repository repo;
  auto pipeline = fixture.create_mock_pipeline();
  sirius_pipeline_build_state build_state;
  build_state.add_pipeline_operator(*pipeline, producer);
  build_state.set_pipeline_source(*pipeline, producer);
  build_state.set_pipeline_sink(*pipeline, &producer, 0);
  producer.set_pipeline(pipeline);
  auto port          = std::make_unique<sirius_physical_operator::port>();
  port->type         = MemoryBarrierType::PARTIAL;
  port->repo         = &repo;
  port->src_pipeline = pipeline;
  consumer.add_port("default", std::move(port));
  producer.add_next_port_after_sink({&consumer, "default"});

  testable_task_creator creator(
    fixture.lifecycle, 1, fixture.pipeline_exec, *fixture.memory_manager);
  pipeline->set_query_id(creator.query_id());
  creator.register_global_state(producer.operator_id,
                                std::make_shared<gpu_pipeline_task_global_state>(
                                  pipeline, sirius::test::make_test_telemetry_context()));
  creator.start_thread_pool();

  auto* queue           = fixture.pipeline_exec.get_pipeline_task_queue();
  auto const wait_until = [](auto const& done) {
    auto const deadline = std::chrono::steady_clock::now() + 10s;
    while (!done() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(10ms);
    }
  };

  // The request reaches the producer and its consumer is asked: no task is made, and the
  // producer keeps the tasks it owes.
  creator.task_creator::schedule(&producer);
  wait_until([&] { return consumer.asked.load() > 0; });
  REQUIRE(consumer.asked.load() > 0);
  CHECK(queue->empty());
  CHECK(producer.owed.load() == 2);

  // The backlog is gone: the next request makes every task the producer owes.
  consumer.backlogged = false;
  creator.task_creator::schedule(&producer);
  wait_until([&] { return queue->size() == 2; });
  creator.stop_thread_pool();
  REQUIRE(queue->size() == 2);
  CHECK(producer.owed.load() == 0);
  while (queue->try_pop().has_value()) {}
}
