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
#include "cuda/gpu_completion.hpp"
#include "exec/channel.hpp"
#include "exec/config.hpp"
#include "pipeline/gpu_pipeline_executor.hpp"
#include "pipeline/gpu_pipeline_task.hpp"
#include "pipeline/gpu_task_admission.hpp"
#include "pipeline/oom_reschedule_exception.hpp"
#include "pipeline/pipeline_build_context.hpp"
#include "pipeline/sirius_pipeline_task_states.hpp"
#include "pipeline/task_request.hpp"
#include "scan/test_utils.hpp"
#include "utils/telemetry_utils.hpp"
#include "utils/test_physical_operator.hpp"

#include <rmm/device_buffer.hpp>

#include <absl/cleanup/cleanup.h>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr std::size_t kReservationBytes = 20 * 1024 * 1024;
constexpr std::size_t kAllocationBytes  = 10 * 1024 * 1024;

class test_gpu_pipeline_task_global_state
  : public sirius::pipeline::sirius_pipeline_task_global_state {
 public:
  test_gpu_pipeline_task_global_state()
    : sirius_pipeline_task_global_state(nullptr, sirius::test::make_test_telemetry_context())
  {
  }

  void add_error(std::string message)
  {
    std::cerr << message << std::endl;
    error_count.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(error_mutex);
    errors.push_back(std::move(message));
  }

  std::atomic<int> estimated_count{0};
  std::atomic<int> executed_count{0};
  std::atomic<int> error_count{0};
  std::mutex error_mutex;
  std::vector<std::string> errors;

  std::mutex memory_mutex;
  std::vector<std::size_t> memory_consumption;
};

class test_gpu_pipeline_task_local_state : public sirius::pipeline::gpu_pipeline_task_local_state {
 public:
  using sirius::pipeline::gpu_pipeline_task_local_state::gpu_pipeline_task_local_state;
};

class sirius_pipeline_task : public sirius::pipeline::gpu_pipeline_task {
 public:
  sirius_pipeline_task(uint64_t task_id,
                       std::unique_ptr<test_gpu_pipeline_task_local_state> local_state,
                       std::shared_ptr<test_gpu_pipeline_task_global_state> global_state)
    : gpu_pipeline_task(task_id,
                        std::vector<cucascade::shared_data_repository*>{},
                        std::move(local_state),
                        std::move(global_state))
  {
  }

  void execute(::cuda::stream_ref stream) override
  {
    auto& global = _global_state->cast<test_gpu_pipeline_task_global_state>();
    auto& local  = _local_state->cast<test_gpu_pipeline_task_local_state>();

    auto reservation = local.release_reservation();
    if (!reservation) {
      global.add_error("Missing GPU memory reservation for task.");
      global.executed_count.fetch_add(1, std::memory_order_relaxed);
      return;
    }

    auto& mem_space = reservation->get_memory_space();
    auto* allocator =
      reservation->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
    if (!allocator) {
      global.add_error("Missing reservation-aware allocator for GPU memory space.");
      global.executed_count.fetch_add(1, std::memory_order_relaxed);
      return;
    }

    if (!allocator->attach_reservation_to_tracker(stream, std::move(reservation))) {
      global.add_error("Failed to attach reservation to stream tracker.");
      global.executed_count.fetch_add(1, std::memory_order_relaxed);
      return;
    }

    void* allocation = nullptr;
    try {
      allocation = allocator->allocate(stream, kAllocationBytes, alignof(std::max_align_t));
    } catch (const std::exception& e) {
      global.add_error(std::string("GPU allocation failed: ") + e.what());
      allocator->reset_stream_reservation(stream);
      global.executed_count.fetch_add(1, std::memory_order_relaxed);
      return;
    }

    allocator->deallocate(stream, allocation, kAllocationBytes, alignof(std::max_align_t));

    auto consumed_bytes = mem_space.get_total_reserved_memory();
    {
      std::lock_guard<std::mutex> lock(global.memory_mutex);
      global.memory_consumption.push_back(consumed_bytes);
    }

    allocator->reset_stream_reservation(stream);
    global.executed_count.fetch_add(1, std::memory_order_relaxed);
  }

  sirius::pipeline::reservation_size_info get_estimated_reservation_size_info(
    const cucascade::memory::memory_space* /*target_space*/) const override
  {
    _global_state->cast<test_gpu_pipeline_task_global_state>().estimated_count.fetch_add(1);
    sirius::pipeline::reservation_size_info info;
    info.reservation_size = kReservationBytes;
    return info;
  }

  std::vector<sirius::op::sirius_physical_operator*> get_output_consumers() override { return {}; }
};

// Only the error diagnostic throws; normal manager startup/shutdown remains usable.
class throwing_error_sink : public sirius::log::sink {
 public:
  explicit throwing_error_sink(
    std::shared_ptr<sirius::pipeline::completion_handler> completion = {})
    : completion_(std::move(completion))
  {
  }
  void set_level(sirius::log::level) override {}
  bool should_log(sirius::log::level level) const override
  {
    return level == sirius::log::level::error;
  }
  void log(sirius::log::level, const std::source_location&, std::string_view) override
  {
    ++attempts;
    if (completion_ && !completion_->has_error()) { reported_first = false; }
    throw std::runtime_error("diagnostic failure");
  }
  bool flush() override { return true; }

  std::atomic<int> attempts{0};
  std::atomic<bool> reported_first{true};

 private:
  std::shared_ptr<sirius::pipeline::completion_handler> completion_;
};

class failing_gpu_task : public sirius_pipeline_task {
 public:
  failing_gpu_task(std::shared_ptr<test_gpu_pipeline_task_global_state> global,
                   bool preparation_failure,
                   bool nonstandard_exception)
    : sirius_pipeline_task(
        1, std::make_unique<test_gpu_pipeline_task_local_state>(nullptr), std::move(global)),
      preparation_failure_(preparation_failure),
      nonstandard_exception_(nonstandard_exception)
  {
  }
  sirius::pipeline::reservation_size_info get_estimated_reservation_size_info(
    const cucascade::memory::memory_space* space) const override
  {
    if (preparation_failure_) { fail(); }
    return sirius_pipeline_task::get_estimated_reservation_size_info(space);
  }
  void execute(::cuda::stream_ref) override { fail(); }

 private:
  [[noreturn]] void fail() const
  {
    if (nonstandard_exception_) { throw 42; }
    throw std::runtime_error("original task failure");
  }
  bool preparation_failure_;
  bool nonstandard_exception_;
};

// Hold the production manager before it can pop any staging task. The gate is test-local;
// no production callback or alternative manager protocol is needed to control the interleaving.
class paused_gpu_executor : public sirius::pipeline::gpu_pipeline_executor {
 public:
  using gpu_pipeline_executor::gpu_pipeline_executor;

  ~paused_gpu_executor() override
  {
    resume_manager_for_test();
    stop();
  }

  void resume_manager_for_test()
  {
    if (!resumed_) {
      resumed_ = true;
      resume_.set_value();
    }
  }

 protected:
  void manager_loop() override
  {
    ready_to_run_.wait();
    gpu_pipeline_executor::manager_loop();
  }

 private:
  std::promise<void> resume_;
  std::future<void> ready_to_run_{resume_.get_future()};
  bool resumed_{false};
};

}  // namespace

TEST_CASE("GPU admission budgets scale with reservable memory", "[gpu_task_admission]")
{
  using sirius::pipeline::gpu_task_admission;
  constexpr auto max = std::numeric_limits<std::size_t>::max();
  CHECK(gpu_task_admission::budget_bytes(max, "100") == max);
  CHECK(gpu_task_admission::budget_bytes(187690070835ULL, "30") == 56307021250ULL);
  for (auto setting : {"", "0", "-1", "101", "1x", "999999999999999"}) {
    CHECK(gpu_task_admission::budget_bytes(1000, setting) == 0);
  }
  gpu_task_admission disabled(0);
  auto first = disabled.acquire([] { return 42; }, [] { return true; });
  REQUIRE(first);
  CHECK(disabled.acquire([] { return 42; }, [] { return true; }).has_value());
  CHECK(disabled.admitted() == 0);
}

TEST_CASE("GPU admission accounts for aggregate bytes and releases discarded work",
          "[gpu_task_admission]")
{
  using sirius::pipeline::gpu_task_admission;
  gpu_task_admission gate(80);
  auto cancel_if_blocked = [] { return true; };
  std::vector<gpu_task_admission::permit> held;
  for (int i = 0; i < 8; ++i) {
    auto grant = gate.acquire([] { return 10; }, cancel_if_blocked);
    REQUIRE(grant);
    held.emplace_back(std::move(*grant));
  }
  CHECK(gate.peak() == 8);
  CHECK_FALSE(gate.acquire([] { return 1; }, cancel_if_blocked).has_value());
  held.pop_back();
  CHECK_FALSE(gate.acquire([] { return 11; }, cancel_if_blocked).has_value());
  CHECK(gate.acquire([] { return 10; }, cancel_if_blocked).has_value());
  held.clear();
  {
    auto retry =
      gate.acquire([] { return std::numeric_limits<std::size_t>::max(); }, cancel_if_blocked);
    REQUIRE(retry);
    CHECK_FALSE(gate.acquire([] { return 1; }, cancel_if_blocked).has_value());
  }
  CHECK(gate.acquire([] { return 80; }, cancel_if_blocked).has_value());
}

TEST_CASE("GPU admission rechecks a changed estimate after a worker releases memory",
          "[gpu_task_admission][concurrency]")
{
  using namespace std::chrono_literals;
  sirius::pipeline::gpu_task_admission gate(80);
  auto first  = gate.acquire([] { return 50; }, [] { return true; });
  auto second = gate.acquire([] { return 30; }, [] { return true; });
  REQUIRE(first);
  REQUIRE(second);
  // Wait for the manager to observe the full budget before releasing the first task.
  std::promise<void> waiting;
  auto worker         = std::async(std::launch::async, [&, held = std::move(first)]() mutable {
    if (waiting.get_future().wait_for(2s) == std::future_status::ready) { held.reset(); }
  });
  bool waiting_once   = true;
  int estimates       = 0;
  auto const deadline = std::chrono::steady_clock::now() + 5s;
  auto grant          = gate.acquire(
    [&] {
      if (++estimates == 1) { return 40; }
      // The reload grew while blocked. It cannot fit alongside the second task.
      return 60;
    },
    [&] {
      if (estimates == 1 && waiting_once) {
        waiting_once = false;
        waiting.set_value();
      }
      if (estimates == 2) { second.reset(); }
      return std::chrono::steady_clock::now() > deadline;
    });
  worker.get();
  REQUIRE(grant);
  CHECK(estimates == 3);
  CHECK(gate.deferred() == 1);
}

TEST_CASE("GPU cancellation preserves staged work until the manager restores readiness",
          "[gpu_pipeline_executor][query_lifecycle_gate][concurrency]")
{
  using namespace std::chrono_literals;
  const auto cancelled_query = sirius::make_query_id(7);
  const auto next_query      = sirius::make_query_id(0);  // Detached test tasks use query 0.
  sirius::exec::query_lifecycle_registry lifecycle;
  lifecycle.open_query(cancelled_query);
  lifecycle.open_query(next_query);
  auto manager    = initialize_memory_manager(1);
  auto* mem_space = manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(mem_space);

  // Supply a real query identity and a valid operator for task destruction callbacks.
  sirius::op::test_physical_operator source(sirius::op::SiriusPhysicalOperatorType::FILTER, {}, 0);
  auto pipe = std::make_shared<sirius::pipeline::sirius_pipeline>(
    sirius::pipeline::pipeline_build_context{sirius::test::make_test_telemetry_context()});
  sirius::pipeline::sirius_pipeline_build_state build_state;
  build_state.set_pipeline_source(*pipe, source);
  build_state.set_pipeline_sink(*pipe, &source, 1);
  pipe->set_query_id(cancelled_query);
  auto cancelled_state = std::make_shared<test_gpu_pipeline_task_global_state>();
  cancelled_state->set_pipeline(pipe);
  auto next_state = std::make_shared<test_gpu_pipeline_task_global_state>();
  auto make_task  = [](auto state) {
    return std::make_unique<sirius_pipeline_task>(
      1,
      std::make_unique<test_gpu_pipeline_task_local_state>(
        std::make_unique<sirius::op::pipelineable_operator_data>(
          std::vector<std::shared_ptr<cucascade::data_batch>>{})),
      std::move(state));
  };

  sirius::exec::channel<std::unique_ptr<sirius::pipeline::task_request>> requests;
  paused_gpu_executor executor(lifecycle,
                               {1, "cancel-staging"},
                               mem_space,
                               requests.make_publisher(),
                               nullptr,
                               sirius::test::make_test_telemetry_context());
  executor.start();
  REQUIRE(executor.schedule(make_task(cancelled_state)));
  REQUIRE(lifecycle.activity(cancelled_query).work == 1);

  // Freeze the queue-insertion-before-pop interleaving. In production the scheduler has
  // consumed readiness for this accepted handoff; cancellation must not remove its task.
  lifecycle.quiesce_and_wait_for_submissions(cancelled_query);
  executor.discard_query_tasks(cancelled_query);
  CHECK_FALSE(executor.is_task_queue_empty());
  CHECK(lifecycle.activity(cancelled_query).work == 1);
  executor.resume_manager_for_test();

  auto take_readiness = [&] {
    std::unique_ptr<sirius::pipeline::task_request> request;
    auto deadline = std::chrono::steady_clock::now() + 5s;
    while (!(request = requests.try_get()) && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(1ms);
    }
    return request;
  };
  // The first announcement belongs to the staged handoff. The second proves the real manager
  // popped and discarded the cancelled task, released its slot, and entered its next iteration.
  for (int i = 0; i < 2; ++i) {
    auto request = take_readiness();
    REQUIRE(request);
    CHECK(request->kind == sirius::pipeline::task_request_kind::device_ready);
    CHECK(request->device_id == 0);
  }
  CHECK(cancelled_state->estimated_count.load() == 0);
  CHECK(cancelled_state->executed_count.load() == 0);
  REQUIRE(lifecycle.activity(cancelled_query).work == 0);
  lifecycle.wait_for_work(cancelled_query);
  lifecycle.close(cancelled_query);

  // Use the restored readiness to run a different query without restarting the executor.
  REQUIRE(executor.schedule(make_task(next_state)));
  auto request = take_readiness();
  REQUIRE(request);
  CHECK(request->kind == sirius::pipeline::task_request_kind::device_ready);
  // With one worker slot, this announcement follows completion of the task and its epilogue.
  CHECK(next_state->executed_count.load() == 1);
  CHECK(next_state->error_count.load() == 0);
  REQUIRE(lifecycle.activity(next_query).work == 0);
  lifecycle.quiesce_and_wait_for_submissions(next_query);
  lifecycle.wait_for_work(next_query);
  lifecycle.close(next_query);
  executor.stop();
}

// Post-v1.0 push-model: tasks are pushed directly to the executor (see commit 90dc104 —
// management_eventloop now pops tasks from _task_queue and routes by preferred_device_id;
// gpu_pipeline_executor no longer publishes task_requests on a pull channel). The test
// keeps the request_channel wiring to validate executor construction, but schedules
// tasks directly instead of waiting on `request_channel.get()`.
TEST_CASE("GPU pipeline executor schedules GPU tasks directly (push-model)",
          "[gpu_pipeline_executor]")
{
  std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> manager;
  try {
    cucascade::memory::reservation_manager_configurator builder;
    builder.set_number_of_gpus(1)
      .set_gpu_usage_limit(256 * 1024 * 1024)
      .set_reservation_fraction_per_gpu(0.75)
      .set_per_numa_region_capacity(1 * 1024 * 1024 * 1024)
      .use_gpu_id_as_host_id()
      .track_reservation_per_stream(false)
      .set_reservation_fraction_per_numa_region(0.75);
    auto space_configs = builder.build();
    manager =
      std::make_unique<sirius::memory::sirius_memory_reservation_manager>(std::move(space_configs));
  } catch (const std::exception& e) {
    WARN("Skipping test due to insufficient GPUs: " << e.what());
    return;
  }

  auto* mem_space = manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  if (!mem_space) {
    WARN("Skipping test because no GPU memory space is available.");
    return;
  }

  sirius::exec::channel<std::unique_ptr<sirius::pipeline::task_request>> request_channel;
  auto request_publisher = request_channel.make_publisher();

  sirius::exec::thread_pool_config config;
  config.num_threads        = 2;
  config.thread_name_prefix = "gpu-pipeline-test";

  sirius::exec::query_lifecycle_registry lifecycle;
  lifecycle.open_query(sirius::make_query_id(0));
  sirius::pipeline::gpu_pipeline_executor executor(lifecycle,
                                                   config,
                                                   mem_space,
                                                   std::move(request_publisher),
                                                   nullptr,
                                                   sirius::test::make_test_telemetry_context());
  auto global_state = std::make_shared<test_gpu_pipeline_task_global_state>();

  const int num_tasks = 10;
  std::atomic<int> dispatched{0};

  executor.start();

  std::thread request_handler([&]() {
    // Push-model: schedule tasks directly onto the executor. The executor's
    // manager_loop handles capacity/reservation internally (bounded_pool->reserve()).
    while (dispatched.load(std::memory_order_relaxed) < num_tasks) {
      auto local_state = std::make_unique<test_gpu_pipeline_task_local_state>(
        std::make_unique<sirius::op::pipelineable_operator_data>(
          std::vector<std::shared_ptr<cucascade::data_batch>>{}));
      auto task = std::make_unique<sirius_pipeline_task>(
        static_cast<uint64_t>(dispatched.load(std::memory_order_relaxed)),
        std::move(local_state),
        global_state);
      executor.schedule(std::move(task));
      dispatched.fetch_add(1, std::memory_order_relaxed);
    }
  });

  auto start_time = std::chrono::steady_clock::now();
  auto timeout    = std::chrono::seconds(20);
  while (global_state->executed_count.load(std::memory_order_relaxed) < num_tasks) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if (std::chrono::steady_clock::now() - start_time > timeout) {
      executor.stop();
      request_channel.close();
      request_handler.join();
      FAIL("Timed out waiting for GPU pipeline tasks to complete.");
    }
  }

  executor.stop();
  request_channel.close();
  request_handler.join();

  if (global_state->error_count.load(std::memory_order_relaxed) > 0) {
    std::lock_guard<std::mutex> lock(global_state->error_mutex);
    for (const auto& error : global_state->errors) {
      INFO(error);
    }
  }

  REQUIRE(global_state->error_count.load(std::memory_order_relaxed) == 0);
  REQUIRE(global_state->executed_count.load(std::memory_order_relaxed) == num_tasks);

  {
    std::lock_guard<std::mutex> lock(global_state->memory_mutex);
    REQUIRE(global_state->memory_consumption.size() == static_cast<size_t>(num_tasks));
    for (auto consumed_bytes : global_state->memory_consumption) {
      REQUIRE(consumed_bytes >= kReservationBytes);
    }
  }
}

TEST_CASE("GPU errors precede terminal task destruction even when logging throws",
          "[gpu_pipeline_executor][query_lifecycle_gate]")
{
  using namespace std::chrono_literals;
  bool allocation_failure    = false;
  bool preparation_failure   = false;
  bool nonstandard_exception = false;
  SECTION("ownership allocation error") { allocation_failure = true; }
  SECTION("preparation error") { preparation_failure = true; }
  SECTION("unknown preparation error")
  {
    preparation_failure   = true;
    nonstandard_exception = true;
  }
  SECTION("worker error") {}
  SECTION("unknown worker error") { nonstandard_exception = true; }

  auto completion    = std::make_shared<sirius::pipeline::completion_handler>();
  auto done          = completion->get_awaitable();
  auto previous_sink = sirius::log::get_sink();
  auto sink          = std::make_shared<throwing_error_sink>(completion);
  sirius::log::set_sink(sink);
  absl::Cleanup restore_sink = [&] { sirius::log::set_sink(previous_sink); };

  const auto failed_query = sirius::make_query_id(7);
  const auto next_query   = sirius::make_query_id(0);
  sirius::exec::query_lifecycle_registry lifecycle;
  lifecycle.open_query(failed_query);
  lifecycle.open_query(next_query);
  auto manager    = initialize_memory_manager(1);
  auto* mem_space = manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(mem_space);

  // A real exhausted terminal pipeline: destroying its sole task attempts success publication.
  sirius::op::test_physical_operator terminal(
    sirius::op::SiriusPhysicalOperatorType::RESULT_COLLECTOR, {}, 0);
  auto pipe = std::make_shared<sirius::pipeline::sirius_pipeline>(
    sirius::pipeline::pipeline_build_context{sirius::test::make_test_telemetry_context()});
  sirius::pipeline::sirius_pipeline_build_state build_state;
  build_state.set_pipeline_source(*pipe, terminal);
  build_state.set_pipeline_sink(*pipe, &terminal, 1);
  pipe->set_query_id(failed_query);
  pipe->set_completion_handler(completion);
  auto global = std::make_shared<test_gpu_pipeline_task_global_state>();
  global->set_pipeline(pipe);
  global->set_completion_handler(completion);

  sirius::exec::channel<std::unique_ptr<sirius::pipeline::task_request>> requests;
  class allocation_failure_executor : public sirius::pipeline::gpu_pipeline_executor {
   public:
    using gpu_pipeline_executor::gpu_pipeline_executor;
    bool fail_allocation = false;

   protected:
    void manager_loop() override
    {
      sirius::gpu_completion_test_hooks hooks;
      hooks.before_task_owner_allocation = [&] {
        if (std::exchange(fail_allocation, false)) throw std::bad_alloc{};
      };
      gpu_pipeline_executor::manager_loop();
    }
  };
  allocation_failure_executor executor(lifecycle,
                                       {1, "error-logging"},
                                       mem_space,
                                       requests.make_publisher(),
                                       nullptr,
                                       sirius::test::make_test_telemetry_context());
  executor.fail_allocation = allocation_failure;
  executor.start();
  REQUIRE(executor.schedule(
    std::make_unique<failing_gpu_task>(global, preparation_failure, nonstandard_exception)));
  REQUIRE(done.wait_for(5s) == std::future_status::ready);
  if (allocation_failure) {
    CHECK_THROWS_AS(done.get(), std::bad_alloc);
  } else if (nonstandard_exception) {
    try {
      done.get();
      FAIL("expected original nonstandard task exception");
    } catch (int error) {
      CHECK(error == 42);
    }
  } else {
    CHECK_THROWS_WITH(done.get(), "original task failure");
  }
  lifecycle.quiesce_and_wait_for_submissions(failed_query);
  lifecycle.wait_for_work(failed_query);
  CHECK(completion->has_error());
  CHECK(pipe->is_pipeline_finished());
  CHECK(lifecycle.activity(failed_query).work == 0);
#if SIRIUS_ACTIVE_LOG_LEVEL <= SIRIUS_LOG_LEVEL_ERROR
  CHECK(sink->attempts == 1);
  CHECK(sink->reported_first);
#endif
  lifecycle.close(failed_query);

  // An unrelated query can use the same manager and worker after the error.
  auto next_state = std::make_shared<test_gpu_pipeline_task_global_state>();
  REQUIRE(executor.schedule(std::make_unique<sirius_pipeline_task>(
    2, std::make_unique<test_gpu_pipeline_task_local_state>(nullptr), next_state)));
  auto deadline = std::chrono::steady_clock::now() + 5s;
  while (next_state->executed_count.load() == 0 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  executor.stop();
  CHECK(next_state->executed_count.load() == 1);
  CHECK(next_state->error_count.load() == 0);
  lifecycle.quiesce_and_wait_for_submissions(next_query);
  CHECK(lifecycle.activity(next_query).work == 0);
  lifecycle.close(next_query);
}

TEST_CASE("A finalize failure after a successful task fails the query, not the process",
          "[gpu_pipeline_executor][issue-1625]")
{
  using namespace std::chrono_literals;
  auto completion = std::make_shared<sirius::pipeline::completion_handler>();
  auto done       = completion->get_awaitable();

  const auto query = sirius::make_query_id(7);
  sirius::exec::query_lifecycle_registry lifecycle;
  lifecycle.open_query(query);
  auto manager    = initialize_memory_manager(1);
  auto* mem_space = manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(mem_space);

  // A terminal pipeline whose sole task succeeds; destroying that task finalizes `failing`.
  sirius::op::test_physical_operator terminal(
    sirius::op::SiriusPhysicalOperatorType::RESULT_COLLECTOR, {}, 0);
  sirius::op::test_physical_operator failing(
    sirius::op::SiriusPhysicalOperatorType::PROJECTION, {}, 0);
  failing.add_finalize_listener([] { throw std::runtime_error("finalize failed"); });
  auto pipe = std::make_shared<sirius::pipeline::sirius_pipeline>(
    sirius::pipeline::pipeline_build_context{sirius::test::make_test_telemetry_context()});
  sirius::pipeline::sirius_pipeline_build_state build_state;
  build_state.set_pipeline_source(*pipe, terminal);
  build_state.add_pipeline_operator(*pipe, failing);
  build_state.set_pipeline_sink(*pipe, &terminal, 1);
  pipe->set_query_id(query);
  pipe->set_completion_handler(completion);
  auto global = std::make_shared<test_gpu_pipeline_task_global_state>();
  global->set_pipeline(pipe);
  global->set_completion_handler(completion);

  sirius::exec::channel<std::unique_ptr<sirius::pipeline::task_request>> requests;
  sirius::pipeline::gpu_pipeline_executor executor(lifecycle,
                                                   {1, "finalize-failure"},
                                                   mem_space,
                                                   requests.make_publisher(),
                                                   nullptr,
                                                   sirius::test::make_test_telemetry_context());
  executor.start();
  REQUIRE(executor.schedule(std::make_unique<sirius_pipeline_task>(
    1, std::make_unique<test_gpu_pipeline_task_local_state>(nullptr), global)));
  REQUIRE(done.wait_for(5s) == std::future_status::ready);
  CHECK_THROWS_WITH(done.get(), "finalize failed");
  lifecycle.quiesce_and_wait_for_submissions(query);
  lifecycle.wait_for_work(query);
  executor.stop();
  CHECK(global->executed_count.load() == 1);
  CHECK(global->error_count.load() == 0);
  CHECK_FALSE(pipe->is_pipeline_finished());
  lifecycle.close(query);
}

TEST_CASE("bounded pool survives a throwing error sink and releases its slot",
          "[bounded_thread_pool]")
{
  bool nonstandard_exception = false;
  SECTION("standard exception") {}
  SECTION("unknown exception") { nonstandard_exception = true; }
  auto previous_sink = sirius::log::get_sink();
  auto sink          = std::make_shared<throwing_error_sink>();
  sirius::log::set_sink(sink);
  absl::Cleanup restore_sink = [&] { sirius::log::set_sink(previous_sink); };
  sirius::exec::bounded_thread_pool pool(1, "throwing-log");
  pool.dispatch(pool.reserve(), [=] {
    if (nonstandard_exception) { throw 42; }
    throw std::runtime_error("worker failure");
  });
  pool.wait_all();
#if SIRIUS_ACTIVE_LOG_LEVEL <= SIRIUS_LOG_LEVEL_ERROR
  CHECK(sink->attempts == 1);
#endif
  std::atomic<bool> ran{false};
  pool.dispatch(pool.reserve(), [&] { ran = true; });
  pool.wait_all();
  CHECK(ran);
}

TEST_CASE("Pipeline execution stamps delivery metadata on each actual operator input",
          "[gpu_pipeline_executor][delivery_metadata]")
{
  namespace op = sirius::op;
  namespace pl = sirius::pipeline;
  class recording_operator final : public op::test_physical_operator {
   public:
    recording_operator() : test_physical_operator(op::SiriusPhysicalOperatorType::PROJECTION, {}, 0)
    {
    }
    std::vector<op::delivery_metadata> seen;
    std::unique_ptr<op::operator_data> execute(op::operator_data const& input,
                                               ::cuda::stream_ref) override
    {
      REQUIRE(input.delivery() != nullptr);
      seen.push_back(*input.delivery());
      auto output = std::make_unique<op::pipelineable_operator_data>();
      // The next invocation must not trust metadata inherited from a producer.
      output->set_delivery({999, 99});
      return output;
    }
  } first, second;
  first.operator_id  = 1;
  second.operator_id = 2;
  auto pipeline      = std::make_shared<pl::sirius_pipeline>(pl::pipeline_build_context{nullptr});
  pipeline->set_pipeline_id(17);
  pl::sirius_pipeline_build_state build;
  build.set_pipeline_source(*pipeline, first);
  build.set_pipeline_operators(*pipeline, {first, second});
  build.set_pipeline_sink(*pipeline, &second, 1);
  auto global = std::make_shared<pl::sirius_pipeline_task_global_state>(
    pipeline, sirius::test::make_test_telemetry_context());
  // Keep tasks alive until all invocations are checked, so the synthetic
  // port-less pipeline cannot finalize between them.
  std::vector<std::unique_ptr<pl::gpu_pipeline_task>> deliveries;
  auto run = [&](uint64_t attempt, std::optional<uint64_t> original, uint32_t retries) {
    auto input = std::make_unique<op::pipelineable_operator_data>();
    REQUIRE(input->delivery() == nullptr);
    input->set_delivery({888, 88});
    auto local              = std::make_unique<pl::gpu_pipeline_task_local_state>(std::move(input));
    local->original_task_id = original;
    local->retry_count      = retries;
    auto task               = std::make_unique<pl::gpu_pipeline_task>(
      attempt, std::vector<cucascade::shared_data_repository*>{}, std::move(local), global);
    task->telemetry_fsm().queued(
      {.queue = {.target = quent::task_queue::TaskQueueId{quent::nil_uuid()},
                 .data   = {.entries = 1}}});
    task->telemetry_fsm().reserving(
      {.requested_bytes      = 0,
       .input_basis          = 0,
       .peak_estimate        = 0,
       .bytes_to_materialize = 0,
       .manager_thread       = {
               .target = quent::task_manager_loop_thread::TaskManagerLoopThreadId{quent::nil_uuid()},
               .data   = {}}});
    task->telemetry_fsm().preparing(
      {.origin_tier     = {},
       .target_tier     = "GPU",
       .input_bytes     = 0,
       .executor_thread = {.target = quent::executor_thread::ExecutorThreadId{quent::nil_uuid()},
                           .data   = {}},
       .reservation     = {.target = quent::memory_space::MemorySpaceId{quent::nil_uuid()},
                           .data   = {.bytes = 0}}});
    auto output = task->compute_task(::cuda::stream_ref{cudaStream_t{}});
    REQUIRE(output != nullptr);
    deliveries.push_back(std::move(task));
  };
  run(0, std::nullopt, 0);
  run(91, 0, 1);
  run(7, std::nullopt, 0);
  for (auto const* recorded : {&first, &second}) {
    REQUIRE(recorded->seen.size() == 3);
    REQUIRE(recorded->seen[0].original_task_id == 0);
    REQUIRE(recorded->seen[0].retry_count == 0);
    REQUIRE(recorded->seen[1].original_task_id == 0);
    REQUIRE(recorded->seen[1].retry_count == 1);
    REQUIRE(recorded->seen[2].original_task_id == 7);
    REQUIRE(recorded->seen[2].retry_count == 0);
  }
}

TEST_CASE("unjoined execution retains task and stream but releases the host work lease",
          "[gpu_pipeline_executor][unsafe_completion]")
{
  using namespace std::chrono_literals;
  // Retry, cancelled retry, and reservation waiters in the same or another query.
  int mode = GENERATE(1, 2, 3, 4);
  CAPTURE(mode);
  cucascade::memory::reservation_manager_configurator builder;
  builder.set_number_of_gpus(1)
    .set_gpu_usage_limit(64 * 1024 * 1024)
    .set_reservation_fraction_per_gpu(0.75)
    .set_per_numa_region_capacity(64 * 1024 * 1024)
    .use_gpu_id_as_host_id()
    .set_reservation_fraction_per_numa_region(0.75);
  auto manager =
    std::make_unique<sirius::memory::sirius_memory_reservation_manager>(builder.build());
  auto* space = manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space);
  sirius::exec::query_lifecycle_registry lifecycle;
  auto query = sirius::make_query_id(0);
  lifecycle.open_query(query);
  auto completion = std::make_shared<sirius::pipeline::completion_handler>();
  auto done       = completion->get_awaitable();
  auto global     = std::make_shared<test_gpu_pipeline_task_global_state>();
  global->set_completion_handler(completion);
  std::vector<std::unique_ptr<void, void (*)(void*)>> retained;
  class observing_executor : public sirius::pipeline::gpu_pipeline_executor {
   public:
    using gpu_pipeline_executor::gpu_pipeline_executor;
    std::function<void(void*, void (*)(void*))> retain;

   protected:
    sirius::exec::invocable<void()> get_per_thread_init() override
    {
      auto init = gpu_pipeline_executor::get_per_thread_init();
      return [init = std::move(init), retain = retain]() mutable {
        init();
        thread_local sirius::gpu_completion_test_hooks hooks;
        hooks.retain = retain;
        hooks.fail   = [](auto point) { return point == sirius::gpu_completion_point::retry; };
      };
    }
  };
  class unsafe_task : public sirius_pipeline_task {
   public:
    unsafe_task(std::shared_ptr<test_gpu_pipeline_task_global_state> global,
                std::shared_ptr<int> token,
                int mode)
      : sirius_pipeline_task(
          1, std::make_unique<test_gpu_pipeline_task_local_state>(nullptr), std::move(global)),
        token(std::move(token)),
        mode(mode)
    {
    }
    std::shared_ptr<int> token;
    int mode;
    std::shared_future<void> release;
    sirius::pipeline::reservation_size_info get_estimated_reservation_size_info(
      cucascade::memory::memory_space const* space) const override
    {
      auto info = sirius_pipeline_task::get_estimated_reservation_size_info(space);
      if (mode >= 3) info.reservation_size = 40 * 1024 * 1024;
      return info;
    }
    void execute(::cuda::stream_ref stream) override
    {
      _global_state->cast<test_gpu_pipeline_task_global_state>().executed_count.fetch_add(1);
      // The fault is safe to reclaim after observation: real GPU work has completed.
      if (!sirius::join_gpu_work(stream, sirius::gpu_completion_point::execute))
        throw std::runtime_error("real stream synchronization failed");
      if (release.valid()) release.wait();
      if (mode == 2) get_completion_handler()->report_error("cancelled before retry");
      if (mode == 1 || mode == 2)
        throw sirius::pipeline::task_reschedule_exception(
          std::make_unique<sirius::op::pipelineable_operator_data>(
            std::vector<std::shared_ptr<cucascade::data_batch>>{}),
          0,
          "retry requested");
      throw sirius::unjoined_gpu_work{};
    }
  };
  sirius::op::test_physical_operator terminal(
    sirius::op::SiriusPhysicalOperatorType::RESULT_COLLECTOR, {}, 0);
  sirius::exec::channel<std::unique_ptr<sirius::pipeline::task_request>> requests;
  observing_executor executor(lifecycle,
                              {2, "unsafe-completion"},
                              space,
                              requests.make_publisher(),
                              nullptr,
                              sirius::test::make_test_telemetry_context());
  executor.retain = [&](void* owner, void (*destroy)(void*)) {
    retained.emplace_back(owner, destroy);
  };
  auto token              = std::make_shared<int>(42);
  std::weak_ptr<int> weak = token;
  executor.start();
  std::promise<void> release;
  auto task = std::make_unique<unsafe_task>(global, std::move(token), mode);
  if (mode >= 3) task->release = release.get_future().share();
  REQUIRE(executor.schedule(std::move(task)));
  bool waiting     = false;
  auto other_query = sirius::make_query_id(8);
  std::shared_ptr<sirius::pipeline::completion_handler> other_completion;
  if (mode >= 3) {
    auto waiting_global = global;
    if (mode == 4) {
      lifecycle.open_query(other_query);
      waiting_global = std::make_shared<test_gpu_pipeline_task_global_state>();
      auto pipe      = std::make_shared<sirius::pipeline::sirius_pipeline>(
        sirius::pipeline::pipeline_build_context{sirius::test::make_test_telemetry_context()});
      sirius::pipeline::sirius_pipeline_build_state build_state;
      build_state.set_pipeline_source(*pipe, terminal);
      build_state.set_pipeline_sink(*pipe, &terminal, 1);
      pipe->set_query_id(other_query);
      waiting_global->set_pipeline(pipe);
      other_completion = std::make_shared<sirius::pipeline::completion_handler>();
      waiting_global->set_completion_handler(other_completion);
    }
    REQUIRE(executor.schedule(std::make_unique<unsafe_task>(waiting_global, nullptr, mode)));
    auto deadline = std::chrono::steady_clock::now() + 5s;
    while (std::chrono::steady_clock::now() < deadline) {
      for (auto const& entry : lifecycle.diagnostics())
        waiting |= entry.memory_waiters != 0;
      if (waiting) break;
      std::this_thread::sleep_for(1ms);
    }
    release.set_value();
  }
  REQUIRE(done.wait_for(5s) == std::future_status::ready);
  if (mode == 2)
    CHECK_THROWS_WITH(done.get(), "cancelled before retry");
  else
    CHECK_THROWS_AS(done.get(), sirius::unjoined_gpu_work);
  auto drain_deadline = std::chrono::steady_clock::now() + 5s;
  while ((lifecycle.activity(query).work != 0 ||
          (mode == 4 && lifecycle.activity(other_query).work != 0)) &&
         std::chrono::steady_clock::now() < drain_deadline) {
    std::this_thread::sleep_for(1ms);
  }
  CHECK(lifecycle.activity(query).work == 0);
  if (mode == 4) CHECK(lifecycle.activity(other_query).work == 0);
  auto stopped     = std::async(std::launch::async, [&] { executor.stop(); });
  auto stop_status = stopped.wait_for(5s);
  if (stop_status != std::future_status::ready) space->shutdown();
  stopped.get();
  CHECK(stop_status == std::future_status::ready);
  if (mode >= 3) CHECK(waiting);
  if (mode == 4) CHECK(lifecycle.activity(other_query).work == 0);
  CHECK(lifecycle.activity(query).work == 0);
  CHECK(lifecycle.unsafe_completion());
  CHECK_FALSE(lifecycle.accepts_work(query));
  // Only the query whose work is unconfirmed stays registered; the waiter's query retires.
  CHECK_THROWS_AS(lifecycle.close(query), sirius::unjoined_gpu_work);
  if (mode == 4) {
    // The dropped waiter leaves the other query's outcome to its query thread, which reports the
    // typed runtime-unavailable error from its health check.
    CHECK_FALSE(other_completion->has_error());
    CHECK_NOTHROW(lifecycle.release_resources(other_query));
    CHECK_NOTHROW(lifecycle.close(other_query));
  }
  CHECK(global->executed_count.load() == 1);
  REQUIRE(retained.size() == 1);
  CHECK_FALSE(weak.expired());
  CHECK(space->get_total_reserved_memory() >= kReservationBytes);
  // Release the test quarantine while the executor's stream pool and MR still exist.
  retained.clear();
  CHECK(weak.expired());
  CHECK(space->get_total_reserved_memory() == 0);
}

TEST_CASE("reservation wait exits on query cancellation or executor stop",
          "[gpu_pipeline_executor][query_lifecycle_gate]")
{
  using namespace std::chrono_literals;
  bool cancel_query = GENERATE(false, true);
  auto manager      = initialize_memory_manager(1);
  auto* space       = manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space);
  auto reservation = space->make_reservation_or_null(space->get_max_memory());
  REQUIRE(reservation);
  sirius::exec::query_lifecycle_registry lifecycle;
  auto query = sirius::make_query_id(0);
  lifecycle.open_query(query);
  auto completion = std::make_shared<sirius::pipeline::completion_handler>();
  auto done       = completion->get_awaitable();
  auto global     = std::make_shared<test_gpu_pipeline_task_global_state>();
  global->set_completion_handler(completion);
  sirius::exec::channel<std::unique_ptr<sirius::pipeline::task_request>> requests;
  sirius::pipeline::gpu_pipeline_executor executor(lifecycle,
                                                   {1, "cancel-reservation"},
                                                   space,
                                                   requests.make_publisher(),
                                                   nullptr,
                                                   sirius::test::make_test_telemetry_context());
  executor.start();
  REQUIRE(executor.schedule(std::make_unique<sirius_pipeline_task>(
    1, std::make_unique<test_gpu_pipeline_task_local_state>(nullptr), global)));
  bool waiting  = false;
  auto deadline = std::chrono::steady_clock::now() + 5s;
  while (std::chrono::steady_clock::now() < deadline) {
    for (auto const& entry : lifecycle.diagnostics())
      waiting |= entry.memory_waiters != 0;
    if (waiting) break;
    std::this_thread::sleep_for(1ms);
  }
  CHECK(waiting);
  if (cancel_query) {
    lifecycle.quiesce(query);
    CHECK(done.wait_for(5s) == std::future_status::ready);
  }
  auto stopped = std::async(std::launch::async, [&] { executor.stop(); });
  auto status  = stopped.wait_for(5s);
  // Unblock a regressed implementation before allowing its threads to leave the fixture.
  if (status != std::future_status::ready) space->shutdown();
  stopped.get();
  CHECK(status == std::future_status::ready);
  CHECK(completion->has_error());
  CHECK(global->executed_count == 0);
  CHECK(lifecycle.activity(query).work == 0);
  CHECK_FALSE(lifecycle.runtime_failed());
  // The wait exits without releasing another owner's reservation or disabling this space.
  CHECK(space->get_total_reserved_memory() == reservation->size());
  reservation.reset();
  CHECK(space->make_reservation_or_null(kReservationBytes) != nullptr);
}

TEST_CASE("production preparation retains task and stream when error logging throws",
          "[gpu_pipeline_executor][unsafe_completion]")
{
  using namespace std::chrono_literals;
  struct observation {
    bool input_destroyed = false;
    bool task_destroyed  = false;
    cudaStream_t stream{};
  };
  class prepared_input : public sirius::op::operator_data {
   public:
    explicit prepared_input(std::shared_ptr<observation> state) : state(std::move(state)) {}
    ~prepared_input() override { state->input_destroyed = true; }
    void prepare_for_processing(cucascade::memory::memory_space const* space,
                                ::cuda::stream_ref stream) override
    {
      state->stream = stream.get();
      buffer = std::make_unique<rmm::device_buffer>(4096, stream, space->get_default_allocator());
      if (cudaMemsetAsync(buffer->data(), 42, buffer->size(), stream.get()) != cudaSuccess)
        throw std::runtime_error("input initialization failed");
    }
    std::shared_ptr<observation> state;
    std::unique_ptr<rmm::device_buffer> buffer;
  };
  class prepared_task : public sirius::pipeline::gpu_pipeline_task {
   public:
    prepared_task(std::shared_ptr<test_gpu_pipeline_task_global_state> global,
                  std::shared_ptr<observation> state)
      : gpu_pipeline_task(1,
                          {},
                          std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(
                            std::make_unique<prepared_input>(state), 0),
                          std::move(global)),
        state(std::move(state))
    {
    }
    ~prepared_task() override { state->task_destroyed = true; }
    sirius::pipeline::reservation_size_info get_estimated_reservation_size_info(
      cucascade::memory::memory_space const*) const override
    {
      sirius::pipeline::reservation_size_info info;
      info.reservation_size = kReservationBytes;
      return info;
    }
    std::vector<sirius::op::sirius_physical_operator*> get_output_consumers() override
    {
      return {};
    }
    std::shared_ptr<observation> state;
  };
  class observing_executor : public sirius::pipeline::gpu_pipeline_executor {
   public:
    using gpu_pipeline_executor::gpu_pipeline_executor;
    std::function<void(void*, void (*)(void*))> retain;

   protected:
    sirius::exec::invocable<void()> get_per_thread_init() override
    {
      auto init = gpu_pipeline_executor::get_per_thread_init();
      return [init = std::move(init), retain = retain]() mutable {
        init();
        thread_local sirius::gpu_completion_test_hooks hooks;
        hooks.retain = retain;
        hooks.fail   = [](auto point) { return point == sirius::gpu_completion_point::prepare; };
      };
    }
  };
  auto manager = initialize_memory_manager(1);
  auto* space  = manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space);
  sirius::exec::query_lifecycle_registry lifecycle;
  auto query = sirius::make_query_id(7);
  lifecycle.open_query(query);
  auto completion = std::make_shared<sirius::pipeline::completion_handler>();
  auto done       = completion->get_awaitable();
  sirius::op::test_physical_operator terminal(
    sirius::op::SiriusPhysicalOperatorType::RESULT_COLLECTOR, {}, 0);
  auto pipe = std::make_shared<sirius::pipeline::sirius_pipeline>(
    sirius::pipeline::pipeline_build_context{sirius::test::make_test_telemetry_context()});
  sirius::pipeline::sirius_pipeline_build_state build_state;
  build_state.set_pipeline_source(*pipe, terminal);
  build_state.set_pipeline_sink(*pipe, &terminal, 1);
  pipe->set_query_id(query);
  pipe->set_completion_handler(completion);
  auto global = std::make_shared<test_gpu_pipeline_task_global_state>();
  global->set_pipeline(pipe);
  global->set_completion_handler(completion);
  class preparation_error_sink : public throwing_error_sink {
   public:
    void log(sirius::log::level level,
             const std::source_location& location,
             std::string_view message) override
    {
      if (message.find("Unknown error in prepare_for_processing") != std::string_view::npos)
        throwing_error_sink::log(level, location, message);
    }
  };
  auto previous_sink = sirius::log::get_sink();
  auto sink          = std::make_shared<preparation_error_sink>();
  sirius::log::set_sink(sink);
  absl::Cleanup restore_sink = [&] { sirius::log::set_sink(previous_sink); };
  std::vector<std::unique_ptr<void, void (*)(void*)>> retained;
  sirius::exec::channel<std::unique_ptr<sirius::pipeline::task_request>> requests;
  observing_executor executor(lifecycle,
                              {1, "preparation-logging"},
                              space,
                              requests.make_publisher(),
                              nullptr,
                              sirius::test::make_test_telemetry_context());
  executor.retain = [&](void* owner, void (*destroy)(void*)) {
    retained.emplace_back(owner, destroy);
  };
  auto state = std::make_shared<observation>();
  executor.start();
  REQUIRE(executor.schedule(std::make_unique<prepared_task>(global, state)));
  REQUIRE(done.wait_for(5s) == std::future_status::ready);
  CHECK_THROWS_AS(done.get(), sirius::unjoined_gpu_work);
  executor.stop();
  CHECK(lifecycle.activity(query).work == 0);
  CHECK(lifecycle.unsafe_completion());
  CHECK_FALSE(lifecycle.accepts_work(query));
  CHECK_THROWS_AS(lifecycle.open_query(sirius::make_query_id(8)),
                  sirius::exec::query_lifecycle_registry::runtime_unavailable_error);
  REQUIRE(retained.size() == 2);
  CHECK_FALSE(state->input_destroyed);
  CHECK_FALSE(state->task_destroyed);
  REQUIRE(state->stream != nullptr);
  CHECK(cudaStreamQuery(state->stream) == cudaSuccess);
#if SIRIUS_ACTIVE_LOG_LEVEL <= SIRIUS_LOG_LEVEL_ERROR
  CHECK(sink->attempts == 1);
#endif
  retained.clear();
  CHECK(state->input_destroyed);
  CHECK(state->task_destroyed);
  space->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>()
    ->reset_stream_reservation(::cuda::stream_ref{state->stream});
}

TEST_CASE("a task that fails after its query already failed is not logged as an error",
          "[gpu_pipeline_executor][query_lifecycle_gate]")
{
  using namespace std::chrono_literals;
  bool const query_already_failed = GENERATE(false, true);
  CAPTURE(query_already_failed);
  // Counts the two dispatch messages by the level they arrive at, not every line in the process.
  class dispatch_error_sink : public sirius::log::sink {
   public:
    void set_level(sirius::log::level) override {}
    bool should_log(sirius::log::level) const override { return true; }
    void log(sirius::log::level level,
             const std::source_location&,
             std::string_view message) override
    {
      bool const error = level == sirius::log::level::error;
      bool const debug = level == sirius::log::level::debug;
      if (message.find("GPU task execution, retry or completion failed") !=
          std::string_view::npos) {
        ++(error ? first_failure_errors : first_failure_other);
      }
      if (message.find("GPU task failed after its query had already failed") !=
          std::string_view::npos) {
        ++(error ? follow_on_errors : debug ? follow_on_debug : follow_on_other);
      }
    }
    bool flush() override { return true; }
    std::atomic<int> first_failure_errors{0}, first_failure_other{0};
    std::atomic<int> follow_on_errors{0}, follow_on_debug{0}, follow_on_other{0};
  };
  class failing_task : public sirius_pipeline_task {
   public:
    failing_task(std::shared_ptr<test_gpu_pipeline_task_global_state> global, bool already_failed)
      : sirius_pipeline_task(
          1, std::make_unique<test_gpu_pipeline_task_local_state>(nullptr), std::move(global)),
        already_failed(already_failed)
    {
    }
    bool already_failed;
    void execute(::cuda::stream_ref) override
    {
      // The query fails elsewhere first, as it does for a task stopped while it waits.
      if (already_failed) get_completion_handler()->report_error("query failed in another task");
      throw std::runtime_error("task stopped");
    }
  };
  auto previous_sink = sirius::log::get_sink();
  auto sink          = std::make_shared<dispatch_error_sink>();
  sirius::log::set_sink(sink);
  absl::Cleanup restore_sink = [&] { sirius::log::set_sink(previous_sink); };
  auto manager               = initialize_memory_manager(1);
  auto* space                = manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space);
  sirius::exec::query_lifecycle_registry lifecycle;
  auto query = sirius::make_query_id(0);
  lifecycle.open_query(query);
  auto completion = std::make_shared<sirius::pipeline::completion_handler>();
  auto done       = completion->get_awaitable();
  auto global     = std::make_shared<test_gpu_pipeline_task_global_state>();
  global->set_completion_handler(completion);
  sirius::exec::channel<std::unique_ptr<sirius::pipeline::task_request>> requests;
  sirius::pipeline::gpu_pipeline_executor executor(lifecycle,
                                                   {1, "follow-on-failure"},
                                                   space,
                                                   requests.make_publisher(),
                                                   nullptr,
                                                   sirius::test::make_test_telemetry_context());
  executor.start();
  REQUIRE(executor.schedule(std::make_unique<failing_task>(global, query_already_failed)));
  REQUIRE(done.wait_for(5s) == std::future_status::ready);
  // The failure is still reported to the query whichever level it is logged at.
  CHECK_THROWS_WITH(done.get(),
                    query_already_failed ? "query failed in another task" : "task stopped");
  auto deadline = std::chrono::steady_clock::now() + 5s;
  while (lifecycle.activity(query).work != 0 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  executor.stop();
  CHECK(lifecycle.activity(query).work == 0);
  CHECK_FALSE(lifecycle.runtime_failed());
#if SIRIUS_ACTIVE_LOG_LEVEL <= SIRIUS_LOG_LEVEL_ERROR
  // Neither wording may reach ERROR for a follow-on failure; a first failure logs one ERROR.
  CHECK(sink->first_failure_errors.load() == (query_already_failed ? 0 : 1));
  CHECK(sink->follow_on_errors.load() == 0);
#endif
  CHECK(sink->first_failure_other.load() == 0);
  CHECK(sink->follow_on_other.load() == 0);
#if SIRIUS_ACTIVE_LOG_LEVEL <= SIRIUS_LOG_LEVEL_DEBUG
  CHECK(sink->follow_on_debug.load() == (query_already_failed ? 1 : 0));
#endif
}
