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
#include "data/data_batch_utils.hpp"
#include "exec/config.hpp"
#include "op/scan/table_scan/scan_contract.hpp"
#include "pipeline/completion_handler.hpp"
#include "pipeline/gpu_pipeline_executor.hpp"
#include "pipeline/gpu_pipeline_task.hpp"
#include "pipeline/oom_reschedule_exception.hpp"
#include "pipeline/query_retirement_test_utils.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "pipeline/sirius_pipeline_task_states.hpp"
#include "pipeline/task_scheduler.hpp"
#include "scan/test_utils.hpp"  // IWYU pragma: keep
#include "utils/telemetry_utils.hpp"
#include "utils/test_physical_operator.hpp"
#include "utils/utils.hpp"

#include <cudf/types.hpp>

#include <rmm/cuda_stream.hpp>

#include <absl/cleanup/cleanup.h>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

// Memory layout constants shared across all tests.
//   GPU capacity  = 1100 MB (software limit)
//   Reservation   =  50 MB per task (intentionally small)
constexpr std::size_t kGpuCapacity     = 1100ULL * 1024 * 1024;  // 1100 MB
constexpr std::size_t kReservationSize = 50ULL * 1024 * 1024;    // 50 MB

//------------------------------------------------------------------------------
// Test global state — shared across all tasks
//------------------------------------------------------------------------------
class oom_test_global_state : public sirius::pipeline::sirius_pipeline_task_global_state {
 public:
  oom_test_global_state()
    : sirius_pipeline_task_global_state(nullptr, sirius::test::make_test_telemetry_context())
  {
  }

  void add_error(std::string message)
  {
    error_count.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(error_mutex);
    errors.push_back(std::move(message));
  }

  std::atomic<int> completed_count{0};
  std::atomic<int> oom_count{0};
  std::atomic<int> error_count{0};
  std::mutex error_mutex;
  std::vector<std::string> errors;
};

//------------------------------------------------------------------------------
// Test fixture: memory manager + executor + channel, reused by all test cases.
//------------------------------------------------------------------------------
struct oom_test_fixture {
  std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> manager;
  cucascade::memory::memory_space* mem_space = nullptr;
  sirius::exec::query_lifecycle_registry lifecycle;
  std::unique_ptr<sirius::pipeline::task_scheduler> executor;
  std::unique_ptr<sirius::creator::task_creator> creator;

  ~oom_test_fixture()
  {
    // GPU workers borrow the creator, so stop them before member destruction.
    if (executor) executor->stop();
  }
  // The query's completion signal now travels on the task's global state rather than on
  // the executor, so it is shared with whatever global state the test builds.
  std::shared_ptr<sirius::pipeline::completion_handler> completion =
    std::make_shared<sirius::pipeline::completion_handler>();

  // Returns false if setup failed (no GPU available) — caller should WARN and return.
  bool setup(int num_threads, const std::string& thread_name_prefix)
  {
    try {
      cucascade::memory::reservation_manager_configurator builder;
      builder.set_number_of_gpus(1)
        .set_gpu_usage_limit(kGpuCapacity)
        .set_reservation_fraction_per_gpu(0.95)
        .set_per_numa_region_capacity(1ULL * 1024 * 1024 * 1024)
        .use_gpu_id_as_host_id()
        .track_reservation_per_stream(false)
        .set_reservation_fraction_per_numa_region(0.75);
      auto space_configs = builder.build();
      manager            = std::make_unique<sirius::memory::sirius_memory_reservation_manager>(
        std::move(space_configs));
    } catch (const std::exception&) {
      return false;
    }

    mem_space = manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
    if (!mem_space) { return false; }

    sirius::exec::thread_pool_config config;
    config.num_threads        = num_threads;
    config.thread_name_prefix = thread_name_prefix;

    lifecycle.open_query(sirius::make_query_id(0));
    executor = std::make_unique<sirius::pipeline::task_scheduler>(
      lifecycle, config, *manager, sirius::test::make_test_telemetry_context());
    creator = std::make_unique<sirius::creator::task_creator>(
      lifecycle, sirius::creator::task_creator_config{}, *manager);
    creator->set_task_scheduler(*executor);
    executor->set_task_creator(*creator);
    return true;
  }
};

//------------------------------------------------------------------------------
// Base class for test tasks — handles the common constructor, trivial overrides,
// and the reservation-setup boilerplate shared by all task types.
//------------------------------------------------------------------------------
class oom_test_task_base : public sirius::pipeline::gpu_pipeline_task {
 public:
  oom_test_task_base(uint64_t task_id,
                     std::unique_ptr<sirius::pipeline::gpu_pipeline_task_local_state> local_state,
                     std::shared_ptr<oom_test_global_state> global_state)
    : gpu_pipeline_task(task_id,
                        std::vector<cucascade::shared_data_repository*>{},
                        std::move(local_state),
                        std::move(global_state))
  {
  }

  std::unique_ptr<sirius::op::operator_data> compute_task(::cuda::stream_ref) override
  {
    return nullptr;
  }

  void publish_output(sirius::op::operator_data&, ::cuda::stream_ref) override {}

  sirius::pipeline::reservation_size_info get_estimated_reservation_size_info(
    const cucascade::memory::memory_space* /*target_space*/) const override
  {
    sirius::pipeline::reservation_size_info info;
    info.reservation_size = kReservationSize;
    return info;
  }

  std::vector<sirius::op::sirius_physical_operator*> get_output_consumers() override { return {}; }

 protected:
  // RAII guard that resets the stream reservation on destruction.
  struct allocator_guard {
    cucascade::memory::reservation_aware_resource_adaptor* allocator;
    ::cuda::stream_ref stream{cudaStream_t{}};

    allocator_guard(cucascade::memory::reservation_aware_resource_adaptor* a, ::cuda::stream_ref s)
      : allocator(a), stream(s)
    {
    }
    ~allocator_guard() { allocator->reset_stream_reservation(stream); }

    allocator_guard(const allocator_guard&)            = delete;
    allocator_guard& operator=(const allocator_guard&) = delete;
    allocator_guard(allocator_guard&&)                 = delete;
    allocator_guard& operator=(allocator_guard&&)      = delete;
  };

  // Performs the common reservation → allocator → attach → cleanup setup.
  // Returns the allocator guard on success, or nullptr on failure (after
  // recording an error on global_state).
  std::unique_ptr<allocator_guard> setup_allocator(::cuda::stream_ref stream,
                                                   const std::string& task_label)
  {
    auto& global = _global_state->cast<oom_test_global_state>();
    auto& local  = _local_state->cast<sirius::pipeline::gpu_pipeline_task_local_state>();

    auto reservation = local.release_reservation();
    if (!reservation) {
      global.add_error("Missing GPU memory reservation for " + task_label + ".");
      return nullptr;
    }

    auto* allocator =
      reservation->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
    if (!allocator) {
      global.add_error("Missing reservation-aware allocator for " + task_label + ".");
      return nullptr;
    }

    if (!allocator->attach_reservation_to_tracker(
          stream,
          std::move(reservation),
          std::make_unique<cucascade::memory::ignore_reservation_limit_policy>(),
          nullptr)) {
      global.add_error("Failed to attach reservation to stream tracker for " + task_label + ".");
      return nullptr;
    }

    return std::make_unique<allocator_guard>(allocator, stream);
  }
};

//------------------------------------------------------------------------------
// Task that allocates kAllocationBytes of GPU memory, holds it, then frees.
// If OOM occurs, throws oom_reschedule_exception for the executor to handle.
//------------------------------------------------------------------------------
constexpr std::size_t kAllocationBytes = 400ULL * 1024 * 1024;  // 400 MB
constexpr auto kHoldDuration           = std::chrono::milliseconds(30);

class oom_test_task : public oom_test_task_base {
 public:
  using oom_test_task_base::oom_test_task_base;

  void execute(::cuda::stream_ref stream) override
  {
    auto& global = _global_state->cast<oom_test_global_state>();
    auto& local  = _local_state->cast<sirius::pipeline::gpu_pipeline_task_local_state>();

    auto guard = setup_allocator(stream, "OOM test task");
    if (!guard) {
      global.completed_count.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    auto* allocator = guard->allocator;

    void* allocation = nullptr;
    try {
      allocation = allocator->allocate(stream, kAllocationBytes, alignof(std::max_align_t));
    } catch (const rmm::out_of_memory&) {
      global.oom_count.fetch_add(1, std::memory_order_relaxed);
      throw sirius::pipeline::oom_reschedule_exception(
        std::move(local._input_data), 0, "OOM in test task allocation");
    }

    // Hold the memory for a while to create pressure on concurrent tasks.
    std::this_thread::sleep_for(kHoldDuration);

    allocator->deallocate(stream, allocation, kAllocationBytes, alignof(std::max_align_t));
    global.completed_count.fetch_add(1, std::memory_order_relaxed);
  }

  std::unique_ptr<gpu_pipeline_task> create_rescheduled_task(
    uint64_t task_id,
    std::unique_ptr<sirius::pipeline::sirius_pipeline_task_local_state> local_state) override
  {
    auto typed_local = std::unique_ptr<sirius::pipeline::gpu_pipeline_task_local_state>(
      static_cast<sirius::pipeline::gpu_pipeline_task_local_state*>(local_state.release()));
    return std::make_unique<oom_test_task>(
      task_id,
      std::move(typed_local),
      std::dynamic_pointer_cast<oom_test_global_state>(_global_state));
  }
};

//------------------------------------------------------------------------------
// Small task — allocates a tiny amount of GPU memory and completes immediately.
//------------------------------------------------------------------------------
constexpr std::size_t kSmallAllocationBytes = 1ULL * 1024 * 1024;  // 1 MB

class small_task : public oom_test_task_base {
 public:
  using oom_test_task_base::oom_test_task_base;

  void execute(::cuda::stream_ref stream) override
  {
    auto& global = _global_state->cast<oom_test_global_state>();

    auto guard = setup_allocator(stream, "small test task");
    if (!guard) { return; }
    auto* allocator = guard->allocator;

    void* allocation =
      allocator->allocate(stream, kSmallAllocationBytes, alignof(std::max_align_t));
    allocator->deallocate(stream, allocation, kSmallAllocationBytes, alignof(std::max_align_t));
    global.completed_count.fetch_add(1, std::memory_order_relaxed);
  }

  std::unique_ptr<gpu_pipeline_task> create_rescheduled_task(
    uint64_t task_id,
    std::unique_ptr<sirius::pipeline::sirius_pipeline_task_local_state> local_state) override
  {
    auto typed_local = std::unique_ptr<sirius::pipeline::gpu_pipeline_task_local_state>(
      static_cast<sirius::pipeline::gpu_pipeline_task_local_state*>(local_state.release()));
    return std::make_unique<small_task>(
      task_id,
      std::move(typed_local),
      std::dynamic_pointer_cast<oom_test_global_state>(_global_state));
  }
};

//------------------------------------------------------------------------------
// XL task — always allocates more than the total GPU capacity so it can never
// succeed, guaranteeing it will be rescheduled until the retry limit is hit.
//------------------------------------------------------------------------------
constexpr std::size_t kXlAllocationBytes = 2ULL * 1024 * 1024 * 1024;  // 2 GB (> kGpuCapacity)

class xl_task : public oom_test_task_base {
 public:
  using oom_test_task_base::oom_test_task_base;

  void execute(::cuda::stream_ref stream) override
  {
    auto& global = _global_state->cast<oom_test_global_state>();
    auto& local  = _local_state->cast<sirius::pipeline::gpu_pipeline_task_local_state>();

    auto guard = setup_allocator(stream, "XL test task");
    if (!guard) { return; }

    try {
      guard->allocator->allocate(stream, kXlAllocationBytes, alignof(std::max_align_t));
    } catch (const rmm::out_of_memory&) {
      global.oom_count.fetch_add(1, std::memory_order_relaxed);
      throw sirius::pipeline::oom_reschedule_exception(
        std::move(local._input_data), 0, "OOM in XL test task allocation");
    }

    // Should never reach here — allocation always exceeds capacity.
    global.add_error("XL task allocation unexpectedly succeeded.");
  }

  std::unique_ptr<gpu_pipeline_task> create_rescheduled_task(
    uint64_t task_id,
    std::unique_ptr<sirius::pipeline::sirius_pipeline_task_local_state> local_state) override
  {
    auto typed_local = std::unique_ptr<sirius::pipeline::gpu_pipeline_task_local_state>(
      static_cast<sirius::pipeline::gpu_pipeline_task_local_state*>(local_state.release()));
    return std::make_unique<xl_task>(
      task_id,
      std::move(typed_local),
      std::dynamic_pointer_cast<oom_test_global_state>(_global_state));
  }
};

}  // namespace

// ---------------------------------------------------------------------------
// Memory layout for the reschedule test:
//   Allocation    = 400 MB per task (much larger than the 50 MB reservation)
//
// With 3 threads, all 3 tasks start concurrently.
// Accounting after 3 reservations: 150 MB
// First  allocation (+350 MB overflow): total =  500 MB ≤ 1100 → OK
// Second allocation (+350 MB overflow): total =  850 MB ≤ 1100 → OK
// Third  allocation (+350 MB overflow): total = 1200 MB > 1100 → OOM!
//
// The OOM'd task gets rescheduled. After the first two complete, enough
// accounting headroom is freed for the rescheduled task to succeed.
// (Note: cucascade's cross-boundary deallocation accounting leaves some
//  residual in _total_allocated_bytes, hence the extra capacity margin.)
// ---------------------------------------------------------------------------
TEST_CASE("GPU pipeline executor reschedules tasks on OOM", "[gpu_pipeline_executor][oom]")
{
  oom_test_fixture f;
  if (!f.setup(3, "oom-test")) {
    WARN("Skipping OOM reschedule test — no GPU available.");
    return;
  }

  auto global_state = std::make_shared<oom_test_global_state>();
  global_state->set_completion_handler(f.completion);

  const int num_tasks = 3;
  std::atomic<int> dispatched{0};

  f.executor->start();

  // Route initial work and retries through the shared scheduler, as production does.
  std::thread request_handler([&]() {
    while (dispatched.load(std::memory_order_relaxed) < num_tasks) {
      auto local_state = std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(
        std::make_unique<sirius::op::pipelineable_operator_data>(
          std::vector<std::shared_ptr<cucascade::data_batch>>{}));
      auto task = std::make_unique<oom_test_task>(
        static_cast<uint64_t>(dispatched.load(std::memory_order_relaxed)),
        std::move(local_state),
        global_state);
      f.executor->schedule(std::move(task));
      dispatched.fetch_add(1, std::memory_order_relaxed);
    }
  });

  //--------------------------------------------------------------------------
  // Wait for all tasks to complete (including rescheduled ones)
  //--------------------------------------------------------------------------
  auto start_time = std::chrono::steady_clock::now();
  auto timeout    = std::chrono::seconds(30);
  while (global_state->completed_count.load(std::memory_order_relaxed) < num_tasks) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    if (std::chrono::steady_clock::now() - start_time > timeout) {
      f.executor->stop();
      request_handler.join();
      FAIL("Timed out waiting for OOM rescheduled tasks to complete. "
           << "Completed: " << global_state->completed_count.load()
           << ", OOM count: " << global_state->oom_count.load());
    }
  }

  f.executor->stop();
  request_handler.join();

  //--------------------------------------------------------------------------
  // Validate results
  //--------------------------------------------------------------------------
  if (global_state->error_count.load(std::memory_order_relaxed) > 0) {
    std::lock_guard<std::mutex> lock(global_state->error_mutex);
    for (const auto& error : global_state->errors) {
      INFO(error);
    }
  }

  REQUIRE(global_state->error_count.load(std::memory_order_relaxed) == 0);
  REQUIRE(global_state->completed_count.load(std::memory_order_relaxed) == num_tasks);
  // At least one task should have OOM'd and been rescheduled
  REQUIRE(global_state->oom_count.load(std::memory_order_relaxed) >= 1);

  INFO("OOM reschedule test passed: " << global_state->oom_count.load() << " task(s) rescheduled, "
                                      << num_tasks << " completed successfully");
}

// ---------------------------------------------------------------------------
// Test: tasks that can never succeed exhaust their retry budget (MAX_OOM_RETRIES=10)
// and cause the query to fail, while small tasks that fit in memory still complete.
//
// Memory layout:
//   GPU capacity  = 1100 MB
//   small_task    =    1 MB allocation  → always succeeds
//   xl_task       = 2048 MB allocation  → always OOMs (exceeds capacity)
//
// We dispatch 5 small tasks + 3 XL tasks = 8 total.
// The XL tasks will be rescheduled up to 10 times each before the executor
// reports a max-retry error on the completion handler.
// The 5 small tasks should all complete regardless.
// After the error, per-query retirement should empty the task queue.
// ---------------------------------------------------------------------------
TEST_CASE("GPU pipeline executor fails after max OOM retries",
          "[gpu_pipeline_executor][oom][max_retries]")
{
  oom_test_fixture f;
  if (!f.setup(3, "oom-retry")) {
    WARN("Skipping max-retry OOM test — no GPU available.");
    return;
  }

  auto global_state = std::make_shared<oom_test_global_state>();
  global_state->set_completion_handler(f.completion);

  const int num_small = 5;
  const int num_xl    = 3;
  const int num_tasks = num_small + num_xl;
  std::atomic<int> dispatched{0};

  f.executor->start();

  // Post-v1.0 push-model (commit 90dc104): schedule tasks directly instead of
  // waiting on request_channel.get(). First num_small tasks become small_tasks,
  // the rest xl_tasks.
  std::thread request_handler([&]() {
    while (dispatched.load(std::memory_order_relaxed) < num_tasks) {
      auto id          = static_cast<uint64_t>(dispatched.load(std::memory_order_relaxed));
      auto local_state = std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(
        std::make_unique<sirius::op::pipelineable_operator_data>(
          std::vector<std::shared_ptr<cucascade::data_batch>>{}));

      std::unique_ptr<sirius::parallel::itask> task;
      if (id < static_cast<uint64_t>(num_small)) {
        task = std::make_unique<small_task>(id, std::move(local_state), global_state);
      } else {
        task = std::make_unique<xl_task>(id, std::move(local_state), global_state);
      }
      f.executor->schedule(std::move(task));
      dispatched.fetch_add(1, std::memory_order_relaxed);
    }
  });

  //--------------------------------------------------------------------------
  // Wait for the completion handler to report an error (max retries exceeded)
  //--------------------------------------------------------------------------
  auto start_time = std::chrono::steady_clock::now();
  auto timeout    = std::chrono::seconds(60);
  while (!f.completion->has_error()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    if (std::chrono::steady_clock::now() - start_time > timeout) {
      f.executor->stop();
      request_handler.join();
      FAIL("Timed out waiting for max-retry OOM error. "
           << "Completed: " << global_state->completed_count.load()
           << ", OOM count: " << global_state->oom_count.load());
    }
  }

  //--------------------------------------------------------------------------
  // Drain remaining tasks and shut down
  //--------------------------------------------------------------------------
  sirius::test::retire_scheduler_query(
    f.lifecycle, *f.executor, sirius::make_query_id(0), false, f.creator.get());
  request_handler.join();
  f.executor->stop();

  //--------------------------------------------------------------------------
  // Validate results
  //--------------------------------------------------------------------------
  if (global_state->error_count.load(std::memory_order_relaxed) > 0) {
    std::lock_guard<std::mutex> lock(global_state->error_mutex);
    for (const auto& error : global_state->errors) {
      INFO(error);
    }
  }

  // All small tasks should have completed successfully.
  REQUIRE(global_state->error_count.load(std::memory_order_relaxed) == 0);
  REQUIRE(global_state->completed_count.load(std::memory_order_relaxed) == num_small);

  // The completion handler should be in an error state from exceeding max retries.
  REQUIRE(f.completion->has_error());

  // XL tasks should have OOM'd many times (at least 10 for the one that hit the limit).
  REQUIRE(global_state->oom_count.load(std::memory_order_relaxed) >= 10);

  // After retirement, the task queue should be empty.
  REQUIRE(f.executor->get_pipeline_task_queue()->empty());

  INFO("Max-retry OOM test passed: " << global_state->oom_count.load() << " OOM events, "
                                     << global_state->completed_count.load()
                                     << " small tasks completed, error correctly reported");
}

TEST_CASE("GPU retry-handler failures preserve their type and runtime classification",
          "[gpu_pipeline_executor][device_health]")
{
  using namespace std::chrono_literals;
  bool const fatal = GENERATE(false, true);
  oom_test_fixture f;
  if (!f.setup(1, "retry-error")) { SKIP("No GPU available"); }

  class retry_failure_task final : public oom_test_task_base {
   public:
    using oom_test_task_base::oom_test_task_base;
    std::exception_ptr failure;
    void execute(::cuda::stream_ref) override
    {
      throw sirius::pipeline::task_reschedule_exception(nullptr, 0, "retry requested");
    }
    std::unique_ptr<gpu_pipeline_task> create_rescheduled_task(
      uint64_t, std::unique_ptr<sirius::pipeline::sirius_pipeline_task_local_state>) override
    {
      std::rethrow_exception(failure);
    }
  };
  auto global = std::make_shared<oom_test_global_state>();
  global->set_completion_handler(f.completion);
  auto task = std::make_unique<retry_failure_task>(
    0, std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(nullptr), global);
  task->failure =
    fatal
      ? std::make_exception_ptr(cudf::cuda_error("retry factory failed", cudaErrorIllegalAddress))
      : std::make_exception_ptr(std::runtime_error("retry factory input: cudaErrorUnknown"));
  auto result = f.completion->get_awaitable();
  f.executor->start();
  f.executor->schedule(std::move(task));
  REQUIRE(result.wait_for(10s) == std::future_status::ready);
  if (fatal) {
    CHECK_THROWS_AS(result.get(), cudf::cuda_error);
  } else {
    CHECK_THROWS_WITH(result.get(), "retry factory input: cudaErrorUnknown");
  }
  CHECK(f.lifecycle.runtime_failed() == fatal);
  sirius::test::retire_scheduler_query(f.lifecycle, *f.executor, sirius::make_query_id(0));
  f.executor->stop();
}

TEST_CASE("GPU executor reports CCCL and Thrust task failures before completion",
          "[gpu_pipeline_executor][device_health]")
{
  using namespace std::chrono_literals;
  bool const cccl = GENERATE(false, true);
  auto status     = GENERATE(cudaErrorIllegalAddress, cudaErrorInvalidValue);
  oom_test_fixture f;
  if (!f.setup(1, "typed-cuda-error")) { SKIP("No GPU available"); }

  class cuda_failure_task final : public oom_test_task_base {
   public:
    using oom_test_task_base::oom_test_task_base;
    std::exception_ptr failure;
    void execute(::cuda::stream_ref) override { std::rethrow_exception(failure); }
  };
  auto global = std::make_shared<oom_test_global_state>();
  global->set_completion_handler(f.completion);
  auto task = std::make_unique<cuda_failure_task>(
    0, std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(nullptr), global);
  auto failure =
    cccl ? std::make_exception_ptr(::cuda::cuda_error(status, "prepare stream synchronization"))
         : std::make_exception_ptr(thrust::system_error(status, thrust::cuda_category(), "task"));
  task->failure = failure;
  auto result   = f.completion->get_awaitable();
  f.executor->start();
  f.executor->schedule(std::move(task));
  REQUIRE(result.wait_for(10s) == std::future_status::ready);
  try {
    result.get();
    FAIL("task failure must reach completion");
  } catch (std::exception const&) {
    CHECK(std::current_exception() == failure);
  }
  CHECK(f.lifecycle.runtime_failed() == (status == cudaErrorIllegalAddress));
  // This fixture has no completion observer: the worker must record its owner
  // before publishing shared health failure or signaling completion.
  auto diagnostics = f.lifecycle.diagnostics();
  REQUIRE(diagnostics.size() == 1);
  CHECK_FALSE(diagnostics.front().error.empty());
  sirius::test::retire_scheduler_query(f.lifecycle, *f.executor, sirius::make_query_id(0));
  f.executor->stop();
}

// ---------------------------------------------------------------------------
// operator_data::shrink_for_retry() in the reschedule path.
//
// These tasks allocate nothing: each attempt records the retry reservation floor it was
// scheduled with and then follows a script (OOM, CUDA launch failure, or complete), so the
// floor sequence is deterministic.
// ---------------------------------------------------------------------------
namespace {

constexpr std::size_t kMiB = 1024ULL * 1024;

enum class attempt_action { oom, host_staging, launch_failure, complete };

struct retry_probe {
  std::vector<attempt_action> script;                      ///< One action per attempt
  attempt_action after_script = attempt_action::complete;  ///< Action once the script ends
  std::size_t shrinks_allowed = 0;                         ///< Shrinks before the input's floor
  /// When set, an OOM attempt first read-locks its input here, as the real task flow does.
  const cucascade::memory::memory_space* prepare_space = nullptr;

  std::atomic<int> shrink_calls{0};
  std::atomic<std::size_t> shrinks_done{0};
  std::atomic<std::size_t> window{0};
  std::atomic<int> oom_count{0};
  std::atomic<bool> done{false};
  std::atomic<int> read_locked_ooms{0};       ///< OOMs thrown with every input batch read-locked
  std::atomic<int> shrinks_with_locks{0};     ///< Shrink calls that could lock every input batch
  std::atomic<int> shrinks_without_locks{0};  ///< Shrink calls that found a batch still locked

  std::mutex mutex;
  std::vector<std::size_t> floors;  ///< Retry reservation floor seen by each attempt

  std::vector<std::size_t> observed_floors()
  {
    std::lock_guard<std::mutex> lock(mutex);
    return floors;
  }
};

// Input whose shrink_for_retry() halves a "window" for its first `shrinks_allowed` calls.
class shrinking_operator_data : public sirius::op::pipelineable_operator_data {
 public:
  explicit shrinking_operator_data(std::shared_ptr<retry_probe> probe)
    : pipelineable_operator_data(std::vector<std::shared_ptr<cucascade::data_batch>>{}),
      _probe(std::move(probe))
  {
  }

  bool shrink_for_retry() override
  {
    _probe->shrink_calls.fetch_add(1, std::memory_order_relaxed);
    if (_probe->shrinks_done.load(std::memory_order_relaxed) >= _probe->shrinks_allowed) {
      return false;
    }
    _probe->shrinks_done.fetch_add(1, std::memory_order_relaxed);
    _probe->window.store(_probe->window.load(std::memory_order_relaxed) / 2,
                         std::memory_order_relaxed);
    return true;
  }

 private:
  std::shared_ptr<retry_probe> _probe;
};

// Input whose shrink_for_retry() needs exclusive access to its batches, as a spill or drop would.
class lock_probing_operator_data : public sirius::op::pipelineable_operator_data {
 public:
  lock_probing_operator_data(std::vector<std::shared_ptr<cucascade::data_batch>> batches,
                             std::shared_ptr<retry_probe> probe)
    : pipelineable_operator_data(std::move(batches)), _probe(std::move(probe))
  {
  }

  bool shrink_for_retry() override
  {
    _probe->shrink_calls.fetch_add(1, std::memory_order_relaxed);
    bool locked_all = true;
    for (auto const& batch : get_data_batches()) {
      // Non-blocking, and released at once: a batch that is still locked must not hang the test.
      // Asked on another thread, since this one would hold the read lock in the failing case.
      locked_all = sirius::test::another_thread_can_lock_exclusively(batch) && locked_all;
    }
    (locked_all ? _probe->shrinks_with_locks : _probe->shrinks_without_locks)
      .fetch_add(1, std::memory_order_relaxed);
    return false;
  }

 private:
  std::shared_ptr<retry_probe> _probe;
};

class scripted_retry_task : public oom_test_task_base {
 public:
  scripted_retry_task(uint64_t task_id,
                      std::unique_ptr<sirius::pipeline::gpu_pipeline_task_local_state> local_state,
                      std::shared_ptr<oom_test_global_state> global_state,
                      std::shared_ptr<retry_probe> probe)
    : oom_test_task_base(task_id, std::move(local_state), std::move(global_state)),
      _probe(std::move(probe))
  {
  }

  void execute(::cuda::stream_ref stream) override
  {
    auto& local       = _local_state->cast<sirius::pipeline::gpu_pipeline_task_local_state>();
    auto const floor  = local.get_retry_reservation_floor();
    std::size_t index = 0;
    {
      std::lock_guard<std::mutex> lock(_probe->mutex);
      index = _probe->floors.size();
      _probe->floors.push_back(floor);
    }
    auto const action =
      index < _probe->script.size() ? _probe->script[index] : _probe->after_script;
    switch (action) {
      case attempt_action::oom:
        // As gpu_pipeline_task does at its OOM throw sites: raise the floor before the executor
        // sees the exception. The reservation of a retried attempt is at least its floor.
        local.update_retry_reservation_floor_after_oom(
          std::max(kReservationSize, floor), 0, std::nullopt);
        _probe->oom_count.fetch_add(1, std::memory_order_relaxed);
        if (_probe->prepare_space != nullptr) { read_lock_input(local, stream); }
        throw sirius::pipeline::oom_reschedule_exception(
          std::move(local._input_data), 0, "scripted OOM");
      case attempt_action::host_staging:
        // As gpu_pipeline_task does when preparing its input runs out of pinned HOST staging: the
        // floor is left as it is.
        throw sirius::pipeline::host_staging_reschedule_exception(
          std::move(local._input_data), 0, "scripted HOST staging exhaustion");
      case attempt_action::launch_failure:
        throw sirius::pipeline::cuda_launch_reschedule_exception(
          std::move(local._input_data),
          0,
          static_cast<int>(cudaErrorLaunchFailure),
          "scripted CUDA launch failure");
      case attempt_action::complete: _probe->done.store(true, std::memory_order_relaxed); break;
    }
  }

  // A compute OOM carries an input that prepare_for_processing() has read-locked.
  void read_lock_input(sirius::pipeline::gpu_pipeline_task_local_state& local,
                       ::cuda::stream_ref stream)
  {
    local._input_data->prepare_for_processing(_probe->prepare_space, stream);
    stream.sync();
    auto const* input =
      dynamic_cast<const sirius::op::pipelineable_operator_data*>(local._input_data.get());
    if (input == nullptr || input->get_data_batches().empty()) { return; }
    for (auto const& batch : input->get_data_batches()) {
      if (batch->get_state() != cucascade::batch_state::read_only ||
          sirius::test::another_thread_can_lock_exclusively(batch)) {
        return;
      }
    }
    _probe->read_locked_ooms.fetch_add(1, std::memory_order_relaxed);
  }

  std::unique_ptr<gpu_pipeline_task> create_rescheduled_task(
    uint64_t task_id,
    std::unique_ptr<sirius::pipeline::sirius_pipeline_task_local_state> local_state) override
  {
    auto typed_local = std::unique_ptr<sirius::pipeline::gpu_pipeline_task_local_state>(
      static_cast<sirius::pipeline::gpu_pipeline_task_local_state*>(local_state.release()));
    return std::make_unique<scripted_retry_task>(
      task_id,
      std::move(typed_local),
      std::dynamic_pointer_cast<oom_test_global_state>(_global_state),
      _probe);
  }

 private:
  std::shared_ptr<retry_probe> _probe;
};

// Schedules one scripted task over `input` and waits until the script completes.
// Returns false on timeout.
bool run_scripted_task(oom_test_fixture& f,
                       const std::shared_ptr<retry_probe>& probe,
                       std::unique_ptr<sirius::op::operator_data> input)
{
  auto global_state = std::make_shared<oom_test_global_state>();
  global_state->set_completion_handler(f.completion);
  f.executor->start();
  f.executor->schedule(std::make_unique<scripted_retry_task>(
    0,
    std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(std::move(input)),
    global_state,
    probe));

  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (!probe->done.load(std::memory_order_relaxed) && !f.completion->has_error() &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  f.executor->stop();
  return probe->done.load(std::memory_order_relaxed);
}

}  // namespace

TEST_CASE("GPU pipeline executor keeps the pre-OOM floor while the input shrinks for retry",
          "[gpu_pipeline_executor][oom][shrink_for_retry]")
{
  oom_test_fixture f;
  if (!f.setup(1, "oom-shrink")) { SKIP("No GPU available"); }

  auto probe    = std::make_shared<retry_probe>();
  probe->script = {
    attempt_action::oom, attempt_action::oom, attempt_action::oom, attempt_action::oom};
  probe->shrinks_allowed = 2;
  probe->window          = 8;

  REQUIRE(run_scripted_task(f, probe, std::make_unique<shrinking_operator_data>(probe)));
  REQUIRE_FALSE(f.completion->has_error());

  // Attempts 0 and 1 OOM while the input can still shrink: the retry keeps the floor from before
  // the OOM (0). Attempts 2 and 3 OOM with the input at its own floor, so the floor doubles.
  CHECK(probe->observed_floors() ==
        std::vector<std::size_t>{0, 0, 0, 2 * kReservationSize, 4 * kReservationSize});
  CHECK(probe->oom_count.load() == 4);
  CHECK(probe->shrink_calls.load() == 4);
  CHECK(probe->shrinks_done.load() == 2);
  CHECK(probe->window.load() == 2);
}

TEST_CASE("GPU pipeline executor raises the retry floor for inputs that do not shrink",
          "[gpu_pipeline_executor][oom][shrink_for_retry]")
{
  oom_test_fixture f;
  if (!f.setup(1, "oom-noshrink")) { SKIP("No GPU available"); }

  auto probe    = std::make_shared<retry_probe>();
  probe->script = {attempt_action::oom, attempt_action::oom};

  REQUIRE(run_scripted_task(f,
                            probe,
                            std::make_unique<sirius::op::pipelineable_operator_data>(
                              std::vector<std::shared_ptr<cucascade::data_batch>>{})));
  REQUIRE_FALSE(f.completion->has_error());

  // max(old floor, 2 x reservation, live + requested): 2 x 50 MB, then 2 x 100 MB.
  CHECK(probe->observed_floors() ==
        std::vector<std::size_t>{0, 2 * kReservationSize, 4 * kReservationSize});
}

TEST_CASE("GPU pipeline executor releases the input's read-only locks before shrink_for_retry",
          "[gpu_pipeline_executor][oom][shrink_for_retry]")
{
  oom_test_fixture f;
  if (!f.setup(1, "oom-shrink-lock")) { SKIP("No GPU available"); }

  rmm::cuda_stream stream;
  auto table = sirius::create_cudf_table_with_random_data(1024,
                                                          {cudf::data_type{cudf::type_id::INT64}},
                                                          {std::make_pair(0, 1000000)},
                                                          stream,
                                                          f.mem_space->get_default_allocator());
  stream.synchronize();
  auto batch = sirius::make_data_batch(
    std::move(table), *f.mem_space, stream, sirius::telemetry::batch_telemetry_info{});

  auto probe           = std::make_shared<retry_probe>();
  probe->script        = {attempt_action::oom, attempt_action::oom};
  probe->prepare_space = f.mem_space;

  REQUIRE(run_scripted_task(f,
                            probe,
                            std::make_unique<lock_probing_operator_data>(
                              std::vector<std::shared_ptr<cucascade::data_batch>>{batch}, probe)));
  REQUIRE_FALSE(f.completion->has_error());

  // Both OOMs were thrown with the batch read-locked by the input (no exclusive lock possible).
  REQUIRE(probe->oom_count.load() == 2);
  REQUIRE(probe->read_locked_ooms.load() == 2);
  // By the time the input is asked to shrink, it can lock the batch exclusively.
  CHECK(probe->shrink_calls.load() == 2);
  CHECK(probe->shrinks_with_locks.load() == 2);
  CHECK(probe->shrinks_without_locks.load() == 0);
  CHECK(batch->get_state() == cucascade::batch_state::idle);
}

TEST_CASE("GPU pipeline executor does not shrink the input on a non-OOM reschedule",
          "[gpu_pipeline_executor][oom][shrink_for_retry]")
{
  oom_test_fixture f;
  if (!f.setup(1, "launch-noshrink")) { SKIP("No GPU available"); }

  auto probe             = std::make_shared<retry_probe>();
  probe->script          = {attempt_action::launch_failure, attempt_action::launch_failure};
  probe->shrinks_allowed = std::numeric_limits<std::size_t>::max();
  probe->window          = 8;

  REQUIRE(run_scripted_task(f, probe, std::make_unique<shrinking_operator_data>(probe)));
  REQUIRE_FALSE(f.completion->has_error());

  CHECK(probe->observed_floors() == std::vector<std::size_t>{0, 0, 0});
  CHECK(probe->shrink_calls.load() == 0);
  CHECK(probe->window.load() == 8);
}

TEST_CASE("GPU pipeline executor does not shrink the input when HOST staging ran out",
          "[gpu_pipeline_executor][oom][shrink_for_retry]")
{
  oom_test_fixture f;
  if (!f.setup(1, "staging-noshrink")) { SKIP("No GPU available"); }

  // A GPU OOM first, so that the hook is called once and the floor has a value to keep.
  auto probe    = std::make_shared<retry_probe>();
  probe->script = {attempt_action::oom, attempt_action::host_staging, attempt_action::host_staging};
  probe->window = 8;

  SECTION("an input that can shrink keeps its working set")
  {
    probe->shrinks_allowed = std::numeric_limits<std::size_t>::max();
    REQUIRE(run_scripted_task(f, probe, std::make_unique<shrinking_operator_data>(probe)));
    REQUIRE_FALSE(f.completion->has_error());

    CHECK(probe->shrink_calls.load() == 1);
    CHECK(probe->window.load() == 4);
    CHECK(probe->observed_floors() == std::vector<std::size_t>{0, 0, 0, 0});
  }
  SECTION("the floor a GPU OOM raised is kept")
  {
    REQUIRE(run_scripted_task(f, probe, std::make_unique<shrinking_operator_data>(probe)));
    REQUIRE_FALSE(f.completion->has_error());

    CHECK(probe->shrink_calls.load() == 1);
    CHECK(probe->window.load() == 8);
    CHECK(probe->observed_floors() ==
          std::vector<std::size_t>{
            0, 2 * kReservationSize, 2 * kReservationSize, 2 * kReservationSize});
  }
}

TEST_CASE("GPU pipeline executor retry cap bounds an input that always shrinks",
          "[gpu_pipeline_executor][oom][shrink_for_retry][max_retries]")
{
  oom_test_fixture f;
  if (!f.setup(1, "oom-shrink-cap")) { SKIP("No GPU available"); }

  constexpr int kRetryLimit             = 3;
  auto injections                       = std::make_shared<sirius::op::scan::test_injections>();
  injections->gpu_task_retry_limit      = kRetryLimit;
  injections->gpu_task_retry_backoff_ms = 0;
  f.completion->injections              = std::move(injections);

  auto probe             = std::make_shared<retry_probe>();
  probe->after_script    = attempt_action::oom;
  probe->shrinks_allowed = std::numeric_limits<std::size_t>::max();
  probe->window          = std::size_t{1} << 20;

  REQUIRE_FALSE(run_scripted_task(f, probe, std::make_unique<shrinking_operator_data>(probe)));
  REQUIRE(f.completion->has_error());
  try {
    f.completion->get_awaitable().get();
    FAIL("the retry limit must fail the query");
  } catch (std::exception const& e) {
    CHECK(std::string(e.what()).find("exceeded maximum retry limit") != std::string::npos);
  }
  sirius::test::retire_scheduler_query(
    f.lifecycle, *f.executor, sirius::make_query_id(0), false, f.creator.get());

  // The first attempt plus kRetryLimit retries all OOM; the input shrinks before each retry and
  // is not asked again once the cap fails the query. The floor never rises.
  CHECK(probe->oom_count.load() == kRetryLimit + 1);
  CHECK(probe->shrink_calls.load() == kRetryLimit);
  CHECK(probe->observed_floors() == std::vector<std::size_t>(kRetryLimit + 1, 0));
  CHECK(probe->window.load() == (std::size_t{1} << 20) >> kRetryLimit);
}

TEST_CASE("Retry reservation floor remembers its value from before the last OOM",
          "[gpu_pipeline_executor][oom][shrink_for_retry]")
{
  using local_state_t = sirius::pipeline::gpu_pipeline_task_local_state;

  // Fresh state: nothing to restore.
  local_state_t fresh(nullptr);
  local_state_t from_fresh(nullptr);
  from_fresh.inherit_retry_reservation_floor_before_last_oom(fresh);
  CHECK(from_fresh.get_retry_reservation_floor() == 0);

  // Attempt 0 OOMs and its input does not shrink: the retry inherits the raised floor.
  local_state_t attempt0(nullptr);
  // max(2 x 256, 64 live + 1 MiB default request, 1 MiB) = 1 MiB + 64.
  attempt0.update_retry_reservation_floor_after_oom(256, 64, std::nullopt);
  auto const first_floor = attempt0.get_retry_reservation_floor();
  REQUIRE(first_floor == kMiB + 64);
  local_state_t attempt1(nullptr);
  attempt1.inherit_retry_reservation_floor(attempt0);
  CHECK(attempt1.get_retry_reservation_floor() == first_floor);

  // Attempt 1 OOMs and its input shrinks: the retry gets the floor from before that raise.
  // max(2 x first_floor, 2 MiB live + 3 MiB requested) = 5 MiB.
  attempt1.update_retry_reservation_floor_after_oom(
    first_floor, 2 * kMiB, std::optional<std::size_t>{3 * kMiB});
  REQUIRE(attempt1.get_retry_reservation_floor() == 5 * kMiB);
  local_state_t attempt2(nullptr);
  attempt2.inherit_retry_reservation_floor_before_last_oom(attempt1);
  CHECK(attempt2.get_retry_reservation_floor() == first_floor);

  // Chained: attempt 2 OOMs and the input shrinks again — still the same pre-raise floor.
  attempt2.update_retry_reservation_floor_after_oom(first_floor, 0, std::nullopt);
  REQUIRE(attempt2.get_retry_reservation_floor() == 2 * first_floor);
  local_state_t attempt3(nullptr);
  attempt3.inherit_retry_reservation_floor_before_last_oom(attempt2);
  CHECK(attempt3.get_retry_reservation_floor() == first_floor);

  // Attempt 3 OOMs with the input at its floor: escalation resumes from the kept floor.
  attempt3.update_retry_reservation_floor_after_oom(first_floor, 0, std::nullopt);
  local_state_t attempt4(nullptr);
  attempt4.inherit_retry_reservation_floor(attempt3);
  CHECK(attempt4.get_retry_reservation_floor() == 2 * first_floor);

  // A state that inherited a floor and never OOMed has nothing lower to hand back.
  local_state_t attempt5(nullptr);
  attempt5.inherit_retry_reservation_floor_before_last_oom(attempt4);
  CHECK(attempt5.get_retry_reservation_floor() == 2 * first_floor);
}

TEST_CASE("Paimon scan admission returns the same task to the scheduler before execution",
          "[gpu_pipeline_executor][paimon_append_schedule]")
{
  using namespace std::chrono_literals;
  namespace pl = sirius::pipeline;
  enum class scenario {
    full,
    release,
    cancel,
    limit_complete,
    limit_release,
    stop,
    drain,
    queued,
    estimate,
    impossible,
    materialize
  };
  auto const mode = GENERATE(scenario::full,
                             scenario::release,
                             scenario::cancel,
                             scenario::limit_complete,
                             scenario::limit_release,
                             scenario::stop,
                             scenario::drain,
                             scenario::queued,
                             scenario::estimate,
                             scenario::impossible,
                             scenario::materialize);
  CAPTURE(mode);
  struct observations {
    std::atomic<size_t> bypass{}, followers{}, early{}, requeues{};
    std::atomic<bool> large_started{};
  };
  struct scan_task final : oom_test_task_base {
    using oom_test_task_base::oom_test_task_base;
    size_t bytes{kReservationSize};
    scenario mode{};
    ~scan_task() override
    {
      // Emulate a final pipeline task committing success during destruction.
      if ((mode == scenario::stop || mode == scenario::drain || mode == scenario::queued) &&
          get_task_id() == 71)
        get_completion_handler()->mark_completed();
    }
    std::shared_ptr<observations> seen;
    pl::reservation_size_info get_estimated_reservation_size_info(
      cucascade::memory::memory_space const*) const override
    {
      if (get_task_id() == 71 &&
          _local_state->cast<pl::gpu_pipeline_task_local_state>().paimon_ticket)
        ++seen->requeues;
      pl::reservation_size_info info;
      info.reservation_size = bytes;
      if (get_task_id() != 70) info.paimon_scan_floor = bytes;
      if (mode == scenario::estimate) {
        info.retry_reservation_floor = bytes + 1;
        info.reservation_size        = info.retry_reservation_floor;
        info.paimon_scan_floor       = kReservationSize;
      }
      if (mode == scenario::materialize) {
        info.bytes_to_materialize_input = 1;
        ++info.reservation_size;
      }
      return info;
    }
    std::unique_ptr<sirius::op::operator_data> compute_task(::cuda::stream_ref) override
    {
      auto& local      = _local_state->cast<pl::gpu_pipeline_task_local_state>();
      auto const& info = local.get_reservation_size_info();
      if (!info || info->reservation_size != bytes || info->original_request != bytes + 1 ||
          local.retry_count)
        throw std::logic_error("invalid clamped Paimon startup");
      if (seen->large_started.exchange(true)) throw std::logic_error("duplicate scan");
      ++_global_state->cast<oom_test_global_state>().completed_count;
      get_completion_handler()->mark_completed();
      return nullptr;
    }
    void execute(::cuda::stream_ref stream) override
    {
      if (mode == scenario::estimate) {
        // Exercise the real gpu_pipeline_task::execute() reservation guard on a clamped request.
        gpu_pipeline_task::execute(stream);
        return;
      }
      auto& local      = _local_state->cast<pl::gpu_pipeline_task_local_state>();
      auto reservation = local.release_reservation();
      if (!reservation || reservation->size() < bytes || local.retry_count)
        throw std::logic_error("invalid Paimon startup");
      if (get_task_id() == 70) {
        ++seen->bypass;
      } else if (get_task_id() == 71) {
        if (seen->large_started.exchange(true)) throw std::logic_error("duplicate scan");
        ++_global_state->cast<oom_test_global_state>().completed_count;
        get_completion_handler()->mark_completed();
      } else {
        if (!seen->large_started.load()) ++seen->early;
        ++seen->followers;
      }
    }
  };

  struct inline_limit_op final : sirius::op::test_physical_operator {
    inline_limit_op()
      : test_physical_operator(sirius::op::SiriusPhysicalOperatorType::UNORDERED_STREAMING_LIMIT,
                               duckdb::vector<sirius::logical_type>{},
                               1)
    {
    }
    bool is_limit_exhausted() const override { return exhausted.load(); }
    std::atomic<bool> exhausted{false};
  };
  sirius::op::test_physical_operator upstream_op{
    sirius::op::SiriusPhysicalOperatorType::PARTITION, duckdb::vector<sirius::logical_type>{}, 0};
  sirius::op::test_physical_operator terminal_sink{
    sirius::op::SiriusPhysicalOperatorType::RESULT_COLLECTOR,
    duckdb::vector<sirius::logical_type>{},
    0};
  inline_limit_op limit_op;
  upstream_op.operator_id   = 1;
  terminal_sink.operator_id = 2;
  limit_op.operator_id      = 3;

  oom_test_fixture f;
  REQUIRE(f.setup(1, "paimon-reserve"));
  auto const id         = sirius::make_query_id(0);
  bool const limit_mode = mode == scenario::limit_complete || mode == scenario::limit_release;
  auto upstream = std::make_shared<pl::sirius_pipeline>(pl::pipeline_build_context{nullptr});
  auto terminal = std::make_shared<pl::sirius_pipeline>(pl::pipeline_build_context{nullptr});
  if (limit_mode || mode == scenario::estimate) {
    upstream->set_query_id(id);
    pl::sirius_pipeline_build_state build;
    build.add_pipeline_operator(*upstream, upstream_op);
    upstream->is_ready();
    if (limit_mode) {
      terminal->set_query_id(id);
      build.set_pipeline_sink(*terminal, &terminal_sink, 0);
      build.add_pipeline_operator(*terminal, limit_op);
      terminal->add_dependency(upstream);
      terminal->set_completion_handler(f.completion);
    }
  }
  auto state = std::make_shared<oom_test_global_state>();
  if (limit_mode || mode == scenario::estimate) state->set_pipeline(upstream);
  state->set_completion_handler(f.completion);
  auto done     = f.completion->get_awaitable();
  auto seen     = std::make_shared<observations>();
  auto schedule = [&](uint64_t task_id, size_t bytes) {
    std::unique_ptr<sirius::op::operator_data> input;
    if (mode == scenario::estimate) {
      input = std::make_unique<sirius::op::pipelineable_operator_data>(
        std::vector<std::shared_ptr<cucascade::data_batch>>{});
    }
    auto task = std::make_unique<scan_task>(
      task_id, std::make_unique<pl::gpu_pipeline_task_local_state>(std::move(input)), state);
    task->mode  = mode;
    task->seen  = seen;
    task->bytes = bytes;
    f.executor->schedule(std::move(task));
  };
  auto until = [](auto condition) {
    auto deadline = std::chrono::steady_clock::now() + 5s;
    while (!condition() && std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(1ms);
    return condition();
  };
  if (mode == scenario::queued) {
    // Freeze the handoff between scheduler acceptance and manager pickup.
    schedule(71, kReservationSize);
    auto& queue = *f.executor->get_pipeline_task_queue();
    REQUIRE_FALSE(queue.empty());
    queue.interrupt();
    sirius::parallel::drain_stopped_tasks(queue, f.lifecycle);
    REQUIRE(queue.empty());
    REQUIRE(done.wait_for(0s) == std::future_status::ready);
    REQUIRE_THROWS_WITH(done.get(), "GPU dispatch stopped with queued work");
    sirius::test::retire_scheduler_query(f.lifecycle, *f.executor, id);
    return;
  }
  auto const limit = f.mem_space->get_max_memory();
  REQUIRE(limit > kReservationSize);
  if (mode == scenario::estimate) {
    // Verify the real execute() guard still rejects genuinely under-granted reservations.
    rmm::cuda_stream check_stream;
    for (bool below_floor : {false, true}) {
      auto local = std::make_unique<pl::gpu_pipeline_task_local_state>(
        std::make_unique<sirius::op::pipelineable_operator_data>(
          std::vector<std::shared_ptr<cucascade::data_batch>>{}));
      auto partial = f.mem_space->make_reservation_or_null(kReservationSize / 2);
      REQUIRE(partial);
      pl::reservation_size_info bad;
      bad.paimon_scan_floor          = below_floor ? kReservationSize / 2 : kReservationSize;
      bad.bytes_to_materialize_input = below_floor ? kReservationSize / 2 : 0;
      bad.reservation_size           = below_floor ? kReservationSize / 2 : kReservationSize;
      local->set_reservation(std::move(partial), bad);
      scan_task bad_task(99, std::move(local), state);
      bad_task.mode = mode;
      REQUIRE_THROWS_WITH(bad_task.execute(check_stream),
                          "Partial Paimon reservation before input preparation");
    }
  }
  auto const blocked = mode == scenario::release || mode == scenario::cancel || limit_mode ||
                       mode == scenario::stop || mode == scenario::drain;
  auto hold =
    blocked ? f.mem_space->make_reservation_or_null(limit - kReservationSize / 2) : nullptr;
  if (blocked) REQUIRE(hold);
  f.executor->start();
  auto bytes =
    mode == scenario::estimate || mode == scenario::materialize ? limit : kReservationSize;
  schedule(71, mode == scenario::impossible ? limit + 1 : bytes);
  constexpr size_t competitors = 20;
  if (blocked) {
    REQUIRE(until([&] { return f.lifecycle.diagnostics().back().memory_waiters == 1; }));
    auto since = std::chrono::steady_clock::now();
    // A non-scan release task can dispatch on the sole worker while the
    // larger scan waits. A timer must not repeatedly dispatch the blocked task.
    schedule(70, kReservationSize / 8);
    REQUIRE(until([&] { return seen->bypass.load() == 1; }));
    REQUIRE_NOTHROW(f.executor->validate_query_complete(sirius::make_query_id(1)));
    REQUIRE_THROWS_WITH(f.executor->validate_query_complete(id),
                        "Paimon scan still waiting at query completion");
    if (mode == scenario::stop) {
      f.executor->stop();
    } else if (mode == scenario::drain) {
      f.executor->visit_executors([](int, auto& executor) { executor.drain_and_wait(); });
    } else if (mode == scenario::cancel) {
      f.completion->report_error("cancel while waiting");
      REQUIRE(until([&] { return f.lifecycle.diagnostics().back().memory_waiters == 0; }));
    } else if (limit_mode) {
      REQUIRE_FALSE(upstream->feeds_exhausted_limit());
      limit_op.exhausted.store(true);
      REQUIRE(upstream->feeds_exhausted_limit());
      terminal->update_pipeline_status(false);
      REQUIRE(terminal->is_pipeline_finished());
      REQUIRE_FALSE(f.completion->execution_stop_token().stop_requested());
      if (mode == scenario::limit_release) {
        // Freeing GPU memory before quiesce must drop the parked scan rather than rescheduling it.
        hold.reset();
        REQUIRE(until([&] { return f.lifecycle.diagnostics().back().memory_waiters == 0; }));
        REQUIRE(f.lifecycle.accepts_work(id));
      }
      REQUIRE_NOTHROW(
        sirius::test::retire_scheduler_query(f.lifecycle, *f.executor, id, true, f.creator.get()));
      REQUIRE(f.lifecycle.diagnostics().back().memory_waiters == 0);
      REQUIRE(f.lifecycle.activity(id).work == 0);
      REQUIRE_NOTHROW(f.executor->validate_query_complete(id));
    } else {
      std::this_thread::sleep_until(since + 100ms);
      for (size_t i = 0; i < competitors; ++i) {
        schedule(72 + i, kReservationSize / 8);
        std::this_thread::sleep_for(10ms);
      }
      REQUIRE(
        until([&] { return f.lifecycle.diagnostics().back().memory_waiters == competitors + 1; }));
      std::this_thread::sleep_until(since + 10s);
      REQUIRE(done.wait_for(0s) == std::future_status::timeout);
      REQUIRE(seen->early.load() == 0);
    }
    REQUIRE(seen->requeues.load() == 0);
    REQUIRE(state->completed_count.load() == 0);
    hold.reset();
  }
  REQUIRE(done.wait_for(10s) == std::future_status::ready);
  if (mode == scenario::stop || mode == scenario::drain) {
    REQUIRE_THROWS_WITH(done.get(), "GPU executor stopped before Paimon scan admission");
    REQUIRE_NOTHROW(f.executor->validate_query_complete(id));
  } else if (mode == scenario::impossible || mode == scenario::materialize) {
    REQUIRE_THROWS_AS(done.get(), std::length_error);
  } else if (mode == scenario::cancel) {
    REQUIRE_THROWS_WITH(done.get(), "cancel while waiting");
  } else {
    REQUIRE_NOTHROW(done.get());
  }
  if (mode == scenario::release) {
    REQUIRE(until([&] { return seen->followers.load() == competitors; }));
    REQUIRE(seen->requeues.load() == 1);
    REQUIRE(seen->early.load() == 0);
  }
  if (!limit_mode) { sirius::test::retire_scheduler_query(f.lifecycle, *f.executor, id); }
  f.executor->stop();
  REQUIRE(
    state->completed_count.load() ==
    (mode == scenario::full || mode == scenario::release || mode == scenario::estimate ? 1 : 0));
  REQUIRE(f.mem_space->get_total_reserved_memory() == 0);
}

namespace {
namespace admission_test {
using namespace std::chrono_literals;
namespace pl = sirius::pipeline;
using op_t   = sirius::op::test_physical_operator;
using type   = sirius::op::SiriusPhysicalOperatorType;

auto pipeline(op_t& op, sirius::query_id_t id)
{
  auto p = std::make_shared<pl::sirius_pipeline>(pl::pipeline_build_context{nullptr});
  pl::sirius_pipeline_build_state{}.add_pipeline_operator(*p, op);
  p->set_query_id(id);
  p->is_ready();
  return p;
}

struct output_limit final : op_t {
  output_limit()
    : op_t(sirius::op::SiriusPhysicalOperatorType::UNORDERED_STREAMING_LIMIT,
           duckdb::vector<sirius::logical_type>{},
           1)
  {
  }
  std::atomic<bool> full{};
  std::vector<uint64_t> output;
  mutable std::atomic<int> polls{};
  bool is_limit_exhausted() const override
  {
    ++polls;
    return full.load();
  }
};

struct scan final : oom_test_task_base {
  using oom_test_task_base::oom_test_task_base;
  // A last task can signal success in its destructor. The original error must win.
  ~scan() override { get_completion_handler()->mark_completed(); }
  pl::reservation_size_info get_estimated_reservation_size_info(
    cucascade::memory::memory_space const*) const override
  {
    pl::reservation_size_info info;
    info.reservation_size = info.paimon_scan_floor = kReservationSize;
    return info;
  }
  void execute(::cuda::stream_ref) override
  {
    auto reservation =
      _local_state->cast<pl::gpu_pipeline_task_local_state>().release_reservation();
    if (!reservation || reservation->size() < kReservationSize)
      throw std::logic_error("unreserved scan");
    for (auto const& edge : get_pipeline()->get_sink()->get_next_ports_after_sink()) {
      if (!edge.next_operator->is_limit_exhausted())
        dynamic_cast<output_limit&>(*edge.next_operator).output.push_back(get_task_id());
    }
    ++_global_state->cast<oom_test_global_state>().completed_count;
  }
};

auto submit(oom_test_fixture& f,
            std::shared_ptr<pl::sirius_pipeline> p,
            std::shared_ptr<pl::completion_handler> const& completion,
            uint64_t task_id)
{
  auto state = std::make_shared<oom_test_global_state>();
  state->set_pipeline(std::move(p));
  state->set_completion_handler(completion);
  f.executor->schedule(std::make_unique<scan>(
    task_id, std::make_unique<pl::gpu_pipeline_task_local_state>(nullptr), state));
  return state;
}

bool wait_count(oom_test_fixture& f, sirius::query_id_t id, size_t expected)
{
  auto const deadline = std::chrono::steady_clock::now() + 5s;
  do {
    for (auto const& d : f.lifecycle.diagnostics())
      if (d.query_id == id && d.memory_waiters == expected) return true;
    std::this_thread::sleep_for(1ms);
  } while (std::chrono::steady_clock::now() < deadline);
  return false;
}
}  // namespace admission_test
}  // namespace

TEST_CASE("Paimon admission contains LIMIT and join failures and serves the next waiter",
          "[gpu_pipeline_executor][paimon_append_schedule][paimon_admission_failure]")
{
  using namespace admission_test;
  enum class fault { first_limit, dispatch_limit, join };
  auto const point = GENERATE(fault::first_limit, fault::dispatch_limit, fault::join);
  CAPTURE(point);
  struct throwing_op final : op_t {
    using op_t::op_t;
    mutable std::thread::id manager;
    mutable std::atomic<int> checks{};
    mutable std::atomic<bool> injected{};
    bool admission_check() const
    {
      // The manager classifies the task before publishing it to the admission thread.
      if (manager == std::thread::id{}) manager = std::this_thread::get_id();
      return manager != std::this_thread::get_id() && !injected.load();
    }
    std::function<void()> release;
    bool is_limit_exhausted() const override
    {
      if (type != sirius::op::SiriusPhysicalOperatorType::UNORDERED_STREAMING_LIMIT) return false;
      // The manager checks once before parking. Release only during the first
      // admission poll so that the next check is the post-probe dispatch gate.
      if (!admission_check()) return false;
      if (++checks == 1 && release) {
        release();
        return false;
      }
      injected = true;
      throw std::runtime_error("admission LIMIT failure");
    }
    std::string_view input_port_for(sirius::op::sirius_physical_operator const&) const override
    {
      if (admission_check()) {
        ++checks;
        injected = true;
        throw std::runtime_error("admission join failure");
      }
      return "default";
    }
    sirius::op::MemoryBarrierType input_barrier_for(
      sirius::op::sirius_physical_operator const&) const override
    {
      return sirius::op::MemoryBarrierType::PARTIAL;
    }
  };
  auto const bad  = sirius::make_query_id(0);
  auto const good = sirius::make_query_id(1);
  throwing_op check{point == fault::join ? type::HASH_JOIN : type::UNORDERED_STREAMING_LIMIT,
                    duckdb::vector<sirius::logical_type>{},
                    0};
  auto producer =
    duckdb::make_uniq<op_t>(type::PARTITION, duckdb::vector<sirius::logical_type>{}, 0);
  auto upstream = pipeline(*producer, bad);
  check.children.push_back(std::move(producer));
  auto consumer = pipeline(check, bad);
  consumer->add_dependency(upstream);
  op_t sibling{type::PARTITION, duckdb::vector<sirius::logical_type>{}, 0};
  auto peer       = pipeline(sibling, good);
  auto completion = std::make_shared<pl::completion_handler>();
  auto next       = completion->get_awaitable();
  oom_test_fixture f;
  REQUIRE(f.setup(1, "admission-fault"));
  f.lifecycle.open_query(good);
  auto block = [&] {
    return f.mem_space->make_reservation_or_null(f.mem_space->get_max_memory() -
                                                 kReservationSize / 2);
  };
  auto hold = block();
  REQUIRE(hold);
  absl::Cleanup stop = [&] { f.executor->stop(); };
  if (point == fault::dispatch_limit) check.release = [&] { hold.reset(); };
  auto failed = f.completion->get_awaitable();
  f.executor->start();
  std::shared_ptr<oom_test_global_state> live;
  if (point == fault::join) {
    // Only a younger waiter behind an aged owner needs to refresh its join edge.
    live = submit(f, peer, completion, 80);
    REQUIRE(wait_count(f, good, 1));
  }
  auto rejected = submit(f, upstream, f.completion, 81);
  REQUIRE(failed.wait_for(5s) == std::future_status::ready);
  auto const cause = point == fault::join ? "admission join failure" : "admission LIMIT failure";
  REQUIRE_THROWS_WITH(failed.get(), cause);
  CHECK(check.injected.load());
  CHECK(check.checks.load() == (point == fault::dispatch_limit ? 2 : 1));
  CHECK(rejected->completed_count.load() == 0);
  CHECK_FALSE(f.lifecycle.runtime_failed());
  REQUIRE(wait_count(f, bad, 0));
  sirius::test::retire_scheduler_query(f.lifecycle, *f.executor, bad);
  if (!live) {
    if (!hold) hold = block();
    REQUIRE(hold);
    live = submit(f, peer, completion, 82);
    REQUIRE(wait_count(f, good, 1));
  }
  hold.reset();
  REQUIRE(next.wait_for(5s) == std::future_status::ready);
  REQUIRE_NOTHROW(next.get());
  sirius::test::retire_scheduler_query(f.lifecycle, *f.executor, good);
  std::move(stop).Invoke();
  CHECK(live->completed_count.load() == 1);
  for (auto const& d : f.lifecycle.diagnostics()) {
    CHECK(d.memory_waiters == 0);
    CHECK(d.work == 0);
    if (d.query_id == bad)
      CHECK(d.error.find(cause) != std::string::npos);
    else
      CHECK(d.error.empty());
  }
  CHECK(f.mem_space->get_total_reserved_memory() == 0);
}

TEST_CASE("Paimon parked scan retires only when every wired consumer is done",
          "[gpu_pipeline_executor][paimon_append_schedule][paimon_limit_fanout]")
{
  using namespace admission_test;
  enum class consumers { single, one_full, both_full };
  auto const mode = GENERATE(consumers::single, consumers::one_full, consumers::both_full);
  CAPTURE(mode);
  auto const id = sirius::make_query_id(0);
  op_t source{type::CTE, duckdb::vector<sirius::logical_type>{}, 0};
  auto upstream = pipeline(source, id);
  auto wire     = [&](output_limit& sink) {
    auto dst            = pipeline(sink, id);
    auto port           = std::make_unique<op_t::port>();
    port->type          = sirius::op::MemoryBarrierType::PARTIAL;
    port->repo          = nullptr;
    port->src_pipeline  = upstream;
    port->dest_pipeline = dst;
    sink.add_port("default", std::move(port));
    source.add_next_port_after_sink({&sink, "default"});
    dst->add_dependency(upstream);
  };
  output_limit first, second;
  wire(first);
  if (mode != consumers::single) wire(second);
  REQUIRE_FALSE(upstream->feeds_exhausted_limit());
  first.polls = 0;
  oom_test_fixture f;
  REQUIRE(f.setup(1, "admission-limit"));
  auto done = f.completion->get_awaitable();
  auto hold =
    f.mem_space->make_reservation_or_null(f.mem_space->get_max_memory() - kReservationSize / 2);
  REQUIRE(hold);
  f.executor->start();
  auto state = submit(f, upstream, f.completion, 91);
  REQUIRE(wait_count(f, id, 1));
  // begin_memory_wait precedes parking. Observe both the manager and the
  // admission poll before changing the downstream state.
  auto const deadline = std::chrono::steady_clock::now() + 5s;
  while (first.polls.load() < 2 && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(1ms);
  REQUIRE(first.polls.load() >= 2);
  first.full = true;
  if (mode == consumers::both_full) second.full = true;
  bool const needs_output = mode == consumers::one_full;
  CHECK(upstream->feeds_exhausted_limit() == !needs_output);
  // With all consumers done the parked task must retire even without capacity.
  if (needs_output) hold.reset();
  REQUIRE(done.wait_for(5s) == std::future_status::ready);
  REQUIRE_NOTHROW(done.get());
  REQUIRE(wait_count(f, id, 0));
  hold.reset();
  sirius::test::retire_scheduler_query(f.lifecycle, *f.executor, id, true);
  f.executor->stop();
  CHECK(upstream->get_tasks_created() == 1);
  CHECK(upstream->get_tasks_completed() == 1);
  CHECK(first.output.empty());
  CHECK(second.output == (needs_output ? std::vector<uint64_t>{91} : std::vector<uint64_t>{}));
  CHECK(state->completed_count.load() == (needs_output ? 1 : 0));
  CHECK(f.lifecycle.activity(id).work == 0);
  CHECK(f.mem_space->get_total_reserved_memory() == 0);
}

TEST_CASE("Paimon join admission distinguishes blocking build inputs from streaming probes",
          "[gpu_pipeline_executor][paimon_append_schedule]")
{
  using namespace std::chrono_literals;
  namespace pl = sirius::pipeline;
  using type   = sirius::op::SiriusPhysicalOperatorType;
  using op_t   = sirius::op::test_physical_operator;
  using port_t = sirius::op::sirius_physical_operator::port;

  auto make_pipe = [](op_t& op) {
    auto p = std::make_shared<pl::sirius_pipeline>(pl::pipeline_build_context{nullptr});
    pl::sirius_pipeline_build_state build;
    build.add_pipeline_operator(*p, op);
    p->is_ready();
    return p;
  };
  auto wire_port = [](std::shared_ptr<pl::sirius_pipeline> const& src,
                      std::shared_ptr<pl::sirius_pipeline> const& dst,
                      op_t& consumer,
                      std::string_view port_name,
                      sirius::op::MemoryBarrierType barrier) {
    auto port           = std::make_unique<port_t>();
    port->type          = barrier;
    port->repo          = nullptr;
    port->src_pipeline  = src;
    port->dest_pipeline = dst;
    consumer.add_port(port_name, std::move(port));
    src->get_sink()->add_next_port_after_sink({&consumer, port_name});
    dst->add_dependency(const_cast<std::shared_ptr<pl::sirius_pipeline>&>(src));
  };

  SECTION("wired HASH_JOIN, NESTED_LOOP_JOIN, DENSE_COUNT_JOIN and bushy join graphs")
  {
    auto const join_kind = GENERATE(type::HASH_JOIN, type::NESTED_LOOP_JOIN);
    op_t build_part{type::PARTITION, duckdb::vector<sirius::logical_type>{}, 0};
    op_t build_concat{type::CONCAT, duckdb::vector<sirius::logical_type>{}, 0};
    op_t build2_part{type::PARTITION, duckdb::vector<sirius::logical_type>{}, 0};
    op_t build2_concat{type::CONCAT, duckdb::vector<sirius::logical_type>{}, 0};
    op_t probe_part{type::PARTITION, duckdb::vector<sirius::logical_type>{}, 0};
    op_t probe_concat{type::CONCAT, duckdb::vector<sirius::logical_type>{}, 0};
    op_t join1{join_kind, duckdb::vector<sirius::logical_type>{}, 0};
    op_t fused_join2{type::HASH_JOIN, duckdb::vector<sirius::logical_type>{}, 0};
    op_t entry_proj{type::PROJECTION, duckdb::vector<sirius::logical_type>{}, 0};
    op_t outer_concat{type::CONCAT, duckdb::vector<sirius::logical_type>{}, 0};
    op_t join2{type::HASH_JOIN, duckdb::vector<sirius::logical_type>{}, 0};
    op_t result_sink{type::RESULT_COLLECTOR, duckdb::vector<sirius::logical_type>{}, 0};

    auto build_scan   = make_pipe(build_part);
    auto build_bridge = make_pipe(build_concat);
    build_bridge->add_dependency(build_scan);

    auto build2_scan   = make_pipe(build2_part);
    auto build2_bridge = make_pipe(build2_concat);
    build2_bridge->add_dependency(build2_scan);

    auto probe_scan   = make_pipe(probe_part);
    auto probe_bridge = make_pipe(probe_concat);
    probe_bridge->add_dependency(probe_scan);

    auto join1_pipe = std::make_shared<pl::sirius_pipeline>(pl::pipeline_build_context{nullptr});
    {
      pl::sirius_pipeline_build_state st;
      // Fuse two joins between projection and concat, and wire probe first in dependencies[0]
      // so positional fallback cannot misclassify probe_bridge as fused_join2's build slot.
      st.add_pipeline_operator(*join1_pipe, outer_concat);
      st.add_pipeline_operator(*join1_pipe, fused_join2);
      st.add_pipeline_operator(*join1_pipe, join1);
      st.add_pipeline_operator(*join1_pipe, entry_proj);
      join1_pipe->is_ready();
      wire_port(probe_bridge, join1_pipe, join1, "default", sirius::op::MemoryBarrierType::PARTIAL);
      wire_port(build_bridge, join1_pipe, join1, "build", sirius::op::MemoryBarrierType::PARTIAL);
      wire_port(
        build2_bridge, join1_pipe, fused_join2, "build", sirius::op::MemoryBarrierType::PARTIAL);

      auto join2_pipe = make_pipe(result_sink);
      st.set_pipeline_source(*join2_pipe, join2);
      wire_port(join1_pipe, join2_pipe, join2, "build", sirius::op::MemoryBarrierType::PARTIAL);

      CHECK(build_scan->feeds_join());
      CHECK(build2_scan->feeds_join());
      // While join1's build side is still unfinished, join1's probe must yield to build1.
      CHECK_FALSE(probe_scan->feeds_join());

      // Once join1's build1 finished, fused_join2's build2 is still unfinished -> still false.
      build_scan->update_pipeline_status(false);
      build_bridge->update_pipeline_status(false);
      REQUIRE(build_bridge->is_pipeline_finished());
      CHECK_FALSE(probe_scan->feeds_join());

      // Once fused_join2's build2 also finishes, probing join1_pipe feeds join2's build barrier.
      build2_scan->update_pipeline_status(false);
      build2_bridge->update_pipeline_status(false);
      REQUIRE(build2_bridge->is_pipeline_finished());
      CHECK(probe_scan->feeds_join());
    }

    op_t preserved_part{type::PARTITION, duckdb::vector<sirius::logical_type>{}, 0};
    op_t counted_part{type::PARTITION, duckdb::vector<sirius::logical_type>{}, 0};
    op_t dense_join{type::DENSE_COUNT_JOIN, duckdb::vector<sirius::logical_type>{}, 0};
    auto preserved_scan = make_pipe(preserved_part);
    auto counted_scan   = make_pipe(counted_part);
    auto dense_pipe     = make_pipe(dense_join);
    wire_port(
      preserved_scan, dense_pipe, dense_join, "preserved", sirius::op::MemoryBarrierType::FULL);
    wire_port(counted_scan, dense_pipe, dense_join, "counted", sirius::op::MemoryBarrierType::FULL);
    CHECK(preserved_scan->feeds_join());
    CHECK(counted_scan->feeds_join());
  }

  SECTION("Paimon-Join-Paimon probe yields to aged build while build bypasses aged probe")
  {
    bool const aged_probe = GENERATE(false, true);
    CAPTURE(aged_probe);

    op_t build_part{type::PARTITION, duckdb::vector<sirius::logical_type>{}, 0};
    op_t build_concat{type::CONCAT, duckdb::vector<sirius::logical_type>{}, 0};
    op_t probe_part{type::PARTITION, duckdb::vector<sirius::logical_type>{}, 0};
    op_t probe_concat{type::CONCAT, duckdb::vector<sirius::logical_type>{}, 0};
    op_t join_op{type::HASH_JOIN, duckdb::vector<sirius::logical_type>{}, 0};
    op_t sink_op{type::RESULT_COLLECTOR, duckdb::vector<sirius::logical_type>{}, 0};

    oom_test_fixture f;
    if (!f.setup(1, "paimon-join-side")) { SKIP("No GPU available"); }
    auto const id = sirius::make_query_id(0);

    auto build_scan   = make_pipe(build_part);
    auto build_bridge = make_pipe(build_concat);
    build_bridge->add_dependency(build_scan);
    auto probe_scan   = make_pipe(probe_part);
    auto probe_bridge = make_pipe(probe_concat);
    probe_bridge->add_dependency(probe_scan);
    auto join_pipe = make_pipe(sink_op);
    pl::sirius_pipeline_build_state{}.set_pipeline_source(*join_pipe, join_op);
    wire_port(build_bridge, join_pipe, join_op, "build", sirius::op::MemoryBarrierType::PARTIAL);
    wire_port(probe_bridge, join_pipe, join_op, "default", sirius::op::MemoryBarrierType::PARTIAL);
    build_scan->set_query_id(id);
    probe_scan->set_query_id(id);
    REQUIRE(build_scan->feeds_join());
    REQUIRE_FALSE(probe_scan->feeds_join());

    auto build_state = std::make_shared<oom_test_global_state>();
    build_state->set_pipeline(build_scan);
    build_state->set_completion_handler(f.completion);
    auto probe_state = std::make_shared<oom_test_global_state>();
    probe_state->set_pipeline(probe_scan);
    probe_state->set_completion_handler(f.completion);

    struct join_progress {
      std::atomic<bool> large_done{false}, small_done{false}, small_ran_early{false};
    };
    struct side_scan_task final : oom_test_task_base {
      using oom_test_task_base::oom_test_task_base;
      size_t bytes{};
      bool is_large{};
      std::shared_ptr<join_progress> progress;
      pl::reservation_size_info get_estimated_reservation_size_info(
        cucascade::memory::memory_space const*) const override
      {
        pl::reservation_size_info info;
        info.reservation_size  = bytes;
        info.paimon_scan_floor = bytes;
        return info;
      }
      void execute(::cuda::stream_ref) override
      {
        auto reservation =
          _local_state->cast<pl::gpu_pipeline_task_local_state>().release_reservation();
        if (!reservation || reservation->size() < bytes)
          throw std::logic_error("short join scan reservation");
        if (is_large) {
          progress->large_done.store(true);
        } else {
          if (!progress->large_done.load()) progress->small_ran_early.store(true);
          progress->small_done.store(true);
        }
      }
    };

    auto until = [](auto condition) {
      auto deadline = std::chrono::steady_clock::now() + 5s;
      while (!condition() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(1ms);
      return condition();
    };

    auto const limit = f.mem_space->get_max_memory();
    REQUIRE(limit > kReservationSize);
    auto hold = f.mem_space->make_reservation_or_null(limit - kReservationSize / 2);
    REQUIRE(hold);
    f.executor->start();

    auto progress = std::make_shared<join_progress>();
    auto submit   = [&](uint64_t tid,
                      std::shared_ptr<oom_test_global_state> const& st,
                      size_t bytes,
                      bool is_large) {
      auto task = std::make_unique<side_scan_task>(
        tid, std::make_unique<pl::gpu_pipeline_task_local_state>(nullptr), st);
      task->bytes    = bytes;
      task->is_large = is_large;
      task->progress = progress;
      f.executor->schedule(std::move(task));
    };

    // Park the large scan first and let it age past the 50 ms priority threshold.
    submit(1, aged_probe ? probe_state : build_state, kReservationSize, true);
    REQUIRE(until([&] { return f.lifecycle.diagnostics().back().memory_waiters == 1; }));
    std::this_thread::sleep_for(80ms);

    // Submit the small opposite-side scan (which fits in the remaining kReservationSize / 2).
    submit(2, aged_probe ? build_state : probe_state, kReservationSize / 8, false);
    if (aged_probe) {
      // Small build scan MUST bypass the aged parked probe scan while hold is still active.
      REQUIRE(until([&] { return progress->small_done.load(); }));
      CHECK(progress->small_ran_early.load());
      CHECK_FALSE(progress->large_done.load());
    } else {
      // Small probe scan MUST yield to the aged parked build scan instead of stealing memory.
      REQUIRE(until([&] { return f.lifecycle.diagnostics().back().memory_waiters == 2; }));
      CHECK_FALSE(progress->small_done.load());
    }

    hold.reset();
    REQUIRE(until([&] { return progress->large_done.load() && progress->small_done.load(); }));
    if (!aged_probe) CHECK_FALSE(progress->small_ran_early.load());
    REQUIRE_FALSE(f.completion->has_error());

    sirius::test::retire_scheduler_query(f.lifecycle, *f.executor, id, true, f.creator.get());
    f.executor->stop();
    REQUIRE(f.mem_space->get_total_reserved_memory() == 0);
  }

  SECTION("parked bushy-join probe refreshes join_input once its local build finishes")
  {
    op_t inner_build_part{type::PARTITION, duckdb::vector<sirius::logical_type>{}, 0};
    op_t inner_build_concat{type::CONCAT, duckdb::vector<sirius::logical_type>{}, 0};
    op_t inner_probe_part{type::PARTITION, duckdb::vector<sirius::logical_type>{}, 0};
    op_t inner_probe_concat{type::CONCAT, duckdb::vector<sirius::logical_type>{}, 0};
    op_t outer_probe_part{type::PARTITION, duckdb::vector<sirius::logical_type>{}, 0};
    op_t outer_probe_concat{type::CONCAT, duckdb::vector<sirius::logical_type>{}, 0};
    op_t join1_op{type::HASH_JOIN, duckdb::vector<sirius::logical_type>{}, 0};
    op_t join1_concat{type::CONCAT, duckdb::vector<sirius::logical_type>{}, 0};
    op_t join2_op{type::HASH_JOIN, duckdb::vector<sirius::logical_type>{}, 0};
    op_t sink_op{type::RESULT_COLLECTOR, duckdb::vector<sirius::logical_type>{}, 0};

    oom_test_fixture f;
    if (!f.setup(1, "paimon-bushy-refresh")) { SKIP("No GPU available"); }
    auto const id = sirius::make_query_id(0);

    auto inner_build_scan   = make_pipe(inner_build_part);
    auto inner_build_bridge = make_pipe(inner_build_concat);
    inner_build_bridge->add_dependency(inner_build_scan);

    auto inner_probe_scan   = make_pipe(inner_probe_part);
    auto inner_probe_bridge = make_pipe(inner_probe_concat);
    inner_probe_bridge->add_dependency(inner_probe_scan);

    auto outer_probe_scan   = make_pipe(outer_probe_part);
    auto outer_probe_bridge = make_pipe(outer_probe_concat);
    outer_probe_bridge->add_dependency(outer_probe_scan);

    auto join1_pipe = make_pipe(join1_concat);
    pl::sirius_pipeline_build_state{}.set_pipeline_source(*join1_pipe, join1_op);
    wire_port(
      inner_build_bridge, join1_pipe, join1_op, "build", sirius::op::MemoryBarrierType::PARTIAL);
    wire_port(
      inner_probe_bridge, join1_pipe, join1_op, "default", sirius::op::MemoryBarrierType::PARTIAL);

    auto join2_pipe = make_pipe(sink_op);
    pl::sirius_pipeline_build_state{}.set_pipeline_source(*join2_pipe, join2_op);
    wire_port(join1_pipe, join2_pipe, join2_op, "build", sirius::op::MemoryBarrierType::PARTIAL);
    wire_port(
      outer_probe_bridge, join2_pipe, join2_op, "default", sirius::op::MemoryBarrierType::PARTIAL);

    inner_probe_scan->set_query_id(id);
    outer_probe_scan->set_query_id(id);
    REQUIRE_FALSE(inner_probe_scan->feeds_join());
    REQUIRE_FALSE(outer_probe_scan->feeds_join());

    auto inner_probe_state = std::make_shared<oom_test_global_state>();
    inner_probe_state->set_pipeline(inner_probe_scan);
    inner_probe_state->set_completion_handler(f.completion);
    auto outer_probe_state = std::make_shared<oom_test_global_state>();
    outer_probe_state->set_pipeline(outer_probe_scan);
    outer_probe_state->set_completion_handler(f.completion);

    struct bushy_progress {
      std::atomic<bool> outer_done{false}, inner_done{false};
    };
    struct bushy_task final : oom_test_task_base {
      using oom_test_task_base::oom_test_task_base;
      size_t bytes{};
      bool is_outer{};
      std::shared_ptr<bushy_progress> progress;
      pl::reservation_size_info get_estimated_reservation_size_info(
        cucascade::memory::memory_space const*) const override
      {
        pl::reservation_size_info info;
        info.reservation_size  = bytes;
        info.paimon_scan_floor = bytes;
        return info;
      }
      void execute(::cuda::stream_ref) override
      {
        auto reservation =
          _local_state->cast<pl::gpu_pipeline_task_local_state>().release_reservation();
        if (!reservation || reservation->size() < bytes)
          throw std::logic_error("short bushy scan reservation");
        if (is_outer) {
          progress->outer_done.store(true);
        } else {
          progress->inner_done.store(true);
        }
      }
    };

    auto until = [](auto condition) {
      auto deadline = std::chrono::steady_clock::now() + 5s;
      while (!condition() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(1ms);
      return condition();
    };

    auto const limit = f.mem_space->get_max_memory();
    REQUIRE(limit > kReservationSize);
    auto hold = f.mem_space->make_reservation_or_null(limit - kReservationSize / 2);
    REQUIRE(hold);
    f.executor->start();

    auto progress = std::make_shared<bushy_progress>();
    auto submit   = [&](uint64_t tid,
                      std::shared_ptr<oom_test_global_state> const& st,
                      size_t bytes,
                      bool is_outer) {
      auto task = std::make_unique<bushy_task>(
        tid, std::make_unique<pl::gpu_pipeline_task_local_state>(nullptr), st);
      task->bytes    = bytes;
      task->is_outer = is_outer;
      task->progress = progress;
      f.executor->schedule(std::move(task));
    };

    // Park outer_probe first and age it past 50 ms, then park inner_probe with join_input == false.
    submit(1, outer_probe_state, kReservationSize, true);
    REQUIRE(until([&] { return f.lifecycle.diagnostics().back().memory_waiters == 1; }));
    std::this_thread::sleep_for(80ms);

    submit(2, inner_probe_state, kReservationSize / 8, false);
    REQUIRE(until([&] { return f.lifecycle.diagnostics().back().memory_waiters == 2; }));
    CHECK_FALSE(progress->inner_done.load());

    // Completing inner_build makes inner_probe feed join2's build; admission_loop must refresh it.
    inner_build_scan->update_pipeline_status(false);
    inner_build_bridge->update_pipeline_status(false);
    REQUIRE(inner_probe_scan->feeds_join());
    REQUIRE(until([&] { return progress->inner_done.load(); }));
    CHECK_FALSE(progress->outer_done.load());

    hold.reset();
    REQUIRE(until([&] { return progress->outer_done.load(); }));
    REQUIRE_FALSE(f.completion->has_error());

    sirius::test::retire_scheduler_query(f.lifecycle, *f.executor, id, true, f.creator.get());
    f.executor->stop();
    REQUIRE(f.mem_space->get_total_reserved_memory() == 0);
  }

  SECTION(
    "aged Paimon handoff yields competing non-Paimon GPU_SCAN sources without blocking consumers "
    "and bounds reparks")
  {
    enum class scenario { competing_scan, consumer, schedule_failure };
    auto const mode =
      GENERATE(scenario::competing_scan, scenario::consumer, scenario::schedule_failure);
    CAPTURE(mode);
    static constexpr auto step_timeout = 5s;

    op_t paimon_sink{type::PARTITION, duckdb::vector<sirius::logical_type>{}, 0};
    op_t other_scan_src{type::GPU_SCAN, duckdb::vector<sirius::logical_type>{}, 0};
    op_t other_sink{type::PARTITION, duckdb::vector<sirius::logical_type>{}, 0};
    op_t drain_sink{type::RESULT_COLLECTOR, duckdb::vector<sirius::logical_type>{}, 0};

    oom_test_fixture f;
    if (!f.setup(1, "paimon-handoff")) { SKIP("No GPU available"); }
    auto const id = sirius::make_query_id(0);

    auto paimon_pipe = make_pipe(paimon_sink);
    paimon_pipe->set_query_id(id);
    paimon_pipe->set_priority(sirius::exec::queue_priority{10});

    auto other_scan_pipe = make_pipe(other_sink);
    pl::sirius_pipeline_build_state{}.set_pipeline_source(*other_scan_pipe, other_scan_src);
    other_scan_pipe->set_query_id(id);
    other_scan_pipe->set_priority(sirius::exec::queue_priority{10});
    REQUIRE_FALSE(other_scan_pipe->feeds_join());

    auto consumer_pipe = make_pipe(drain_sink);
    consumer_pipe->set_query_id(id);
    consumer_pipe->set_priority(sirius::exec::queue_priority{1});

    auto paimon_state = std::make_shared<oom_test_global_state>();
    paimon_state->set_pipeline(paimon_pipe);
    paimon_state->set_priority(sirius::exec::queue_priority{10});
    paimon_state->set_completion_handler(f.completion);

    auto other_scan_state = std::make_shared<oom_test_global_state>();
    other_scan_state->set_pipeline(other_scan_pipe);
    other_scan_state->set_priority(sirius::exec::queue_priority{10});
    other_scan_state->set_completion_handler(f.completion);

    auto consumer_state = std::make_shared<oom_test_global_state>();
    consumer_state->set_pipeline(consumer_pipe);
    consumer_state->set_priority(sirius::exec::queue_priority{1});
    consumer_state->set_completion_handler(f.completion);

    struct handoff_state {
      std::atomic<bool> blocker_running{false};
      std::atomic<bool> paimon_done{false}, fresh_done{false}, capped_done{false};
      std::atomic<bool> paimon_ran_before_fresh{false}, capped_ran_before_paimon{false};
      std::atomic<uint32_t> observed_reparks{0}, observed_fresh_yields{0},
        observed_capped_yields{0};
      std::atomic<int64_t> third_admission_ns{0};
      cucascade::memory::memory_space* space{nullptr};
      std::mutex hold_mutex;
      std::unique_ptr<cucascade::memory::reservation> preempt_hold;
      size_t preempt_bytes{};
    };
    struct handoff_task final : oom_test_task_base {
      using oom_test_task_base::oom_test_task_base;
      enum class role { blocker, paimon, fresh_scan, capped_scan, consumer } kind{};
      size_t bytes{};
      std::shared_ptr<handoff_state> shared;
      std::future<void> blocker_release;
      pl::reservation_size_info get_estimated_reservation_size_info(
        cucascade::memory::memory_space const*) const override
      {
        pl::reservation_size_info info;
        info.reservation_size = bytes;
        if (kind == role::paimon) {
          info.paimon_scan_floor = bytes;
          auto const& ticket =
            _local_state->cast<pl::gpu_pipeline_task_local_state>().paimon_ticket;
          if (ticket) {
            shared->observed_reparks.store(ticket->reparks.load(std::memory_order_relaxed));
          }
        }
        return info;
      }
      void execute(::cuda::stream_ref) override
      {
        auto& local      = _local_state->cast<pl::gpu_pipeline_task_local_state>();
        auto reservation = local.release_reservation();
        if (!reservation || reservation->size() < bytes) {
          throw std::logic_error("short reservation in handoff test");
        }
        if (kind == role::blocker) {
          shared->blocker_running.store(true);
          // Allow the parent to observe startup and then wait for admission. An abandoned
          // promise also wakes wait_for on stack unwinding, without rethrowing broken_promise.
          if (blocker_release.wait_for(2 * step_timeout) != std::future_status::ready) {
            throw std::runtime_error("Timed out waiting for handoff blocker release");
          }
          shared->blocker_running.store(false);
          return;
        }
        if (kind == role::consumer) {
          // Downstream consumer completes promptly while leaving memory temporarily tight.
          reservation.reset();
          std::lock_guard lock(shared->hold_mutex);
          shared->preempt_hold = shared->space->make_reservation_or_null(shared->preempt_bytes);
          shared->fresh_done.store(true);
          return;
        }
        if (kind == role::paimon) {
          if (!shared->fresh_done.load()) shared->paimon_ran_before_fresh.store(true);
          shared->third_admission_ns.store(
            std::chrono::steady_clock::now().time_since_epoch().count());
          shared->paimon_done.store(true);
          return;
        }
        if (kind == role::capped_scan) {
          if (!shared->paimon_done.load()) shared->capped_ran_before_paimon.store(true);
          shared->observed_capped_yields.store(local.handoff_yields);
          shared->capped_done.store(true);
          return;
        }
        shared->observed_fresh_yields.store(local.handoff_yields);
        shared->fresh_done.store(true);
      }
    };

    auto until = [](auto condition) {
      auto deadline = std::chrono::steady_clock::now() + step_timeout;
      while (!condition() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(1ms);
      return condition();
    };

    auto const limit = f.mem_space->get_max_memory();
    REQUIRE(limit > 2 * kReservationSize);
    auto hold = f.mem_space->make_reservation_or_null(limit - kReservationSize / 2);
    REQUIRE(hold);
    f.executor->start();

    auto shared           = std::make_shared<handoff_state>();
    shared->space         = f.mem_space;
    shared->preempt_bytes = limit - kReservationSize / 2;

    // Only the parent owns the release promise, including during schedule(). It goes out
    // of scope before the fixture joins the worker even if a submission or REQUIRE throws.
    auto block_worker = [&](uint64_t task_id) {
      std::promise<void> release;
      auto b = std::make_unique<handoff_task>(
        task_id, std::make_unique<pl::gpu_pipeline_task_local_state>(nullptr), consumer_state);
      b->kind            = handoff_task::role::blocker;
      b->bytes           = kReservationSize / 8;
      b->shared          = shared;
      b->blocker_release = release.get_future();
      f.executor->schedule(std::move(b));
      if (!until([&] { return shared->blocker_running.load(); })) {
        throw std::runtime_error("Timed out starting handoff blocker");
      }
      return release;
    };

    if (mode == scenario::schedule_failure) {
      auto done               = f.completion->get_awaitable();
      auto fail_while_blocked = [&] {
        auto release = block_worker(2);
        auto local   = std::make_unique<pl::gpu_pipeline_task_local_state>(nullptr);
        local->set_preferred_device_id(1);  // The fixture only configures device 0.
        // This task tries to report success on destruction. The scheduling error must win.
        f.executor->schedule(
          std::make_unique<admission_test::scan>(3, std::move(local), consumer_state));
      };
      REQUIRE_THROWS_AS(fail_while_blocked(), sirius::transparent::classified_execution_error);
      REQUIRE(until([&] { return !shared->blocker_running.load(); }));
      REQUIRE(done.wait_for(0s) == std::future_status::ready);
      REQUIRE_THROWS_WITH(done.get(), "GPU task requires a device without a configured executor");
      hold.reset();
      sirius::test::retire_scheduler_query(f.lifecycle, *f.executor, id);
      f.executor->stop();
      REQUIRE(f.mem_space->get_total_reserved_memory() == 0);
      return;
    }

    // 1. Park Paimon scan and age it past the 50 ms priority threshold.
    {
      auto p1 = std::make_unique<handoff_task>(
        1, std::make_unique<pl::gpu_pipeline_task_local_state>(nullptr), paimon_state);
      p1->kind   = handoff_task::role::paimon;
      p1->bytes  = kReservationSize;
      p1->shared = shared;
      f.executor->schedule(std::move(p1));
    }
    REQUIRE(until([&] { return f.lifecycle.diagnostics().back().memory_waiters == 1; }));
    std::this_thread::sleep_for(65ms);

    // 2. Occupy the sole worker thread so admitted tasks queue at the handoff boundary.
    auto release = block_worker(2);

    // 3. Free memory so admission_loop probes ready == true, reschedules P1, and arms handoff.
    hold.reset();
    REQUIRE(until([&] { return f.lifecycle.diagnostics().back().memory_waiters == 0; }));

    if (mode == scenario::competing_scan) {
      // Queue two competing non-Paimon GPU_SCAN sources ahead of P1:
      //  1) `s_capped` has already reached `kMaxHandoffYields` (must NOT yield/starve),
      //  2) `s_fresh` has 0 yields (must yield once behind P1 so P1 runs before `s_fresh`).
      auto capped_local            = std::make_unique<pl::gpu_pipeline_task_local_state>(nullptr);
      capped_local->handoff_yields = pl::gpu_pipeline_task_local_state::kMaxHandoffYields;
      auto s_capped  = std::make_unique<handoff_task>(3, std::move(capped_local), other_scan_state);
      s_capped->kind = handoff_task::role::capped_scan;
      s_capped->bytes  = limit - kReservationSize / 2;
      s_capped->shared = shared;

      auto fresh_local = std::make_unique<pl::gpu_pipeline_task_local_state>(nullptr);
      auto s_fresh    = std::make_unique<handoff_task>(4, std::move(fresh_local), other_scan_state);
      s_fresh->kind   = handoff_task::role::fresh_scan;
      s_fresh->bytes  = limit - kReservationSize / 2;
      s_fresh->shared = shared;
      f.executor->visit_executors([&](int, auto& exec) {
        REQUIRE(exec.schedule(std::move(s_capped)));
        REQUIRE(exec.schedule(std::move(s_fresh)));
      });

      release.set_value();
      REQUIRE(until([&] {
        return shared->paimon_done.load() && shared->fresh_done.load() &&
               shared->capped_done.load();
      }));
      CHECK(shared->capped_ran_before_paimon.load());
      CHECK(shared->observed_capped_yields.load() ==
            pl::gpu_pipeline_task_local_state::kMaxHandoffYields);
      CHECK(shared->paimon_ran_before_fresh.load());
      CHECK(shared->observed_reparks.load() == 0);
      CHECK(shared->observed_fresh_yields.load() == 1);
    } else {
      // A higher-priority downstream non-scan consumer MUST NOT be blocked by the handoff.
      // Preempt three times so P1 exercises reparks == 3 (2 ms exponential micro-backoff).
      for (uint32_t round = 1; round <= 3; ++round) {
        if (round >= 2) {
          release = block_worker(20 + round);
          {
            std::lock_guard lock(shared->hold_mutex);
            shared->preempt_hold.reset();
          }
          REQUIRE(until([&] { return f.lifecycle.diagnostics().back().memory_waiters == 0; }));
        }
        shared->fresh_done.store(false);
        auto c = std::make_unique<handoff_task>(
          10 + round, std::make_unique<pl::gpu_pipeline_task_local_state>(nullptr), consumer_state);
        c->kind   = handoff_task::role::consumer;
        c->bytes  = kReservationSize / 8;
        c->shared = shared;
        f.executor->schedule(std::move(c));
        release.set_value();
        REQUIRE(until([&] {
          return shared->fresh_done.load() && f.lifecycle.diagnostics().back().memory_waiters == 1;
        }));
      }
      auto const freed_ns = std::chrono::steady_clock::now().time_since_epoch().count();
      {
        std::lock_guard lock(shared->hold_mutex);
        shared->preempt_hold.reset();
      }
      REQUIRE(until([&] { return shared->paimon_done.load(); }));
      CHECK(shared->observed_reparks.load() == 3);
      // reparks == 3 arms a 2 ms retry_after backoff; completion must occur after free without
      // stalling past the 25 ms poll interval.
      CHECK(shared->third_admission_ns.load() >= freed_ns);
    }

    REQUIRE_FALSE(f.completion->has_error());
    sirius::test::retire_scheduler_query(f.lifecycle, *f.executor, id, true, f.creator.get());
    f.executor->stop();
    REQUIRE(f.mem_space->get_total_reserved_memory() == 0);
  }
}
