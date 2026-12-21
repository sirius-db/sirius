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

/**
 * Regression tests for #1486: completion driven outside the GPU epilogue must still signal.
 * Bounded waits turn a lost signal into a test failure instead of a hang.
 */

#include "creator/task_creator.hpp"
#include "cuda/device_health.hpp"
#include "exec/query_lifecycle_registry.hpp"
#include "helper/logical_type.hpp"
#include "op/input_free_operator_data.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_operator_type.hpp"
#include "operator/operator_test_utils.hpp"
#include "pipeline/completion_handler.hpp"
#include "pipeline/gpu_pipeline_task.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "pipeline/task_scheduler.hpp"
#include "utils/telemetry_utils.hpp"
#include "utils/test_physical_operator.hpp"

#include <catch.hpp>

#include <atomic>
#include <chrono>
#include <exception>
#include <future>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

using sirius::op::sirius_physical_operator;
using sirius::op::SiriusPhysicalOperatorType;
using sirius::pipeline::completion_handler;
using sirius::pipeline::sirius_pipeline;
using sirius::pipeline::sirius_pipeline_build_state;
using namespace std::chrono_literals;

namespace {

/// Poll until @p done() or fail after @p timeout.
template <typename Pred>
void wait_or_fail(Pred done, std::chrono::seconds timeout, const char* what)
{
  const auto start = std::chrono::steady_clock::now();
  while (!done()) {
    std::this_thread::sleep_for(10ms);
    if (std::chrono::steady_clock::now() - start > timeout) { FAIL(what); }
  }
}

/// Build a zero-task pipeline that can finish without an epilogue fallback.
std::shared_ptr<sirius_pipeline> make_finishable_pipeline(sirius_physical_operator& sink_op)
{
  auto pipeline =
    std::make_shared<sirius_pipeline>(sirius::pipeline::pipeline_build_context{nullptr});
  sirius_pipeline_build_state build_state;
  build_state.set_pipeline_sink(*pipeline, &sink_op, 0);
  return pipeline;
}

sirius::op::test_physical_operator make_sink(SiriusPhysicalOperatorType type)
{
  return sirius::op::test_physical_operator{type, duckdb::vector<sirius::logical_type>{}, 0};
}

}  // namespace

TEST_CASE("Terminal pipeline finishing off the epilogue still signals completion",
          "[pipeline][completion][issue-1486]")
{
  auto sink     = make_sink(SiriusPhysicalOperatorType::RESULT_COLLECTOR);
  auto pipeline = make_finishable_pipeline(sink);
  REQUIRE(pipeline->is_query_terminal());

  auto handler = std::make_shared<completion_handler>();
  pipeline->set_completion_handler(handler);
  auto awaitable = handler->get_awaitable();

  // Model task-creator and end-of-stream completion outside the GPU epilogue.
  std::thread driver([&] { pipeline->update_pipeline_status(false); });
  driver.join();

  REQUIRE(pipeline->is_pipeline_finished());
  wait_or_fail([&] { return awaitable.wait_for(0s) == std::future_status::ready; },
               std::chrono::seconds(10),
               "terminal pipeline finished without signalling completion (#1486)");
  REQUIRE(handler->is_completed());
  REQUIRE_NOTHROW(awaitable.get());
}

TEST_CASE("A streaming-sink pipeline is query-terminal and signals the same way",
          "[pipeline][completion][issue-1486]")
{
  auto sink     = make_sink(SiriusPhysicalOperatorType::STREAMING_SINK);
  auto pipeline = make_finishable_pipeline(sink);
  REQUIRE(pipeline->is_query_terminal());

  auto handler = std::make_shared<completion_handler>();
  pipeline->set_completion_handler(handler);
  auto awaitable = handler->get_awaitable();

  std::thread driver([&] { pipeline->update_pipeline_status(false); });
  driver.join();

  wait_or_fail([&] { return awaitable.wait_for(0s) == std::future_status::ready; },
               std::chrono::seconds(10),
               "streaming-sink pipeline finished without signalling completion (#1486)");
  REQUIRE(handler->is_completed());
}

TEST_CASE("Re-entering the finish transition re-signals harmlessly",
          "[pipeline][completion][issue-1486]")
{
  auto sink     = make_sink(SiriusPhysicalOperatorType::RESULT_COLLECTOR);
  auto pipeline = make_finishable_pipeline(sink);

  auto handler = std::make_shared<completion_handler>();
  pipeline->set_completion_handler(handler);
  auto awaitable = handler->get_awaitable();

  // Model duplicate transition and epilogue signals, including concurrent re-entry.
  std::vector<std::thread> drivers;
  drivers.reserve(4);
  for (int i = 0; i < 4; ++i) {
    drivers.emplace_back([&] { pipeline->update_pipeline_status(false); });
  }
  for (auto& driver : drivers) {
    driver.join();
  }
  REQUIRE_NOTHROW(handler->mark_completed());
  REQUIRE_NOTHROW(pipeline->update_pipeline_status(false));

  REQUIRE(awaitable.wait_for(0s) == std::future_status::ready);
  REQUIRE_NOTHROW(awaitable.get());
  REQUIRE_FALSE(handler->has_error());
}

TEST_CASE("A non-terminal pipeline finishing does not signal the query",
          "[pipeline][completion][issue-1486]")
{
  // A hash-join build pipeline is intermediate and must not complete the query.
  auto sink     = make_sink(SiriusPhysicalOperatorType::HASH_JOIN);
  auto pipeline = make_finishable_pipeline(sink);
  REQUIRE_FALSE(pipeline->is_query_terminal());

  auto handler = std::make_shared<completion_handler>();
  pipeline->set_completion_handler(handler);
  auto awaitable = handler->get_awaitable();

  pipeline->update_pipeline_status(false);

  REQUIRE(pipeline->is_pipeline_finished());
  REQUIRE_FALSE(handler->is_completed());
  REQUIRE(awaitable.wait_for(50ms) == std::future_status::timeout);
}

TEST_CASE("A pipeline left over from a finished query cannot signal the next one",
          "[pipeline][completion][issue-1486]")
{
  // Dropping the scheduler-owned handler models retirement at the next query.
  auto sink     = make_sink(SiriusPhysicalOperatorType::RESULT_COLLECTOR);
  auto pipeline = make_finishable_pipeline(sink);

  auto handler = std::make_shared<completion_handler>();
  pipeline->set_completion_handler(handler);
  handler.reset();

  REQUIRE_NOTHROW(pipeline->update_pipeline_status(false));
  REQUIRE(pipeline->is_pipeline_finished());
}

namespace {

class waiting_source final : public sirius_physical_operator {
 public:
  explicit waiting_source(bool return_input)
    : sirius_physical_operator(SiriusPhysicalOperatorType::PROJECTION, {}, 0),
      return_input_(return_input),
      release_(release.get_future())
  {
  }

  sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }

  std::optional<sirius::op::task_creation_hint> get_next_task_hint() override
  {
    return sirius::op::task_creation_hint{sirius::op::TaskCreationHint::READY, this};
  }

  bool all_ports_empty() override { return exhausted.load(); }

  std::unique_ptr<sirius::op::operator_data> get_next_task_input_data() override
  {
    if (claims++ == 0) return std::make_unique<sirius::op::input_free_operator_data>(0);
    // The last input has been claimed, but its task has not been registered yet.
    exhausted = true;
    entered.set_value();
    release_.wait();
    if (return_input_) return std::make_unique<sirius::op::input_free_operator_data>(0);
    return nullptr;
  }

  std::promise<void> entered;
  std::promise<void> release;
  std::atomic<bool> exhausted{false};
  unsigned claims = 0;

 private:
  bool return_input_;
  std::future<void> release_;
};

// Supply the plan state without a SQL frontend; scheduling and task construction stay real.
class registered_creator final : public sirius::creator::task_creator {
 public:
  using task_creator::task_creator;

  void register_pipeline(std::shared_ptr<sirius_pipeline> const& pipeline,
                         std::shared_ptr<completion_handler> const& completion)
  {
    auto state                = get_query_task_global_state(pipeline->get_query_id());
    state->completion_handler = completion;
    auto global               = std::make_shared<sirius::pipeline::gpu_pipeline_task_global_state>(
      pipeline, state->telemetry_context);
    global->set_completion_handler(completion);
    state->global_states.emplace(pipeline->get_source()->get_operator_id(), std::move(global));
    pipeline->set_task_creator(this);
    pipeline->set_completion_handler(completion);
  }
};

}  // namespace

TEST_CASE("Task creation waiting on input allows completion and rechecks closure",
          "[pipeline][completion][task_creation_wait]")
{
  auto const return_input = GENERATE(true, false);
  CAPTURE(return_input);
  auto telemetry = sirius::test::make_test_telemetry_context();
  auto memory    = sirius::test::operator_utils::initialize_memory_manager();
  sirius::exec::query_lifecycle_registry lifecycle;
  sirius::pipeline::task_scheduler scheduler(lifecycle, {.num_threads = 1}, *memory, telemetry);
  waiting_source source(return_input);
  auto sink     = make_sink(SiriusPhysicalOperatorType::RESULT_COLLECTOR);
  auto pipeline = make_finishable_pipeline(sink);
  sirius_pipeline_build_state{}.set_pipeline_source(*pipeline, source);
  pipeline->set_pipeline_id(0);
  auto const query_id = sirius::make_query_id(1);
  pipeline->set_query_id(query_id);
  source.set_pipeline(pipeline);
  source.operator_id = 0;
  auto handler       = std::make_shared<completion_handler>();
  auto finished      = handler->get_awaitable();
  registered_creator creator(lifecycle, {.thread_pool = {.num_threads = 1}}, *memory);
  lifecycle.open_query(query_id);
  creator.register_query(query_id, telemetry);
  creator.set_task_scheduler(scheduler);
  creator.register_pipeline(pipeline, handler);
  auto entered = source.entered.get_future();
  creator.start_thread_pool();
  creator.schedule(&source, query_id);
  auto const claimed = entered.wait_for(5s) == std::future_status::ready;
  std::future<void> completed;
  bool progressed = false;
  bool premature  = false;
  auto first      = scheduler.get_pipeline_task_queue()->try_pop();
  if (claimed && first) {
    // Task destruction reports completion, just as it does after GPU execution.
    // Keep the scheduler stopped so the test controls retirement without running kernels.
    completed =
      std::async(std::launch::async, [task = std::move(*first)]() mutable { task.reset(); });
    progressed = completed.wait_for(2s) == std::future_status::ready;
    premature =
      pipeline->is_pipeline_finished() || finished.wait_for(0s) == std::future_status::ready;
  }
  // An independent escape releases the source even with the old deadlocking status lock.
  // Join both sides before assertions, so a regression fails instead of hanging the suite.
  source.release.set_value();
  if (completed.valid()) completed.get();
  if (first) first->reset();
  creator.stop();
  auto completed_count = pipeline->get_tasks_completed();
  auto closed          = pipeline->is_pipeline_finished();
  auto queued          = scheduler.get_pipeline_task_queue()->size();
  scheduler.get_pipeline_task_queue()->drain();
  REQUIRE(claimed);
  REQUIRE(progressed);
  CHECK_FALSE(premature);
  REQUIRE_FALSE(handler->has_error());
  CHECK(source.claims == 2);
  CHECK(queued == (return_input ? 1 : 0));
  CHECK(pipeline->get_tasks_created() == (return_input ? 2 : 1));
  CHECK(completed_count == 1);
  CHECK(closed == !return_input);
  REQUIRE(finished.wait_for(0s) == std::future_status::ready);
  REQUIRE_NOTHROW(finished.get());
}

TEST_CASE("Exhausted LIMIT waits for in-flight tasks without draining its source",
          "[pipeline][completion][unordered_limit_cpu]")
{
  class unfinished_source : public sirius::op::test_physical_operator {
   public:
    unfinished_source() : test_physical_operator(SiriusPhysicalOperatorType::GPU_SCAN, {}, 100) {}
    bool all_ports_empty() override { return false; }
  } source;
  class inline_limit : public sirius::op::test_physical_operator {
   public:
    inline_limit()
      : test_physical_operator(SiriusPhysicalOperatorType::UNORDERED_STREAMING_LIMIT, {}, 1)
    {
    }
    bool is_limit_exhausted() const override { return exhausted; }
    bool exhausted = false;
  } limit;
  auto sink     = make_sink(SiriusPhysicalOperatorType::RESULT_COLLECTOR);
  auto pipeline = make_finishable_pipeline(sink);
  sirius_pipeline_build_state state;
  state.set_pipeline_source(*pipeline, source);
  state.add_pipeline_operator(*pipeline, limit);
  pipeline->mark_task_created();
  pipeline->mark_task_created();
  CHECK_FALSE(pipeline->is_limit_exhausted());
  limit.exhausted = true;
  CHECK(pipeline->is_limit_exhausted());
  pipeline->update_pipeline_status(false);
  CHECK_FALSE(pipeline->is_pipeline_finished());
  pipeline->mark_task_completed();
  pipeline->update_pipeline_status(false);
  CHECK_FALSE(pipeline->is_pipeline_finished());
  pipeline->mark_task_completed();
  pipeline->update_pipeline_status(false);
  CHECK(pipeline->is_pipeline_finished());
  CHECK_FALSE(source.all_ports_empty());
}

namespace {

/// An operator whose finalize fails, as a hash join's does when freeing device memory fails.
class failing_finalize_operator final : public sirius::op::test_physical_operator {
 public:
  explicit failing_finalize_operator(bool hold = false)
    : test_physical_operator(SiriusPhysicalOperatorType::PROJECTION, {}, 0),
      hold_(hold),
      release_(release_promise_.get_future())
  {
    operator_id = 0;
  }

  /// Lets a held finalize continue. Safe to call more than once.
  void release_hold() noexcept
  {
    if (!released_.exchange(true)) { release_promise_.set_value(); }
  }

  std::promise<void> entered;
  std::exception_ptr error = std::make_exception_ptr(std::runtime_error("finalize failed"));
  int calls                = 0;

 protected:
  void on_finalize_operator() override
  {
    ++calls;
    if (hold_) {
      entered.set_value();
      release_.wait();
    }
    std::rethrow_exception(error);
  }

 private:
  bool hold_;
  std::atomic<bool> released_{false};
  std::promise<void> release_promise_;
  std::future<void> release_;
};

/// Releases a held finalize at scope exit. Declare it after the std::async future that runs the
/// finalize, so a failed REQUIRE unblocks the worker before that future's destructor joins it.
struct release_hold_on_exit {
  failing_finalize_operator& op;
  ~release_hold_on_exit() { op.release_hold(); }
};

/// An inline LIMIT that has already claimed its quota.
class exhausted_limit_operator final : public sirius::op::test_physical_operator {
 public:
  exhausted_limit_operator()
    : test_physical_operator(SiriusPhysicalOperatorType::UNORDERED_STREAMING_LIMIT, {}, 1)
  {
  }
  bool is_limit_exhausted() const override { return true; }
};

std::unique_ptr<sirius::pipeline::gpu_pipeline_task> make_task(
  std::shared_ptr<sirius_pipeline> pipeline, std::shared_ptr<completion_handler> handler)
{
  auto global = std::make_shared<sirius::pipeline::gpu_pipeline_task_global_state>(
    std::move(pipeline), sirius::test::make_test_telemetry_context());
  global->set_completion_handler(std::move(handler));
  return std::make_unique<sirius::pipeline::gpu_pipeline_task>(
    1,
    std::vector<cucascade::shared_data_repository*>{},
    std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(nullptr),
    std::move(global));
}

}  // namespace

TEST_CASE("A finalize failure while completing a task fails the query",
          "[pipeline][completion][issue-1625]")
{
  failing_finalize_operator op;
  auto sink     = make_sink(SiriusPhysicalOperatorType::RESULT_COLLECTOR);
  auto pipeline = make_finishable_pipeline(sink);
  sirius_pipeline_build_state{}.add_pipeline_operator(*pipeline, op);

  auto handler = std::make_shared<completion_handler>();
  pipeline->set_completion_handler(handler);
  auto awaitable = handler->get_awaitable();

  // The task destructor is noexcept: an exception leaving it would terminate this binary.
  auto task = make_task(pipeline, handler);
  task.reset();

  REQUIRE(awaitable.wait_for(0s) == std::future_status::ready);
  CHECK_THROWS_WITH(awaitable.get(), "finalize failed");
  CHECK_FALSE(pipeline->is_pipeline_finished());
}

TEST_CASE("A task completing on a pipeline that cannot be evaluated fails the query",
          "[pipeline][completion][issue-1625]")
{
  // No operators and no sink: update_pipeline_status() throws before the pipeline can finish.
  auto pipeline =
    std::make_shared<sirius_pipeline>(sirius::pipeline::pipeline_build_context{nullptr});
  auto handler   = std::make_shared<completion_handler>();
  auto awaitable = handler->get_awaitable();

  auto task = make_task(pipeline, handler);
  task.reset();

  REQUIRE(awaitable.wait_for(0s) == std::future_status::ready);
  CHECK_THROWS(awaitable.get());
  CHECK_FALSE(pipeline->is_pipeline_finished());
}

TEST_CASE("A pipeline whose finalize failed never finishes or signals completion",
          "[pipeline][completion][issue-1625]")
{
  failing_finalize_operator op;
  auto sink     = make_sink(SiriusPhysicalOperatorType::RESULT_COLLECTOR);
  auto pipeline = make_finishable_pipeline(sink);
  sirius_pipeline_build_state{}.add_pipeline_operator(*pipeline, op);

  auto handler = std::make_shared<completion_handler>();
  pipeline->set_completion_handler(handler);

  REQUIRE_THROWS_WITH(pipeline->update_pipeline_status(false), "finalize failed");
  CHECK_FALSE(pipeline->is_pipeline_finished());

  // Later callers must neither finalize again nor complete the query.
  REQUIRE_NOTHROW(pipeline->update_pipeline_status(false));
  CHECK(op.calls == 1);
  CHECK_FALSE(pipeline->is_pipeline_finished());
  CHECK_FALSE(handler->is_completed());
}

TEST_CASE("A pipeline is not finished while its operators are being finalized",
          "[pipeline][completion][issue-1625]")
{
  failing_finalize_operator op(/*hold=*/true);
  auto sink     = make_sink(SiriusPhysicalOperatorType::RESULT_COLLECTOR);
  auto pipeline = make_finishable_pipeline(sink);
  sirius_pipeline_build_state{}.add_pipeline_operator(*pipeline, op);

  auto entered  = op.entered.get_future();
  auto finisher = std::async(std::launch::async, [&] {
    try {
      pipeline->update_pipeline_status(false);
    } catch (...) {
    }
  });
  release_hold_on_exit release{op};
  REQUIRE(entered.wait_for(5s) == std::future_status::ready);
  CHECK_FALSE(pipeline->is_pipeline_finished());

  op.release_hold();
  finisher.get();
  CHECK_FALSE(pipeline->is_pipeline_finished());
}

TEST_CASE("A terminal pipeline cannot complete the query past a failing upstream finalize",
          "[pipeline][completion][issue-1625]")
{
  // upstream -> terminal. The upstream pipeline's last task is being destroyed and its finalize
  // is held; the terminal pipeline has no work left of its own.
  failing_finalize_operator op(/*hold=*/true);
  exhausted_limit_operator limit;
  auto upstream_sink = make_sink(SiriusPhysicalOperatorType::PROJECTION);
  auto upstream      = make_finishable_pipeline(upstream_sink);
  sirius_pipeline_build_state{}.add_pipeline_operator(*upstream, op);
  REQUIRE_FALSE(upstream->is_query_terminal());

  auto terminal_sink  = make_sink(SiriusPhysicalOperatorType::RESULT_COLLECTOR);
  auto terminal       = make_finishable_pipeline(terminal_sink);
  auto input          = std::make_unique<sirius_physical_operator::port>();
  input->type         = sirius::op::MemoryBarrierType::FULL;
  input->repo         = nullptr;
  input->src_pipeline = upstream;
  terminal_sink.add_port("default", std::move(input));

  // An exhausted LIMIT lets the terminal pipeline finish without waiting for the upstream one.
  const bool limit_exhausted = GENERATE(false, true);
  if (limit_exhausted) { sirius_pipeline_build_state{}.add_pipeline_operator(*terminal, limit); }

  auto handler = std::make_shared<completion_handler>();
  terminal->set_completion_handler(handler);
  auto awaitable = handler->get_awaitable();

  auto entered   = op.entered.get_future();
  auto destroyer = std::async(std::launch::async,
                              [task = make_task(upstream, handler)]() mutable { task.reset(); });
  release_hold_on_exit release{op};
  REQUIRE(entered.wait_for(5s) == std::future_status::ready);

  // Another thread now tries to finish the terminal pipeline.
  REQUIRE_NOTHROW(terminal->update_pipeline_status(false));
  const std::vector<std::shared_ptr<sirius_pipeline>> pipelines{upstream, terminal};

  if (!limit_exhausted) {
    CHECK_FALSE(terminal->is_pipeline_finished());
    CHECK(awaitable.wait_for(0s) == std::future_status::timeout);

    op.release_hold();
    destroyer.get();

    REQUIRE(awaitable.wait_for(5s) == std::future_status::ready);
    CHECK_THROWS_WITH(awaitable.get(), "finalize failed");
    REQUIRE_NOTHROW(terminal->update_pipeline_status(false));
    CHECK_FALSE(terminal->is_pipeline_finished());
  } else {
    // Success is delivered while the upstream finalize is still running.
    CHECK(terminal->is_pipeline_finished());
    REQUIRE(awaitable.wait_for(0s) == std::future_status::ready);

    op.release_hold();
    destroyer.get();

    // The task's error report lost to the success; the future cannot carry it.
    CHECK_NOTHROW(awaitable.get());
    CHECK_FALSE(handler->has_error());
  }

  // What the query thread checks after retiring the query's work, before returning success.
  CHECK_FALSE(upstream->is_pipeline_finished());
  CHECK_THROWS_WITH(sirius::pipeline::rethrow_finalize_failure(pipelines), "finalize failed");
}

TEST_CASE("A fatal finalize failure after an earlier query error still fails the runtime",
          "[pipeline][completion][issue-1625]")
{
  failing_finalize_operator op;
  op.error      = std::make_exception_ptr(sirius::fatal_device_error(cudaErrorAssert));
  auto sink     = make_sink(SiriusPhysicalOperatorType::RESULT_COLLECTOR);
  auto pipeline = make_finishable_pipeline(sink);
  sirius_pipeline_build_state{}.add_pipeline_operator(*pipeline, op);

  // As the execution window wires it: the handler's error callback feeds the runtime health.
  sirius::exec::query_lifecycle_registry lifecycle;
  auto handler = std::make_shared<completion_handler>(
    [&](std::exception_ptr error) { lifecycle.report_failure(error); });
  pipeline->set_completion_handler(handler);
  auto awaitable = handler->get_awaitable();
  handler->report_error(std::make_exception_ptr(std::runtime_error("earlier failure")));

  auto task = make_task(pipeline, handler);
  task.reset();

  // The handler keeps its first error, so its callback never sees the device failure.
  CHECK_THROWS_WITH(awaitable.get(), "earlier failure");
  CHECK_FALSE(lifecycle.runtime_failed());

  // What the query thread does after retiring the failed query's work.
  sirius::pipeline::report_finalize_failures({pipeline}, lifecycle, pipeline->get_query_id());
  CHECK(lifecycle.runtime_failed());
}

namespace {

/// An operator whose ports look empty the first time they are checked and then hold work, as a
/// hash join's ports do when one of its tasks queues probe ranges just before it completes.
class work_after_first_check_operator final : public sirius::op::test_physical_operator {
 public:
  work_after_first_check_operator()
    : test_physical_operator(SiriusPhysicalOperatorType::HASH_JOIN, {}, 0)
  {
    operator_id = 0;
  }

  [[nodiscard]] bool all_ports_empty() override { return checks++ == 0 || drained; }

  std::atomic<int> checks{0};
  std::atomic<bool> drained{false};
};

}  // namespace

TEST_CASE("A pipeline does not finish on emptiness seen before work was queued",
          "[pipeline][completion]")
{
  work_after_first_check_operator op;
  auto sink     = make_sink(SiriusPhysicalOperatorType::RESULT_COLLECTOR);
  auto pipeline = make_finishable_pipeline(sink);
  sirius_pipeline_build_state{}.add_pipeline_operator(*pipeline, op);

  // The task counters are balanced throughout, as they are once the queuing task completes.
  pipeline->update_pipeline_status(false);
  CHECK_FALSE(pipeline->is_pipeline_finished());
  CHECK(op.checks >= 2);

  op.drained = true;
  pipeline->update_pipeline_status(false);
  CHECK(pipeline->is_pipeline_finished());
}
