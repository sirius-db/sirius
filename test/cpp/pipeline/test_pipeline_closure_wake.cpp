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

/**
 * @file test_pipeline_closure_wake.cpp
 * @brief A finished pipeline requests its Closure Wake targets once, after finalizing its operators
 * and outside its status lock, and a retiring query drops the request.
 */

#include "catch.hpp"
#include "creator/config.hpp"
#include "creator/task_creator.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_operator_type.hpp"
#include "operator/operator_test_utils.hpp"
#include "pipeline/pipeline_build_context.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "query_id.hpp"
#include "utils/test_physical_operator.hpp"
#include "utils/thread_race_test_utils.hpp"

#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

using sirius::creator::task_creator;
using sirius::creator::task_creator_config;
using sirius::op::sirius_physical_operator;
using sirius::pipeline::sirius_pipeline;

/// What one request looked like at the moment the pipeline posted it.
struct observed_request {
  sirius_physical_operator* target = nullptr;
  bool source_finalized            = false;  ///< The closing pipeline's operator was finalized
  bool pipeline_finished           = false;  ///< The closing pipeline reported finished
  bool status_lock_free            = false;  ///< Another thread could take its status lock
};

/// Records requests instead of queueing them, or throws when told to.
class recording_creator final : public task_creator {
 public:
  using task_creator::task_creator;

  /// What `schedule` throws instead of recording the request.
  enum class failure {
    none,
    standard,      ///< A `std::exception`
    non_standard,  ///< A value that is not a `std::exception`
  };

  void schedule(sirius_physical_operator* request) override
  {
    if (fail_with == failure::standard) {
      throw std::runtime_error{"recording_creator: the queue refused the request"};
    }
    if (fail_with == failure::non_standard) { throw 42; }
    observed_request seen{.target = request};
    if (watched != nullptr) {
      seen.source_finalized  = watched_operator->finalized.load();
      seen.pipeline_finished = watched->is_pipeline_finished();
      // finalize_error() takes the status lock; it returns only if this thread does not hold it.
      auto probe = std::async(std::launch::async, [this] { return watched->finalize_error(); });
      seen.status_lock_free = probe.wait_for(std::chrono::seconds{10}) == std::future_status::ready;
    }
    requests.push_back(seen);
  }

  sirius_pipeline* watched                   = nullptr;
  sirius_physical_operator* watched_operator = nullptr;
  failure fail_with                          = failure::none;
  std::vector<observed_request> requests;
};

template <typename Creator>
struct closure_fixture {
  closure_fixture()
    : memory_manager(sirius::test::operator_utils::initialize_memory_manager(1)),
      creator(lifecycle, task_creator_config{}, *memory_manager)
  {
    lifecycle.open_query(query_id);
  }

  /// A one-operator pipeline with no input, which finishes on its first status update.
  struct placed {
    std::unique_ptr<sirius_physical_operator> op;
    std::shared_ptr<sirius_pipeline> pipeline;
  };

  [[nodiscard]] placed place()
  {
    placed result;
    result.op = std::make_unique<sirius::op::test_physical_operator>(
      sirius::op::SiriusPhysicalOperatorType::FILTER,
      duckdb::vector<sirius::logical_type>{},
      /*estimated_cardinality=*/0);
    result.op->operator_id = next_operator_id++;
    result.pipeline        = std::make_shared<sirius_pipeline>(build_ctx);
    sirius::pipeline::sirius_pipeline_build_state build_state;
    build_state.set_pipeline_source(*result.pipeline, *result.op);
    build_state.add_pipeline_operator(*result.pipeline, *result.op);
    build_state.set_pipeline_sink(*result.pipeline, result.op.get(), /*sink_pipeline_count=*/1);
    result.pipeline->set_query_id(query_id);
    result.pipeline->set_priority(3);
    result.pipeline->set_task_creator(&creator);
    result.op->set_pipeline(result.pipeline);
    return result;
  }

  sirius::query_id_t query_id  = sirius::make_query_id(21);
  std::size_t next_operator_id = 0;
  sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> memory_manager;
  sirius::exec::query_lifecycle_registry lifecycle;
  Creator creator;
};

}  // namespace

TEST_CASE("a finished pipeline requests each Closure Wake target once, outside its status lock",
          "[pipeline][closure_wake]")
{
  closure_fixture<recording_creator> f;
  auto closing = f.place();
  auto first   = f.place();
  auto second  = f.place();
  closing.op->request_on_pipeline_close(*first.op);
  closing.op->request_on_pipeline_close(*second.op);
  closing.op->request_on_pipeline_close(*first.op);
  REQUIRE(closing.op->pipeline_close_requests().size() == 2);
  f.creator.watched          = closing.pipeline.get();
  f.creator.watched_operator = closing.op.get();

  // Both callers of update_pipeline_status post the wakes: a task that completes (true) and the
  // task creator's re-evaluation (false).
  auto const original_pipeline = GENERATE(true, false);
  closing.pipeline->update_pipeline_status(original_pipeline);

  REQUIRE(closing.pipeline->is_pipeline_finished());
  REQUIRE(f.creator.requests.size() == 2);
  CHECK(f.creator.requests[0].target == first.op.get());
  CHECK(f.creator.requests[1].target == second.op.get());
  for (auto const& request : f.creator.requests) {
    CHECK(request.source_finalized);
    CHECK(request.pipeline_finished);
    CHECK(request.status_lock_free);
  }

  // The closure is one transition: later status updates post nothing.
  closing.pipeline->update_pipeline_status(false);
  closing.pipeline->update_pipeline_status(true);
  CHECK(f.creator.requests.size() == 2);
}

TEST_CASE("a Closure Wake skips a target that has already finalized", "[pipeline][closure_wake]")
{
  closure_fixture<recording_creator> f;
  auto closing = f.place();
  auto live    = f.place();
  auto done    = f.place();
  closing.op->request_on_pipeline_close(*done.op);
  closing.op->request_on_pipeline_close(*live.op);
  done.pipeline->update_pipeline_status(false);
  REQUIRE(done.op->finalized.load());

  closing.pipeline->update_pipeline_status(false);

  REQUIRE(f.creator.requests.size() == 1);
  CHECK(f.creator.requests.front().target == live.op.get());
}

TEST_CASE("a Closure Wake that cannot be posted does not escape the pipeline's closure",
          "[pipeline][closure_wake]")
{
  closure_fixture<recording_creator> f;
  auto closing = f.place();
  auto target  = f.place();
  closing.op->request_on_pipeline_close(*target.op);
  f.creator.fail_with = recording_creator::failure::standard;

  // The failure is reported to the query (as for a downstream consumer that cannot be scheduled);
  // the pipeline itself still closes.
  REQUIRE_NOTHROW(closing.pipeline->update_pipeline_status(false));

  CHECK(closing.pipeline->is_pipeline_finished());
  CHECK(f.creator.requests.empty());
}

TEST_CASE("a Closure Wake for a retiring query is dropped", "[pipeline][closure_wake]")
{
  closure_fixture<task_creator> f;
  auto closing = f.place();
  auto target  = f.place();
  closing.op->request_on_pipeline_close(*target.op);

  SECTION("an accepting query queues the request, which holds a work lease")
  {
    closing.pipeline->update_pipeline_status(false);
    CHECK(f.lifecycle.activity(f.query_id).work == 1);
    // Drop the queued request before `target` dies: it holds a raw pointer into the plan.
    f.creator.discard_pending_tasks(f.query_id);
    CHECK(f.lifecycle.activity(f.query_id).work == 0);
  }

  SECTION("a quiescing query queues nothing")
  {
    f.lifecycle.quiesce(f.query_id);
    REQUIRE_NOTHROW(closing.pipeline->update_pipeline_status(false));
    CHECK(closing.pipeline->is_pipeline_finished());
    CHECK(f.lifecycle.activity(f.query_id).work == 0);
  }
}

TEST_CASE(
  "a Closure Wake post that throws a non-standard exception leaves the pipeline finished "
  "and its closure spent",
  "[pipeline][closure_wake]")
{
  closure_fixture<recording_creator> f;
  auto closing = f.place();
  auto target  = f.place();
  closing.op->request_on_pipeline_close(*target.op);
  f.creator.fail_with = recording_creator::failure::non_standard;

  CHECK_NOTHROW(closing.pipeline->update_pipeline_status(true));

  CHECK(closing.pipeline->is_pipeline_finished());
  f.creator.fail_with = recording_creator::failure::none;
  closing.pipeline->update_pipeline_status(false);
  CHECK(f.creator.requests.empty());
}

TEST_CASE("a Closure Wake racing the retirement of its query leaves no request queued",
          "[pipeline][closure_wake]")
{
  closure_fixture<task_creator> f;
  constexpr int iterations    = 2000;
  int queued_after_retirement = 0;
  int failures                = 0;

  for (int iteration = 0; iteration < iterations; ++iteration) {
    f.query_id = sirius::make_query_id(1000 + static_cast<std::uint32_t>(iteration));
    f.lifecycle.open_query(f.query_id);
    {
      auto closing = f.place();
      auto target  = f.place();
      closing.op->request_on_pipeline_close(*target.op);

      sirius::test::racing_threads race;
      race.add([&] { closing.pipeline->update_pipeline_status(iteration % 2 == 0); });
      race.add([&] {
        // Every third iteration retires between the closure becoming visible and its wake.
        if (iteration % 3 == 1) {
          while (!closing.pipeline->is_pipeline_finished()) {}
        }
        // As a retiring query does: stop admitting requests, then drop the queued ones.
        f.lifecycle.quiesce_and_wait_for_submissions(f.query_id);
        f.creator.discard_pending_tasks(f.query_id);
      });
      race.run();

      // A request still queued here would outlive `target`, which it points to.
      queued_after_retirement += static_cast<int>(f.lifecycle.activity(f.query_id).work);
      f.creator.discard_pending_tasks(f.query_id);
      auto const activity = f.lifecycle.activity(f.query_id);
      if (activity.work != 0 || activity.submissions != 0 ||
          !closing.pipeline->is_pipeline_finished()) {
        ++failures;
      }
    }
    f.lifecycle.close(f.query_id);
  }
  CHECK(failures == 0);
  CHECK(queued_after_retirement == 0);
}
