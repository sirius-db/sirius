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
 * @file test_task_creator_query_state.cpp
 * @brief The task_creator holds one state entry per in-flight query.
 *
 * Operator ids restart at 0 for every query, so a globally-keyed task_creator would let one
 * query resolve another's pipeline global state. These cases pin the entry lifecycle: two
 * queries coexist, cleanup targets exactly one, and the paths that run on a failed query
 * (repeated reset, reset of a query that never registered) stay harmless.
 */

#include "catch.hpp"
#include "creator/config.hpp"
#include "creator/task_creator.hpp"
#include "operator/operator_test_utils.hpp"  // IWYU pragma: keep
#include "pipeline/sirius_pipeline_task_states.hpp"
#include "planner/gpu_placement_policy.hpp"
#include "query_id.hpp"
#include "utils/readahead_test_utils.hpp"
#include "utils/telemetry_utils.hpp"

#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using sirius::creator::task_creator;
using sirius::creator::task_creator_config;

class observed_task_creator : public task_creator {
 public:
  using task_creator::task_creator;

  std::optional<int> next_unpreferred_device(sirius::query_id_t query)
  {
    return get_query_task_global_state(query)->confine_device(std::nullopt);
  }

  const sirius::telemetry::telemetry_context& pipeline_telemetry(
    const sirius::planner::query& query)
  {
    auto state     = get_query_task_global_state(query.query_id());
    auto source_id = query.get_scan_operators().front()->get_operator_id();
    return state->global_states.at(source_id)->get_telemetry_context();
  }
};

//! Minimal harness: a task_creator plus the memory manager it requires. No task_scheduler is
//! wired because none of the per-query lifecycle entry points below dispatch tasks.
struct query_state_fixture {
  query_state_fixture()
    : memory_manager(initialize_memory_manager(1)),
      creator(lifecycle, task_creator_config{}, *memory_manager)
  {
  }

  std::shared_ptr<const sirius::telemetry::telemetry_context> telemetry =
    sirius::test::make_test_telemetry_context();
  std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> memory_manager;
  sirius::exec::query_lifecycle_registry lifecycle;
  observed_task_creator creator;
};

const sirius::query_id_t kQueryA = sirius::make_query_id(1);
const sirius::query_id_t kQueryB = sirius::make_query_id(2);

}  // namespace

TEST_CASE("task_creator holds independent state per query", "[task_creator][query_state]")
{
  query_state_fixture f;

  auto second_telemetry = sirius::test::make_test_telemetry_context();
  std::weak_ptr first   = f.telemetry;
  std::weak_ptr second  = second_telemetry;
  f.creator.register_query(kQueryA, std::move(f.telemetry));
  f.creator.register_query(kQueryB, std::move(second_telemetry));
  REQUIRE_THROWS_AS(f.creator.register_query(kQueryA, nullptr), std::invalid_argument);
  REQUIRE_FALSE(first.expired());
  REQUIRE_FALSE(second.expired());

  sirius::test::single_scan_query query_a(kQueryA);
  sirius::test::single_scan_query query_b(kQueryB);
  f.creator.prepare_for_query(query_a.get(),
                              std::make_shared<sirius::pipeline::completion_handler>());
  f.creator.prepare_for_query(query_b.get(),
                              std::make_shared<sirius::pipeline::completion_handler>());
  CHECK(&f.creator.pipeline_telemetry(query_a.get()) == first.lock().get());
  CHECK(&f.creator.pipeline_telemetry(query_b.get()) == second.lock().get());

  f.creator.reset(kQueryA);
  CHECK(first.expired());
  CHECK_FALSE(second.expired());
  f.creator.reset(kQueryB);
  CHECK(second.expired());
}

TEST_CASE("task_creator reset of an unregistered query is a no-op", "[task_creator][query_state]")
{
  query_state_fixture f;
  f.creator.register_query(kQueryA, f.telemetry);

  // Cleanup runs for every execution window, including ones that never bind a query (a
  // pin_table window, or a query that fails before prepare_for_query).
  REQUIRE_NOTHROW(f.creator.reset(sirius::make_query_id(4242)));
  // The miss must not disturb the query that is registered.
  REQUIRE_NOTHROW(f.creator.reset(kQueryA));
}

TEST_CASE("task_creator reset is idempotent for one query", "[task_creator][query_state]")
{
  query_state_fixture f;
  f.creator.register_query(kQueryA, f.telemetry);

  // StandaloneQueryScope::finish() and its noexcept destructor backstop both route to cleanup,
  // so a failed query can reset twice.
  f.creator.reset(kQueryA);
  REQUIRE_NOTHROW(f.creator.reset(kQueryA));
}

TEST_CASE("task_creator discard_pending_tasks targets a single query",
          "[task_creator][query_state]")
{
  query_state_fixture f;
  f.creator.register_query(kQueryA, f.telemetry);
  f.creator.register_query(kQueryB, f.telemetry);

  // Draining one query must not require the other to have queued anything, and an unknown
  // query drains cleanly — the queue stays open for every other producer either way.
  REQUIRE_NOTHROW(f.creator.discard_pending_tasks(kQueryA));
  REQUIRE_NOTHROW(f.creator.discard_pending_tasks(kQueryB));
  REQUIRE_NOTHROW(f.creator.discard_pending_tasks(sirius::make_query_id(99)));

  // Both entries survive a drain: draining pending work is not the same as dropping the query.
  REQUIRE_NOTHROW(f.creator.reset(kQueryA));
  REQUIRE_NOTHROW(f.creator.reset(kQueryB));
}

TEST_CASE("task_creator reset_all drops every query's state", "[task_creator][query_state]")
{
  query_state_fixture f;
  f.creator.register_query(kQueryA, f.telemetry);
  f.creator.register_query(kQueryB, f.telemetry);

  // Teardown path (SiriusContext::release_resources), so that a state a window failed to clean up
  // does not survive into ~task_creator during database destruction.
  REQUIRE_NOTHROW(f.creator.reset_all());
  REQUIRE_NOTHROW(f.creator.reset(kQueryA));
}

TEST_CASE("task_creator reset requires the owner's lifetime barrier", "[task_creator][query_state]")
{
  query_state_fixture f;
  f.lifecycle.open_query(kQueryA);
  f.creator.register_query(kQueryA, f.telemetry);
  REQUIRE_THROWS_AS(f.creator.reset(kQueryA), std::logic_error);
  auto work = f.lifecycle.try_acquire_work(kQueryA);
  f.lifecycle.quiesce_and_wait_for_submissions(kQueryA);
  f.creator.discard_pending_tasks(kQueryA);
  REQUIRE_THROWS_AS(f.creator.reset(kQueryA), std::logic_error);
  work.reset();
  f.lifecycle.wait_for_work(kQueryA);
  REQUIRE_NOTHROW(f.creator.reset(kQueryA));
  f.lifecycle.close(kQueryA);
}

TEST_CASE("task_creator admits a query to the GPUs the other queries do not hold",
          "[task_creator][query_state][gpu_selection]")
{
  using ids               = std::vector<int>;
  auto const least_loaded = sirius::planner::gpu_placement_policy::least_loaded;
  query_state_fixture f;
  // Admission only picks ids from the list it is given; no GPU is touched.
  ids const fleet{0, 1, 2, 3};
  auto const query_c = sirius::make_query_id(3);
  f.creator.register_query(kQueryA, f.telemetry);
  f.creator.register_query(kQueryB, f.telemetry);
  f.creator.register_query(query_c, f.telemetry);

  CHECK(f.creator.admit_gpus(kQueryA, fleet, 2, least_loaded) == ids{0, 1});
  // A registered query that has not been admitted holds nothing.
  CHECK(f.creator.admit_gpus(kQueryB, fleet, 2, least_loaded) == ids{2, 3});
  CHECK(f.creator.get_active_gpu_ids(kQueryA) == ids{0, 1});
  CHECK(f.creator.get_active_gpu_ids(kQueryB) == ids{2, 3});
  // Alternating requests must advance both queries through their own pair.
  for (int i = 0; i < 4; ++i) {
    CHECK(f.creator.next_unpreferred_device(kQueryA) == i % 2);
    CHECK(f.creator.next_unpreferred_device(kQueryB) == 2 + i % 2);
  }
  // Every GPU is held once: the third query shares the first pair.
  CHECK(f.creator.admit_gpus(query_c, fleet, 2, least_loaded) == ids{0, 1});

  // A query stops counting when its state is dropped, and does not count against itself.
  f.creator.reset(kQueryB);
  CHECK(f.creator.admit_gpus(query_c, fleet, 2, least_loaded) == ids{2, 3});
  CHECK(f.creator.get_active_gpu_ids(query_c) == ids{2, 3});

  f.creator.reset(kQueryA);
  f.creator.reset(query_c);
}

TEST_CASE("task_creator admits a query to the whole fleet whatever the other queries hold",
          "[task_creator][query_state][gpu_selection]")
{
  using ids         = std::vector<int>;
  auto const policy = GENERATE(sirius::planner::gpu_placement_policy::prefix,
                               sirius::planner::gpu_placement_policy::least_loaded);
  query_state_fixture f;
  // Device ids need not start at 0 or be contiguous.
  ids const fleet{2, 5, 7};
  f.creator.register_query(kQueryA, f.telemetry);
  f.creator.register_query(kQueryB, f.telemetry);
  REQUIRE(f.creator.admit_gpus(kQueryA, fleet, 1, policy) == ids{2});

  // These sets are taken without counting what the first query holds.
  CHECK(f.creator.admit_gpus(kQueryB, fleet, 3, policy) == fleet);
  CHECK(f.creator.get_active_gpu_ids(kQueryB) == fleet);
  CHECK(f.creator.admit_gpus(kQueryB, fleet, 9, policy) == fleet);
  CHECK(f.creator.get_active_gpu_ids(kQueryB) == fleet);
  CHECK(f.creator.admit_gpus(kQueryB, fleet, 0, policy).empty());
  CHECK(f.creator.get_active_gpu_ids(kQueryB).empty());
  CHECK(f.creator.admit_gpus(kQueryB, ids{}, 2, policy).empty());

  // The next one is not: only `least_loaded` steps past the GPU the first query holds.
  bool const least_loaded = policy == sirius::planner::gpu_placement_policy::least_loaded;
  CHECK(f.creator.admit_gpus(kQueryB, fleet, 1, policy) == (least_loaded ? ids{5} : ids{2}));

  f.creator.reset(kQueryA);
  f.creator.reset(kQueryB);
}

TEST_CASE("task_creator admits every query to the same GPUs under prefix placement",
          "[task_creator][query_state][gpu_selection]")
{
  using ids         = std::vector<int>;
  auto const prefix = sirius::planner::gpu_placement_policy::prefix;
  query_state_fixture f;
  ids const fleet{0, 1, 2, 3};
  f.creator.register_query(kQueryA, f.telemetry);
  f.creator.register_query(kQueryB, f.telemetry);

  CHECK(f.creator.admit_gpus(kQueryA, fleet, 2, prefix) == ids{0, 1});
  CHECK(f.creator.admit_gpus(kQueryB, fleet, 2, prefix) == ids{0, 1});
  // Both queries have just one unpreferred task. Together they use both admitted GPUs.
  CHECK(f.creator.next_unpreferred_device(kQueryA) == 0);
  CHECK(f.creator.next_unpreferred_device(kQueryB) == 1);
  CHECK(f.creator.admit_gpus(kQueryB, fleet, 4, prefix) == fleet);
  CHECK(f.creator.get_active_gpu_ids(kQueryB) == fleet);

  // A plan built outside an execution window has no state: the set is chosen and not recorded.
  auto const unregistered = sirius::make_query_id(4242);
  CHECK(f.creator.admit_gpus(unregistered, fleet, 1, prefix) == ids{0});
  CHECK(f.creator.get_active_gpu_ids(unregistered).empty());

  f.creator.reset(kQueryA);
  f.creator.reset(kQueryB);
}

TEST_CASE("short queries keep rotating after the last query on their GPU set finishes",
          "[task_creator][query_state][gpu_selection]")
{
  query_state_fixture f;
  std::vector<int> const fleet{0, 1, 2, 3};
  auto const policy = GENERATE(sirius::planner::gpu_placement_policy::prefix,
                               sirius::planner::gpu_placement_policy::least_loaded);
  for (unsigned i = 0; i < 4; ++i) {
    auto const query = sirius::make_query_id(i + 1);
    f.creator.register_query(query, f.telemetry);
    REQUIRE(f.creator.admit_gpus(query, fleet, 2, policy) == std::vector<int>{0, 1});
    CHECK(f.creator.next_unpreferred_device(query) == static_cast<int>(i % 2));
    f.creator.reset(query);
  }
}
