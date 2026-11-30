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
 * @file test_early_probe_activation_races.cpp
 * @brief Early Probe Activation under concurrency: the build PARTITION's pipeline closes through
 * `sirius_pipeline::update_pipeline_status` while other threads ask the join for its hint, finalize
 * it, or close other pipelines.
 *
 * The task creator of these tests answers every request it is posted before `schedule` returns, the
 * earliest a real one could: a Closure Wake posted before its condition is visible is answered too
 * early and shows up as a lost wake.
 */

#include "creator/config.hpp"
#include "creator/task_creator.hpp"
#include "exec/query_lifecycle_registry.hpp"
#include "op/dynamic_filter/dynamic_filter_publisher.hpp"
#include "op/dynamic_filter/dynamic_filter_stats.hpp"
#include "op/early_probe_activation.hpp"
#include "op/sirius_physical_concat.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_partition.hpp"
#include "operator/early_probe_test_utils.hpp"
#include "pipeline/pipeline_build_context.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "query_id.hpp"
#include "sirius_config.hpp"
#include "utils/thread_race_test_utils.hpp"

#include <catch.hpp>
#include <cucascade/data/data_batch.hpp>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace {

namespace op = sirius::op;
using op::activation_verdict;
using op::early_probe_mode;
using op::sirius_physical_operator;
using sirius::creator::task_creator;
using sirius::creator::task_creator_config;
using sirius::pipeline::sirius_pipeline;
using sirius::test::racing_threads;
using sirius::test::early_probe::gpu_fixture;
using sirius::test::early_probe::plan;
using sirius::test::early_probe::plan_publishing_to;
using sirius::test::early_probe::wire_join;

/// Answers every posted request with one `get_next_task_hint()` on the requested operator before
/// `schedule` returns, and counts what the answers named.
class answering_creator final : public task_creator {
 public:
  using task_creator::task_creator;

  void schedule(sirius_physical_operator* request) override
  {
    if (throw_non_standard) { throw 42; }
    if (conditions_visible && !conditions_visible()) { posted_before_visible.fetch_add(1); }
    posted.fetch_add(1);
    if (before_answer) { before_answer(); }
    auto const forbidden = must_not_activate && must_not_activate();
    auto const hint      = request->get_next_task_hint();
    if (hint && hint->producer == probe_producer) {
      named_probe.fetch_add(1);
      if (forbidden) { activated_when_forbidden.fetch_add(1); }
    }
  }

  /// Starts counting afresh for a join whose probe producer is `producer`.
  void reset(sirius_physical_operator* producer)
  {
    probe_producer           = producer;
    posted                   = 0;
    named_probe              = 0;
    posted_before_visible    = 0;
    activated_when_forbidden = 0;
    conditions_visible       = {};
    before_answer            = {};
    must_not_activate        = {};
    throw_non_standard       = false;
  }

  sirius_physical_operator* probe_producer = nullptr;
  /// Whether what the posting closure changed is visible to a reader.
  std::function<bool()> conditions_visible;
  /// Runs between a post and its answer.
  std::function<void()> before_answer;
  /// Whether the join was closed before this request's answer began.
  std::function<bool()> must_not_activate;
  /// Makes `schedule` throw a value that is not a `std::exception`.
  bool throw_non_standard = false;
  std::atomic<int> posted{0};
  std::atomic<int> named_probe{0};
  std::atomic<int> posted_before_visible{0};
  std::atomic<int> activated_when_forbidden{0};
};

/// One open query with its task creator and GPU.
struct query_fixture {
  query_fixture() { lifecycle.open_query(query_id); }

  /// Makes `wire_join` give the joins of `graph` build-layout pipelines that close through
  /// `sirius_pipeline::update_pipeline_status` and post their Closure Wakes to `creator`.
  void adopt(plan& graph)
  {
    graph.closing_pipeline_factory = [this] {
      auto result = std::make_shared<sirius_pipeline>(build_ctx);
      result->set_query_id(query_id);
      result->set_priority(3);
      result->set_task_creator(&creator);
      return result;
    };
  }

  gpu_fixture gpu;
  sirius::query_id_t query_id = sirius::make_query_id(77);
  sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  sirius::exec::query_lifecycle_registry lifecycle;
  answering_creator creator{lifecycle, task_creator_config{}, *gpu.memory_manager};
};

}  // namespace

TEST_CASE(
  "a pipeline closure racing an ordinary request activates the join exactly once and loses no wake",
  "[early_probe][race]")
{
  query_fixture query;
  auto& creator            = query.creator;
  constexpr int iterations = 3000;
  // Who named the probe producer, per timing of the ordinary request.
  std::array<int, 3> ordinary_won{};
  std::array<int, 3> wake_won{};
  int failures = 0;

  for (int iteration = 0; iteration < iterations; ++iteration) {
    op::dynamic_filter_stats stats;
    plan graph;
    query.adopt(graph);
    auto wired = wire_join(graph, graph.scan(), graph.scan());
    op::wire_early_probe_activation(graph.all_pipelines(), query.gpu.spaces(), &stats);
    REQUIRE(wired.join().early_probe_state().armed());
    wired.enter_build_probe();
    REQUIRE(wired.asked_producer() == wired.build_concat);

    creator.reset(wired.probe_concat);
    creator.conditions_visible = [&] {
      return wired.closing_build_layout->is_pipeline_finished() &&
             wired.join().dynamic_filter_session().terminal();
    };

    // 0: at once. 1: between the closure becoming visible and its wake. 2: with or after the wake.
    auto const timing                        = iteration % 3;
    sirius_physical_operator* ordinary_named = nullptr;
    racing_threads race;
    race.add([&] { wired.close_build_layout(iteration % 2 == 0); });
    race.add([&] {
      if (timing == 1) {
        while (!wired.closing_build_layout->is_pipeline_finished()) {}
      } else if (timing == 2) {
        while (creator.posted.load() == 0) {}
      }
      auto const hint = wired.join().get_next_task_hint();
      ordinary_named  = hint ? hint->producer : nullptr;
    });
    race.run();

    auto const ordinary_activated = ordinary_named == wired.probe_concat;
    auto const activations        = creator.named_probe.load() + (ordinary_activated ? 1 : 0);
    (ordinary_activated ? ordinary_won : wake_won)[timing] += 1;
    auto const ok = creator.posted.load() == 1 && creator.posted_before_visible.load() == 0 &&
                    activations == 1 && wired.join().early_probe_state().activated() &&
                    (ordinary_activated || ordinary_named == wired.build_concat) &&
                    stats.early_probe_activations.load() == 1 &&
                    stats.early_probe_activations_closed.load() == 0;
    if (!ok) {
      ++failures;
      UNSCOPED_INFO("iteration " << iteration << " timing " << timing << " posted "
                                 << creator.posted.load() << " posted_before_visible "
                                 << creator.posted_before_visible.load() << " activations "
                                 << activations << " activated "
                                 << wired.join().early_probe_state().activated() << " verdict "
                                 << to_string(wired.join().early_probe_state().last_verdict()));
    }
    // Every later request names the build producer again.
    if (wired.asked_producer() != wired.build_concat) { ++failures; }
  }

  CHECK(failures == 0);
  // Both orders were exercised.
  CHECK(ordinary_won[0] + ordinary_won[1] + ordinary_won[2] > 0);
  CHECK(wake_won[0] + wake_won[1] + wake_won[2] > 0);
}

TEST_CASE(
  "a join that finalizes while its build-layout pipeline closes is never activated afterwards",
  "[early_probe][race]")
{
  // Reachable with a LIMIT above the join: its pipeline finishes while the build side still runs.
  query_fixture query;
  auto& creator            = query.creator;
  constexpr int iterations = 2000;
  int failures             = 0;

  for (int iteration = 0; iteration < iterations; ++iteration) {
    op::dynamic_filter_stats stats;
    plan graph;
    query.adopt(graph);
    auto wired = wire_join(graph, graph.scan(), graph.scan());
    op::wire_early_probe_activation(graph.all_pipelines(), query.gpu.spaces(), &stats);
    wired.enter_build_probe();
    REQUIRE(wired.asked_producer() == wired.build_concat);

    creator.reset(wired.probe_concat);
    std::atomic<bool> finalize_returned{false};
    creator.must_not_activate = [&] { return finalize_returned.load(); };

    racing_threads race;
    race.add([&] { wired.close_build_layout(iteration % 2 == 0); });
    race.add([&] {
      if (iteration % 3 == 1) {
        while (!wired.closing_build_layout->is_pipeline_finished()) {}
      }
      wired.join().finalize_operator();
      finalize_returned.store(true);
    });
    race.run();

    auto const activations = stats.early_probe_activations.load();
    auto const closed      = stats.early_probe_activations_closed.load();
    auto ok                = activations + closed == 1 &&
              static_cast<std::uint64_t>(creator.named_probe.load()) == activations &&
              creator.activated_when_forbidden.load() == 0 &&
              !wired.join().early_probe_state().armed();
    // No request after the finalization activates the join.
    for (int repeat = 0; repeat < 3; ++repeat) {
      static_cast<void>(wired.join().get_next_task_hint());
      ok = ok && stats.early_probe_activations.load() == activations;
    }
    if (!ok) {
      ++failures;
      UNSCOPED_INFO("iteration " << iteration << " activations " << activations << " closed "
                                 << closed << " named " << creator.named_probe.load()
                                 << " when forbidden " << creator.activated_when_forbidden.load());
    }
  }
  CHECK(failures == 0);
}

TEST_CASE(
  "many concurrent requests while the session, a Channel and the build-layout pipelines become "
  "final name the probe producer exactly once",
  "[early_probe][race]")
{
  query_fixture query;
  auto& creator            = query.creator;
  constexpr int iterations = 400;
  constexpr int askers     = 6;
  int failures             = 0;

  for (int iteration = 0; iteration < iterations; ++iteration) {
    op::dynamic_filter_stats stats;
    plan graph;
    query.adopt(graph);
    auto const probe_scan = graph.filter();
    // `other` publishes into the scan that starts this join's probe side.
    auto other      = wire_join(graph,
                           graph.scan(),
                           graph.scan(),
                                {.filter_plan = plan_publishing_to(query.gpu, probe_scan.channel)},
                           early_probe_mode::off);
    auto probe_side = graph.scan(probe_scan);
    auto wired      = wire_join(graph, graph.scan(), probe_side);
    other.join().seal_dynamic_filter_plan();
    op::wire_early_probe_activation(graph.all_pipelines(), query.gpu.spaces(), &stats);
    wired.enter_build_probe();
    REQUIRE(wired.join().early_probe_state().armed());
    REQUIRE(wired.asked_producer() == wired.build_concat);

    creator.reset(wired.probe_concat);
    // Both closures wake `wired`: its own layout, and `other`'s Construction Site. Each wake must
    // find the closure that posted it; the last one finds everything.
    creator.conditions_visible = [&] {
      return wired.closing_build_layout->is_pipeline_finished() ||
             other.closing_build_layout->is_pipeline_finished();
    };
    std::atomic<bool> stop{false};
    std::atomic<int> named{0};
    std::atomic<int> unexpected_answers{0};
    racing_threads race;
    for (int asker = 0; asker < askers; ++asker) {
      race.add([&] {
        auto const ask = [&] {
          auto const hint = wired.join().get_next_task_hint();
          if (hint && hint->producer == wired.probe_concat) {
            named.fetch_add(1);
          } else if (!hint || hint->producer != wired.build_concat) {
            unexpected_answers.fetch_add(1);
          }
        };
        while (!stop.load(std::memory_order_acquire)) {
          ask();
        }
        ask();
      });
    }
    race.add([&] {
      if (iteration % 2 == 0) {
        wired.close_build_layout();
        other.close_build_layout();
      } else {
        other.close_build_layout();
        wired.close_build_layout();
      }
      stop.store(true, std::memory_order_release);
    });
    race.run();

    auto const ok = named.load() + creator.named_probe.load() == 1 &&
                    unexpected_answers.load() == 0 && creator.posted_before_visible.load() == 0 &&
                    wired.join().early_probe_state().activated() &&
                    wired.join().early_probe_state().last_verdict() == activation_verdict::open;
    if (!ok) {
      ++failures;
      UNSCOPED_INFO("iteration " << iteration << " named " << named.load() << " by wake "
                                 << creator.named_probe.load() << " unexpected "
                                 << unexpected_answers.load() << " posted " << creator.posted.load()
                                 << " verdict "
                                 << to_string(wired.join().early_probe_state().last_verdict()));
    }
  }
  CHECK(failures == 0);
}

TEST_CASE("a join that finalizes between a Closure Wake's check and its answer is not activated",
          "[early_probe][race]")
{
  query_fixture query;
  op::dynamic_filter_stats stats;
  plan graph;
  query.adopt(graph);
  auto wired = wire_join(graph, graph.scan(), graph.scan());
  op::wire_early_probe_activation(graph.all_pipelines(), query.gpu.spaces(), &stats);
  wired.enter_build_probe();
  query.creator.reset(wired.probe_concat);
  // The closing pipeline saw the join not finalized and posted; the join finalizes before the
  // request is answered.
  query.creator.before_answer     = [&] { wired.join().finalize_operator(); };
  query.creator.must_not_activate = [] { return true; };

  REQUIRE_NOTHROW(wired.close_build_layout());

  CHECK(query.creator.posted.load() == 1);
  CHECK(query.creator.named_probe.load() == 0);
  CHECK(query.creator.activated_when_forbidden.load() == 0);
  CHECK_FALSE(wired.join().early_probe_state().activated());
  CHECK(stats.early_probe_activations.load() == 0);
  CHECK(stats.early_probe_activations_closed.load() == 1);
}

TEST_CASE(
  "a Closure Wake that is not delivered leaves the join armed for the next ordinary request",
  "[early_probe][race]")
{
  query_fixture query;
  op::dynamic_filter_stats stats;
  plan graph;
  query.adopt(graph);
  auto wired = wire_join(graph, graph.scan(), graph.scan());

  SECTION("the closing pipeline has no task creator")
  {
    wired.closing_build_layout->set_task_creator(nullptr);
    op::wire_early_probe_activation(graph.all_pipelines(), query.gpu.spaces(), &stats);
    wired.enter_build_probe();
    query.creator.reset(wired.probe_concat);

    REQUIRE_NOTHROW(wired.close_build_layout());
  }

  SECTION("the task creator throws a non-standard exception")
  {
    op::wire_early_probe_activation(graph.all_pipelines(), query.gpu.spaces(), &stats);
    wired.enter_build_probe();
    query.creator.reset(wired.probe_concat);
    query.creator.throw_non_standard = true;

    CHECK_NOTHROW(wired.close_build_layout());
    // The closure is spent: a second status update posts no wake.
    query.creator.throw_non_standard = false;
    wired.close_build_layout(false);
  }

  CHECK(wired.closing_build_layout->is_pipeline_finished());
  CHECK(query.creator.posted.load() == 0);
  CHECK(wired.join().early_probe_state().armed());
  CHECK(wired.asked_producer() == wired.probe_concat);
}

TEST_CASE("a hint racing the build PARTITION's deposits never decides on a partial build",
          "[early_probe][race]")
{
  // The GPU has room for the whole build's demand or for one byte less, and the pipeline is seen
  // finished before or after the deposits. A reading of a partial record would admit the join
  // that must be refused.
  auto const exact_room       = GENERATE(false, true);
  auto const finished_early   = GENERATE(false, true);
  constexpr std::size_t count = 48;
  constexpr std::size_t sinks = 4;
  CAPTURE(exact_room, finished_early);

  gpu_fixture gpu;
  plan graph;
  auto wired = wire_join(graph, graph.scan(), graph.scan());
  wired.enter_build_probe();
  wired.route_build_through_partition();

  std::vector<std::shared_ptr<cucascade::data_batch>> batches;
  std::size_t bytes = 0;
  std::size_t rows  = 0;
  for (std::size_t i = 0; i < count; ++i) {
    auto const batch_rows = 1024 + 16 * i;
    batches.push_back(gpu.batch(static_cast<cudf::size_type>(batch_rows)));
    bytes += batches.back()->to_read_only().get_data()->get_uncompressed_data_size_in_bytes();
    rows += batch_rows;
  }
  std::vector<std::unique_ptr<op::operator_data>> inputs;
  for (auto const& batch : batches) {
    inputs.push_back(wired.claim_build_input(batch));
  }
  // Rows of 8 bytes: the hash table is twice the build.
  auto const demand = bytes + rows * sirius::config::BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW;
  op::wire_early_probe_activation(
    graph.all_pipelines(), gpu.spaces(gpu.used() + (exact_room ? demand : demand - 1)), &gpu.stats);
  wired.join().dynamic_filter_session().finalize_input();
  if (finished_early) { wired.build_layout->finished = true; }

  std::atomic<std::size_t> next{0};
  std::atomic<std::size_t> sinks_done{0};
  std::atomic<std::size_t> probe_named{0};
  std::atomic<std::size_t> probe_named_before_last_deposit{0};
  racing_threads race;
  for (std::size_t sink = 0; sink < sinks; ++sink) {
    race.add([&] {
      for (auto i = next.fetch_add(1); i < count; i = next.fetch_add(1)) {
        wired.deposit_build_output(batches[i]);
      }
      if (sinks_done.fetch_add(1) + 1 == sinks && !finished_early) {
        wired.build_layout->finished = true;
      }
    });
  }
  for (std::size_t asker = 0; asker < 2; ++asker) {
    race.add([&] {
      for (std::size_t spin = 0; spin < 200000; ++spin) {
        auto const all_deposited = sinks_done.load() == sinks;
        auto const hint          = wired.join().get_next_task_hint();
        if (hint && hint->producer == wired.probe_concat) {
          probe_named.fetch_add(1);
          if (!all_deposited && sinks_done.load() != sinks) {
            probe_named_before_last_deposit.fetch_add(1);
          }
        }
        if (all_deposited && spin > 1000) { break; }
      }
    });
  }
  race.run();
  (void)wired.join().get_next_task_hint();

  auto const& latch = wired.join().early_probe_state();
  auto const record = wired.tree.build_partition->routing();
  CHECK(record.claimed_inputs == count);
  CHECK(record.routed_inputs == count);
  REQUIRE(record.destinations.size() == 1);
  CHECK(record.destinations.front().bytes == bytes);
  CHECK(record.destinations.front().rows == rows);
  CHECK(latch.activated() == exact_room);
  CHECK(probe_named.load() == (exact_room ? 1u : 0u));
  CHECK_FALSE(latch.armed());
  CHECK(latch.last_verdict() ==
        (exact_room ? activation_verdict::open : activation_verdict::memory_refused));
  CHECK(probe_named_before_last_deposit.load() == 0);
}
