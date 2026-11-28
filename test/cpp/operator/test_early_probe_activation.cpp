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
 * @file test_early_probe_activation.cpp
 * @brief Early Probe Activation: the pure decisions, the Started Consumers walk over hand-built
 * plans, and the hint sequence of a real hash join with its PARTITION and CONCAT operators.
 *
 * The plans are wired by hand: every operator is the only member of its pipeline unless a test says
 * otherwise, and a test finishes a pipeline by setting a flag. No task runs; build data is claimed
 * and deposited through the build PARTITION as a task would.
 */

#include "op/dynamic_filter/dynamic_filter_publisher.hpp"
#include "op/dynamic_filter/dynamic_filter_stats.hpp"
#include "op/dynamic_filter/sirius_dynamic_filter.hpp"
#include "op/early_probe_activation.hpp"
#include "op/partition_placement.hpp"
#include "op/sirius_physical_concat.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_partition.hpp"
#include "operator/early_probe_test_utils.hpp"
#include "operator/partitioned_join_test_utils.hpp"
#include "sirius_config.hpp"
#include "utils/log_test_utils.hpp"

#include <catch.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/data/data_repository.hpp>
#include <cucascade/memory/common.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace op = sirius::op;
using op::activation_verdict;
using op::early_probe_activation;
using op::early_probe_mode;
using op::gpu_headroom;
using op::sirius_physical_operator;
using sirius::test::early_probe::consumer;
using sirius::test::early_probe::gpu_fixture;
using sirius::test::early_probe::plan;
using sirius::test::early_probe::plan_publishing_to;
using sirius::test::early_probe::wire_join;
using sirius::test::operator_utils::controllable_pipeline;

[[nodiscard]] std::vector<op::sirius_dynamic_filter_set const*> channels_of(
  std::optional<std::vector<op::started_consumer>> const& started)
{
  REQUIRE(started.has_value());
  std::vector<op::sirius_dynamic_filter_set const*> result;
  for (auto const& entry : *started) {
    result.push_back(entry.channel.get());
  }
  std::ranges::sort(result);
  return result;
}

[[nodiscard]] std::vector<op::sirius_dynamic_filter_set const*> sorted(
  std::vector<op::sirius_dynamic_filter_set const*> channels)
{
  std::ranges::sort(channels);
  return channels;
}

}  // namespace

//===----------------------------------------------------------------------===//
// Pure decisions
//===----------------------------------------------------------------------===//

TEST_CASE("decide_activation opens only when every condition holds", "[early_probe][unit]")
{
  // Every combination of the five facts; the verdict is the first failing one in a fixed order.
  for (unsigned bits = 0; bits < 32; ++bits) {
    op::activation_inputs const inputs{.eligible              = (bits & 1U) != 0,
                                       .build_layout_complete = (bits & 2U) != 0,
                                       .session_terminal      = (bits & 4U) != 0,
                                       .pending_channels      = (bits & 8U) != 0 ? 0U : 3U,
                                       .memory_admitted       = (bits & 16U) != 0};
    auto const expected = !inputs.eligible                ? activation_verdict::ineligible
                          : !inputs.build_layout_complete ? activation_verdict::build_layout_pending
                          : !inputs.session_terminal      ? activation_verdict::session_pending
                          : inputs.pending_channels != 0  ? activation_verdict::channels_pending
                          : !inputs.memory_admitted       ? activation_verdict::memory_refused
                                                          : activation_verdict::open;
    CAPTURE(bits);
    CHECK(op::decide_activation(inputs) == expected);
    CHECK((op::decide_activation(inputs) == activation_verdict::open) == (bits == 31));
  }
  STATIC_REQUIRE(op::decide_activation({}) == activation_verdict::ineligible);
}

TEST_CASE("admits_build_progress keeps every GPU at or below its spill-stop threshold",
          "[early_probe][unit]")
{
  std::array const two_gpus{gpu_headroom{.used_bytes = 10, .stop_threshold_bytes = 60},
                            gpu_headroom{.used_bytes = 40, .stop_threshold_bytes = 60}};

  SECTION("usage plus demand equal to the threshold is admitted")
  {
    CHECK(op::admits_build_progress(two_gpus, std::array<std::size_t, 2>{50, 20}));
  }
  SECTION("one GPU over its threshold refuses the join")
  {
    CHECK_FALSE(op::admits_build_progress(two_gpus, std::array<std::size_t, 2>{50, 21}));
    CHECK_FALSE(op::admits_build_progress(two_gpus, std::array<std::size_t, 2>{51, 0}));
  }
  SECTION("no demand is admitted while usage is at or below the threshold")
  {
    CHECK(op::admits_build_progress(two_gpus, std::array<std::size_t, 2>{0, 0}));
    CHECK(op::admits_build_progress(two_gpus, std::span<std::size_t const>{}));
    std::array const at_threshold{gpu_headroom{.used_bytes = 60, .stop_threshold_bytes = 60}};
    CHECK(op::admits_build_progress(at_threshold, std::array<std::size_t, 1>{0}));
  }
  SECTION("a GPU already above its threshold refuses even without demand")
  {
    std::array const above{gpu_headroom{.used_bytes = 61, .stop_threshold_bytes = 60}};
    CHECK_FALSE(op::admits_build_progress(above, std::array<std::size_t, 1>{0}));
  }
  SECTION("a demand close to the largest size does not wrap around")
  {
    auto const huge = std::numeric_limits<std::size_t>::max();
    CHECK_FALSE(op::admits_build_progress(two_gpus, std::array<std::size_t, 2>{huge, huge}));
    std::array const unbounded{gpu_headroom{.used_bytes = 1, .stop_threshold_bytes = huge}};
    CHECK(op::admits_build_progress(unbounded, std::array<std::size_t, 1>{huge - 1}));
    CHECK_FALSE(op::admits_build_progress(unbounded, std::array<std::size_t, 1>{huge}));
  }
  SECTION("a demand without a GPU to hold it is refused")
  {
    CHECK_FALSE(op::admits_build_progress(two_gpus, std::array<std::size_t, 3>{0, 0, 0}));
    CHECK_FALSE(
      op::admits_build_progress(std::span<gpu_headroom const>{}, std::array<std::size_t, 1>{0}));
  }
  STATIC_REQUIRE(
    op::admits_build_progress(std::array{gpu_headroom{.used_bytes = 1, .stop_threshold_bytes = 4}},
                              std::array<std::size_t, 1>{3}));
}

TEST_CASE("build_partition_demand is the larger of two copies and one copy with its hash table",
          "[early_probe][unit]")
{
  auto const per_row = sirius::config::BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW;

  SECTION("a build narrower than its hash table needs its bytes and the hash table")
  {
    // One 4-byte key per row: five times its bytes.
    CHECK(op::build_partition_demand(400, 100) == 400 + 100 * per_row);
    CHECK(op::build_partition_demand(400, 100) == 2000);
  }
  SECTION("a build as wide as its hash table needs twice its bytes either way")
  {
    CHECK(op::build_partition_demand(100 * per_row, 100) == 200 * per_row);
  }
  SECTION("a build wider than its hash table needs twice its bytes")
  {
    CHECK(op::build_partition_demand(6400, 100) == 12800);
    CHECK(op::build_partition_demand(6400, 0) == 12800);
  }
  SECTION("an empty partition needs nothing") { CHECK(op::build_partition_demand(0, 0) == 0); }
  SECTION("products and sums saturate")
  {
    auto const huge = std::numeric_limits<std::size_t>::max();
    CHECK(op::build_partition_demand(huge, 1) == huge);
    CHECK(op::build_partition_demand(1, huge) == huge);
    CHECK(op::build_partition_demand(huge / 2 + 1, 0) == huge);
  }
}

TEST_CASE("charge_build_partition charges a partition to the GPU that will build it",
          "[early_probe][unit]")
{
  std::array const gpus{0, 1, 2};
  std::array<std::size_t, 3> demand{};

  SECTION("a pinned partition is charged to its GPU alone")
  {
    op::charge_build_partition(demand, gpus, 1, 300);
    CHECK(demand == std::array<std::size_t, 3>{0, 300, 0});
  }
  SECTION("the charges of several partitions add up per GPU")
  {
    op::charge_build_partition(demand, gpus, 1, 300);
    op::charge_build_partition(demand, gpus, 0, 30);
    op::charge_build_partition(demand, gpus, 1, 3);
    CHECK(demand == std::array<std::size_t, 3>{30, 303, 0});
  }
  SECTION("an unpinned partition is charged to every GPU")
  {
    op::charge_build_partition(demand, gpus, std::nullopt, 300);
    CHECK(demand == std::array<std::size_t, 3>{300, 300, 300});
  }
  SECTION("a partition placed on a GPU the query does not use is charged to every GPU")
  {
    op::charge_build_partition(demand, gpus, 7, 3);
    CHECK(demand == std::array<std::size_t, 3>{3, 3, 3});
  }
  SECTION("a partition that needs nothing charges nothing")
  {
    op::charge_build_partition(demand, gpus, 1, 0);
    CHECK(demand == std::array<std::size_t, 3>{0, 0, 0});
  }
  SECTION("sums saturate")
  {
    auto const huge = std::numeric_limits<std::size_t>::max();
    op::charge_build_partition(demand, gpus, 0, huge);
    op::charge_build_partition(demand, gpus, 1, huge - 1);
    op::charge_build_partition(demand, gpus, 1, 5);
    CHECK(demand == std::array<std::size_t, 3>{huge, huge, 0});
  }
}

TEST_CASE("deciding_gpu names the GPU with the least room once its demand is set aside",
          "[early_probe][unit]")
{
  auto const huge = std::numeric_limits<std::size_t>::max();
  std::array const gpus{gpu_headroom{.used_bytes = 10, .stop_threshold_bytes = 100},
                        gpu_headroom{.used_bytes = 40, .stop_threshold_bytes = 100},
                        gpu_headroom{.used_bytes = 20, .stop_threshold_bytes = 60}};
  using demand = std::array<std::size_t, 3>;

  SECTION("without demand it is the GPU closest to its threshold")
  {
    CHECK(op::deciding_gpu(gpus, demand{0, 0, 0}) == 2);
    CHECK(op::deciding_gpu(gpus, std::span<std::size_t const>{}) == 2);
  }
  SECTION("demand moves the decision to the GPU it leaves the least room on")
  {
    CHECK(op::deciding_gpu(gpus, demand{70, 0, 0}) == 0);
    CHECK(op::deciding_gpu(gpus, demand{0, 21, 0}) == 1);
  }
  SECTION("the first of equals decides")
  {
    CHECK(op::deciding_gpu(gpus, demand{50, 20, 0}) == 0);
    CHECK(op::deciding_gpu(gpus, demand{0, 20, 0}) == 1);
  }
  SECTION("among GPUs that cannot hold their demand it is the one furthest over")
  {
    CHECK(op::deciding_gpu(gpus, demand{100, 90, 0}) == 1);
    CHECK(op::deciding_gpu(gpus, demand{huge, 90, 0}) == 0);
    CHECK(op::deciding_gpu(gpus, demand{5, huge, huge}) == 1);
  }
  SECTION("a GPU already above its threshold decides against one with room left")
  {
    std::array const above{gpu_headroom{.used_bytes = 95, .stop_threshold_bytes = 100},
                           gpu_headroom{.used_bytes = 70, .stop_threshold_bytes = 60}};
    CHECK(op::deciding_gpu(above, std::array<std::size_t, 2>{4, 0}) == 1);
  }
  SECTION("no GPU, no decision")
  {
    CHECK(op::deciding_gpu(std::span<gpu_headroom const>{}, demand{1, 2, 3}) == std::nullopt);
  }
  SECTION("the join is admitted exactly when the deciding GPU can hold its demand")
  {
    for (auto const& charged : {demand{0, 0, 0},
                                demand{90, 60, 40},
                                demand{90, 61, 40},
                                demand{91, 0, 0},
                                demand{0, 0, 41},
                                demand{huge, 0, 0},
                                demand{50, 20, 0}}) {
      auto const decider = op::deciding_gpu(gpus, charged);
      REQUIRE(decider.has_value());
      CAPTURE(charged, *decider);
      CHECK(op::admits_build_progress(gpus, charged) ==
            (charged[*decider] <= gpus[*decider].stop_threshold_bytes - gpus[*decider].used_bytes));
    }
  }
}

TEST_CASE("early_probe_mode spellings round-trip", "[early_probe][unit]")
{
  for (auto const mode :
       {early_probe_mode::off, early_probe_mode::filter_joins, early_probe_mode::all_joins}) {
    CHECK(op::parse_early_probe_mode(op::to_string(mode)) == mode);
  }
  CHECK_FALSE(op::parse_early_probe_mode("on").has_value());
  CHECK_FALSE(op::parse_early_probe_mode("").has_value());
}

//===----------------------------------------------------------------------===//
// Started Consumers
//===----------------------------------------------------------------------===//

TEST_CASE("started_consumers lists the Consumers a probe side starts", "[early_probe][unit]")
{
  plan graph;

  SECTION("a linear probe side yields its scan's Channel once")
  {
    auto const scan = graph.filter();
    // The same Consumer is reachable through two operators of one pipeline and through two ports.
    auto& head       = graph.plain();
    auto scan_side   = graph.pipeline({scan.op, &graph.plain()});
    auto probe_layer = graph.pipeline({&head});
    graph.connect(head, "left", scan_side);
    graph.connect(head, "right", scan_side);
    CHECK(channels_of(op::started_consumers(head)) == sorted({scan.channel.get()}));
    auto const started = op::started_consumers(head);
    REQUIRE(started->size() == 1);
    CHECK(started->front().pipeline == scan_side);
  }

  SECTION("a build-first lower join contributes its build side only")
  {
    auto const build_scan  = graph.filter();
    auto const probe_scan  = graph.filter();
    auto const after_lower = graph.filter();
    auto lower             = wire_join(graph, graph.scan(build_scan), graph.scan(probe_scan));
    // A filter operator that follows the lower join in its pipeline runs only once it probes.
    graph.build_state.add_pipeline_operator(*lower.output, *after_lower.op);
    after_lower.op->set_pipeline(lower.output);
    auto& head = graph.plain();
    graph.pipeline({&head});
    graph.connect(head, "default", lower.output);

    CHECK(channels_of(op::started_consumers(head)) == sorted({build_scan.channel.get()}));
  }

  SECTION("a probe-driven lower join contributes both sides and its own pipeline")
  {
    auto const build_scan  = graph.filter();
    auto const probe_scan  = graph.filter();
    auto const after_lower = graph.filter();
    auto lower             = wire_join(graph,
                           graph.scan(build_scan),
                           graph.scan(probe_scan),
                                       {.join_type = duckdb::JoinType::RIGHT});
    REQUIRE_FALSE(lower.join().build_first());
    graph.build_state.add_pipeline_operator(*lower.output, *after_lower.op);
    after_lower.op->set_pipeline(lower.output);
    auto& head = graph.plain();
    graph.pipeline({&head});
    graph.connect(head, "default", lower.output);

    CHECK(channels_of(op::started_consumers(head)) ==
          sorted({build_scan.channel.get(), probe_scan.channel.get(), after_lower.channel.get()}));
  }

  SECTION("a lower join that was never told which side starts first contributes both sides")
  {
    auto const build_scan = graph.filter();
    auto const probe_scan = graph.filter();
    auto lower =
      wire_join(graph, graph.scan(build_scan), graph.scan(probe_scan), {.bind_inputs = false});
    REQUIRE_FALSE(lower.join().build_first());
    auto& head = graph.plain();
    graph.pipeline({&head});
    graph.connect(head, "default", lower.output);

    CHECK(channels_of(op::started_consumers(head)) ==
          sorted({build_scan.channel.get(), probe_scan.channel.get()}));
  }

  SECTION("every input of an operator that is not a build-first hash join is followed")
  {
    auto const first  = graph.filter();
    auto const second = graph.filter();
    auto const third  = graph.filter();
    auto& many_inputs = graph.plain();  // A UNION, nested-loop join, or delim join
    graph.pipeline({&many_inputs});
    graph.connect(many_inputs, "union_0", graph.scan(first));
    graph.connect(many_inputs, "union_1", graph.scan(second));
    graph.connect(many_inputs, "union_2", graph.scan(third));

    CHECK(channels_of(op::started_consumers(many_inputs)) ==
          sorted({first.channel.get(), second.channel.get(), third.channel.get()}));
  }

  SECTION("stacked build-first joins stop at the first one on each probe path")
  {
    auto const upper_build = graph.filter();
    auto const lower_build = graph.filter();
    auto const lower_probe = graph.filter();
    auto lower             = wire_join(graph, graph.scan(lower_build), graph.scan(lower_probe));
    auto upper             = wire_join(graph, graph.scan(upper_build), lower.output);

    auto const started = op::started_consumers(*upper.probe_concat);
    CHECK(channels_of(started) == sorted({lower_build.channel.get()}));
  }

  SECTION("a plan deeper than the walk supports yields no answer")
  {
    auto const deep_scan           = graph.filter();
    auto producer                  = graph.scan(deep_scan);
    sirius_physical_operator* head = nullptr;
    for (int level = 0; level < 300; ++level) {
      head       = &graph.plain();
      auto layer = graph.pipeline({head});
      graph.connect(*head, "default", std::exchange(producer, std::move(layer)));
    }
    CHECK_FALSE(op::started_consumers(*head).has_value());
  }
}

//===----------------------------------------------------------------------===//
// The latch
//===----------------------------------------------------------------------===//

TEST_CASE("early_probe_activation activates at most once and stays closed", "[early_probe]")
{
  gpu_fixture gpu;
  auto layout = std::make_shared<controllable_pipeline>(/*finished_at_start=*/true);
  op::dynamic_filter_publication_session session;
  session.finalize_input();
  op::sirius_physical_partition build_partition(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    0,
    op::partition_spec{{0}});
  auto const wiring = [&] {
    return early_probe_activation::wiring{.join_id         = 7,
                                          .has_filter_plan = false,
                                          .build_layout    = layout,
                                          .build_partition = &build_partition,
                                          .session         = &session,
                                          .started         = {},
                                          .spaces          = gpu.spaces(),
                                          .stats           = &gpu.stats};
  };
  early_probe_activation activation;

  SECTION("an unbound object is ineligible and ignores every call")
  {
    CHECK(activation.last_verdict() == activation_verdict::ineligible);
    CHECK_FALSE(activation.claim(nullptr));
    activation.close();
    CHECK_FALSE(activation.armed());
    CHECK_FALSE(activation.activated());
    CHECK(gpu.stats.early_probe_activations_closed.load() == 0);
  }

  SECTION("a bound object activates on the first claim that finds every condition true")
  {
    activation.bind(wiring());
    CHECK(activation.armed());
    CHECK(activation.last_verdict() == activation_verdict::build_layout_pending);
    layout->finished = false;
    CHECK_FALSE(activation.claim(nullptr));
    CHECK(activation.armed());
    layout->finished = true;
    CHECK(activation.claim(nullptr));
    CHECK(activation.activated());
    CHECK(activation.last_verdict() == activation_verdict::open);
    // Later claims and a close change nothing.
    CHECK_FALSE(activation.claim(nullptr));
    activation.close();
    CHECK(activation.activated());
    CHECK(gpu.stats.early_probe_activations.load() == 1);
    CHECK(gpu.stats.early_probe_activations_closed.load() == 0);
  }

  SECTION("a close before the conditions hold wins for good")
  {
    activation.bind(wiring());
    layout->finished = false;
    CHECK_FALSE(activation.claim(nullptr));
    activation.close();
    activation.close();
    layout->finished = true;
    CHECK_FALSE(activation.claim(nullptr));
    CHECK_FALSE(activation.activated());
    CHECK(activation.last_verdict() == activation_verdict::build_layout_pending);
    CHECK(gpu.stats.early_probe_activations.load() == 0);
    CHECK(gpu.stats.early_probe_activations_closed.load() == 1);
  }
}

//===----------------------------------------------------------------------===//
// The join's hint
//===----------------------------------------------------------------------===//

TEST_CASE("a hash join names its probe producer once Build Layout Completion and its session allow",
          "[early_probe]")
{
  gpu_fixture gpu;
  plan graph;
  auto wired = wire_join(graph, graph.scan(), graph.scan());
  op::wire_early_probe_activation(graph.all_pipelines(), gpu.spaces(), &gpu.stats);
  REQUIRE(wired.join().early_probe_state().armed());
  // The join asks to be requested again when its build PARTITION's pipeline finishes.
  REQUIRE(wired.tree.build_partition->pipeline_close_requests().size() == 1);
  CHECK(wired.tree.build_partition->pipeline_close_requests().front() == &wired.join());
  wired.enter_build_probe();

  SECTION("layout first, then the session")
  {
    CHECK(wired.asked_producer() == wired.build_concat);
    CHECK(wired.join().early_probe_state().last_verdict() ==
          activation_verdict::build_layout_pending);
    wired.build_layout->finished = true;
    CHECK(wired.asked_producer() == wired.build_concat);
    CHECK(wired.join().early_probe_state().last_verdict() == activation_verdict::session_pending);
    wired.join().dynamic_filter_session().finalize_input();
  }
  SECTION("the session first, then the layout")
  {
    wired.join().dynamic_filter_session().finalize_input();
    CHECK(wired.asked_producer() == wired.build_concat);
    CHECK(wired.join().early_probe_state().last_verdict() ==
          activation_verdict::build_layout_pending);
    wired.build_layout->finished = true;
  }

  // The first request after both hold names the probe producer; every later one names the build
  // producer again, as without Early Probe Activation, so the build is never left unrequested.
  CHECK(wired.asked_producer() == wired.probe_concat);
  CHECK(wired.join().early_probe_state().activated());
  CHECK(wired.asked_producer() == wired.build_concat);
  CHECK(wired.asked_producer() == wired.build_concat);
  CHECK(gpu.stats.early_probe_activations.load() == 1);
  CHECK(gpu.stats.early_probe_activations_closed.load() == 0);
}

TEST_CASE("a pending Producer on a Started Consumer's Channel holds the join until it is Terminal",
          "[early_probe]")
{
  gpu_fixture gpu;
  plan graph;
  auto const probe_scan = graph.filter();
  // `other` publishes into the scan this join's probe side starts; it sits elsewhere in the plan.
  auto other      = wire_join(graph,
                         graph.scan(),
                         graph.scan(),
                              {.filter_plan = plan_publishing_to(gpu, probe_scan.channel)});
  auto probe_side = graph.scan(probe_scan);
  auto wired      = wire_join(graph, graph.scan(), probe_side);
  other.join().seal_dynamic_filter_plan();
  op::wire_early_probe_activation(graph.all_pipelines(), gpu.spaces(), &gpu.stats);
  wired.enter_build_probe();

  // The other join's Construction Site asks this join again when its pipeline finishes.
  auto const wakes = other.tree.build_partition->pipeline_close_requests();
  CHECK(std::ranges::find(wakes, static_cast<sirius_physical_operator*>(&wired.join())) !=
        wakes.end());

  wired.complete_build_layout();
  CHECK(wired.asked_producer() == wired.build_concat);
  CHECK(wired.join().early_probe_state().last_verdict() == activation_verdict::channels_pending);

  SECTION("the other Producer becomes Terminal without a filter")
  {
    other.complete_build_layout();
    CHECK(wired.asked_producer() == wired.probe_concat);
  }
  SECTION("the scan's pipeline finishes first, so its Channel no longer matters")
  {
    probe_side->finished = true;
    CHECK(wired.asked_producer() == wired.probe_concat);
  }
  SECTION("the build is deposited first, so Ordinary Probe Activation takes over")
  {
    wired.deposited_build->add_data_batch(gpu.batch(8), 0);
    CHECK(wired.asked_producer() == wired.probe_concat);
    CHECK_FALSE(wired.join().early_probe_state().activated());
    CHECK_FALSE(wired.join().early_probe_state().armed());
    CHECK(gpu.stats.early_probe_activations_closed.load() == 1);
    other.complete_build_layout();
    CHECK(gpu.stats.early_probe_activations.load() == 0);
  }
}

TEST_CASE("a Producer in the join's own probe subtree does not hold it", "[early_probe]")
{
  gpu_fixture gpu;
  plan graph;
  auto const lower_probe_scan = graph.filter();
  // The lower join publishes into a scan on its own probe side, and will do so only after the
  // upper join has started its probe side: waiting for it would wait forever.
  auto lower = wire_join(graph,
                         graph.scan(),
                         graph.scan(lower_probe_scan),
                         {.filter_plan = plan_publishing_to(gpu, lower_probe_scan.channel)});
  auto upper = wire_join(graph, graph.scan(), lower.output);
  lower.join().seal_dynamic_filter_plan();
  op::wire_early_probe_activation(graph.all_pipelines(), gpu.spaces(), &gpu.stats);
  upper.enter_build_probe();
  CHECK(upper.join().early_probe_state().started().empty());
  CHECK(lower.tree.build_partition->pipeline_close_requests().size() == 1);

  upper.complete_build_layout();
  REQUIRE_FALSE(lower_probe_scan.channel->terminal());
  CHECK(upper.asked_producer() == upper.probe_concat);
}

TEST_CASE("a join whose session ended without a filter is still activated early", "[early_probe]")
{
  gpu_fixture gpu;
  plan graph;
  auto const target = graph.filter();
  auto wired        = wire_join(graph,
                         graph.scan(),
                         graph.scan(target),
                                {.filter_plan = plan_publishing_to(gpu, target.channel)});
  wired.join().seal_dynamic_filter_plan();
  op::wire_early_probe_activation(graph.all_pipelines(), gpu.spaces(), &gpu.stats);
  wired.enter_build_probe();
  auto& session = wired.join().dynamic_filter_session();

  SECTION("a declined build") { session.decline(op::construction_decline::INPUT_SHAPE); }
  SECTION("a cancelled publication") { session.cancel(); }
  SECTION("an empty attempt") {}

  wired.complete_build_layout();
  CHECK(wired.asked_producer() == wired.probe_concat);
  CHECK(target.channel->terminal());
  CHECK_FALSE(target.channel->has_filters());
}

TEST_CASE("the mode decides which joins are armed", "[early_probe]")
{
  gpu_fixture gpu;
  plan graph;
  auto const target = graph.filter();

  SECTION("filter_joins arms a join with a Publication Plan and leaves the others alone")
  {
    auto with_plan = wire_join(graph,
                               graph.scan(),
                               graph.scan(target),
                               {.filter_plan = plan_publishing_to(gpu, target.channel)},
                               early_probe_mode::filter_joins);
    auto without_plan =
      wire_join(graph, graph.scan(), graph.scan(), {}, early_probe_mode::filter_joins);
    op::wire_early_probe_activation(graph.all_pipelines(), gpu.spaces(), &gpu.stats);
    CHECK(with_plan.join().early_probe_state().armed());
    CHECK_FALSE(without_plan.join().early_probe_state().armed());
    CHECK(without_plan.join().early_probe_state().last_verdict() == activation_verdict::ineligible);
    CHECK(without_plan.tree.build_partition->pipeline_close_requests().empty());

    without_plan.enter_build_probe();
    without_plan.complete_build_layout();
    CHECK(without_plan.asked_producer() == without_plan.build_concat);
    CHECK(without_plan.asked_producer() == without_plan.build_concat);
  }

  SECTION("off arms nothing and registers no Closure Wake")
  {
    auto wired = wire_join(graph,
                           graph.scan(),
                           graph.scan(target),
                           {.filter_plan = plan_publishing_to(gpu, target.channel)},
                           early_probe_mode::off);
    op::wire_early_probe_activation(graph.all_pipelines(), gpu.spaces(), &gpu.stats);
    CHECK_FALSE(wired.join().early_probe_state().armed());
    CHECK(wired.tree.build_partition->pipeline_close_requests().empty());
    wired.enter_build_probe();
    wired.complete_build_layout();
    CHECK(wired.asked_producer() == wired.build_concat);
    CHECK(gpu.stats.early_probe_activations.load() == 0);
    CHECK(gpu.stats.early_probe_activations_closed.load() == 0);
  }
}

TEST_CASE("join shapes outside Early Probe Activation are never armed", "[early_probe]")
{
  gpu_fixture gpu;
  plan graph;
  auto const join_type = GENERATE(duckdb::JoinType::MARK,
                                  duckdb::JoinType::RIGHT,
                                  duckdb::JoinType::RIGHT_SEMI,
                                  duckdb::JoinType::RIGHT_ANTI);
  auto wired           = wire_join(graph, graph.scan(), graph.scan(), {.join_type = join_type});
  op::wire_early_probe_activation(graph.all_pipelines(), gpu.spaces(), &gpu.stats);
  CHECK_FALSE(wired.join().early_probe_state().armed());
  CHECK(wired.tree.build_partition->pipeline_close_requests().empty());
}

TEST_CASE("an armed join that never waits for a build is closed, not activated", "[early_probe]")
{
  gpu_fixture gpu;
  plan graph;
  auto wired = wire_join(graph, graph.scan(), graph.scan());
  op::wire_early_probe_activation(graph.all_pipelines(), gpu.spaces(), &gpu.stats);

  SECTION("an empty build never negotiates BUILD_PROBE, so the hint never asks")
  {
    wired.complete_build_layout();
    wired.build_delivery->finished = true;
    // STANDARD mode with a finished, empty build: the probe producer is named the ordinary way.
    CHECK(wired.asked_producer() == wired.probe_concat);
    CHECK(wired.join().early_probe_state().armed());
    wired.join().finalize_operator();
    CHECK_FALSE(wired.join().early_probe_state().armed());
    CHECK_FALSE(wired.join().early_probe_state().activated());
  }

  SECTION("a probe side that has already finished is not named again")
  {
    wired.enter_build_probe();
    wired.complete_build_layout();
    wired.probe_delivery->finished = true;
    CHECK(wired.asked_producer() == wired.build_concat);
    CHECK(wired.join().early_probe_state().armed());
  }

  CHECK(gpu.stats.early_probe_activations.load() == 0);
}

TEST_CASE("Memory Admission sets aside what the routed build needs until its hash table is built",
          "[early_probe]")
{
  /// One 4-byte key per row, one 8-byte key per row, 32 bytes per row: the hash table is larger
  /// than, twice, and smaller than the build.
  struct shape {
    cudf::type_id type;
    int column_count;
    std::size_t bytes_per_row;
  };
  auto const build           = GENERATE(shape{cudf::type_id::INT32, 1, 4},
                              shape{cudf::type_id::INT64, 1, 8},
                              shape{cudf::type_id::INT64, 4, 32});
  constexpr std::size_t rows = std::size_t{1} << 16;
  CAPTURE(build.bytes_per_row);

  gpu_fixture gpu;
  plan graph;
  auto wired           = wire_join(graph, graph.scan(), graph.scan());
  auto const new_batch = [&] {
    return gpu.batch(static_cast<cudf::size_type>(rows), build.type, build.column_count);
  };
  auto const batch = new_batch();
  auto const bytes = batch->to_read_only().get_data()->get_uncompressed_data_size_in_bytes();
  REQUIRE(bytes == rows * build.bytes_per_row);
  // Two copies while the build is concatenated, then one copy and the hash table.
  auto const demand =
    std::max(2 * bytes, bytes + rows * sirius::config::BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW);
  auto const& latch = wired.join().early_probe_state();
  wired.enter_build_probe();
  wired.route_build_through_partition();

  /// Arms the join with spilling configured to stop `room` bytes above the usage of this moment,
  /// then asks its hint.
  auto const asked_with_room = [&](std::size_t room) {
    op::wire_early_probe_activation(
      graph.all_pipelines(), gpu.spaces(gpu.used() + room), &gpu.stats);
    return wired.asked_producer();
  };

  SECTION("the verdict turns at exactly that demand, whatever became of the batch since")
  {
    enum class fate {
      waits_for_its_concat,
      claimed_by_its_concat,
      moved_to_host,
      held_by_a_writer
    };
    auto const became   = GENERATE(fate::waits_for_its_concat,
                                 fate::claimed_by_its_concat,
                                 fate::moved_to_host,
                                 fate::held_by_a_writer);
    auto const admitted = GENERATE(true, false);
    CAPTURE(static_cast<int>(became), admitted);
    wired.route_build_batch(batch);
    wired.complete_build_layout();

    std::unique_ptr<op::operator_data> concat_input;
    std::optional<cucascade::mutable_data_batch> writer;
    switch (became) {
      case fate::waits_for_its_concat: REQUIRE(wired.pending_build->total_size() == 1); break;
      case fate::claimed_by_its_concat:
        concat_input = wired.build_concat->get_next_task_input_data();
        REQUIRE(concat_input != nullptr);
        REQUIRE(wired.pending_build->total_size() == 0);
        break;
      case fate::moved_to_host:
        gpu.move_to_host(*batch);
        REQUIRE(batch->to_read_only().get_memory_space()->get_tier() ==
                cucascade::memory::Tier::HOST);
        break;
      case fate::held_by_a_writer: writer.emplace(batch->to_mutable()); break;
    }

    auto const asked = asked_with_room(admitted ? demand : demand - 1);
    CHECK(asked == (admitted ? static_cast<sirius_physical_operator*>(wired.probe_concat)
                             : wired.build_concat));
    CHECK(latch.last_verdict() ==
          (admitted ? activation_verdict::open : activation_verdict::memory_refused));
    CHECK(latch.activated() == admitted);
    // One reading decides either way.
    CHECK_FALSE(latch.armed());
  }

  SECTION("the bytes and rows of every routed batch add up")
  {
    auto const admitted = GENERATE(true, false);
    wired.route_build_batch(batch);
    wired.route_build_batch(new_batch());
    wired.complete_build_layout();
    asked_with_room(admitted ? 2 * demand : 2 * demand - 1);
    CHECK(latch.activated() == admitted);
  }

  SECTION("an output that could not be deposited is never taken for an empty build")
  {
    auto const input = wired.claim_build_input(batch);
    CHECK_THROWS_AS(wired.deposit_build_output(nullptr), std::invalid_argument);
    wired.complete_build_layout();

    // Room for the whole GPU.
    op::wire_early_probe_activation(
      graph.all_pipelines(), gpu.spaces(gpu_fixture::capacity), &gpu.stats);
    CHECK(wired.asked_producer() == wired.build_concat);
    CHECK(latch.last_verdict() == activation_verdict::build_layout_pending);
    CHECK_FALSE(latch.activated());
  }

  SECTION("a finished pipeline with a claimed input that was never routed is not a complete layout")
  {
    // What a failed query leaves behind: its task counts as completed without having deposited.
    wired.route_build_batch(batch);
    auto const abandoned = wired.claim_build_input(new_batch());
    wired.complete_build_layout();

    op::wire_early_probe_activation(
      graph.all_pipelines(), gpu.spaces(gpu_fixture::capacity), &gpu.stats);
    CHECK(wired.asked_producer() == wired.build_concat);
    CHECK(wired.asked_producer() == wired.build_concat);
    CHECK(latch.last_verdict() == activation_verdict::build_layout_pending);
    CHECK(latch.armed());
    CHECK(gpu.stats.early_probe_activations.load() == 0);

    wired.join().finalize_operator();
    CHECK_FALSE(latch.armed());
    CHECK_FALSE(latch.activated());
    CHECK(latch.last_verdict() == activation_verdict::build_layout_pending);
  }

  SECTION("a build that claimed and routed nothing has no demand")
  {
    wired.complete_build_layout();
    CHECK(asked_with_room(0) == wired.probe_concat);
    CHECK(latch.activated());
  }

  SECTION("a refusal is final: memory freed later does not activate the join early")
  {
    wired.route_build_batch(batch);
    wired.complete_build_layout();
    CHECK(asked_with_room(demand - 1) == wired.build_concat);
    REQUIRE(latch.last_verdict() == activation_verdict::memory_refused);

    // Asked afresh with this much room, the join would be admitted.
    gpu.move_to_host(*batch);
    REQUIRE(gpu.used() + demand <= gpu_fixture::capacity);
    CHECK(wired.asked_producer() == wired.build_concat);
    CHECK(wired.asked_producer() == wired.build_concat);
    CHECK_FALSE(latch.activated());

    // Ordinary Probe Activation follows at the deposit.
    wired.deposited_build->add_data_batch(batch, 0);
    CHECK(wired.asked_producer() == wired.probe_concat);
    CHECK_FALSE(latch.activated());
    CHECK(gpu.stats.early_probe_activations.load() == 0);
    CHECK(gpu.stats.early_probe_activations_closed.load() == 1);
  }

  SECTION("without a GPU to measure, Memory Admission cannot be shown")
  {
    wired.complete_build_layout();
    op::wire_early_probe_activation(graph.all_pipelines(), {}, &gpu.stats);
    CHECK(wired.asked_producer() == wired.build_concat);
    CHECK(latch.last_verdict() == activation_verdict::memory_refused);
  }
}

TEST_CASE("the [early_probe] line reports the Memory Admission reading of the deciding GPU",
          "[early_probe]")
{
  gpu_fixture gpu;
  plan graph;
  auto wired       = wire_join(graph, graph.scan(), graph.scan());
  auto const batch = gpu.batch(1 << 24);  // 128 MiB resident on the GPU
  auto const bytes = batch->to_read_only().get_data()->get_uncompressed_data_size_in_bytes();
  // Rows of 8 bytes: the hash table is twice the build.
  auto const demand =
    bytes + (std::size_t{1} << 24) * sirius::config::BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW;
  wired.enter_build_probe();
  wired.route_build_through_partition();
  constexpr double gib = 1024.0 * 1024.0 * 1024.0;

  /// The one `[early_probe]` line logged while `act` runs.
  auto const line_of = [](auto&& act) {
    sirius::test::scoped_recording_log_sink log{"info"};
    act();
    std::vector<std::string> lines;
    for (auto const& record : log.records()) {
      if (record.message.starts_with("[early_probe] join ")) { lines.push_back(record.message); }
    }
    REQUIRE(lines.size() == 1);
    return lines.front();
  };
  auto const reading = [](int gpu_id, double demand_gib, double headroom_gib) {
    return std::format(
      " gpu={} demand_gib={:.3f} headroom_gib={:.3f}", gpu_id, demand_gib, headroom_gib);
  };

  SECTION("a refusal shows a demand above the room left on that GPU")
  {
    wired.route_build_batch(batch);
    wired.complete_build_layout();
    auto const line = line_of([&] {
      op::wire_early_probe_activation(
        graph.all_pipelines(), gpu.spaces(gpu.used() + 2 * bytes), &gpu.stats);
      CHECK(wired.asked_producer() == wired.build_concat);
    });
    CHECK_THAT(line, Catch::Matchers::ContainsSubstring("closed verdict=memory_refused"));
    CHECK_THAT(line, Catch::Matchers::EndsWith(reading(0, demand / gib, 2 * bytes / gib)));
  }

  SECTION("an activation shows a demand within that room")
  {
    wired.route_build_batch(batch);
    wired.complete_build_layout();
    auto const line = line_of([&] {
      op::wire_early_probe_activation(
        graph.all_pipelines(), gpu.spaces(gpu.used() + demand), &gpu.stats);
      CHECK(wired.asked_producer() == wired.probe_concat);
    });
    CHECK_THAT(line, Catch::Matchers::ContainsSubstring("activated verdict=open"));
    CHECK_THAT(line, Catch::Matchers::EndsWith(reading(0, demand / gib, demand / gib)));
  }

  SECTION("a GPU above its spill-stop threshold shows negative room")
  {
    wired.complete_build_layout();
    auto const line = line_of([&] {
      op::wire_early_probe_activation(
        graph.all_pipelines(), gpu.spaces(gpu.used() - bytes), &gpu.stats);
      CHECK(wired.asked_producer() == wired.build_concat);
    });
    CHECK_THAT(line, Catch::Matchers::ContainsSubstring("closed verdict=memory_refused"));
    CHECK_THAT(line, Catch::Matchers::EndsWith(reading(0, 0.0, -(bytes / gib))));
  }

  SECTION("a join closed before Memory Admission was read names no GPU")
  {
    auto const line = line_of([&] {
      op::wire_early_probe_activation(graph.all_pipelines(), gpu.spaces(), &gpu.stats);
      CHECK(wired.asked_producer() == wired.build_concat);
      wired.join().finalize_operator();
    });
    CHECK_THAT(line, Catch::Matchers::ContainsSubstring("closed verdict=build_layout_pending"));
    CHECK_THAT(line, Catch::Matchers::EndsWith(reading(-1, 0.0, 0.0)));
  }
}

TEST_CASE("memory_admission_spaces lists every GPU of the query or none", "[early_probe]")
{
  gpu_fixture gpu;
  auto const device = gpu.space->get_device_id();
  std::array<cucascade::memory::memory_space const*, 1> const gpu_spaces{gpu.space};
  cucascade::memory::gpu_memory_space_config configured;
  configured.device_id               = device;
  configured.memory_capacity         = gpu_fixture::capacity;
  configured.downgrade_stop_fraction = 0.5;
  std::vector<cucascade::memory::memory_space_config> const configs{
    cucascade::memory::host_memory_space_config{}, configured};

  SECTION("a GPU takes its capacity and spill-stop usage from its configuration")
  {
    auto const spaces = op::memory_admission_spaces(gpu_spaces, configs, std::array{device});
    REQUIRE(spaces.size() == 1);
    CHECK(spaces[0].space == gpu.space);
    CHECK(spaces[0].capacity_bytes == gpu_fixture::capacity);
    CHECK(spaces[0].stop_threshold_bytes == gpu_fixture::capacity / 2);
  }
  SECTION("a query on no GPU has none")
  {
    CHECK(op::memory_admission_spaces(gpu_spaces, configs, std::span<int const>{}).empty());
  }
  SECTION("one GPU without a memory space leaves no GPU, not the others")
  {
    CHECK(op::memory_admission_spaces(gpu_spaces, configs, std::array{device, device + 1}).empty());
  }
  SECTION("one GPU without a configuration leaves no GPU")
  {
    std::vector<cucascade::memory::memory_space_config> const host_only{
      cucascade::memory::host_memory_space_config{}};
    CHECK(op::memory_admission_spaces(gpu_spaces, host_only, std::array{device}).empty());
  }
}
