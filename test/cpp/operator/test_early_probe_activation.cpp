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
 * plans, and the latch.
 *
 * The plans are wired by hand: every operator is the only member of its pipeline unless a test says
 * otherwise, and a test finishes a pipeline by setting a flag. No task runs.
 */

#include "data/data_batch_utils.hpp"
#include "op/dynamic_filter/dynamic_filter_publisher.hpp"
#include "op/dynamic_filter/dynamic_filter_stats.hpp"
#include "op/dynamic_filter/sirius_dynamic_filter.hpp"
#include "op/early_probe_activation.hpp"
#include "op/partition_placement.hpp"
#include "op/scan/dynamic_filter_merge.hpp"
#include "op/scan/sirius_physical_dynamic_filter.hpp"
#include "op/sirius_physical_concat.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_partition.hpp"
#include "operator/operator_test_utils.hpp"
#include "operator/partitioned_join_test_utils.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "utils/test_physical_operator.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/table/table.hpp>

#include <catch.hpp>
#include <cucascade/data/data_repository.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace op = sirius::op;
using op::activation_verdict;
using op::early_probe_activation;
using op::early_probe_mode;
using op::gpu_headroom;
using op::sirius_physical_operator;
using sirius::test::operator_utils::controllable_pipeline;
using sirius::test::operator_utils::make_partitioned_join;
using sirius::test::operator_utils::partitioned_join;

//===----------------------------------------------------------------------===//
// Hand-built plans
//===----------------------------------------------------------------------===//

/// A filter operator and the Channel it reads, standing for a scan with a dynamic filter.
struct consumer {
  std::shared_ptr<op::sirius_dynamic_filter_set> channel;
  sirius_physical_operator* op = nullptr;
};

/// Owns the operators, pipelines and repositories of one hand-built plan.
struct plan {
  /// A pipeline of `members`, first operator first; not finished.
  std::shared_ptr<controllable_pipeline> pipeline(std::vector<sirius_physical_operator*> members)
  {
    auto result = std::make_shared<controllable_pipeline>(/*finished_at_start=*/false);
    for (auto* member : members) {
      build_state.add_pipeline_operator(*result, *member);
      member->set_pipeline(result);
    }
    pipelines.push_back(result);
    return result;
  }

  /// Feeds `producer`'s output into `port_id` of `target`.
  cucascade::shared_data_repository* connect(sirius_physical_operator& target,
                                             std::string_view port_id,
                                             std::shared_ptr<controllable_pipeline> producer)
  {
    repositories.push_back(std::make_unique<cucascade::shared_data_repository>());
    auto port           = std::make_unique<sirius_physical_operator::port>();
    port->type          = op::MemoryBarrierType::FULL;
    port->repo          = repositories.back().get();
    port->src_pipeline  = std::move(producer);
    port->dest_pipeline = target.get_pipeline();
    target.add_port(port_id, std::move(port));
    return repositories.back().get();
  }

  /// An operator that reads no Channel.
  sirius_physical_operator& plain()
  {
    owned.push_back(duckdb::make_uniq<op::test_physical_operator>(
      op::SiriusPhysicalOperatorType::PROJECTION, duckdb::vector<sirius::logical_type>{}, 0));
    return *owned.back();
  }

  /// A filter operator reading a new Channel.
  consumer filter()
  {
    consumer result;
    result.channel = std::make_shared<op::sirius_dynamic_filter_set>();
    owned.push_back(duckdb::make_uniq<op::scan::sirius_physical_dynamic_filter>(
      duckdb::vector<sirius::logical_type>{},
      0,
      op::scan::make_dynamic_filter_consumer(
        result.channel,
        op::scan::dynamic_filter_apply_mode::MEMBERSHIP_MASKS_ONLY,
        /*keep_threshold=*/1.0,
        /*decode_bindings=*/{},
        /*stats=*/nullptr)));
    result.op = owned.back().get();
    return result;
  }

  /// A one-operator pipeline reading `source`'s Channel: the scan side of a join input.
  std::shared_ptr<controllable_pipeline> scan(consumer const& source)
  {
    return pipeline({source.op});
  }

  /// A one-operator pipeline reading no Channel.
  std::shared_ptr<controllable_pipeline> scan() { return pipeline({&plain()}); }

  [[nodiscard]] std::vector<std::shared_ptr<sirius::pipeline::sirius_pipeline>> all_pipelines()
    const
  {
    return {pipelines.begin(), pipelines.end()};
  }

  sirius::pipeline::sirius_pipeline_build_state build_state;
  std::size_t next_operator_id = 0;
  std::vector<std::shared_ptr<controllable_pipeline>> pipelines;
  std::vector<duckdb::unique_ptr<sirius_physical_operator>> owned;
  std::vector<std::unique_ptr<cucascade::shared_data_repository>> repositories;
};

/// A real hash join over PARTITION and CONCAT operators, wired into a `plan`.
struct wired_join {
  partitioned_join tree;
  op::sirius_physical_concat* build_concat = nullptr;
  op::sirius_physical_concat* probe_concat = nullptr;
  std::shared_ptr<controllable_pipeline> build_layout;           ///< The build PARTITION's pipeline
  std::shared_ptr<controllable_pipeline> build_delivery;         ///< The build CONCAT's pipeline
  std::shared_ptr<controllable_pipeline> probe_delivery;         ///< The probe CONCAT's pipeline
  std::shared_ptr<controllable_pipeline> output;                 ///< The join's own pipeline
  cucascade::shared_data_repository* pending_build   = nullptr;  ///< The build CONCAT's input
  cucascade::shared_data_repository* deposited_build = nullptr;  ///< The join's build port
  cucascade::shared_data_repository* probe_input     = nullptr;  ///< The join's probe port

  [[nodiscard]] op::sirius_physical_hash_join& join() const { return *tree.join; }
};

/// Wires a join whose build side reads `build_source` and whose probe side reads `probe_source`.
wired_join wire_join(plan& graph,
                     std::shared_ptr<controllable_pipeline> build_source,
                     std::shared_ptr<controllable_pipeline> probe_source,
                     sirius::test::operator_utils::partitioned_join_options options = {})
{
  wired_join wired;
  wired.tree         = make_partitioned_join(std::move(options));
  wired.probe_concat = &wired.join().children[0]->Cast<op::sirius_physical_concat>();
  wired.build_concat = &wired.join().children[1]->Cast<op::sirius_physical_concat>();

  // Numbered as pipeline conversion would number them.
  for (sirius_physical_operator* member :
       std::initializer_list<sirius_physical_operator*>{&wired.join(),
                                                        wired.build_concat,
                                                        wired.probe_concat,
                                                        wired.tree.build_partition,
                                                        wired.tree.probe_partition}) {
    member->operator_id = graph.next_operator_id++;
  }

  wired.build_layout   = graph.pipeline({wired.tree.build_partition});
  wired.build_delivery = graph.pipeline({wired.build_concat});
  auto probe_layout    = graph.pipeline({wired.tree.probe_partition});
  wired.probe_delivery = graph.pipeline({wired.probe_concat});
  wired.output         = graph.pipeline({&wired.join()});

  graph.connect(*wired.tree.build_partition, "default", std::move(build_source));
  wired.pending_build   = graph.connect(*wired.build_concat, "default", wired.build_layout);
  wired.deposited_build = graph.connect(wired.join(), "build", wired.build_delivery);
  graph.connect(*wired.tree.probe_partition, "default", std::move(probe_source));
  graph.connect(*wired.probe_concat, "default", std::move(probe_layout));
  wired.probe_input = graph.connect(wired.join(), "default", wired.probe_delivery);
  return wired;
}

/// One GPU with a real memory space, as Memory Admission reads it.
struct gpu_fixture {
  static constexpr std::size_t capacity = std::size_t{512} << 20;
  std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> memory_manager =
    sirius::test::operator_utils::initialize_memory_manager(1, {.gpu_bytes = capacity});
  cucascade::memory::memory_space* space =
    memory_manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  op::dynamic_filter_stats stats;

  /// The GPU with spilling configured to stop at `stop_threshold_bytes` of usage.
  [[nodiscard]] std::vector<early_probe_activation::memory_admission_space> spaces(
    std::size_t stop_threshold_bytes = std::numeric_limits<std::size_t>::max()) const
  {
    return {
      {.space = space, .capacity_bytes = capacity, .stop_threshold_bytes = stop_threshold_bytes}};
  }

  /// The GPU's usage as Memory Admission measures it.
  [[nodiscard]] std::size_t used() const { return capacity - space->get_available_memory(); }

  /// A one-column batch of `rows` INT64 values resident on the GPU.
  [[nodiscard]] std::shared_ptr<cucascade::data_batch> batch(cudf::size_type rows) const
  {
    auto stream = space->acquire_stream();
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64},
                                                rows,
                                                cudf::mask_state::UNALLOCATED,
                                                stream,
                                                space->get_default_allocator()));
    auto result = sirius::make_data_batch(
      cudf::table{std::move(columns)}, *space, stream, sirius::telemetry::batch_telemetry_info{});
    stream.sync();
    return result;
  }
};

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
